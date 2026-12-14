#!/usr/bin/env python3
"""Check the workspace budget or supervise one development command on macOS."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile

MIB = 1024 ** 2
LIMIT = 10 * 1024 * MIB
BUFFER = 256 * MIB
REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent if REPO.parent.name == 'rebuild3d_workspace' else REPO
OWNER = 'REBUILD3D_STORAGE_MONITOR'


class BudgetError(RuntimeError):
    pass


def usage(root):
    # One traversal counts each hard-linked file once, without following symlinks.
    # SwiftPM can rename a temporary file between du's readdir and stat.
    for attempt in range(3):
        result = subprocess.run(['/usr/bin/du', '-sk', str(root)], capture_output=True,
                                text=True, env={**os.environ, 'LC_ALL': 'C'})
        if result.returncode == 0:
            return int(result.stdout.split()[0]) * 1024
        if 'No such file or directory' not in result.stderr:
            break
    raise BudgetError('无法核算工作区占用，停止写入。' + result.stderr.strip())


def check(reserve_mib=0, root=ROOT):
    if reserve_mib < 0:
        raise ValueError('Negative disk allocation')
    used = usage(root)
    available = min(LIMIT - used, shutil.disk_usage(root).free) - BUFFER
    if available < reserve_mib * MIB:
        raise BudgetError(f'磁盘预算不足。工作区已用 {used / 1024**3:.2f} / 10 GiB，'
                          f'预留 {BUFFER // MIB} MiB 后可用 {max(0, available // MIB)} MiB，'
                          f'本次还需 {reserve_mib} MiB。请缩小批次或清理已完成的实验缓存。')
    return used, available


@contextlib.contextmanager
def exclusive(root):
    fd = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BudgetError('已有受监控的构建或实验在运行，请串行执行。') from None
        yield
    finally:
        os.close(fd)


def stop_group(child):
    # Only signal the dedicated group started by this monitor.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def supervise(command, reserve_mib, root=ROOT, interval=3):
    with exclusive(root):
        check(reserve_mib, root)
        env = {**os.environ, OWNER: str(os.getpid()), 'PYTHONDONTWRITEBYTECODE': '1'}
        child = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            while True:
                try:
                    code = child.wait(timeout=interval)
                    break
                except subprocess.TimeoutExpired:
                    check(0, root)
        except BaseException:
            stop_group(child)
            raise
        check(0, root)
        return code if code >= 0 else 128 - code


def guarded_run(command, reserve_mib):
    def terminate(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        return supervise(command, reserve_mib)
    except BudgetError as error:
        print(error, file=sys.stderr)
        return 75


def guard_entry(reserve_mib):
    """Start a monitor before loading expensive dependencies in a v4 CLI."""
    if '-h' in sys.argv or '--help' in sys.argv:
        return
    if os.environ.get(OWNER) == str(os.getppid()):
        try:
            check(reserve_mib)
        except BudgetError as error:
            raise SystemExit(str(error)) from None
        return
    argv = getattr(sys, 'orig_argv', [sys.executable, *sys.argv])
    raise SystemExit(guarded_run([sys.executable, *argv[1:]], reserve_mib))


def check_bytes(size):
    check((size + MIB - 1) // MIB)


def runtime_cost(seed, store):
    """Estimate new writes for a local test store, including component reuse."""
    manifest = (seed / 'runtime.json').read_bytes()
    if store.resolve().is_relative_to(seed.resolve()):
        raise BudgetError('测试存储目录不能写入已封装的组件。')
    if not store.resolve().is_relative_to(ROOT):
        return 0
    identity = hashlib.sha256(manifest).hexdigest()
    destination = store / identity
    if not destination.exists() and not destination.is_symlink() and share_in_workspace(seed, store):
        return len(manifest)
    return sum(a['byteCount'] for a in json.loads(manifest)['artifacts']
               if not (destination / a['path']).is_file())


def seed_test_store(seed, store):
    """Prepopulate a new, isolated *warm* test store from immutable local components.

    The Swift coordinator checks every file before use. Cold/offline installation
    and corruption tests must run without this helper.
    """
    if not share_in_workspace(seed, store) or store.resolve().is_relative_to(seed.resolve()):
        return False
    raw = (seed / 'runtime.json').read_bytes()
    target = store / hashlib.sha256(raw).hexdigest()
    if target.is_symlink():
        raise ValueError('The test store must not redirect a runtime to a different location')
    if target.exists():
        return False
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as staging:
        prepared = Path(staging) / 'runtime'
        prepared.mkdir()
        for entry in json.loads(raw)['artifacts']:
            name = Path(entry['path'])
            path = seed / name
            if (name.is_absolute() or '..' in name.parts or path.resolve() != seed.resolve() / name
                    or not path.is_file() or path.stat().st_size != entry['byteCount']):
                raise ValueError('Invalid sealed component path: ' + str(name))
            dest = prepared / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(path, dest)
        # runtime.json is written independently by the coordinator.
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        prepared.rename(target)
    return True


def share_in_workspace(source, destination):
    """Only share sealed, replacement-only artifacts within this workspace."""
    parent = destination.resolve()
    while not parent.exists():
        parent = parent.parent
    return (source.resolve().is_relative_to(ROOT) and destination.resolve().is_relative_to(ROOT)
            and source.stat().st_dev == parent.stat().st_dev)


def verify_usdz(model, expected, digest):
    if model.is_symlink() or not model.is_file() or digest(model) != expected:
        raise ValueError('Model failed SHA-256 verification')
    with zipfile.ZipFile(model) as archive:
        if archive.testzip() or not any(n.endswith(('.usdc', '.usda', '.usd')) for n in archive.namelist()):
            raise ValueError('Missing or corrupt USD asset')


def retain_matrix_case(base, sources, expected, digest):
    """Retire only a newly generated test case after export and input verification."""
    phase = base / 'generated'
    final = phase / 'recovered.usdz'
    audit = base / 'export-audit'
    temporary = [base / '新项目.rebuild3d', base / '输入照片',
                 phase / 'recovered.rebuild3d-result', audit / 'isolated']
    if base.resolve() != base or any(p.resolve() != p or not p.is_dir() for p in temporary):
        raise ValueError('Invalid test case path')
    evidence = json.loads((audit / 'report.json').read_bytes())
    if evidence.get('status') != 'passed-artifact-validation' or evidence.get('modelSHA256') != expected:
        raise ValueError('Export audit missing or mismatched')
    if not sources or any(path.resolve().is_relative_to(base) or digest(path) != key
                          for path, key in sources.items()):
        raise ValueError('Source photographs changed')
    verify_usdz(final, expected, digest)
    # Keep per-stage reports outside the retired .rebuild3d package.
    with zipfile.ZipFile(base / 'records.zip', 'x', compression=zipfile.ZIP_DEFLATED) as records:
        for folder in temporary:
            for p in folder.rglob('*'):
                if p.is_file() and not p.is_symlink() and p.suffix in ('.json', '.jsonl', '.log', '.txt', '.md'):
                    records.write(p, p.relative_to(base))
    with zipfile.ZipFile(base / 'records.zip') as records:
        if records.testzip() or '新项目.rebuild3d/project.json' not in records.namelist():
            raise ValueError('Incomplete case records')
    for folder in temporary:
        shutil.rmtree(folder)
    return {'finalUSDZ': str(final), 'stageAssetsRetained': False, 'records': str(base / 'records.zip')}


def retain_sample(folder, digest):
    """Compact a newly created, completed benchmark job after its metrics were saved."""
    job = folder / 'job'
    bundle = job / 'bundle'
    model = bundle / 'model.usdz'
    if folder.resolve() != folder or job.is_symlink() or bundle.is_symlink() or model.is_symlink():
        raise ValueError('Unexpected benchmark path')
    state = json.loads((job / 'state.json').read_bytes())
    task = json.loads((folder / 'manifest.json').read_bytes())
    if state.get('status') != 'completed' or state.get('jobID') != task['jobID']:
        raise ValueError('Incomplete or unrelated sample')
    info = json.loads((bundle / 'bundle.json').read_bytes())
    expected = next(a['sha256'] for a in info['artifacts'] if a['path'] == 'model.usdz')
    verify_usdz(model, expected, digest)
    stages = [job / name for name in ('inputs', 'inference', 'fusion', 'uv-native', 'uv', 'texture', 'bundle', 'attempts')]
    if any(root.is_symlink() for root in stages):
        raise ValueError('Unexpected symbolic link in benchmark')
    # Publish the USDZ independently of scratch before discarding any stage.
    final = folder / 'model.usdz'
    os.link(model, final)
    if digest(final) != expected:
        raise ValueError('Published model failed verification')
    # Keep structured reports and checkpoints as diagnostic evidence only.
    for root in stages:
        for path in root.rglob('*'):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in {
                    '.png', '.jpg', '.jpeg', '.bin', '.npz', '.npy', '.ply', '.usdc', '.usdz', '.glb'}:
                path.unlink()
    return {'finalUSDZ': str(final), 'modelSHA256': expected, 'stageAssetsRetained': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reserve-mib', type=int, default=0, help='Expected additional peak allocation')
    parser.add_argument('command', nargs=argparse.REMAINDER, help='Optional command after --')
    args = parser.parse_args()
    if args.reserve_mib < 0:
        parser.error('Expected nonnegative MiB')
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if command:
        return guarded_run(command, args.reserve_mib)
    try:
        used, available = check(args.reserve_mib)
    except BudgetError as error:
        print(error, file=sys.stderr)
        return 75
    print(f'{ROOT}  {used / 1024**3:.2f} / 10 GiB  '
          f'扣除 {BUFFER // MIB} MiB 缓冲后可用 {available // MIB} MiB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
