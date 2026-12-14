#!/usr/bin/env python3
"""Share byte-identical, immutable model weights using atomic hard links.

Dry-run by default. Different weights, symbolic links, permissions, and volumes
are never merged. Use only for model weights that are replaced atomically rather
than edited in place; this tool does not touch photographs or 3D project assets.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canonical', type=Path, required=True)
    parser.add_argument('--root', type=Path, action='append', required=True)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.canonical.is_symlink() or not args.canonical.is_file():
        parser.error('The canonical weight must be a regular, non-symlink file')
    canonical = args.canonical.resolve()
    before = canonical.stat()
    expected = digest(canonical)
    if identity(canonical.stat()) != identity(before):
        raise RuntimeError('Canonical weight changed while hashing')
    if args.expected_sha256 and expected != args.expected_sha256:
        raise RuntimeError('Canonical weight failed the expected SHA-256 check')
    result = {'canonical': str(canonical), 'sha256': expected, 'bytes': before.st_size,
              'applied': args.apply, 'files': [], 'linkedFiles': 0,
              'duplicateFileBytes': 0,
              'storageNote': 'Logical duplicate bytes are not an APFS exclusive-space measurement.'}
    seen = set()
    extensions = {'.safetensors', '.pt', '.pth', '.ckpt'}
    for directory in args.root:
        root = directory.resolve()
        if not root.is_dir():
            raise ValueError('Scan root does not exist: ' + str(directory))
        for base, directories, names in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if name != '.git'
                              and not (Path(base) / name).is_symlink()]
            for name in names:
                path = Path(base) / name
                if path.suffix.lower() not in extensions or path.is_symlink():
                    continue
                if path in seen:
                    continue
                seen.add(path)
                info = path.stat()
                if info.st_size != before.st_size:
                    continue
                row = {'path': str(path)}
                if (info.st_dev, info.st_ino) == (before.st_dev, before.st_ino):
                    row['status'] = 'already-shared'
                elif info.st_dev != before.st_dev:
                    row['status'] = 'different-volume'
                elif stat.S_IMODE(info.st_mode) != stat.S_IMODE(before.st_mode):
                    row['status'] = 'different-permissions'
                elif digest(path) != expected:
                    row['status'] = 'different-content'
                else:
                    if identity(path.stat()) != identity(info) or identity(canonical.stat()) != identity(before):
                        raise RuntimeError('Weight changed during comparison: ' + str(path))
                    row['status'] = 'would-share'
                    result['duplicateFileBytes'] += info.st_size
                    if args.apply:
                        temporary = path.with_name(path.name + '.dedup-' + uuid.uuid4().hex)
                        try:
                            os.link(canonical, temporary)
                            os.replace(temporary, path)
                        finally:
                            if temporary.exists():
                                temporary.unlink()
                        if not os.path.samefile(canonical, path):
                            raise RuntimeError('Hard-link verification failed: ' + str(path))
                        row['status'] = 'shared'
                        result['linkedFiles'] += 1
                result['files'].append(row)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
