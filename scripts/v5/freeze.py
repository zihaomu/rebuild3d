"""Freeze unmodified v4 assets and inspect the encoded, unrotated auxiliary planes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'build/v4-quantization'
SEED = BASE / 'delivery/Rebuild3D-v4-candidate-11.app'
OUT = ROOT / 'build/v5-depth'
NATIVE = ROOT / '.build/release/rebuild3d-native-worker'
if not NATIVE.exists():
    NATIVE = OUT / 'runtime/rebuild3d-native-worker'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inspect(label, photos):
    target = OUT / label
    target.mkdir(parents=True, exist_ok=True)
    src = target / 'photos.json'
    if src.exists() and json.loads(src.read_text()) != photos:
        raise ValueError('Do not overwrite a different input set')
    src.write_text(json.dumps(photos, indent=2))
    with (target / 'scan.jsonl').open('x') as f:
        subprocess.run([NATIVE, 'inspect-depth', src, target / 'raw'], stdout=f, check=True)
    records = [json.loads(row) for row in (target / 'scan.jsonl').read_text().splitlines()][:-1]
    assert len(records) == len(photos)
    for p, r in zip(photos, records):
        assert r['photoID'] == p['id'] and r['sourceSHA256'] == sha(Path(p['sourcePath']))
        if r['found']:
            c = r['calibration'] or {}
            print(label, p['name'], r['status'], r.get('size'), r['accuracy'], c.get('referenceSize'),
                  len(c.get('lens') or []), len(c.get('inverseLens') or []), c.get('center'))
    return records


def inventory():
    runtime = SEED / 'Contents/Resources/GenerationRuntime'
    subprocess.run(['codesign', '--verify', '--strict', SEED], check=True)
    baseline = BASE / 'application-acceptance-07'
    assets = [runtime / 'runtime.json', runtime / 'models/vggt-1b.safetensors',
              SEED / 'Contents/MacOS/Rebuild3D', *sorted(baseline.glob('*-candidate11.usdz')),
              *sorted(baseline.glob('*.rebuild3d/runs/*/research/bundle.json'))]
    assert len(assets) >= 7
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in assets}
    assert hashes[str(assets[0].relative_to(ROOT))] == '895f3e0dfd6013a07073934480f97079ab87c1571eae383281878aebb1344a6d'
    assert json.loads(assets[0].read_text())['weightSHA256'] == hashes[str(assets[1].relative_to(ROOT))]
    return hashes


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) == 3:
        import uuid
        photos = []
        for p in sorted(Path(sys.argv[2]).resolve().iterdir()):
            if p.name.startswith('.') or p.suffix.lower() not in ('.heic', '.heif', '.jpeg', '.jpg'):
                continue
            digest = sha(p)
            photos.append(dict(name=p.name, sourcePath=str(p), id=str(uuid.UUID(digest[:32])).upper(), sourceSHA256=digest))
        inspect(sys.argv[1], photos)
        sys.exit()
    report = {'baseline': 'a5e0321c125e907bb1ca9a5bf482fb338bcd9be5', 'assets': inventory(),
              'extractor': sha(NATIVE), 'sdk': subprocess.check_output(['xcrun', '--show-sdk-version'], text=True).strip(),
              'inputs': {}}
    for data in json.loads((ROOT / 'doc/v3-测试输入清单.json').read_text())['sets']:
        key = data['id']
        if key not in ('A', 'B'):
            continue
        photos = json.loads((BASE / 'baseline' / (key + '-task-template.json')).read_text())['photos']
        expected = {row['filename']: row['sha256'] for row in data['files']}
        assert {p['name']: p['sourceSHA256'] for p in photos} == expected
        for p in photos:
            p['sourcePath'] = str((ROOT / data['source_directory'] / p['name']).resolve())
        records = inspect(key, photos)
        assert sum(r['status'] == 'readable' for r in records) == 2
        report['inputs'][key] = {'scan': sha(OUT / key / 'scan.jsonl'), 'sources': expected}
    with (OUT / 'baseline.json').open('x') as f:
        json.dump(report, f, indent=2)
