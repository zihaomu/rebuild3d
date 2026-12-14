"""Derive a separate sealed local candidate without modifying or copying the v4 weights."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from freeze import ROOT, SEED, sha
sys.path.insert(0, str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(48)
parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--mode', choices=['analyze', 'fuse', 'off'], default='analyze')
parser.add_argument('--seed', type=Path, default=SEED/'Contents/Resources/GenerationRuntime')
args = parser.parse_args()
seed = args.seed.resolve()
out = args.output.resolve()
if not storage_budget.share_in_workspace(seed, out):
    raise ValueError("Local sealed candidates must share the workspace disk")
identity = sha(seed/'runtime.json')
if identity != '895f3e0dfd6013a07073934480f97079ab87c1571eae383281878aebb1344a6d':
    raise ValueError('Expected the frozen candidate 11 seed')
out.mkdir(parents=True, exist_ok=False)
manifest = json.loads((seed/'runtime.json').read_text())
index = []
worker = 'worker/rebuild3d_worker/'
for entry in manifest['artifacts']:
    path = entry['path']
    if (path in ('rebuild3d-native-worker', 'bytecode-manifest.json') or
            path.startswith(worker) and (path.endswith('.py') or '__pycache__' in path)):
        continue
    origin = seed/path
    if (origin.is_symlink() or not origin.resolve().is_relative_to(seed)
            or origin.stat().st_size != entry['byteCount'] or sha(origin) != entry['sha256']):
        raise ValueError('Changed seed file ' + path)
    (out/path).parent.mkdir(parents=True, exist_ok=True)
    os.link(origin, out/path)
    index.append(entry)


def add(p):
    index.append(dict(path=str(p.relative_to(out)), byteCount=p.stat().st_size, sha256=sha(p)))


for source in sorted((ROOT/'Runtime/rebuild3d_worker').glob('*.py')):
    add(Path(shutil.copy2(source, out/worker/source.name)))
add(Path(shutil.copy2(ROOT/'.build/release/rebuild3d-native-worker', out)))
bytecode = json.loads((seed/'bytecode-manifest.json').read_text())
bytecode['entries'] = [e for e in bytecode['entries'] if not e['source'].startswith(worker)]
bytecode.update(compiledFiles=len(bytecode['entries']), byteCount=sum(e['byteCount'] for e in bytecode['entries']))
(out/'bytecode-manifest.json').write_text(json.dumps(bytecode, indent=2))
add(out/'bytecode-manifest.json')
manifest.update(useSealedBundle=True, embeddedDepthMode=args.mode, seedSHA256=identity,
                artifacts=sorted(index, key=lambda entry:entry['path']))
(out/'runtime.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(out, sha(out/'runtime.json'), len(index), args.mode)
