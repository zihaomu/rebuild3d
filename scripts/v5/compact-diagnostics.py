"""Keep audit artifacts, deduplicate identical diagnostic arrays, discard disposable derived caches."""
from pathlib import Path
import os
import json
import sys
from freeze import ROOT, OUT, sha
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(16)
audit=json.loads((OUT/'audit.json').read_text())
assert audit['originalsUnchanged'] and audit['v4AssetsUnchanged']
manifest=OUT/'diagnostic-retention.json'
if manifest.exists():
    raise SystemExit("Retention already recorded")
kept={}
removed={}
linked={}
for key in 'ABI':
    root=OUT/key
    assert root.resolve().parent==OUT.resolve() and not root.is_symlink()
    result=json.loads((root/'sensitivity/result.json').read_text())
    assert result['source']==sha(root/'infer-518/predictions.npz')
    assert result['altered']==sha(root/'sensitivity/predictions.npz')
    assert result['analysisEquivalent'] and (root/'geometry.jpg').is_file()
    for f in sorted(root.rglob('*')):
        if f.suffix not in ('.npz','.f32le','.u8','.png','.jpg') or f.stat().st_size < 16384:
            continue
        assert f.resolve().is_relative_to(root) and not f.is_symlink()
        rel=str(f.relative_to(OUT))
        h=sha(f)
        if f==root/'sensitivity/predictions.npz' or f.parent in [root/'inputs/images',root/'inputs/masks-full',
                                                                 root/'inputs/masks',root/'inputs/labels']:
            # Derived previews and shifted predictions can be regenerated from originals;
            # raw maps, weights, fitted transforms, reports and all USDZ files stay intact.
            removed[rel]=h
            continue
        if h in kept and not f.samefile(kept[h]):
            linked[rel]=dict(source=str(kept[h].relative_to(OUT)),sha256=h)
        else:
            kept[h]=f
with manifest.open('x') as f:
    json.dump(dict(recreatable=removed,linked=linked),f,indent=2)
for rel, entry in linked.items():
    source=OUT/entry['source']
    path=OUT/rel
    assert sha(path)==sha(source)==entry['sha256']
    temp=path.with_name(path.name+'.sharing')
    os.link(source,temp)
    temp.replace(path)
for rel, digest in removed.items():
    path=OUT/rel
    assert sha(path)==digest
    path.unlink()
print('Shared',len(linked),'released derived caches',len(removed))
