"""Exercise a corrupt raw map and missing payload in one previously prepared real task."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from freeze import ROOT, OUT, sha
sys.path.insert(0,str(ROOT/'Runtime'))
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget
from rebuild3d_worker.depth_alignment import run
from rebuild3d_worker.depth_fusion import DepthConstraints

storage_budget.guard_entry(16)
root = OUT/'B'
before = {p.name:sha(p) for p in (root/'inputs/auxiliary').iterdir()}
dataset = json.loads((root/'inputs/dataset.json').read_text())
records = [r['auxiliary'] for r in dataset['records'] if r['auxiliary']['found']]
assert len(records)==2
with TemporaryDirectory(dir=OUT) as temp:
    folder = Path(temp)
    shutil.copy2(root/'inputs/dataset.json',folder/'dataset.json')
    shutil.copytree(root/'inputs/auxiliary',folder/'auxiliary')
    path = folder/records[0]['map']['path']
    data = bytearray(path.read_bytes())
    data[len(data)//2] ^= 1
    path.write_bytes(data)
    (folder/records[1]['valid']['path']).unlink()
    report = run(folder,root/'infer-518',folder/'alignment','fuse')
    selected = [r for r in report['photos'] if r['detected']]
    assert [r['status'] for r in selected]==['rejected','rejected']
    assert [r['reason'] for r in selected]==['badPlane','invalidPayload']
    actual = json.loads((root/'infer-518/pixel-transforms.json').read_text())
    gates = DepthConstraints(folder/'alignment',actual,518,(4,4,4))
    field = np.linspace(-1,1,64)
    assert not gates.maps and gates.correct(field, None, None, None) is field
    assert before=={p.name:sha(p) for p in (root/'inputs/auxiliary').iterdir()}
    (OUT/'payload-fallback.json').write_text(json.dumps(report,indent=2))
    print('Corrupt plane and missing validity rejected independently, original field retained.')
