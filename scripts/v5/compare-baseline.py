"""Check numerical equality against the delivered v4 project, not ZIP container dates."""
import json
import sys

import numpy as np
from freeze import BASE, OUT, sha
from hashlib import sha256

for key in sys.argv[1:]:
    old = next((BASE/'application-acceptance-07').glob(key+'*.rebuild3d/runs/*/research'))
    folder = OUT/'measurements'/f'{key}-off-1'
    new = json.loads((folder/'quality.json').read_text())['hashes']
    checks = {}
    for name in ('geometry.npz', 'geometry-provenance.npz', 'uv.npz', 'atlas-surface.npz', 'face-selection.npz'):
        with np.load(old/name) as arrays:
            checks[name] = {k:sha256(arrays[k].tobytes()).hexdigest()==new['bundle/'+name][k] for k in arrays.files}
    for name in ('basecolor.png','texture-source-view.png','geometry-source.png'):
        checks[name] = sha(old/name)==new[name]
    for i in ('cameras.json','pixel-transforms.json'):
        def strip_identity(x):
            if isinstance(x,list):
                return [strip_identity(v) for v in x]
            if isinstance(x,dict):
                return {k:strip_identity(v) for k,v in x.items() if k not in ('photoID','id')}
            return x
        checks[i] = strip_identity(json.loads((old/i).read_text()))==strip_identity(json.loads((folder/'job/bundle'/i).read_text()))
    print(key,checks)
    (folder/'compare-v4.json').write_text(json.dumps(checks,indent=2))
