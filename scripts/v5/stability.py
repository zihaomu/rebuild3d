"""Fixed-pose confidence-drop sensitivity. No change to the images, volume or actual app."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

from freeze import OUT, ROOT, sha

sys.path.insert(0, str(ROOT/'scripts/v4'))
import storage_budget
storage_budget.guard_entry(140)


def run(label):
    root = OUT/label
    dest = root/'sensitivity'
    dest.mkdir(exist_ok=True)
    prediction = root/'infer-518'
    shutil.copyfile(prediction/'pixel-transforms.json', dest/'pixel-transforms.json')
    with np.load(prediction/'predictions.npz') as p:
        arrays = dict(p)
    rows, cols = np.indices((518,518))
    arrays['confidence'][:, (rows//32+cols//32)%7 == 0] = 1
    np.savez_compressed(dest/'predictions.npz', **arrays)
    env = dict(os.environ, PYTHONPATH=str(ROOT/'Runtime'))
    command = [sys.executable,'-B','-m','rebuild3d_worker.']
    for name in ['reference', 'off', 'fuse', 'analyze', 'active']:
        folder = root/'fusion' if name == 'active' else dest/name
        if (folder/'report.json').is_file() and (folder/'face-provenance.npz').is_file():
            continue
        source = prediction if name in ('reference','analyze','active') else dest
        options = []
        if name in ('fuse', 'analyze', 'active'):
            alignment = {'active': root/'active', 'analyze': root/'review-518',
                         'fuse': dest/'alignment'}[name]
            if not alignment.exists():
                subprocess.run([*command[:-1], command[-1]+'depth_alignment', root/'inputs',
                                source, alignment, '--mode', 'analyze' if name == 'analyze' else 'fuse'],
                               env=env, check=True)
            options = ['--alignment', alignment]
        with (dest/(name+'.log')).open('w') as f:
            subprocess.run([*command[:-1], command[-1]+'fuse', source, folder, *options], env=env, stdout=f, check=True)
        for p in folder.iterdir():
            if p.suffix in ['.ply', '.glb']:
                p.unlink()
    def read(folder):
        return np.load(folder/'face-provenance.npz')
    result = {'source': sha(prediction/'predictions.npz'), 'altered': sha(dest/'predictions.npz')}
    with read(dest/'reference') as base, read(dest/'analyze') as control:
        result['analysisEquivalent'] = all(np.array_equal(base[k], control[k]) for k in base.files)
    for mode in ('off','fuse'):
        a = dest/'reference' if mode=='off' else root/'fusion'
        b = dest/mode
        spacing = json.loads((a/'report.json').read_text())['voxelSpacingWorld']
        assert spacing == json.loads((b/'report.json').read_text())['voxelSpacingWorld']
        v, w = [read(path)['verticesBeforeDisplay'] for path in (a,b)]
        result[mode] = .5*(cKDTree(w).query(v)[0].mean()+cKDTree(v).query(w)[0].mean())/spacing
    result['relativeReduction'] = 1-result['fuse']/result['off']
    print(label,result,flush=True)
    (dest/'result.json').write_text(json.dumps(result, indent=2))


for key in sys.argv[1:]:
    run(key)
