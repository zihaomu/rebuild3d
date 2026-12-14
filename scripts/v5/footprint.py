"""Explain the size and location of changes, without using them as evidence of accuracy."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from freeze import OUT, ROOT


def read(path):
    return json.loads(path.read_text())


def report(key):
    root = OUT/key
    meshes = []
    for mode, folder in [('off',root/'sensitivity/reference'), ('fuse',root/'fusion')]:
        data = read(OUT/f'measurements/{key}-{mode}-1/quality.json')
        actual = data['hashes']['bundle/geometry-provenance.npz']
        with np.load(folder/'face-provenance.npz') as p:
            assert actual=={k:hashlib.sha256(p[k].tobytes()).hexdigest() for k in p.files}
            meshes.append(p['verticesBeforeDisplay'])
        spacing = read(folder/'report.json')['voxelSpacingWorld']
    v,w = meshes
    delta = np.concatenate([cKDTree(w).query(v)[0],cKDTree(v).query(w)[0]]) / spacing
    rows=[]
    for row in read(root/'active/report.json')['photos']:
        if row['status']!='eligible':
            continue
        with np.load(root/'active'/row['evidence']) as info:
            positive = info['weight'][info['accepted']]
            rows.append(dict(accepted=int(len(positive)),meanWeight=float(positive.mean()),
                             p95Weight=float(np.percentile(positive,95))))
    return dict(geometryHashesMatched=True, photos=rows, units='voxel spacing',
                symmetricVertexDistancesP50P90P95P99=np.percentile(delta,[50,90,95,99]).tolist(),
                fractionBelow001Voxel=float(np.mean(delta < .01)),
                fractionAtLeast01Voxel=float(np.mean(delta >= .1)))


results={k:report(k) for k in 'ABI'}
print(json.dumps(results, indent=2))
(OUT/'footprint.json').write_text(json.dumps(results,indent=2)+'\n')
