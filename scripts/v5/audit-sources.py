"""Render all three exported USDZs in the same projection, validate the mixed face map."""
from pathlib import Path
import importlib.util
import json
import os
import sys

import cv2
import numpy as np

from freeze import ROOT, OUT, sha

sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(24)
name=sys.argv[1]
root=OUT/name
assert root.resolve().parent == OUT.resolve()
companion, = root.glob("*.rebuild3d-result")
export, = root.glob("*.usdz")
assert sha(export) == sha(companion/'model.usdz')
output=root/'sources'
output.mkdir()
os.environ['REBUILD3D_RASTER_LIBRARY']=str(OUT/'runtime/worker/rebuild3d_worker/raster.dylib')
spec=importlib.util.spec_from_file_location('renderer',ROOT/'scripts/v4/render-cpu-review.py')
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
depth=json.loads((companion/'bundle.json').read_text())['embeddedDepth']
with np.load(companion/'geometry-provenance.npz') as g:
    mixed=g['auxiliaryPhotoIndices']
    assert not mixed[g['completion'].astype(bool)].any()
    assert not (mixed & ~g['supportingPhotoIndices'].astype(bool)).any()
    assert mixed.any(axis=1).sum()==depth['mixedFaces']
    assert mixed.sum(axis=0).tolist()==[row.get('mixedFaces',0) for row in depth['photos']]
with np.load(companion/'atlas-surface.npz') as a:
    index=a['originalFaceID']
mask=index>=0
geo=cv2.imread(str(companion/'geometry-source.png'))
observed=np.all(geo[mask]==[197,195,28],axis=1)
assert np.array_equal(observed,mixed.any(axis=1)[index[mask]])
cameras=json.loads((companion/'cameras.json').read_text())['cameras']
display=np.array(json.loads((companion/'fusion.json').read_text())['worldToDisplay'])
rows=[]
for number,camera in enumerate(cameras):
    columns=[]
    shape=None
    for item in ['model','provenance','texture-sources']:
        v,faces,uv,n,tex=renderer.load_asset(companion/(item+'.usdz'))
        if shape is None:
            shape=v,faces
        else:
            assert np.array_equal(shape[0],v) and np.array_equal(shape[1],faces)
        world=(v-display[:3,3]) @ np.linalg.inv(display[:3,:3]).T
        normal=n @ display[:3,:3]
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        size=np.array(camera['workingSize'])
        target=np.rint(size*420/size.max()).astype(int)
        K=np.array(camera['workingIntrinsics'])
        K[:2,:] *= (target/size)[:,None]
        K[:2,2] += (target/size-1)*.5
        tag=str(number)+'-'+item
        renderer.render(world,faces,uv,normal,tex,np.array(camera['worldToCamera']),K,
                        *target,output,tag)
        image=cv2.imread(str(output/(tag+'-color.png')))
        if item=='provenance':
            shape_mask=cv2.imread(str(output/(tag+'-mask.png')),0)>0
            assert shape_mask.any()
        ys,xs=np.nonzero(cv2.imread(str(output/(tag+'-mask.png')),0)>0)
        roi=image[ys.min():ys.max()+1,xs.min():xs.max()+1]
        patch=np.zeros((232,232,3),'u1')
        w,h=np.rint(np.array(roi.shape[:2][::-1])*224/max(roi.shape[:2])).astype(int)
        x,y=(232-w)//2,(232-h)//2
        patch[y:y+h,x:x+w]=cv2.resize(roi,(w,h),interpolation=cv2.INTER_AREA)
        columns.append(patch)
    rows.append(np.hstack(columns))
if len(rows)%2:
    rows.append(np.zeros_like(rows[-1]))
gallery=np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)])
assert cv2.imwrite(str(root/'sources.jpg'),gallery)
result=dict(views=len(cameras),mixedFaces=depth['mixedFaces'],texels=int(observed.sum()),
            atlasMatches=True,verticesAndFacesEqual=True,model=sha(export))
(root/'sources.json').write_text(json.dumps(result,indent=2))
print(result)
