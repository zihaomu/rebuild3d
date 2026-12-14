"""Render the verified face attribution of A, B and I in the frozen camera frames."""
import os
import sys
import numpy as np
import cv2

from freeze import OUT, ROOT
sys.path.insert(0,str(ROOT/'Runtime'))
from rebuild3d_worker.common import camera_project, raster

os.environ['REBUILD3D_RASTER_LIBRARY']=str(OUT/'runtime/worker/rebuild3d_worker/raster.dylib')
for label in 'ABI':
    folder=OUT/label
    with np.load(folder/'fusion/face-provenance.npz') as data:
        v=data['verticesBeforeDisplay']
        f=data['faces']
        completed=data['completion'].astype(bool)
        mixed=(data['auxiliaryPhotoIndices'].any(axis=1) if 'auxiliaryPhotoIndices' in data
               else np.zeros_like(completed))
        assert not np.any(mixed & completed)
        colors=np.tile(np.array([244,160,42],dtype='u1'),(len(f),1))
        colors[completed]=[197,88,235]
        colors[mixed]=[28,195,197]
    rows=[]
    with np.load(folder/'infer-518/predictions.npz') as p:
        for i,(e,k,photo) in enumerate(zip(p['extrinsics'],p['intrinsics'],p['rgb'],strict=True)):
            z,ids,_=raster(camera_project(v,e,k),f,518,518)
            image=colors[ids]
            image[ids<0]=0
            tiles=[]
            for item in [photo,image]:
                tile=cv2.resize(item,(186,186),interpolation=cv2.INTER_AREA)
                cv2.putText(tile,str(i+1),(5,18),0,.45,(255,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
    while len(rows)%4:
        rows.append(np.zeros_like(rows[0]))
    gallery=np.vstack([np.hstack(rows[i:i+4]) for i in range(0,len(rows),4)])
    assert cv2.imwrite(str(folder/'geometry.jpg'),gallery[:,:,::-1])
