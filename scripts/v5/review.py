"""Render the embedded texture and clay from actual USDZ, without keeping full-size caches."""
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from freeze import ROOT


def compare(mask, reference):
    def boundary(plane):
        return plane & ~cv2.erode(plane.astype('u1'), np.ones((3,3),'u1')).astype(bool)
    a, b = boundary(mask), boundary(reference)
    return {'iou': float((mask & reference).sum()/(mask | reference).sum()),
            'meanSymmetricPixels': float(.5*(distance_transform_edt(~a)[b].mean() +
                                              distance_transform_edt(~b)[a].mean()))}


def review(job, folder, runtime):
    os.environ['REBUILD3D_RASTER_LIBRARY'] = str(runtime/'worker/rebuild3d_worker/raster.dylib')
    spec = importlib.util.spec_from_file_location('renderer',ROOT/'scripts/v4/render-cpu-review.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    bundle = job/'bundle'
    model = bundle/'model.usdz'
    vertices, faces, uv, normals, texture = renderer.load_asset(model)
    display = np.array(json.loads((bundle/'fusion.json').read_text())['worldToDisplay'])
    world = (vertices-display[:3,3]) @ np.linalg.inv(display[:3,:3]).T
    wn = normals @ display[:3,:3]
    wn /= np.linalg.norm(wn,axis=1,keepdims=True)
    with np.load(job/'inference/predictions.npz') as data:
        cameras, ks, masks = data['extrinsics'], data['intrinsics'], data['masks']
    n = len(masks)
    size = masks.shape[-1]
    lower, upper = vertices.min(0), vertices.max(0)
    center, extent = (lower+upper)/2, (upper-lower).max()
    focal = size/(2*np.tan(np.radians(42)/2))
    k = np.array([[focal,0,(size-1)/2],[0,focal,(size-1)/2],[0,0,1.]])
    summary = dict(modelSHA256=renderer.sha(model), reference='Vision input masks, not ground truth', views=[])
    out = folder/'review'
    out.mkdir(exist_ok=False)
    for i in range(n+12):
        if i < n:
            v, normal, extrinsic, intrinsic = world, wn, cameras[i], ks[i]
        else:
            angle = (i-n)*np.pi/6
            position = center + extent*np.array([1.65*np.sin(angle),.15,1.65*np.cos(angle)])
            forward = center-position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward,[0,1,0])
            right /= np.linalg.norm(right)
            rotation = np.stack((right,np.cross(forward,right),forward))
            v, normal, extrinsic, intrinsic = vertices, normals, np.c_[rotation,-rotation@position], k
        renderer.render(v, faces, uv, normal, texture, extrinsic, intrinsic, size, size, out, str(i))
        if i < n:
            mask = cv2.imread(str(out/f'{i}-mask.png'),0)>0
            summary['views'].append(compare(mask,masks[i]))
        else:
            (out/f'{i}-mask.png').unlink()
    (out/'review.json').write_text(json.dumps(summary, indent=2))
