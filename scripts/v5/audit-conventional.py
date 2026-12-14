"""Inspect the published Object Capture result independently before archiving the test."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile
from PIL import Image
from pxr import Usd, UsdUtils, UsdGeom, UsdShade
from freeze import OUT, ROOT, sha

sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

p=argparse.ArgumentParser()
p.add_argument('number',type=int)
p.add_argument('--reduce',action='store_true')
args=p.parse_args()
folder=OUT/f'Conventional{args.number:02d}'
project=folder/'鞋子 59.rebuild3d'
assert folder.resolve().parent==OUT.resolve() and not folder.is_symlink()
assert not any(path.is_symlink() for path in folder.rglob('*'))
report=json.loads((folder/'run/report.json').read_text())
logs=(folder/'events.log').read_text()
model=folder/'run/recovered.usdz'
assert report['status']=='completed' and report['savedResultReopenedByProjectStore']
assert 'Automatic route: Object Capture' in logs and 'Automatic route: sparse' not in logs
assert sha(model)==report['exportedSHA256']==report['afterModelSHA256']
storage_budget.verify_usdz(model,report['exportedSHA256'],sha)
stage=Usd.Stage.Open(str(model.resolve()))
layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(model.resolve()))
assert not unresolved and len(assets)>=1
meshes=[]
files={}
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Mesh):
        assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        meshes.append(len(UsdGeom.Mesh(prim).GetPointsAttr().Get()))
    if prim.IsA(UsdShade.Shader):
        value=UsdShade.Shader(prim).GetInput('file')
        if value:
            assert value.Get().resolvedPath
            with zipfile.ZipFile(model) as archive:
                image=Image.open(io.BytesIO(archive.read(value.Get().path)))
                files[value.Get().path]=image.size
                image.verify()
assert len(files)==len(assets) and sum(meshes)>0
result=dict(warnings=logs.count('Failed to resolve'),modelSHA256=sha(model),unresolved=[],files=files,meshPoints=meshes)
print(result)
(folder/'audit.json').write_text(json.dumps(result,indent=2))
if args.reduce and not (folder/'retained.json').exists():
    assert sha(Path(report['afterModelPath']))==sha(model)
    source=json.loads((OUT/'C59/photos.json').read_text())
    assert len(source)==59 and all(sha(Path(p['sourcePath']))==p['sourceSHA256'] for p in source)
    copies=list((project/'images').glob('*'))
    assert sorted(sha(p) for p in copies)==sorted(p['sourceSHA256'] for p in source)
    for f in copies+list((project/'thumbnails').glob('*'))+[Path(report['afterModelPath'])]:
        assert f.resolve().is_relative_to(project) and f.is_file()
        f.unlink()
    (folder/'retained.json').write_text(json.dumps(dict(model='run/recovered.usdz',sha256=sha(model),
        note='Reduced after validation. Only the exported USDZ and evidence remain, not an openable project.')))
