"""Move a test project, validate damaged test inputs and archive only its generated caches."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from freeze import ROOT, OUT, sha
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget


def load(path):
    return json.loads(path.read_text())


def check(action, path):
    return subprocess.check_output([OUT/'probe',action,path],text=True).strip()


def run(root):
    test=root/'B.rebuild3d'
    model,=root.glob('*.usdz')
    bundle,=root.glob('*.rebuild3d-result')
    verified=load(root/'verified.json')
    report=load(root/'sources.json')
    assert verified['photos']==6 and verified['used']==1
    assert sha(model)==report['model']==sha(bundle/'model.usdz')
    info=load(test/'project.json')['model']
    assert sha(test/info['path'])==report['model']
    assert info['approximation']['embeddedDepth']==load(test/info['inputSnapshotPath'])['embeddedDepth']
    job,=(test/'generation').iterdir()
    assert load(job/'state.json')['status']=='completed'
    assert sha(job/'bundle/model.usdz')==report['model']
    assert all(not p.is_symlink() for p in root.rglob('*'))
    assert not any('/Users/' in p.read_text() for p in bundle.rglob('*.json'))
    evidence=dict(projectBefore=check('inspect',test),exportBefore=check('bundle',bundle))
    # Isolate the corrupt input in a throwaway copy. Never write through a hard link.
    with TemporaryDirectory(dir=root) as directory:
        folder=Path(directory)/'fixture'
        shutil.copytree(bundle,folder,copy_function=os.link)
        plane,=(folder/'auxiliary').glob('*.f32le')
        data=bytearray(plane.read_bytes())
        data[5]^=1
        plane.unlink()
        plane.write_bytes(data)
        process=subprocess.run([OUT/'probe','bundle',folder],capture_output=True,text=True)
        assert process.returncode and 'missing or changed' in process.stderr
        evidence['tamperedPlaneRejected']=True
    evidence['exportAfter']=check('bundle',bundle)
    assert evidence['exportAfter']==evidence['exportBefore']
    # Save the worker's records outside the project before removing disposable job material.
    log=root/'generation-evidence'
    log.mkdir()
    for f in job.rglob('*'):
        if f.suffix in ('.json','.jsonl','.log','.md'):
            dest=log/f.relative_to(job)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dest)
    shutil.rmtree(test/'generation')
    dest=root/'迁移 验证'
    dest.mkdir()
    moved=dest/'六图 佛像.rebuild3d'
    test.rename(moved)
    evidence['projectAfter']=check('inspect',moved)
    assert evidence['projectAfter']==evidence['projectBefore']
    evidence['modelSHA256']=report['model']
    evidence['destination']=str(moved.relative_to(root))
    # Share byte-identical immutable assets between the test project's result and its export.
    saved=0
    research=(moved/info['approximation']['bundlePath']).parent
    for path in bundle.rglob('*'):
        if not path.is_file():
            continue
        source=research/path.relative_to(bundle)
        assert sha(source)==sha(path)
        if source.samefile(path):
            continue
        temp=path.with_suffix(path.suffix+'.sharing')
        os.link(source,temp)
        temp.replace(path)
        saved+=path.stat().st_size
    evidence['sharedBytes']=saved
    assert check('bundle',bundle)==evidence['exportAfter'] and check('inspect',moved)==evidence['projectAfter']
    print(evidence)
    (root/'relocation.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False))


storage_budget.guard_entry(40)
root=OUT/f'AppModel{int(sys.argv[1]):02d}'
assert root.resolve().parent==OUT.resolve() and not root.is_symlink()
run(root)
