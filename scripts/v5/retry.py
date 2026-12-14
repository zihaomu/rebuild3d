"""Real MPS rejection under process-scoped limits in the Swift coordinator probe."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from freeze import BASE, OUT, ROOT, sha

sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(840)
p=argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('--high',type=float,default=.213)
args=p.parse_args()
assert args.name.isalnum() and .10<args.high<=.4
dst=OUT/args.name
dst.mkdir()
project=dst/'B.rebuild3d'
old=BASE/'application-acceptance-07/B-ui-restart.rebuild3d'
# Isolated project, independent manifest. Hard links only for immutable published assets.
def copy(source,destination):
    if Path(source).relative_to(old).parts[0] in ('runs','models','images','thumbnails'):
        return os.link(source,destination)
    return shutil.copy2(source,destination)

shutil.copytree(old,project,copy_function=copy,ignore=shutil.ignore_patterns('generation','cache'))
(project/'cache').mkdir(exist_ok=True)
seed=OUT/'离线 测试/Rebuild3D v5.app/Contents/Resources/GenerationRuntime'
probe=OUT/'retry-build/probe-resource-retry'
env=dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=str(args.high),
         PYTORCH_MPS_LOW_WATERMARK_RATIO=str(min(args.high*.95,.20)))
before=sha(old/'project.json')
assert sha(project/'project.json')==before
log=dst/'probe.log'
with log.open('w') as f:
    proc=subprocess.Popen([probe,project,seed,dst/'store',dst/'out'],env=env,stdout=f,stderr=subprocess.STDOUT)
    cleaned=set()
    during=[]
    while proc.poll() is None:
        for path in project.glob('generation/*/state.json'):
            state=json.loads(path.read_text())
            key=path.parent
            if state['status']=='failed' and key not in cleaned:
                report=key/'inference/report.json'
                if report.is_file() and json.loads(report.read_text()).get('status')=='resource-limit':
                    assert sha(project/'project.json')==before
                    during.append(dict(unchanged=before, error=json.loads(report.read_text()).get('error')))
                    # The 392 task prepares its own images. Retain hashes and failure records.
                    for file in (key/'inputs/images-full').glob('*.png'):
                        file.unlink()
                    cleaned.add(key)
            if state['status']=='completed' and key not in cleaned:
                # Staging bundle is self-contained. Release only disposable copies for export space.
                for sub in ['inputs/images-full','texture','uv','uv-native']:
                    for file in (key/sub).glob('*'):
                        if file.suffix in ('.npz','.png'):
                            file.unlink()
                cleaned.add(key)
        time.sleep(.25)
assert sha(old/'project.json')==before
runs={}
for f in project.glob('generation/*/request.json'):
    job=f.parent
    request=json.loads(f.read_text())
    size=request['parameters']['modelSize']
    state=json.loads((job/'state.json').read_text())
    runs[str(size)] = dict(job=job.name,status=state['status'])
    if (job/'bundle/bundle.json').is_file():
        depth=json.loads((job/'bundle/bundle.json').read_text())['embeddedDepth']
        report=json.loads((job/'alignment/report.json').read_text())
        assert report['modelSize']==size
        runs[str(size)].update(used=depth['used'],detected=depth['detected'],area=depth['areaFraction'])
        assert report['modelSize']==request['parameters']['modelSize']
        assert [r['photoID'] for r in report['photos']]==[r['id'] for r in request['photos']]
outcome=dict(scope='Production Swift logic with test-only MPS environment forwarding',high=args.high,
             oldProjectUnchanged=before, during=during, exitCode=proc.returncode, attempts=runs)
outcome['pass']=bool(not proc.returncode and during and set(runs)=={'518','392'} and
                     runs['518']['status']=='failed' and runs['392']['status']=='completed' and runs['392']['used'])
(dst/'check.json').write_text(json.dumps(outcome,indent=2))
print(outcome)
sys.exit(0 if outcome['pass'] else 1)
