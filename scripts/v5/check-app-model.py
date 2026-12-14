"""Use the real application model on an isolated input copy. Never drive the desktop."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from freeze import ROOT, OUT, BASE, sha
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(860)
number = int(sys.argv[1])
root = OUT/f'AppModel{number:02d}'
root.mkdir()
old = BASE/'application-acceptance-07/B-ui-restart.rebuild3d'
before = sha(old/'project.json')
target = root/'B.rebuild3d'
def copy(src,dst):
    if Path(src).relative_to(old).parts[0] in ('models','images','runs','thumbnails'):
        return os.link(src,dst)
    return shutil.copy2(src,dst)
shutil.copytree(old,target,copy_function=copy,ignore=shutil.ignore_patterns('cache','generation'))
(target/'cache').mkdir(exist_ok=True)
profile=OUT/'offline/offline.sb'
assert sha(profile)==json.loads((OUT/'offline/report.json').read_text())['profileSHA256']
with (root/'application.log').open('x') as log:
    proc = subprocess.Popen(['/usr/bin/sandbox-exec','-f',profile,OUT/'app-check/verify',root],stdout=log,stderr=subprocess.STDOUT)
    cleaned=False
    while proc.poll() is None:
        for p in target.glob('generation/*/state.json'):
            state=json.loads(p.read_text())
            if state['status']=='completed' and not cleaned:
                for sub in ['inputs/images-full','texture','uv','uv-native']:
                    for file in (p.parent/sub).glob('*'):
                        if file.suffix in ('.npz','.png'):
                            file.unlink()
                cleaned=True
        time.sleep(.25)
assert sha(old/'project.json')==before
assert proc.returncode==0, proc.returncode
job,=(target/'generation').iterdir()
events=[json.loads(line) for line in (job/'events.jsonl').read_text().splitlines()]
assert not any(row['event']=='stage-reused' for row in events)
assert len([row for row in events if row['event']=='stage-completed'])==8
print((root/'verified.json').read_text())
