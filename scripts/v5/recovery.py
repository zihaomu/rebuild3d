"""Offline cancel during fusion, relaunch the production coordinator, verify and reduce."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from freeze import ROOT, OUT, BASE, sha

sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget


def read(path):
    return json.loads(path.read_text())


def run(dst, phase, stage=None):
    project = dst/'B.rebuild3d'
    seed = OUT/'离线 测试/Rebuild3D v5.app/Contents/Resources/GenerationRuntime'
    folder = dst/phase
    profile = OUT/'offline/offline.sb'
    assert sha(profile)==read(OUT/'offline/report.json')['profileSHA256']
    command = ['/usr/bin/sandbox-exec','-f', profile, OUT/'recovery', project, seed, dst/'store', folder]
    sent = False
    cleaned = False
    with (dst/(phase+'.log')).open('x') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            for f in project.glob('generation/*/state.json'):
                state = read(f)
                if stage and not sent and state.get('stage')==stage and state['status']=='running':
                    (folder/'request-cancel').touch(exist_ok=False)
                    sent = True
                if state['status']=='completed' and not cleaned:
                    for sub in ['inputs/images-full','texture','uv','uv-native']:
                        for file in (f.parent/sub).glob('*'):
                            if file.suffix in ('.npz','.png'):
                                file.unlink()
                    cleaned = True
            time.sleep(.15)
    report = read(folder/'report.json')
    print(phase,proc.returncode,report.get('status'),report.get('error'),flush=True)
    assert (proc.returncode==130 and sent and report['status']=='cancelled') if stage else (
        proc.returncode==0 and report['status']=='completed')
    return report


def check(dst):
    old = BASE/'application-acceptance-07/B-ui-restart.rebuild3d'
    project = dst/'B.rebuild3d'
    def copy(src,target):
        if Path(src).relative_to(old).parts[0] in ('runs','models','images','thumbnails'):
            return os.link(src,target)
        return shutil.copy2(src,target)
    shutil.copytree(old,project,copy_function=copy,ignore=shutil.ignore_patterns('generation','cache'))
    (project/'cache').mkdir(exist_ok=True)
    original = sha(old/'project.json')
    assert sha(project/'project.json')==original
    first = run(dst,'cancel','fusion')
    job, = (project/'generation').iterdir()
    assert read(job/'state.json')['status']=='cancelled'
    assert read(job/'alignment/report.json')['modelSize']==518
    assert sha(project/'project.json')==original and sha(old/'project.json')==original
    old_sha = sha(Path(first['beforeModelPath']))
    assert old_sha == sha(BASE/'application-acceptance-07/B-candidate11.usdz')
    shutil.copyfile(job/'state.json', dst/'cancel/state.json')
    shutil.copyfile(job/'events.jsonl',dst/'cancel/worker-events.jsonl')
    checks = {name:sha(job/'checkpoints'/(name+'.json')) for name in ['prepare','inference','alignment']}
    second = run(dst,'resume')
    assert second['pid']!=first['pid'] and second['runtimeManifestSHA256']==first['runtimeManifestSHA256']
    assert second['savedResultReopenedByProjectStore']
    assert old_sha==sha(Path(first['beforeModelPath'])) and sha(old/'project.json')==original
    assert all(sha(job/'checkpoints'/(k+'.json'))==v for k,v in checks.items())
    events = [json.loads(line) for line in (job/'events.jsonl').read_text().splitlines()]
    reused = [e['stage'] for e in events if e['event']=='stage-reused']
    assert reused==list(checks)
    companion = dst/'resume/recovered.rebuild3d-result'
    model = dst/'resume/recovered.usdz'
    assert sha(model)==second['afterModelSHA256']==second['exportedSHA256']==sha(job/'bundle/model.usdz')
    depth = read(companion/'bundle.json')['embeddedDepth']
    assert depth['used']==2 and depth['relativeScale'] and depth['mode']=='fuse'
    audit = dict(scope='Process-scoped sandbox, Swift coordinator, no GUI',manifest=original,
                 previousModel=old_sha,checkpoints=checks,reused=reused,area=depth['areaFraction'],
                 exportedSHA256=sha(model),profileSHA256=sha(OUT/'offline/offline.sb'))
    for cmd, path in [('inspect',project),('bundle',companion)]:
        audit[cmd]=subprocess.check_output([OUT/'probe',cmd,path],text=True).strip()
    print(audit)
    (dst/'verified.json').write_text(json.dumps(audit,indent=2))
    # Archive only this temporary test. Keep original v4 files and exported USDZ, plus reports.
    for base in [project,companion]:
        for f in base.rglob('*'):
            if f.is_file() and not f.is_symlink() and f.suffix.lower() in {
                '.npz','.png','.heic','.jpg','.jpeg','.usdz','.u8','.f32le','.glb','.ply','.usdc'}:
                assert f.resolve().is_relative_to(dst)
                f.unlink()
    assert sha(model)==audit['exportedSHA256'] and sha(old/'project.json')==original
    (dst/'retained.json').write_text(json.dumps(dict(model='resume/recovered.usdz',sha256=sha(model),
        note='Reduced after validation. Only the exported USDZ and evidence remain, not an openable project.')))


if __name__=='__main__':
    storage_budget.guard_entry(850)
    p=argparse.ArgumentParser()
    p.add_argument('number',type=int)
    args=p.parse_args()
    dst = OUT/f'Recovery{args.number:02d}'
    dst.mkdir()
    check(dst)
