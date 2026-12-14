"""Validate frozen inputs, signed binaries, saved checks and the pre-registered P0 decision.

The numeric verdict can reject a candidate. It cannot substitute for a window
inspection or the predetermined human review of the finished models.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from freeze import ROOT, OUT, SEED, sha, inventory

sys.path.insert(0, str(ROOT/'scripts/v4'))
import storage_budget


def read(path):
    return json.loads(path.read_text())


def require(ok, step):
    if not ok:
        raise ValueError('Audit failed: '+step)


def verify_stored(root):
    counts = dict(models=0, timestampDeltas=0)
    for record in sorted(root.glob('*/retained.json')):
        folder = record.parent
        path = folder/'model.usdz'
        expected = read(record)['modelSHA256']
        require(read(folder/'benchmark.json')['reusedStageCount']==0, folder.name)
        require(read(folder/'quality.json')['hashes']['model.usdz']==expected, folder.name)
        diff = folder/'timestamp-delta.json'
        if diff.exists():
            delta = read(diff)
            require(sha(path)==delta['representativeSHA256'], folder.name)
            raw = bytearray(path.read_bytes())
            for i, byte in delta['originalBytes']:
                raw[i] = byte
            require(hashlib.sha256(raw).hexdigest()==expected==delta['originalSHA256'],folder.name)
            counts['timestampDeltas'] += 1
        else:
            storage_budget.verify_usdz(path, expected, sha)
        counts['models'] += 1
    return counts


def verify_sources():
    baseline = read(ROOT/'doc/v5-baseline.json')
    require(baseline==read(OUT/'baseline.json'), 'frozen baseline')
    require(inventory()==baseline['assets'], 'v4 candidate and results')
    for key in ('A','B','I','H','J','C59'):
        photos = read(OUT/key/'photos.json')
        for photo in photos:
            require(sha(Path(photo['sourcePath']))==photo['sourceSHA256'], photo['name'])
        if key in 'AB':
            expected = baseline['inputs'][key]
            require(sha(OUT/key/'scan.jsonl')==expected['scan'],key)
            require({p['name']:p['sourceSHA256'] for p in photos}==expected['sources'],key)
    app = OUT/'离线 测试/Rebuild3D v5.app'
    subprocess.run(['codesign','--verify','--strict',app],check=True)
    seed = app/'Contents/Resources/GenerationRuntime'
    config = read(OUT/'offline/configuration.json')
    require(sha(app/'Contents/MacOS/Rebuild3D')==config['binarySHA256'], 'application')
    require(sha(seed/'runtime.json')==config['runtimeManifestSHA256']==sha(OUT/'runtime/runtime.json'), 'runtime')
    weight = 'models/vggt-1b.safetensors'
    require((seed/weight).samefile(SEED/'Contents/Resources/GenerationRuntime'/weight), 'weight sharing')
    require(all(sha(f)==sha(seed/'worker/rebuild3d_worker'/f.name)
                for f in (ROOT/'Runtime/rebuild3d_worker').glob('*.py')), 'worker code')
    return dict(v4AssetsUnchanged=True,originalsUnchanged=True,sharedWeight=True,
                binary=config['binarySHA256'],runtime=config['runtimeManifestSHA256'])


def score(key, root):
    s = read(root/f'{key}-summary.json')
    if key in 'AB':
        require(s==read(ROOT/'doc/v5-资源与成品对照.json')[key], key+' published comparison')
    for mode in ('off','fuse'):
        require(len(s[mode]['samples'])==(3 if key in 'AB' else 1),key+' repeats')
        require(s[mode]['identicalMesh'], key+' repeated meshes')
        require(all(not r['reused'] for r in s[mode]['samples']), key+' fresh')
    delta = s['delta']
    a = s['fuse']['samples'][0]
    result = dict(secondsChange=delta['time'],physicalPeakChange=delta['peak'],
                  resourcesInBudget=delta['time']<=(.05 if key in 'HJ' else .30) and delta['peak']<=.10)
    if key in 'ABI':
        st = read(OUT/key/'sensitivity/result.json')
        require(st['analysisEquivalent'],key+' analyze')
        require(read(OUT/'footprint.json')[key]['geometryHashesMatched'], key+' verification')
        result.update(used=a['used'], areaFraction=a['mixed'],
                      participation=a['used']>0 and a['mixed']>=.001,
                      shapeImprovement=delta['shapeImprovement'],
                      shapeThresholdMet=delta['shapeImprovement']>=.10 and s['off']['meanManualDistance']>.25,
                      stabilityImprovement=st['relativeReduction'],
                      coverageInBudget=delta['minIouDelta']>=-.01 and delta['texels']>=-.01)
    return result


def main():
    root = OUT/'measurements'
    audit = verify_sources()
    audit.update(verify_stored(root))
    require(audit['models']>=23, 'missing measurements')
    eq = ['A-off-4','B-off-4','B-analyze-1','B-fuse-5','I-fuse-1','I-fuse-2','H-fuse-1','J-fuse-1']
    for label in eq:
        record = read(root/label/'equivalence.json')
        require(record['equal'] and all(record['checks'].values()),label)
    audit['equivalentControls'] = eq
    for folder, file in [('Retry01','check.json'),('Recovery01','verified.json')]:
        retained = read(OUT/folder/'retained.json')
        require(sha(OUT/folder/retained['model'])==retained['sha256'],folder)
        report = read(OUT/folder/file)
        if folder.startswith('Retry'):
            require(report['pass'] and report['attempts']['392']['used']==2, folder)
        else:
            require(report['reused']==['prepare','inference','alignment'],folder)
    app = OUT/'AppModel01'
    record = read(app/'relocation.json')
    require(record['tamperedPlaneRejected'] and record['projectBefore']==record['projectAfter'], 'move')
    require(read(app/'sources.json')['atlasMatches'], 'source atlas')
    subprocess.run([OUT/'probe','inspect',app/record['destination']],check=True,stdout=subprocess.DEVNULL)
    subprocess.run([OUT/'probe','bundle',app/'换图 验收.rebuild3d-result'],check=True,stdout=subprocess.DEVNULL)
    draft=read(OUT/'draft-check.json')
    require(draft['matchesByDigestDespiteChangedID'] and draft['differentInputsRefusedBeforeCommit'], 'draft')
    audit['draftReopened']=True
    audit['sourceViews']=read(app/'sources.json')
    audit['recoveredStages']=read(OUT/'Recovery01/verified.json')['reused']
    audit['retry']=read(OUT/'Retry01/check.json')['attempts']
    route=OUT/'Conventional01'
    actual=read(route/'audit.json')
    require(not actual['unresolved'] and sha(route/'run/recovered.usdz')==actual['modelSHA256'], 'native routing')
    audit['native59']=actual
    errors=[r['reason'] for r in read(OUT/'payload-fallback.json')['photos'] if r['detected']]
    require(errors==['badPlane','invalidPayload'], 'corrupt plane fallback')
    audit['payloadRejections']=errors
    data = {k:score(k,root) for k in 'ABIHJ'}
    audit['groups'] = data
    audit['allThreeContribute'] = all(data[k]['participation'] for k in 'ABI')
    audit['shapeThresholdMet'] = data['I']['shapeThresholdMet'] and any(data[k]['shapeThresholdMet'] for k in 'AB')
    audit['numericalGate'] = ('needs further review' if audit['allThreeContribute'] and audit['shapeThresholdMet']
        and all(v['resourcesInBudget'] and v.get('coverageInBudget',True) for v in data.values()) else 'failed')
    audit['scope'] = 'Integrity and numerical decision. Window observations and manual quality review recorded separately.'
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit['models'],audit['timestampDeltas'],audit['numericalGate'])


if __name__=='__main__':
    main()
