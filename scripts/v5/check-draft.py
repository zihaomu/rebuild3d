"""Import a v2 result into a new photo identity set and publish an isolated draft."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

from freeze import OUT, ROOT, sha
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget

storage_budget.guard_entry(480)
report = {}
bundle, = (OUT/'AppModel01').glob('*.rebuild3d-result')
photos = [Path(p['sourcePath']) for p in json.loads((OUT/'B/photos.json').read_text())]
original = sha(bundle/'model.usdz')


def probe(*args):
    return subprocess.check_output([OUT/'probe',*args],text=True).strip()


with tempfile.TemporaryDirectory(dir=OUT) as tmp:
    d = Path(tmp)
    root = d/'测试 草稿'
    root.mkdir()
    draft = root/(str(uuid.uuid4())+'.rebuild3d')
    assert len(photos)==7 and photos[0].name=='IMG_4503.HEIC'
    probe('create',draft,*photos[1:])
    report['import'] = probe('import-result',draft,bundle)
    dest = d/'保存 重开.rebuild3d'
    probe('save-draft',draft,dest)
    report['reopen'] = probe('inspect',dest)
    assert original in report['reopen']
    project = json.loads((dest/'project.json').read_text())
    depth = project['model']['approximation']['embeddedDepth']
    assert depth['used']==1 and len(depth['photos'])==6
    assert set(p['sourceSHA256'] for p in depth['photos'])==set(p['metadata']['contentSHA256'] for p in project['photos'])
    assert not set(p['photoID'] for p in depth['photos']) & set(p['id'] for p in project['photos'])
    report['matchesByDigestDespiteChangedID']=True
    wrong = root/(str(uuid.uuid4())+'.rebuild3d')
    probe('create',wrong,*photos[:-1])
    before = sha(wrong/'project.json')
    proc = subprocess.run([OUT/'probe','import-result',wrong,bundle],capture_output=True,text=True)
    assert proc.returncode and 'different photos' in proc.stderr and sha(wrong/'project.json')==before
    report['differentInputsRefusedBeforeCommit']=True
    assert sha(bundle/'model.usdz')==original
print(report)
(OUT/'draft-check.json').write_text(json.dumps(report,indent=2))
