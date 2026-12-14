"""One payload per v5 benchmark result. Preserve every original USDZ byte via timestamp deltas."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from freeze import ROOT, OUT, sha
sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget


def restore(folder, dst):
    record = json.loads((folder/'timestamp-delta.json').read_text())
    data = bytearray((folder/'model.usdz').read_bytes())
    assert hashlib.sha256(data).hexdigest() == record["representativeSHA256"]
    for i, value in record['originalBytes']:
        data[i] = value
    assert hashlib.sha256(data).hexdigest() == record['originalSHA256']
    with dst.open('xb') as f:
        f.write(data)


def compact():
    import numpy as np
    root = OUT/'measurements'
    groups = defaultdict(list)
    for summary in sorted(root.glob('*/retained.json')):
        path = summary.parent/'model.usdz'
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Unexpected file path')
        digest = sha(path)
        delta = path.parent/'timestamp-delta.json'
        expected = json.loads(summary.read_text())['modelSHA256']
        if delta.exists():
            assert digest == json.loads(delta.read_text())['representativeSHA256']
            continue
        storage_budget.verify_usdz(path, expected, sha)
        with zipfile.ZipFile(path) as z:
            key = tuple((e.filename, e.file_size, e.CRC) for e in z.infolist())
            if not key or len(key)!=2:
                continue
            allowed = {e.header_offset+i for e in z.infolist() for i in range(10,14)}
            center = z.start_dir
            for e in z.infolist():
                allowed.update(range(center+12, center+16))
                center += 46+len(e.filename.encode())+len(e.extra)+len(e.comment)
        if not groups[key]:
            groups[key].append(path)
            continue
        original = groups[key][0]
        raw = np.fromfile(path,'u1')
        common = np.fromfile(original,'u1')
        if raw.shape!=common.shape:
            continue
        diff = np.flatnonzero(raw != common)
        if not set(diff).issubset(allowed) or path.samefile(original):
            continue
        record=dict(originalSHA256=digest, representativeSHA256=sha(original),
                    representative=original.parent.name,
                    originalBytes=[[int(i),int(raw[i])] for i in diff])
        common[diff] = raw[diff]
        assert hashlib.sha256(common.tobytes()).hexdigest()==digest
        temp = path.parent/'shared.tmp'
        os.link(original,temp)
        with delta.open('x') as f:
            json.dump(record, f, indent=2)
        temp.replace(path)
        check = path.parent/'restore-test.usdz'
        restore(path.parent,check)
        assert sha(check)==digest
        check.unlink()
        print(path.parent.name,'shares',original.parent.name,len(diff),'timestamp bytes',flush=True)


if __name__=='__main__':
    storage_budget.guard_entry(48)
    p=argparse.ArgumentParser()
    p.add_argument('--restore',type=Path,nargs=2,metavar=('FOLDER','NEW_FILE'))
    a=p.parse_args()
    if a.restore:
        restore(*a.restore)
    else:
        compact()
