"""Verify the controlled retry before reducing its disposable test directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from freeze import ROOT, OUT, sha
from review import review

sys.path.insert(0,str(ROOT/'scripts/v4'))
import storage_budget


def read(path):
    return json.loads(path.read_text())


def audit(root):
    report = read(root/'check.json')
    assert report['pass'] and set(report['attempts']) == {'518','392'}
    project = root/'B.rebuild3d'
    job = project/'generation'/report['attempts']['392']['job']
    saved = read(root/'out/report.json')
    models = [root/'out/recovered.usdz', Path(saved['afterModelPath']), job/'bundle/model.usdz']
    bundle = root/'out/recovered.rebuild3d-result'
    checks = {}
    for cmd, path in [('inspect', project), ('bundle', bundle)]:
        checks[cmd] = subprocess.check_output([OUT/'probe', cmd, path], text=True).strip()
    assert len({sha(path) for path in models} | {saved['afterModelSHA256'],saved['exportedSHA256']}) == 1
    assert read(bundle/'bundle.json') == read(job/'bundle/bundle.json')
    mapping = read(job/'alignment/report.json')
    assert mapping['modelSize'] == 392
    for row in mapping['photos']:
        if row.get('evidence'):
            with np.load(job/'alignment'/row['evidence']) as arrays:
                assert arrays['weight'].shape == (392,392)
    if not (root/'review/review.json').is_file():
        review(job,root,OUT/'runtime')
    assert read(root/'review/review.json')['modelSHA256'] == saved['afterModelSHA256']
    tiles = [cv2.resize(cv2.imread(str(root/f'review/{i}-{style}.png')), (170,170),
                        interpolation=cv2.INTER_AREA) for i in range(19) for style in ['color','clay']]
    tiles += [np.zeros_like(tiles[0])]*2
    gallery = np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,40,8)])
    assert cv2.imwrite(str(root/'review.jpg'), gallery)
    print(checks)
    (root/'audit.json').write_text(json.dumps(checks,indent=2))
    if args.reduce:
        # Keep the tested USDZ and records. Never follow a link or remove a pre-existing v4 file.
        for base in [project, bundle]:
            for f in base.rglob('*'):
                if f.is_file() and not f.is_symlink() and f.suffix.lower() in {
                    '.npz','.png','.heic','.jpg','.jpeg','.usdz','.u8','.f32le','.glb','.ply','.usdc'}:
                    assert f.resolve().is_relative_to(root)
                    f.unlink()
        assert sha(models[0])==saved['afterModelSHA256']
        (root/'retained.json').write_text(json.dumps(dict(model='out/recovered.usdz',sha256=sha(models[0]),
            note='Reduced after validation. Only the exported USDZ and evidence remain, not an openable project.')))


if __name__=='__main__':
    storage_budget.guard_entry(32)
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--reduce',action='store_true')
    args=p.parse_args()
    assert args.name.startswith('Retry') and args.name[5:].isdigit()
    root = OUT/args.name
    assert root.resolve().parent==OUT.resolve() and not root.is_symlink()
    audit(root)
