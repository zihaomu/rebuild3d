#!/usr/bin/env python3
"""Quality-only ablation: remove auxiliary planes from selected inputs before any analysis."""
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
config = json.loads((here/'withhold.json').read_text())
command, photos, folder = sys.argv[1:]
assert command == 'prepare'
subprocess.run([config['native'], *sys.argv[1:]], check=True)
dataset = Path(folder)/'dataset.json'
value = json.loads(dataset.read_text())
for i in config['excluded']:
    record = value['records'][i]
    aux = record['auxiliary']
    for key in ('map','valid'):
        if key in aux:
            path = Path(folder)/aux[key]['path']
            assert path.resolve().parent == (Path(folder)/'auxiliary').resolve()
            path.unlink()
    record['auxiliary'] = dict(photoID=record['id'], sourceSHA256=record['sourceSHA256'],
                               found=[], status='withheld', reason='independentRGBReview')
if config.get("rejectCalibration"):
    for record in value["records"]:
        record["auxiliary"]["calibration"] = None
        record["auxiliary"].pop("calibrationSHA256", None)
dataset.write_text(json.dumps(value, indent=2))
