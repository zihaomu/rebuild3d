"""Ignore ZIP metadata; compare numerical buffers, face IDs and lossless texture bytes."""
import json
import sys
from freeze import OUT

def load(label):
    return json.loads((OUT/'measurements'/label/'quality.json').read_text())

labels = sys.argv[1:]
base = load(labels[0])
matched = True
for label in labels[1:]:
    case = load(label)
    assert case['depth'].get('used',0) == 0
    checks = {key: value == case['hashes'][key] for key, value in base['hashes'].items() if key != 'model.usdz'}
    result = dict(base=labels[0], other=label, equal=all(checks.values()), checks=checks)
    matched &= result['equal']
    print(label,checks)
    (OUT/'measurements'/label/'equivalence.json').write_text(json.dumps(result,indent=2))
if not matched:
    raise SystemExit('Control mismatch. Inspect equivalence.json before continuing.')
