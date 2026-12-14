#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B scripts/v4/storage_budget.py --reserve-mib 360 -- /bin/bash "$0"
fi
export PYTHONPATH="$PWD/Runtime" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
D="$PWD/build/v5-depth"
V="$D/runtime"
P="$V/python/bin/python3.12"
I="$D/I"
if [[ ! -e "$I/inputs" ]]; then
    "$P" -B "$D/measurements/I-fuse-1-ablation/prepare" prepare "$I/photos.json" "$I/inputs" > "$I/prepare.log"
    rm "$I"/inputs/images-full/*.png
fi
if [[ ! -e "$I/infer-518" ]]; then
    "$P" -B -m rebuild3d_worker.infer "$I/inputs" "$I/infer-518" --size 518 --max-memory-gib 10.5 \
        --weights "$V/models/vggt-1b.safetensors" --repo "$V/vggt" > "$I/infer-518.log" 2>&1
fi
"$P" -B - <<'PY'
import hashlib, json, numpy as np
from pathlib import Path
d=Path('build/v5-depth')
previous=json.loads((d/'measurements/I-fuse-1/quality.json').read_text())
assert previous['withholdFirst'] and not previous['rejectCalibration']
rows=json.loads((d/'I/inputs/dataset.json').read_text())['records']
assert rows[0]['auxiliary']['status']=='withheld' and sum(bool(r['auxiliary']['found']) for r in rows)==7
with np.load(d/'I/infer-518/predictions.npz') as p:
    assert previous['hashes']['inference/predictions.npz']=={k:hashlib.sha256(p[k].tobytes()).hexdigest() for k in p.files}
PY
# Run with the parent monitor in place.
exec "$P" -B scripts/v5/stability.py I
