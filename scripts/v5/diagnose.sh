#!/bin/bash
# Run one set at a time. Keep RGB working files, not the disposable 24 MP PNG cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B scripts/v4/storage_budget.py --reserve-mib 550 -- /bin/bash "$0" "$@"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Runtime" HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
seed="$PWD/build/v4-quantization/runtime-candidate-12"
for label in "$@"; do
    [[ "$label" =~ ^[AB]$ ]] || exit 1
    setdir="build/v5-depth/$label"
    if [[ ! -f "$setdir/inputs/dataset.json" ]]; then
        .build/release/rebuild3d-native-worker prepare "$setdir/photos.json" "$setdir/inputs" > "$setdir/prepare.log"
        # Only generated lossless conversions are discarded after a successful diagnostic preparation.
        rm "$setdir"/inputs/images-full/*.png
    fi
    for size in 518 392; do
        if [[ ! -f "$setdir/infer-$size/cameras.json" ]]; then
            "$seed/python/bin/python3.12" -B -m rebuild3d_worker.infer "$setdir/inputs" "$setdir/infer-$size" \
                --repo "$seed/vggt" --weights "$seed/models/vggt-1b.safetensors" --size "$size" \
                --max-memory-gib 10.5 > "$setdir/infer-$size.log" 2>&1
        fi
    done
done
