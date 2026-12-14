#!/bin/bash
# Regression of the large-input route. The sparse fallback is tested independently.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B scripts/v4/storage_budget.py --reserve-mib 440 -- /bin/bash "$0" "$@"
fi
D="$PWD/build/v5-depth"
out="$D/Conventional$1"
[[ "$1" =~ ^[0-9]+$ ]]
mkdir "$out"
project="$out/鞋子 59.rebuild3d"
"$D/probe" create "$project" build/datasets/mcneel/source/Shoe-Photos/*.HEIC
# Cancel on any conventional failure before starting the separate sparse fallback.
"$D/recovery" "$project" "$D/runtime" "$out/store" "$out/run" > "$out/events.log" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    if grep -q 'Conventional reconstruction failed\|Conventional input capability exceeded' "$out/events.log"; then
        touch "$out/run/request-cancel"
    fi
    sleep 1
done
wait "$pid"
grep -q 'Automatic route: Object Capture' "$out/events.log"
[[ ! -e "$project/generation" ]]
"$D/probe" inspect "$project"
shasum -a 256 "$out/run/recovered.usdz"
