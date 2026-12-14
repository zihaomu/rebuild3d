#!/bin/bash
# Continue serial acceptance after the 12 A/B runs. Record every outcome, including failures.
set -u
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
D="$PWD/build/v5-depth"
R="$PWD/build/v4-quantization/runtime-candidate-12"
P="$R/python/bin/python3.12"
V="$D/runtime"
failures=0
run_step() {
    printf '%s %s\n' "$(date '+%T')" "$*"
    "$@"
    local code=$?
    printf 'status %d\n' "$code"
    if [[ "$code" != 0 ]]; then failures=$((failures+1)); fi
}
for key in A B; do
    if [[ ! -f "$D/measurements/$key-off-3/retained.json" || ! -f "$D/measurements/$key-fuse-3/retained.json" ]]; then
        echo "Missing $key repetitions" >&2
        exit 1
    fi
done
run_step "$P" -B scripts/v5/summarize.py A B
run_step "$P" -B scripts/v5/measure.py --withhold-first "$V" I-off-1 I-fuse-1
run_step "$P" -B scripts/v5/summarize.py --gallery I
run_step "$P" -B scripts/v5/measure.py "$V" I-fuse-2
run_step "$P" -B scripts/v5/equivalence.py I-off-1 I-fuse-1 I-fuse-2
run_step "$P" -B scripts/v5/measure.py "$R" A-off-4 B-off-4
run_step "$P" -B scripts/v5/measure.py "$V" B-analyze-1
run_step "$P" -B scripts/v5/measure.py --reject-calibration "$V" B-fuse-5
run_step "$P" -B scripts/v5/equivalence.py A-off-1 A-off-4
run_step "$P" -B scripts/v5/equivalence.py B-off-1 B-off-4 B-analyze-1 B-fuse-5
for set in H J; do
    run_step "$P" -B scripts/v5/measure.py "$R" "$set-off-1"
    run_step "$P" -B scripts/v5/measure.py "$V" "$set-fuse-1"
    run_step "$P" -B scripts/v5/equivalence.py "$set-off-1" "$set-fuse-1"
    run_step "$P" -B scripts/v5/summarize.py "$set"
done
run_step "$P" -B scripts/v5/stability.py A B
if (( failures )); then
    printf '%d checks failed. Keep failed records for diagnosis.\n' "$failures" >&2
    exit 1
fi
