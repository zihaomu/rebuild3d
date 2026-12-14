#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D="$PWD/build/v5-depth"
P="$D/runtime/python/bin/python3.12"
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B scripts/v4/storage_budget.py --reserve-mib 128 -- /bin/bash "$0" "$@"
fi
swiftc -swift-version 6 -parse-as-library -O Sources/Rebuild3DCore/*.swift scripts/v5/probe.swift -o "$D/probe"
swiftc -swift-version 6 -parse-as-library -O Sources/Rebuild3DCore/*.swift scripts/v4/probe-generation-recovery.swift -o "$D/recovery"
"$P" -B scripts/v4/build-resource-retry-probe.py "$D/retry-build"
