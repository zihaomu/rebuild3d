#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B scripts/v4/storage_budget.py --reserve-mib 128 -- /bin/bash "$0"
fi
target="$PWD/build/v5-depth/app-check"
mkdir "$target"
swiftc -swift-version 6 -parse-as-library -module-name Rebuild3DCore -emit-library -static \
    -emit-module -emit-module-path "$target/Rebuild3DCore.swiftmodule" \
    Sources/Rebuild3DCore/*.swift -o "$target/libRebuild3DCore.a"
swiftc -swift-version 6 -parse-as-library -I "$target" -L "$target" -lRebuild3DCore \
    Sources/Rebuild3DApp/AppModel.swift scripts/v5/verify-app-model.swift -o "$target/verify"
ln -s "$PWD/build/v5-depth/离线 测试/Rebuild3D v5.app/Contents/Resources/GenerationRuntime" \
    "$target/GenerationRuntime"
