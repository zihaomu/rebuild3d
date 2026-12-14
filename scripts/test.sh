#!/bin/bash
set -euo pipefail
if [[ "${REBUILD3D_STORAGE_MONITOR:-}" != "$PPID" ]]; then
    exec python3 -B "$(dirname "$0")/v4/storage_budget.py" --reserve-mib 512 -- /bin/bash "$0" "$@"
fi
cd "$(dirname "$0")/.."

developer_dir="$(xcode-select -p)"
frameworks="$developer_dir/Library/Developer/Frameworks"
runtime="$developer_dir/Library/Developer/usr/lib"
if [[ -d "$frameworks/Testing.framework" && -f "$runtime/lib_TestingInterop.dylib" ]]; then
    # Command Line Tools ship Swift Testing outside SwiftPM's default framework search path.
    swift test --disable-xctest \
        -Xswiftc -F -Xswiftc "$frameworks" \
        -Xlinker -rpath -Xlinker "$frameworks" \
        -Xlinker -rpath -Xlinker "$runtime" "$@"
else
    swift test --disable-xctest "$@"
fi
