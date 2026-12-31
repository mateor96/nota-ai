#!/bin/bash
# Run the recorder's tests. With only the Command Line Tools installed (no
# Xcode), SwiftPM does not find the Testing framework that ships with them.
set -euo pipefail
cd "$(dirname "$0")"

tools="$(xcode-select -p)"
flags=()
if [ -d "$tools/Library/Developer/Frameworks/Testing.framework" ]; then
    frameworks="$tools/Library/Developer/Frameworks"
    flags=(-Xswiftc -F"$frameworks" -Xlinker -F"$frameworks"
           -Xlinker -rpath -Xlinker "$frameworks"
           -Xlinker -rpath -Xlinker "$tools/Library/Developer/usr/lib"
           -Xswiftc -plugin-path -Xswiftc "$tools/usr/lib/swift/host/plugins/testing")
fi
swift test --disable-xctest ${flags[@]+"${flags[@]}"} "$@"
