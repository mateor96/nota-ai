#!/bin/bash
# Build "Nota Recorder.app" into macos/build, or install it with --install.
#
# macOS ties the microphone and computer-audio permissions to the app's
# signature. With an Apple Development certificate in the keychain they
# survive a rebuild; with an ad-hoc signature macOS asks again after each one.
#
# NOTA_CONFIGURATION=debug builds with the switches for development.
set -euo pipefail
cd "$(dirname "$0")"

app="build/Nota Recorder.app"
configuration="${NOTA_CONFIGURATION:-release}"
swift build -c "$configuration" --product NotaRecorder
binary="$(swift build -c "$configuration" --show-bin-path)/NotaRecorder"

rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$binary" "$app/Contents/MacOS/NotaRecorder"
cp Info.plist "$app/Contents/Info.plist"
for key in NSMicrophoneUsageDescription NSAudioCaptureUsageDescription; do
    plutil -extract "$key" raw "$app/Contents/Info.plist" >/dev/null \
        || { echo "Info.plist lacks $key" >&2; exit 1; }
done

# So that the app can start the server from the menu bar, where there is no
# shell PATH: this checkout, and where uv and ffmpeg are.
search_path="/usr/bin:/bin:/usr/sbin:/sbin"
for tool in ffmpeg uv; do
    found="$(command -v "$tool")" || { echo "$tool not found; see the README" >&2; exit 1; }
    search_path="$(dirname "$found"):$search_path"
done
plutil -insert NotaServerDirectory -string "$(cd .. && pwd)" "$app/Contents/Info.plist"
plutil -insert NotaServerPath -string "$search_path" "$app/Contents/Info.plist"

identity="${NOTA_SIGN_IDENTITY:-$(security find-identity -v -p codesigning | awk '/Apple Development/ {print $2; exit}')}"
if [ -z "$identity" ]; then
    echo "No Apple Development certificate found: signing ad hoc." >&2
    identity="-"
fi
codesign --force --sign "$identity" "$app"
codesign --verify --strict "$app"

if [ "${1:-}" = "--install" ]; then
    target="$HOME/Applications/Nota Recorder.app"
    mkdir -p "$HOME/Applications"
    rm -rf "$target"
    ditto "$app" "$target"
    app="$target"
fi
echo "$app"
