#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../macos-audio"
app=.build/StudioAudio.app
mkdir -p "$app/Contents/MacOS"
cp Info.plist "$app/Contents/"
swiftc -O -target "$(uname -m)-apple-macosx15.0" Meter.swift main.swift -o .build/StudioAudio
mv -f .build/StudioAudio "$app/Contents/MacOS/StudioAudio"
codesign --force --sign "${AUDIO_SIGN_IDENTITY:--}" "$app"
codesign --verify --strict "$app"
"$app/Contents/MacOS/StudioAudio" --self-test
