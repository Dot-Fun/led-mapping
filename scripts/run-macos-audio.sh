#!/bin/bash
# Launch Services gives StudioAudio its own privacy prompts, even under a hardened host.
set -eu
app="$(cd "$(dirname "$0")/.." && pwd)/macos-audio/.build/StudioAudio.app"
pipes="$(mktemp -d)"
cleanup() {
  if [[ -n "${sender:-}" ]]; then kill "$sender" 2>/dev/null || true; fi
  if [[ -n "${receiver:-}" ]]; then kill "$receiver" 2>/dev/null || true; fi
  if [[ -n "${launcher:-}" ]]; then kill "$launcher" 2>/dev/null || true; fi
  rm -f "$pipes/commands" "$pipes/levels"
  rmdir "$pipes"
}
trap cleanup EXIT
trap 'exit 1' TERM INT HUP
mkfifo "$pipes/commands" "$pipes/levels"
# open requires paths. Keep both directions private and forward EOF on host shutdown.
exec 3<&0
cat <&3 >"$pipes/commands" &
sender=$!
cat <"$pipes/levels" &
receiver=$!
open -n -g -W -i "$pipes/commands" -o "$pipes/levels" "$app" &
launcher=$!
wait "$launcher"
