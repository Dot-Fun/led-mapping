#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${LEDMAP_BIND_HOST:-127.0.0.1}"
export LEDMAP_BIND_HOST="$HOST"

SIM_MODE=0
for arg in "$@"; do
  if [[ "$arg" == "--sim" ]]; then
    SIM_MODE=1
    export LEDMAP_SIMULATION=1
    export LEDMAP_DISABLE_HTTPS=1
  fi
done

if [[ "$SIM_MODE" -eq 0 && ! -x "$ROOT_DIR/macos-cam/.build/release/macos-cam" ]]; then
  echo "Building macos-cam..."
  (cd "$ROOT_DIR/macos-cam" && swift build -c release)
fi

trap 'kill 0' EXIT

echo "Starting host backend on http://$HOST:8780 ..."
(cd "$ROOT_DIR/host" && uv run uvicorn ledmap.api.server:app --host "$HOST" --port 8780) &

echo "Starting web studio on http://$HOST:5173 ..."
(cd "$ROOT_DIR/web" && npm run dev -- --host "$HOST") &

wait
