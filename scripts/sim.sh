#!/usr/bin/env bash
# Zero-hardware Simulation Mode launcher for developing & previewing 3D LED modes on any Mac/Linux laptop.
# Usage: ./scripts/sim.sh [optional-scene.ledscene.zip]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${LEDMAP_BIND_HOST:-127.0.0.1}"
PORT="${LEDMAP_PORT:-8780}"

export LEDMAP_BIND_HOST="$HOST"
export LEDMAP_SIMULATION=1
export LEDMAP_DISABLE_HTTPS=1

if [[ $# -ge 1 && -n "${1:-}" ]]; then
  SCENE_ARG="$1"
  if [[ ! -f "$SCENE_ARG" ]]; then
    echo "Scene file not found: $SCENE_ARG" >&2
    exit 1
  fi
  export LEDMAP_SIM_IMPORT_PATH="$(cd "$(dirname "$SCENE_ARG")" && pwd)/$(basename "$SCENE_ARG")"
  echo "Auto-importing scene bundle: $LEDMAP_SIM_IMPORT_PATH"
fi

if [[ ! -d "$ROOT_DIR/web/dist" ]]; then
  echo "Building web UI bundle (one-time)..."
  (cd "$ROOT_DIR/web" && npm install && npm run build)
fi

echo "Starting LED Mapping Studio in SIMULATION MODE (zero UDP / WLED network traffic)"
echo "Open: http://$HOST:$PORT"
exec bash -c "cd '$ROOT_DIR/host' && exec uv run uvicorn ledmap.api.server:app --host '$HOST' --port '$PORT'"
