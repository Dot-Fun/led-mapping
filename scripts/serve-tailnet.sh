#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${LEDMAP_PORT:-8780}"

if ! tailscale ip -4 >/dev/null 2>&1; then
  echo "Tailscale is not connected. Log in with the Tailscale app, then retry." >&2
  exit 1
fi

export LEDMAP_DISABLE_HTTPS=1
cd "$ROOT_DIR/host"
uv run uvicorn ledmap.api.server:app --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

for _ in {1..50}; do
  if curl --fail --silent "http://127.0.0.1:$PORT/api/status" >/dev/null; then
    tailscale serve --bg "$PORT"
    echo "LED Mapping is available at the HTTPS URL above; backend is loopback-only."
    wait "$SERVER_PID"
    exit $?
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    wait "$SERVER_PID"
  fi
  sleep 0.2
done

echo "LED Mapping did not become ready on 127.0.0.1:$PORT." >&2
exit 1
