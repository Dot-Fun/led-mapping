#!/usr/bin/env bash
# Unified LED Mapping Studio server entrypoint (used by macOS LaunchAgent & Dock launcher).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${LEDMAP_PORT:-8780}"

export PATH="$HOME/.local/bin:$HOME/.homebrew/bin:$HOME/.homebrew/sbin:/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/Applications/Tailscale.app/Contents/MacOS:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
unset LEDMAP_PUBLIC_ORIGIN

# Build web/dist automatically on first launch if missing
if [[ ! -f "$ROOT_DIR/web/dist/index.html" ]]; then
  echo "[run-server] web/dist missing; building Studio UI..."
  (cd "$ROOT_DIR/web" && npm run build)
fi

# On cold boot right after macOS login, give Tailscale a few seconds to come up
TS_READY=0
for _ in {1..16}; do
  if tailscale status >/dev/null 2>&1 || { [[ -S /var/run/tailscaled.socket ]] && tailscale --socket=/var/run/tailscaled.socket status >/dev/null 2>&1; }; then
    TS_READY=1
    break
  fi
  sleep 0.5
done

if [[ "$TS_READY" == "1" ]]; then
  echo "[run-server] Starting Studio via serve-tailnet.sh --lan-cam on :$PORT"
  exec "$ROOT_DIR/scripts/serve-tailnet.sh" --lan-cam
else
  echo "[run-server] Tailscale not connected; starting loopback Studio on 127.0.0.1:$PORT"
  cd "$ROOT_DIR/host"
  export LEDMAP_DISABLE_HTTPS=0
  export LEDMAP_HTTPS_BIND_HOST="${LEDMAP_HTTPS_BIND_HOST:-0.0.0.0}"
  exec uv run uvicorn ledmap.api.server:app --host 127.0.0.1 --port "$PORT"
fi
