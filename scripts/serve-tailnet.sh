#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${LEDMAP_PORT:-8780}"
LAN_CAM="${LEDMAP_LAN_CAM:-0}"

for arg in "$@"; do
  case "$arg" in
    --lan-cam) LAN_CAM=1 ;;
    *)
      echo "Usage: $0 [--lan-cam]" >&2
      exit 2
      ;;
  esac
done

TS_SOCKET=""
if ! tailscale status >/dev/null 2>&1; then
  if [[ -S /var/run/tailscaled.socket ]] && tailscale --socket=/var/run/tailscaled.socket status >/dev/null 2>&1; then
    TS_SOCKET="/var/run/tailscaled.socket"
  else
    echo "Tailscale is not connected. Log in with the Tailscale app, then retry." >&2
    exit 1
  fi
fi

run_tailscale() {
  if [[ -n "$TS_SOCKET" ]]; then
    tailscale --socket="$TS_SOCKET" "$@"
  else
    tailscale "$@"
  fi
}

if [[ "$LAN_CAM" == "1" ]]; then
  export LEDMAP_DISABLE_HTTPS=0
  export LEDMAP_HTTPS_BIND_HOST="${LEDMAP_HTTPS_BIND_HOST:-0.0.0.0}"
else
  export LEDMAP_DISABLE_HTTPS=1
fi
cd "$ROOT_DIR/host"

if [[ -z "${LEDMAP_PUBLIC_ORIGIN:-}" ]]; then
  TS_DNS_NAME="$(
    run_tailscale status --json 2>/dev/null | uv run python -c '
import json, re, sys
raw = sys.stdin.read()
idx = raw.find("{")
if idx < 0:
    sys.exit(1)
data = json.loads(raw[idx:])
dns = str(((data.get("Self") or {}).get("DNSName")) or "").strip().rstrip(".").lower()
if len(dns) <= 253 and re.fullmatch(
    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+",
    dns,
    flags=re.ASCII,
):
    print(dns)
else:
    sys.exit(1)
' 2>/dev/null || true
  )"
  if [[ -n "$TS_DNS_NAME" ]]; then
    export LEDMAP_PUBLIC_ORIGIN="https://${TS_DNS_NAME}"
  else
    echo "Warning: could not derive Tailscale MagicDNS name; continuing without LEDMAP_PUBLIC_ORIGIN." >&2
  fi
fi

uv run uvicorn ledmap.api.server:app --host 127.0.0.1 --port "$PORT" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

for _ in {1..50}; do
  if curl --fail --silent "http://127.0.0.1:$PORT/api/status" >/dev/null; then
    run_tailscale serve --bg "$PORT"
    if [[ "$LAN_CAM" == "1" ]]; then
      echo "LED Mapping is available at the Tailnet HTTPS URL above (main HTTP is loopback-only; LAN Web Cam HTTPS active on :8443)."
    else
      echo "LED Mapping is available at the HTTPS URL above; backend is loopback-only."
    fi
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
