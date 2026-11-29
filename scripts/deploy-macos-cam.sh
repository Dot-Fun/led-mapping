#!/usr/bin/env bash
set -euo pipefail

HOST=""
PORT="8781"
HEADLESS=0

for arg in "$@"; do
  case "$arg" in
    --headless|--no-preview|--no-view)
      HEADLESS=1
      ;;
    -h|--help)
      echo "Usage: $0 <ssh-host> [port] [--headless]"
      echo "Example: $0 sb1 8781"
      echo ""
      echo "Deploys macos-cam to a remote Mac, starts the HTTP camera bridge,"
      echo "and opens a live Camera View window on the remote Mac's desktop"
      echo "(pass --headless to skip opening the desktop camera view)."
      exit 0
      ;;
    *)
      if [[ -z "$HOST" ]]; then
        HOST="$arg"
      elif [[ "$arg" =~ ^[0-9]+$ ]]; then
        PORT="$arg"
      else
        echo "Unknown argument: $arg" >&2
        echo "Usage: $0 <ssh-host> [port] [--headless]" >&2
        exit 1
      fi
      ;;
  esac
done

if [[ -z "$HOST" ]]; then
  echo "Usage: $0 <ssh-host> [port] [--headless]"
  echo "Example: $0 sb1"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/macos-cam/.build/release/macos-cam"

echo "Building macos-cam release binary..."
(cd "$ROOT_DIR/macos-cam" && swift build -c release)

echo "Copying macos-cam to $HOST:~/ledmap-macos-cam ..."
scp -q "$BIN" "$HOST:~/ledmap-macos-cam.tmp"
ssh "$HOST" "chmod +x ~/ledmap-macos-cam.tmp && mv -f ~/ledmap-macos-cam.tmp ~/ledmap-macos-cam"

AUTH=$(ssh "$HOST" 'swift -e "import AVFoundation; print(AVCaptureDevice.authorizationStatus(for: .video).rawValue)"' 2>/dev/null || echo "0")
TS_IP=$(ssh "$HOST" 'tailscale ip -4 2>/dev/null || ipconfig getifaddr en0 2>/dev/null || echo ""')
ALREADY_LIVE=$(ssh "$HOST" "curl -fsS http://127.0.0.1:${PORT}/health >/dev/null 2>&1 && echo 1 || echo 0")

launch_remote_viewer() {
  local viewer_host="${1:-127.0.0.1}"
  if [[ "$HEADLESS" == "1" ]]; then
    echo "Skipping desktop Camera View window (--headless requested)."
    return 0
  fi
  ssh "$HOST" bash -s -- "$PORT" "$viewer_host" <<'VIEWER_EOF'
set -euo pipefail
PORT="$1"
VIEWER_HOST="$2"
UID_NUM="$(id -u)"
LABEL="com.ledmapping.macos-cam-view"
PLIST="/tmp/${LABEL}.${UID_NUM}.plist"

launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
pkill -f '[l]edmap-macos-cam --viewer' 2>/dev/null || true
sleep 0.2

if launchctl print "gui/${UID_NUM}" >/dev/null 2>&1; then
  cat > "$PLIST" <<PLIST_EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${HOME}/ledmap-macos-cam</string>
    <string>--viewer</string>
    <string>http://${VIEWER_HOST}:${PORT}</string>
  </array>
  <key>LimitLoadToSessionType</key>
  <string>Aqua</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <false/>
  <key>StandardOutPath</key>
  <string>/tmp/ledmap-macos-cam-view.log</string>
  <key>StandardErrorPath</key>
  <string>/tmp/ledmap-macos-cam-view.log</string>
</dict>
</plist>
PLIST_EOF
  chmod 600 "$PLIST"

  if launchctl bootstrap "gui/${UID_NUM}" "$PLIST" 2>/dev/null; then
    echo "Started native Camera View window on remote desktop."
  elif open "http://${VIEWER_HOST}:${PORT}/" 2>/dev/null; then
    echo "Opened browser Camera View at http://${VIEWER_HOST}:${PORT}/ on remote desktop."
  else
    echo "NOTE: Could not open local desktop window; open http://${VIEWER_HOST}:${PORT}/ on the remote Mac."
  fi
else
  echo "NOTE: No active desktop GUI session on remote Mac; running headless."
fi
VIEWER_EOF
}

echo "Deployed ~/ledmap-macos-cam to $HOST (IP: ${TS_IP:-unknown}, ssh camera auth rawValue=$AUTH, bridge live=$ALREADY_LIVE)."

if [[ "$AUTH" == "3" ]]; then
  if [[ -z "$TS_IP" ]]; then
    echo "No Tailscale or LAN address found on $HOST; refusing to expose the camera bridge on every interface." >&2
    exit 1
  fi
  echo "Starting ~/ledmap-macos-cam on $HOST:$PORT ..."
  ssh "$HOST" bash -s -- "$PORT" "$TS_IP" <<'START_EOF'
set -euo pipefail
PORT="$1"
BIND_HOST="$2"
UID_NUM="$(id -u)"
launchctl bootout "gui/${UID_NUM}/com.ledmapping.macos-cam-view" 2>/dev/null || true
pkill -f '[l]edmap-macos-cam' 2>/dev/null || true
sleep 0.3

nohup "$HOME/ledmap-macos-cam" --port "$PORT" --bind "$BIND_HOST" --headless >/tmp/ledmap-macos-cam.log 2>&1 </dev/null &

for _ in $(seq 1 30); do
  if curl -fsS "http://${BIND_HOST}:${PORT}/health" >/dev/null 2>&1; then
    exit 0
  fi
  sleep 0.15
done
echo "WARNING: macos-cam did not answer /health on :${PORT}; check /tmp/ledmap-macos-cam.log on remote host." >&2
exit 1
START_EOF
  launch_remote_viewer "$TS_IP"
  echo "Live devices on $HOST:"
  curl -s "http://${TS_IP:-$HOST}:$PORT/devices" | head -c 400; echo ""
  echo "Camera view URL: http://${TS_IP:-$HOST}:$PORT/"
elif [[ "$ALREADY_LIVE" == "1" ]]; then
  echo "Existing camera bridge on $HOST:$PORT is already running (keeping its desktop TCC camera permission)."
  launch_remote_viewer
  echo "Live devices on $HOST:"
  curl -s "http://${TS_IP:-$HOST}:$PORT/devices" | head -c 400; echo ""
  echo "Camera view URL: http://${TS_IP:-$HOST}:$PORT/"
else
  echo ""
  echo "NOTE: Camera permission on $HOST is not yet granted for SSH (rawValue=$AUTH) and no bridge is running on :$PORT."
  echo "Open Terminal once on $HOST's desktop and run:"
  echo "  ~/ledmap-macos-cam --port $PORT"
  echo "Click 'Allow' on the macOS Camera permission prompt — the live Camera View window opens automatically!"
  if [[ -n "$TS_IP" ]]; then
    echo "Or add directly in the Studio Camera Fleet tab: http://$TS_IP:$PORT"
  fi
fi
