#!/usr/bin/env bash
# Build & install "LED Mapping Studio.app" in ~/Applications, optionally configure
# start-on-boot LaunchAgent (co.dotfun.led-mapping-studio) and pin it to the macOS Dock.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="LED Mapping Studio"
BUNDLE_ID="co.dotfun.led-mapping-studio"
AGENT_LABEL="co.dotfun.led-mapping-studio"
PORT="${LEDMAP_PORT:-8780}"
OPEN_MODE="native"
REMOTE_URL=""
CLIENT_URL=""
PIN_DOCK=1
INSTALL_BOOT_AGENT=1

for arg in "$@"; do
  case "$arg" in
    --no-dock) PIN_DOCK=0 ;;
    --no-boot) INSTALL_BOOT_AGENT=0 ;;
    --open-mode=native) OPEN_MODE="native" ;;
    --open-mode=app) OPEN_MODE="native" ;;
    --open-mode=browser) OPEN_MODE="browser" ;;
    --open-mode=chrome-app) OPEN_MODE="chrome-app" ;;
    --client-url=*)
      CLIENT_URL="${arg#--client-url=}"
      if [[ ! "$CLIENT_URL" =~ ^https?://[a-zA-Z0-9.-]+(:[0-9]+)?/?$ ]]; then
        echo "Provide a Studio HTTP(S) origin with --client-url." >&2
        exit 2
      fi
      INSTALL_BOOT_AGENT=0
      ;;
    --remote-url=*)
      REMOTE_URL="${arg#--remote-url=}"
      INSTALL_BOOT_AGENT=0
      ;;
    -h|--help)
      echo "Usage: $0 [--no-dock] [--no-boot] [--open-mode=native|browser|chrome-app] [--remote-url=https://<host> | --client-url=https://<host>]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--no-dock] [--no-boot] [--open-mode=native|browser|chrome-app] [--remote-url=https://<host> | --client-url=https://<host>]" >&2
      exit 2
      ;;
  esac
done

if [[ -n "$CLIENT_URL" && -n "$REMOTE_URL" ]]; then
  echo "Choose either --client-url or --remote-url." >&2
  exit 2
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This installer is macOS-only." >&2
  exit 1
fi

for tool in swiftc swift iconutil codesign; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Missing required macOS tool: $tool (install Xcode Command Line Tools)." >&2
    exit 1
  fi
done

# Ensure web/dist is built so :8780 serves the Studio UI immediately (skipped in remote-client mode)
if [[ -z "$REMOTE_URL$CLIENT_URL" && ! -f "$ROOT_DIR/web/dist/index.html" ]]; then
  echo "Building Studio web UI..."
  (cd "$ROOT_DIR/web" && npm run build)
fi

APP_DIR="$HOME/Applications/${APP_NAME}.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RES_DIR="$APP_DIR/Contents/Resources"
mkdir -p "$MACOS_DIR" "$RES_DIR"

echo "Compiling native macOS Studio app..."
swiftc -O \
  -framework AppKit \
  -framework WebKit \
  "$ROOT_DIR/macos-launcher/WindowHistory.swift" \
  "$ROOT_DIR/macos-launcher/StudioWindowController.swift" \
  "$ROOT_DIR/macos-launcher/LauncherMain.swift" \
  -o "$MACOS_DIR/.LEDMappingStudio.tmp"
mv -f "$MACOS_DIR/.LEDMappingStudio.tmp" "$MACOS_DIR/LEDMappingStudio"

echo "Rendering AppIcon.icns..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
ICONSET_DIR="$TMP_DIR/AppIcon.iconset"
swift "$ROOT_DIR/macos-launcher/RenderIcon.swift" "$ICONSET_DIR"
iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleExecutable</key>
  <string>LEDMappingStudio</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
  <key>LEDMapRepoRoot</key>
  <string>${ROOT_DIR}</string>
  <key>LEDMapPort</key>
  <integer>${PORT}</integer>
  <key>LEDMapOpenMode</key>
  <string>${OPEN_MODE}</string>
  <key>LEDMapClientURL</key>
  <string>${CLIENT_URL}</string>
  <key>LEDMapRemoteURL</key>
  <string>${REMOTE_URL}</string>
  <key>LEDMapLaunchAgentLabel</key>
  <string>${AGENT_LABEL}</string>
</dict>
</plist>
EOF

echo -n "APPL????" > "$APP_DIR/Contents/PkgInfo"

codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
touch "$APP_DIR"

# Register with LaunchServices so Finder / Spotlight / Dock pick up the icon immediately
LSREG="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [[ -x "$LSREG" ]]; then
  "$LSREG" -f "$APP_DIR" >/dev/null 2>&1 || true
fi

if [[ "$INSTALL_BOOT_AGENT" == "1" ]]; then
  PLIST_PATH="$HOME/Library/LaunchAgents/${AGENT_LABEL}.plist"
  LOG_PATH="$HOME/Library/Logs/led-mapping-studio.log"
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
  cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${AGENT_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>${ROOT_DIR}/scripts/run-server.sh</string>
  </array>
  <key>WorkingDirectory</key>
  <string>${ROOT_DIR}</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>${LOG_PATH}</string>
  <key>StandardErrorPath</key>
  <string>${LOG_PATH}</string>
  <key>ProcessType</key>
  <string>Interactive</string>
</dict>
</plist>
EOF
  echo "Installed LaunchAgent: $PLIST_PATH (start on boot enabled)"
fi

if [[ "$PIN_DOCK" == "1" ]]; then
  python3 - "$APP_DIR" "$APP_NAME" "$BUNDLE_ID" <<'PY'
import pathlib, plistlib, sys, urllib.parse

app_dir, app_name, bundle_id = sys.argv[1], sys.argv[2], sys.argv[3]
dock_plist = pathlib.Path.home() / "Library" / "Preferences" / "com.apple.dock.plist"
data = plistlib.loads(dock_plist.read_bytes())
apps = list(data.get("persistent-apps") or [])

target_url = "file://" + urllib.parse.quote(app_dir.rstrip("/") + "/")
already = False
for item in apps:
    td = item.get("tile-data") or {}
    fd = td.get("file-data") or {}
    if td.get("bundle-identifier") == bundle_id or fd.get("_CFURLString") == target_url:
        already = True
        break

if not already:
    apps.append(
        {
            "tile-type": "file-tile",
            "tile-data": {
                "file-label": app_name,
                "bundle-identifier": bundle_id,
                "file-type": 41,
                "file-data": {
                    "_CFURLString": target_url,
                    "_CFURLStringType": 15,
                },
            },
        }
    )
    data["persistent-apps"] = apps
    dock_plist.write_bytes(plistlib.dumps(data, fmt=plistlib.FMT_BINARY))
    print(f"Pinned {app_name} to Dock.")
else:
    print(f"{app_name} is already pinned to Dock.")
PY
  CACHE_DIR="$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true)"
  if [[ -n "$CACHE_DIR" ]]; then
    rm -rf "${CACHE_DIR}com.apple.dock.iconcache" "${CACHE_DIR}com.apple.iconservices"* 2>/dev/null || true
  fi
  killall Dock iconservicesagent >/dev/null 2>&1 || killall Dock >/dev/null 2>&1 || true
fi

echo "Installed: $APP_DIR"
