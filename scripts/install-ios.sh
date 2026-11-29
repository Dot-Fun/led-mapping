#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
IOS_DIR="$ROOT_DIR/ios-cam"
PROJECT="$IOS_DIR/LEDMapCam.xcodeproj"
SCHEME="LEDMapCam"
DERIVED_DATA="$IOS_DIR/.build/DerivedData"

TEAM_ID="${DEVELOPMENT_TEAM:-}"
BUNDLE_ID="${PRODUCT_BUNDLE_IDENTIFIER:-}"
DEVICE_ID="${IOS_DEVICE_ID:-}"
EXPORT_IPA=0
EXPORT_METHOD="development"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --team) TEAM_ID="$2"; shift 2 ;;
    --bundle-id) BUNDLE_ID="$2"; shift 2 ;;
    --device) DEVICE_ID="$2"; shift 2 ;;
    --export-ipa) EXPORT_IPA=1; shift ;;
    --method) EXPORT_METHOD="$2"; shift 2 ;; # development | ad-hoc | enterprise
    *) echo "Usage: $0 [--team <APPLE_TEAM_ID>] [--bundle-id <BUNDLE_ID>] [--device <UDID>] [--export-ipa] [--method development|ad-hoc|enterprise]"; exit 1 ;;
  esac
done

if [[ ! -d "$PROJECT" ]]; then
  echo "Generating Xcode project with xcodegen..."
  (cd "$IOS_DIR" && xcodegen generate)
fi

SIGN_FLAGS=(-allowProvisioningUpdates)
if [[ -n "$TEAM_ID" ]]; then
  SIGN_FLAGS+=(DEVELOPMENT_TEAM="$TEAM_ID")
fi
if [[ -n "$BUNDLE_ID" ]]; then
  SIGN_FLAGS+=(PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID")
fi

if [[ "$EXPORT_IPA" -eq 1 ]]; then
  ARCHIVE_PATH="$IOS_DIR/.build/LEDMapCam.xcarchive"
  EXPORT_DIR="$IOS_DIR/.build/export"
  EXPORT_PLIST="$IOS_DIR/.build/ExportOptions.plist"
  mkdir -p "$IOS_DIR/build" "$EXPORT_DIR"
  cat > "$EXPORT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>method</key>
  <string>${EXPORT_METHOD}</string>
  <key>signingStyle</key>
  <string>automatic</string>
  <key>compileBitcode</key>
  <false/>
</dict>
</plist>
EOF
  echo "Archiving LEDMapCam for IPA export (method=${EXPORT_METHOD})..."
  xcodebuild \
    -project "$PROJECT" \
    -scheme "$SCHEME" \
    -configuration Release \
    -destination "generic/platform=iOS" \
    -archivePath "$ARCHIVE_PATH" \
    "${SIGN_FLAGS[@]}" \
    archive
  xcodebuild \
    -exportArchive \
    -archivePath "$ARCHIVE_PATH" \
    -exportPath "$EXPORT_DIR" \
    -exportOptionsPlist "$EXPORT_PLIST" \
    "${SIGN_FLAGS[@]}"
  IPA_FILE="$(find "$EXPORT_DIR" -maxdepth 1 -name '*.ipa' | head -n 1)"
  if [[ -z "$IPA_FILE" ]]; then
    echo "Error: No .ipa produced in $EXPORT_DIR" >&2
    exit 1
  fi
  cp "$IPA_FILE" "$IOS_DIR/build/ledmap-cam.ipa"
  echo "Exported $IOS_DIR/build/ledmap-cam.ipa (ready for /install QR page!)"
  exit 0
fi

if [[ -z "$DEVICE_ID" ]]; then
  DEVICE_ID="$(xcrun devicectl list devices 2>/dev/null | awk '/connected|available/ {print $3; exit}' || true)"
fi

if [[ -n "$DEVICE_ID" ]]; then
  DEST="id=$DEVICE_ID"
else
  DEST="generic/platform=iOS"
fi

echo "Building LEDMapCam for destination: $DEST"
xcodebuild \
  -project "$PROJECT" \
  -scheme "$SCHEME" \
  -configuration Debug \
  -destination "$DEST" \
  -derivedDataPath "$DERIVED_DATA" \
  "${SIGN_FLAGS[@]}" \
  build

APP_PATH="$DERIVED_DATA/Build/Products/Debug-iphoneos/LEDMapCam.app"
if [[ -d "$APP_PATH" ]]; then
  if [[ -n "$DEVICE_ID" ]] && xcrun devicectl device install app --device "$DEVICE_ID" "$APP_PATH" 2>/dev/null; then
    echo "Launching LEDMapCam via devicectl..."
    xcrun devicectl device process launch --device "$DEVICE_ID" "${BUNDLE_ID:-com.ledmapping.cam}" || true
  elif command -v uvx >/dev/null 2>&1; then
    echo "Falling back to pymobiledevice3 for iOS 15-16 USB install..."
    uvx pymobiledevice3 apps install "$APP_PATH"
  else
    echo "Built $APP_PATH. Open $PROJECT in Xcode and press Run (Cmd+R) to install."
  fi
fi
