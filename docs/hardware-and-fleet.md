# Hardware & Fleet Reference

> **Maintenance:** Update this document whenever changing `android-cam/`, `ios-cam/`, `macos-cam/`, `rust-engine/`, `host/src/ledmap/wled/`, or `host/src/ledmap/cameras/`.

Authoritative protocol, device, and runtime reference for camera nodes, WLED DDP streaming, and the Rust player.

---

## 1. Unified Camera Node Protocol

All Android (`android-cam/`), iOS (`ios-cam/`), and macOS (`macos-cam/`) camera nodes expose the same HTTP/1.1 interface (`OPTIONS` → `204`, `Connection: close`). Camera nodes emit no CORS (`Access-Control-*`) response headers; Studio accesses them server-to-server.

- **Default ports:** Android & iOS `:8788` (binds first free port in `8788..8798`, else ephemeral `:0`; Android runs `ServerSocket.accept()` on a dedicated daemon thread with exception-isolated supervised client coroutines so dropped `/preview` streams never wedge the listener); macOS `127.0.0.1:8781` (`--port <n>`, with explicit `--bind <address>` for remote bridges).
- **Network trust boundary:** Direct camera node HTTP endpoints (`:8788` on Android/iOS, `:8781` on remote macOS) are unauthenticated and **must only be used on Tailnet or an isolated trusted LAN** (never on untrusted Wi-Fi).

| Endpoint | Method | Behavior |
|---|---|---|
| `/health` | `GET` | `{"ok": true}` |
| `/` or `/view` | `GET` | **macOS only.** Self-contained dark-mode HTML live camera viewfinder (`/preview?device=...`) with camera selector, exact FOV framing grid/crosshair, mirror toggle, and fullscreen support. |
| `/devices` | `GET` | **macOS only.** `{"devices": [...]}` for all `AVCaptureDevice` video inputs, external cameras sorted ahead of built-in MacBook cameras. Select a specific device on all other routes via `?device=<unique_id>`. |
| `/info` | `GET` | Returns `id`, `name`, `model`, `platform`, `width`, `height`, `supports_manual_exposure`, `intrinsics` (`fx`, `fy`, `cx`, `cy`, `dist`, `source`). Android & iOS add `hardware_level`, `battery`, `jpeg_orientation`, `device_orientation`, `gravity_cam`, AE/ISO/EV/focus ranges, `current_config` (`api_level` on Android, `os_version` on iOS). macOS adds `unique_id`, `config_locked_by_other_app`. |
| `/config` | `POST` | Applies JSON settings. Android & iOS: `led_preset`, `auto_preset`, or raw fields (`manual_exposure`, `exposure_time_ns`, `exposure_ms`, `iso`, `ev_compensation`, `ae_lock`, `awb_lock`, `manual_focus`, `focus_distance`, `lens_position` on iOS, `jpeg_quality`). macOS: `ae_lock`, `awb_lock`, `af_lock`, `jpeg_quality` (`0.3..0.98`). Host `lock_all_for_leds()` sends `{"led_preset": true}` to Android & iOS (preserving any custom manual `focus_distance`) and `{"ae_lock": true, "awb_lock": true, "af_lock": true}` to macOS/HTTP nodes. |
| `/capture` | `GET` | Returns `image/jpeg`. Android always triggers a fresh `TEMPLATE_STILL_CAPTURE` (3.5 s timeout). iOS & macOS wait via semaphore for `frameSeq + 1` (3.5 s iOS, 3.0 s macOS) unless `?fresh=0` (returns latest buffered frame, used by Studio `/snapshot`). |
| `/preview` | `GET` | `multipart/x-mixed-replace; boundary=ledcamframe` MJPEG stream (~8 Hz Android & iOS at 125 ms delay; ~10 Hz macOS at 100 ms delay). |

### Protocol Headers

- **Response (`/capture`):**
  - `X-Capture-Timestamp-Ns`: Monotonic capture timestamp in nanoseconds (`SystemClock.elapsedRealtimeNanos()` on Android; `DispatchTime.now().uptimeNanoseconds` on iOS & macOS).
  - `X-Frame-Width`, `X-Frame-Height`: Captured JPEG dimensions in pixels.
- **Request (Host → Node):**
  - `X-Studio-Host`: Sent on every `CameraFleetManager` request so Android & iOS `CameraHttpServer` record validated values as `studioHostUrl` (with trailing `/` stripped) for on-phone field remote buttons (and `/api/apk-version` checks on Android). Resolution order (cross-platform on macOS and Linux, zero runtime Tailscale CLI subprocesses):
    1. Validated deployment-configured HTTPS public origin from `LEDMAP_PUBLIC_ORIGIN` (exported by `scripts/serve-tailnet.sh`, e.g. `https://<machine>.<tailnet>.ts.net` without `:8780`).
    2. Explicit non-loopback `LEDMAP_BIND_HOST` fallback (`http://<bound-or-lan-ip>:<port>`, using UDP route probe plus `ip`/`ifconfig`/socket fallbacks on macOS and Linux).
    3. Loopback default (`http://127.0.0.1:<port>`) when bound to loopback without `LEDMAP_PUBLIC_ORIGIN`.
  - `X-Studio-Lan-Port` & `X-Studio-Cert-Sha256`: Sent by `CameraFleetManager` when the companion LAN `HttpsSidecar` (`:8443`) is bound to a non-loopback interface, advertising the sidecar port and DER SHA-256 certificate fingerprint. Android `MainActivity` probes `X-Studio-Host/api/status` before marking Studio connected, and if unreachable (e.g. a phone on LAN without Tailscale MagicDNS) automatically falls back to `https://<peer-ip>:<lan-port>` (certificate-pinned to `X-Studio-Cert-Sha256`) or `http://<peer-ip>:8780`.
- **Mobile HTTP Hardening & Trust Boundary (`android-cam/`, `ios-cam/`):**
  - **No CORS headers & `Origin` rejection:** Mobile camera HTTP servers emit no `Access-Control-*` headers on any response (JSON, JPEG, MJPEG `/preview`, `OPTIONS`, or errors) and reject any request carrying a non-empty `Origin` header with `403 Forbidden` before endpoint handling or `X-Studio-Host` processing.
  - **`X-Studio-Host` URL policy:** Accepted (and also enforced on iOS manual Studio URL entry) only when `<= 256` chars, free of whitespace/CRLF/control characters, `http` or `https` only, with a valid host and port (`1..65535`), no userinfo, no query, no fragment, and path empty or `/`. `https://` is allowed to any valid host/IP; cleartext `http://` is restricted strictly to RFC1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`), Tailscale CGNAT (`100.64.0.0/10`), loopback (`127.0.0.0/8`, `::1`, `localhost`), or `*.local`.
  - **Trust boundary:** This is browser-origin hardening and URL validation, **not** client authentication — any non-browser client already on the trusted LAN or allowed Tailnet can still call the unauthenticated camera API directly and submit any syntactically valid `https://` Studio URL. Network isolation (trusted LAN or Tailscale grants/ACLs) remains the authorization boundary.
- **Mobile outbound transport posture (Android cleartext / iOS ATS):**
  - When `LEDMAP_PUBLIC_ORIGIN` is configured (e.g. via `scripts/serve-tailnet.sh`), `X-Studio-Host` advertises the trusted `https://<machine>.<tailnet>.ts.net` origin so phones use HTTPS automatically without custom CAs.
  - Blanket cleartext disables (Android `usesCleartextTraffic="false"` / `network_security_config.xml` and removing iOS `NSAllowsArbitraryLoads`) are **intentionally deferred** as a follow-up until all phone-to-Studio callbacks and OTA APK downloads are 100% HTTPS-only: Android `network_security_config.xml` cannot enumerate arbitrary RFC1918 (`192.168.x.x`, `10.x.x.x`) or Tailscale CGNAT (`100.64.0.0/10`) numeric IPs, and iOS `NSAllowsLocalNetworking` does not cover numeric `100.64.0.0/10` HTTP URLs, so blanket disables would break dynamic numeric-IP trusted-LAN (`LEDMAP_BIND_HOST=0.0.0.0`) and manual Tailscale IP fallbacks.
  - **Validation status:** Host `LEDMAP_PUBLIC_ORIGIN` validation, `X-Studio-Host` precedence, and cross-platform LAN fallback are unit-tested (`host/tests/test_mobile_transport_security.py`); end-to-end verification on physical Android and iOS devices against a live Tailnet HTTPS Studio origin (field remote buttons, `/api/status` polling, and Android 1-tap APK update) remains to be validated on hardware.

### Discovery & Transports (`host/src/ledmap/cameras/manager.py`)

`CameraFleetManager` runs four automatic discovery paths plus manual add:

1. **Local macOS bridge (`local`):** On startup, spawns `macos-cam/.build/{release,debug}/macos-cam --port 8781 --headless` if nothing is bound on `:8781`, waits up to 2 s, and polls `GET /devices`.
2. **mDNS (`wifi`):** Browses `_ledcam._tcp.local.` (registered by Android `DiscoveryBeacon` via `NsdManager` and iOS `CameraHttpServer` via `NWListener.Service`).
3. **UDP `:8089` broadcast beacons (`wifi`):** Listens on `0.0.0.0:8089` (`SO_REUSEADDR` + `SO_REUSEPORT`) for broadcasts to `255.255.255.255:8089` (preferring the actual UDP packet source IP `addr[0]` over self-reported `payload["ip"]`, since phones with VPN/cellular can advertise unreachable addresses):
   - `type: "ledcam_beacon"` (Android & iOS, every 2.0 s) → `register_http_camera("http://<ip>:<port>", transport="wifi")`.
   - `type: "ledcam_macos_host"` (macOS, every 2.5 s) → `poll_macos_cameras(..., host_label, transport="wifi")`, ignoring local host IPs to prevent duplicating the local bridge, and namespacing IDs as `macos:<host_label>:<unique_id>`.
4. **USB ADB forwarding (`usb_adb`):** Every 5 s (`_periodic_refresh`), scans authorized `adb devices`, forwards `adb -s <serial> forward tcp:<18088+n> tcp:8788`, and registers `http://127.0.0.1:<local_port>`. If the same camera ID was seen on `wifi` within 8 s, `wifi` wins. `wifi` nodes flip `online=False` after 20 s without refresh.
5. **Manual / Tailscale (`manual`):** `POST /api/cameras/add` with `{"base_url": "http://<ip>:<port>"}` for cross-subnet or Tailscale hosts where mDNS and UDP broadcasts do not traverse.
6. **Per-round orientation & gravity refresh (`refresh_enabled_info`):** At the start of every `run_scan_round()`, the host concurrently re-polls `/info` across every online local, Wi-Fi, USB, and manual camera (and `scanner.py` double-checks `cx/cy` against actual captured JPEG dimensions) so cameras can be freely moved or rotated between portrait and landscape on every round.

---

## 2. Android Companion (`android-cam/`)

### Build & Install

- **Toolchain:** JDK 17 (`JavaVersion.VERSION_17`, `jvmTarget = "17"`), `compileSdk = 36`, `minSdk = 24` (Android 7.0+), `targetSdk = 35`, package `com.ledmapping.cam`.
- **Build APK:** `cd android-cam && ./gradlew assembleDebug` → `android-cam/app/build/outputs/apk/debug/app-debug.apk`.
- **USB batch install:** `scripts/install-android.sh` (builds if missing, runs `adb -s <serial> install -r -g` and launches `.MainActivity` on every attached device).
- **Wi-Fi initial install:** Open `http://<studio-ip>:8780/install` (or scan QR from `/api/install-urls` / `/api/install-qr.png`) to download `/download/ledmap-cam.apk`.
- **Runtime locks:** Holds `FLAG_KEEP_SCREEN_ON`, a 6-hour `PARTIAL_WAKE_LOCK`, and `WIFI_MODE_FULL_HIGH_PERF`.

### Camera2 Levels & Tablet Fallback (`CameraController.kt`)

- Selects first `LENS_FACING_BACK` camera. Picks rectangular formats (aspect `1.25..1.85`) closest to `1920`w (max `2560`w) for JPEG stills and `1280`w for preview.
- Always sets `CONTROL_VIDEO_STABILIZATION_MODE_OFF` and `LENS_OPTICAL_STABILIZATION_MODE_OFF` so pixel coordinates remain fixed across scan frames.
- `supportsManualAe` requires `CONTROL_AE_MODE_OFF`, non-null exposure + ISO ranges, and `hardwareLevel != LEGACY` (`FULL`/`LEVEL_3`, plus `LIMITED` devices exposing manual AE).
- **`applyLedScanPreset()`:**
  - **Manual AE supported:** `CONTROL_AE_MODE_OFF`, `exposureTimeNs = 4_000_000` (1/250 s), `iso = 100`.
  - **`LEGACY` / `LIMITED` tablet fallback:** Keeps `CONTROL_AE_MODE_ON`, sets `evCompensation = evRange.lower` (darkest EV), and `aeLock = true`.
  - **Both paths:** Sets `awbLock = true`; if `supportsManualFocus` (`CONTROL_AF_MODE_OFF` and `minFocusDist > 0`), locks `focusDistance = 0.35f` diopters (~3 m, clamped to `[0, minFocusDist]`).

### Orientation, Preview Sizing & Intrinsics

- `MainActivity` is portrait-locked (`android:screenOrientation="portrait"`). `OrientationEventListener` snaps physical orientation to `0/90/180/270` (`deviceOrientationDeg`).
- **Upright controls (`applyUiRotation`):** The HUD and the button dock live in one `@id/overlay` container. On each orientation change `MainActivity` gives the overlay the swapped root size for `90/270`, centres it, and sets `rotation = -deviceOrientationDeg`. The `TextureView` preview is outside the overlay and never rotates. System dialogs stay in portrait.
- **Stills & preview:** Stills set `JPEG_ORIENTATION = (sensorOrientation + deviceOrientationDeg) % 360`. MJPEG preview (`grabPreviewJpeg`, max side 540 px) rotates the `TextureView` bitmap by `deviceOrientationDeg`.
- **Centered 3:4 `TextureView` (`configurePreviewTransform`):** In a portrait Activity, Android auto-rotates the landscape back-camera stream 90°, giving natural aspect `previewSize.height / previewSize.width` (3:4). Fit-center `TextureView` to `naturalAspect` inside its parent `FrameLayout` and clear any matrix (`setTransform(null)`) so the preview never stretches.
- **`fx`/`fy` & dimension swap:** Let `swapped = (currentJpegOrientation() % 180) != 0`. When `swapped` is true, `/info` exchanges `width`/`height` and swaps `fx`/`fy` (`fx = fyRaw`, `fy = fxRaw`, `cx = outW / 2`, `cy = outH / 2`).
- **Intrinsics priority:** API 28+ `LENS_INTRINSIC_CALIBRATION` scaled from `SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE` (fallback `ACTIVE_ARRAY_SIZE`) to `captureSize` (`camera2_intrinsic`) → `LENS_INFO_AVAILABLE_FOCAL_LENGTHS` + `SENSOR_INFO_PHYSICAL_SIZE` (`camera2_focal_sensor`) → `0.85 * rawW` (`estimated_fov`).
- **Keep `dist = [0, 0, 0, 0, 0]`:** Android Camera2 ISP already undistorts JPEG outputs by default, and `LENS_DISTORTION` uses `[k1, k2, k3, p1, p2]` instead of OpenCV's `[k1, k2, p1, p2, k3]`. Always report zero distortion for raw Camera2 JPEGs; only override via saved ChArUco profiles (`projects/camera_profiles.json`).

### Gravity Vector (`TYPE_GRAVITY` → OpenCV Camera Frame)

- Samples `Sensor.TYPE_GRAVITY` (fallback `TYPE_ACCELEROMETER`) at `SENSOR_DELAY_UI` with an `0.85 / 0.15` exponential low-pass filter.
- `getGravityInOpenCvCamCoords()` converts Android device proper acceleration (`x=right, y=up, z=out-of-screen`, pointing UP) into a unit vector pointing **downward** in upright OpenCV image coordinates (`x=image right, y=image down, z=into scene`):
  1. Negate & normalize to downward portrait device frame: `(dx, dy, dz) = -g / ||g||`.
  2. Transform to upright portrait back-camera OpenCV frame: `(px, py, pz) = (dx, -dy, -dz)`.
  3. Rotate `(px, py)` by `-deviceOrientationDeg` to match upright rotated JPEG axes:
     - `0°`: `(px, py, pz)` · `90°`: `(-py, px, pz)` · `180°`: `(-px, -py, pz)` · `270°`: `(py, -px, pz)`.
- Published as `gravity_cam` in `/info` so the 3D solver auto-levels the scene to true vertical.

### On-Phone Field Remote Controls & 1-Tap Wi-Fi Self-Updater (`MainActivity.kt`)

Once `X-Studio-Host` populates `studioHostUrl`, the bottom bar drives the Studio directly from the field:

- **Field** opens by default. Scan locks cameras and requests `POST /api/scan/start` with `paint_after_scan: true`. Scan becomes Cancel while scanning. See [the API reference](api-and-ui.md) for Paint and cancellation.
- **Touch** checks for ongoing work, suspends phone capture and opens `/?touch=1` on the connected Studio. Native apps suspend discovery and sensors until returning. Web Cam starts on an explicit tap, releases its camera with the pause endpoint, and restores capture on return if it was previously active.
- **`🎯 PAINT`:** Toggles Paint Unmapped. Off to on is `POST /api/map/paint-coverage` (paints Red = unmapped, Blue = interpolated, Off = measured onto the physical LEDs). On to off is `POST /api/map/paint-coverage/stop`. The button is green while `/api/status` reports `paint_holding`.
- **`↩`:** `POST /api/rounds/undo-last`.
- **`▶ FX`:** `POST /api/effects/toggle`.
- **Local row:** `LED Lock` (`applyLedScanPreset`), `Auto AE` (`applyAutoPreset`), `Dim` (`screenBrightness = 0.02f`), `⬆ Update`.
- **Global busy lock & voice alerts:** Polls `GET /api/status` every 1 s once linked to Studio; disables all action buttons except `Dim` while any Studio scan/solve/calibration is running (showing `"Scanning in progress — do not move cameras"` during scans), plays bundled `R.raw.scan_started` (`*bleep*` + Terran advisor) when a scan starts, and plays `R.raw.scan_complete` (with `ToneGenerator` fallback) + haptic pulse when `completion_seq` advances.
- **1-tap self-updater:** On first Studio contact, `checkForUpdate()` polls `GET /api/apk-version` (`build_id` = first 12 hex chars of SHA-256 of `app-debug.apk`) and compares it to `SharedPreferences("ledmap_update")["last_build_id"]`. When newer, `btnUpdate` turns amber (`⬆ Update!`). Tapping it persists `last_build_id`, downloads `GET /download/ledmap-cam.apk` to `cacheDir/ledmap-cam-update.apk`, exposes it via `FileProvider` (`${packageName}.fileprovider`, `<cache-path>` in `res/xml/file_paths.xml`), and launches `Intent.ACTION_VIEW` (`application/vnd.android.package-archive`, `FLAG_GRANT_READ_URI_PERMISSION`, `REQUEST_INSTALL_PACKAGES`).

---

## 2b. iOS Companion (`ios-cam/`)

### Build & Install

- **Toolchain:** Swift 5 + UIKit + AVFoundation + CoreMotion + Network.framework, generated via XcodeGen (`ios-cam/project.yml` → `ios-cam/LEDMapCam.xcodeproj`), deployment target **iOS 15.0+**, bundle ID `com.ledmapping.cam`.
- **Compile check (unsigned):** `cd ios-cam && xcodegen generate && xcodebuild -project LEDMapCam.xcodeproj -scheme LEDMapCam -sdk iphoneos -configuration Debug CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" build`.
- **Install to iPhone:** Open `ios-cam/LEDMapCam.xcodeproj` in Xcode, select a Personal/Developer Team in **Signing & Capabilities** (and set a unique bundle ID if needed), trust the Mac on the iPhone, and press Run (`Cmd+R`); or run `scripts/install-ios.sh --team <TEAM_ID>` (uses `devicectl` on iOS 17+ and falls back to `pymobiledevice3` on iOS 15–16).
- **QR Code / OTA Export:** Export a signed IPA to `ios-cam/build/ledmap-cam.ipa` via `scripts/install-ios.sh --team <TEAM_ID> --export-ipa [--method ad-hoc]`. Scanning the Studio QR code (`/install`) on an iPhone auto-routes to iOS: 1-tap `itms-services://` OTA install when served over HTTPS (with an Ad-Hoc/Enterprise signed IPA), or direct `/download/ledmap-cam.ipa` over HTTP.
- **Permissions (`Sources/Info.plist`):** `NSCameraUsageDescription`, `NSLocalNetworkUsageDescription`, `NSBonjourServices` (`_ledcam._tcp`), and `NSAppTransportSecurity` (`NSAllowsArbitraryLoads`, `NSAllowsLocalNetworking`) for plain-HTTP LAN/Tailnet Studio remote calls. Holds `UIApplication.shared.isIdleTimerDisabled = true`.

### AVFoundation Pipeline, Intrinsics & Gravity (`Sources/CameraController.swift`)

- **Capture (`AVCaptureVideoDataOutput`):** Selects the back wide-angle camera and highest-FOV rectangular format (`aspect 1.25..1.85`, closest to `1920`w, max `2560`w). Keeps `connection.videoOrientation = .landscapeRight` (unrotated sensor buffer), disables video stabilization (`preferredVideoStabilizationMode = .off`), and enables `isCameraIntrinsicMatrixDeliveryEnabled = true` when supported.
- **`applyLedScanPreset()`:** Sets custom manual exposure (`1/250 s`, `ISO 100`, clamped to activeFormat min/max), locks white balance (`.locked`), and locks focus at `lensPosition = 0.82` (~2–3 m indoor). `/config` accepts both `lens_position` (`0..1`) and Android-style `focus_distance` diopters.
- **Orientation & Intrinsics:** Tracks physical orientation (`0/90/180/270°` CW) from `CMDeviceMotion.gravity` (works even with iOS Portrait Orientation Lock enabled), rotates `CIImage` upright for `/capture` and `/preview` (max side 540 px), and transforms `fx/fy/cx/cy` to match. Reports `avfoundation_intrinsic` when `kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix` is delivered, else `avfoundation_fov` from `activeFormat.videoFieldOfView`, with `dist = [0,0,0,0,0]`.
- **Gravity Vector:** Unlike Android `TYPE_GRAVITY` (proper acceleration pointing UP), `CMDeviceMotion.gravity` already points **downward** in portrait device coordinates (`x=right, y=up, z=out-of-screen`). Normalizes without negation, maps to portrait OpenCV camera coords `(px, py, pz) = (dx, -dy, -dz)`, and rotates `(px, py)` by `-deviceOrientationDeg` to publish `gravity_cam` in `/info`.
- **Upright controls (`layoutOverlay`):** The app stays portrait-locked. `CameraController.onOrientationChange` reports each new angle, and `MainViewController` sizes its `overlay` view (HUD and dock) to the swapped screen size for `90/270`, rotates it by `-deviceOrientationDeg`, and maps the screen safe-area insets onto the overlay's rotated edges through `layoutMargins`. The preview layer never rotates. System alerts stay in portrait.
- **Field Remote Controls (`Sources/MainViewController.swift`):** Identical dotfun HUD and field actions (`⚡ SCAN ROUND`, `🎯 PAINT`, `↩`, `▶ FX`, `LED Lock`, `Auto AE`, `Dim`), plus a `Studio` button to re-broadcast UDP `:8089` discovery or manually register with a Tailnet/cross-subnet Studio URL. Polls `GET /api/status` every 1 s to disable all action buttons (except `Dim`) while Studio is busy and plays bundled Terran advisor clips (`scan_started.mp3` / `scan_complete.mp3` via `AVAudioPlayer`, with system sound fallback) + haptic notification.

### Zero-Install Safari / Browser Web Cam (`GET /cam`, HTTPS `:8443`)

- **Auto-HTTPS sidecar (`host/src/ledmap/api/tls.py`):** Studio `lifespan` automatically generates a self-signed LAN TLS certificate in `projects/.tls/` (covering all current LAN IPs + `localhost`) via `openssl` and starts a companion HTTPS `uvicorn` listener on `:8443` sharing the same FastAPI `app` (`LEDMAP_HTTPS_BIND_HOST` overrides `LEDMAP_BIND_HOST`, default `127.0.0.1`; `LEDMAP_DISABLE_HTTPS=1` disables it; `scripts/serve-tailnet.sh --lan-cam` enables it on `0.0.0.0:8443` alongside loopback Tailnet Serve). When the LAN addresses change, Studio reissues the certificate with the same private key (`studio-key.pem`), because the macOS launcher pins that key.
- **Zero-install iPhone onboarding:** Scanning the **Instant Web Cam (HTTPS)** QR code (`https://<lan-ip>:8443/cam`) in iPhone Camera opens Safari directly (tap *Show Details → visit this website* once for the local cert), then **Start Camera** calls `getUserMedia({ facingMode: 'environment' })`, registers via `POST /api/webcam/register` (`transport="browser"`), and serves fresh captures via same-origin HTTPS long-polling (`GET /api/webcam/{id}/poll` + `POST /api/webcam/{id}/frame`) so self-signed certs work reliably even on iOS 15 Safari and MDM-locked phones where USB pairing is blocked. Unlocks Web Audio and preloads `/api/audio/{scan_started,scan_complete}.mp3` on the Start Camera tap, disables all controls (except `Dim`) while Studio is busy (showing `"Scanning in progress — do not move cameras"`), and plays the Terran advisor clips on scan start & completion.

---

## 3. macOS Camera Bridge (`macos-cam/`)

- **Build:** SwiftPM (`swift-tools-version: 5.9`, macOS 13+). Run `cd macos-cam && swift build -c release` → `macos-cam/.build/release/macos-cam`.
- **Capture pipeline (`Sources/main.swift`):** `AVCaptureSession` + `AVCaptureVideoDataOutput` (`32BGRA`, `alwaysDiscardsLateVideoFrames = true`), GPU `CIContext` → JPEG encoded **on demand** (immediately when a `/capture` waiter is queued, throttled to ~10 Hz while `/preview` was requested within 2 s, and skipped completely when idle to keep idle CPU near ~1%). Estimates ~68° horizontal FOV intrinsics (`fx = fy = w / (2 * tan(34°))`, `dist = [0,0,0,0,0]`, `source = "estimated_fov"`) until refined by ChArUco or bundle adjustment.
- **Native & web camera viewfinder (`Sources/CameraViewWindow.swift`, `Sources/WebViewHTML.swift`):**
  - By default when a desktop GUI session (`CGSessionCopyCurrentDictionary()`) is active (and `--headless`/`--no-preview` is not passed), `macos-cam` opens a dark-room-friendly native AppKit `NSWindow` backed directly by `AVCaptureVideoPreviewLayer` (`resizeAspect`, zero cropping) with camera picker, exact FOV boundary + rule-of-thirds/crosshair overlay (`Grid`), horizontal `Mirror`, and always-on-top `Pin`. Gracefully stays headless when no WindowServer session is active.
  - `--viewer <base_url>` opens only the native AppKit viewfinder streaming MJPEG from an already-running `macos-cam` HTTP bridge (touching no `AVFoundation`/TCC state); closing the viewer window exits only the viewer while leaving the background bridge running.
  - `GET /` (and `GET /view`) serves the matching self-contained HTML viewfinder in any browser.
  - Local Studio (`CameraFleetManager`) spawns `macos-cam --port 8781 --headless`, which is loopback-only by default. Optional `--device <unique_id|name>` picks the initial preview camera.
- **EMEET STUDIO `lockForConfiguration` fallback:** Probes `device.lockForConfiguration()` on init, `/devices`, and `/config`. If another app (e.g., EMEET STUDIO controlling an EMEET PIXY) owns hardware config, `macos-cam` sets `config_locked_by_other_app = true` and `supports_manual_exposure = false`, keeps streaming frames normally, and returns HTTP `200` on `/config` with `{"ok": true, "applied_hardware_config": false, "config_locked_by_other_app": true, ...}`.
- **LAN discovery beacon:** `MacOSDiscoveryBeacon` broadcasts `type: "ledcam_macos_host"` (`host_name`, `ip`, `port`, `platform: "macos"`, `device_count`) to `255.255.255.255:8089` every 2.5 s (skipping `127.*` and `169.254.*`), and is disabled when bound to loopback (`127.0.0.1`, `::1`, or `localhost`).
- **Remote MacBook deployment (`scripts/deploy-macos-cam.sh`):**
  ```bash
  scripts/deploy-macos-cam.sh sb1 [port] [--headless]   # default port 8781
  ```
  Builds release binary, atomically copies it to `<host>:~/ledmap-macos-cam`, and queries `AVCaptureDevice.authorizationStatus(for: .video).rawValue` + `/health` (probing both `http://<bind_host>:<port>/health` and `http://127.0.0.1:<port>/health`) over SSH:
  - **One-time desktop TCC approval:** If `rawValue != 3` (`.authorized`) and no bridge is running on `<port>`, macOS blocks headless SSH camera authorization. Open Terminal **once on that Mac's desktop GUI**, run `~/ledmap-macos-cam --port <port> --bind <bind_host>` (or `--port <port>` if local-only), and click **Allow** on the Camera prompt (opening the live Camera View window automatically).
  - If `rawValue == 3`, the script requires a detected Tailscale IPv4 address (or specific LAN IPv4 fallback — refusing wildcard bind if none is found), starts the bridge headless with `--bind <bind_host>`, verifies `http://<bind_host>:<port>/health`, and (unless `--headless`) bootstraps an ephemeral Aqua LaunchAgent (`com.ledmapping.macos-cam-view` in `/tmp/com.ledmapping.macos-cam-view.<uid>.plist`) running `~/ledmap-macos-cam --viewer http://<bind_host>:<port>` into `gui/<uid>` (falling back to `open http://<bind_host>:<port>/` if `launchctl` fails, or staying headless if no GUI session is logged in).
  - If `rawValue != 3` over SSH but a desktop-launched bridge is already serving `/health` on `<bind_host>:<port>` or `127.0.0.1:<port>`, the script preserves that bridge's desktop TCC permission and still launches/refreshes the Aqua Camera View window (`--viewer http://<live_host>:<port>`). On Tailscale-only hosts, register via Studio `POST /api/cameras/add` (`http://<tailscale-ip>:<port>`).

---

## 4. WLED Fleet & DDP (`host/src/ledmap/wled/` + `rust-engine/`)

### WLED Discovery & Voice Announcer (`wled/discovery.py`, `wled/announcer.py`)

- **Three-tier lock-aware discovery (`WLEDRegistry` in `wled/discovery.py`):** Runs whenever the active scene is unlocked. When the active scene is locked, mDNS browsers, unknown-box discovery, and voice announcements shut down (`is_watching == False`), while a lightweight silent locked-scene liveness probe (`start_locked_liveness` / `probe_known_liveness_once`, on startup and every `45.0 s` when not in simulation mode or pytest) checks only the scene's saved project controllers via `/json/info` (plus `/json/nodes` IP-change recovery restricted strictly to saved controller MACs via `known_only_ids`, with a 2-miss silent offline debounce) and re-syncs `EffectEngine` whenever any saved box's reachability, IP, or reboot state changes so healthy controllers never stay stuck `online = False` after boot or power-cycle:
  1. **Passive mDNS:** Browses both `_wled._tcp.local.` and `_http._tcp.local.` via `zeroconf` (`_http._tcp` filters service instance names or server hostnames containing `wled`, `ammo`, `perl`, or `esp`, case-insensitive), preferring IPv4 addresses.
  2. **Dynamic `/json/nodes` gossip (`poll_nodes_gossip_once`):** Every `5.0 s`, queries `GET http://<seed-ip>/json/nodes` on at most one controller per discovered `/24` subnet (preferring an online seed) and probes any newly reported peer IPs.
  3. **Known-box heartbeat, reboot detection & offline debounce (`heartbeat_known_once`):** Every `10.0 s`, probes already-known controllers (`5.0 s` `/json/info` timeout, skipping redundant `/json/cfg` reads during steady-state heartbeats) and requires `9` consecutive missed checks (`90 s` offline debounce) before marking a controller `online = False`, clearing it from `_online_keys`, and (when armed and the box was previously online) invoking `on_controller_offline(ctrl)` so Studio announces `"<name> offline."`, pushes a `/ws` `wled_offline` event, and highlights that box's mapped LEDs in red on the 3D UI. Seeded controllers on unlocked boot start with `mark_seeded_offline=True` and are verified once immediately at startup so already-offline scene boxes appear offline right away without false offline announcements.
- **Probing, MAC deduplication, power-cycle auto-resync & baseline persistence:** `probe_ip()` reads `GET http://<ip>/json/info` (`5.0 s` timeout, requires `"leds"` key) and reads `GET http://<ip>/json/cfg` (`3.0 s` timeout, extracts `hw.led.ins` `bus_lengths` and `max_pin_leds`) on first sight, missing `bus_lengths`, LED count change, or reboot, deduplicating controllers by normalized MAC (`_norm_mac`, falling back to `hint_id` or IP) and tracking each box's last reported `/json/info` `uptime`. Controller ID resolves to the existing deduplicated ID, else the mDNS instance, else `wled-<mac[-6:]>` or `wled-<ip>`. Cold starts wait `3.5 s` (`startup_warmup_sec`) before arming new-controller announcements; once armed (or restored via `seed_known_baseline` from `StudioSettings.last_online_wled_macs`), newly online, reconnected, rebooted (`uptime < prev_uptime`, catching brief `< 90 s` power cycles), or IP-changed controllers invoke `on_online_baseline_changed` and `on_controller_online(ctrl, is_new_event)` (with `is_new_event=False` on silent reboot/IP re-sync so TTS is not spammed) so Studio automatically calls `sync_engine_scene()` and keeps `EffectEngine` streaming DDP without manual resync. Add unadvertised IPs via `POST /api/controllers/add`.
- `build_led_table(selected_only=True)` assigns contiguous `global_id`s across selected online controllers sorted by lowercase name.
- **Voice announcer (`WLEDAnnouncer` in `wled/announcer.py`):** Serialized `asyncio.Queue` worker that speaks newly discovered/reconnected (`"<name> online."`) and disconnected (`"<name> offline."`) controllers aloud using `format_name_for_speech()` (strips `wled-` prefixes, splits letter/digit runs like `AMMO6` → `Ammo 6`, and falls back to reverse DNS when the WLED name is `"WLED"`). Renders synthesized WAV through `ffmpeg -af "atempo=<rate>,volume=<vol>"` (matching the Stop hook's pitch-preserving speed and volume) when `ffmpeg` is present and plays the bleep + WAV via `tts-player` at `rate=1.0`.
  - **Environment variables:**
    - `LEDMAP_TTS_URL` (default `http://127.0.0.1:5002/v1/text-to-speech/terran-advisor/stream?speed=1.6&format=wav`) — local Qwen3-TTS WAV stream synthesis endpoint (`60 s` timeout).
    - `LEDMAP_TTS_BLEEP_PATH` (default `~/.claude/custom/sounds/terran_advisor_bleep.mp3`) — optional pre-speech chime played before synthesized audio when present.
    - `LEDMAP_TTS_PLAYER_SOCK` (default `~/.claude/custom/tts-player/player.sock`) — Unix socket for serialized `tts-player` audio playback (`<path>\t<volume>\t<rate>\n`).
    - `LEDMAP_TTS_RATE` (default `1.5`, or `TERRAN_ADVISOR_TTS_PLAYBACK_RATE` from `~/.claude/.env`) — pitch-preserving playback speed multiplier.
    - `LEDMAP_TTS_VOLUME` (default `0.33`, or `TTS_VOLUME` from `~/.claude/.env`) — clip volume.
    - `LEDMAP_TTS_SYSTEM_FALLBACK` (default `0` when `LEDMAP_TTS_URL` is configured, `1` when empty) — opt-in fallback to macOS `say` / `espeak` so transient local TTS timeouts never degrade into the wrong voice.
    - `LEDMAP_MUTE_TTS` (`1`/`true`/`yes`/`on` mutes, `0`/`false`/`no`/`off` unmutes; defaults to muted under `PYTEST_CURRENT_TEST`).
  - **Fallbacks:** When `tts-player` is unavailable, plays audio clips with `afplay` (`-v`, `--rate`) on macOS or `paplay` / `aplay` on Linux; when `LEDMAP_TTS_SYSTEM_FALLBACK=1` (or `LEDMAP_TTS_URL` is empty), falls back to system speech (`say` → `spd-say` → `espeak-ng` → `espeak`) or silent no-op.

### Acoustic Field microphone setup

Bench-test a sender of each board type before wiring a fleet. Studio listens to WLED Audio Sync independently of DDP. These instructions assume an INMP441 breakout labeled for 3.3 V and a WLED build with **Config → Usermods → AudioReactive**.

1. **Check the controller.** Save its configuration, presets and original firmware version. Confirm the AudioReactive controls exist and check for free GPIOs against the board pinout, LED outputs, buttons, relays and boot straps. The [generic WLED 0.15.0 ESP32-C3 build](https://github.com/wled/WLED/blob/v0.15.0/platformio.ini#L499-L513) lacks the AudioReactive build flags. [C3 I²S hardware support](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c3/api-reference/peripherals/i2s.html) alone is insufficient. Leave incompatible boxes running lighting only until a compatible sender is available.
2. **Wire with power removed.** Verify the breakout pinout first. Use regulated 3.3 V for VDD, common ground for GND and ground the L/R pin to select the [left channel required by WLED](https://kno.wled.ge/advanced/audio-reactive/). Connect SCK/BCLK and WS/LRCLK to two free ESP32 outputs and SD to an ESP32 data input. Keep wires short. Never connect the microphone to LED strip power.
3. **Mount and configure.** Keep the acoustic port clear behind a windscreen and weather-resistant acoustic vent. Isolate the mic from box vibration, fans and supply noise. Select generic I²S input, enter the actual pin assignments, disable AGC and start with low squelch and identical fixed gain. Save and physically reset the controller. Check quiet levels and a nearby clap. Adjust gain to avoid saturation and repeat on the other boxes.
4. **Set Audio Sync to Send** on each mic box. The [WLED default](https://kno.wled.ge/advanced/audio-reactive/#audio-sync) is IPv4 multicast `239.0.0.1` on UDP `11988`. Use one common port for Studio and all senders, separate from any WLED Receive group. The host and controllers need working multicast on a trusted LAN. Check client isolation, multicast filtering, host firewall and interface selection if DDP works but the microphones stay offline.
5. **Test under load.** Confirm each sender independently by making a sound near it while streaming the normal show. Check microphone freshness, LED flicker and playback rate with all senders active. Follow the [field validation protocol](acoustic-field-research.md#field-validation) before relying on a deployed layout.

**Privacy and rollback.** Audio Sync sends levels and frequency features in unauthenticated, unencrypted multicast. Other LAN listeners can observe activity. Turning off Acoustic Field in Studio leaves WLED transmitters running. To stop transmission, disable Audio Sync on each sender and save. To undo the hardware setup, disable AudioReactive, power down, disconnect the mic and restore the saved configuration if needed. Recheck normal LED playback.

### DDP v1 Packet Framing & Low-Latency Streaming (`wled/ddp.py`, `wled/optimize.py`)

- **Transport:** Non-blocking UDP to port `:4048` (`DDP_PORT`), configured with `SO_SNDBUF = 262144` and default Best-Effort `IP_TOS = 0x00` (`AC_BE`). Never set WMM Video/Voice priority (`0xA0`), which disables or throttles 802.11n/ax A-MPDU aggregation on 2.4 GHz APs and causes severe multi-controller latency spikes and packet loss on ESP32/ESP32-C3 fleets.
- **Zero-alloc scatter, temporal dithering & two-phase synchronized `DDP_PUSH` (`prepare_layout`, `send_global_frame`):** Precomputes per-controller NumPy `(src_idx, dst_idx)` scatter arrays, contiguous `src_slice` fast-copy slices, reusable `(led_count, 3)` `uint8` buffers (`memoryview`), and pre-built 10-byte DDP header `bytearray` packet slots once per scene, skipping controllers with zero entries in `led_table`. During live effect playback (`dither=True`), built-in effects preserve `float32` `[0..255]` precision into `DDPStreamer`'s pre-allocated 1st-order delta-sigma temporal error-diffusion ditherer (per-LED golden-ratio phase spread + exact zero-black guard) so slow animations and low-brightness fades never stair-step; optical scanning and static paint holds keep `dither=False`. When `bus_guard=True` (`sync_fps=false`), slow-pin controllers whose `bus_latch_s * 1.12` interval has not elapsed are skipped on that tick (preserving their dither error state) so faster strips run at high FPS without saturating slower WS2812B buses or wasting 2.4 GHz airtime. Phase 1 pre-loads non-final data chunks round-robin with micro-pacing (`~300 µs`, bounded by frame budget) so 2.4 GHz AP / LwIP RX queues never burst-overflow; Phase 2 fires all final `DDP_PUSH` latch packets slowest-bus-first with optional WS2812B bus-latch lead compensation (`max_pin_leds * 30 µs + 300 µs`, probed from `/json/cfg` during discovery/diagnostics) so short and long strips visually latch together.
- **MTU sizing:** `DDP_MAX_LEDS_PER_PACKET = 480` (`480 * 3 = 1440` RGB bytes + 10-byte header = 1450 bytes, fitting inside 1500-byte MTU without IP fragmentation).
- **10-byte big-endian header (`!BBBB I H`):**
  - `flags` (`u8`): `0x40` (`DDP_VER1`) `|` (`0x01` `DDP_PUSH` **only on the last packet** of a controller's frame so WLED latches multi-packet frames atomically).
  - `seq` (`u8`): Cycles `1..15`, shared across all controllers in a `send_global_frame()` call.
  - `type` (`u8`): `0x01` (`DDP_TYPE_RGB`).
  - `output_id` (`u8`): `1` (default display).
  - `offset` (`u32` BE): Byte offset into the controller's RGB array.
  - `length` (`u16` BE): Payload byte count (`<= 1440`).
- **ESP32 Diagnostics, Tuning & Non-Locking 2D Fallback (`wled/optimize.py`):**
  - `inspect_wled_controller()` reads `/json/info` + `/json/cfg`, computes physical 800 kHz WS2812B bus max FPS (`1_000_000 / (max_pin_leds * 30 + 300)`), and flags `wifi.sleep == true`, `0 < hw.led.fps < min(60, hw_max_fps)`, `if.live.en == false`, `if.live.no-gc == false`, or `hw.led.ld == false`.
  - `optimize_wled_controller()` safely preserves GPIO pins and Wi-Fi credentials while patching `wifi.sleep = false`, `hw.led.fps = 0` on WLED `0.15.1+` or `120` on `<= 0.15.0` (which enforces `1..120` and clamps `0` back to `42`, with automatic fallback if `0` clamps back), `hw.led.ld = true` (auto-rebooting and waiting for `/json/info` if `ld` flipped `false -> true` so the ESP32 RMT LED driver activates immediately), `if.live.en = true`, `if.live.no-gc = true`, and `if.live.maxbri = true` (preventing default boot brightness `def.bri = 128` from halving DDP brightness after a power cycle), pausing `0.35 s` before re-reading so WLED finishes async `cfg.json` flash serialization.
  - `analyze_controller_pin_lengths()`, `apply_controller_pin_trim()`, and `remap_project_for_pin_trims()` detect each GPIO pin's true mapped physical LED extent (ignoring sparse tail noise), safely resize `hw.led.ins[*].start/len` + `hw.led.total` while enforcing `hw.led.ld = true` and `if.live.maxbri = true` (auto-rebooting on `<= 0.15.0`, when `ld` flips `false -> true`, or when WLED requires a bus-realloc restart) and primary segment `stop`, back up `project.json`, atomically remap shifted Bus 1 `led_index`es and contiguous `global_id`s across `led_table` and all saved `ScanRound` detections, and guard 3D interpolation against crossing GPIO pin boundaries.
  - `reboot_wled_controllers()` + `seconds_until_daily_reboot()` back the `wled-daily-reboot` task that `lifespan()` starts on live hardware (not in Simulation Mode or pytest): every day at `DAILY_REBOOT_HOUR` (`12`, host local time) it posts `{"rb": true}` to `/json/state` on each `selected`, non-bridge, online controller of the active scene, `3 s` apart, with up to three `10 s` tries each. It waits in `10 min` steps while a scan or hardware job is running. A WLED left up for days can fall into a slow Wi-Fi state (seconds of ping delay, lost packets, `leds.fps == 0`) that only a reboot clears, and the known-box heartbeat re-syncs `EffectEngine` after each reboot.
  - `build_wled_2d_ledmap()` + `upload_wled_2d_ledmap()` projects a controller's upright 3D `(x, y)` layout to a collision-free WLED `/ledmap.json` on LittleFS (`POST /upload`) for native onboard 2D effects when Studio isn't streaming (DDP still takes over automatically whenever Studio plays).

### Standalone Rust Runtime (`rust-engine/`, binary `ledmap-rt`)

- **Build:** `cd rust-engine && cargo build --release` (`opt-level = 3`, `lto = true`, `codegen-units = 1` → `rust-engine/target/release/ledmap-rt`).
- **Zero-jitter DDP player:**
  ```bash
  ./rust-engine/target/release/ledmap-rt play projects/<name>/project.json [effect] [fps] [brightness]
  ```
  - Defaults: `effect=sweep_plane`, `fps=60.0`, `brightness=0.8`.
  - Built-in effects: `sweep_plane`, `expanding_sphere`, `plasma_3d`, `helix_vortex`, `axis_test`.
  - Loads `controllers` and `map_3d.leds` (excluding `source == "unmapped"`), normalizes bounding box to `[-1, 1]`, evaluates colors in parallel via Rayon (`par_iter`), blasts identical DDP v1 packets (`480` LEDs/pkt, atomic `PUSH` bit on final chunk, `seq 1..15`), and sleeps exact remaining frame period.
- **Benchmark:**
  ```bash
  ./rust-engine/target/release/ledmap-rt bench
  ```

---

## Mobile Studio Client

The separate `android-studio-client/` and `ios-studio-client/` apps are lightweight
controllers for an existing Studio server. They do not request camera permission,
start a camera HTTP server, advertise a camera beacon, or render mapping/effects
locally. They discover `_ledmap._tcp.local.` servers, probe `/api/status`, and load
the existing touch surface at `/?touch=1` after connection. The main Studio's
Installation QR modal exposes these client install pages alongside the existing
camera APK, iPhone and Web Cam codes. A signed iPhone IPA is required for native
installation. If one is unavailable, the QR page opens the touch controller in
Safari instead.

## 5. macOS Dock App & Start-on-Boot Service (`macos-launcher/`, `scripts/install-macos-launcher.sh`, `scripts/run-server.sh`)

- **Installer:** `./scripts/install-macos-launcher.sh [--no-dock] [--no-boot] [--open-mode=native|browser|chrome-app] [--remote-url=https://<host> | --client-url=https://<host>]` compiles `macos-launcher/WindowHistory.swift`, `macos-launcher/StudioWindowController.swift`, and `macos-launcher/LauncherMain.swift` (`AppKit` + `WebKit`, atomic `.tmp` + `mv`) into `~/Applications/LED Mapping Studio.app`, renders `AppIcon.icns` via `macos-launcher/RenderIcon.swift` + `iconutil`, sets `NSAllowsLocalNetworking = true` in `Info.plist`, ad-hoc signs and registers with LaunchServices, writes `~/Library/LaunchAgents/co.dotfun.led-mapping-studio.plist` (`RunAtLoad=true`, `KeepAlive=true`, log `~/Library/Logs/led-mapping-studio.log`) running `scripts/run-server.sh`, and idempotently pins the app to `com.apple.dock persistent-apps`.
- **Remote clients** skip agent installation. Existing services are independent. On a Mac that previously hosted Studio, turn off Start on Boot and use Stop Server & Quit before converting it. `--client-url` sets a fallback server and keeps the server picker available via the server name or `⌘,`. A remembered remote takes priority. The picker probes saved addresses, Bonjour and Tailscale peers, deduplicates by `server_boot_id`, and accepts a custom HTTP(S) address. `--remote-url` pins a destination. Neither client mode starts a local server.
- **Unified server entrypoint (`scripts/run-server.sh`):** Configures `PATH` for non-interactive `launchd`/GUI launches, unsets `LEDMAP_PUBLIC_ORIGIN`, builds `web/dist` if missing, waits briefly for Tailscale on cold boot, and `exec`s `scripts/serve-tailnet.sh --lan-cam` (or falls back to loopback `uv run uvicorn` if Tailscale is offline).
- **Single-instance native `WKWebView` & shortcuts (`LauncherMain.swift`, `WindowHistory.swift`, `StudioWindowController.swift`):** Uses `NSRunningApplication` + `DistributedNotificationCenter` single-instance gating so Dock/Finder clicks never spawn duplicate instances; instead focuses (and deminiaturizes) the most recently active open Studio window (`WindowHistory`). `⌘N` opens a new cascaded window to the current/last server (`⇧⌘N` opens the server picker for an additional window, `⌥⌘B` opens the active URL in the default browser, `⌘Q` quits UI while leaving `launchd` active, `⌥⌘Q` stops server & quits), with full `WKUIDelegate`/`WKNavigationDelegate`/`WKDownloadDelegate` support for Studio dialogs, uploads, and downloads. Restarting the backend from CLI/agents uses `launchctl kickstart -k gui/$(id -u)/co.dotfun.led-mapping-studio`.
- **Self-signed LAN HTTPS trust (`LANKeyPin` in `WindowHistory.swift`):** For loopback, `.local`, RFC1918 and Tailscale CGNAT hosts, the launcher saves the SHA-256 of the server's public key per `host:port` on the first window load (`UserDefaults` key `LEDMapPinnedLANKeys`). Later connections must present the same key. A window load with a different key shows a **Trust New Key** sheet with **Cancel** as the default. Discovery probes accept a new or saved key, reject a changed key, and never save one. A server whose probe was rejected stays in the picker as **(security key changed)**, and a remembered server opens its window so the sheet explains the change. All other hosts use standard certificate validation.
  Measures Rayon `plasma_3d` throughput (2,000 LEDs × 1,000 frames, ms/frame) and Rayon Decode-First ternary correlation (50,000 active pixels × 2,000 codewords × 10 RGB frames).
