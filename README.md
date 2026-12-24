<p align="left">
  <a href="https://www.dotfun.co">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/dotfun-logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/dotfun-logo-light.svg" />
      <img alt="dotfun" src="docs/assets/dotfun-logo-light.svg" height="36" />
    </picture>
  </a>
</p>

<p align="left">
  <a href="LICENSE"><img alt="PolyForm Noncommercial 1.0.0" src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-FF3C00?style=flat-square" /></a>
  <a href="https://www.dotfun.co"><img alt="Built by dotfun" src="https://img.shields.io/badge/built%20by-dotfun-100F0F?style=flat-square" /></a>
  <img alt="WLED DDP" src="https://img.shields.io/badge/WLED-DDP%20%3A4048-100F0F?style=flat-square" />
</p>

# 3D Multi-Camera WLED Mapping Studio

Mapping randomly strung LEDs in 3D usually turns into a weekend of pain. You light one pixel at a time, wait ten minutes per camera angle, lose half the string to window reflections, and start over from scratch the first time a strand shifts or you plug in another box.

This repo skips all of that. Point whatever cameras you already own—iPhones, Android phones, MacBooks, USB 4K webcams—at any number of stock ESP32 WLED controllers on your network. Each scan round encodes every LED in ~2 seconds using a DC-balanced ternary error-correcting code over $\mathrm{GF}(3)$, strips out reflections with Strip Viterbi DP, solves true 3D coordinates with hardened multi-round bundle adjustment, patches living scenes in seconds without disturbing untouched lights, and drives every controller in lockstep as one 3D canvas over UDP DDP (`:4048`).

We built it at [dotfun](https://www.dotfun.co) to map living rooms, staircases, whole houses, and trees in the woods without buying proprietary hardware or flashing custom WLED firmware.

---

## How It Actually Works

Most optical mappers flash binary on/off codes that pump camera auto-exposure, or they scan one LED at a time until your battery dies. We took a different call:

1. **DC-balanced ternary ECC + Decode-First NNLS unmixing.** Every LED flashes pure R, G, or B in ~2 seconds using a systematic linear code over $\mathrm{GF}(3)$ with minimum Hamming distance $d_{\min} \ge 3$ (9 frames up to 727 LEDs; 13 frames up to ~59,000 LEDs) that holds ~33/33/33% RGB balance across every frame so unlocked cameras don't pump exposure. The host calibrates a 3×3 color-crosstalk matrix, rejects static lamps and lit walls with a temporal chromatic-swing mask, decodes every active pixel in one vectorized pass, unmixes tight overlapping LEDs with bounded NNLS, and automatically runs strided recovery passes when milky silicone neon or dense COB strips blend together.
2. **Multi-round 3D solver with post-merge hardening & gravity auto-leveling.** Walk around with any phone and tap **SCAN ROUND** to add angles. The solver enforces scale-adaptive baseline and parallax guards (`min(0.25, max(0.03, 0.04 * cam_span))` + `min_parallax_deg >= 5°`), rejects mirror/glass ghost detections with Strip Viterbi DP, stitches separate rooms with robust RANSAC `Sim(3)` consensus (with optional movable **Temp Bridge** controllers), and runs post-merge per-bus jump-spike pruning plus a multi-round isolated 2-view singleton guard so bad cross-room rays never survive. Hardware IMU gravity vectors from Android and iOS—plus 1-click RANSAC vertical-plane auto-leveling—land every zone upright instead of tilted. Click any solved camera frustum in 3D to delete a bad shot and re-solve cleanly.
3. **Paint Unmapped (`P`) & 3D Coverage.** After a successful scan, Studio holds the physical strings in Paint. Unmapped LEDs glow red, interpolated LEDs glow blue, and measured LEDs and temporary bridges stay dark. The viewport includes a strip for LEDs without positions. Use **Stop Paint** or press **P** to release the hold. **Coverage** is a separate view with measured LEDs in green.
4. **Living-scene updates (`Update / Patch Scene`).** Real installations change. Switch scan mode to **Update / Patch Scene** (`patch_update`) or `delta_ternary` and the fast anchored patch solver (~1–2 s) freezes all untouched measured LEDs in place while automatically detecting newly added LEDs and fallen or moved strings (`> 15 px` across 2+ views with `>= 5°` parallax). At scan start, Studio also refreshes live WLED gossip and hardware lengths—backing up `project.json` before shrinking, compacting shrunken tails, growing expanded pins, and appending newly selected boxes at `max(global_id) + 1`. Need to redo or retire a box? Use 1-click **`Re-map`** on a single controller (untouched boxes stay frozen) or **`Remove`** to drop a retired/offline controller cleanly with zero scans.
5. **Multi-scene picker, scene lock & duplicate.** Switch, create, rename, duplicate, lock, or delete saved venues from the top-left **Scene Picker**. Locking a scene protects it with `423 Locked` against accidental scans, round edits, controller removals, or deletion—while still allowing 3D playback, Paint Unmapped, Duplicate, and Re-Solve. Active scene, per-scene shader/speed/brightness/FPS, and shared UI settings persist across refreshes and restarts, syncing live across all open browsers over `/ws` with zero-re-render binary WebSocket 3D previews.
6. **Performant, lock-aware talking WLED monitor.** Studio continuously watches your LAN whenever the active scene is unlocked using passive mDNS (`_wled._tcp` + `_http._tcp`), dynamic WLED `/json/nodes` gossip (~1 seed GET per `/24` subnet every 5 s), and a lightweight 10 s heartbeat with 90 s offline debounce, MAC deduplication, and `uptime`-drop reboot detection. When a WLED controller is power-cycled (even briefly), changes IP, or comes back online, Studio automatically resyncs the live `EffectEngine` so DDP resumes immediately without manual resync. When a new or reconnected WLED joins, Studio pushes a live `/ws` toast and speaks `"<name> online."`; when an active WLED drops off the network, Studio speaks `"<name> offline."`, pushes an offline alert, and highlights that controller's mapped LEDs in **bright RED** on the 3D canvas (even during live playback) until it returns. Speech uses local Qwen3-TTS (`terran-advisor` + optional chime + pitch-preserving `ffmpeg atempo` over `tts-player`, configurable via `LEDMAP_TTS_*`, with `afplay` and opt-in system speech fallbacks and `LEDMAP_MUTE_TTS=1` mute override). Lock the active scene and the watcher **stops completely (0% CPU, 0 background packets)**—resuming immediately when you unlock. Offline controllers show see-through in the controller list, and **Delete** removes any controller from Studio, online or offline, until you add it again by IP.
7. **Lockstep 3D DDP engine, LED Groups & Draggable Parallel Planes, per-scene custom modes & WLED hardware tools.** A dedicated real-time thread (`ddp-rt`) drives all controllers over Best-Effort UDP (`IP_TOS = 0x00`) with a continuous integrated speed clock (no phase jumps while dragging Speed), a 2-second **mode fade** that dissolves the last frame into any mode that starts or hot-reloads (on by default, one blend per frame), `float32` temporal error-diffusion dithering (silky slow fades with zero 8-bit stair-stepping), **Auto-Sync FPS** matched to your slowest WS2812B bus, and **WS2812B bus-latch phase alignment** so short and long strips update at the same millisecond. **LED Groups & Parallel Planes Studio** lets you assign LEDs into named groups (e.g., *Tree*, *Sidewalk*, *Bushes*, *Inside*) using a **Polygon Lasso**, **3D Paint/Erase Brush**, or 1-click **Controller & individual GPIO Pin strand chips**—keeping the 3D viewport completely uncluttered with zero wireframe boxes. Toggle each group independently ON/OFF, assign **any** Parallel Planes animation, built-in 3D shader (including **3D Rainbow Vortex** with live **Reverse Direction** toggle), custom per-scene Python effect, or saved Plane Preset to each group simultaneously (`Multi-Group Show`), and drag/tilt **isolated Cyan/Coral parallel ceiling & floor planes** per group with live physical preview on the real LEDs—automatically hiding & locking the planes whenever you aren't editing a group so you never bump them accidentally. Built-in 1-click tools optimize WLED `/json/cfg` (`wifi.sleep`, FPS cap, `hw.led.ld`, live `no-gc` & `maxbri`, auto-rebooting if LED outputs need RMT re-init), trim oversized ghost LEDs per GPIO pin (losslessly remapping saved scan rounds, `map_3d`, and group LED IDs in place with zero re-solve drift), and export non-locking 2D `/ledmap.json` fallbacks. Studio also reboots every in-use WLED controller each day at local noon, because a controller left up for days can fall into a slow Wi-Fi state that only a reboot clears. Deployment-specific Python shaders hot-reload within `0.5 s` from `projects/<scene>/effects/` (and global custom shaders from `host/effects_custom/`), receiving optional `EffectContext` (`xyz`, controller masks, strand `led_indices`, `bus_lengths`, `groups`, and persistent `state`) plus auto-generated live sliders and boolean toggles, can be previewed offline across multi-angle nighttime bloom renders and KPI checks via `scripts/render_effect_preview.py`, and the standalone Rust binary (`ledmap-rt`) blasts zero-jitter DDP frames at ~0.32 ms per 2,000-LED frame.
   Four **contest modes** (`crown_flash`, `white_is_stillness`, `slipped_solid`, `burning_through`) each show one large 3D event: a horn of light that leaps, a globe seen at three moments at once, a solid that passes through itself, and a seam that burns one world open onto another.

**Stated limits:** Every camera needs to see a few LEDs in common with at least one other view (`>= 8` shared LEDs, fallback `5`) to land in the same 3D zone; disjoint rooms or distant trees solve as separate components until you capture a bridging round (or place a temporary **Temp Bridge** light between them). Reflections on mirrors or glass still need real parallax across at least two physical camera positions to reject cleanly.

---

## What's in This Repo

| Directory | Stack | What it owns |
| :--- | :--- | :--- |
| **[`host/`](host/)** | Python 3.11+ (`uv`), FastAPI, OpenCV, SciPy | Lock-aware 3-tier WLED discovery & voice announcer, diagnostics/optimizer/pin-trimmer, latch-aligned UDP DDP (`:4048`) streamer, auto-HTTPS (`:8443`) Safari Web Cam server, camera fleet manager, ternary ECC scanner, hardened multi-round & anchored-patch 3D solver, real-time 3D effect engine |
| **[`web/`](web/)** | Vite, React, TypeScript, Three.js | Studio, Console and Immersion workspaces, scene picker with lock & duplicate, multi-browser live settings sync, binary WS 3D preview, WLED watch pill / discovery toasts / 1-click `Re-map`, `Remove`, optimizer & Trim Pins modal, camera fleet PIP tray, QR onboarding modal, toggleable (`C`) & click-to-delete 3D camera frustums |
| **[`android-cam/`](android-cam/)** | Kotlin, Camera2 (`minSdk 24`) | Android camera node with manual AE/ISO/focus lock (plus EV+AE-lock fallback for older tablets), hardware gravity sensor, isolated HTTP server (zero CORS, `403` on browser `Origin`), on-phone field remote with busy lock & voice alerts, and 1-tap Wi-Fi self-updater |
| **[`android-studio-client/`](android-studio-client/)** | Kotlin, WebView (`minSdk 24`) | Camera-free Android controller that discovers Studio servers, remembers recent connections, and loads the touch UI without rendering locally |
| **[`ios-studio-client/`](ios-studio-client/)** | Swift, WKWebView (iOS 15+) | Camera-free iPhone controller with Bonjour discovery, recent servers and the same touch UI |
| **[`ios-cam/`](ios-cam/)** | Swift, UIKit, `AVFoundation`, `CoreMotion` | Native iOS 15+ camera companion with manual exposure/focus lock, hardware intrinsics, gravity vector, isolated HTTP server (zero CORS, `403` on browser `Origin`), field remote with busy lock & voice alerts, and OTA `.ipa` support |
| **[`macos-cam/`](macos-cam/)** | Swift, `AVFoundation`, `AppKit` | Native HTTP camera bridge (`:8781`) + live desktop/web viewfinder for local and remote Macs; tolerates external camera locks (`EMEET STUDIO`) without dropping frames |
| **[`rust-engine/`](rust-engine/)** | Rust, `rayon` (`ledmap-rt`) | Standalone zero-jitter 3D DDP player and Rayon parallel benchmark |

---

## Quick Start & Security Posture

Start the macOS camera bridge (`:8781`), FastAPI backend (`:8780` + `:8443`), and Three.js Studio UI (`:5173`) in one shot:

```bash
./scripts/dev.sh
```

Then open `http://localhost:5173`. Studio auto-discovers WLED controllers (passive mDNS + `/json/nodes` gossip), local macOS cameras over `:8781`, and phone cameras over mDNS (`_ledcam._tcp`), UDP broadcast (`:8089`), USB ADB, or HTTPS Web Cam (`/cam`).

### macOS Dock Launcher & Start-on-Boot Service

Install the native macOS Dock launcher (`~/Applications/LED Mapping Studio.app`) and background `launchd` service (`co.dotfun.led-mapping-studio`, start-on-boot enabled):

```bash
./scripts/install-macos-launcher.sh
```

To control a show from a second Mac, install the Dock app on that Mac with `./scripts/install-macos-launcher.sh --client-url=https://<studio-host>` using the server’s actual address. This skips local server installation and keeps network switching available. If this Mac previously hosted Studio, stop its existing background service and disable Start on Boot first. Only one host should stream to a given set of LEDs.

Click the **server name** in Studio or choose **File → Switch Server** (`⌘,`). Choose a live Wi-Fi or Tailscale server, or enter its Studio URL. Check **Use this server by default** to remember it. `⌘N` opens another window on the current server, `⇧⌘N` lets you pick a different server, and `⌥⌘B` opens the browser. The standard installation also offers a local server. Use `--remote-url` for a fixed destination. On a self-signed LAN HTTPS address, the app remembers the server's security key on the first connection and asks before it trusts a different one. [Launcher options](docs/hardware-and-fleet.md#5-macos-dock-app--start-on-boot-service-macos-launcher-scriptsinstall-macos-launchersh-scriptsrun-serversh)

### Running a show

- The top bar holds the scene picker, **Studio**, **Console** and **Immersion** workspaces, and the server name. The speaker toggles scan and selection sounds on this device. Use **Audio** for music response. On small screens, open **•••** for workspaces and controls. Search commands with `⌘K` or `Ctrl+K`.
- **Effect** shows the current animation. Stopping playback dims the map and shows **Playback stopped**. Pause keeps the current frame. **Controller** colors the map by device and **Coverage** shows how LEDs were mapped.
- Drag the top edge of **3D FX** to see more modes, or double-click it to reset. Select a scene layer to edit its LEDs and animation. **S** on a layer solos it. **Play all layers** plays enabled layers together. The bottom brightness and speed sliders adjust the entire show and keep individual settings intact.
- Use **Design**, **Map**, **Devices**, **Audio** and **Field** above the inspector. Toggle **Field overlay** in Design or Map to see mic positions and activity without changing the listening settings.
- Open **Add phone QR** under **Installation** or **Devices → Cameras** for Studio Android, Studio iPhone, Android camera, iPhone camera and Web Cam codes. Tap a code to enlarge it. The Studio client controls an existing server without camera permission or local rendering. Safari works without a signed iPhone download. On the phone, use **Field** for scanning and Paint, or **Touch** to control the show with capture paused.

### Acoustic Field

Light up the mapped LEDs near boxes that hear a sound. Boxes can go wherever the installation needs them. A bright patch shows local sound activity. Silent people and animals can go undetected, and music or wind can trigger the lights.

- **Try it offline.** Open a solved scene in Studio Simulation Mode. Click **Field**, switch it on, then choose **Simulate** and tap or drag near the pins. Start **Living Forest**, **Echoes** or **Fireflies** to see the LED response. Return to **Sound map** to test another spot.
- **Set up the boxes.** Follow the [INMP441 wiring and WLED checklist](docs/hardware-and-fleet.md#acoustic-field-microphone-setup). Use AudioReactive firmware in **Audio Sync → Send** mode on a trusted network. Studio receives levels and frequency bands without recording audio. Turning Field off stops reception only. Senders continue broadcasting until disabled in WLED.
- **Check placement.** Studio assumes one mic at each selected box’s first LED. Verify estimated pins, use **Place** for missing or displaced boxes and select **No mic on this box** for lighting-only controllers. Recheck after a new solve.
- **Test coverage.** In live mode, let the background learn for 15 seconds. Choose **Walk test**, make the selected sound and tap your position within two seconds. Repeat with music playing. **Spread** changes only the illuminated area. See the [research and field test guide](docs/acoustic-field-research.md).

### Audio Reactive (macOS 15 or later)

Run `./scripts/build-macos-audio.sh` on the Mac hosting Studio, then open the **Audio** tab and turn on **Audio Reactive**. Allow System Audio Recording for **StudioAudio** on that Mac. Play and pause music in VLC or any app using the default output. Studio follows the whole mix, including notifications. Silence lets the original animation continue.

**Strength** starts at 50%, the former maximum. Turn it down for gentle movement or up for wider, faster motion with the same limit on shading. **Sensitivity** controls how readily the detector picks up quieter beats. Under **Motion mix**, adjust **Pulse** for the beat, **Flow** for longer phrases and **Shimmer** for high notes. Each runs from 0 to 200%. **Reset mix** returns those three controls to 100% and keeps your strength, sensitivity and speaker timing. Each mode interprets the music in its own way. For example, the moons in *The Sixth Colour* expand and drift back into place, while a ripple travels along the curtain in *Aurora Veil*.

The **Audio** button shows a live mini meter. Open it to see the sound scroll past a white **Speaker now** line. Studio follows the rhythm across bass, midrange and treble, so quieter beats can still move the lights when the bass drops out. The graph’s border pulses gold as each detected beat crosses that line. A tempo estimate appears when the rhythm is stable. The three meters show what the detector hears before you apply the mix. The dashed cyan **Light target** shows the intended timing after manual adjustment. It overlaps the white line at zero adjustment.

With music audible, click **Calibrate Sync** and allow microphone access for **StudioAudio**. Keep the music playing for eight seconds. **Re-sync** repeats the check whenever you want. Studio remembers each output’s timing and manual adjustment separately. Move **Fine adjustment** left for earlier lights or right for later lights. If the music is too quiet or repetitive for a reliable match, Studio keeps your previous calibration.

The helper processes audio locally and saves no recordings. Studio clients on the host or through Tailscale Serve can initiate the brief built-in microphone check after macOS grants permission. Switching Audio Reactive off stops capture. See [audio timing and API](docs/api-and-ui.md#audio-reactive) for details.

### Security & Private Tailnet HTTPS

Studio is locked down by default and designed to run either locally on loopback or behind Tailscale HTTPS:

- **Loopback-only by default:** FastAPI, Vite, and the local `macos-cam` bridge bind to `127.0.0.1`.
- **Same-origin browser guard:** Cross-origin HTTP writes are rejected with `403`, cross-origin WebSocket upgrades are closed with `1008`, and forwarded `X-Forwarded-Proto`/`X-Forwarded-Host` headers are strictly validated (`400` on malformed values).
- **Private Tailnet HTTPS (recommended for multi-device use):** Connect Tailscale and run:
  ```bash
  ./scripts/serve-tailnet.sh
  ```
  The backend stays on loopback (`127.0.0.1`), disables the self-signed `:8443` sidecar, exports `LEDMAP_PUBLIC_ORIGIN=https://<machine>.<tailnet>.ts.net` for QR codes and `X-Studio-Host` phone callbacks, and lets Tailscale Serve terminate trusted HTTPS—your Tailnet grants decide who can connect.
- **Tailnet + Wi-Fi LAN Instant Web Cam (non-Tailnet phones on your Wi-Fi):** Pass `--lan-cam` (or `LEDMAP_LAN_CAM=1`):
  ```bash
  ./scripts/serve-tailnet.sh --lan-cam
  ```
  Keeps the main HTTP server loopback-only (`127.0.0.1:8780`) behind Tailscale Serve while enabling the companion self-signed HTTPS `:8443` sidecar (`LEDMAP_HTTPS_BIND_HOST=0.0.0.0`), so the **Add Phone** modal shows **both** the Tailnet HTTPS QR and a **Wi-Fi LAN HTTPS (`https://<server-lan-ip>:8443/cam`)** QR for guest/non-Tailnet phones on the same network.
- **Isolated mobile camera servers:** Android and iOS camera nodes emit zero CORS headers, reject any request carrying a browser `Origin` header with `403 Forbidden`, and validate `X-Studio-Host` URLs strictly.
- **Opt-in trusted LAN dev mode:** On an isolated trusted LAN without Tailscale, explicitly opt in to non-loopback binding:
  ```bash
  LEDMAP_BIND_HOST=0.0.0.0 ./scripts/dev.sh
  ```

### Voice Monitor Configuration

When the active scene is unlocked, newly discovered or reconnected WLED controllers are announced aloud via `WLEDAnnouncer`. Tune or disable speech with environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LEDMAP_TTS_URL` | `http://127.0.0.1:5002/v1/text-to-speech/terran-advisor/stream?speed=1.6&format=wav` | Local Qwen3-TTS WAV stream synthesis endpoint (pitch-preserved via `ffmpeg atempo` when installed) |
| `LEDMAP_TTS_BLEEP_PATH` | `~/.claude/custom/sounds/terran_advisor_bleep.mp3` | Optional chime played before spoken announcements |
| `LEDMAP_TTS_PLAYER_SOCK` | `~/.claude/custom/tts-player/player.sock` | Optional serialized `tts-player` Unix socket (falls back to `afplay` / `paplay` / `aplay`) |
| `LEDMAP_TTS_RATE` | `1.5` | Pitch-preserving speech playback speed multiplier |
| `LEDMAP_TTS_VOLUME` | `0.33` | Announcement and chime volume multiplier |
| `LEDMAP_TTS_SYSTEM_FALLBACK` | `0` when `LEDMAP_TTS_URL` is set | Set to `1` to allow fallback to system `say` / `spd-say` / `espeak-ng` if local TTS is unreachable |
| `LEDMAP_MUTE_TTS` | *(unset; auto-muted in pytest)* | Set to `1` to silence host voice alerts while keeping live UI toasts active |

Prefer running each service by hand?

```bash
(cd macos-cam && swift build -c release)
(cd host && uv sync && uv run uvicorn ledmap.api.server:app --host 127.0.0.1 --port 8780)
(cd web && npm install && npm run dev)
```

---

## Offline Simulation Mode & Sharing Modes

Develop and preview new 3D modes on any Mac or Linux laptop with **zero WLED controllers or cameras on the network**:

1. **Export a shareable scene bundle:** In Studio, open **Scenes → Export** to download a compact `<scene>.ledscene.zip` (~300 KB; strips raw 2D scan rounds by default while keeping the 3D map, controllers, LED groups, plane presets, custom `.py` modes, and an auto-generated **`MODE_GUIDE.md`** with your venue's exact geometry and shader API).
2. **Launch Simulation Mode on another computer:**
   ```bash
   ./scripts/sim.sh path/to/scene.ledscene.zip
   ```
   Starts Studio in zero-UDP Simulation Mode (`LEDMAP_SIMULATION=1`), skips macOS camera builds, treats saved controllers as virtually online, and streams a smooth 30 FPS 3D preview. You can also toggle **SIM MODE** anytime in the top HUD or drag-and-drop a `.ledscene.zip` onto the 3D canvas.
3. **Develop & preview modes live:**
   - Click **+ New Mode** in the **3D FX** drawer to scaffold a custom Python shader and edit it directly in Studio's built-in **Code Editor** (`⌘S` hot-reloads live with inline syntax/runtime tracebacks), or open the `.py` file in your IDE / AI coding assistant alongside `MODE_GUIDE.md`.
   - Use the **3D Preview** controls for **Night** mode (true-dark background & off-LED floor), **Bulb** size, **Pause / Step / t=0**, and **● Rec 6s** to save a `.webm` preview clip.
4. **Share back to the live venue:** Click **Copy**, **↓ .py**, or **Export Pack** (`.ledmodes.zip` with modes + LED groups + plane presets). On the live venue Studio, drag-and-drop the `.py` or `.ledmodes.zip` onto the 3D canvas to hot-load and run it on your real WLEDs immediately.

---

## Phone Fleet & Field Workflow

You shouldn't have to sprint back to a laptop between camera angles.

- **Phone QR setup:** Use the persistent **Phone QR** button in the Studio header or **Installation → Add phone QR**. The branded modal remembers the last tab. **Cam app** is the first-open default and keeps the existing camera APK, iPhone, Web Cam, and shared install codes together. **Studio** contains native Studio controller QR codes for Android and iPhone plus a zero-install Studio Web controller. Studio clients control an existing server without camera permissions or local rendering.
- **Instant iPhone / Any-Phone Web Cam (zero install):** Scan the **Web Cam** QR code (`https://<machine>.<tailnet>.ts.net/cam` over Tailscale Serve, or `https://<host-ip>:8443/cam` in opt-in LAN mode). Tap Start Camera and your phone joins the fleet immediately with live preview, gravity sensing, and field scan buttons.
- **Android APK over Wi-Fi or USB:** Scan the `/install` QR code to download and install the native Camera2 APK, or plug in phones with USB debugging and run `./scripts/install-android.sh`. Rebuilding the APK lights up an amber **Update** button on connected Android phones for 1-tap Wi-Fi self-updates.
- **Native iOS App (`ios-cam/`):** For manual exposure/ISO/focus lock on iPhones, open `ios-cam/LEDMapCam.xcodeproj` in Xcode (or run `./scripts/install-ios.sh --team <TEAM_ID>`).
- **Trigger scans from the field:** Every phone (Safari Web Cam, Android, and iOS) exposes **SCAN ROUND**, **PAINT** (toggles Paint Unmapped: unmapped LEDs RED, interpolated BLUE, measured OFF, green button while on), **Undo**, and **FX** toggle—automatically locking controls across all phones while Studio is busy and playing start/complete voice cues. The native Android and iOS apps keep their controls upright when you hold the phone at 90, 180, or 270 degrees. A scan waits until every camera is held steady before it flashes the first frame, and while a scan runs the scan button on every phone and in desktop Studio becomes **Cancel Scan**.

---

## Adding Remote Macs

Deploy `macos-cam` to another Mac on your Tailnet or trusted LAN:

```bash
./scripts/deploy-macos-cam.sh <remote-mac> 8781
```

When launched on a remote Mac with an active desktop session, `deploy-macos-cam.sh` binds explicitly to the remote Mac's detected Tailscale (or LAN) IPv4 address, starts the camera bridge on `:8781`, **and automatically opens a live Camera View window on that Mac's screen** (with camera switcher, exact FOV framing grid/crosshair, mirror toggle, and always-on-top pin) so you can aim the camera directly from the remote Mac. Pass `--headless` to skip the desktop window, or open `http://<remote-mac>:8781/` in any browser for the built-in web viewfinder.

One macOS catch: headless SSH cannot pop the macOS camera permission prompt. On a brand-new remote Mac, open Terminal once on that Mac's desktop, run `~/ledmap-macos-cam --port 8781 --bind <remote-ip>`, and click **Allow**—the live Camera View window opens automatically. When `deploy-macos-cam.sh` is re-run later, it keeps an existing desktop bridge's permission intact (or starts the bridge automatically once SSH `authorizationStatus == 3`) and launches the desktop viewfinder as a separate Aqua `--viewer` process.

---

## High-Speed Rust Player (`ledmap-rt`)

Once a project is mapped, you can close Python and run effects straight from compiled Rust:

```bash
cd rust-engine && cargo build --release

# Drive all mapped WLED controllers in a saved project at 60 FPS
./target/release/ledmap-rt play ../projects/<project>/project.json plasma_3d 60 0.8

# Run the Rayon 3D shader + ternary decoder benchmark
./target/release/ledmap-rt bench
```

Built-in `ledmap-rt` effects: `plasma_3d`, `expanding_sphere`, `helix_vortex`, `axis_test`, and `sweep_plane`.

---

## Deep Docs & Verification

Every subsystem has one owning reference doc under `docs/` (and [`AGENTS.md`](AGENTS.md) enforces keeping both those docs and this README current):

- **[`docs/targeting-and-3d-solver.md`](docs/targeting-and-3d-solver.md)**—Ternary ECC codebook, Decode-First NNLS unmixing, multi-round 3D pose solver, Strip Viterbi DP, robust `Sim(3)` cross-zone stitching, post-merge spike/singleton filtering, anchored patch solver, sparse BA, and auto-leveling.
- **[`docs/hardware-and-fleet.md`](docs/hardware-and-fleet.md)**—Camera HTTP/MJPEG protocol & origin hardening, discovery transports, Android Camera2, native `ios-cam` & Safari HTTPS Web Cam, `macos-cam`, 3-tier lock-aware WLED discovery & voice announcer, latch-aligned WLED DDP streaming, WLED optimizer & pin trimming, and `ledmap-rt`.
- **[`docs/api-and-ui.md`](docs/api-and-ui.md)**—FastAPI REST/WebSocket contract, scene locking/duplication/patching, multi-scene storage & persistent settings, Tailscale grants authorization boundary, custom Python shaders, and the Three.js Studio UI.
- **[`.agents/skills/wled-remap-and-trim/SKILL.md`](.agents/skills/wled-remap-and-trim/SKILL.md)**—Reusable, venue-agnostic agent skill for onboarding a new WLED box or split strand (`1000`/pin probe → `patch_update` + Paint Unmapped RED loop → human-gated exact physical pin trim).

Verify every component you touch:

```bash
(cd host && uv run --extra dev pytest -v)
(cd web && npm run build)
(cd android-cam && ./gradlew assembleDebug)
(cd ios-cam && xcodegen generate && xcodebuild -project LEDMapCam.xcodeproj -scheme LEDMapCam -sdk iphoneos -configuration Debug CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" build)
(cd macos-cam && swift build -c release)
(cd rust-engine && cargo build --release)
```

---

## License & No-Babysitting Disclaimer

Copyright © 2026 **dotfun LLC**. Released under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see [NOTICE](NOTICE)).

- **Free for personal & non-commercial use:** You may use, modify, and share this software for hobby projects, personal study, private entertainment, research, and qualifying noncommercial organizations.
- **Commercial / paid professional use requires a license:** Neither this software nor any modifications or derivative works based on it may be used for paid professional, client, event, or commercial purposes without a separate commercial license from **dotfun LLC**. To inquire about commercial licensing, email **[connect@dotfun.co](mailto:connect@dotfun.co)**.

**Use this at your own risk.** We aren't in charge of your rig, and we aren't responsible for what happens when you run it. This software comes strictly **"AS IS"** with zero warranty and zero liability. If you overload a 5V power supply, drop a phone off a ladder, point a tripod into a puddle in the woods, or blast 2,000 LEDs at 100% white into your neighbor's bedroom at midnight—that's on you.

---

<p align="left">
  Built with curiosity and too many ESP32s by <a href="https://www.dotfun.co"><strong>dotfun</strong></a>—<strong>Run Good · Look Good · Feel Good</strong>.<br />
  <em>No Smoke, No Mirrors. Fluff Free, Fun Forward.</em>
</p>
