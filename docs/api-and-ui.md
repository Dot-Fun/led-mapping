# API, Effect Engine & Studio UI Reference

> **Maintenance:** Update this file whenever modifying `host/src/ledmap/api/`, `host/src/ledmap/engine/`, `host/src/ledmap/storage.py`, `host/src/ledmap/models.py`, or `web/`.

---

## 1. Data Model & Persistence

Files live under `projects/` at repo root (`host/src/ledmap/storage.py`, `models.py`, `cameras/manager.py`):

- **`projects/<safe_name>/project.json`** — Serialized `ProjectData` (`name`, `created_at`, `controllers`, `led_table`, `rounds`, `map_3d`, `effect_settings`). `_safe_name()` collapses non-`[A-Za-z0-9._-]` characters to `-` (fallback `"default"`). Server boots into the persisted `active_project` from `.studio_settings.json` via `ProjectStore.load_last_active_or_default()`.
- **`projects/.studio_settings.json`** — Server-backed shared Studio UI settings (`active_project`, `color_mode`, `show_cameras`, `show_pip`, `auto_pause_pip`, `scan_mode`, `scan_brightness`, `scan_settle_ms`, `walk_interval_sec`, `last_online_wled_macs`), persisted across refreshes/restarts and live-synced over `/ws` to all open browsers. `last_online_wled_macs` persists the armed online WLED MAC baseline so locked restarts and unlock transitions avoid re-announcing already-known controllers.
- **`projects/camera_profiles.json`** — Map of `{camera_id: CameraIntrinsics}` (`fx`, `fy`, `cx`, `cy`, `dist` [5], `source`). Loaded by `CameraFleetManager` on startup and updated by ChArUco calibration.

### Core Models (`models.py`)

| Model | Key Fields |
|---|---|
| `WLEDController` | `id`, `name`, `ip`, `led_count`, `version`, `arch`, `online`, `selected`, `mac`, `bridge_only`, `max_pin_leds`, `bus_lengths` |
| `CameraNode` | `id`, `name`, `platform` (`macos\|android\|ios\|web\|http`), `transport` (`local\|wifi\|usb_adb\|browser\|manual`), `base_url`, `device_param`, `width`, `height`, `battery`, `online`, `enabled`, `config_locked_by_other_app`, `intrinsics`, `gravity_cam` |
| `LEDDescriptor` | `global_id`, `controller_id`, `controller_name`, `led_index` |
| `ScanRound` | `round_id` (`round_001`), `label`, `mode` (`ternary_ecc\|delta_ternary\|sequential`), `created_at`, `duration_sec`, `enabled`, `views: ViewObservations[]` |
| `ViewObservations` | `view_id` (`"{round_id}:{camera_id}"`), `round_id`, `camera_id`, `camera_name`, `width`, `height`, `intrinsics`, `detections: dict[int, list[Candidate2D]]` (best-first), `color_matrix`, `gravity_cam`, `timestamp` |
| `Map3DResult` | `leds: MappedLED3D[]` (`source`: `measured\|interpolated\|unmapped`, `views_count`, `reproj_error_px`, `confidence`, `component_id`, `uncertainty`), `cameras: SolvedCameraPose[]`, `components: ComponentSummary[]`, counts, `median_reproj_px`, `solve_time_sec`, `scale_meters_per_unit`, `rotation_euler_deg` |

### Append-Only Sparse-Safe `led_table` Invariant

Once `project.led_table` exists, `POST /api/scan/start` refreshes `ip`/`online` on existing project controllers and **appends** newly selected controllers starting at `max(global_id) + 1`. Existing `global_id`s are preserved intact so earlier `ScanRound.views[*].detections` remain valid when expanding to additional WLED controllers mid-project. All flat RGB/XYZ buffers (`EffectEngine`, `DDPStreamer`, `scanner.py`, `paint-coverage`, `blink-led`) are sized via `led_table_capacity(led_table)` (`max(global_id) + 1`) and look up descriptors by `global_id` dict; unselected or `bridge_only` controllers are excluded via the active controller list and engine masks without shrinking `led_table`. `validate_project_integrity()` checks for duplicate `global_id`s, out-of-bounds `led_index`es, and buffer truncation on every `sync_engine_scene()`.

---

## 2. FastAPI REST & WebSocket Contract

Server entry: `host/src/ledmap/api/server.py` (port `8780`). Lifespan starts `WLEDAnnouncer`, syncs `WLEDRegistry` to the active scene's lock state (`sync_wled_watcher()` — active discovery/voice alerts when unlocked; when locked, discovery and voice alerts stop while a silent known-controller liveness probe runs on startup and every `45 s` unless in simulation mode or `PYTEST_CURRENT_TEST`), starts `CameraFleetManager` + `HttpsSidecar` (`:8443`, bound to `LEDMAP_HTTPS_BIND_HOST` or `LEDMAP_BIND_HOST`, default `127.0.0.1`; disabled when `LEDMAP_DISABLE_HTTPS=1`), syncs the effect scene, and cleanly stops engine/fleet/WLED/announcer/DDP on shutdown. The browser API is same-origin (matching scheme and host): cross-origin writes (`403`) and WebSockets (`1008`) are rejected, while native camera clients without a browser `Origin` header remain supported. Forwarded `X-Forwarded-Proto`/`X-Forwarded-Host` headers are strictly validated (`400` on malformed values). Camera routes use `{camera_id:path}` so IDs containing colons or slashes route safely. Browser-camera JPEG uploads are capped at 20 MiB for captures and 4 MiB for previews (`413` on oversize).

### REST Endpoints

| Group | Method & Path | Body / Query & Behavior |
|---|---|---|
| **Controllers** | `GET /api/controllers` | Returns `{controllers, watching}` — list of known WLED controllers plus live `watching` boolean (`WLEDRegistry.is_watching`). |
| | `POST /api/controllers/refresh` | Runs `poll_nodes_gossip_once()` (when unlocked) + `refresh_all()`, syncs engine scene, and returns `{controllers, watching}`. |
| | `POST /api/controllers/add` | `{ip}` — Probe IP and register (404 if unreachable). Also clears the deleted mark set by `DELETE /api/controllers/{controller_id}`. |
| | `DELETE /api/controllers/{controller_id}` | Deletes a controller from Studio, online or offline. A controller in the active scene is first removed from it the same way as `DELETE /api/projects/controllers/{controller_id}` (auto-backup, needs an unlocked scene). The registry then drops it and records its MAC in `StudioSettings.forgotten_wled`, so mDNS, gossip and heartbeat discovery skip it. Loading a scene that names the controller, or adding it by IP, clears the mark. The Studio controller list shows offline controllers see-through with a dashed border, and their **Delete** control stays enabled. |
| | `POST /api/controllers/{controller_id}/select` | `{selected}` — Toggle scan inclusion. |
| | `POST /api/controllers/select-all` | `{selected}` — Bulk toggle all controllers. |
| | `POST /api/controllers/{controller_id}/bridge` | `{bridge_only}` — Toggle movable temporary light bridge mode (flashes during scans as per-round tie points, excluded from fused 3D map, coverage stats, and 3D FX). |
| | `POST /api/controllers/{controller_id}/identify` | Stops effect engine; flashes white/cyan/white/black via DDP. |
| | `GET /api/controllers/diagnostics` | Parallel live probe of all WLEDs returning `optimized`, `issues`, `hw_max_fps`, `live_fps`, `fps_cap`, `rssi`, `wifi_sleep`, `no_gc`. |
| | `POST /api/controllers/{controller_id}/optimize` | Patches single ESP32 `/json/cfg` (`wifi.sleep=false`, `hw.led.fps=0`, `if.live.no-gc=true`) preserving pins & Wi-Fi. |
| | `POST /api/controllers/optimize-all` | Optimizes every reachable WLED flagged `Needs Tune`. |
| | `GET /api/controllers/pin-trim-preview` | Probes project WLED `/json/cfg` vs mapped LEDs per GPIO pin to report oversized ghost LEDs and projected wire FPS / UDP packet savings. |
| | `POST /api/controllers/trim-pins` | `{targets?: {controller_id: [bus0_len, ...]}}` — Backs up `project.json`, resizes WLED `hw.led.ins` safely, and losslessly remaps shifted Bus 1 indices, contiguous `global_id`s, `valid_from_round`, and existing `map_3d.leds` in place (only solving if `map_3d` does not exist yet). |
| | `GET /api/controllers/{controller_id}/ledmap2d.json` | Generates upright 2D WLED `ledmap.json` projection from solved 3D map. |
| | `POST /api/controllers/{controller_id}/upload-ledmap2d` | Uploads non-locking `/ledmap.json` to WLED flash via `/upload` for native 2D fallback when Studio is stopped. |
| **Cameras & Cal** | `GET /api/cameras` | List local macOS + Android + manual camera nodes. |
| | `POST /api/cameras/refresh` | Re-probe mDNS, UDP `:8089` beacons, and ADB devices. |
| | `POST /api/cameras/add` | `{base_url}` — Register HTTP camera node (`transport="manual"`). |
| | `POST /api/cameras/{camera_id:path}/enable` | `{enabled}` — Toggle scan participation. |
| | `POST /api/cameras/{camera_id:path}/config` | Arbitrary camera config JSON (e.g. `led_preset`, `ae_lock`, `awb_lock`, `af_lock`). |
| | `POST /api/cameras/lock-all` | Lock exposure, white balance, and focus for LEDs across enabled cameras. |
| | `GET /api/cameras/{camera_id:path}/snapshot` | Proxies `/capture?fresh=0` (2.0 s timeout) as `image/jpeg`. Used by `CameraPreview.tsx` (~2–3 FPS staggered short-lived fetches, auto-paused when hidden/scanning/disabled) so browsers never exhaust their 6-socket HTTP/1.1 pool with 6+ cameras. |
| | `GET /api/cameras/{camera_id:path}/preview` | Proxies MJPEG (`multipart/x-mixed-replace; boundary=ledcamframe`). |
| | `GET /api/calibration/charuco.png` | Renders printable/displayable ChArUco calibration PNG. |
| | `POST /api/cameras/{camera_id:path}/calibrate` | `{num_frames=8, delay_ms=900}` (clamped 4–20); broadcasts `cal_progress`; saves intrinsics to `camera_profiles.json`; returns `{intrinsics, rms_px, usable_frames}`. |
| **Projects & Scans** | `GET /api/projects` | Returns `{projects, active}` (each item includes `locked`, `rounds`, `total_leds`, `measured_count`, `interpolated_count`, `median_reproj_px`). Reuses summaries for files with unchanged identity, size and modification time. |
| | `POST /api/projects` | `{name}` — Stops FX/paint hold, creates/activates scene, clears `bridge_only` & selects online WLEDs, persists `active_project`, syncs all browsers. |
| | `POST /api/projects/{name}/load` | Stops FX/paint hold, loads saved scene, restores its saved `effect_settings`, syncs WLED selection, persists `active_project`, syncs all browsers. |
| | `POST /api/projects/{name}/rename` | `{new_name}` — Safely renames scene folder & updates `active_project` if active. |
| | `POST /api/projects/{name}/lock` | `{locked}` — Locks or unlocks a scene (`ProjectData.locked`, persisted in `project.json`), calls `sync_wled_watcher()` when toggling the active scene (stopping WLED mDNS/discovery/voice alerts on lock while running silent known-controller liveness probes, and resuming full discovery on unlock), and returns `{ok, name, locked, wled_watching}`. Locked scenes return `423 Locked` on scans, round edits/deletions, controller sync/removal/reset, and scene deletion while still allowing playback, Paint Unmapped, Duplicate, and Re-Solve. |
| | `POST /api/projects/{name}/duplicate` | `{new_name}` — Clones a scene into a new unlocked copy (works even when the source scene is locked). |
| | `GET /api/projects/{name}/export` | `?include_rounds=false` — Downloads a compact `.ledscene.zip` (`manifest.json`, auto-generated `MODE_GUIDE.md`, `project.json`, and `effects/*.py`). Strips raw 2D scan rounds by default for ~300 KB shareable simulation bundles. |
| | `POST /api/projects/import` | `?filename=&target_name=&auto_sim=true` (raw body) — Imports a `.ledscene.zip` or `project.json` without clobbering existing scenes, loads it, and auto-enables Simulation Mode when 0 WLEDs are online. |
| | `GET /api/projects/{name}/export-modes` | `?include_global=false` — Downloads `<name>.ledmodes.zip` containing `scene_effects/*.py`, `presets.json` (`plane_presets`, `led_groups`, `effect_settings`), and `MODE_GUIDE.md`. |
| | `POST /api/controllers/sync-scene` | Runs `poll_nodes_gossip_once()` + `refresh_all()` and reconciles active scene controllers (`sync_project_controllers_with_live`): drops vanished tail LEDs on shrunken boxes (auto-backing up `project.json`), appends newly grown pins and newly selected boxes at `max(global_id) + 1`, and marks new LEDs `unmapped` in `map_3d`. |
| | `DELETE /api/projects/controllers/{controller_id}` | Removes a retired / taken-down controller from the active scene (auto-backup, compacts `led_table`, `ScanRound`s, `valid_from_round`, and `map_3d` with 0 scans). |
| | `POST /api/map/reset-controller` | `{controller_id}` — Optional 1-click force-clear of one controller (`valid_from_round = next_round`, marks its LEDs `unmapped` in `map_3d` so Paint Unmapped lights it RED for re-scanning while untouched controllers stay frozen). |
| | `DELETE /api/projects/{name}` | Deletes scene folder (blocked if locked (`423`) or if it's the sole remaining scene (`400`)); switches cleanly if active. |
| | `GET /api/settings` | Returns shared persisted `StudioSettings`. |
| | `POST /api/settings` | Partial update of shared `StudioSettings`; persists to `.studio_settings.json` and broadcasts `ui_settings` over `/ws` to all open browsers. |
| | `GET /api/project` | Returns `{project, project_rev, scanning, scan_progress}` using a `project_rev`-cached lean UI summary (strips `led_table`, raw `detections` dicts in favor of `detection_count`, and `unmapped` LEDs). The encoded response is reused between scans. Pass `?full=true` for raw `ProjectData`. |
| | `POST /api/scan/start` | `{mode="ternary_ecc"\|"patch_update"\|"delta_ternary"\|"sequential", label="", brightness=140, settle_ms=110, paint_after_scan=false}`. When requested, start Paint only after saving the round. A Paint failure leaves the round intact and adds a warning to `summary_text`. The response includes `paint_holding`. Guards with `scan_lock` (409 if busy) & `require_unlocked` (423 if locked), stops engine, automatically runs `poll_nodes_gossip_once()` + `refresh_all()` and syncs live WLED lengths (`sync_project_controllers_with_live`). `delta_ternary` flashes ~15% measured anchors + all unmapped/new/grown LEDs from `led_table`. `patch_update` & `delta_ternary` run fast `solve_anchored_patch_3d` (~1–2 s, auto-detecting new & physically moved LEDs with zero drift to untouched lights) when an existing map has `>= 20` measured LEDs, auto-falling back to full `solve_multi_round_3d` if `< 2` views anchor. |
| | `POST /api/scan/cancel` | Cancels the running scan task at any stage (steady wait, capture, or solve). The pending `POST /api/scan/start` answers `409 "Scan cancelled"`, a round already appended for the solve is removed, nothing is saved, and `scan_failed` is broadcast. Returns `409` when no scan is running. |
| | `POST /api/rounds/{round_id}/toggle` | `{enabled}` — Flips round flag and saves (caller invokes `/api/map/solve` to re-solve). |
| | `POST /api/rounds/undo-last` | Pops last round, re-solves, saves, syncs scene. |
| | `DELETE /api/rounds/{round_id}/views/{camera_id:path}` | Removes a single camera shot from `round_id` (drops round if empty), re-solves preserving prior scale/rotation, saves, syncs scene. Exposed in Studio via clicking any 3D camera frustum (`Delete Shot`). |
| | `DELETE /api/rounds/{round_id}` | Removes round, re-solves, saves, syncs scene. |
| **3D Map & Tools** | `POST /api/map/solve` | `{interpolate_occluded=true, max_interp_gap=8, scale_meters_per_unit=1.0, rotation_euler_deg=[0,0,0]}` — Re-solves, saves, syncs scene. |
| | `POST /api/map/auto-level` | Re-solves base `[0,0,0]`, RANSAC-fits dominant vertical plane (`\|ny\| < 0.5`, >=10 measured LEDs in component 0), solves exact `Rx(pitch)` + `Ry(yaw)` Euler `[pitch, yaw, 0.0]` so wall faces `+Z`, re-solves, saves, syncs. |
| | `POST /api/map/paint-coverage` | Stops engine; paints physical LEDs via DDP with **measured LEDs + temporary bridges OFF `(0,0,0)`**, **interpolated LEDs bright BLUE `(0,0,255)`**, and **unmapped LEDs bright RED `(255,0,0)`**, holding continuously via a `0.8 s` DDP keepalive loop so WLED's ~2.5 s live timeout never reverts it until a scan, effect, identify, or blink takes over. Turns the hold on or refreshes it. Returns `holding: true`. |
| | `POST /api/map/paint-coverage/stop` | Releases the Paint Unmapped hold and returns `holding: false`. Sends no blackout frame, so WLED returns to its own preset after its live timeout. Has no busy guard. |
| | `POST /api/map/blink-led` | `{global_id, duration_ms=1200}` (max 3s). Pauses engine if running, lights single LED white, restores engine or blackouts. |
| | `GET /api/map/export` | Returns raw `Map3DResult` JSON. |
| **Effects** | `GET /api/effects` | Returns `{effects, state}` (includes hot-loaded custom effects, `sync_fps`, `sync_latch`, `mode_fade`, `recommended_fps`, `effective_fps`, `bottleneck_controller`, `max_bus_latch_ms`). Checks both shader directories immediately and preserves animation state for unchanged directories. |
| | `POST /api/effects/start` | `{effect_id?, fps?, brightness?, master_speed?, params?, sync_fps?, sync_latch?, mode_fade?}` — Syncs scene and starts DDP render loop. |
| | `POST /api/effects/update` | Live-updates `effect_id`, `fps` (5–120), `brightness` (0.05–1.0), `master_speed` (0.1–3.0, default 1, scales the show clock independently of layer speed), `sync_fps`, `sync_latch`, `mode_fade`, and merges `params` via thread-safe `update_live()`. |
| | `POST /api/effects/stop?blackout=false` | Stops loop; optionally blackouts WLEDs (skipped in Simulation Mode). |
| | `POST /api/effects/toggle` | Starts or stops engine (`blackout=false`), returns `{running, summary_text}`. |
| | `POST /api/effects/sim-control` | `{action: "pause"|"resume"|"step"|"reset", step_dt?}` — Freezes, single-steps, or resets `EffectEngine` phase time (`t=0`) for deterministic mode debugging. |
| | `POST /api/effects/custom/new` | `{name, scope="scene"|"custom"}` — Scaffolds a starter `.py` 3D shader on disk, hot-reloads, and starts it. |
| | `GET /api/effects/custom/{effect_id:path}/source` | Returns `{effect_id, filename, scope, path, code, error}` (or raw `.py` download with `?download=true`). |
| | `PUT /api/effects/custom/{effect_id:path}/source` | `{code}` — Saves `.py` atomically to disk, forces hot-reload, and returns any syntax/load `error` immediately. |
| | `POST /api/effects/custom/import` | `?filename=&scope=scene&merge_presets=true&activate=true` (raw body) — Imports a single `.py` shader or `.ledmodes.zip` pack, merging `plane_presets`/`led_groups` without altering `map_3d` or scan rounds. |
| **Plane Presets** | `GET /api/plane-presets` | Lists saved `PlanePreset`s (`corridor`, `animation`, `params`) for the active scene. |
| | `POST /api/plane-presets` | Saves/updates a named `PlanePreset` in `ProjectData.plane_presets` (allowed even when scene is locked). |
| | `POST /api/plane-presets/{preset_id}/activate` | Loads & immediately starts `plane_corridor` with the saved preset's planes, animation, and sliders. |
| | `DELETE /api/plane-presets/{preset_id}` | Deletes a saved `PlanePreset` from the active scene. |
| **LED Groups** | `GET /api/groups` | Lists painted/shaped `LEDGroup`s (`id`, `name`, `color`, `enabled`, `led_ids`, optional 3D `shape` (`box`/`prism`/`sphere`), isolated `corridor`, `animation`, `brightness`, `params`). |
| | `POST /api/groups` | Creates a new `LEDGroup` (optional `led_ids`, `controller_ids`, or 3D `shape` + `capture_from_shape`, auto-fits its isolated parallel planes). |
| | `PATCH /api/groups/{group_id}` | Live-updates group enable/disable, painted `led_ids`, 3D `shape` / `clear_shape` / `capture_from_shape`, isolated `corridor` planes, `animation` (any plane anim, built-in shader, or custom per-scene effect), `brightness`, or `params` and hot-syncs `EffectEngine`. |
| | `DELETE /api/groups/{group_id}` | Deletes an `LEDGroup`. |
| | `POST /api/groups/play` | Starts `group_show` for all enabled groups and clears solo and previews. Pass `params.solo_group_id` to effects/start to audition one group, including a muted group, without changing its saved enabled flag. |
| **Mobile Install / Web Cam** | `GET /api/status` | Lightweight Studio work-state payload (`busy`, `scanning`, `task`, `stage`, `pct`, `message`, `work_seq`, `completion_seq`, `last_completion_status`, `last_completion_message`, `wled_watching`, `paint_holding`, `integrity_warnings`) polled by Android/iOS companions and embedded in `/api/webcam/{register,poll,preview-frame}` so all phones lock action buttons while work is running and play Terran advisor voice announcements on scan start & completion; mutating endpoints return `409 Conflict` while busy. `integrity_warnings` surfaces any `validate_project_integrity()` issues from the latest scene sync. |
| | `GET /api/audio/{clip_name}` | Serves bundled Terran advisor (`*bleep*` + `speed=1.6` / `atempo=1.5`) voice clips (`scan_started.mp3`, `scan_complete.mp3`) for Studio UI and Safari Web Cam `/cam`. |
| | `GET /cam` | Standalone zero-install Safari/Browser Web Camera app (served over companion HTTPS `:8443` via auto-generated self-signed cert in `projects/.tls/` so iOS Safari `getUserMedia` works over LAN without an app install). |
| | `POST /api/webcam/register` | Registers a browser camera (`transport="browser"`) in `CameraFleetManager`. |
| | `POST /api/webcam/{camera_id:path}/pause` | Releases an idle browser camera and preserves its profile and enabled preference. Returns 404 for unknown or non-browser IDs and 409 during work or capture. |
| | `GET /api/webcam/{camera_id:path}/poll` | Same-origin HTTPS long-poll (15 s) returning `capture`/`config`/`noop` commands (avoids iOS 15 `wss://` self-signed cert blocks). |
| | `POST /api/webcam/{camera_id:path}/frame` | Uploads a fresh full-res JPEG frame (`req_id`, `ts_ns`, `w`, `h`) resolving `capture_single()`. |
| | `POST /api/webcam/{camera_id:path}/preview-frame` | Uploads throttled ~480 px preview JPEG + optional `gx/gy/gz` gravity for Studio PIP & heartbeat. |
| | `GET /install` | Auto-detecting mobile landing page (optional `?platform=ios\|android`): serves Android APK download on Android, or Instant iPhone Web Cam (same-origin `{origin}/cam` over HTTPS/Tailscale Serve, or `:8443/cam` over plain HTTP) + optional iOS OTA (`itms-services://` over HTTPS) / `.ipa` download on iPhone & iPad. |
| | `GET /download/ledmap-cam.apk` | Serves `android-cam/app/build/outputs/apk/debug/app-debug.apk`. |
| | `GET /download/ledmap-cam.ipa` | Serves `ios-cam/build/ledmap-cam.ipa` (exported via `scripts/install-ios.sh --export-ipa`). |
| | `GET /download/ios-manifest.plist` | Dynamically generates Apple OTA `manifest.plist` pointing at `<origin>/download/ledmap-cam.ipa`. |
| | `GET /api/apk-version` | Returns `{available, build_id (sha256[:12]), mtime, size_bytes, download_path}`. |
| | `GET /api/install-urls` | Request-aware URL list `{apk_available, size_mb, ipa_available, ipa_size_mb, https_port, https_active, urls: [{label, ip, url}]}`. Leads with the validated HTTPS request origin (`{origin}/cam` and `{origin}/install`), or falls back to strictly validated `LEDMAP_PUBLIC_ORIGIN` (automatically exported by `scripts/serve-tailnet.sh` from `tailscale status --json` `Self.DNSName`) on local/non-HTTPS requests. Direct LAN `:8780/install` (and `:8443/cam` only when `https_active`) are appended when `LEDMAP_BIND_HOST` is non-loopback; in hybrid Tailnet + `--lan-cam` mode (loopback HTTP + non-loopback `LEDMAP_HTTPS_BIND_HOST` `:8443` sidecar), a Wi-Fi LAN `https://<lan-ip>:8443/cam` entry is appended alongside Tailnet HTTPS without exposing loopback `:8780`. |
| | `GET /api/install-qr.png?url=...` | Generates PNG QR code for `url` (max 2048 chars, `400` if empty or oversized). |

### WebSocket `/ws` Messages (Server -> Client)

Clients connect to `/ws`; inbound client text is drained and ignored. Broadcast payloads:

| `type` | Fields | Emitted When |
|---|---|---|
| `sync_status` | `scanning`, `scan_progress`, `paint_holding` | Sent immediately on `/ws` connect so new/reconnecting tabs hydrate mid-scan progress in real time. |
| `scan_progress` | `round_id`, `stage` (`starting\|preamble\|coding\|decoding\|diffused_recovery\|solving\|sequential`), `step`, `total`, `pct`, `message` | Each stage/frame during `start_scan_round()` and `run_scan_round()`. |
| `scan_complete` | `round_id`, `summary_text`, `paint_holding` | After saving the scan and handling optional Paint. |
| `scan_failed` | `message` | When a scan raises an error or is cancelled (`message: "Scan cancelled"`) so all tabs clear scanning state cleanly. |
| `state_changed` | `reason` | After controller/project/round/map mutations so all open tabs sync immediately. |
| `wled_discovered` | `controller`, `spoken` | When an armed `WLEDRegistry` detects a newly online or reconnected controller while the active scene is unlocked (also triggers `WLEDAnnouncer` `"<name> online."` speech and a live Studio toast). |
| `wled_offline` | `controller`, `spoken` | When an armed `WLEDRegistry` marks a previously online controller offline after the 60 s heartbeat debounce while unlocked (also triggers `WLEDAnnouncer` `"<name> offline."` speech, a live error toast, and turns its mapped 3D LEDs bright red). |
| `paint_state` | `holding` | Sent when the Paint Unmapped hold starts or stops for any reason (stop route, scan, effect start, scene load). Studio and the phones colour their paint button green from it. |
| `effect_state` | `state` | Lightweight effect state push on `/ws` connect and after `/api/effects/{start,update,stop,toggle}` (avoids re-fetching `/api/project` during live slider drags). |
| `ui_settings` | `settings` | Shared `StudioSettings` push on `/ws` connect and after `POST /api/settings` or scene switches so every open browser stays live-synced. |
| `cal_progress` | `camera_id`, `step`, `total`, `message` | Each frame during ChArUco capture. |
| *(binary frame)* / `live_rgb` | Raw flat `uint8` `N*3` bytes over binary WS (zero base64/JSON overhead) | ~15 FPS (`>= 0.066s` throttle) while `EffectEngine` runs and at least one WS client is connected; applied directly to Three.js `BufferAttribute` without React re-renders. |

---

## 3. 3D Spatial Effect Engine

Source: `host/src/ledmap/engine/effects.py`, `runner.py`.

- **Render Loop (`EffectEngine`):** Dedicated OS thread (`ddp-rt`) decoupled from FastAPI's `asyncio` loop, running at `5–120 FPS` (auto-capped to the fleet's safest sustainable `recommended_fps` when `sync_fps=true`, or using per-controller `bus_guard` pacing when `sync_fps=false`, `brightness` `0.05–1.0`, default `0.75`) with a pre-allocated float32 frame buffer, monotonic deadline pacing + sub-ms spin finish, a continuous integrated phase clock (`phase_t += dt * speed` so changing Speed never teleports animation phase), mtime-cached custom effect loading, and live `actual_fps`/`render_ms`/`jitter_ms` telemetry. Evaluates mapped LEDs (`source in {"measured", "interpolated"}`), leaves unmapped LEDs `(0, 0, 0)`, streams via zero-alloc `DDPStreamer.send_global_frame()` (UDP `:4048`, Best-Effort `IP_TOS=0x00`, paced pre-load + bus-latch-aligned `DDP_PUSH` barrier), and mirrors raw binary RGB frames over `/ws` at ~15 FPS only when browser clients are connected. Falls back to a synthetic 1D X-axis line `[-1, 1]` if no 3D map is solved yet.
- **Coordinate Normalization:** Built-in shaders call `_normalize_bbox(xyz)` to map arbitrary 3D world coordinates isotropically into `[-1, 1]` (centered on bbox midpoint, scaled by `0.5 * max(hi - lo)`).

### Acoustic Field

Open the **Field** tab for the top-down XZ sound map. **Live LEDs** returns to the 3D view. The three show buttons start playback in the current Studio mode. [Hardware setup](hardware-and-fleet.md#acoustic-field-microphone-setup) covers firmware, network and privacy. The [field guide](acoustic-field-research.md) covers spacing and limits.

- `GET /api/acoustic` returns the current project name, settings, simulation flag, microphones, excluded controllers, solo ID, walk marks and error. Each mic reports its position source, XZ point, component, visual radius, controls, normalized level, floor, 16 bands, activity, online state, packet age in ms, packets per second and remaining learning seconds. The same-origin `/ws/acoustic` streams this snapshot at up to 10 Hz while enabled, otherwise 1 Hz. With `?compact=true` the toolbar receives 1 Hz snapshots with just online and activity per mic and no marks.
- `PATCH /api/acoustic` takes the current `project` name, partial `settings` and optionally one `controller` ID with a partial `microphone` object. Settings include `enabled` (default false), UDP `port`, `sensitivity`, `suppression` and `strength` (0–1), `spread` (0.25–3) and `release` (0.25–15 seconds). Mic overrides include `installed`, `muted`, `sensitivity` (0–2), `spread` and `point` ([x,z] or null for automatic placement). Changes persist under the scene's `acoustic` key. A stale project name returns 409. No packet or level history is stored in the scene.
- Selected non-bridge controllers start with one mic each, up to 64. Measured LED 0 anchors a box. The first measured LED among 1–4 is an estimate. Otherwise placement is required. A manual pin takes its nearest LED's component and only applies while the mapped XZ coordinates match. **Setup & calibration** can restore excluded boxes.
- `POST /api/acoustic/calibrate` requires `project`, an enabled field and an `action`. Use `reset` to relearn or `solo` to isolate a mic, optionally supplying `controller` (omit for all). Use `mark` with `point` and `kind` (`walk`, `voice`, `clap`, `music`) for the last two seconds of eligible peak activity. The heuristic labels are heard (≥45%), weak (≥12%) and missed. Up to 100 marks live in memory until `clear`, a map, project or simulation change, or restart. A `simulate` action with `point` requires Studio Simulation Mode, which bypasses the receiver and hardware output.
- In live mode, only unique configured source IPs supply WLED Audio Sync v2 features. The 25 Hz detector learns a median and median absolute deviation per band for 15 seconds, adapts over a rolling minute and uses a median spectrum to attenuate common changes when at least three mics have learned their backgrounds. Recent Studio Audio output can further reduce the response. After one second without packets the mic fades out and relearns on return.
- Each pin contributes a Gaussian centered at its XZ point within its map component. Radius depends on spacing and spread, independent of dropouts. The combined activity is `1 - product(1 - contribution)`. The renderer passes strength-scaled `params["_activity"]` aligned to the shader's XYZ rows, including group subsets and previews. Treat an absent array as silence. Use the Python Studio engine for this feature.

### Audio Reactive

- `GET/POST /api/settings` shares `audio_enabled` (default false), `audio_strength` and `audio_sensitivity` (0–1, default 0.5), and `audio_pulse`, `audio_flow`, `audio_shimmer` (0–2, default 1). When loading a pre-mixer save without `audio_pulse`, Studio halves the saved strength so the previous maximum lands at 50%. The upper half increases travel and clock speed with no extra shading gain. Sensitivity scales the attack threshold from double to half its normal value. The host stores `audio_speakers` by Core Audio device UID in Studio settings. Project exports and shader parameters carry no calibration.
- `GET /api/audio-reactive` and `GET /api/effects` → `state.audio` report status, output name, UID, transport, signal level, reported latency, measured delay, calibration timestamp, trim, timing limit and errors. `POST /api/audio-reactive` accepts the active `uid` with `calibrate: true` or `trim_ms` (−500…500). Microphone checks require a loopback listener (including Tailscale Serve), with 403 on the LAN camera interface. A stale route or busy capture returns 409. An inconclusive measurement keeps the last good profile.
- The optional StudioAudio helper taps the current default output without rerouting it. Launch Services opens the app in the logged-in desktop session so microphone and system audio consent belong to StudioAudio even under a hardened server launcher. The private named pipes carry commands and timestamped RMS levels. An explicit calibration request adds eight seconds of built-in microphone levels. The host correlates changes in energy across two intervals and rejects weak or ambiguous matches. A route change clears the history and cancels calibration. Run `scripts/build-macos-audio.sh` after helper changes. Set `AUDIO_SIGN_IDENTITY` to use a local signing identity, otherwise the ad hoc signature may require renewed consent after rebuilds.
- Each frame samples the smoothed history at the measured delay (or device estimate) plus trim, compensating for envelope attack, render time through the first DDP PUSH and the longest bus latch. A positive trim moves lights later. With too little audio lead time the renderer uses the latest sample and reports `limited`. It never delays the player.
- The **Audio** tab and transport meter open **Audio Reactive**. Its meter and timing graph share a same-origin `/ws/audio` connection. While enabled, clients receive `{uid, now, delay_ms, trim_ms, samples, motion, bpm}` about 25 times per second. Each sample is `[host_seconds, level, beat, treble]` with normalized values before strength. Each corresponding `motion` entry contains the eased `[pulse, flow, shimmer]` before mix gain. The estimated `bpm` is null until three consecutive rhythm fits agree or when hits stop. The first batch includes recent history, then only new samples are sent. A text `ping` returns `{pong: true, now}` for host monotonic clock alignment. The graph shows detected onsets, estimated speaker time and the requested light target. It cannot measure physical LED timing. No microphone samples or raw audio are sent to the browser.
- The graph and shaders share one beat detector. It measures rises across all three bands every 10 ms and estimates tempo and phase from up to six seconds of recent attacks. A repeating rhythm lowers the threshold near expected beats and suppresses subdivisions. Each beat still requires a rise in the signal.
- Every shader inherits a continuously integrated musical clock and spatial shading. Group children share the sample. For individual movement, unpack `beat, swell, air = params.get("_music", (0., 0., 0.))`. Map the eased beat, midrange swell and treble accents to the mode’s geometry, such as radius, path curvature or trail length. The new mode template demonstrates a phase bend. `params["_audio"]` provides smoothed bass, midrange and treble for shading. For follow-through, `_music_tail` repeats the three motion channels with a 100 ms delay and additional smoothing. Both motion tuples range from 0 to 1 at the default mix and can reach 1.5 with higher gain. Shading stays within 0–1. All three tuples include the mix and strength, fade to zero in silence and may be absent at rest. Keep the original appearance at zero and avoid multiplying elapsed time by a changing signal, which makes motion jump. Paint, plane editing and scans bypass modulation.

### Built-in Shaders (`BUILTIN_EFFECTS`)

| `id` | Defaults | Description |
|---|---|---|
| `sweep_plane` *(default)* | `speed=0.7, thickness=0.22, axis="y" (x\|y\|z\|diag), hue=0.55` | Sweeping Gaussian light plane (best calibration check). |
| `expanding_sphere` | `speed=1.0, scale=2.4, origin_x=0, origin_y=0, origin_z=0` | Spherical shockwaves from movable 3D origin. |
| `plasma_3d` | `speed=0.8, scale=2.4` | 3D trigonometric interference plasma. |
| `helix_vortex` | `speed=1.0, scale=2.0` | Cylindrical rainbow spiral around `+Y`. |
| `rising_embers` | `speed=1.1, scale=3.0` | Volumetric upward fire turbulence along `+Y`. |
| `living_forest` | `speed=1.0, idle_brightness=0.12` | A jade canopy warms to amber near activity. |
| `echoes` | `speed=1.0` | Blue ripples follow contours around active boxes. |
| `fireflies` | `speed=1.0` | Gold clusters brighten near sound. |
| `axis_test` | `{}` | Direct normalized `XYZ -> RGB` sanity check. |

### Hot-Reloadable Custom Effects (`projects/<scene>/effects/*.py` & `host/effects_custom/*.py`)

Drop any `.py` file (names starting with `_` are skipped) into **`projects/<scene>/effects/`** (scene-scoped, tagged `scope: "scene"` in the **3D FX** drawer) or **`host/effects_custom/`** (global, `scope: "custom"`). `EffectEngine` checks mtimes every `0.5 s` and hot-reloads changed modules with zero server restarts. Shaders can define either 3-arg `render(xyz, t, params)` or 4-arg `render(xyz, t, params, ctx)` receiving `EffectContext` (`scene_name`, `xyz`, `controller_ids`, `controller_names`, `led_indices`, `global_ids`, `bus_lengths`, `masks_by_name`, `masks_by_id`, persistent `state`, and `dt`). Numeric keys in `DEFAULTS` automatically render live sliders in the Studio UI:

```python
import numpy as np

NAME = "My Custom Effect"             # optional
DESCRIPTION = "Short UI description"  # optional
DEFAULTS = {"speed": 1.0}             # optional

def render(xyz: np.ndarray, t: float, params: dict) -> np.ndarray:
    # xyz: float32 (N, 3) raw world coords of mapped LEDs (normalize if scale-invariant)
    # return: uint8 (N, 3) RGB in [0, 255]
    ...
```

Registered automatically under effect ID `custom:<file_stem>`.

---

## 4. Three.js Browser Studio UI

Source: `web/src/App.tsx`, `web/src/components/Viewport3D.tsx`, `web/src/styles.css`, `web/vite.config.ts`.

### 3D Stage (`Viewport3D.tsx`)
- Resizable Three.js scene on warm dotfun obsidian (`#0d0b0a`, `OrbitControls` with damping, warm `GridHelper` at `y=-1.2`, `AxesHelper`, `ResizeObserver`).
- Mapped LEDs (`source !== 'unmapped'`) render as crisp circular `THREE.Points` bulbs with a tight subtle halo (`CanvasTexture`, normal blending, `depthWrite: false`, `size: 0.045`, vertex colors). Solved camera poses render as dotfun vermilion `#ff3c00` `ArrowHelper` + gold `#e9cf77` origin spheres when `showCameras` is enabled.
- Clicking a point raycasts (`threshold: 0.08`), attaches a pulsing vermilion selection halo ring, opens the floating LED inspector card, plays a subtle muteable Web Audio ping (`web/src/utils/sound.ts`), and calls `POST /api/map/blink-led` (`duration_ms: 900`).
- **Effect** (`live`) displays a dim map until a frame arrives. Stop, disconnect, a scene or effect change and switching Live/Simulation discard the cached frame. Pause and view changes retain it. Only **Controller** uses the device palette.
- Color modes: `live` (WS `live_rgb` with warm ember floor `>= (0.14, 0.11, 0.09)`, or true-dark `>= (0.02, 0.02, 0.025)` with `#030305` background and hidden grid/axes when `nightMode` is enabled; out-of-bounds `global_id`s render dim neutral gray `(0.18, 0.18, 0.22)` with a one-time console warning instead of falling through to the controller palette), `coverage` (emerald green `measured`, vivid blue `interpolated` with inline legend), `controller` (9-color warm-forward controller palette). Selected LED highlights warm cream `#fffbed`. Supports reactive `ledSize` bulb scaling and 6-second `.webm` canvas clip recording via `captureStream(30)` + `MediaRecorder`.
- **Simulation Mode & Drag-and-Drop:** `StudioSettings.simulation_mode` (or `LEDMAP_SIMULATION=1` / `./scripts/sim.sh [scene.ledscene.zip]`) disables UDP DDP transmission and WLED discovery/voice alerts, marks saved scene controllers virtually online so `Viewport3D` renders live RGB instead of offline-red, boosts WS mirror to ~30 FPS, guards hardware-only endpoints with `409 Conflict`, and supports drag-and-drop onto the 3D canvas for `.ledscene.zip`, `.ledmodes.zip`, and `.py` files alongside an in-browser Python Code Editor (`⌘S` live hot-reload + inline tracebacks).

### Workspaces, inspector and transport (`App.tsx`, `StudioControls.tsx`, `studio.css`)
- **Brand System:** Bundled `Plus Jakarta Sans` (`web/public/fonts/plus-jakarta-sans-latin.woff2`), official inline `dotfun` SVG wordmark (`DotfunLogo.tsx`), warm obsidian surfaces (`#0d0b0a` / `#151211`), dotfun vermilion `#ff3c00`, gold `#e9cf77`, and cream `#fffbed`, with `@media (prefers-reduced-motion: reduce)` support.
- One bar combines the scene switcher, Live/Simulation status, Studio, Console and Immersion, server indicator, device status, local sound cues and command search. When space is limited the overflow menu groups workspace and utility controls. The inspector has Design, Map, Devices (Cameras or Controllers), Audio and Field tabs. Layout choices stay in local storage.
- Controller discovery and offline events refresh device status. The Field overlay projects mic locations and activity into Design and Map. It requests full telemetry while visible, independently of listening. Paint takes precedence over viewport coloring and shows unlocated LEDs in a separate strip.
- **Mode fade (`mode_fade`, default on):** when the running effect's render function changes (a new `effect_id`, or a hot reload of the running file), the render thread dissolves from the last frame sent into the new mode over `MODE_FADE_S` (2 s, smoothstep, in linear light). The old mode is held as a still frame, so a fade costs one blend per frame and no second render. A start after `stop(blackout=True)` fades in from black. Sub-effect changes inside `group_show` do not fade.
- **Effect persistence & boot resume:** `SceneEffectSettings` (`effect_id`, `fps`, `brightness`, `master_speed`, `params`, `sync_fps`, `sync_latch`, `mode_fade`, `running`) is persisted in `project.json` whenever playback starts, stops, or updates; on server boot, `lifespan()` restores those settings and automatically resumes `EffectEngine` playback when `running == true` (skipped under `PYTEST_CURRENT_TEST`).
- **Auto-reload across server updates:** `AppState.server_boot_id` is included in `GET /api/status` and `/ws` `sync_status`; `GET /` and `/index.html` send `Cache-Control: no-cache`, and `web/src/App.tsx` automatically calls `window.location.reload()` whenever a reconnecting `/ws` reports a new `server_boot_id`.
- The resizable alphabetical FX tray uses the server registry. The transport includes playback, Scan, Paint, master brightness and master speed. The layer tree supports per-group editing, solo and simultaneous playback.
- Camera previews dock below the layer tree and stream from `/api/cameras/{id}/preview`. Camera lock, 3D camera visibility and PIP remain available in the rail.

### Field Keyboard Shortcuts
Ignored when focus is in `INPUT`/`TEXTAREA`/`SELECT` or when `⌘K` is open:
- `Space` — Play / Stop DDP stream
- `S` — Start Scan Round
- `P` — Toggle physical Paint and its viewport preview independently of Coverage
- `L` — Lock All Camera Exposures
- `1` / `2` / `3` / `4` — Design / Map / Cameras / Controllers
- `⌘K` / `Ctrl+K` (`Esc` closes) — Command Palette (field actions, effects, per-controller identify flash)

### Walk-Around Refine Auto-Loop & QR Modal
- **Walk-Around Refine** counts down between scans. Studio and phone clients send `paint_after_scan: true` for a single server-side handoff.
- **Phone QR** in the persistent Studio header, Installation, and Devices requests `/api/install-urls` on open and retries once after 600 ms. PhoneSetup remembers the last selected tab in local storage. The **Studio** tab contains Studio Android, Studio iPhone, and Studio Web controller codes. The **Cam app** tab contains Android camera, iPhone camera, Web Cam, and the shared install link, with Cam app as the first-open default.

### Vite Dev Proxy (`web/vite.config.ts`, port `5173`) & Built UI on `:8780`
Dev mode binds to loopback (`127.0.0.1:5173`) by default and proxies `/api`, `/download`, `/install`, and `/ws` to `127.0.0.1:8780`. FastAPI also mounts `web/dist` at `/` on port `8780`. `scripts/serve-tailnet.sh` disables the self-signed `:8443` sidecar (`LEDMAP_DISABLE_HTTPS=1`), binds FastAPI to loopback (`127.0.0.1`), and publishes it through private Tailscale Serve HTTPS; tailnet grants remain the authorization boundary. Pass `--lan-cam` (or `LEDMAP_LAN_CAM=1`) to `scripts/serve-tailnet.sh` to keep `:8780` loopback-only behind Tailnet while enabling the companion `:8443` HTTPS sidecar (`LEDMAP_HTTPS_BIND_HOST=0.0.0.0`) for non-Tailnet phones on the same Wi-Fi LAN. For a trusted isolated LAN only, `LEDMAP_BIND_HOST=0.0.0.0 ./scripts/dev.sh` restores direct LAN access across `:8780`, `:8443`, and `:5173`.

### Tailscale Grants Authorization Boundary (No App Login)
Because Studio has no application-level login, Tailnet `grants` (with Tailscale Funnel **disabled**) are the sole authorization boundary when serving over Tailscale HTTPS (`scripts/serve-tailnet.sh`):

```json
{
  "tagOwners": {
    "tag:ledmap-studio": ["autogroup:admin"],
    "tag:ledmap-cam": ["autogroup:admin"]
  },
  "groups": {
    "group:ledmap-operators": ["alvin@example.com"]
  },
  "grants": [
    { "src": ["group:ledmap-operators"], "dst": ["tag:ledmap-studio"], "ip": ["tcp:443"] },
    { "src": ["tag:ledmap-studio"], "dst": ["tag:ledmap-cam"], "ip": ["tcp:8781", "tcp:8788"] }
  ]
}
```
Notice `tcp:8781` covers remote `macos-cam` bridges (`deploy-macos-cam.sh --bind <tailscale-ip>`) and `tcp:8788` covers remote Android/iOS camera nodes; unauthorized tailnet identities are denied at the Tailnet ACL layer.
