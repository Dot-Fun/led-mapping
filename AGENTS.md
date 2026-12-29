# LED Mapping — Agent Guide

Multi-camera, multi-controller 3D WLED mapping and spatial effect studio (`host/`, `web/`, `android-cam/`, `ios-cam/`, `macos-cam/`, `rust-engine/`).

## Reference Docs (Load on Demand)

Read the matching doc before editing code in its scope:

- **`docs/targeting-and-3d-solver.md`** — Load when modifying ternary ECC coding, optical decoding, multi-round 3D pose estimation, bundle adjustment, reflection rejection, or auto-leveling.
- **`docs/hardware-and-fleet.md`** — Load when modifying `android-cam/`, `ios-cam/`, `macos-cam/`, `rust-engine/`, camera discovery/protocols, Camera2/AVFoundation intrinsics/orientation/gravity/self-update, or WLED DDP streaming.
- **`docs/api-and-ui.md`** — Load when modifying FastAPI routes, WebSockets, project storage, 3D effects, or `web/` Three.js Studio UI.

## Git Workflow

Commit, merge, and push to `main` directly. A branch or a pull request is optional. When the user asks to commit and push, finish on `main`. Never force-push `main`.

Multiple agents work in this repository at the same time. If the main checkout has edits that are not yours, or the work is long, use a worktree and merge it into `main` when the checks pass:

```bash
git worktree add -b feat/<name> .worktrees/<name> main
```

Keep `.worktrees/` gitignored.

## Non-Negotiable Invariants

1. **Android Camera2 distortion**: Camera2 JPEGs arrive ISP-undistorted and Camera2 `LENS_DISTORTION` ordering differs from OpenCV. Apply stored `dist` only when `intr.source == "charuco_calibrated"`; zero `dist` for all other sources (`host/src/ledmap/mapping/reconstruct.py:_dist_from_intrinsics`).
2. **Stationary multi-round baseline guard**: Enforce scale-adaptive physical baseline (`min(0.25, max(0.03, 0.04 * cam_span))` using percentile-trimmed `_robust_cam_span` + `min_parallax_deg >= 5.0`) on same-`camera_id` multi-round pairs so repeated stationary cameras never cause zero-baseline collapse, while keeping distinct-`camera_id` close-up stereo pairs (`distinct_cam_min_baseline`) intact inside large multi-room/outdoor scenes.
3. **Append-only sparse-safe `led_table`**: Keep existing `global_id` indices in `project.led_table` immutable once scanned and append newly selected controllers at `max(global_id) + 1` so stored `ScanRound` observations stay valid. Treat `global_id` as a sparse-safe address (never assume `global_id == position` or `len(led_table) == max(global_id) + 1`): always size flat RGB/XYZ buffers via `led_table_capacity(led_table)`, look up descriptors by `global_id` dict, and exclude unselected/bridge controllers via the active `controllers` list and effect masks without shrinking `led_table`.
4. **macOS camera config lock (`EMEET STUDIO`)**: Treat `AVCaptureDevice.lockForConfiguration()` failures in `macos-cam` as soft external locks (`configLockedByOtherApp = true`); return `ok: true` and keep streaming frames with current device settings.
5. **Remote macOS TCC camera auth (`sb1`)**: Headless SSH cannot trigger macOS TCC prompts. Require a one-time interactive desktop run of `~/ledmap-macos-cam --port <port>` (opens the camera view automatically in a GUI session) until `AVCaptureDevice.authorizationStatus(for: .video) == 3`; `./scripts/deploy-macos-cam.sh` gates background bridge launch on this check, preserves an already-running desktop bridge if SSH auth is `0`, and runs the desktop viewfinder as a separate Aqua `--viewer` process so TCC stays bound to the bridge.

## Verification

Run the check for every component you modify:

```bash
cd host && uv run pytest -v
cd web && npm run build
cd android-cam && ./gradlew assembleDebug
cd ios-cam && xcodegen generate && xcodebuild -project LEDMapCam.xcodeproj -scheme LEDMapCam -sdk iphoneos -configuration Debug CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" build
cd macos-cam && swift build -c release
cd rust-engine && cargo build --release
```

## Doc Maintenance (Auto-Update Rule)

- Whenever you change an invariant, protocol, solver rule, API contract, or hardware workflow, update the single owning reference doc (`AGENTS.md` or one of `docs/*.md`) in the same turn and prune any stale lines. Keep each technical detail in one place; link instead of duplicating.
- Whenever you add or update user-facing features, workflows, security posture, or capabilities, also update **`README.md`** by default in the same turn so it stays accurate, concise, and free of personal hostnames, usernames, or hardcoded local LAN IPs.
