---
name: design-3d-mode
version: 1.0.0
description: >-
  Create, visually iterate, debug, or optimize a custom 3D volumetric LED mode, effect, light show, or Python shader for
  any mapped LED Mapping Studio installation. Do not use for WLED controller setup, pin trimming, camera calibration,
  3D reconstruction, UI-only plane_corridor/group_show presets, or core Studio UI/engine edits.
---

# Design 3D Mode

End-to-end engineering and visual-craft loop for building timeless, viewer-legible 3D LED shaders tailored to any mapped Studio venue.

## Codebase Pointers

- [`docs/api-and-ui.md`](../../../docs/api-and-ui.md) — Studio REST routes, WebSockets, default port `8780`, and UI slider rules (`web/src/App.tsx`).
- [`host/src/ledmap/engine/effects.py`](../../../host/src/ledmap/engine/effects.py) — `EffectContext` contract and `BUILTIN_EFFECTS` (`builtin:*`).
- [`host/src/ledmap/engine/runner.py`](../../../host/src/ledmap/engine/runner.py) — `EffectEngine` hot loop, sparse-safe `global_id` indexing (`set_scene()`), and loader scopes (`builtin:`, `custom:`, `scene:`).
- [`scripts/render_effect_preview.py`](../../../scripts/render_effect_preview.py) — sole machine-readable owner of `KPI_GATES`, `--exempt-gates`, camera framing, and offline bloom rendering.
- [`host/effects_custom/nebula_aeterna.py`](../../../host/effects_custom/nebula_aeterna.py) & [`host/tests/test_nebula_aeterna.py`](../../../host/tests/test_nebula_aeterna.py) — reference **only** for `float64` phase reduction, occlusion color blending, and `_float32` output; never copy its venue-specific controller name filters or count-only `topo` cache key.

## Hard Invariants

1. **Infinite timelessness (`float64` phase reduction):** Continuous uptime accumulates large `phase_t`. Reduce all periodic or quasi-periodic phases modulo $2\pi$ in `float64` before casting to `float32`, and advance persistent emitters deterministically from `t` + hash rather than stateful frame-only accumulation.
2. **UI slider contract (`web/src/App.tsx`):** Auto-generated sliders scale numeric `DEFAULTS <= 1.5` to `[0, 1]` and drive `speed` via `EffectEngine`'s integrated clock. Keep `speed: 1.0` and aesthetic sliders normalized in `[0.0, 1.0]` with epoch/palette override defaulting to `0.0` (continuous drift).
3. **`float32` dither & dark-floor purity:** Return `float32` `[0, 255]` when `params.get("_float32")` is truthy (rounded `uint8` otherwise). Zero unused shadow channels and apply a smooth anti-chatter dark floor obeying `KPI_GATES["low_dither_pct_lt"]`.
4. **Sculptural contrast & density safety:** Compose contrasting hues via occlusion rather than linear addition (preventing midtone mud), match shadow/highlight balance to the active artistic preset, and damp locally over-dense clusters above median neighbor density so tight fixtures never blow out white. All numeric preview limits live solely in `scripts/render_effect_preview.py:KPI_GATES`.
5. **Empty-safe & collision-free `ctx.state` caching:** Return empty `(0, 3)` output immediately when `len(xyz) == 0` *before* any bounds or cache lookup, and handle `1`, `3`, zero-span, and `ctx=None` inputs cleanly. Key `ctx.state` topology caches on ordered geometry digest (`hashlib.blake2b(np.ascontiguousarray(xyz, dtype=np.float32).tobytes(), digest_size=8).digest()`) plus controller-membership digest (`tuple(ctx.controller_ids)`) whenever cached masks depend on controller IDs.

---

## Phase 1 — Cold-Start Preflight & Vantage Lock

1. **Worktree & shell setup:**
   - Resolve `MAIN_CHECKOUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"`, create `WORKTREE="$MAIN_CHECKOUT/.worktrees/<slug>"` on `feat/<slug>` from `main`, and `cd "$WORKTREE"` so relative script paths execute worktree code.
   - Set `PY="$MAIN_CHECKOUT/host/.venv/bin/python"` (worktrees omit `host/.venv`) and verify `cv2`, `scipy`, and `ffmpeg` (`ffmpeg` required for `--mp4`) upfront.
2. **Resolve mapped scene snapshot (Offline vs Authorized Live Host):**
   - **Offline / local project:** Accept an explicit `project.json` path or resolve `active_project` from `$MAIN_CHECKOUT/projects/.studio_settings.json` using `ProjectStore._safe_name` (`$MAIN_CHECKOUT/projects/<safe_name>/project.json`). Verify `map_3d.leds` has mapped points (abort and run 3D mapping first if empty). Set `TARGET_FPS` via `min(estimate_controller_sync_fps)` across selected non-bridge controllers, falling back to `38.0` when timing metadata is absent.
   - **Authorized live Studio host:** Query `GET /api/projects` (`active`), `GET /api/controllers`, `GET /api/effects` (`state.effective_fps`, `state.simulation_mode`, `state.effect_errors`), and `GET /api/project?full=true` (recording `project_rev`). Save unwrapped JSON read-only via `jq '.project // .' > <scratch>/project.json` (`load_scene()` also unwraps `.project` cleanly). Keep tracked and locked `project.json` files untouched.
3. **Sparse-safe geometry audit & zsh/bash array lock:**
   - Align `map_3d.leds` with `led_table` keyed by sparse `global_id` (`EffectEngine.set_scene()`), computing per-controller bounds and neighbor densities directly from `xyz` when `bus_lengths` or `cameras` are absent.
   - **Viewer direction (`CAM_ARGS` array):** `--auto-cameras` frames `xyz` assuming viewer vector `[0, 0, -1]` when `--street-dir` is omitted (it does *not* auto-orient via PCA). Determine `(vx,vy,vz)` in order: (1) mean `(cam.pos - center)` in XZ from solved `map_3d.cameras`, (2) user photo or facade/room description, (3) horizontal normal to the widest horizontal `xyz` span (PCA smallest XZ eigenvector), confirming sign or keeping `[0, 0, -1]` for symmetric 360° rigs. Store flags as shell arrays (`CAM_ARGS=(--auto-cameras --street-dir "<vx,vy,vz>")`) and reuse `"${CAM_ARGS[@]}"` plus `TARGET_FPS` identically across Phases 2–3.
   - **Verified baselines (`BASELINES` array):** Confirm each candidate in `BASELINES` resolves cleanly (`GET /api/effects` or dry `load_effect` check) before comparing, falling back to `BASELINES=(builtin:plasma_3d builtin:helix_vortex)`.
4. **Resolve open questions upfront:** Ask concisely if viewer direction, artistic preset intent, or live activation authorization is unclear.

**Completion criterion:** Clean `$WORKTREE`, verified `$PY` + `ffmpeg`, valid `SCENE_JSON` (`>= 1` mapped LED), `TARGET_FPS`, verified `BASELINES`, and locked `"${CAM_ARGS[@]}"` array.

---

## Phase 2 — Physical Concept & Venue-Neutral Shader

1. **Assign coherent 3D spatial roles:** Give every mapped venue structure (overhead canopies, architectural contours, focal sculptures, high-density fixtures, secondary zones) a unified role driven by continuous world-space 3D fields and non-repeating temporal morphology.
2. **Author in target scope:**
   - Default to tracked `host/effects_custom/<slug>.py` (`EFFECT_SPEC="custom:<slug>"`) for reusable modes.
   - Use gitignored `projects/<scene>/effects/<slug>.py` only when explicitly requested as scene-local, and pass its explicit absolute `.py` path to `EFFECT_SPEC` whenever `SCENE_JSON` lives in `<scratch>/project.json`.
   - Export `NAME`, `DESCRIPTION`, `DEFAULTS`, and `render(xyz, t, params, ctx=None)`.
   - Give the music a role in the mode’s signature motion. Choose what moves and how it settles, such as a current widening on a beat or a veil folding with a swell. Use the smoothed [Audio Reactive signals](../../../docs/api-and-ui.md#audio-reactive). Studio already varies the clock. Keep the response gentle and avoid global flashes.
3. **Baseline preview:** Run the parameterized array command template in [`references/beauty-gates.md`](references/beauty-gates.md) with `--check-gates`, then inspect all generated PNGs via `read_file` and check `metrics.json`.

**Completion criterion:** Shader compiles cleanly on `SCENE_JSON` and emits baseline PNGs + `metrics.json`.

---

## Phase 3 — Iterative Beauty Ramp & Blind Critique

Read [`references/beauty-gates.md`](references/beauty-gates.md) for gate semantics, `--exempt-gates` policy, the parameterized CLI template, critic prompt/fallback checklist, and diagnostic remedies.

1. **Multimodal iteration (`<= 6` passes):** Inspect every generated PNG (`multiview.png`, `evolution.png`, `motion.png`) directly via `read_file` alongside `metrics.json`, respecting `seam_applicable` and `dense_applicable`. Pause and consult the user if an aesthetic trade-off remains unresolved after 6 passes.
2. **Anonymized comparison & blind critique:** Run with `"${BASELINES[@]}"` and `--anonymize-compare` (`A/B/C/D`), then dispatch a read-only `research` subagent critic given ONLY the rendered PNGs and `metrics.json` (zero shader code), or run the Self-Audit Fallback Checklist in [`references/beauty-gates.md`](references/beauty-gates.md).
3. **Post-edit invalidation & final acceptance:** Any shader edit invalidates earlier results. After the final edit, run with locked `"${CAM_ARGS[@]}"`, `TARGET_FPS`, `"${BASELINES[@]}"`, `--anonymize-compare`, `--strict-gates`, and `--mp4 20` (adding `--exempt-gates chiaroscuro` / `chroma_and_mud` only for documented artistic presets). Final acceptance requires:
   - Preview exits `0` (`metrics.json` green across all non-exempt applicable gates);
   - Re-inspection of ALL 4 final PNGs (`multiview.png`, `evolution.png`, `motion.png`, `compare.png`) via `read_file` confirming zero unresolved defects from the critic/checklist and clear visual superiority over anonymized baselines;
   - Both `ffprobe` metadata verification AND full video decode (`ffmpeg -v error -i "$OUT_DIR/street_preview.mp4" -f null -`) exiting `0`.

**Completion criterion:** Strict preview + decoded MP4 exit `0` after the last shader edit, and all 4 final PNGs pass visual acceptance via `read_file`.

---

## Phase 4 — Tests, Hygiene & Worktree Commit

1. **Lock in proven behavior (`host/tests/test_<slug>.py`):**
   - Compare frames at the same phase and initial state with `_music` absent, zero, and active. Verify silent parity and visible spatial movement on a representative passage, then inspect the return to silence for jumps.
   - Because `scripts/` lacks `__init__.py`, add `REPO_ROOT / "scripts"` to `sys.path` (or load via `importlib`) inside tests to import `KPI_GATES` directly without duplicating thresholds.
   - For tracked `custom:<slug>` modes, test against synthetic `tmp_path` fixtures (so CI passes without gitignored `projects/`): discovery, `0`/`1`/`3`/zero-span/`ctx=None`, equal-bounds interior-swapped + reordered-LED + reassigned-controller `ctx.state` cache separation, `EffectEngine` integration (`effect_errors == {}`), `_float32` vs `uint8` + `low_dither_pct`, long-horizon `float64` continuity, render latency, and slider sweeps. (For gitignored `scene:<slug>`, verify locally by explicit `.py` path and guard repo tests with `pytest.mark.skipif` if local-only.)
2. **Verify worktree host suite & hygiene:**
   - Inside `$WORKTREE/host`, prepend worktree source so worktree edits are tested instead of main checkout's editable install:
     `PYTHONPATH="$PWD/src" "$PY" -m pytest -v`
   - Run `git status --short` and `git diff --name-only main` verifying only intended shader/test/doc files changed (`project.json`, sibling shaders, and external `walkthrough.md`/media remain outside git or untouched) and zero personal hostnames, usernames, or private LAN IPs exist in tracked files. Commit cleanly on `feat/<slug>`.

**Completion criterion:** Full `pytest` suite passes cleanly, privacy/diff checks pass, and commit lands on `feat/<slug>`. (Stop here with external `walkthrough.md` deliverables if offline or deploy is unauthorized.)

---

## Phase 5 — Authorized Deploy, Sustained Telemetry & Verified Rollback

*(Execute ONLY when authorized to deploy to a live Studio host; ask first if unclear.)*

1. **Reversibility & drift check:**
   - Verify deploy reversibility before writing: use SSH atomic `.tmp` + `mv` (supports full file + playback rollback via `.bak` / `rm -f`). Use HTTP-only (`PUT /api/effects/custom/<prefix>:<slug>/source`) automatically only when updating an existing effect (`GET .../source` returns HTTP 200); if HTTP-only would create a new file (`404`, where Studio has no `DELETE` route), require SSH access OR explicit pre-write user consent acknowledging rollback is playback-only (`partial-rollback`).
   - Query `GET /api/projects` (`active`) and `GET /api/project` (`project_rev`) right before writing AND right before activation (abort on drift vs Phase 1). Record `state.simulation_mode` (`false` required for live hardware).
2. **Pre-deploy snapshot & verified install:**
   - Capture prior `GET /api/effects` `state` (`effect_id`, `fps`, `brightness`, `params`, `sync_fps`, `sync_latch`, `running`, `paused`), baseline `effect_errors` keys, and baseline online IDs of selected non-bridge target controllers (`GET /api/controllers`).
   - **SSH path:** Back up existing `<remote_target>` to `<remote_target>.bak` (or note newly created), deploy atomically via `.tmp` + `mv`, verify remote `shasum -a 256` equals local file, wait `~1.5 s`, and confirm `<prefix>:<slug>` appears in `GET /api/effects` with no error.
   - **HTTP-only path:** Save prior `code` from `GET /api/effects/custom/<prefix>:<slug>/source` (when 200), upload via `PUT .../source` (`ok == true`, `error == null`), re-read `GET .../source`, and verify SHA-256 of returned `code` matches local source.
3. **Clean activation, warmup clear & 5-sample sustained polling:**
   - Re-check `active` / `project_rev` and target source/checksum, then `POST /api/effects/start` with `{"effect_id": "<prefix>:<slug>", "brightness": <authorized_or_preserved_brightness>, "sync_fps": true, "sync_latch": true}` (omitting `"params"` to reset stale keys).
   - Verify `state.paused == false` (call `POST /api/effects/sim-control` `{"action": "resume"}` if paused) and wait `>= 1.0 s` before Poll #1 so `EffectEngine._rt_thread_loop` clears its `0.35 s` (`>= 3`-frame) FPS warmup.
   - Poll `GET /api/effects` and `GET /api/controllers` 5 times at `2 s` intervals: fail on HTTP error, missing/`NaN` telemetry, `effect_id != "<prefix>:<slug>"`, `running != true`, `effect_errors.get("<prefix>:<slug>") is not None` or any new error key vs baseline, `actual_fps < 0.85 * effective_fps`, `jitter_ms > 8.0`, non-increasing `frames_sent` across consecutive samples, or any baseline-online selected non-bridge controller going offline.
4. **Verified rollback on any failure:** Restore file (SSH: `mv .bak` or `rm -f` newly created file and verify checksum/absence; HTTP-only existing: `PUT` saved prior `code` and verify SHA-256; HTTP-only new: log explicit `partial-rollback` warning) AND restore playback (`POST /api/effects/start` with captured `effect_id`, `fps`, `brightness`, `params`, `sync_fps`, `sync_latch`, plus `/api/effects/stop` or `pause` if previously stopped/paused). Re-query `GET /api/effects` to confirm restoration before reporting failure.

**Completion criterion:** Verified checksum match + 5-sample sustained clean telemetry across selected non-bridge controllers (or verified restoration on rollback).

---

## Deliverables Checklist

Write `walkthrough.md` and copied media assets **outside the git worktree** (in the conversation artifact/scratch directory) and record each status explicitly:
- **Code & tests:** shader path, `host/tests/test_<slug>.py`, commit SHA on `feat/<slug>`, and full `pytest` pass count.
- **Visual proof:** inspected paths (`multiview.png`, `evolution.png`, `motion.png`, `compare.png`, `street_preview.mp4`, `metrics.json`) plus any documented `--exempt-gates` preset flags.
- **Telemetry health:** `offline-only` | `simulation-mode` | `live-hardware-telemetry-ok` (with 5-sample summary if live).
- **Physical visual approval:** `not-physically-observed` | `human-observed-on-hardware` (never infer physical approval from telemetry alone).
