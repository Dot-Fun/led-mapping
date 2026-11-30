---
name: wled-remap-and-trim
description: >-
  Onboard a new WLED controller ("box"), remap a split or moved strand onto an existing 3D LED Mapping Studio scene,
  run the extend-to-1000 -> patch_update -> Paint Unmapped RED loop, and trim oversized or split GPIO pins down to
  exact physical LED counts once the operator confirms zero red lights remain. Use whenever the user adds a new
  WLED box, splits a long strand onto another controller, asks to prep a controller for remapping, or asks to trim
  pin lengths after red-coverage mapping.
---

# WLED Remap & Trim

Venue-agnostic procedure for adding a new WLED controller (or remapping a split/rewired strand) into an existing LED Mapping Studio 3D scene without drifting already-mapped LEDs, then trimming every affected GPIO pin to its exact physical LED count.

## Hard Safety Rules

1. **Never trim before human confirmation:** Do not shorten or trim any controller's GPIO pin lengths — neither the new box nor any split source box — until the operator explicitly confirms **there are no more red unmapped lights** outside.
2. **Preserve `led_table` indices:** Always use `POST /api/controllers/sync-scene` (append-only `global_id`s) and `scan_mode: "patch_update"` (anchored patch solver) so existing measured 3D coordinates and `LEDGroup` selections stay frozen.
3. **Never touch `main` or code files** during a live hardware remap unless an actual Studio bug blocks the workflow.

---

## Phase 1 — Inspect Live Studio & Identify Target Box(es)

Query the running Studio host (`http://127.0.0.1:8780` by default) to discover the live fleet — never hardcode controller names, IPs, or scene names:

1. `GET /api/project` — check active scene name, `locked` status (must be `false`), and controllers already in the scene.
2. `GET /api/controllers` — find newly discovered online controllers (`online: true`, not yet in `project.controllers`) and any existing source controller whose strand was split off.
3. `GET /api/cameras` — verify at least 2 online enabled cameras are ready (or confirm the operator's phone camera is connected).
4. `GET http://<target_ip>/json/info` and `GET http://<target_ip>/json/cfg` — inspect the target box's current `hw.led.ins` GPIO pins, `fps`, `wifi.sleep`, and `def.ps`.

**Completion criterion:** Target controller ID(s), IP(s), GPIO pin layout, and active unlocked scene are confirmed.

---

## Phase 2 — Prep Target Box(es) & Paint Unmapped RED

Perform on each newly added / remapped target box (leave any split *source* box's existing pin lengths untouched until Phase 4):

1. **Extend GPIO outputs to probe length (`1000` LEDs per configured output by default):**
   - Update `hw.led.ins` via `POST http://<target_ip>/json/cfg` so each configured output has `len = 1000` (sequential `start` offsets `0, 1000, ...` and `total = sum(len)`), `hw.led.ld = true`, `wifi.sleep = false`, `if.live.maxbri = true`, and uncapped `fps` (`0` on WLED `>= 0.15.1`, `120` on WLED `<= 0.15.0`).
   - Poll `GET http://<target_ip>/json/info` until `leds.count == total` (reboot cleanly with `{"rb": true}` if `leds.count` did not update or if `hw.led.ld` was previously `false`).
2. **Optimize & optional default preset:**
   - Call `POST /api/controllers/{controller_id}/optimize` so Studio clears any WLED throttling/GC flags, enforces `hw.led.ld = true` and `if.live.maxbri = true` (so power cycles never halve DDP brightness or leave RMT outputs disabled), and reboots cleanly if `ld` flipped `false -> true`.
   - If the venue uses a standard boot preset (e.g., matching a reference controller's `/presets.json` Preset 1), upload `/presets.json` via `POST http://<target_ip>/edit` sized to `total` and set `def.ps = 1`.
3. **Select, sync & switch to Patch Update mode:**
   - `POST /api/controllers/{controller_id}/select` with `{"selected": true}`.
   - `POST /api/controllers/sync-scene` — refreshes hardware lengths and appends the target box's LEDs at `max(global_id) + 1`.
   - `POST /api/settings` with `{"scan_mode": "patch_update"}` so both Studio UI and mobile companions run anchored patch scans.
4. **Light unmapped LEDs bright RED:**
   - Call `POST /api/map/paint-coverage` — already-mapped LEDs stay **OFF**, interpolated LEDs glow **BLUE**, and all unmapped physical LEDs on the new box glow **BRIGHT RED** via continuous DDP keepalive.

**Completion criterion:** Target box reports the extended `leds.count`, is synced into the active scene, `scan_mode == "patch_update"`, and `paint-coverage` is actively holding unmapped LEDs **RED**. Report the exact count of red LEDs and hand control to the operator.

---

## Phase 3 — Iterative Mapping Loop (Operator-Driven)

1. Operator walks/aims cameras and triggers **Patch Scan** (Studio UI or phone remote).
2. After each scan completes, refresh **`POST /api/map/paint-coverage`** (or operator presses `P` / **Paint Unmapped**) so newly solved LEDs go **OFF** and only remaining unmapped LEDs stay **RED**.
3. Repeat until the operator explicitly states **there are no more red lights** and gives the go-ahead to trim.

**Completion criterion:** Explicit operator confirmation that zero red lights remain outside.

---

## Phase 4 — Exact Physical Pin Trim, Group Assignment & Verification

Run **only** after the Phase 3 operator gate passes:

1. **Inspect exact per-pin cutoffs:**
   - Call `GET /api/controllers/pin-trim-preview` to inspect each controller's per-GPIO-pin `mapped_count`, `last_dense_rel`, and `suggested_len`.
   - For the newly mapped box: drop any completely unused pin (`mapped_count == 0`, suggested `0` — or verify whether WLED requires removing the empty bus entry) and trim active pin(s) to the exact dense physical strand length.
   - For any **split source box** (whose tail was unplugged and moved onto the new box): determine the exact remaining physical pin length (either from the operator's known split index or by flashing a brief physical red/off boundary check at the candidate index before trimming).
2. **Apply lossless in-place pin trims:**
   - Call `POST /api/controllers/trim-pins` with explicit `{"targets": {"<ctrl_id>": [<pin0_len>, <pin1_len>, ...]}}`. Studio backs up `project.json`, updates WLED `/json/cfg`, and losslessly remaps `led_table`, saved rounds, `map_3d`, and `LEDGroup.led_ids` in place with zero re-solve drift.
   - If a boot preset (Preset 1) was installed on trimmed controllers, update its segment `"stop"` to the controller's new final `led_count`.
3. **Assign to LED Group(s) & post-reboot physical verification:**
   - If the newly mapped box belongs in an existing `LEDGroup` (e.g., same zone as the split source), `PATCH /api/groups/{group_id}` to include its new `global_id`s and auto-fit that group's parallel planes if needed.
   - Verify `GET /api/effects` reports the updated `recommended_fps` / `bottleneck_controller` (shortening the longest single GPIO pin raises the fleet's synced FPS ceiling).
   - **Reboot-survival check:** Confirm every trimmed/onboarded box reports `hw.led.ld == true`, `if.live.maxbri == true`, exact `leds.count`, and actively lights up over live DDP (`live: true, lm: "DDP"`) **after** a clean reboot (verified on camera if one is aimed at it, or visually by the operator).

**Completion criterion:** All trimmed controllers survive a clean reboot with `hw.led.ld == true`, `if.live.maxbri == true`, exact physical `leds.count`, intact `map_3d` and `LEDGroup` memberships, matching boot presets, and visually confirmed live DDP output.
