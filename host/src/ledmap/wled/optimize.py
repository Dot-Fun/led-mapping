"""WLED ESP32 live diagnostics, safe low-latency DDP config tuning, and native 2D ledmap.json export."""
from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime, timedelta
from typing import Any

import httpx
import numpy as np

from ledmap.models import ProjectData, WLEDController


def _extract_bus_lengths(hw_led: dict[str, Any]) -> list[int]:
    buses = hw_led.get("ins") or []
    lengths: list[int] = []
    for b in buses:
        try:
            blen = int(b.get("len", 0))
            if blen > 0:
                lengths.append(blen)
        except (TypeError, ValueError):
            pass
    return lengths


def _estimate_hw_max_fps(hw_led: dict[str, Any], led_count: int) -> tuple[int, int]:
    """Compute longest GPIO bus length and physical 800 kHz WS2812B wire FPS ceiling."""
    lengths = _extract_bus_lengths(hw_led)
    max_pin_leds = max(lengths) if lengths else max(1, led_count)
    # 30 us per WS2812B LED + ~300 us reset/overhead per frame
    frame_us = max_pin_leds * 30 + 300
    hw_max_fps = max(1, min(333, int(1_000_000 / frame_us)))
    return max_pin_leds, hw_max_fps


def evaluate_wled_issues(info: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Inspect WLED /json/info + /json/cfg and list anything throttling live DDP smoothness."""
    leds = info.get("leds") or {}
    wifi_info = info.get("wifi") or {}
    wifi_cfg = cfg.get("wifi") or {}
    hw_led = (cfg.get("hw") or {}).get("led") or {}
    live_cfg = (cfg.get("if") or {}).get("live") or {}

    led_count = int(leds.get("count", 0))
    bus_lengths = _extract_bus_lengths(hw_led)
    max_pin_leds, hw_max_fps = _estimate_hw_max_fps(hw_led, led_count)
    fps_cap = int(hw_led.get("fps", 0) or 0)
    wifi_sleep = bool(wifi_cfg.get("sleep", False))
    no_gc = bool(live_cfg.get("no-gc", False))
    live_en = bool(live_cfg.get("en", True))
    live_timeout = int(live_cfg.get("timeout", 25) or 25)

    issues: list[str] = []
    if wifi_sleep:
        issues.append("Wi-Fi sleep enabled (causes 50-100ms stutter)")
    if 0 < fps_cap < min(60, hw_max_fps):
        issues.append(f"FPS cap locked at {fps_cap} (hardware can do ~{hw_max_fps})")
    if not live_en:
        issues.append("Live UDP/DDP receive disabled")
    if not no_gc:
        issues.append("Live gamma correction on (adds per-frame CPU overhead)")
    if hw_led.get("ld") is False:
        issues.append("LED output driver disabled (hw.led.ld=false)")

    meta = {
        "live": bool(info.get("live", False)),
        "live_mode": str(info.get("lm", "")),
        "live_fps": int(leds.get("fps", 0) or 0),
        "rssi": int(wifi_info.get("rssi", 0) or 0),
        "signal": int(wifi_info.get("signal", 0) or 0),
        "max_pin_leds": max_pin_leds,
        "bus_lengths": bus_lengths,
        "hw_max_fps": hw_max_fps,
        "fps_cap": fps_cap,
        "wifi_sleep": wifi_sleep,
        "no_gc": no_gc,
        "live_en": live_en,
        "live_timeout": live_timeout,
    }
    return len(issues) == 0, issues, meta


async def inspect_wled_controller(
    ctrl: WLEDController,
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Read-only probe of one ESP32 WLED controller's latency & FPS tuning state."""
    base = {
        "id": ctrl.id,
        "name": ctrl.name,
        "ip": ctrl.ip,
        "led_count": ctrl.led_count,
        "version": ctrl.version,
        "reachable": False,
        "optimized": False,
        "issues": ["Unreachable on network"],
    }
    try:
        r_info = await client.get(f"http://{ctrl.ip}/json/info", timeout=2.5)
        r_cfg = await client.get(f"http://{ctrl.ip}/json/cfg", timeout=2.5)
        if r_info.status_code != 200 or r_cfg.status_code != 200:
            return base
        info = r_info.json()
        cfg = r_cfg.json()
        optimized, issues, meta = evaluate_wled_issues(info, cfg)
        return {
            **base,
            "reachable": True,
            "optimized": optimized,
            "issues": issues,
            **meta,
        }
    except Exception as exc:
        base["issues"] = [f"Unreachable ({type(exc).__name__})"]
        return base


def _supports_zero_fps_unlock(version: str) -> bool:
    """WLED 0.15.1+ accepts hw.led.fps=0 for unlimited FPS; 0.14.x/0.15.0 enforces 1..120 (clamping 0 back to 42)."""
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version or "")
    if not m:
        return True
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    return ver >= (0, 15, 1)


async def optimize_wled_controller(
    ctrl: WLEDController,
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Safely patch WLED /json/cfg for lowest-latency DDP while preserving GPIO pins & Wi-Fi credentials."""
    r_cfg = await client.get(f"http://{ctrl.ip}/json/cfg", timeout=3.0)
    r_cfg.raise_for_status()
    cfg = r_cfg.json()

    # Preserve existing sub-objects verbatim and mutate only safe DDP performance flags
    wifi_cfg = dict(cfg.get("wifi") or {})
    wifi_cfg["sleep"] = False

    hw_cfg = dict(cfg.get("hw") or {})
    hw_led = dict(hw_cfg.get("led") or {})
    was_ld_disabled = hw_led.get("ld") is False
    target_fps = 0 if _supports_zero_fps_unlock(ctrl.version) else 120
    hw_led["fps"] = target_fps  # 0 unlocks on WLED 0.15.1+; 120 is the max on 0.14.x / 0.15.0
    hw_led["ld"] = True
    hw_cfg["led"] = hw_led

    if_cfg = dict(cfg.get("if") or {})
    live_cfg = dict(if_cfg.get("live") or {})
    live_cfg["en"] = True
    live_cfg["no-gc"] = True
    live_cfg["maxbri"] = True
    if int(live_cfg.get("timeout", 25) or 25) < 15:
        live_cfg["timeout"] = 25
    if_cfg["live"] = live_cfg

    patch = {
        "wifi": wifi_cfg,
        "hw": {"led": hw_led},
        "if": {"live": live_cfg},
    }
    r_post = await client.post(f"http://{ctrl.ip}/json/cfg", json=patch, timeout=4.0)
    r_post.raise_for_status()
    # WLED serializes cfg.json asynchronously in its main loop; wait briefly before re-reading
    await asyncio.sleep(0.35)

    # WLED 0.15.0 does not re-init RMT GPIO drivers when only hw.led.ld flips false -> true
    # without a bus reallocation or reboot; reboot cleanly so the output activates immediately.
    rebooted = False
    if was_ld_disabled:
        try:
            await client.post(f"http://{ctrl.ip}/json/state", json={"rb": True}, timeout=3.0)
            rebooted = True
        except Exception:
            pass
        if rebooted:
            for _ in range(16):
                await asyncio.sleep(0.6)
                try:
                    r_up = await client.get(f"http://{ctrl.ip}/json/info", timeout=2.0)
                    if r_up.status_code == 200:
                        break
                except Exception:
                    continue

    diag = await inspect_wled_controller(ctrl, client)

    # Fallback for custom/unparsed <0.15.1 builds that reject fps=0 and clamp back to 42
    if (
        target_fps == 0
        and diag.get("reachable")
        and 0 < int(diag.get("fps_cap", 0) or 0) < min(60, int(diag.get("hw_max_fps", 60) or 60))
    ):
        hw_led["fps"] = 120
        r_retry = await client.post(f"http://{ctrl.ip}/json/cfg", json={"hw": {"led": hw_led}}, timeout=4.0)
        r_retry.raise_for_status()
        await asyncio.sleep(0.35)
        diag = await inspect_wled_controller(ctrl, client)

    return {"ok": True, "rebooted": rebooted, "diagnostics": diag}


def build_wled_2d_ledmap(
    project: ProjectData,
    controller_id: str,
    max_dim: int = 40,
) -> dict[str, Any]:
    """Project a controller's solved 3D map onto an upright 2D WLED ledmap.json matrix.

    Uploading /ledmap.json to WLED NEVER blocks live 3D DDP streaming from Studio—it simply
    gives WLED a spatially accurate 2D map for its built-in onboard effects when Studio stops.
    """
    if not project.map_3d:
        raise ValueError("No solved 3D map yet")

    leds = [
        l
        for l in project.map_3d.leds
        if l.controller_id == controller_id and l.source in ("measured", "interpolated")
    ]
    if len(leds) < 2:
        raise ValueError("Controller needs at least 2 mapped LEDs to export a 2D ledmap")

    xs = np.array([l.x for l in leds], dtype=np.float64)
    ys = np.array([l.y for l in leds], dtype=np.float64)

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    span_x = max(x_max - x_min, 1e-4)
    span_y = max(y_max - y_min, 1e-4)

    # Size grid cleanly to preserve aspect ratio with enough cells to separate adjacent LEDs
    target_cells = max(len(leds) * 3, 64)
    aspect = span_x / span_y
    h = int(round(math.sqrt(target_cells / max(aspect, 0.2))))
    w = int(round(h * aspect))
    max_d = max(8, min(64, int(max_dim)))
    scale = min(1.0, max_d / max(w, h, 1))
    w = max(4, min(max_d, int(round(w * scale))))
    h = max(4, min(max_d, int(round(h * scale))))

    # Ensure enough grid cells exist to place every LED uniquely
    while w * h < len(leds):
        if w <= h:
            w += 1
        else:
            h += 1

    grid = [-1] * (w * h)
    occupied: set[tuple[int, int]] = set()

    # Place LEDs in index order; WLED 2D (0, 0) is top-left, so flip +Y (up) -> row 0 (top)
    for l in sorted(leds, key=lambda item: item.led_index):
        gx = int(round(((l.x - x_min) / span_x) * (w - 1)))
        gy = int(round(((y_max - l.y) / span_y) * (h - 1)))
        gx = max(0, min(w - 1, gx))
        gy = max(0, min(h - 1, gy))

        if (gx, gy) in occupied:
            # Spiral search for nearest unoccupied cell
            best: tuple[int, int] | None = None
            best_d2 = 10**9
            for r in range(1, max(w, h) + 1):
                for dy in range(-r, r + 1):
                    ny = gy + dy
                    if not (0 <= ny < h):
                        continue
                    for dx in range(-r, r + 1):
                        if max(abs(dx), abs(dy)) != r:
                            continue
                        nx = gx + dx
                        if not (0 <= nx < w) or (nx, ny) in occupied:
                            continue
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx, ny)
                if best is not None:
                    break
            if best is not None:
                gx, gy = best

        occupied.add((gx, gy))
        grid[gy * w + gx] = int(l.led_index)

    return {
        "n": f"dotfun_{project.name}_{controller_id}",
        "width": w,
        "height": h,
        "map": grid,
        "mapped_count": len(leds),
    }


async def upload_wled_2d_ledmap(
    ctrl: WLEDController,
    ledmap: dict[str, Any],
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Upload /ledmap.json to WLED LittleFS flash via POST /upload (non-locking 2D fallback)."""
    payload = {
        "n": ledmap.get("n", "dotfun_2d"),
        "width": int(ledmap["width"]),
        "height": int(ledmap["height"]),
        "map": ledmap["map"],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    files = {"data": ("/ledmap.json", raw, "application/json")}
    r = await client.post(f"http://{ctrl.ip}/upload", files=files, timeout=8.0)
    r.raise_for_status()
    return {
        "ok": True,
        "controller_id": ctrl.id,
        "name": ctrl.name,
        "width": payload["width"],
        "height": payload["height"],
        "mapped_count": ledmap.get("mapped_count", 0),
        "bytes": len(raw),
    }


def _round_up_strand_length(last_real_rel: int, current_len: int) -> int:
    """Round (last_real_rel + 1) up to a clean strand multiple (+1..+10 headroom), capped at current_len."""
    if last_real_rel < 0:
        return current_len
    raw = last_real_rel + 1
    # Snap up to nearest 10-LED increment (or 50 if within 6 LEDs of a 50-LED factory boundary)
    next_50 = ((raw + 49) // 50) * 50
    if 0 <= (next_50 - raw) <= 6:
        snapped = next_50
    else:
        snapped = ((raw + 9) // 10) * 10
    return max(1, min(current_len, snapped))


def analyze_controller_pin_lengths(
    project: ProjectData,
    ctrl: WLEDController,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Detect each WLED GPIO bus's true mapped physical LED extent while ignoring sparse tail noise."""
    hw_led = (cfg.get("hw") or {}).get("led") or {}
    ins = hw_led.get("ins") or []

    mapped_rel_all: set[int] = set()
    measured_rel_all: set[int] = set()
    if project.map_3d:
        for l in project.map_3d.leds:
            if l.controller_id == ctrl.id and l.source in ("measured", "interpolated"):
                mapped_rel_all.add(int(l.led_index))
                if l.source == "measured":
                    measured_rel_all.add(int(l.led_index))

    buses_report: list[dict[str, Any]] = []
    cur_total = 0
    new_total = 0
    cur_max_pin = 0
    new_max_pin = 0

    for bi, bus in enumerate(ins):
        start = int(bus.get("start", 0))
        length = int(bus.get("len", 0))
        cur_total += length
        cur_max_pin = max(cur_max_pin, length)
        if length <= 0:
            buses_report.append({
                "bus_index": bi,
                "pin": bus.get("pin"),
                "start": start,
                "current_len": length,
                "mapped_count": 0,
                "last_dense_rel": -1,
                "suggested_len": length,
                "savings": 0,
            })
            continue

        rels = sorted(idx - start for idx in mapped_rel_all if start <= idx < start + length)
        meas_rels = sorted(idx - start for idx in measured_rel_all if start <= idx < start + length)
        meas_set = set(meas_rels)
        rel_set = set(rels)

        # Group measured LEDs into contiguous physical segments (splitting across gaps >= 35 LEDs).
        # Keep only real physical segments (>= 15 measured LEDs, or >= 5 if starting near index 0),
        # so tiny far-tail 2-view noise/interpolated clusters can never inflate auto-detected pin length!
        dense_end = -1
        if meas_rels:
            seg_start = meas_rels[0]
            seg_prev = meas_rels[0]
            seg_cnt = 1
            segments: list[tuple[int, int, int]] = []
            for r in meas_rels[1:]:
                if (r - seg_prev) >= 35:
                    segments.append((seg_start, seg_prev, seg_cnt))
                    seg_start = r
                    seg_cnt = 1
                else:
                    seg_cnt += 1
                seg_prev = r
            segments.append((seg_start, seg_prev, seg_cnt))

            for s_lo, s_hi, s_cnt in segments:
                # Verify real local density inside this segment (reject sparse noise streaks spanning 100s of LEDs)
                if s_cnt >= 15 or (s_lo <= 15 and s_cnt >= 5):
                    # Walk backward from s_hi to find the last LED inside a dense 20-LED window (>= 6 measured)
                    for r in range(s_hi, s_lo - 1, -1):
                        if r not in meas_set:
                            continue
                        w_lo = max(s_lo, r - 19)
                        w_cnt = sum(1 for k in range(w_lo, r + 1) if k in meas_set)
                        if w_cnt >= min(6, max(3, (r - w_lo + 1) // 3)):
                            dense_end = max(dense_end, r)
                            break

        # Extend up to +4 LEDs if tightly contiguous mapped pixels immediately follow dense_end
        if dense_end >= 0:
            for k in range(dense_end + 1, min(length, dense_end + 5)):
                if k in rel_set:
                    dense_end = k
                else:
                    break

        if dense_end >= 0 and len(meas_rels) >= 10:
            suggested = _round_up_strand_length(dense_end, length)
            # Only recommend trimming if we save at least 20 ghost LEDs on this bus
            if (length - suggested) < 20:
                suggested = length
        else:
            suggested = length

        new_total += suggested
        new_max_pin = max(new_max_pin, suggested)
        buses_report.append({
            "bus_index": bi,
            "pin": bus.get("pin"),
            "start": start,
            "current_len": length,
            "mapped_count": len(rels),
            "last_dense_rel": dense_end,
            "suggested_len": suggested,
            "savings": length - suggested,
            "current_wire_fps": int(1_000_000 / (length * 30 + 300)),
            "suggested_wire_fps": int(1_000_000 / (suggested * 30 + 300)),
        })

    cur_pkts = math.ceil(cur_total / 480) if cur_total > 0 else 0
    new_pkts = math.ceil(new_total / 480) if new_total > 0 else 0
    return {
        "controller_id": ctrl.id,
        "name": ctrl.name,
        "ip": ctrl.ip,
        "arch": ctrl.arch,
        "version": ctrl.version,
        "current_total": cur_total,
        "suggested_total": new_total,
        "ghost_leds": max(0, cur_total - new_total),
        "current_pkts": cur_pkts,
        "suggested_pkts": new_pkts,
        "current_hw_max_fps": int(1_000_000 / (max(1, cur_max_pin) * 30 + 300)),
        "suggested_hw_max_fps": int(1_000_000 / (max(1, new_max_pin) * 30 + 300)),
        "can_trim": (cur_total - new_total) >= 20,
        "buses": buses_report,
    }


async def apply_controller_pin_trim(
    ctrl: WLEDController,
    new_lengths: list[int],
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Safely resize WLED hw.led.ins per-pin lengths while preserving pins, color order, and Wi-Fi."""
    r_cfg = await client.get(f"http://{ctrl.ip}/json/cfg", timeout=3.5)
    r_cfg.raise_for_status()
    cfg = r_cfg.json()

    hw_led = dict((cfg.get("hw") or {}).get("led") or {})
    was_ld_disabled = hw_led.get("ld") is False
    ins = [dict(b) for b in (hw_led.get("ins") or [])]
    if len(new_lengths) != len(ins):
        raise ValueError(
            f"{ctrl.name}: expected {len(ins)} bus lengths, got {len(new_lengths)}"
        )

    old_buses: list[tuple[int, int]] = []
    cum_start = 0
    for bus, nlen in zip(ins, new_lengths):
        old_start = int(bus.get("start", 0))
        old_len = int(bus.get("len", 0))
        old_buses.append((old_start, old_len))
        clean_len = int(nlen)
        if clean_len < 1:
            raise ValueError(f"{ctrl.name}: bus length must be >= 1, got {clean_len}")
        bus["start"] = cum_start
        bus["len"] = clean_len
        cum_start += clean_len

    new_total = cum_start
    hw_led["ins"] = ins
    hw_led["total"] = new_total
    hw_led["ld"] = True

    live_cfg = dict((cfg.get("if") or {}).get("live") or {})
    live_cfg["en"] = True
    live_cfg["maxbri"] = True

    r_post = await client.post(
        f"http://{ctrl.ip}/json/cfg",
        json={"hw": {"led": hw_led}, "if": {"live": live_cfg}},
        timeout=4.5,
    )
    r_post.raise_for_status()
    await asyncio.sleep(0.5)

    # Check if WLED applied the new total immediately; also reboot cleanly on <=0.15.0 or when
    # hw.led.ld flipped false->true so the ESP32 RMT LED driver re-initializes cleanly.
    applied_count = -1
    rebooted = False
    try:
        r_info = await client.get(f"http://{ctrl.ip}/json/info", timeout=3.0)
        if r_info.status_code == 200:
            applied_count = int((r_info.json().get("leds") or {}).get("count", -1))
    except Exception:
        pass

    needs_reboot = (
        applied_count != new_total
        or was_ld_disabled
        or not _supports_zero_fps_unlock(ctrl.version)
    )
    if needs_reboot:
        try:
            await client.post(f"http://{ctrl.ip}/json/state", json={"rb": True}, timeout=3.0)
            rebooted = True
        except Exception:
            pass
        for _ in range(16):
            await asyncio.sleep(0.7)
            try:
                r_info = await client.get(f"http://{ctrl.ip}/json/info", timeout=2.5)
                if r_info.status_code == 200:
                    applied_count = int((r_info.json().get("leds") or {}).get("count", -1))
                    if applied_count == new_total:
                        break
            except Exception:
                continue

    # Align primary segment stop so native onboard WLED effects match the new exact length
    try:
        await client.post(
            f"http://{ctrl.ip}/json/state",
            json={"seg": [{"id": 0, "start": 0, "stop": new_total}]},
            timeout=3.0,
        )
    except Exception:
        pass

    return {
        "ok": applied_count == new_total,
        "controller_id": ctrl.id,
        "name": ctrl.name,
        "ip": ctrl.ip,
        "old_buses": old_buses,
        "new_lengths": [int(x) for x in new_lengths],
        "new_total": new_total,
        "applied_count": applied_count,
        "rebooted": rebooted,
    }


def remap_project_for_pin_trims(
    project: ProjectData,
    trim_specs: dict[str, tuple[list[tuple[int, int]], list[int]]],
) -> dict[str, Any]:
    """Losslessly remap project.led_table, all ScanRound detections, and controllers after WLED pin trims.

    Because shrinking Bus 0 shifts Bus 1's local indices on the controller, this builds the exact
    old_led_index -> new_led_index map per trimmed controller, drops ghost tail LEDs beyond new_len,
    compacts project.led_table to contiguous global_id = 0..N-1, and rewrites every round view's
    detections dict so zero re-scanning is needed.
    """
    from ledmap.models import LEDDescriptor

    old_total = len(project.led_table)
    idx_maps: dict[str, dict[int, int]] = {}
    for cid, (old_buses, new_lengths) in trim_specs.items():
        imap: dict[int, int] = {}
        new_start = 0
        for (old_start, old_len), new_len in zip(old_buses, new_lengths):
            keep = min(int(old_len), int(new_len))
            for rel in range(keep):
                imap[int(old_start) + rel] = new_start + rel
            new_start += int(new_len)
        idx_maps[cid] = imap

    new_table: list[LEDDescriptor] = []
    old_to_new_gid: dict[int, int] = {}
    kept_local_by_ctrl: dict[str, set[int]] = {cid: set() for cid in trim_specs}

    for desc in project.led_table:
        if desc.controller_id not in idx_maps:
            new_gid = len(new_table)
            new_table.append(
                LEDDescriptor(
                    global_id=new_gid,
                    controller_id=desc.controller_id,
                    controller_name=desc.controller_name,
                    led_index=desc.led_index,
                )
            )
            old_to_new_gid[desc.global_id] = new_gid
        else:
            new_idx = idx_maps[desc.controller_id].get(desc.led_index)
            if new_idx is not None:
                new_gid = len(new_table)
                new_table.append(
                    LEDDescriptor(
                        global_id=new_gid,
                        controller_id=desc.controller_id,
                        controller_name=desc.controller_name,
                        led_index=new_idx,
                    )
                )
                old_to_new_gid[desc.global_id] = new_gid
                kept_local_by_ctrl[desc.controller_id].add(new_idx)

    # Remap all saved ScanRound detections to the compacted global_ids (purging dropped ghost LEDs)
    kept_det_entries = 0
    dropped_det_entries = 0
    for rnd in project.rounds:
        for view in rnd.views:
            new_dets = {}
            for gid, cands in view.detections.items():
                ngid = old_to_new_gid.get(gid)
                if ngid is not None:
                    new_dets[ngid] = cands
                    kept_det_entries += 1
                else:
                    dropped_det_entries += 1
            view.detections = new_dets

    # Remap per-LED valid_from_round epochs to the compacted global_ids
    if project.valid_from_round:
        project.valid_from_round = {
            old_to_new_gid[g]: r for g, r in project.valid_from_round.items() if g in old_to_new_gid
        }

    # Remap painted LEDGroup global_ids cleanly
    for grp in project.led_groups:
        grp.led_ids = [old_to_new_gid[g] for g in grp.led_ids if g in old_to_new_gid]

    # Losslessly remap existing map_3d.leds in place (preserving calibrated 3D coords & poses)
    if project.map_3d is not None:
        new_map_leds = []
        for led in project.map_3d.leds:
            ngid = old_to_new_gid.get(led.global_id)
            if ngid is None:
                continue
            led.global_id = ngid
            if led.controller_id in idx_maps:
                new_local = idx_maps[led.controller_id].get(led.led_index)
                if new_local is None:
                    continue
                led.led_index = new_local
            new_map_leds.append(led)
        project.map_3d.leds = new_map_leds
        _recompute_map3d_counts(project.map_3d)
        if project.map_3d.components and len(project.map_3d.components) == 1:
            project.map_3d.components[0].led_count = project.map_3d.measured_count

    # Update project controllers' led_count, max_pin_leds, and bus_lengths
    for c in project.controllers:
        if c.id in trim_specs:
            _, new_lengths = trim_specs[c.id]
            clean = [int(x) for x in new_lengths]
            c.led_count = sum(clean)
            c.max_pin_leds = max(clean) if clean else 0
            c.bus_lengths = clean

    project.led_table = new_table
    return {
        "old_total_leds": old_total,
        "new_total_leds": len(new_table),
        "removed_ghost_leds": old_total - len(new_table),
        "kept_detection_entries": kept_det_entries,
        "dropped_detection_entries": dropped_det_entries,
    }


def _recompute_map3d_counts(map_3d: Any) -> None:
    """Refresh summary counts on an existing Map3DResult after in-place LED list edits."""
    if map_3d is None:
        return
    measured = 0
    interp = 0
    single = 0
    unmapped = 0
    reprojs: list[float] = []
    for l in map_3d.leds:
        if l.source == "measured":
            measured += 1
            reprojs.append(float(l.reproj_error_px))
        elif l.source == "interpolated":
            interp += 1
        else:
            if l.views_count == 1:
                single += 1
            else:
                unmapped += 1
    map_3d.total_leds = len(map_3d.leds)
    map_3d.measured_count = measured
    map_3d.interpolated_count = interp
    map_3d.single_view_count = single
    map_3d.unmapped_count = unmapped
    if reprojs:
        import numpy as np
        map_3d.median_reproj_px = round(float(np.median(reprojs)), 3)
    else:
        map_3d.median_reproj_px = 0.0


def _compact_project_excluding(
    project: ProjectData,
    drop_gids: set[int],
) -> dict[str, int]:
    """Remove `drop_gids` from project.led_table and losslessly compact global_ids across
    all ScanRound detections, valid_from_round epochs, and map_3d.leds.
    """
    from ledmap.models import LEDDescriptor

    old_total = len(project.led_table)
    new_table: list[LEDDescriptor] = []
    old_to_new_gid: dict[int, int] = {}
    for desc in project.led_table:
        if desc.global_id in drop_gids:
            continue
        ngid = len(new_table)
        new_table.append(
            LEDDescriptor(
                global_id=ngid,
                controller_id=desc.controller_id,
                controller_name=desc.controller_name,
                led_index=desc.led_index,
            )
        )
        old_to_new_gid[desc.global_id] = ngid

    for rnd in project.rounds:
        for view in rnd.views:
            view.detections = {
                old_to_new_gid[g]: cands for g, cands in view.detections.items() if g in old_to_new_gid
            }

    if project.valid_from_round:
        project.valid_from_round = {
            old_to_new_gid[g]: r for g, r in project.valid_from_round.items() if g in old_to_new_gid
        }

    for grp in project.led_groups:
        grp.led_ids = [old_to_new_gid[g] for g in grp.led_ids if g in old_to_new_gid]

    if project.map_3d is not None:
        new_leds = []
        for l in project.map_3d.leds:
            ngid = old_to_new_gid.get(l.global_id)
            if ngid is not None:
                l.global_id = ngid
                new_leds.append(l)
        project.map_3d.leds = new_leds
        _recompute_map3d_counts(project.map_3d)

    project.led_table = new_table
    return {"old_total_leds": old_total, "new_total_leds": len(new_table), "removed_leds": old_total - len(new_table)}


def sync_project_controllers_with_live(
    project: ProjectData,
    live_by_id: dict[str, WLEDController],
    selected_live: list[WLEDController],
) -> dict[str, Any]:
    """Automatically reconcile project controllers & led_table with live WLED hardware:
    - Shrunken controller (e.g. split a run onto a new box): drops vanished tail LEDs & compacts cleanly.
    - Grown controller (e.g. plugged a new strand into a free pin): appends new LEDs at max(global_id)+1.
    - Newly selected online controller: appends controller & its LEDs at max(global_id)+1.
    """
    from ledmap.models import LEDDescriptor, MappedLED3D

    shrunk: list[dict[str, Any]] = []
    grown: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    drop_gids: set[int] = set()
    to_append_existing: list[tuple[WLEDController, int, int]] = []

    existing_ids = {c.id for c in project.controllers}
    for pc in project.controllers:
        live = live_by_id.get(pc.id)
        if not live:
            continue
        pc.ip = live.ip
        pc.online = live.online
        pc.bridge_only = live.bridge_only
        if live.name:
            pc.name = live.name
        if live.version:
            pc.version = live.version
        if not live.online or live.led_count <= 0:
            continue
        if live.bus_lengths:
            pc.bus_lengths = list(live.bus_lengths)
        if live.max_pin_leds:
            pc.max_pin_leds = live.max_pin_leds

        ctrl_descs = [d for d in project.led_table if d.controller_id == pc.id]
        cur_count = (max((d.led_index for d in ctrl_descs), default=-1) + 1) if ctrl_descs else 0
        if live.led_count < cur_count:
            for d in ctrl_descs:
                if d.led_index >= live.led_count:
                    drop_gids.add(d.global_id)
            shrunk.append({"controller_id": pc.id, "name": pc.name, "old_count": cur_count, "new_count": live.led_count})
            pc.led_count = live.led_count
        elif live.led_count > cur_count:
            to_append_existing.append((pc, cur_count, live.led_count))
            grown.append({"controller_id": pc.id, "name": pc.name, "old_count": cur_count, "new_count": live.led_count})
            pc.led_count = live.led_count
        else:
            pc.led_count = live.led_count

    if drop_gids:
        _compact_project_excluding(project, drop_gids)

    # Append newly grown LEDs on existing controllers and newly selected controllers (append-only!)
    next_gid = max((d.global_id for d in project.led_table), default=-1) + 1
    appended_descs: list[LEDDescriptor] = []
    for pc, old_c, new_c in to_append_existing:
        for idx in range(old_c, new_c):
            d = LEDDescriptor(global_id=next_gid, controller_id=pc.id, controller_name=pc.name, led_index=idx)
            project.led_table.append(d)
            appended_descs.append(d)
            next_gid += 1

    for sc in selected_live:
        if sc.id in existing_ids or not sc.online or sc.led_count <= 0:
            continue
        project.controllers.append(sc.model_copy(deep=True))
        existing_ids.add(sc.id)
        added.append({"controller_id": sc.id, "name": sc.name, "led_count": sc.led_count})
        for idx in range(sc.led_count):
            d = LEDDescriptor(global_id=next_gid, controller_id=sc.id, controller_name=sc.name, led_index=idx)
            project.led_table.append(d)
            appended_descs.append(d)
            next_gid += 1

    # Sync newly appended LEDs into map_3d as unmapped (skipping temporary bridges) so Paint Unmapped lights them RED!
    if appended_descs and project.map_3d is not None:
        bridge_ids = {c.id for c in project.controllers if c.bridge_only}
        existing_map_gids = {l.global_id for l in project.map_3d.leds}
        for d in appended_descs:
            if d.controller_id in bridge_ids or d.global_id in existing_map_gids:
                continue
            project.map_3d.leds.append(
                MappedLED3D(
                    global_id=d.global_id,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    source="unmapped",
                    views_count=0,
                    confidence=0.0,
                )
            )
        _recompute_map3d_counts(project.map_3d)

    return {
        "changed": bool(shrunk or grown or added),
        "shrunk": shrunk,
        "grown": grown,
        "added": added,
        "dropped_leds": len(drop_gids),
        "appended_leds": len(appended_descs),
    }


def remove_controller_from_project(project: ProjectData, controller_id: str) -> dict[str, Any]:
    """Cleanly remove a taken-down / retired controller from the project and compact global_ids."""
    target = next((c for c in project.controllers if c.id == controller_id), None)
    if target is None:
        raise KeyError(f"Controller '{controller_id}' is not in this scene")
    drop_gids = {d.global_id for d in project.led_table if d.controller_id == controller_id}
    project.controllers = [c for c in project.controllers if c.id != controller_id]
    compacted = _compact_project_excluding(project, drop_gids)
    return {
        "controller_id": controller_id,
        "name": target.name,
        **compacted,
    }


DAILY_REBOOT_HOUR = 12  # local time on the Studio host


def seconds_until_daily_reboot(now: datetime) -> float:
    """Seconds from ``now`` to the next ``DAILY_REBOOT_HOUR`` o'clock, local time."""
    target = now.replace(hour=DAILY_REBOOT_HOUR, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


async def reboot_wled_controllers(
    ctrls: list[WLEDController], client: httpx.AsyncClient, *, gap_s: float = 3.0
) -> list[str]:
    """Reboot each controller in turn and return the names that accepted the request.

    A WLED that stays up for days can fall into a slow Wi-Fi state (seconds of latency, lost
    packets, no frames drawn) that only a reboot clears. The gap between controllers keeps the
    venue from going dark all at once.
    """
    rebooted: list[str] = []
    for i, ctrl in enumerate(ctrls):
        if i:
            await asyncio.sleep(gap_s)
        for _ in range(3):  # a controller in the slow state can take several seconds to answer
            try:
                r = await client.post(f"http://{ctrl.ip}/json/state", json={"rb": True}, timeout=10.0)
            except Exception:
                continue
            if r.status_code == 200:
                rebooted.append(ctrl.name)
                break
    return rebooted
