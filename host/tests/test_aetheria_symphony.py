"""Tests for the Aetheria Symphony 5-Act 3D volumetric light shader."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

CUSTOM_DIR = Path(__file__).resolve().parents[1] / "effects_custom"


def _build_synthetic_sanctuary() -> tuple[
    list[WLEDController], list[LEDDescriptor], Map3DResult
]:
    """Construct a full-scale (~3,944 LED) synthetic scene mirroring tree-evening landmarks."""
    specs = [
        ("wled-8bedec", "PERL4", [550, 449]),
        ("wled-c97364", "AMMO6", [199, 648]),
        ("wled-05167c", "AMMO8", [448]),
        ("wled-186d54", "AMMO4 (Bell Tent Outer Loop)", [199]),
        ("wled-8dc1c0", "AMMO15 Belle Tent", [160, 737]),
        ("wled-f2d05c", "Tuirya Art Space", [272]),
        ("wled-bc861c", "Stairs", [150, 99]),
        ("wled-3d4ac0", "AMMO2 (Rainbow Road)", [32]),
    ]
    controllers: list[WLEDController] = []
    led_table: list[LEDDescriptor] = []
    mapped: list[MappedLED3D] = []
    gid = 0

    for cid, cname, buses in specs:
        total = sum(buses)
        controllers.append(
            WLEDController(
                id=cid,
                name=cname,
                ip="127.0.0.1",
                led_count=total,
                online=True,
                selected=True,
                bus_lengths=list(buses),
            )
        )
        for lidx in range(total):
            led_table.append(
                LEDDescriptor(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=lidx,
                )
            )
            if cid in ("wled-8bedec", "wled-c97364", "wled-05167c", "wled-186d54"):
                drop = lidx // 25
                u = (lidx % 25) / 24.0
                y = (
                    0.45 - 0.85 * np.sin(np.pi * u)
                    if (drop % 2 == 0)
                    else -0.40 + 0.85 * np.sin(np.pi * u)
                )
                x = -0.65 + 0.10 * (drop % 14) + (0.25 if cid == "wled-8bedec" else -0.1)
                z = -1.15 + 0.14 * (drop // 4)
            elif cid == "wled-8dc1c0":
                if lidx < 160:
                    x = -0.25 + 0.85 * (lidx / 159.0)
                    y = -0.15
                    z = 0.6 + 0.7 * (lidx / 159.0)
                elif lidx < 620:
                    u = (lidx - 160) / 459.0
                    x = -0.35 + 0.25 * u
                    y = -0.15 + 0.22 * np.sin(u * 20.0)
                    z = 0.72 + 0.40 * u
                elif lidx < 795:
                    u = (lidx - 620) / 174.0
                    x = -0.7 + 1.8 * u
                    y = -0.35
                    z = -1.2 + 2.2 * np.sin(np.pi * u)
                else:
                    ang = 2.0 * np.pi * (lidx - 795) / max(1, total - 795)
                    x = -0.47 + 0.35 * np.cos(ang)
                    y = -0.34
                    z = -1.15 + 0.35 * np.sin(ang)
            elif cid == "wled-f2d05c":
                u = lidx / max(1, total - 1)
                x = -0.97 + 0.03 * np.sin(u * 4.0 * np.pi)
                y = 0.18 + 0.26 * u
                z = 1.37
            elif cid == "wled-bc861c":
                if lidx < 150:
                    u = lidx / 149.0
                    r = 0.28 * (1.0 - u)
                    ang = u * 8.0 * np.pi
                    x = -0.52 + r * np.cos(ang)
                    y = 0.0 + 0.60 * u
                    z = 2.55 + r * np.sin(ang)
                else:
                    u = (lidx - 150) / max(1, total - 151)
                    x = -0.77 + 0.92 * u
                    y = -0.02 + 0.86 * u
                    z = 3.02 + 0.38 * u
            else:
                u = lidx / max(1, total - 1)
                x = -0.23 + 0.88 * u
                y = -0.27 + 0.65 * np.sin(u * np.pi)
                z = -0.84 + 1.80 * u

            mapped.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=lidx,
                    x=float(x),
                    y=float(y),
                    z=float(z),
                    source="measured",
                )
            )
            gid += 1

    return controllers, led_table, Map3DResult(leds=mapped)


def test_discovery_and_metadata():
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert errs == {}
    assert "custom:aetheria_symphony" in effs
    meta = effs["custom:aetheria_symphony"]
    assert meta["name"] == "Aetheria Symphony"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"].keys()) == {
        "speed",
        "intensity",
        "contrast",
        "cascades",
        "sparkle",
        "act_offset",
    }


def test_empty_degenerate_and_generic_scenes():
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:aetheria_symphony"]
    fn = meta["fn"]

    ctx_empty = EffectContext(scene_name="empty", dt=0.033)
    out_u8 = fn(np.zeros((0, 3), dtype=np.float32), 0.0, {}, ctx_empty)
    assert out_u8.shape == (0, 3) and out_u8.dtype == np.uint8

    out_f32 = fn(np.zeros((0, 3), dtype=np.float32), 0.0, {"_float32": True}, ctx_empty)
    assert out_f32.shape == (0, 3) and out_f32.dtype == np.float32

    # Identical points (zero span) must not fail or emit NaNs
    same_pts = np.ones((60, 3), dtype=np.float32) * 0.25
    ctx_same = EffectContext(
        scene_name="degenerate",
        xyz=same_pts,
        controller_ids=["c0"] * 60,
        controller_names=["Generic"] * 60,
        led_indices=np.arange(60, dtype=np.int32),
        global_ids=np.arange(60, dtype=np.int32),
        bus_lengths={"c0": [60]},
        masks_by_name={"Generic": np.ones(60, dtype=bool)},
        masks_by_id={"c0": np.ones(60, dtype=bool)},
        dt=0.033,
    )
    out_same = fn(same_pts, 4.0, {**meta["defaults"], "_float32": True}, ctx_same)
    assert out_same.shape == (60, 3) and out_same.dtype == np.float32
    assert np.all(np.isfinite(out_same))

    # Generic 3D cloud without tree-evening controller names
    rng = np.random.default_rng(123)
    pts = rng.uniform(-1.0, 1.0, size=(320, 3)).astype(np.float32)
    ctx_gen = EffectContext(
        scene_name="generic",
        xyz=pts,
        controller_ids=["c1"] * 320,
        controller_names=["GenericStrip"] * 320,
        led_indices=np.arange(320, dtype=np.int32),
        global_ids=np.arange(320, dtype=np.int32),
        bus_lengths={"c1": [320]},
        masks_by_name={"GenericStrip": np.ones(320, dtype=bool)},
        masks_by_id={"c1": np.ones(320, dtype=bool)},
        dt=0.033,
    )
    rgb_f32 = fn(pts, 25.0, {**meta["defaults"], "_float32": True}, ctx_gen)
    assert rgb_f32.shape == (320, 3) and rgb_f32.dtype == np.float32
    assert np.all(np.isfinite(rgb_f32))
    assert float(rgb_f32.min()) >= 0.0 and float(rgb_f32.max()) <= 255.0
    assert float(rgb_f32.std()) > 5.0


def test_five_acts_chroma_contrast_landmarks_and_performance():
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:aetheria_symphony"]
    fn = meta["fn"]

    ctrls, table, map3d = _build_synthetic_sanctuary()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="tree-evening", simulation_mode=True)

    ctx_t = engine._ctx_template
    st_dict: dict = {}
    ctx = EffectContext(
        scene_name="tree-evening",
        xyz=ctx_t.xyz,
        controller_ids=ctx_t.controller_ids,
        controller_names=ctx_t.controller_names,
        led_indices=ctx_t.led_indices,
        global_ids=ctx_t.global_ids,
        bus_lengths=ctx_t.bus_lengths,
        masks_by_name=ctx_t.masks_by_name,
        masks_by_id=ctx_t.masks_by_id,
        state=st_dict,
        dt=0.033,
    )

    params = {**meta["defaults"], "_float32": True}

    # Evaluate peak center of each of the 5 Acts (110s cycle -> 11, 33, 55, 71.5, 95 s)
    # and verify temporal smoothness + low dither-chatter at 26 FPS (dt = 1/26)
    act_times = [11.0, 33.0, 55.0, 71.5, 95.0]
    dt_26 = 1.0 / 26.0
    frames = []
    for idx, t in enumerate(act_times):
        rgb = fn(ctx.xyz, t, params, ctx)
        rgb_next = fn(ctx.xyz, t + dt_26, params, ctx)
        assert rgb.shape == (len(ctx.xyz), 3)
        assert rgb.dtype == np.float32
        assert np.all(np.isfinite(rgb))
        assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 255.0
        p95 = float(np.percentile(rgb, 95))
        assert p95 > 120.0, f"Act {idx+1} p95 too dim: {p95}"
        # High jewel chroma (max - min channel spread on lit pixels > 55)
        lit_mask = np.max(rgb, axis=1) > 40.0
        assert int(np.sum(lit_mask)) > 80
        chroma = np.max(rgb[lit_mask], axis=1) - np.min(rgb[lit_mask], axis=1)
        assert float(np.mean(chroma)) > 55.0, f"Act {idx+1} chroma too low/muddy: {np.mean(chroma)}"

        # Temporal smoothness & anti-dither checks at 26 FPS
        step_diff = np.abs(rgb_next - rgb)
        assert float(np.percentile(step_diff, 99)) < 24.0, f"Act {idx+1} p99_step too high: {np.percentile(step_diff, 99)}"
        assert float(step_diff.max()) < 50.0, f"Act {idx+1} max_step too high: {step_diff.max()}"
        low_dither_frac = float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert low_dither_frac < 0.25, f"Act {idx+1} low_dither_zone too high: {low_dither_frac:.2%}"

        frames.append(rgb)

    # All landmarks detected cleanly
    assert st_dict["num_drops"] >= 40
    assert len(st_dict["ring_idxs"]) > 80
    assert len(st_dict["river_idxs"]) > 250
    assert len(st_dict["hedge_idxs"]) > 350
    assert len(st_dict["art_idxs"]) == 272
    assert len(st_dict["tree_idxs"]) == 150
    assert len(st_dict["stair_idxs"]) == 99

    # Every controller (including scattered AMMO2) actively animates across acts
    for cid, c_mask in ctx.masks_by_id.items():
        assert not np.allclose(frames[0][c_mask], frames[1][c_mask], atol=2.0), f"{cid} static"
        assert not np.allclose(frames[2][c_mask], frames[4][c_mask], atol=2.0), f"{cid} static"

    # Benchmark 40 consecutive frames after warmup (< 15 ms median)
    _ = fn(ctx.xyz, 1.0, params, ctx)
    bench_ms = []
    for k in range(40):
        t0 = time.perf_counter()
        _ = fn(ctx.xyz, 30.0 + k * 0.033, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 15.0

    # Slider responsiveness
    lo = fn(ctx.xyz, 33.0, {**params, "intensity": 0.15, "contrast": 0.1, "cascades": 0.0, "sparkle": 0.0}, ctx)
    hi = fn(ctx.xyz, 33.0, {**params, "intensity": 1.0, "contrast": 1.0, "cascades": 1.0, "sparkle": 1.0}, ctx)
    assert not np.allclose(lo, hi, atol=5.0)

    a0 = fn(ctx.xyz, 5.0, {**params, "act_offset": 0.0}, ctx)
    a1 = fn(ctx.xyz, 5.0, {**params, "act_offset": 0.4}, ctx)
    assert not np.allclose(a0, a1, atol=5.0)


def test_effect_engine_integration():
    ctrls, table, map3d = _build_synthetic_sanctuary()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="tree-evening", simulation_mode=True)
    engine.update_live(effect_id="custom:aetheria_symphony")

    st0 = engine.sim_control("reset")
    assert st0["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(35.0, dt=0.033)
    assert rgb0.shape == (len(table), 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
