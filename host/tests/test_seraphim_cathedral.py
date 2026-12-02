"""Tests for the custom Seraphim Cathedral 3D spatial shader."""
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
    """Construct a synthetic multi-zone scene mirroring tree-evening landmarks."""
    specs = [
        ("wled-perl4", "PERL4", [180, 120]),
        ("wled-ammo6", "AMMO6", [120, 180]),
        ("wled-ammo8", "AMMO8", [150]),
        ("wled-ammo4", "AMMO4 (Bell Tent Outer Loop)", [120]),
        ("wled-ammo15", "AMMO15 Belle Tent", [160, 750]),
        ("wled-art", "Tuirya Art Space", [140]),
        ("wled-stairs", "Stairs", [100, 80]),
        ("wled-ammo2", "AMMO2 (Rainbow Road)", [32]),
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
            if cid in ("wled-perl4", "wled-ammo6", "wled-ammo8", "wled-ammo4"):
                # Vertical draped U-strands (~15 LEDs up/down)
                drop = lidx // 20
                u = (lidx % 20) / 19.0
                y = 0.45 - 0.85 * np.sin(np.pi * u) if (drop % 2 == 0) else -0.40 + 0.85 * np.sin(np.pi * u)
                x = -0.6 + 0.14 * (drop % 10) + (0.2 if cid == "wled-perl4" else -0.1)
                z = -1.1 + 0.12 * (drop // 2)
            elif cid == "wled-ammo15":
                if lidx < 160:
                    x = -0.2 + 0.6 * (lidx / 159.0)
                    y = -0.12
                    z = 0.7 + 0.5 * (lidx / 159.0)
                elif lidx < 620:
                    u = (lidx - 160) / 459.0
                    x = -0.3 + 0.25 * u
                    y = -0.12 + 0.22 * np.sin(u * 20.0)
                    z = 0.75 + 0.35 * u
                elif lidx < 795:
                    u = (lidx - 620) / 174.0
                    x = -0.7 + 1.8 * u
                    y = -0.35
                    z = -1.2 + 2.2 * np.sin(np.pi * u)
                else:
                    ang = 2.0 * np.pi * (lidx - 795) / 115.0
                    x = -0.48 + 0.35 * np.cos(ang)
                    y = -0.34
                    z = -1.14 + 0.35 * np.sin(ang)
            elif cid == "wled-art":
                u = lidx / 139.0
                x = -0.97 + 0.03 * np.sin(u * 4.0 * np.pi)
                y = 0.18 + 0.26 * u
                z = 1.37
            elif cid == "wled-stairs":
                if lidx < 100:
                    u = lidx / 99.0
                    r = 0.28 * (1.0 - u)
                    ang = u * 8.0 * np.pi
                    x = -0.5 + r * np.cos(ang)
                    y = 0.0 + 0.6 * u
                    z = 2.55 + r * np.sin(ang)
                else:
                    u = (lidx - 100) / 79.0
                    x = -0.77 + 0.92 * u
                    y = -0.02 + 0.86 * u
                    z = 3.02 + 0.38 * u
            else:
                u = lidx / 31.0
                x = -0.2 + 0.8 * u
                y = -0.2 + 0.4 * np.sin(u * np.pi)
                z = -0.4 + 0.8 * u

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
    assert "custom:seraphim_cathedral" in effs
    meta = effs["custom:seraphim_cathedral"]
    assert meta["name"] == "Seraphim Cathedral"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"].keys()) == {
        "speed",
        "warmth",
        "ethereal",
        "feathers",
        "shimmer",
        "wing_sweep",
    }


def test_empty_and_generic_scene_rendering():
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:seraphim_cathedral"]
    fn = meta["fn"]

    # Empty input
    ctx_empty = EffectContext(scene_name="empty", dt=0.033)
    out_empty_u8 = fn(np.zeros((0, 3), dtype=np.float32), 0.0, {}, ctx_empty)
    assert out_empty_u8.shape == (0, 3) and out_empty_u8.dtype == np.uint8

    out_empty_f32 = fn(
        np.zeros((0, 3), dtype=np.float32), 0.0, {"_float32": True}, ctx_empty
    )
    assert out_empty_f32.shape == (0, 3) and out_empty_f32.dtype == np.float32

    # Generic 3D cloud without tree-evening controller names
    rng = np.random.default_rng(42)
    pts = rng.uniform(-1.0, 1.0, size=(300, 3)).astype(np.float32)
    ctx_gen = EffectContext(
        scene_name="generic",
        xyz=pts,
        controller_ids=["c1"] * 300,
        controller_names=["GenericStrip"] * 300,
        led_indices=np.arange(300, dtype=np.int32),
        global_ids=np.arange(300, dtype=np.int32),
        bus_lengths={"c1": [300]},
        masks_by_name={"GenericStrip": np.ones(300, dtype=bool)},
        masks_by_id={"c1": np.ones(300, dtype=bool)},
        dt=0.033,
    )
    rgb_f32 = fn(pts, 1.5, {**meta["defaults"], "_float32": True}, ctx_gen)
    assert rgb_f32.shape == (300, 3) and rgb_f32.dtype == np.float32
    assert np.all(np.isfinite(rgb_f32))
    assert float(rgb_f32.min()) >= 0.0 and float(rgb_f32.max()) <= 255.0
    assert float(rgb_f32.std()) > 5.0

    rgb_u8 = fn(pts, 4.0, dict(meta["defaults"]), ctx_gen)
    assert rgb_u8.shape == (300, 3) and rgb_u8.dtype == np.uint8
    assert not np.allclose(rgb_f32, rgb_u8.astype(np.float32), atol=1.0)


def test_multi_zone_sanctuary_landmarks_sliders_and_performance():
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:seraphim_cathedral"]
    fn = meta["fn"]

    ctrls, table, map3d = _build_synthetic_sanctuary()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.simulation_mode = True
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

    params = dict(meta["defaults"])
    params["_float32"] = True

    # Evaluate across key choreography moments (including Blessing Wave & Grand Wing Sweep)
    times = []
    outputs = []
    for t in [0.0, 2.0, 7.8, 15.0, 21.8, 24.0]:
        t0 = time.perf_counter()
        rgb = fn(ctx.xyz, t, params, ctx)
        times.append((time.perf_counter() - t0) * 1000.0)
        assert rgb.shape == (len(ctx.xyz), 3)
        assert np.all(np.isfinite(rgb))
        outputs.append(rgb)

    # All landmark masks must be detected cleanly
    assert st_dict["num_drops"] > 10
    assert len(st_dict["tent_idxs"]) > 50
    assert len(st_dict["hedge_idxs"]) > 200
    assert len(st_dict["border_idxs"]) > 150
    assert len(st_dict["art_idxs"]) == 140
    assert len(st_dict["tree_idxs"]) == 100
    assert len(st_dict["stair_idxs"]) == 80

    # Benchmark 30 consecutive frames for < 20 ms median
    bench_ms = []
    for k in range(30):
        t0 = time.perf_counter()
        _ = fn(ctx.xyz, 1.0 + k * 0.033, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 20.0

    # Slider responsiveness: warmth, wing_sweep, shimmer
    warm_lo = fn(ctx.xyz, 22.0, {**params, "warmth": 0.0, "wing_sweep": 0.0, "shimmer": 0.0}, ctx)
    warm_hi = fn(ctx.xyz, 22.0, {**params, "warmth": 1.0, "wing_sweep": 1.0, "shimmer": 1.0}, ctx)
    assert not np.allclose(warm_lo, warm_hi, atol=2.0)


def test_effect_engine_sim_control_integration():
    ctrls, table, map3d = _build_synthetic_sanctuary()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="tree-evening", simulation_mode=True)
    engine.update_live(effect_id="custom:seraphim_cathedral")

    st0 = engine.sim_control("reset")
    assert st0["effect_errors"] == {}
    rgb0 = engine.render_once(0.0, dt=0.033)
    rgb1 = engine.render_once(2.5, dt=0.033)
    assert rgb0.shape == (len(table), 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)

    st1 = engine.sim_control("step", step_dt=0.05)
    assert st1["paused"] is True
    assert engine.effect_errors() == {}
