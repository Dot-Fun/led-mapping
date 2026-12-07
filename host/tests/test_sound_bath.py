"""Tests for the Sound Bath 3D standing-wave shader."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

HOST_DIR = Path(__file__).resolve().parents[1]
CUSTOM_DIR = HOST_DIR / "effects_custom"
sys.path.insert(0, str(HOST_DIR.parent / "scripts"))
from render_effect_preview import KPI_GATES  # noqa: E402

EFFECT_ID = "custom:sound_bath"
DT_38 = 1.0 / 38.0


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands plus one ground loop (2,300 LEDs)."""
    specs = [("c-left", "Curtain Left", 1000), ("c-right", "Curtain Right", 1000), ("c-loop", "Ground Loop", 300)]
    controllers, led_table, mapped = [], [], []
    gid = 0
    for ci, (cid, cname, total) in enumerate(specs):
        controllers.append(
            WLEDController(id=cid, name=cname, ip="127.0.0.1", led_count=total, online=True, selected=True, bus_lengths=[total])
        )
        for lidx in range(total):
            if ci < 2:
                strand, u = divmod(lidx, 25)
                x = -1.0 + 0.05 * strand + (0.0 if ci == 0 else 0.025)
                y = -0.4 + 0.9 * (u / 24.0 if strand % 2 == 0 else 1.0 - u / 24.0)
                z = -0.6 + 0.3 * (strand % 5) + (0.0 if ci == 0 else 0.15)
            else:
                ang = 2.0 * np.pi * lidx / total
                x, y, z = 1.1 * np.cos(ang), -0.42, 0.9 * np.sin(ang)
            led_table.append(LEDDescriptor(global_id=gid, controller_id=cid, controller_name=cname, led_index=lidx))
            mapped.append(
                MappedLED3D(
                    global_id=gid, controller_id=cid, controller_name=cname, led_index=lidx,
                    x=float(x), y=float(y), z=float(z), source="measured",
                )
            )
            gid += 1
    return controllers, led_table, Map3DResult(leds=mapped)


def _engine() -> EffectEngine:
    ctrls, table, map3d = _build_scene()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="generic", simulation_mode=True)
    return engine


def _ctx(engine: EffectEngine) -> EffectContext:
    tpl = engine._ctx_template
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT_38,
    )


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Sound Bath"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "beat", "strike", "shimmer", "passage"}
    assert meta["defaults"]["speed"] == 1.0 and meta["defaults"]["passage"] == 0.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_empty_sparse_degenerate_and_stateless_inputs():
    meta = _effect()
    fn = meta["fn"]
    empty = np.zeros((0, 3), dtype=np.float32)
    assert fn(empty, 0.0, {}, EffectContext()).dtype == np.uint8
    out_empty = fn(empty, 0.0, {"_float32": True}, EffectContext())
    assert out_empty.shape == (0, 3) and out_empty.dtype == np.float32

    one = np.array([[0.1, 0.2, -0.3]], dtype=np.float32)
    three = np.array([[-0.5, 0.0, 0.2], [0.0, 0.3, -0.1], [0.6, -0.2, 0.4]], dtype=np.float32)
    same = np.full((60, 3), 0.25, dtype=np.float32)
    for pts in (one, three, same):
        out_u8 = fn(pts, 12.0, dict(meta["defaults"]), None)
        out_f32 = fn(pts, 12.0, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
        assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
        assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
        assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
        assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_state_cache_follows_geometry_not_led_count():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    # Same LED count and bounds, different order: a count-only cache key would reuse stale fields.
    reordered = pts[::-1].copy()
    fn(pts, 30.0, params, ctx)
    shared = fn(reordered, 30.0, params, ctx)
    fresh = fn(reordered, 30.0, params, None)
    assert np.allclose(shared, fresh, atol=1e-3)


def test_sound_bath_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every slowed beat stays far below the 3 Hz photosensitivity limit.
    assert float(np.max(np.abs(fn.__globals__["_BEAT_RAD"]))) / (2.0 * np.pi) < 1.0

    # `passage` pins the four passages. The single tone is saturated arcs with dim nodes between
    # them, and over one turn of the hue flow the whole rainbow passes through the venue.
    bowl, rising, deep, single = (fn(xyz, 300.0, {**params, "passage": v}, ctx) for v in (0.02, 0.34, 0.67, 1.0))
    for a, b in ((bowl, rising), (rising, deep), (deep, single)):
        assert not np.allclose(a, b, atol=8.0)
    turn = np.stack([fn(xyz, ts, {**params, "passage": 1.0}, ctx) for ts in (300.0, 310.0, 320.0, 330.0)])
    assert float(turn.max(axis=(0, 1)).min()) >= 140.0  # red, green and blue all appear
    assert bool(np.all(single.min(axis=1) <= 0.25 * single.max(axis=1) + 1.0))  # saturated hues only
    assert float((single.max(axis=1) < 40.0).mean()) > 0.15  # dim nodes between the arcs
    assert float(np.percentile(rising, 95)) >= 140.0

    # Dark-floor purity and frame-to-frame fluidity in every passage of the drifting cycle.
    for ts in (20.0, 105.0, 255.0, 405.0, 555.0):
        rgb = fn(xyz, ts, params, ctx)
        low_dither_pct = 100.0 * float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert low_dither_pct < KPI_GATES["low_dither_pct_lt"]
        step = np.abs(fn(xyz, ts + DT_38, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= KPI_GATES["temporal_p99_255_le"]

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT_38, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= KPI_GATES["temporal_p99_255_le"]
    assert not np.allclose(fn(xyz, 10.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT_38, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 4.0

    # Each aesthetic slider changes the frame. t = 305 s falls a few seconds after a stroke.
    for key, pinned in (("beat", 0.02), ("strike", 0.34), ("shimmer", 0.34)):
        lo = fn(xyz, 305.0, {**params, "passage": pinned, key: 0.0}, ctx)
        hi = fn(xyz, 305.0, {**params, "passage": pinned, key: 1.0}, ctx)
        assert not np.allclose(lo, hi, atol=4.0), key


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
