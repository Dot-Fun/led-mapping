"""Tests for the Pixie Dust 3D fairy-landscape shader."""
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

EFFECT_ID = "custom:pixie_dust"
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


def _white(rgb: np.ndarray) -> int:
    """Number of LEDs that show white or silver: all three channels high."""
    return int((rgb.min(axis=1) > 110.0).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Pixie Dust"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "landscape", "fairies", "dust", "magic"}
    assert meta["defaults"]["speed"] == 1.0 and meta["defaults"]["magic"] == 0.0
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
    climax = fn.__globals__["_CLIMAX"] + 3.0  # the white lights are in flight
    for pts in (one, three, same):
        for ts in (12.0, climax):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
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
    climax = fn.__globals__["_CLIMAX"] + 3.0  # also covers the cached dust wake of the white lights
    for ts in (30.0, climax):
        fn(pts, ts, params, ctx)
        shared = fn(reordered, ts, params, ctx)
        fresh = fn(reordered, ts, params, None)
        assert np.allclose(shared, fresh, atol=1e-3)


def test_pixie_dust_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    era, climax = g["_ROUND_SECONDS"] / 4.0, g["_CLIMAX"]

    # The landscape: no white without fairies and dust, every LED lit, and over one round the
    # venue shows green, burgundy and blue or purple in turn. The green stays dark.
    bare = {**params, "fairies": 0.0, "dust": 0.0}
    round_frames = np.stack([fn(xyz, k * era / 2.0, bare, ctx) for k in range(8)])
    assert all(_white(frame) == 0 for frame in round_frames)
    assert float((round_frames.max(axis=2) > 6.0).mean()) > 0.97  # no dead strands
    r, gr, b = round_frames[..., 0], round_frames[..., 1], round_frames[..., 2]
    assert float((gr > np.maximum(r, b)).mean(axis=1).max()) > 0.15
    assert float((r > 2.0 * b).mean(axis=1).max()) > 0.15
    assert float((b > np.maximum(r, gr)).mean(axis=1).max()) > 0.50
    assert float(np.percentile(gr, 99)) < 150.0

    # Every third purple, three white lights shoot through, one after another.
    hush = fn(xyz, climax - 0.5, {**params, "dust": 0.0, "magic": 0.02}, ctx)
    shots = [fn(xyz, climax + j * g["_SHOT_GAP"] + 0.25, {**params, "dust": 0.0, "magic": 0.02}, ctx) for j in range(3)]
    assert all(_white(shot) > _white(hush) for shot in shots)
    # Their dust stays behind after the last one has gone, and fairies fly at other times too.
    after = climax + 2.0 * g["_SHOT_GAP"] + g["_SHOT_SECONDS"] + 4.0
    assert _white(fn(xyz, after, {**params, "fairies": 0.8}, ctx)) > _white(fn(xyz, after, {**params, "dust": 0.0}, ctx))
    assert max(_white(fn(xyz, ts, params, ctx)) for ts in (60.0, 61.0, 62.0, 63.0)) > 0

    # Dark-floor purity in every era, and frame-to-frame fluidity outside the climax.
    for ts in (6.0, 20.0, 33.0, 46.0, 70.0, 150.0):
        rgb = fn(xyz, ts, params, ctx)
        low_dither_pct = 100.0 * float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert low_dither_pct < KPI_GATES["low_dither_pct_lt"]
        step = np.abs(fn(xyz, ts + DT_38, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= KPI_GATES["temporal_p99_255_le"]

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT_38, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= max(25.0, 1.8 * KPI_GATES["temporal_p99_255_le"])
    assert not np.allclose(fn(xyz, 10.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, climax + k * DT_38, params, ctx)  # the busiest seconds of the cycle
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 4.0

    # Each aesthetic slider changes the frame.
    for key in ("landscape", "fairies", "dust", "magic"):
        lo = fn(xyz, 61.0, {**params, key: 0.0 if key != "magic" else 0.1}, ctx)
        hi = fn(xyz, 61.0, {**params, key: 1.0}, ctx)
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
