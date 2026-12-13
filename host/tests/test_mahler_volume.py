"""Tests for the Mahler's Jewel 3D shader."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

HOST_DIR = Path(__file__).resolve().parents[1]
CUSTOM_DIR = HOST_DIR / "effects_custom"
sys.path.insert(0, str(HOST_DIR.parent / "scripts"))
from render_effect_preview import KPI_GATES  # noqa: E402

EFFECT_ID = "custom:mahler_volume"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1_797_000_000.0  # with the clock pinned here the moments below are known
T_DOUGH = 0.0  # 1/p = 0.71: far from the floor, and squeezed
T_FLOOR = 50.0  # 1/p = 1: K is the octahedron, K° the cube round it, and the pair is at rest
T_BALL = 120.0  # 1/p = 0.5: both bodies are balls before the squeeze


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", str(int(T0)))
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands plus one ground loop set apart (2,300 LEDs).

    A small fixed jitter breaks the lattice symmetry, as a real map does, so no two LEDs tie.
    """
    specs = [("c-left", "Curtain Left", 1000), ("c-right", "Curtain Right", 1000), ("c-loop", "Ground Loop", 300)]
    jitter = np.random.default_rng(7).normal(0.0, 0.004, size=(2300, 3))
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
                x, y, z = 3.0 + 0.5 * np.cos(ang), -0.42, 0.5 * np.sin(ang)
            x, y, z = np.array([x, y, z]) + jitter[gid]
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
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _pearl(rgb: np.ndarray) -> int:
    """LEDs lit warm white. Every other colour of the mode is a pure hue, with one channel near zero."""
    return int((rgb.min(axis=1) > 110.0).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Mahler's Jewel"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "squeeze", "pearls"}
    assert meta["defaults"]["speed"] == 1.0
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
        for ts in (T_DOUGH, T_FLOOR, T_BALL):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_not_led_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    for ts in (T_DOUGH, T_FLOOR):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(pts[perm].copy(), ts, params, ctx), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached figure.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert np.allclose(fn(moved, 30.0, params, ctx), fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit (the night never goes dark), with bright bodies and no dither-band values.
    means = []
    for ts in (T_DOUGH, 20.0, T_FLOOR, 90.0, T_BALL, 185.0, 260.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        means.append(float(rgb.max(axis=1).mean()))
    # One body thins while the other fills the room, so the venue never dims or flares as a whole.
    assert min(means) >= 0.6 * max(means)

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    best_ms = []
    for run in range(5):  # the best of several runs: one run measures the load on the machine too
        bench_ms = []
        for k in range(60):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + 97.0 * run + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best_ms.append(float(np.median(bench_ms)))
    assert min(best_ms) < 4.0

    # Pearls show only while the pair rests on the floor, and the slider removes them.
    assert _pearl(fn(xyz, T_FLOOR, params, ctx)) > 0
    assert _pearl(fn(xyz, T_DOUGH, params, ctx)) == 0 and _pearl(fn(xyz, T_BALL, params, ctx)) == 0
    assert _pearl(fn(xyz, T_FLOOR, {**params, "pearls": 0.0}, ctx)) == 0
    # The squeeze changes the dough, and it cannot touch the pair at rest on the floor.
    lo, hi = (fn(xyz, T_DOUGH, {**params, "squeeze": v}, ctx) for v in (0.0, 1.0))
    assert not np.allclose(lo, hi, atol=4.0)
    lo, hi = (fn(xyz, T_FLOOR, {**params, "squeeze": v}, ctx) for v in (0.0, 1.0))
    assert np.array_equal(lo, hi)


def test_two_evenings_days_apart_differ(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    first = [fn(ctx.xyz, ts, params, ctx).copy() for ts in (30.0, 300.0)]
    monkeypatch.setenv("LEDMAP_T0", str(int(T0) + 3 * 86400))
    later = [fn(ctx.xyz, ts, params, ctx) for ts in (30.0, 300.0)]
    for a, b in zip(first, later):
        assert float(np.mean(np.abs(a - b))) > 12.0


def test_renders_with_neutral_extras():
    # No scan data and no project file: the figure needs only the positions of the LEDs.
    meta = _effect()
    ctx = _ctx(_engine())
    for bare in (EffectContext(), EffectContext(scene_name="no-such-venue", xyz=ctx.xyz), None):
        rgb = meta["fn"](ctx.xyz, T_FLOOR, {**meta["defaults"], "_float32": True}, bare)
        assert rgb.shape == (2300, 3) and float(rgb.max(axis=1).min()) >= 6.0
        assert np.array_equal(rgb, meta["fn"](ctx.xyz, T_FLOOR, {**meta["defaults"], "_float32": True}, ctx))


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
