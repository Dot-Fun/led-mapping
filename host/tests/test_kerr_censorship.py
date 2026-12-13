"""Tests for The Sealed Fall 3D shader."""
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

EFFECT_ID = "custom:kerr_censorship"
FPS = 52.0
DT = 1.0 / FPS
DAY = 86400.0
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
# With the clock pinned to 0 the first fall leaves its end at 0 s, its ghosts open at 49.8 s and it is sealed at 55.15 s,
# as the second fall leaves the other end.
T_LAUNCH = 1.0
T_BALL = 20.0
T_GHOSTS = 54.0
T_SEAL = 55.8


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # no project file: the helper gives neutral extras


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


def _ctx(engine: EffectEngine, order: np.ndarray | None = None) -> EffectContext:
    tpl = engine._ctx_template
    pick = (lambda a: a) if order is None else (lambda a: [a[i] for i in order])
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz, controller_ids=pick(tpl.controller_ids), controller_names=tpl.controller_names,
        led_indices=pick(tpl.led_indices), global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _pale(rgb: np.ndarray) -> np.ndarray:
    """LEDs that show pale light: the core of a ball, the spark, or the shell that seals the heart."""
    return rgb.min(axis=1) > 0.45 * rgb.max(axis=1).max()


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "The Sealed Fall"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "ghosts", "wake"}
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
        for ts in (T_LAUNCH, T_BALL, T_GHOSTS, T_SEAL):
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
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(engine, perm)
    for ts in (T_BALL, T_GHOSTS):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(pts[perm].copy(), ts, params, shuffled), base[perm], atol=0.5)
    # The ghosts run along wires, so the wiring is part of the cache key: other wiring on the same points moves them.
    assert not np.allclose(fn(pts, T_GHOSTS, params, shuffled), fn(pts, T_GHOSTS, params, ctx), atol=4.0)
    # A different venue with the same LED count and bounds must not reuse the cached geometry.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, T_BALL, params, ctx)
    fn.__globals__["_LIVE"].clear()
    assert np.allclose(cached, fn(moved, T_BALL, params, ctx), atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit through launch, flight, ghosts and seal, with no dither-band values and no jumps.
    for ts in (T_LAUNCH, T_BALL, 45.0, T_GHOSTS, T_SEAL, 200.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, T_BALL, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    best_ms = []
    for run in range(5):  # the best of several runs, so a busy machine does not fail the test
        bench_ms = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + 30.0 * run + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best_ms.append(float(np.median(bench_ms)))
    assert min(best_ms) < 4.0

    # The ball is the brightest thing in flight and has a pale core, and four seconds later it is elsewhere.
    pts = np.asarray(xyz, dtype=np.float64)
    ball_a, ball_b = fn(xyz, T_BALL, params, ctx), fn(xyz, T_BALL + 4.0, params, ctx)
    # The white-hot centre is small, so sample the first lap: between strands it can light almost nothing.
    assert max(int(_pale(fn(xyz, ts, params, ctx)).sum()) for ts in np.arange(6.0, 30.0, 2.0)) > 5
    top_a, top_b = (pts[np.argsort(-f.sum(axis=1))[:40]].mean(axis=0) for f in (ball_a, ball_b))
    assert float(np.linalg.norm(top_a - top_b)) > 0.2
    # The seal is a small pale shell at the heart, never the whole site.
    assert 0 < int(_pale(fn(xyz, T_SEAL, params, ctx)).sum()) < 0.15 * len(pts)

    # Ghosts creep out along a few wires before the seal, and the slider removes them. The wake slider changes the dye.
    with_ghosts = fn(xyz, T_GHOSTS, {**params, "ghosts": 1.0}, ctx)
    changed = int((np.abs(with_ghosts - fn(xyz, T_GHOSTS, {**params, "ghosts": 0.0}, ctx)).max(axis=1) > 30.0).sum())
    assert 10 < changed < 0.25 * len(pts)
    lo = fn(xyz, 200.0, {**params, "wake": 0.0}, ctx)
    hi = fn(xyz, 200.0, {**params, "wake": 1.0}, ctx)
    assert not np.allclose(lo, hi, atol=4.0)

    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    live = _ctx(_engine())
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, live)
    first = fn(xyz, 90.0, params, live)
    # Studio clears effect state when a controller drops or returns. The picture must not jump or rebuild then.
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, live)
    assert not np.allclose(fn(xyz, 90.0, params, live), first, atol=10.0)


def test_two_pinned_clocks_days_apart_give_different_pictures(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    frames = []
    for day in (0.0, 1.0, 3.0):
        monkeypatch.setenv("LEDMAP_T0", str(1.8e9 + day * DAY))
        frames.append(fn(ctx.xyz, 50.0, params, ctx))
    for i in range(3):
        for j in range(i):
            assert not np.allclose(frames[i], frames[j], atol=10.0)


def test_renders_with_neutral_extras_and_without_wiring(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    neutral = fn(ctx.xyz, T_GHOSTS, params, ctx)  # no project file for this scene: neutral scan data
    assert np.all(np.isfinite(neutral)) and float(neutral.max(axis=1).min()) >= 6.0
    # The mode takes everything from the map, so a missing project file changes nothing.
    monkeypatch.setenv("LEDMAP_SCENE_JSON", "/nonexistent/project.json")
    assert np.array_equal(fn(ctx.xyz, T_GHOSTS, params, ctx), neutral)
    bare = fn(np.asarray(ctx.xyz), T_GHOSTS, params, None)  # no controller ids or LED indices: wires follow array order
    assert np.all(np.isfinite(bare)) and float(bare.max(axis=1).min()) >= 6.0


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
