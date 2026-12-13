"""Tests for the Twin Rings 3D shader (effects_custom/exotic_sphere.py)."""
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

EFFECT_ID = "custom:exotic_sphere"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
DAY = 86400.0


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")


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


def _attempts(fn, xyz: np.ndarray) -> list[float]:
    """Show times at which the pair in the heart starts an attempt, in the epoch that starts at 0."""
    fn(xyz, 0.0, {}, None)
    g = fn.__globals__
    return [p["at"] for p in g["_plan"](g["_LIVE"]["topo"], 0)]


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Twin Rings"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "singles", "halo"}
    assert meta["defaults"]["speed"] == 1.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_empty_sparse_degenerate_and_stateless_inputs():
    # The mode reads LED positions only, so no context, an empty one and a scene with no project file all render.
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
        for ts in (12.0, _attempts(fn, pts)[0] + fn.__globals__["_DRAW_S"] + 0.5, 400.0, 650.0):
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
    for ts in (30.0, 400.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(pts[perm].copy(), ts, params, ctx), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached places.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    first = fn(moved, 30.0, params, ctx)
    fn(pts, 30.0, params, ctx)
    assert np.allclose(fn(moved.copy(), 30.0, params, _ctx(_engine())), first, atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    attempts = _attempts(fn, xyz)
    t_core = attempts[0] + fn.__globals__["_DRAW_S"] + 0.5

    def white(rgb: np.ndarray) -> int:
        return int((rgb.min(axis=1) > 170.0).sum())

    def lime(rgb: np.ndarray) -> int:
        return int(((rgb[:, 0] > 60.0) & (rgb[:, 1] > 150.0) & (rgb[:, 2] < 40.0)).sum())

    def magenta(rgb: np.ndarray) -> int:
        return int(((rgb[:, 0] > 120.0) & (rgb[:, 1] < 40.0) & (rgb[:, 2] > 120.0)).sum())

    # Every LED stays lit (the night never goes dark), with bright lights and no dither-band values.
    for ts in (20.0, t_core - 2.0, t_core, t_core + 3.0, 200.0, 400.0, 640.0):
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
    assert not np.allclose(fn(xyz, 20.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The best of several frames, because a busy machine stretches any single one.
    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.min(bench_ms)) < 4.0

    # The white core shows only while the pair tries to cancel.
    assert white(fn(xyz, t_core, params, ctx)) > 0
    assert white(fn(xyz, 20.0, params, ctx)) == 0 and white(fn(xyz, t_core + 30.0, params, ctx)) == 0
    # Each failed attempt sends one pair out. It glows at its place and then sails off, so besides the pair in
    # the heart one or two are out at once. And an attempt, the main event, shows inside any 30 s.
    cast, topo = fn.__globals__["_cast"], fn.__globals__["_LIVE"]["topo"]
    pairs = [sum(h[10] for h in cast(at + 20.0, topo, 0.7)[0]) for at in attempts]
    assert all(2 <= k <= 3 for k in pairs)
    assert float(np.max(np.diff(attempts))) <= 30.0
    # A single ring keeps its size for its whole life, and a light of a pair never draws its whole ring.
    for ts in (20.0, 21.5, 30.0):
        rings = cast(ts, topo, 0.7)[0]
        assert all(h[12] < 1.0 for h in rings if h[10] == 1)
    sizes: dict = {}
    for k in range(400):
        for h in cast(10.0 + 0.25 * k, topo, 0.7)[0]:
            if h[9] == fn.__globals__["_SINGLE_SLIDE"]:
                sizes.setdefault(id(h[0]), set()).add(round(h[1], 9))
    assert sizes and all(len(v) == 1 for v in sizes.values())
    # The sliders: no single rings at all, and a wider or a tighter glow.
    assert lime(fn(xyz, 20.0, {**params, "singles": 1.0}, ctx)) > 0
    assert lime(fn(xyz, 20.0, {**params, "singles": 0.0}, ctx)) == 0
    # The pair in the heart is always there. (On this flat test venue its magenta light is at times outside the LEDs.)
    assert max(magenta(fn(xyz, ts, {**params, "singles": 0.0}, ctx)) for ts in (10.0, 20.0, 30.0, 40.0)) > 0
    assert not np.allclose(fn(xyz, 20.0, {**params, "halo": 0.0}, ctx), fn(xyz, 20.0, {**params, "halo": 1.0}, ctx), atol=4.0)
    for name in ("singles", "halo"):
        for value in (0.0, 0.5, 1.0):
            assert np.all(np.isfinite(fn(xyz, 77.0, {**params, name: value}, ctx)))

    # Two pinned clocks three days apart give two different pictures.
    monkeypatch.setenv("LEDMAP_T0", "1797000000")
    one_evening = fn(xyz, 90.0, params, ctx)
    monkeypatch.setenv("LEDMAP_T0", str(1797000000 + 3 * DAY))
    assert not np.allclose(fn(xyz, 90.0, params, ctx), one_evening, atol=10.0)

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


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
