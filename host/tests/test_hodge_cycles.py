"""Tests for the Four Shadows, One Body 3D shader (file slug hodge_cycles)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

HOST_DIR = Path(__file__).resolve().parents[1]
CUSTOM_DIR = HOST_DIR / "effects_custom"
sys.path.insert(0, str(HOST_DIR.parent / "scripts"))
from render_effect_preview import KPI_GATES  # noqa: E402

EFFECT_ID = "custom:hodge_cycles"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1_797_000_000
DAY = 86_400


@pytest.fixture(autouse=True)
def _pinned_clock_and_clean_caches(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", str(T0))
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)
    _effect()["fn"].__globals__["_LIVE"].clear()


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
    pick = np.arange(len(tpl.xyz)) if order is None else order
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz[pick], controller_ids=[tpl.controller_ids[i] for i in pick],
        controller_names=[tpl.controller_names[i] for i in pick], led_indices=tpl.led_indices[pick],
        global_ids=tpl.global_ids[pick], bus_lengths=tpl.bus_lengths, state={}, dt=DT,
    )


def _white(rgb: np.ndarray) -> np.ndarray:
    return rgb.min(axis=1) > 150.0


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Four Shadows, One Body"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"girth", "jewel"}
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
        for ts in (12.0, 45.0, 200.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_and_wires_not_led_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(engine, perm)
    for ts in (30.0, 45.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs on the same wires, listed in another order, get the same light.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached places.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, 30.0, params, ctx)
    fn.__globals__["_LIVE"].clear()
    assert np.allclose(cached, fn(moved, 30.0, params, ctx), atol=1e-3)
    # The same positions wired to other controllers are another venue too: pools run along other wires.
    rewired = _ctx(engine)
    rewired.led_indices = rewired.led_indices[::-1].copy()
    fn(pts, 30.0, params, ctx)
    key = fn.__globals__["_LIVE"]["topo"]["key"]
    fn(pts.copy(), 30.0, params, rewired)
    assert fn.__globals__["_LIVE"]["topo"]["key"] != key


def test_shadows_find_their_body_and_nothing_is_layered(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    score = fn.__globals__["_score"]

    # Before: while a quadruple searches, no LED is white. After: every bound quadruple holds a white body.
    for ts in (20.0, 140.0, 260.0):
        monkeypatch.setitem(fn.__globals__, "_score", lambda tt, q, sites: (0.0, *score(tt, q, sites)[1:]))
        free = fn(xyz, ts, params, ctx)
        assert int(_white(free).sum()) == 0
        monkeypatch.setitem(fn.__globals__, "_score", lambda tt, q, sites: (1.0, *score(tt, q, sites)[1:]))
        assert int(_white(fn(xyz, ts, params, ctx)).sum()) >= 8
        assert int(_white(fn(xyz, ts, {**params, "jewel": 0.0}, ctx)).sum()) == 0
        # The `girth` slider fattens the shafts.
        monkeypatch.setitem(fn.__globals__, "_FILL", 1e-3)  # no steadying of the lit share, so the slider acts alone
        thin, fat = (float((fn(xyz, ts, {**params, "girth": g}, ctx).max(axis=1) > 200.0).mean()) for g in (0.0, 1.0))
        assert fat > 1.2 * thin > 0.0
        monkeypatch.undo()
        monkeypatch.setenv("LEDMAP_T0", str(T0))

    # No layers: colour changes about as much between LEDs side by side as between LEDs one above the other.
    tree = cKDTree(xyz)
    pitch = float(np.median(tree.query(xyz, k=2)[0][:, 1]))
    pairs = tree.query_pairs(12 * pitch, output_type="ndarray")
    d = xyz[pairs[:, 0]] - xyz[pairs[:, 1]]
    dist = np.linalg.norm(d, axis=1)
    steep = np.abs(d[:, 1]) / dist
    up, flat = pairs[(dist > 4 * pitch) & (steep > 0.85)], pairs[(dist > 4 * pitch) & (steep < 0.25)]
    ratio = []
    for ts in np.arange(600.0, 1500.0, 37.0):
        rgb = fn(xyz, float(ts), params, ctx)
        ratio.append(np.abs(rgb[up[:, 0]] - rgb[up[:, 1]]).mean() / np.abs(rgb[flat[:, 0]] - rgb[flat[:, 1]]).mean())
    assert float(np.mean(ratio)) < 1.3


def test_look_dither_timelessness_and_latency():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit, no value rests in the dither band, and motion is smooth.
    for ts in (0.0, 20.0, 45.0, 82.0, 200.0, 333.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine that runs the suite is often heavily loaded, and load only ever adds time. So judge the
    # fastest quarter of the frames: that is the cost of the mode itself.
    times = []
    for k in range(200):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(times, 25)) < 4.0


def test_clock_days_apart_restarts_and_no_context(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    times = (20.0, 140.0, 260.0)
    first = [fn(xyz, ts, params, ctx) for ts in times]
    # Studio clears effect state when a controller drops or returns. The picture must not change then.
    assert np.array_equal(fn(xyz, 20.0, params, _ctx(_engine())), first[0])
    # With no context there is no wire order and no scan data. The mode still shows the whole picture.
    bare = fn(xyz, 20.0, params, None)
    assert float(bare.max(axis=1).min()) >= 6.0 and float((bare.max(axis=1) > 200.0).mean()) > 0.05

    # Two evenings on the same map: pinned clocks days apart give different pictures at every moment.
    for days in (1, 3):
        monkeypatch.setenv("LEDMAP_T0", str(T0 + days * DAY))
        for ts, a in zip(times, first):
            assert float(np.abs(fn(xyz, ts, params, ctx) - a).mean()) > 12.0

    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    live = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), live, atol=10.0)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
