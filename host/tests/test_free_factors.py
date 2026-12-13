"""Tests for the One Free Factor 3D shader."""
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

EFFECT_ID = "custom:free_factors"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
DAY = 86400.0
SLOT = 10.0 * ((1.0 + 5.0**0.5) / 2.0) ** 2  # seconds between regroupings (26.2): the main event shows inside any 30 s


@pytest.fixture(autouse=True)
def _pinned_clock_and_no_scene_file(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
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


def _ctx(engine: EffectEngine, scene_name: str = "generic") -> EffectContext:
    tpl = engine._ctx_template
    return EffectContext(
        scene_name=scene_name, xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "One Free Factor"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "knots", "halo"}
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
        for ts in (12.0, 130.0, 377.0):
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
    for ts in (30.0, 130.0):
        base = fn(pts, ts, params, ctx)
        assert np.allclose(fn(pts[perm].copy(), ts, params, ctx), base[perm], atol=0.5)

    # A different venue with the same LED count must not reuse the cached tables.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert not np.allclose(fn(moved, 30.0, params, ctx)[100:900], fn(pts, 30.0, params, ctx)[100:900], atol=10.0)


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    times = np.arange(5.0, 600.0, 17.0)

    # Every LED stays lit, with limbs at full drive, no dither-band values, and smooth motion at the fleet rate.
    for ts in times:
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        low_dither_pct = 100.0 * float(((rgb > 0.0) & (rgb < 8.0)).any(axis=1).mean())
        assert low_dither_pct < KPI_GATES["low_dither_pct_lt"]
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003

    # The venue's mean brightness stays in a narrow band while forks arrive and leave.
    means = [float(fn(xyz, ts, params, ctx).mean()) for ts in np.arange(0.0, 120.0, 0.5)]
    assert min(means) > 0.6 * max(means)

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # Best of several runs, because a loaded machine stretches any single run.
    best = np.inf
    for _ in range(5):
        bench_ms = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best = min(best, float(np.median(bench_ms)))
    assert best < 4.0

    # The fork knots and the glow round the limbs follow their sliders.
    for key in ("knots", "halo"):
        assert not np.allclose(fn(xyz, 40.0, {**params, key: 0.0}, ctx), fn(xyz, 40.0, {**params, key: 1.0}, ctx), atol=4.0)


def test_a_regrouping_repaints_the_tree_while_its_shape_holds():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    ranks, flow = fn.__globals__["_rank"], fn.__globals__["_flow"]

    seen = set()
    for slot in range(3, 40):
        seen.add(ranks(slot))
        mid = slot * SLOT + 4.0  # the middle of the regrouping
        # The journey slows there but never rests, and moves at full speed between regroupings.
        slow, full = flow(mid + 1.0)[2] - flow(mid - 1.0)[2], flow(mid + 14.0)[2] - flow(mid + 12.0)[2]
        assert 0.35 * full < slow < 0.65 * full
        assert not np.allclose(fn(xyz, mid - 1.0, params, ctx), fn(xyz, mid + 1.0, params, ctx), atol=10.0)  # and the colours turn
    assert seen == {2, 3, 5}  # the same tree is read with 2, 3 and 5 generators
    # The journey never runs backwards, in or out of a regrouping.
    passed = [flow(ts)[2] for ts in np.arange(0.0, 3.0 * SLOT, 0.05)]
    assert np.all(np.diff(passed) > 0.0)


def test_two_evenings_differ_and_restarts_do_not_replay(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    def evening(t0: float) -> np.ndarray:
        monkeypatch.setenv("LEDMAP_T0", str(t0))
        return np.stack([fn(xyz, ts, params, ctx) for ts in (20.0, 140.0, 260.0)])

    first = evening(1.797e9)
    assert np.array_equal(first, evening(1.797e9))  # a pinned clock replays exactly
    for days in (1.0, 3.0, 11.0):
        other = evening(1.797e9 + days * DAY)
        assert not np.allclose(other, first, atol=10.0)
        # Not the same picture shifted in phase: the colour of each LED differs. The venue mean cannot show this,
        # because evenly spaced generator hues average to much the same colour in every painting.
        assert float(np.corrcoef(first.ravel(), other.ravel())[0, 1]) < 0.8

    # Unpinned, the clock is wall time. Studio clears effect state when a controller drops or returns, and the
    # picture must not jump or rebuild then. A restart of the engine clock must not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    live = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), live)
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
