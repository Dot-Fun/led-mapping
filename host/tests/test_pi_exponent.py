"""Tests for the Approach 3D shader (file slug pi_exponent)."""
from __future__ import annotations

import math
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

EFFECT_ID = "custom:pi_exponent"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
DAY = 86_400.0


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


def _ctx(engine: EffectEngine) -> EffectContext:
    tpl = engine._ctx_template
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _flood(rgb: np.ndarray) -> np.ndarray:
    """LEDs in the flood colour, hot coral-pink, or in its pale heart. A star or a tick is whiter than this."""
    return (rgb[:, 0] > 200.0) & (rgb[:, 1] > 0.15 * rgb[:, 0]) & (rgb[:, 1] < 0.9 * rgb[:, 0]) & (rgb[:, 2] < 0.9 * rgb[:, 0]) & (rgb[:, 2] < 2.0 * rgb[:, 1])


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Approach"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "flood", "ticks", "stars"}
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
        for ts in (12.0, 130.0, 384.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_the_wires_not_array_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = EffectContext(
        xyz=pts[perm].copy(), controller_ids=[ctx.controller_ids[i] for i in perm],
        led_indices=np.asarray(ctx.led_indices)[perm], bus_lengths=ctx.bus_lengths,
    )
    for ts in (30.0, 130.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another array order get the same light, and the cache rebuilds for them.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached geometry.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, 30.0, params, ctx)
    fn.__globals__["_GEO"].clear()
    assert np.allclose(cached, fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)
    # With no scan data and no wiring the wires follow array order. The resting wire is still lit, not near black.
    assert fn.__globals__["_EXTRAS"].scene_extras(ctx)["real"] is False
    bare = fn(pts, 30.0, params, None)
    assert float(bare.max(axis=1).min()) >= 6.0 and float((bare.max(axis=1) < 25.5).mean()) <= 0.1


def test_the_fractions_are_those_of_pi_and_every_flood_ends():
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    # pi = [3; 7, 15, 1, 292, ...] with convergents 3/1, 22/7, 333/106, 355/113.
    levels = g["_convergents"]()
    assert [lv[2] for lv in levels[:4]] == [7, 15, 1, 292]
    assert [round(math.exp(lv[0])) for lv in levels[:4]] == [1, 7, 106, 113]
    per_side, conv = g["_approximants"]()
    assert conv["depth"][3] == pytest.approx(-math.log(abs(math.pi - 355.0 / 113.0)), abs=1e-6) and conv["side"][3] == 1
    for side in per_side:  # no fraction lands on pi, and each wing meets them in order of depth
        assert np.all(side["close"] > 0.0) and np.all(np.diff(side["depth"]) > 0.0)

    # The star glows hot while a great fraction seems to sit on pi. However long the zoom runs, it turns back.
    tex = g["_TEX"]
    held = tex["warmth"].reshape(-1, tex["n_w"] + 2)[-1, : tex["n_w"]] > g["_STAR_AT"]
    edges = np.flatnonzero(np.diff(np.concatenate([[0], held.astype(np.int8), [0]])))
    holds = (edges[1::2] - edges[::2]) / g["_RES_W"]  # nepers of zoom for which each flood holds its star
    assert len(holds) > 20 and 0.02 < held.mean() < 0.35
    assert float(holds.max()) < 2.0 * math.log(max(lv[2] for lv in levels)) + 4.0

    # Each piece of wire has one star, a still white point that every moment leaves at full drive.
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    frames = [fn(ctx.xyz, ts, params, ctx) for ts in (0.0, 47.0, 300.0)]
    geo = g["_GEO"]["geo"]
    stars = np.flatnonzero(geo["ln_u"] == math.log(g["_STAR_GAP"]))
    assert len(stars) == int(geo["piece"].max()) + 1 >= 15  # 2,300 LEDs in pieces of 89 and 144
    for rgb in frames:
        assert np.allclose(rgb[stars, 0], geo["gain255"][stars, 0], atol=0.5)
        assert np.all(rgb[stars].min(axis=1) >= 0.35 * geo["gain255"][stars, 0])


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # The resting wire stays above a tenth of drive, the stars reach full drive, no dither-band values, no jumps.
    for ts in (20.0, 70.0, 122.0, 200.0, 384.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float((rgb.max(axis=1) < 25.5).mean()) <= 0.1 and float(rgb.max()) >= 200.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003

    # Years of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # Other work on the machine can stall any one frame, so take the best of several runs.
    best = np.inf
    for _ in range(6):
        bench_ms = []
        for j in range(30):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + j * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best = min(best, float(np.median(bench_ms)))
    assert best < 4.0

    # Coral-pink floods some wires in the first ten minutes, and the slider takes all of it away.
    still = {**params, "ticks": 0.0, "stars": 0.0}
    times = np.arange(0.0, 600.0, 15.0)
    peak = float(times[int(np.argmax([_flood(fn(xyz, ts, still, ctx)).sum() for ts in times]))])
    assert _flood(fn(xyz, peak, still, ctx)).sum() > 40
    assert _flood(fn(xyz, peak, {**still, "flood": 0.0}, ctx)).sum() == 0
    # Ticks and stars each change the picture, speed 0 stops the zoom, and every setting stays in range.
    for name in ("ticks", "stars"):
        assert not np.allclose(fn(xyz, 200.0, {**params, name: 0.0}, ctx), fn(xyz, 200.0, {**params, name: 1.0}, ctx), atol=4.0)
    assert np.array_equal(fn(xyz, 10.0, {**params, "speed": 0.0}, ctx), fn(xyz, 90.0, {**params, "speed": 0.0}, ctx))
    for name in meta["defaults"]:
        for value in (0.0, 0.5, 1.0, 1.5):
            rgb = fn(xyz, 200.0, {**params, name: value}, ctx)
            assert np.all(np.isfinite(rgb)) and float(rgb.min()) >= 0.0 and float(rgb.max()) <= 255.0


def test_two_evenings_differ_and_a_restart_does_not_replay(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Two pinned clocks days apart: other depths of pi on every wire, so other floods in other places.
    frames = []
    for day in (0, 3, 11):
        monkeypatch.setenv("LEDMAP_T0", str(1.8e9 + day * DAY))
        frames.append(fn(xyz, 40.0, params, ctx))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(frames[a], frames[b], atol=10.0)

    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    # Studio clears effect state when a controller drops or returns. The picture must not jump or rebuild then.
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
