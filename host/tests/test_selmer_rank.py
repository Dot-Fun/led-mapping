"""Tests for the Rank and Phantom 3D shader (file slug selmer_rank)."""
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

EFFECT_ID = "custom:selmer_rank"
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
                x, y, z = 3.0 + 0.5 * np.cos(ang), -0.42, 0.35 * np.sin(ang)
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


def _gold(rgb: np.ndarray) -> np.ndarray:
    return (rgb[:, 0] > 200.0) & (rgb[:, 1] > 90.0) & (rgb[:, 2] < 60.0)


def _curves(g: dict, one: bool, ghosts: bool) -> int:
    """The first epoch from the pinned clock whose curve has this corank, with or without phantoms."""
    return next(k for k in range(1, 400) if g["_curve"](k)["one"] == one and bool(g["_curve"](k)["ghosts"]) == ghosts)


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Rank and Phantom"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "wander", "glow"}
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
        for ts in (12.0, 95.0, 400.0):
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
    shuffled = EffectContext(
        xyz=pts[perm].copy(), controller_names=[ctx.controller_names[i] for i in perm], led_indices=np.asarray(ctx.led_indices)[perm]
    )
    for ts in (30.0, 130.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached geometry.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, 30.0, params, ctx)
    fn.__globals__["_LIVE"].clear()
    assert np.allclose(cached, fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)
    # With no scan data and no controller names there is no fixture to speak. The bodies still show on every LED.
    assert fn.__globals__["_EXTRAS"].scene_extras(ctx)["real"] is False
    bare = fn(pts, 30.0, params, None)
    assert float(bare.max(axis=1).min()) >= 6.0 and float(np.percentile(bare.max(axis=1), 97)) >= 150.0


def test_the_verdict_locks_the_ring_and_tells_phantoms_apart():
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    fn(xyz, 0.0, params, ctx)
    geo = g["_LIVE"]["geo"]
    assert [len(p["idx"]) for p in geo["places"]] == [300]  # the ground loop is the one fixture set apart

    for one in (True, False):
        k = _curves(g, one, True)
        verdict = g["_curve"](k)["verdict"]
        before = g["_cast"](geo, k, verdict - 20.0, 1.0)
        after = g["_cast"](geo, k, verdict + 60.0, 1.0)
        # Before the verdict no pearl is gold, and the mode draws points and phantoms alike.
        assert np.all(before[4] == 0.0) and np.all(before[5] == 0.0) and np.ptp(before[2]) < 1e-6
        # The ring's thread shows only once its points have locked onto it.
        assert before[8][1] == 0.0 and after[8][1] > 0.9
        assert _gold(fn(xyz, verdict - 20.0, params, ctx)).sum() == 0
        # After it the phantoms are pale and smaller, and gold shows on the points.
        pale = after[5] > 0.5
        assert pale.sum() == 4 and after[2][pale].max() < after[2][~pale].max()
        assert _gold(fn(xyz, verdict + 60.0, params, ctx)).sum() > 10
        turn = np.sort(np.mod(after[0][~pale] - after[1][~pale], 1.0))  # every point of the ring has the same tilt
        assert np.ptp(turn) < 1e-6 or np.ptp(np.mod(turn + 0.5, 1.0)) < 1e-6
        along = np.sort(np.mod(after[0][~pale], 1.0))
        gaps = np.diff(np.concatenate([along, along[:1] + 1.0]))
        if one:
            # Multiples of one point: any two lie a whole number of golden angles apart. Older ones are smaller.
            step = np.mod(after[0][~pale] - after[0][~pale][0], 1.0)
            assert np.all(np.min(np.abs(step[:, None] - np.mod(np.arange(-8, 9) / g["_PHI"], 1.0)[None, :]), axis=1) < 1e-6)
            assert after[2][~pale].min() < 0.9 * after[2][~pale].max()
        else:
            # A crown of torsion points closes the ring evenly.
            assert len(along) == g["_curve"](k)["ring"] and np.ptp(gaps) < 1e-6


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    k = _curves(g, True, True)
    verdict = g["_curve"](k)["verdict"]
    start = k * g["_EPOCH_S"]

    # Every LED stays lit (the night never goes dark), with bright bodies and no dither-band values, through the
    # change of curve, the runner on the fixture, the verdict, the lock and the births.
    for ts in (20.0, start - 4.0, start + 3.0, verdict - 6.0, verdict + 0.5, verdict + 6.0, verdict + 12.0, verdict + 40.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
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

    # Wander moves the loose pearls and does nothing once they are locked. Glow sets the level of the ground.
    still = {**params, "wander": 0.0}
    assert not np.allclose(fn(xyz, verdict - 20.0, still, ctx), fn(xyz, verdict - 20.0, params, ctx), atol=10.0)
    assert np.array_equal(fn(xyz, verdict + 60.0, still, ctx), fn(xyz, verdict + 60.0, params, ctx))
    low, high = (np.median(fn(xyz, 20.0, {**params, "glow": v}, ctx).max(axis=1)) for v in (0.2, 1.0))
    assert 6.0 <= low < 0.5 * high


def test_two_evenings_differ_and_a_restart_does_not_replay(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Two pinned clocks days apart: other curves, so other bodies in other places, not the same ones at a new phase.
    frames, curves = [], []
    for day in (0, 3, 11):
        monkeypatch.setenv("LEDMAP_T0", str(1.8e9 + day * DAY))
        frames.append(fn(xyz, 40.0, params, ctx))
        c = g["_curve"](math.floor((1.8e9 + day * DAY + 40.0) / g["_EPOCH_S"]))
        curves.append((c["verdict"] % g["_EPOCH_S"], c["place"], tuple(c["period"])))
    assert len(set(curves)) == 3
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
