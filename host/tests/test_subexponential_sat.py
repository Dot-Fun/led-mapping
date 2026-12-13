"""Tests for the Without Searching 3D shader (custom:subexponential_sat)."""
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

EFFECT_ID = "custom:subexponential_sat"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
EPOCH = 13.0
PACE = 21.0 / EPOCH  # beats of the mode's epoch clock per second
# With the clock pinned to 0, puzzle 1 runs from epoch 2 to 4: epoch 2 opens it, epoch 3 is an evaluation point
# and epoch 4 is its answer. Puzzle 2 runs from epoch 5 to 6.
T_WORK = 3 * EPOCH + 19.0 / PACE  # every room has settled and trades sparks
T_ANSWER = 4 * EPOCH + 12.0 / PACE
N_LEDS = 2300


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # the synthetic venue has no project file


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
    jitter = np.random.default_rng(7).normal(0.0, 0.004, size=(N_LEDS, 3))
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
    engine.set_scene(ctrls, table, map3d, scene_name="sat-plain", simulation_mode=True)
    return engine


def _ctx(engine: EffectEngine, order: np.ndarray | None = None) -> EffectContext:
    """The engine's context, or the same venue with its LEDs listed in another order."""
    tpl = engine._ctx_template
    order = np.arange(len(tpl.xyz)) if order is None else order
    return EffectContext(
        scene_name="sat-plain", xyz=np.asarray(tpl.xyz)[order].copy(), controller_ids=[tpl.controller_ids[i] for i in order],
        controller_names=[tpl.controller_names[i] for i in order], led_indices=np.asarray(tpl.led_indices)[order],
        global_ids=np.asarray(tpl.global_ids)[order], bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _accent(fn, rgb: np.ndarray, epoch: int) -> np.ndarray:
    """LEDs showing the accent of an epoch, the true complement of its puzzle's arc, near full drive.

    Every room hue lies 111 degrees or more from it. Call it right after a frame of that epoch.
    """
    g = fn.__globals__
    hue = g["_LIVE"]["venue"]["designs"][epoch]["accent"]
    ref = g["_PURE"][int(hue % 360.0 * 8.0)]
    unit = rgb / np.maximum(np.linalg.norm(rgb, axis=1, keepdims=True), 1e-6)
    return (rgb.max(axis=1) > 150.0) & (unit @ (ref / np.linalg.norm(ref)) > 0.95)


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Without Searching"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "sparks", "crawler"}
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
        for ts in (12.0, T_WORK, T_ANSWER, 4 * EPOCH + 1.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_and_wiring_not_led_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    perm = np.random.default_rng(3).permutation(N_LEDS)
    shuffled = _ctx(engine, perm)
    for ts in (T_WORK, T_ANSWER, 5 * EPOCH + 4.0):
        base = fn(ctx.xyz, ts, params, ctx)
        # The same LEDs on the same wires, listed in another order, get the same light.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached venue.
    moved = np.array(ctx.xyz, copy=True)
    moved[100:900, 1] = moved[100:900, 1][::-1]
    fresh = _ctx(engine)
    assert not np.allclose(fn(moved, T_WORK, params, ctx), fn(fresh.xyz, T_WORK, params, fresh), atol=4.0)
    # With no wiring known the LED order is the wire, and the picture is still complete.
    bare = fn(fresh.xyz, T_WORK, params, None)
    assert bare.shape == (N_LEDS, 3) and float(bare.max(axis=1).min()) >= 6.0


def test_look_dither_timelessness_and_latency():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit in every phase, no channel rests in the dither band, and frames follow smoothly.
    means = []
    for ts in (3.0, 12.0, T_WORK, 2 * EPOCH + 5.0, 3 * EPOCH + 4.0, T_ANSWER, 4 * EPOCH + 2.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003
        means.append(float(rgb.mean()))
    assert min(means) > 0.6 * max(means)  # every palette and every phase puts about the same light on the venue

    # Months of uptime: finite, smooth, and not a repeat of the first minutes.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, T_WORK, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine that runs the suite is often loaded, so the best frame of many is the measure.
    best_ms = float("inf")
    for k in range(200):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
    assert best_ms < 4.0


def test_the_proof_is_in_the_light():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    quiet = {**params, "crawler": 0.0, "sparks": 0.0}
    g = fn.__globals__

    # Small is fast: part of the way through the largest room's work its swells still run the wires, and
    # the smallest room has come to rest.
    fn(xyz, T_WORK, quiet, ctx)
    venue = g["_LIVE"]["venue"]
    room, work = venue["static"]["room"], venue["designs"][3]["work"]
    sizes = np.bincount(room, minlength=8)
    small, large = int(np.argmin(np.where(sizes > 0, sizes, N_LEDS))), int(np.argmax(sizes))
    assert sizes[large] > 1.5 * sizes[small] and work[large] > 3.0 * work[small]
    ts = 3 * EPOCH + (8.0 + 0.4 * float(work[large])) / PACE
    moving = np.abs(fn(xyz, ts + DT, quiet, ctx) - fn(xyz, ts, quiet, ctx)).max(axis=1) > 1.0
    assert float(moving[room == small].mean()) < 0.02 and float(moving[room == large].mean()) > 0.08

    # The old way: one cold light walks the wire in wiring order and leaves a thinning trail behind it.
    lit = np.flatnonzero(np.abs(fn(xyz, T_WORK, params, ctx) - fn(xyz, T_WORK, {**params, "crawler": 0.0}, ctx)).max(axis=1) > 20.0)
    place = np.argsort(venue["order"])  # each LED's place along the wire
    behind = (int(T_WORK * g["_CRAWL_V"]) + 2 - place[lit]) % N_LEDS  # the head fades in over the two LEDs ahead of it
    assert 40 <= len(lit) <= 200 and int(behind.max()) < 462
    assert int((behind < 150).sum()) > int((behind >= 150).sum())

    # The few shared measurements: the accent on a few wires near walls, and the slider removes it. The
    # accent is the complement of the puzzle's arc, not a fixed gold.
    lone = {**params, "crawler": 0.0}
    sparks = _accent(fn, fn(xyz, T_WORK, lone, ctx), 3)
    assert 3 <= int(sparks.sum()) < 0.1 * N_LEDS
    assert float(venue["static"]["inside"][sparks].mean()) < float(venue["static"]["inside"].mean())
    assert not _accent(fn, fn(xyz, T_WORK, {**lone, "sparks": 0.0}, ctx), 3).any()
    # The next puzzle (from epoch 5) turns its arc by the golden angle, and its accent with it.
    first_accent = venue["designs"][3]["accent"]
    assert _accent(fn, fn(xyz, 5 * EPOCH + 19.0 / PACE, lone, ctx), 5).any()
    turn = (g["_LIVE"]["venue"]["designs"][5]["accent"] - first_accent) % 360.0
    assert min(abs(turn - 137.5), abs(turn - 222.5)) < 0.5

    # The answer: the accent on every wire at once, over rooms that have not all turned to the shared hue yet.
    for beat in (8.0, 12.0, 16.0, 20.5):
        rgb = fn(xyz, 4 * EPOCH + beat / PACE, lone, ctx)
        assert float(_accent(fn, rgb, 4).mean()) > 0.04
    for seg in (slice(0, 1000), slice(1000, 2000), slice(2000, N_LEDS)):
        assert _accent(fn, fn(xyz, T_ANSWER, lone, ctx), 4)[seg].any()
    under = fn(xyz, T_ANSWER, quiet, ctx)
    under = under / under.sum(axis=1, keepdims=True)
    assert float(np.abs(under - np.median(under, axis=0)).sum(axis=1).max()) > 0.5  # more than one hue under the gold


def test_two_evenings_differ_and_a_restart_does_not_replay(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    xyz = ctx.xyz

    def evening(t0: float) -> list[np.ndarray]:
        monkeypatch.setenv("LEDMAP_T0", str(t0))
        return [fn(xyz, ts, params, ctx) for ts in (30.0, 200.0, 900.0)]

    first, replay, later = evening(1.797e9), evening(1.797e9), evening(1.797e9 + 3 * 86400.0 + 1234.5)
    for a, b, c in zip(first, replay, later):
        assert np.array_equal(a, b)  # a pinned clock replays exactly
        assert float(np.abs(a - c).mean()) > 20.0  # three days on, other rooms in other hues

    # Unpinned, the clock is wall time. Studio clears effect state when a controller drops or returns:
    # the picture must run on, and a restart of the engine clock must not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    live = fn(xyz, 90.0, params, ctx)
    again = _ctx(_engine())
    assert np.array_equal(fn(again.xyz, 90.0, params, again), live)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), live, atol=10.0)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (N_LEDS, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
