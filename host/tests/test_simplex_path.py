"""Tests for the Slack or Tight 3D shader (custom:simplex_path)."""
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

EFFECT_ID = "custom:simplex_path"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
CYCLE = 89.0 / ((1.0 + 5.0**0.5) / 2.0)  # one problem lasts 55 s. With the clock pinned to 0, problem k starts at k * CYCLE.
T_EARLY, T_LATE, T_BALL = 2 * CYCLE + 10.0, 2 * CYCLE + 40.0, 2 * CYCLE + 47.5  # the thread is short, long, and the answer is open


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands plus one ground loop set apart (2,300 LEDs).

    Each wire runs up one strand and down the next. A small fixed jitter breaks the lattice symmetry, as a real
    map does, so no two LEDs tie.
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


def _ctx(engine: EffectEngine, **changes) -> EffectContext:
    tpl = engine._ctx_template
    fields = dict(
        scene_name="generic", xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )  # fmt: skip
    return EffectContext(**{**fields, **changes})


def _white_gold(rgb: np.ndarray) -> int:
    return int(((rgb[:, 0] > 200.0) & (rgb[:, 1] > 150.0) & (rgb[:, 2] > 80.0)).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Slack or Tight"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "thread", "restless"}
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
        for ts in (12.0, T_EARLY, T_BALL, CYCLE - 0.01):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            # A context with no scene name gets neutral scene extras, and the mode must still be complete.
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_the_wiring_and_caches_stay_apart():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    base = fn(pts, T_LATE, params, ctx)

    # The same LEDs listed in another order, with their wiring, get the same light.
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(engine, xyz=pts[perm].copy(), controller_ids=[ctx.controller_ids[i] for i in perm], led_indices=np.asarray(ctx.led_indices)[perm])
    assert np.allclose(fn(shuffled.xyz, T_LATE, params, shuffled), base[perm], atol=0.5)

    # The same positions wired another way are another network, so the cached one must not be reused.
    rewired = _ctx(engine, led_indices=np.asarray(ctx.led_indices)[::-1].copy())
    assert not np.allclose(fn(pts, T_LATE, params, rewired), base, atol=4.0)
    regrouped = _ctx(engine, controller_ids=["c-left" if i % 2 else "c-right" for i in range(len(pts))])
    assert not np.allclose(fn(pts, T_LATE, params, regrouped), base, atol=4.0)

    # A different venue with the same LED count and bounds gets its own network too.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    again = fn(moved, T_LATE, params, _ctx(engine, xyz=moved))
    assert np.allclose(again, fn(moved, T_LATE, params, _ctx(_engine(), xyz=moved)), atol=1e-3)
    assert np.allclose(fn(pts, T_LATE, params, ctx), base, atol=1e-3)


def test_the_walk_grows_and_the_count_of_questions_never_changes():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    no_thread = {**params, "thread": 0.0}

    def thread_leds(ts: float) -> int:
        return int((np.abs(fn(xyz, ts, params, ctx) - fn(xyz, ts, no_thread, ctx)).max(axis=1) > 8.0).sum())

    # The thread stays lit along its whole length, so it covers more LEDs the longer it has walked.
    early, late = thread_leds(T_EARLY), thread_leds(T_LATE)
    assert 60 < early < late and late > 2.5 * early

    # Every problem asks each part exactly once and finds exactly three tight parts, however long its walk is.
    internals = fn.__globals__
    topo = internals["_venue"](xyz, ctx)
    walks = set()
    for k in range(40, 60):
        prob = internals["_problem"](topo, k)
        assert sorted(prob["slot"]) == list(range(topo["parts"])) and int(prob["tight"].sum()) == 3
        # The walk never arrives before the answer: its route is longer than the thread can cover.
        assert float(prob["route"][1][-1]) > internals["_WALK_RATE"] * internals["_ASK_S"]
        walks.add(round(float(prob["route"][1][-1])))
        # The count resets inside the problem: slack wire forgets after the last answer, tight wire after that.
        forget, g = prob["forget"], internals
        assert g["_ASK_S"] < forget[~prob["tight"]].max() < forget[prob["tight"]].min()
        assert forget.max() + g["_FRONT_AT"] + g["_FRONT_RUN"] + g["_TURN_S"] < g["_CYCLE_S"]
    assert topo["parts"] == 13 and len(walks) > 1

    # The answer opens as a ball of white gold after the last question. Nothing like it is there before.
    assert _white_gold(fn(xyz, T_BALL, no_thread, ctx)) > 40
    assert _white_gold(fn(xyz, T_LATE, no_thread, ctx)) == 0
    quiet = fn(xyz, T_LATE, {**params, "restless": 0.0}, ctx)
    assert not np.allclose(quiet, fn(xyz, T_LATE, params, ctx), atol=4.0)


def test_look_dither_timelessness_and_latency(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit through a whole problem and across its end, with no dither-band values and no jumps.
    for ts in (20.0, T_EARLY, T_LATE, T_BALL, 3 * CYCLE - 2.0, 3 * CYCLE - DT / 2, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003

    # Months of uptime: finite, smooth, and not a repeat of the first minutes.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine may be busy, so take the best of several runs.
    best = np.inf
    for run in range(5):
        bench_ms = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + 61.0 * run + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best = min(best, float(np.median(bench_ms)))
    assert best < 4.0

    # Two evenings days apart, at the same moment of a problem, show different problems.
    monkeypatch.setenv("LEDMAP_T0", str(1_797_000_000 // CYCLE * CYCLE))
    one = fn(xyz, T_LATE, params, ctx)
    monkeypatch.setenv("LEDMAP_T0", str((1_797_000_000 + 3 * 86400) // CYCLE * CYCLE))
    assert not np.allclose(fn(xyz, T_LATE, params, ctx), one, atol=10.0)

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
