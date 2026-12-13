"""Tests for the Whirlpool Engine 3D shader (custom:navier_turing)."""
from __future__ import annotations

import dataclasses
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

EFFECT_ID = "custom:navier_turing"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
# With the clock pinned to 0 the first slot holds seventeen computations. These moments are read from its timeline.
T_CLEAN = 223.5  # the seventh computation has just started: clean cells, the drop at its first home
T_RUN = 236.0  # the second of its three eddies is turning
T_HELD = 247.5  # all three have turned, and the pool rests before the un-stir
T_HALT = 349.8  # a machine halted at 343.5 s: the drop is in the detector, which is gold until the un-stir
T_UNSTIR = 352.5  # the halting eddy is turning back


@pytest.fixture(autouse=True)
def _pinned_clock_and_no_scene_file(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # the synthetic venue has no project file: neutral extras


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
                x, y, z = 2.2 + 0.3 * np.cos(ang), -0.42, 0.3 * np.sin(ang)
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
    """Gold and the amber of the wake: red over green over blue. No ink of the pool has that order."""
    return (rgb[:, 0] > 40.0) & (rgb[:, 0] > 1.15 * rgb[:, 1]) & (rgb[:, 1] > 2.0 * rgb[:, 2])


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Whirlpool Engine"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "drop", "beat", "detector"}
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
        for ts in (12.0, T_RUN, T_HALT, T_UNSTIR):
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
    ids = np.asarray(ctx.controller_ids)
    perm = np.random.default_rng(3).permutation(len(pts))
    for ts in (T_RUN, T_HALT):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        shuffled = dataclasses.replace(ctx, xyz=pts[perm].copy(), controller_ids=list(ids[perm]))
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached topology.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert np.allclose(fn(moved, T_RUN, params, ctx), fn(moved.copy(), T_RUN, params, _ctx(_engine())), atol=1e-3)
    assert not np.allclose(fn(moved, T_RUN, params, ctx), fn(pts, T_RUN, params, ctx), atol=4.0)
    # The same points wired to other controllers are another venue too: the detector is chosen by fixture.
    halted = fn(pts, T_HALT, {**params, "drop": 0.0}, ctx)
    assert set(ids[_gold(halted)]) == {"c-loop"}
    rewired = dataclasses.replace(ctx, controller_ids=list(np.where(pts[:, 0] < -0.4, "c-loop", "c-other")))
    assert np.any(_gold(fn(pts, T_HALT, {**params, "drop": 0.0}, rewired)) & (ids != "c-loop"))
    assert np.array_equal(fn(pts, T_HALT, {**params, "drop": 0.0}, ctx), halted)


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    ids = np.asarray(ctx.controller_ids)
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit, with bright crests, no dither-band values and smooth frame steps.
    for ts in (20.0, 70.0, T_CLEAN, 150.0, T_RUN, T_HELD, 205.0, 420.0, 575.0, T_HALT, T_UNSTIR, 605.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Months of uptime: finite, smooth, and not a repeat of the first minutes.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine loads on the server under other work, so take the best of several runs.
    best_ms = []
    for run in range(5):
        bench = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 150.0 + 9.0 * run + k * DT, params, ctx)
            bench.append((time.perf_counter() - t0) * 1000.0)
        best_ms.append(float(np.median(bench)))
    assert min(best_ms) < 4.0

    # Gold is the drop and the detector after a halt, and nothing else. The sliders remove each part.
    no_drop = {**params, "drop": 0.0}
    for ts in (T_CLEAN, T_RUN, T_HELD):
        assert int(_gold(fn(xyz, ts, params, ctx)).sum()) >= 8  # the drop is found at once
        assert int(_gold(fn(xyz, ts, no_drop, ctx)).sum()) == 0
    gold = _gold(fn(xyz, T_HALT, no_drop, ctx))
    assert int(gold.sum()) > 200 and set(ids[gold]) == {"c-loop"}  # the fixture set apart fills, and no other
    assert int(_gold(fn(xyz, T_HALT, {**no_drop, "detector": 0.0}, ctx)).sum()) == 0
    assert not np.allclose(fn(xyz, T_RUN, {**params, "beat": 0.0}, ctx), fn(xyz, T_RUN, {**params, "beat": 1.0}, ctx), atol=4.0)

    # The eddies carry the drop from home to home, and the un-stir takes it back to where it started.
    comp = fn.__globals__["_core"](0)[6]
    pts = np.asarray(xyz, dtype=np.float64)
    at_start, held, at_end = (pts[_gold(fn(xyz, ts, params, ctx))].mean(axis=0) for ts in (comp["start"] + 1.0, T_HELD, comp["end"] - 0.3))
    assert float(np.linalg.norm(held - at_start)) > 0.3
    assert float(np.linalg.norm(at_end - at_start)) < 0.02


def test_two_evenings_differ_and_one_pinned_clock_repeats(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    frames = []
    for t0 in ("1797000000", "1797000000", "1797259200", "1797864000"):  # the same evening twice, then 3 and 10 days on
        monkeypatch.setenv("LEDMAP_T0", t0)
        frames.append(np.concatenate([fn(xyz, ts, params, ctx) for ts in (30.0, 300.0)]))
    assert np.array_equal(frames[0], frames[1])
    for a, b in ((0, 2), (0, 3), (2, 3)):
        assert float(np.abs(frames[a] - frames[b]).mean()) > 12.0
    # Different machines run on different evenings: the timelines differ, not only their phase.
    core, slot_s = fn.__globals__["_core"], fn.__globals__["_SLOT_S"]
    slots = [core(int(float(t0) // slot_s)) for t0 in ("1797000000", "1797259200", "1797864000")]
    assert len({tuple(tuple(e[:5]) for comp in comps for e in comp["eddies"]) for comps in slots}) == 3
    # Some machines halt and some never do.
    assert {comp["halted"] for comps in slots for comp in comps} == {True, False}

    # Studio clears effect state when a controller drops or returns. The picture must not jump then.
    monkeypatch.setenv("LEDMAP_T0", "0")
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), fn(xyz, 90.0, params, ctx))


def test_renders_complete_with_neutral_extras_and_no_controllers():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = np.asarray(ctx.xyz, dtype=np.float32)
    params = {**meta["defaults"], "_float32": True, "drop": 0.0}
    extras_mod = sys.modules["ledmap_scene_extras"]
    assert extras_mod.scene_extras(ctx)["real"] is False  # no project file: the helper gives neutral values

    # With no controller list the detector is the far end of the venue's long axis, and the mode is complete.
    for ts in (T_RUN, T_HALT):
        rgb = fn(xyz, ts, params, None)
        assert float(rgb.max(axis=1).min()) >= 6.0
    gold = _gold(fn(xyz, T_HALT, params, None))
    assert int(gold.sum()) > 20
    side = xyz[gold, 0] - float(np.median(xyz[:, 0]))
    assert float(np.abs(side).min()) > 0.2 * float(np.ptp(xyz[:, 0])) and len(set(np.sign(side))) == 1


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
