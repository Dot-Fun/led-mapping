"""Tests for the Two Rhythms 3D shader (custom:limit_cycles)."""
from __future__ import annotations

import json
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

EFFECT_ID = "custom:limit_cycles"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1_797_000_000.0  # the pinned wall clock of engine time zero
DAY = 86_400.0
SPECS = [("c-left", "Curtain Left", 1000), ("c-right", "Curtain Right", 1000), ("c-loop", "Ground Loop", 300), ("c-tent", "Tent Loop", 200)]
LEDS = sum(total for _, _, total in SPECS)


@pytest.fixture(autouse=True)
def _pinned_clock_and_no_scene_file(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", str(T0))
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # the synthetic venue has no project file: neutral extras


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands, a long ground loop and a shorter tent loop (2,500 LEDs).

    Each curtain wire runs up one strand and down the next, 25 LEDs a strand, as a real strand forest does.
    A small fixed jitter breaks the lattice symmetry, as a real map does, so no two LEDs tie.
    """
    jitter = np.random.default_rng(7).normal(0.0, 0.004, size=(LEDS, 3))
    controllers, led_table, mapped = [], [], []
    gid = 0
    for ci, (cid, cname, total) in enumerate(SPECS):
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
                x, y, z = (0.0 if ci == 2 else 3.0) + (1.6 if ci == 2 else 0.5) * np.cos(ang), -0.42, (1.2 if ci == 2 else 0.5) * np.sin(ang)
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


def _ctx(engine: EffectEngine, keep: np.ndarray | None = None, scene_name: str = "generic") -> EffectContext:
    """The engine's context, or the same venue with only the LEDs `keep`, in that order."""
    tpl = engine._ctx_template
    keep = np.arange(len(tpl.xyz)) if keep is None else keep
    return EffectContext(
        scene_name=scene_name, xyz=np.ascontiguousarray(tpl.xyz[keep]), controller_ids=[tpl.controller_ids[i] for i in keep],
        controller_names=[tpl.controller_names[i] for i in keep], led_indices=tpl.led_indices[keep],
        global_ids=tpl.global_ids[keep], bus_lengths=tpl.bus_lengths, state={}, dt=DT,
    )


def _settled(fn, ts: float, wild: float) -> np.ndarray:
    """Amplitudes of the oscillators that have held still for 6 s at engine time ts (a gust holds a wire for 5 s)."""
    g = fn.__globals__
    now, before = (g["_amplitudes"](g["_LIVE"]["topo"], T0 + ts - back, wild, 1.0) for back in (0.0, 6.0))
    return now[np.abs(now - before) < 1e-9]


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Two Rhythms"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "wild", "gusts"}
    assert meta["defaults"]["speed"] == 1.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_empty_sparse_degenerate_and_any_led_count():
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
        for ts in (12.0, 300.0, 668.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))

    # A rescan drops LEDs anywhere on the wires: the mode takes whatever count it is given.
    engine = _engine()
    keep = np.sort(np.random.default_rng(5).choice(LEDS, size=LEDS - 131, replace=False))
    ctx = _ctx(engine, keep)
    out = fn(ctx.xyz, 300.0, {**meta["defaults"], "_float32": True}, ctx)
    assert out.shape == (LEDS - 131, 3) and np.all(np.isfinite(out)) and float(out.max(axis=1).min()) >= 6.0


def test_picture_follows_the_wires_not_the_array_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    perm = np.random.default_rng(3).permutation(LEDS)
    shuffled = _ctx(engine, perm)
    for ts in (30.0, 300.0):
        # The same LEDs handed over in another order get the same light: wire order comes from the controller data.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), fn(ctx.xyz, ts, params, ctx)[perm], atol=1e-3)
    fn(ctx.xyz, 30.0, params, ctx)
    topo = fn.__globals__["_LIVE"]["topo"]
    # Every strand of the curtains is one oscillator, cut within a few LEDs of its hairpin. The two loops are the circuits.
    sizes = np.bincount(topo["system"])
    assert topo["count"] == 80 and np.abs(sizes[:80] - 25).max() <= 3 and sizes[80:].tolist() == [300, 200]
    assert topo["fixed"].tolist() == [2.0, 1.0]
    # A whole-fixture gust stays on one fixture, and over time every fixture gets its own.
    fixtures, hit = topo["fixtures"], set()
    for n in range(40):
        kicked = np.flatnonzero(np.isfinite(fn.__globals__["_gust"](topo, 3, n, 1.0)[0]))
        owners = {k for k, f in enumerate(fixtures) if np.isin(kicked, f).any()}
        assert len(owners) == 1
        hit |= owners
    assert hit == set(range(len(fixtures))) and len(fixtures) == 2
    # A different venue with the same LED count must not reuse the cached wires.
    moved = _ctx(engine)
    moved.xyz[100:900, 1] = moved.xyz[100:900, 1][::-1]
    assert not np.allclose(fn(moved.xyz, 30.0, params, moved), fn(ctx.xyz, 30.0, params, ctx), atol=4.0)


def test_a_polynomial_law_keeps_two_rhythms_and_the_sine_law_keeps_more():
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    fn(ctx.xyz, 0.0, params, ctx)

    # The law itself: the quintic has cycles at amplitudes 1 and 2 only, and the sine share adds cycles in pairs.
    s, born = g["_S"], g["_BORN"]
    counts = []
    for dial in np.linspace(0.0, 1.0, 101):
        q = (g["_Q5"] + g["_share"](float(dial), born) * g["_QW"])[s > 0.5]
        q = q[np.abs(q) > 1e-9]  # a cycle that falls on a grid point is a change of sign across it
        counts.append(int((np.sign(q[1:]) != np.sign(q[:-1])).sum()))
    assert counts[0] == 2 and set(counts) == {2, 4, 6, 8} and counts == sorted(counts)
    assert np.allclose(g["_cycles"](np.zeros(1)), 2.0)

    # Under the polynomial law every wire that no gust is moving keeps the one attracting beat, or has died to rest.
    still = np.concatenate([_settled(fn, ts, 0.0) for ts in np.arange(0.0, 6000.0, 20.0)])
    assert {2.0} <= set(np.round(still, 6)) <= {0.0, 2.0} and float((still == 0.0).mean()) < 0.02
    # With sine damping in the law the same wires hold camps on further cycles, near amplitudes 4, 6 and 8.
    wild = np.concatenate([_settled(fn, ts, 1.0) for ts in np.arange(0.0, 6000.0, 20.0)])
    assert {2, 4, 6, 8} <= set(np.round(wild).astype(int))

    # The two cycles every law keeps sit on the two loops: rose on the longer one, cyan on the other, at all times.
    loop, tent = np.arange(2000, 2300), np.arange(2300, 2500)
    for ts in (20.0, 135.0, 300.0, 880.0):
        rgb = fn(ctx.xyz, ts, params, ctx)
        assert float(np.median(rgb[loop, 0] - rgb[loop, 2])) > 40.0  # red over blue
        assert float(np.median(rgb[tent, 2] - rgb[tent, 0])) > 40.0  # blue over red


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit, with bright runners, no dither-band values, and no jump from one frame to the next.
    means = []
    for ts in (20.0, 70.0, 135.0, 300.0, 461.0, 640.0, 668.0, 880.0):
        rgb = fn(xyz, ts, params, ctx)
        means.append(float(rgb.mean()))
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003
    assert min(means) > 0.8 * max(means)  # the venue never dims or swells as a whole

    # Years of wall-clock time: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The Mac that runs the tests may be busy, so the best of several runs counts.
    best_ms = min(_timed(fn, xyz, 40.0 + k * DT, params, ctx) for k in range(60))
    assert best_ms < 4.0

    # Sliders: wild sets how far the law leaves the polynomial, gusts the size of the kicks, speed the clock.
    frames = lambda extra: np.stack([fn(xyz, ts, {**params, **extra}, ctx) for ts in np.arange(0.0, 1200.0, 60.0)])  # noqa: E731
    assert not np.allclose(frames({"wild": 0.0}), frames({"wild": 1.0}), atol=4.0)
    assert not np.allclose(frames({"gusts": 0.0}), frames({"gusts": 1.0}), atol=4.0)
    assert np.array_equal(fn(xyz, 10.0, {**params, "speed": 0.0}, ctx), fn(xyz, 50.0, {**params, "speed": 0.0}, ctx))

    # Unpinned, the clock is wall time, and a cleared ctx.state changes nothing (Studio clears it often).
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)


def _timed(fn, xyz, ts, params, ctx) -> float:
    t0 = time.perf_counter()
    fn(xyz, ts, params, ctx)
    return (time.perf_counter() - t0) * 1000.0


def test_two_evenings_days_apart_show_different_pictures(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    g = fn.__globals__
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    frames, laws = [], []
    for day in (0.0, 3.0, 11.0):
        monkeypatch.setenv("LEDMAP_T0", str(T0 + day * DAY))
        frames.append([fn(ctx.xyz, ts, params, ctx) for ts in (60.0, 600.0)])
        first = int((T0 + day * DAY) // g["_EPOCH_S"])
        laws.append([g["_plateau"](k) for k in range(first, first + 40)])
    for a in range(3):
        for b in range(a + 1, 3):
            assert not np.allclose(frames[a][0], frames[b][0], atol=10.0)
            assert not np.allclose(frames[a][1], frames[b][1], atol=10.0)
            assert laws[a] != laws[b]  # not the same show at another phase: the law takes another course


def test_renders_with_neutral_extras_and_reads_no_scan_data(tmp_path, monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)

    # Neutral extras: no project file. The mode is complete, because it needs only positions and wire order.
    plain = fn(ctx.xyz, 300.0, params, ctx)
    assert float(plain.max(axis=1).min()) >= 6.0 and float(plain.max()) > 200.0
    # With no controller data at all the venue is one wire, and the mode still lights every LED.
    bare = fn(ctx.xyz, 300.0, params, None)
    assert np.all(np.isfinite(bare)) and float(bare.max(axis=1).min()) >= 6.0

    # A scanned venue gives the same picture: the mode takes no design decision from scan data or viewpoints.
    project = {
        "controllers": [],
        "rounds": [{"round_id": "r1"}, {"round_id": "r2"}],
        "valid_from_round": {},
        "map_3d": {"leds": [{"global_id": int(gid), "source": "interpolated", "confidence": 0.2, "views_count": 2} for gid in ctx.global_ids]},
    }
    src = tmp_path / "project.json"
    src.write_text(json.dumps(project))
    monkeypatch.setenv("LEDMAP_SCENE_JSON", str(src))
    scanned = _ctx(engine, scene_name="generic-scanned")  # a scene name the helper has not looked for yet
    assert np.array_equal(fn(scanned.xyz, 300.0, params, scanned), plain)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (LEDS, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
