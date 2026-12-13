"""Tests for the Erdős Constellations 3D shader."""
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

EFFECT_ID = "custom:erdos_progressions"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"]
T0 = 1_797_000_000.0  # the wall clock of engine time zero, pinned
DAY = 86_400.0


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


def _ice(rgb: np.ndarray) -> int:
    """LEDs showing a row: green and blue both well lit. The set (crimson) and its ground (violet) never do this."""
    return int(((rgb[:, 1] > 120.0) & (rgb[:, 2] > 120.0)).sum())


def _alignment(fn) -> float:
    """Engine time of the first great alignment after the first minute."""
    events = fn.__globals__["_events"]
    return min(te for tt in (T0 + 100.0, T0 + 200.0) for _, te in events(tt, 0.8) if te > T0 + 60.0) - T0


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Erdős Constellations"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "alignments", "thinning"}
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
        for ts in (12.0, _alignment(fn) + 6.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_posts_are_hanging_legs_and_rows_are_real():
    g = _effect()["fn"].__globals__
    pitch = 0.02
    # One wire hangs down, comes back up and goes down again: three legs, three units.
    y = np.concatenate([np.linspace(0.6, 0.0, 30), np.linspace(0.0, 0.6, 30), np.linspace(0.6, 0.0, 30)])
    x = np.concatenate([np.zeros(30), np.full(30, 0.1), np.full(30, 0.2)])
    pts = np.stack([x, y, np.zeros(90)], axis=1)
    unit = g["_segment"](pts, np.zeros(90, dtype=np.intp), pitch)
    assert len(np.unique(unit)) == 3
    assert all(len(np.unique(unit[k * 30 + 3 : k * 30 + 27])) == 1 for k in range(3))

    # Places scattered on the ground, with five planted at equal steps along x. The search finds them, in order.
    rng = np.random.default_rng(11)
    where = rng.uniform(-1.0, 1.0, size=(40, 2))
    where[np.abs(where[:, 1]) < 0.3, 1] += 0.6  # keep the scatter off the planted strip
    planted = np.arange(40, 45)
    where = np.concatenate([where, np.stack([-0.4 + 0.2 * np.arange(5), np.zeros(5)], axis=1)])
    row = g["_longest_row"](where, np.ones(45, bool), 0.0, rng)
    assert len(row) >= 5 and set(planted) <= set(row.tolist())
    assert np.all(np.diff(where[row, 0]) > 0)
    # A place that is not in the set cannot stand in a row.
    ok = np.ones(45, bool)
    ok[42] = False
    assert 42 not in g["_longest_row"](where, ok, 0.0, rng).tolist()


def test_picture_follows_geometry_and_wiring_not_led_order():
    meta = _effect()
    fn = meta["fn"]
    live = fn.__globals__["_LIVE"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    ts = _alignment(fn) + 6.0
    base = fn(ctx.xyz, ts, params, ctx)
    # The same LEDs listed in another order get the same light.
    perm = np.random.default_rng(3).permutation(len(ctx.xyz))
    mixed = _ctx(engine, perm)
    assert np.allclose(fn(mixed.xyz, ts, params, mixed), base[perm], atol=0.5)

    def fresh(pts: np.ndarray, c: EffectContext) -> np.ndarray:
        live.clear()
        return fn(pts, ts, params, c)

    # A different venue with the same LED count and bounds must not reuse the cached rows.
    moved = np.array(ctx.xyz)
    moved[100:900, 1] = moved[100:900, 1][::-1]
    fn(ctx.xyz, ts, params, ctx)
    after_base = fn(moved, ts, params, ctx)
    assert np.array_equal(after_base, fresh(moved, ctx))
    # The same positions wired to other controllers are another venue too: which rows count depends on the wires.
    rewired = _ctx(engine)
    rewired.controller_ids = ["c-left" if cid == "c-right" else cid for cid in ctx.controller_ids]
    fn(ctx.xyz, ts, params, ctx)
    after_base = fn(ctx.xyz, ts, params, rewired)
    assert np.array_equal(after_base, fresh(ctx.xyz, rewired))
    assert not np.allclose(after_base, base, atol=4.0)


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    t_great = _alignment(fn) + 6.0

    # Every LED keeps a low glow at every moment, with no dither-band values and no jump between frames.
    for ts in (0.0, 20.0, t_great - 20.0, t_great, 600.0, 735.0):
        for thinning in (meta["defaults"]["thinning"], 1.0):
            rgb = fn(xyz, ts, {**params, "thinning": thinning}, ctx)
            assert float(rgb.max(axis=1).min()) >= 25.0
            assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - fn(xyz, ts, params, ctx))
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Years of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 20.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # Best of several runs, because a loaded machine slows any one of them.
    bench_ms = []
    for _ in range(5):
        runs = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, t_great + k * DT, params, ctx)
            runs.append((time.perf_counter() - t0) * 1000.0)
        bench_ms.append(float(np.median(runs)))
    assert min(bench_ms) < 4.0

    # Ice marks rows. A great alignment shows far more of it, and the slider removes all of it.
    # Compare with the quiet between two alignments far enough apart that neither shows.
    events = fn.__globals__["_events"]
    starts = sorted({te - T0 for tt in range(60, 900, 10) for _, te in events(T0 + tt, 0.8)})
    t_calm, t_next = next((a + 15.0, b + 6.0) for a, b in zip(starts, starts[1:]) if b - a >= 22.0)
    quiet = max(_ice(fn(xyz, t_calm + dt, params, ctx)) for dt in (0.0, 2.0, 4.0))
    assert _ice(fn(xyz, t_next, params, ctx)) > 1.5 * quiet > 0
    for ts in (t_calm, t_next):
        assert _ice(fn(xyz, ts, {**params, "alignments": 0.0}, ctx)) == 0
    # Thinning leaves fewer strands in the set (members glow red at about 80% drive).
    times = np.arange(0.0, 600.0, 37.0)
    full = sum(int((fn(xyz, ts, {**params, "thinning": 0.0, "alignments": 0.0}, ctx)[:, 0] > 150.0).sum()) for ts in times)
    thin = sum(int((fn(xyz, ts, {**params, "thinning": 1.0, "alignments": 0.0}, ctx)[:, 0] > 150.0).sum()) for ts in times)
    assert 0 < thin < 0.85 * full


def test_clock_days_apart_restarts_and_missing_scan_data(monkeypatch, tmp_path):
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    # The same engine time on two days is two different pictures.
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setenv("LEDMAP_T0", str(T0 + 3 * DAY))
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)
    # No project file for the scene: the mode renders the same from positions and wiring alone.
    monkeypatch.setenv("LEDMAP_T0", str(T0))
    monkeypatch.setenv("LEDMAP_SCENE_JSON", str(tmp_path / "missing.json"))
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)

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
