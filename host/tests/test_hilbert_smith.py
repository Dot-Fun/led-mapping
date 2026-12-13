"""Tests for The Last Carry 3D shader (custom:hilbert_smith)."""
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

EFFECT_ID = "custom:hilbert_smith"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")  # cycle 0 starts at t = 0
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # no project file: the helper gives neutral extras


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands plus one level ground loop set apart (2,300 LEDs).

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
    """The engine's context, or the same venue with its LEDs listed in another order."""
    tpl = engine._ctx_template
    pick = (lambda a: a) if order is None else (lambda a: np.asarray(a)[order])
    ids, names = (list(pick(a)) for a in (tpl.controller_ids, tpl.controller_names))
    return EffectContext(
        scene_name="generic", xyz=pick(tpl.xyz), controller_ids=ids, controller_names=names,
        led_indices=pick(tpl.led_indices), global_ids=pick(tpl.global_ids), bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _cycle(fn, ctx: EffectContext, k: int = 0) -> dict:
    g = fn.__globals__
    return g["_cycle"](g["_geometry"](ctx.xyz, ctx), k)


def _hot(rgb: np.ndarray) -> np.ndarray:
    """LEDs at the rose-white core of a pearl of the current. A pearl of the count is ice white, so its red stays lower."""
    return (rgb[:, 0] > 230.0) & (rgb[:, 1] > 100.0) & (rgb[:, 2] > 100.0)


def _activity(fn, ctx, params, t0: float, seconds: float) -> np.ndarray:
    """Mean change per frame, frame by frame."""
    frames = [fn(ctx.xyz, t0 + i * DT, params, ctx) for i in range(int(seconds * FPS) + 1)]
    return np.array([float(np.abs(b - a).mean()) for a, b in zip(frames, frames[1:])])


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "The Last Carry"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "heat"}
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
        for ts in (3.0, 12.0, 60.0, 104.0, 112.0, 150.0, 184.5):  # through the count, the release and the flow
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_and_wiring_not_list_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    ts = _cycle(fn, ctx)["release"] - 6.0  # pearls on the wire
    base = fn(pts, ts, params, ctx)
    # The same LEDs listed in another order get the same light, and the cache keyed on geometry rebuilds for them.
    assert np.allclose(fn(pts[perm].copy(), ts, params, _ctx(engine, perm)), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached geometry.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert np.allclose(fn(moved, ts, params, ctx), _effect()["fn"](moved, ts, params, _ctx(_engine())), atol=1e-3)
    # The same positions with the loop wired the other way round: the machine counts along the wire, so
    # the loop changes, the curtains do not, and the cache must not serve the old wiring.
    rewired = _ctx(engine)
    rewired.led_indices = np.where(np.arange(len(pts)) >= 2000, 2299 - np.arange(len(pts)), np.asarray(ctx.led_indices))
    out = fn(pts, ts, params, rewired)
    assert np.allclose(out[:2000], base[:2000], atol=1e-3) and not np.allclose(out[2000:], base[2000:], atol=10.0)
    assert np.allclose(out, _effect()["fn"](pts, ts, params, rewired), atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    slot_s = fn.__globals__["_SLOT_S"]
    release = _cycle(fn, ctx)["release"]
    moments = (0.0, 9.0, 40.0, release - 6.0, release + 1.2, release + 4.0, release + 40.0, slot_s - 3.0, slot_s, 735.0)

    # Every LED stays lit, lit parts reach high drive, nothing rests in the dither band, and motion is smooth.
    means = []
    for ts in moments:
        rgb = fn(xyz, ts, params, ctx)
        means.append(float(rgb.mean()))
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        assert float((step.max(axis=1) > 40.0).mean()) <= 0.003
    # The venue holds one light level through the count, the release and the flow.
    assert min(means) > 0.7 * max(means)

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine that runs the suite is often loaded, so the best of several runs counts.
    best_ms = min(_median_ms(fn, xyz, params, ctx) for _ in range(5))
    assert best_ms < 4.0

    # The current is hot: none of it while the machine counts, on every fixture in the flow, and the slider removes it.
    assert int(_hot(fn(xyz, release - 6.0, params, ctx)).sum()) == 0
    flow = _hot(fn(xyz, release + 40.0, params, ctx))
    assert all(int(flow[a:b].sum()) > 0 for a, b in ((0, 1000), (1000, 2000), (2000, 2300)))
    assert int(_hot(fn(xyz, release + 40.0, {**params, "heat": 0.0}, ctx)).sum()) == 0

    # Studio clears effect state when a controller drops or returns. The picture must not change then.
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), fn(xyz, 90.0, params, ctx))
    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)


def _median_ms(fn, xyz, params, ctx) -> float:
    bench = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        bench.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(bench))


def test_ticks_quicken_then_the_lattice_refuses_and_the_light_flows():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    g = fn.__globals__
    n = len(ctx.xyz)
    for k in range(6):  # all three primes come up
        cyc = _cycle(fn, ctx, k)
        p, floors = cyc["p"], cyc["floors"]
        # Each floor ticks quicker than the last, and the tower stops at the last floor whose parts hold a lattice pearl.
        assert all(a > b for a, b in zip(cyc["tick"], cyc["tick"][1:]))
        assert n / p**floors >= g["_LATTICE"] > n / p ** (floors + 1)
    assert {_cycle(fn, ctx, k)["p"] for k in range(6)} == {2, 3, 5}

    cyc = _cycle(fn, ctx)
    # While it counts, the picture moves in ticks with rests between them.
    ticking = _activity(fn, ctx, params, cyc["start"][-2] + 3.0, 2.0 * cyc["tick"][-1])
    assert ticking.max() > 4.0 * ticking.min()
    # After the last carry it moves at one steady rate: a flow.
    flowing = _activity(fn, ctx, params, cyc["release"] + 30.0, 2.0 * cyc["tick"][-1])
    assert flowing.max() < 1.5 * flowing.min() and flowing.min() > 0.25 * ticking.mean()


def test_two_evenings_days_apart_differ(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    g = fn.__globals__

    def evening(t0: float) -> tuple[list[np.ndarray], list[tuple]]:
        monkeypatch.setenv("LEDMAP_T0", str(t0))
        cycles = [g["_palette"](int(t0 // g["_SLOT_S"]) + j) for j in range(12)]
        return [fn(ctx.xyz, ts, params, ctx) for ts in (30.0, 150.0, 270.0, 390.0)], cycles

    first, cycles_a = evening(1.797e9)
    later, cycles_b = evening(1.797e9 + 3.0 * 86400.0 + 1234.0)
    # Not the same pictures shifted in time: another order of primes and other places along the hue arc.
    assert all(not np.allclose(a, b, atol=10.0) for a, b in zip(first, later))
    assert [c[0] for c in cycles_a] != [c[0] for c in cycles_b]
    assert {round(c[1], 3) for c in cycles_a}.isdisjoint({round(c[1], 3) for c in cycles_b})


def test_renders_with_neutral_extras_and_without_wiring():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    assert fn.__globals__["_EXTRAS"].scene_extras(ctx)["real"] is False  # this venue has no project file
    for ts in (40.0, _cycle(fn, ctx)["release"] + 40.0):
        wired = fn(ctx.xyz, ts, params, ctx)
        bare = fn(ctx.xyz, ts, params, None)  # no context: the chain falls back to list order
        for out in (wired, bare):
            assert np.all(np.isfinite(out)) and float(out.max(axis=1).min()) >= 6.0


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
