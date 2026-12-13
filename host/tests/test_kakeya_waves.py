"""Tests for the Kakeya Wind 3D shader (custom:kakeya_waves)."""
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

EFFECT_ID = "custom:kakeya_waves"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
DAY = 86400.0


@pytest.fixture(autouse=True)
def _pinned_clock_and_no_scan(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "1800000000")
    monkeypatch.delenv("LEDMAP_SCENE_JSON", raising=False)  # no project file, so the scan extras are neutral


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


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two frames with the venue mean taken out, so it compares composition, not level."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Kakeya Wind"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "beads", "resolve", "palette"}
    assert meta["defaults"]["speed"] == 1.0 and meta["defaults"]["resolve"] == 0.0 and meta["defaults"]["palette"] == 0.0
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
        for ts in (12.0, 150.0, 4000.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_the_wires_not_the_array_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(engine)
    shuffled.xyz, shuffled.controller_ids, shuffled.led_indices = pts[perm].copy(), np.asarray(ctx.controller_ids)[perm], np.asarray(ctx.led_indices)[perm]
    for ts in (30.0, 150.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs on the same wires, handed over in another order, get the same light.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached wire map.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    again = fn(moved, 30.0, params, ctx)
    assert not np.allclose(again, fn(pts, 30.0, params, ctx), atol=4.0)
    assert np.allclose(again, fn(moved.copy(), 30.0, params, _ctx(_engine())), atol=1e-3)


def test_the_wind_hands_the_light_from_one_wire_family_to_another():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True, "resolve": 1.0}
    loop = np.asarray(ctx.controller_ids) == "c-loop"  # level wire. The other two controllers are upright strands.
    share = []
    for ts in np.arange(0.0, 480.0, 4.0):
        light = fn(xyz, float(ts), params, ctx).sum(axis=1)
        share.append(float(light[loop].mean() / light[~loop].mean()))
    # Upright wind: the strands run and the loop rests. Level wind: part of the loop runs and the strands rest.
    # Resting wire keeps a quarter of full drive, and only part of a loop lies along any one wind, so the swing is modest.
    assert min(share) < 0.7 and max(share) > 1.15


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit (resting wire is never dark), with bright beads and no dither-band values.
    for ts in (20.0, 70.0, 150.0, 200.0, 384.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # The venue never dims or flares as one: its mean stays in a narrow band over five minutes.
    means = np.array([fn(xyz, 0.5 * i, params, ctx).mean() for i in range(600)])
    assert means.min() > 0.7 * means.max()
    # Colour moves within a minute: the frame that turns wire direction into hue tumbles.
    assert _likeness(fn(xyz, 100.0, {**params, "beads": 0.0}, ctx), fn(xyz, 160.0, {**params, "beads": 0.0}, ctx)) < 0.8

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The Mac that runs the suite is often loaded, so take the best of several runs.
    best = []
    for _ in range(5):
        bench_ms = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best.append(float(np.median(bench_ms)))
    assert min(best) < 4.0

    # The sliders change the picture: beads can be removed, resolve pins the filter, palette pins the hue.
    assert not np.allclose(fn(xyz, 200.0, params, ctx), fn(xyz, 200.0, {**params, "beads": 0.0}, ctx), atol=10.0)
    assert not np.allclose(fn(xyz, 200.0, {**params, "resolve": 0.02}, ctx), fn(xyz, 200.0, {**params, "resolve": 1.0}, ctx), atol=10.0)
    assert not np.allclose(fn(xyz, 200.0, {**params, "palette": 0.1}, ctx), fn(xyz, 200.0, {**params, "palette": 0.9}, ctx), atol=4.0)


def test_two_evenings_differ_and_the_clock_is_the_wall_clock(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # The same engine times on evenings days apart: another wind, other hues, other wires running.
    evenings = []
    for day in (0.0, 1.0, 3.0, 8.0):
        monkeypatch.setenv("LEDMAP_T0", repr(1.8e9 + day * DAY))
        evenings.append([fn(xyz, ts, params, ctx).copy() for ts in (30.0, 300.0, 900.0)])
    for i in range(len(evenings)):
        for j in range(i + 1, len(evenings)):
            assert max(_likeness(a, b) for a, b in zip(evenings[i], evenings[j])) < 0.8
    # A pinned clock replays exactly.
    assert np.array_equal(fn(xyz, 300.0, params, ctx), evenings[-1][1])

    # Unpinned, the clock is wall time. Studio clears effect state when a controller drops or returns,
    # and the picture must not jump then. A restart of the engine clock must not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)


def test_renders_with_neutral_extras_and_without_a_strand_map():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    # No project file (the fixture removes it): the picture is complete, since it needs only the wires.
    full = fn(xyz, 150.0, params, ctx)
    assert np.all(np.isfinite(full)) and float(full.max(axis=1).min()) >= 6.0
    # No controller or index arrays: the wires are read from the order given, and every LED is still lit.
    bare = fn(xyz, 150.0, params, EffectContext(xyz=xyz))
    assert np.all(np.isfinite(bare)) and float(bare.max(axis=1).min()) >= 6.0


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
