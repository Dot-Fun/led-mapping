"""Tests for The Sixth Colour 3D shader (custom:chromatic_plane)."""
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

EFFECT_ID = "custom:chromatic_plane"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
TIMES = (20.0, 55.0, 130.0, 200.0, 232.0, 333.0, 600.0, 735.0)
DAY = 86400.0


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


def _cyan(rgb: np.ndarray) -> np.ndarray:
    return (rgb[:, 1] > 140.0) & (rgb[:, 2] > 140.0) & (rgb[:, 0] < 110.0)


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "The Sixth Colour"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "sixth", "drift"}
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
        for ts in (12.0, 40.0, 232.0):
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
    for ts in (30.0, 232.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(pts[perm].copy(), ts, params, ctx), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached moons.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert np.allclose(fn(moved, 30.0, params, ctx), fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)
    assert not np.allclose(fn(moved, 30.0, params, ctx), fn(pts, 30.0, params, ctx), atol=4.0)


def test_music_moves_moon_edges_at_fixed_time():
    fn = _effect()["fn"]
    xyz = _engine()._ctx_template.xyz

    def moons(beat, swell):
        # Exclude the cyan ties. The warm islands sit well above the dim ground.
        rgb = fn(xyz, 232.0, {"sixth": 0.0, "_music": (beat, swell, 0.0)})
        return rgb.max(axis=1) > 100

    rest = moons(0.0, 0.0)
    wider = moons(0.5, 0.0)
    shifted = moons(0.0, 0.35)
    assert wider.sum() > rest.sum() + 0.03 * len(xyz)
    assert moons(1.0, 0.0).sum() > wider.sum() + 0.03 * len(xyz)
    # Edges must both arrive and depart. A global gain would only do one of these.
    assert np.count_nonzero(rest & ~shifted) > 0.01 * len(xyz)
    assert np.count_nonzero(shifted & ~rest) > 0.01 * len(xyz)
    np.testing.assert_array_equal(moons(0.0, 0.0), rest)


def test_moons_are_islands_and_cyan_marks_only_true_clashes():
    meta = _effect()
    fn = meta["fn"]
    module = fn.__globals__
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    pts = np.asarray(ctx.xyz, dtype=np.float64)
    checked = 0
    for ts in np.arange(0.0, 900.0, 3.0):
        cyan = _cyan(fn(ctx.xyz, ts, params, ctx))
        venue = module["_LIVE"]["venue"]
        radius, drift = venue["radius"], meta["defaults"]["drift"]
        centre, place, full = module["_aligned"](venue, ts, drift)[:3]
        gap = np.linalg.norm(centre[:, None] - centre[None], axis=2) / (0.5 * (radius[:, None] + radius[None]))
        assert float(gap[np.triu_indices(len(centre), 1)].min()) >= 2.6
        # Moons that keep the sixth colour from an earlier clash are memory, not a clash that holds now.
        kept = full > 0.0
        for back in range(int(module["_KEEP_S"]) + 2):
            kept |= module["_aligned"](venue, float(np.floor(ts) - back), drift)[2] > 0.0
        rho = np.linalg.norm(pts[:, None] - centre[None], axis=2) / radius
        moon = rho.argmin(axis=1)
        lit = np.flatnonzero(cyan & (rho.min(axis=1) < 0.95))
        clash = np.zeros(len(lit), dtype=bool)
        for sign in (-1.0, 1.0):
            far = np.linalg.norm((pts[lit] + sign * module["_arrow"](ts) * venue["unit"])[:, None] - centre[None], axis=2) / radius
            other = far.argmin(axis=1)
            clash |= (far.min(axis=1) < 1.0) & (other != moon[lit]) & (np.abs(place[other] - place[moon[lit]]) < 0.5)
        assert (clash | kept[moon[lit]]).all()
        checked += int(clash.sum())
    assert checked > 30


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit, the moons are bright, and no channel rests in the dither band.
    for ts in TIMES:
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # Other agents load this machine, so take the best of several runs.
    best_ms = min(
        float(np.median([_timed(fn, xyz, 40.0 + k * DT, params, ctx) for k in range(40)])) for _ in range(5)
    )
    assert best_ms < 4.0

    # The sixth slider removes all cyan. The drift slider holds the moons at their homes.
    assert sum(int(_cyan(fn(xyz, ts, params, ctx)).sum()) for ts in np.arange(0.0, 900.0, 9.0)) > 100
    for ts in TIMES:
        assert not _cyan(fn(xyz, ts, {**params, "sixth": 0.0}, ctx)).any()
    assert not np.allclose(fn(xyz, 200.0, {**params, "drift": 0.0}, ctx), fn(xyz, 200.0, params, ctx), atol=4.0)

    # Studio clears effect state when a controller drops or returns. The picture must not jump or rebuild then.
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), fn(xyz, 90.0, params, ctx))

    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)


def _timed(fn, xyz, ts, params, ctx) -> float:
    t0 = time.perf_counter()
    fn(xyz, ts, params, ctx)
    return (time.perf_counter() - t0) * 1000.0


def test_two_evenings_days_apart_differ_in_composition(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    module = fn.__globals__
    ctx = _ctx(_engine())
    params = {**meta["defaults"], "_float32": True}
    frames, colourings = [], []
    for day in (0, 3, 11):
        monkeypatch.setenv("LEDMAP_T0", str(1.8e9 + day * DAY))
        frames.append(fn(ctx.xyz, 60.0, params, ctx))
        place = module["_moons"](module["_LIVE"]["venue"], 1.8e9 + day * DAY + 60.0, params["drift"])[1]
        colourings.append(tuple(np.round(place).astype(int)))
    for a in range(3):
        for b in range(a + 1, 3):
            assert not np.allclose(frames[a], frames[b], atol=10.0)
    # Not only the phase differs: each evening the moons wear another colouring.
    assert len(set(colourings)) == 3


def test_complete_without_scene_file_or_context(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    engine = _engine()
    params = {**meta["defaults"], "_float32": True}
    xyz = engine._ctx_template.xyz
    # No project file and no context: the mode needs neither scan data nor cameras, so the picture is the same.
    bare = fn(xyz, 232.0, params, None)
    assert float(bare.max(axis=1).min()) >= 6.0
    assert np.array_equal(bare, fn(xyz, 232.0, params, _ctx(engine)))
    monkeypatch.setenv("LEDMAP_SCENE_JSON", "/nonexistent/project.json")
    assert np.array_equal(bare, fn(xyz, 232.0, params, _ctx(engine, scene_name="elsewhere")))


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
