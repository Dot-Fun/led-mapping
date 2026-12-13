"""Tests for The Optimal Cut 3D shader (proof family 102, the Unique Games Theorem)."""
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

EFFECT_ID = "custom:unique_games"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1_797_000_000.0
# With the clock pinned to T0 the form rests until 15 s, doubts, swings from 21 s to 33.5 s and has settled by 39 s.
T_REST, T_SWING, T_UNLOCK = 8.0, 27.0, 36.5
TIMES = (T_REST, T_SWING, T_UNLOCK, 45.0, 70.0, 122.0, 384.0, 735.0)


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", str(T0))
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


def _pearls(rgb: np.ndarray) -> int:
    return int((rgb.min(axis=1) > 140.0).sum())


def _colours(rgb: np.ndarray) -> int:
    """How many sixths of the colour wheel hold at least 4% of the LEDs."""
    v = rgb / 255.0
    hue = np.degrees(np.arctan2(np.sqrt(3.0) * (v[:, 1] - v[:, 2]), 2.0 * v[:, 0] - v[:, 1] - v[:, 2])) % 360.0
    vivid = (v.max(axis=1) - v.min(axis=1)) > 0.25
    share = np.bincount((hue[vivid] // 60).astype(int), minlength=6) / len(v)
    return int((share > 0.04).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "The Optimal Cut"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "doubt", "depth"}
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
    stray = np.vstack([three, [[0.0, 4.0e7, 0.0]]]).astype(np.float32)  # one point far from the venue
    for pts in (one, three, same, stray):
        for ts in (T_REST, T_SWING, T_UNLOCK):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_not_array_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(_engine())
    shuffled.xyz = pts[perm].copy()
    shuffled.controller_ids = [ctx.controller_ids[i] for i in perm]
    shuffled.led_indices = np.asarray(ctx.led_indices)[perm]
    for ts in (T_REST, T_UNLOCK):
        base = fn(pts, ts, params, ctx)
        # The same LEDs, listed in another order, get the same light.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # A different venue with the same LED count and bounds must not reuse the cached venue.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert np.allclose(fn(moved, T_REST, params, ctx), fn(moved, T_REST, params, _ctx(_engine())), atol=1e-3)
    assert not np.allclose(fn(moved, T_REST, params, ctx), fn(pts, T_REST, params, ctx), atol=4.0)
    # A fixture set apart from the main mass is cut about its own middle, so it is never one flat colour.
    loop = np.array(ctx.controller_ids) == "c-loop"
    for ts in (T_REST, 70.0, 384.0):
        assert _colours(fn(pts, ts, params, ctx)[loop]) >= 3


def test_look_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit, the venue never dims as a whole, and no channel rests in the dither band.
    means = []
    for ts in TIMES:
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 60.0
        assert float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean()) * 100.0 < KPI_GATES["low_dither_pct_lt"]
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        means.append(float(rgb.max(axis=1).mean()))
    assert min(means) > 0.6 * max(means)

    # The picture is a form in space, not layers: colour differs as much side to side as up and down.
    rest = fn(xyz, T_REST, params, ctx) / 255.0
    pts = np.asarray(xyz)
    assert float(np.abs(rest[pts[:, 0] < -0.2].mean(axis=0) - rest[(pts[:, 0] > 0.2) & (pts[:, 0] < 1.5)].mean(axis=0)).max()) > 0.1

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The Mac is shared, so judge the render time by the best of several batches.
    batches = []
    for b in range(5):
        ms = []
        for k in range(30):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + b + k * DT, params, ctx)
            ms.append((time.perf_counter() - t0) * 1000.0)
        batches.append(float(np.median(ms)))
    assert min(batches) < 4.0

    # The world before and after. At rest there are four colours with a pearl wall between each two. In a
    # swing the colours run together and the pearl goes out. `doubt` at zero keeps the walls through the swing.
    assert _pearls(rest * 255.0) > 20
    swing = fn(xyz, T_SWING, params, ctx)
    assert _pearls(swing) < 0.3 * _pearls(rest * 255.0)
    sure = fn(xyz, T_SWING, {**params, "doubt": 0.0}, ctx)
    assert _pearls(sure) > 3 * max(1, _pearls(swing))
    assert np.array_equal(fn(xyz, T_REST, {**params, "doubt": 0.0}, ctx), rest * 255.0) or np.allclose(
        fn(xyz, T_REST, {**params, "doubt": 0.0}, ctx), rest * 255.0, atol=1e-3
    )
    flat = fn(xyz, T_REST, {**params, "depth": 0.0}, ctx)
    assert float(flat.max(axis=1).mean()) > float((rest * 255.0).max(axis=1).mean()) + 10.0

    # Studio clears effect state when a controller drops or returns. The picture must not jump then.
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), fn(xyz, 90.0, params, ctx))


def test_two_evenings_differ_and_the_same_pin_replays(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    first = [fn(xyz, ts, params, ctx) for ts in TIMES[:4]]
    monkeypatch.setenv("LEDMAP_T0", str(T0 + 3 * 86400.0))
    later = [fn(xyz, ts, params, ctx) for ts in TIMES[:4]]
    for a, b in zip(first, later):
        assert float(np.abs(a - b).max(axis=1).mean()) > 20.0
    monkeypatch.setenv("LEDMAP_T0", str(T0))
    assert np.array_equal(fn(xyz, TIMES[0], params, ctx), first[0])


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
