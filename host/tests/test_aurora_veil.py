"""Tests for the Aurora Veil 3D curtain shader."""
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

EFFECT_ID = "custom:aurora_veil"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T_BREAKUP = 93.0  # with the clock pinned to 0 the first breakup starts at 88.3 s


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("AURORA_VEIL_T0", "0")


def _effect() -> dict:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert EFFECT_ID not in errs
    return effs[EFFECT_ID]


def _build_scene() -> tuple[list[WLEDController], list[LEDDescriptor], Map3DResult]:
    """A generic venue: two controllers of hanging strands plus one ground loop (2,300 LEDs)."""
    specs = [("c-left", "Curtain Left", 1000), ("c-right", "Curtain Right", 1000), ("c-loop", "Ground Loop", 300)]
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
                x, y, z = 1.1 * np.cos(ang), -0.42, 0.9 * np.sin(ang)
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


def _ctx(engine: EffectEngine, controller_ids: list[str] | None = None) -> EffectContext:
    tpl = engine._ctx_template
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz, controller_ids=controller_ids or tpl.controller_ids,
        controller_names=tpl.controller_names, led_indices=tpl.led_indices, global_ids=tpl.global_ids,
        bus_lengths=tpl.bus_lengths, masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Aurora Veil"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "drama", "jewels", "palette"}
    assert meta["defaults"]["speed"] == 1.0 and meta["defaults"]["palette"] == 0.0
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
        for ts in (12.0, T_BREAKUP, 200.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_state_cache_follows_geometry_and_controllers():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    fn(pts, 30.0, params, ctx)
    # Same LED count and bounds, different order: a count-only cache key would reuse stale fields.
    reordered = pts[::-1].copy()
    assert np.allclose(fn(reordered, 30.0, params, ctx), fn(reordered, 30.0, params, _ctx(engine)), atol=1e-3)
    # Same points on other controllers: the wire layout changes, so the cache must rebuild.
    swapped = list(ctx.controller_ids[::-1])
    ctx.controller_ids = swapped
    assert np.allclose(fn(reordered, 30.0, params, ctx), fn(reordered, 30.0, params, _ctx(engine, swapped)), atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit (the silhouette never breaks), with a full-drive rim and no dither-band values.
    for ts in (20.0, 60.0, T_BREAKUP, 200.0, 355.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 95)) >= 200.0 or ts in (T_BREAKUP - 6.0, 200.0)
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 10.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 4.0

    # `palette` pins the six skies, and each aesthetic slider changes the frame.
    pinned = [fn(xyz, 60.0, {**params, "palette": p}, ctx) for p in (0.1, 0.25, 0.42, 0.6, 0.75, 0.95)]
    for i, a in enumerate(pinned):
        for b in pinned[i + 1 :]:
            assert not np.allclose(a, b, atol=8.0)
    for key, t_probe in (("drama", T_BREAKUP), ("jewels", 60.0)):
        lo = fn(xyz, t_probe, {**params, key: 0.0}, ctx)
        hi = fn(xyz, t_probe, {**params, key: 1.0}, ctx)
        assert not np.allclose(lo, hi, atol=4.0), key

    # Unpinned, the clock starts from wall time, so a restart of the engine clock does not replay the opening.
    monkeypatch.delenv("AURORA_VEIL_T0")
    live = _ctx(_engine())
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    first = fn(xyz, 0.0, params, live)
    assert np.allclose(fn(xyz, 0.0, params, live), first)
    fn(xyz, 500.0, params, live)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    assert not np.allclose(fn(xyz, 0.0, params, live), first, atol=10.0)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
