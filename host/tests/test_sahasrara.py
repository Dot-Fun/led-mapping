"""Tests for the Sahasrara crown-lotus shader."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

HOST_DIR = Path(__file__).resolve().parents[1]
CUSTOM_DIR = HOST_DIR / "effects_custom"
sys.path.insert(0, str(HOST_DIR.parent / "scripts"))
sys.path.insert(0, str(CUSTOM_DIR))
from render_effect_preview import KPI_GATES  # noqa: E402

import sahasrara  # noqa: E402

EFFECT_ID = "custom:sahasrara"
DT_52 = 1.0 / 52.0
STEP_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / 52.0  # the gate scales with frame rate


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


def _ctx(engine: EffectEngine) -> EffectContext:
    tpl = engine._ctx_template
    return EffectContext(
        scene_name="generic", xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT_52,
    )


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Sahasrara · Crown Lotus"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "bloom", "glow", "yantra", "dew", "palette"}
    assert meta["defaults"]["speed"] == 1.0 and meta["defaults"]["palette"] == 0.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_zeta_zeros_primes_and_golden_ratio():
    # The Hardy Z function changes sign at the first zeros of zeta on the critical line.
    for zero in (14.134725, 21.022040, 25.010858, 30.424876, 32.935062):
        assert sahasrara.hardy_z(zero - 0.05) * sahasrara.hardy_z(zero + 0.05) < 0.0
    # The walker passes one zero per ZERO_S seconds on average.
    ts = np.arange(0.0, 3600.0, 0.25)
    z = np.array([sahasrara.hardy_z(sahasrara.critical_height(0.2 + t / sahasrara.ZERO_S)) for t in ts])
    crossings = int(np.count_nonzero(np.diff(np.sign(z))))
    assert abs(crossings - 3600.0 / sahasrara.ZERO_S) <= 3
    assert [n for n in range(30) if sahasrara.is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert sahasrara.is_prime(4_294_967_291) and not sahasrara.is_prime(65_521 * 65_537)  # both below 2**32
    assert abs(sahasrara.PHI**2 - sahasrara.PHI - 1.0) < 1e-12
    assert abs(sahasrara.CYCLE_S - 216.0) < 1e-9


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
        for t in (3.0, 24.0, 120.0, 186.0, 204.0):
            out_u8 = fn(pts, t, dict(meta["defaults"]), None)
            out_f32 = fn(pts, t, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_state_cache_follows_geometry_not_led_count():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    # Same LED count and bounds, different order: a count-only cache key would reuse stale fields.
    reordered = pts[::-1].copy()
    fn(pts, 120.0, params, ctx)
    shared = fn(reordered, 120.0, params, ctx)
    fresh = fn(reordered, 120.0, params, None)
    assert np.allclose(shared, fresh, atol=1e-3)


def test_phases_dither_timelessness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Stillness (t = 3 s) is far darker than the open lotus (t = 120 s).
    lotus = fn(xyz, 120.0, {**params, "dew": 0.0}, ctx)
    assert fn(xyz, 3.0, params, ctx).mean() < 0.4 * lotus.mean()
    # The lotus is magenta, rose and violet with full-drive rims: green never leads.
    assert float((lotus.max(axis=1) >= 250.0).mean()) > 0.05
    assert np.all(lotus[:, 1] <= np.maximum(lotus[:, 0], lotus[:, 2]))
    # Union complete (t = 196 s): every LED is the same gold.
    gold = fn(xyz, 196.0, {**params, "dew": 0.0}, ctx)
    assert gold[:, 0].mean() > 1.3 * gold[:, 1].mean() > 6.0 * gold[:, 2].mean()
    # One light (t = 204 s): one hue for every LED.
    one = fn(xyz, 204.0, {**params, "dew": 0.0}, ctx)
    lit = one.max(axis=1) > 40.0
    assert lit.mean() > 0.95
    assert float(np.std((one[lit] / one[lit].max(axis=1, keepdims=True)), axis=0).max()) < 0.05

    # Dark-floor purity and frame-to-frame fluidity in every phase.
    for ts in (3.0, 24.0, 36.0, 120.0, 186.0, 196.0, 204.0, 213.0):
        rgb = fn(xyz, ts, params, ctx)
        low_dither_pct = 100.0 * float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert low_dither_pct < KPI_GATES["low_dither_pct_lt"], ts
        step = np.abs(fn(xyz, ts + DT_52, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= STEP_LIMIT, ts

    # Months of uptime: finite, smooth, and not a repeat of the first cycle.
    for t_big in (3600.0, 109036.135, 10_000_000.0):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT_52, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= STEP_LIMIT
    same_phase = 120.0 + sahasrara.CYCLE_S * 400.0
    assert not np.allclose(fn(xyz, 120.0, params, ctx), fn(xyz, same_phase, params, ctx), atol=10.0)

    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 140.0 + k * DT_52, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < 4.0

    # `palette` pins the crown hue, and each slider changes the frame in its own phase.
    pinned = [fn(xyz, 120.0, {**params, "palette": h}, ctx) for h in (0.05, 0.5, 1.0)]
    for a, b in zip(pinned, pinned[1:]):
        assert not np.allclose(a, b, atol=8.0)
    for key, t_probe in (("bloom", 120.0), ("glow", 3.0), ("yantra", 186.0), ("dew", 120.0)):
        lo = fn(xyz, t_probe, {**params, key: 0.0}, ctx)
        hi = fn(xyz, t_probe, {**params, key: 1.0}, ctx)
        assert not np.allclose(lo, hi, atol=4.0), key


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(120.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
