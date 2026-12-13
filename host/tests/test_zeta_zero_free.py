"""Tests for Nothing Left to Chance, the 3D shader built on the quasi-Riemann hypothesis proof."""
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

EFFECT_ID = "custom:zeta_zero_free"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = "1797000000"
T_STAR = 5.0  # with the clock pinned to T0 a star is lit and its comets are running at this moment


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", T0)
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


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Nothing Left to Chance"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "restless", "flare"}
    assert meta["defaults"]["speed"] == 1.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_the_arithmetic_is_real():
    g = _effect()["fn"].__globals__
    assert g["_is_prime"](2**61 - 1) and not g["_is_prime"](2**61 + 1)
    assert not g["_is_prime"](561) and not g["_is_prime"](3215031751)  # a Carmichael number, a strong pseudoprime
    for m, least in ((0, 3), (7, 5), (123456, 7)):
        p, z, root = g["_prime_for"](m, least)
        assert p > 10**18 and g["_is_prime"](p) and z >= least
        assert root * root % p == 2 and root != p - root
        # z is the first prime that is not a square mod p: every smaller prime is one.
        assert pow(z, (p - 1) // 2, p) == p - 1
        assert all(pow(a, (p - 1) // 2, p) == 1 for a in (2, 3, 5, 7, 11, 13) if a < z)


def test_empty_sparse_degenerate_and_stateless_inputs():
    """No scene file, no ctx and no wiring data: the mode still renders, so scan data is optional."""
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
        for ts in (0.0, 12.0, T_STAR):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_and_wiring_not_array_order():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = EffectContext(
        xyz=pts[perm].copy(), controller_ids=np.asarray(ctx.controller_ids)[perm], led_indices=np.asarray(ctx.led_indices)[perm]
    )
    for ts in (30.0, T_STAR):
        base = fn(pts, ts, params, ctx)
        # The same LEDs on the same wires in another array order get the same light.
        assert np.allclose(fn(shuffled.xyz, ts, params, shuffled), base[perm], atol=0.5)
    # The comets and beads run along the wiring, so a venue wired another way gets another picture.
    rewired = EffectContext(xyz=pts, controller_ids=ctx.controller_ids, led_indices=np.asarray(ctx.led_indices)[::-1].copy())
    assert not np.allclose(fn(pts, T_STAR, params, rewired), fn(pts, T_STAR, params, ctx), atol=4.0)
    # A different venue with the same LED count and bounds must not reuse the cached venue.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, 30.0, params, ctx)
    fn.__globals__["_LIVE"].clear()
    assert np.allclose(cached, fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED stays lit (there is no dark ground), with bright hearts and no dither-band values.
    for ts in (0.0, 20.0, T_STAR, 70.0, 200.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 100.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Years of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The best of several runs, because the machine that runs the tests is often busy.
    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(bench_ms, 10)) < 4.0

    # The star is the whitest light. The slider removes it and the comets, and the counted search stays.
    with_star = fn(xyz, T_STAR, params, ctx)
    no_flare = fn(xyz, T_STAR, {**params, "flare": 0.0}, ctx)
    assert float(with_star.min(axis=1).max()) > float(no_flare.min(axis=1).max()) + 20.0
    assert int((np.abs(with_star - no_flare).max(axis=1) > 30.0).sum()) >= 100
    assert not np.allclose(fn(xyz, T_STAR, {**params, "restless": 0.0}, ctx), with_star, atol=4.0)

    # Two evenings days apart do not show the same picture.
    monkeypatch.setenv("LEDMAP_T0", str(int(T0) + 3 * 86400))
    assert not np.allclose(fn(xyz, T_STAR, params, ctx), with_star, atol=10.0)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
