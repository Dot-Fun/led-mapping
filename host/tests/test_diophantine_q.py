"""Tests for The Tenth Problem 3D shader (custom:diophantine_q)."""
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

EFFECT_ID = "custom:diophantine_q"
FPS = 28.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1_797_000_000.0
DAYS = 3 * 86400.0 + 1234.5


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


def _ctx(engine: EffectEngine, **over) -> EffectContext:
    tpl = engine._ctx_template
    fields = dict(
        scene_name="generic", xyz=tpl.xyz, controller_ids=tpl.controller_ids, controller_names=tpl.controller_names,
        led_indices=tpl.led_indices, global_ids=tpl.global_ids, bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )
    return EffectContext(**{**fields, **over})


def _witness(rgb: np.ndarray) -> int:
    # Coral-white: a full red channel with green high and above blue. Rose globes keep green low or below blue.
    return int(((rgb[:, 0] > 235.0) & (rgb[:, 1] > 120.0) & (rgb[:, 1] > rgb[:, 2])).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "The Tenth Problem"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "pulse"}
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
        for ts in (12.0, 300.0, 4000.0):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_and_caches_stay_apart():
    meta = _effect()
    fn = meta["fn"]
    live = fn.__globals__["_LIVE"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    base = fn(pts, 30.0, params, ctx)

    # The same LEDs in another order get the same light. Only the pearls follow the wire order.
    perm = np.random.default_rng(3).permutation(len(pts))
    moved_order = fn(pts[perm].copy(), 30.0, params, None)
    assert float((np.abs(moved_order - base[perm]).max(axis=1) > 0.5).mean()) < 0.01

    # A different venue with the same LED count and bounds must not reuse the cached tables.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    cached = fn(moved, 30.0, params, _ctx(engine, xyz=moved))
    live.clear()
    assert np.array_equal(cached, fn(moved, 30.0, params, _ctx(engine, xyz=moved)))

    # The same LEDs wired to controllers in another way: the wires change, so the tables are rebuilt.
    rewired = _ctx(engine, led_indices=np.asarray(ctx.led_indices)[::-1].copy())
    fn(pts, 30.0, params, ctx)
    cached = fn(pts, 30.0, params, rewired)
    live.clear()
    assert np.array_equal(cached, fn(pts, 30.0, params, rewired))


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # Every LED keeps at least a low glow at every moment, with no dither-band values, and the picture moves smoothly.
    whites = []
    for ts in np.arange(5.0, 900.0, 35.0):
        rgb = fn(xyz, float(ts), params, ctx)
        assert float(rgb.max(axis=1).min()) >= 11.0
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        step = np.abs(fn(xyz, float(ts) + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
        whites.append(_witness(rgb))
    # Coral-white is the witness: a star and its pearls, at some moments and never a wash.
    assert max(whites) > 0 and max(whites) <= 150

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The machine that runs the tests is often loaded, so the best of several runs counts.
    best = np.inf
    for _ in range(5):
        bench_ms = []
        for k in range(40):
            t0 = time.perf_counter()
            fn(xyz, 40.0 + k * DT, params, ctx)
            bench_ms.append((time.perf_counter() - t0) * 1000.0)
        best = min(best, float(np.median(bench_ms)))
    assert best < 4.0

    # The slider removes the pulses and leaves the globes.
    still = fn(xyz, 200.0, {**params, "pulse": 0.0}, ctx)
    assert not np.allclose(still, fn(xyz, 200.0, {**params, "pulse": 1.0}, ctx), atol=4.0)
    assert float(still.max(axis=1).min()) >= 11.0

    # Two evenings days apart on the same map show different pictures.
    first = fn(xyz, 90.0, params, ctx)
    monkeypatch.setenv("LEDMAP_T0", str(T0 + DAYS))
    later = fn(xyz, 90.0, params, ctx)
    assert float((np.abs(later - first).max(axis=1) > 40.0).mean()) > 0.3


def test_renders_with_neutral_and_with_real_scan_data(tmp_path, monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    neutral = fn(ctx.xyz, 50.0, params, ctx)  # no project file for this scene: neutral scan data
    assert np.all(np.isfinite(neutral)) and float(neutral.max(axis=1).min()) >= 11.0

    # With scan data, stars and births keep to well-measured LEDs. Half of this map is interpolated.
    gids = [int(g) for g in ctx.global_ids]
    leds = [{"global_id": g, "source": "measured" if g % 2 else "interpolated", "confidence": 0.9 if g % 2 else 0.2, "views_count": 3} for g in gids]
    src = tmp_path / "project.json"
    src.write_text(json.dumps({"controllers": [], "rounds": [{"round_id": "r1"}], "valid_from_round": {}, "map_3d": {"leds": leds, "cameras": []}}))
    monkeypatch.setenv("LEDMAP_SCENE_JSON", str(src))
    fn.__globals__["_LIVE"].clear()
    # The helper looks for a scene's project file once in 30 seconds, so the scanned venue has its own name.
    real = fn(ctx.xyz, 50.0, params, _ctx(engine, scene_name="scanned"))
    assert np.all(np.isfinite(real)) and float(real.max(axis=1).min()) >= 11.0
    assert not np.array_equal(real, neutral)


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
