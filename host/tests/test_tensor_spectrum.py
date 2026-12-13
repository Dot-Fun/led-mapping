"""Tests for the Nine Fourths 3D shader (custom:tensor_spectrum)."""
from __future__ import annotations

import math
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

EFFECT_ID = "custom:tensor_spectrum"
FPS = 52.0
DT = 1.0 / FPS
TEMPORAL_LIMIT = KPI_GATES["temporal_p99_255_le"] * 38.0 / FPS
T0 = 1.9e9  # the pinned wall-clock time of engine time zero


@pytest.fixture(autouse=True)
def _pinned_clock_and_no_scene_file(monkeypatch):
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


def _moment(mod: dict, part: float, telling: int = 1) -> float:
    """Engine time at a given part (0 to 1) of a telling of the descent."""
    return (math.floor(T0 / mod["_EPOCH_S"]) + telling + part) * mod["_EPOCH_S"] - T0


def _floor_with_wave(mod: dict) -> float:
    """Engine time on the floor at which a pressure wave is half way through the venue."""
    return next(
        t for t in np.arange(_moment(mod, 0.8), _moment(mod, 0.99), 0.5)
        if 0.3 < (T0 + t) / mod["_WAVE_S"] % 1.0 < 0.5
    )


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Nine Fourths"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "glow", "waves"}
    assert meta["defaults"]["speed"] == 1.0
    assert all(0.0 <= v <= 1.0 for v in meta["defaults"].values())


def test_lit_body_has_dimension_nine_fourths():
    mod = _effect()["fn"].__globals__
    share = np.mean([mod["lit_share"](16, 1e9 + 977.0 * k) for k in range(8)], axis=0)
    # Of every 8 sub-blocks, 2^(9/4) stay lit at each scale, so the count of lit blocks grows by 9/4 in log2.
    growth = np.log2(8.0 * share / np.concatenate([[1.0], share[:-1]]))
    assert growth == pytest.approx(np.full(mod["LEVELS"], 9.0 / 4.0), abs=0.03)
    # The floor share is the paper's extremal case: three wires of length 3/4, each matrix keeping 2^(-1/4).
    assert (1.0 - mod["FLOOR_OPEN"]) ** 3 == pytest.approx(2.0 ** (-3.0 / 4.0))
    assert (1.0 - mod["START_OPEN"]) ** 3 == pytest.approx(7.0 / 8.0)  # Strassen: 7 products for 8 blocks


def test_story_bores_from_strassen_down_to_the_floor_and_stops():
    mod = _effect()["fn"].__globals__
    story = mod["story"]
    opens = np.array([story(T0 + _moment(mod, p))["open"] for p in np.linspace(0.1, 0.999, 60)])
    assert np.all(np.diff(opens, axis=0) >= -1e-12)  # tunnels only open during a descent
    assert opens[0] == pytest.approx(np.full(mod["LEVELS"], mod["START_OPEN"]), abs=2e-3)
    assert opens[-1] == pytest.approx(np.full(mod["LEVELS"], mod["FLOOR_OPEN"]), abs=1e-6)
    assert np.argmax(opens[:, 0] > 0.1) < np.argmax(opens[:, -1] > 0.1)  # the largest scale goes first
    # On the floor the drills stand still, and the next telling starts where this one stopped.
    rest, later = story(T0 + _moment(mod, 0.85)), story(T0 + _moment(mod, 0.97))
    assert rest["floor"] == 1.0 and np.array_equal(rest["phase"], later["phase"])
    step = (story(T0 + _moment(mod, 1.0) + 0.01)["phase"] - story(T0 + _moment(mod, 1.0) - 0.01)["phase"] + 0.5) % 1.0 - 0.5
    assert np.abs(step).max() < 1e-3
    assert story(T0 + _moment(mod, 0.4))["floor"] == 0.0


def test_empty_sparse_degenerate_and_stateless_inputs():
    meta = _effect()
    fn = meta["fn"]
    mod = fn.__globals__
    empty = np.zeros((0, 3), dtype=np.float32)
    assert fn(empty, 0.0, {}, EffectContext()).dtype == np.uint8
    out_empty = fn(empty, 0.0, {"_float32": True}, EffectContext())
    assert out_empty.shape == (0, 3) and out_empty.dtype == np.float32

    one = np.array([[0.1, 0.2, -0.3]], dtype=np.float32)
    three = np.array([[-0.5, 0.0, 0.2], [0.0, 0.3, -0.1], [0.6, -0.2, 0.4]], dtype=np.float32)
    same = np.full((60, 3), 0.25, dtype=np.float32)
    for pts in (one, three, same):
        for ts in (12.0, _moment(mod, 0.4), _floor_with_wave(mod)):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_follows_geometry_not_led_order_or_controllers():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    perm = np.random.default_rng(3).permutation(len(pts))
    for ts in (30.0, 410.0):
        base = fn(pts, ts, params, ctx)
        # The same LEDs in another order get the same light, and the cache keyed on geometry rebuilds for them.
        assert np.allclose(fn(pts[perm].copy(), ts, params, ctx), base[perm], atol=0.5)
        # The same LEDs on other controllers get the same light.
        other = _ctx(engine)
        other.controller_ids = list(reversed(ctx.controller_ids))
        assert np.array_equal(fn(pts, ts, params, other), base)
    # A different venue with the same LED count and bounds must not reuse the cached venue.
    moved = pts.copy()
    moved[100:900, 1] = moved[100:900, 1][::-1]
    assert not np.allclose(fn(moved, 30.0, params, ctx), fn(pts, 30.0, params, ctx), atol=4.0)
    assert np.allclose(fn(moved, 30.0, params, ctx), fn(moved, 30.0, params, _ctx(_engine())), atol=1e-3)


def test_no_layers_colour_changes_as_much_sideways_as_upward():
    meta = _effect()
    fn = meta["fn"]
    mod = fn.__globals__
    # A cube of points on a regular grid, so every pair one step apart is exactly upward or exactly sideways.
    g = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)
    pts = grid.reshape(-1, 3).copy()
    up, side_x, side_z = [], [], []
    for part in (0.2, 0.45, 0.6, 0.9):
        for telling in (1, 5, 9):
            rgb = fn(pts, _moment(mod, part, telling), {**meta["defaults"], "_float32": True}, None).reshape(16, 16, 16, 3)
            side_x.append(np.abs(np.diff(rgb, axis=0)).mean())
            up.append(np.abs(np.diff(rgb, axis=1)).mean())
            side_z.append(np.abs(np.diff(rgb, axis=2)).mean())
    ratio = 2.0 * np.mean(up) / (np.mean(side_x) + np.mean(side_z))
    assert 0.8 < ratio < 1.25


def test_look_dither_smoothness_latency_and_sliders():
    meta = _effect()
    fn = meta["fn"]
    mod = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    t_bore, t_wave = _moment(mod, 0.4), _floor_with_wave(mod)

    # Every LED stays lit, with bright matter and no dither-band values, and no frame steps too far.
    for ts in (20.0, 70.0, t_bore, t_wave, _moment(mod, 0.05), 735.0):
        rgb = fn(xyz, ts, params, ctx)
        assert float(rgb.max(axis=1).min()) >= 6.0
        assert float(np.percentile(rgb.max(axis=1), 97)) >= 150.0
        dither_pct = 100.0 * float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert dither_pct < KPI_GATES["low_dither_pct_lt"] and dither_pct == 0.0
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT
    # At the venue's 28 fps no more than 0.3% of the LEDs may step by more than 40/255 in one frame.
    for start in (t_bore, t_wave - 6.0, _moment(mod, 0.99)):
        prev = fn(xyz, start, params, ctx)
        for k in range(1, 28 * 12):
            cur = fn(xyz, start + k / 28.0, params, ctx)
            assert float((np.abs(cur - prev).max(axis=1) > 40.0).mean()) <= 0.003
            prev = cur

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    # The shared test machine is often loaded, so the bound is on the best of several runs.
    best_ms = min(
        float(np.median([_timed(fn, xyz, 40.0 + run * 9.0 + k * DT, params, ctx) for k in range(40)])) for run in range(5)
    )
    assert best_ms < 4.0

    # The unlock: while the boring runs the picture keeps changing. On the floor the matter holds still, and
    # only the pulses in the tunnels run.
    quiet = {**params, "waves": 0.0}
    moving = float(np.abs(fn(xyz, t_bore + 4.0, quiet, ctx) - fn(xyz, t_bore, quiet, ctx)).mean())
    rest, later = fn(xyz, t_wave, quiet, ctx), fn(xyz, t_wave + 0.5 * mod["_PULSE_S"], quiet, ctx)
    matter = rest[:, 0] > 2.0 * rest[:, 2]
    assert matter.mean() > 0.15
    still = float(np.abs(later - rest)[matter].mean())
    assert moving > 6.0 * max(still, 0.05)
    # Tunnels run far dimmer than matter, so compare each change with its own level.
    pulse = float(np.abs(later - rest)[~matter].mean()) / float(rest[~matter].mean())
    assert pulse > 1.5 * max(still, 0.05) / float(rest[matter].mean())
    # Block cores are amber while the boring runs and gold on the floor: more green in the warm LEDs. Coral faces
    # hold the mean down, so the step is smaller than the cores' own.
    def warm_green(rgb: np.ndarray) -> float:
        warm = rgb[rgb[:, 0] > 2.0 * rgb[:, 2]]
        return float((warm[:, 1] / warm[:, 0]).mean())

    assert warm_green(fn(xyz, t_wave, quiet, ctx)) > warm_green(fn(xyz, t_bore, quiet, ctx)) + 0.07
    # A wave moves tunnels only on the floor. The drill heads glow while the drills run and stay as embers after.
    assert not np.allclose(fn(xyz, t_wave, params, ctx), fn(xyz, t_wave, quiet, ctx), atol=4.0)
    assert np.array_equal(fn(xyz, t_bore, params, ctx), fn(xyz, t_bore, quiet, ctx))
    assert not np.allclose(fn(xyz, t_bore, {**params, "glow": 1.0}, ctx), fn(xyz, t_bore, {**params, "glow": 0.0}, ctx), atol=4.0)
    assert not np.array_equal(fn(xyz, t_wave, {**params, "glow": 1.0}, ctx), fn(xyz, t_wave, {**params, "glow": 0.0}, ctx))


def _timed(fn, xyz, ts, params, ctx) -> float:
    t0 = time.perf_counter()
    fn(xyz, ts, params, ctx)
    return (time.perf_counter() - t0) * 1000.0


def test_two_evenings_differ_and_a_restart_changes_nothing(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    def unit(v: np.ndarray) -> np.ndarray:
        return v.ravel() / np.linalg.norm(v)

    first = fn(xyz, 90.0, params, ctx)
    # Studio clears effect state when a controller drops or returns. The picture must not jump or rebuild then.
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)
    # The same engine time on evenings three and eleven days later shows another composition.
    for days in (3.0, 11.0):
        monkeypatch.setenv("LEDMAP_T0", str(T0 + days * 86400.0))
        later = fn(xyz, 90.0, params, ctx)
        assert float(unit(first) @ unit(later)) < 0.9
        assert float(np.abs(first - later).mean()) > 15.0


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
