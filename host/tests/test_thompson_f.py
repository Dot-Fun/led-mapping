"""Tests for Thompson's Doubling, a disc of rings in whole strands that divides in two across the venue."""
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

EFFECT_ID = "custom:thompson_f"
FPS = 28.0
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


def _ctx(engine: EffectEngine, order: np.ndarray | None = None) -> EffectContext:
    tpl = engine._ctx_template
    pick = np.arange(len(tpl.xyz)) if order is None else order
    return EffectContext(
        scene_name="generic", xyz=np.asarray(tpl.xyz)[pick], controller_ids=[tpl.controller_ids[i] for i in pick],
        controller_names=[tpl.controller_names[i] for i in pick], led_indices=np.asarray(tpl.led_indices)[pick],
        global_ids=np.asarray(tpl.global_ids)[pick], bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name, masks_by_id=tpl.masks_by_id, state={}, dt=DT,
    )


def _magenta(rgb: np.ndarray) -> int:
    """LEDs lit magenta: red and blue both bright, green far below them. A moving copy is blurred and dimmer."""
    return int(((rgb[:, 0] > 90.0) & (rgb[:, 2] > 120.0) & (rgb[:, 1] < 0.2 * np.minimum(rgb[:, 0], rgb[:, 2]))).sum())


def test_discovery_and_metadata():
    meta = _effect()
    assert meta["name"] == "Thompson's Doubling"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "doubling", "spectrum"}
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
        for ts in (12.0, 150.0, 1.0e7):
            out_u8 = fn(pts, ts, dict(meta["defaults"]), None)
            out_f32 = fn(pts, ts, {**meta["defaults"], "_float32": True}, EffectContext(xyz=pts))
            assert out_u8.shape == (len(pts), 3) and out_u8.dtype == np.uint8
            assert out_f32.dtype == np.float32 and np.all(np.isfinite(out_f32))
            assert float(out_f32.min()) >= 0.0 and float(out_f32.max()) <= 255.0
            assert np.array_equal(out_u8, np.rint(out_f32).astype(np.uint8))


def test_picture_depends_on_position_only():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    engine = _engine()
    ctx = _ctx(engine)
    pts = np.asarray(ctx.xyz, dtype=np.float32)
    base = fn(pts, 150.0, params, ctx)
    # The same LEDs handed over in another order, or wired in another order, get the same light.
    perm = np.random.default_rng(3).permutation(len(pts))
    shuffled = _ctx(engine, perm)
    assert np.allclose(fn(np.asarray(shuffled.xyz, dtype=np.float32), 150.0, params, shuffled), base[perm], atol=0.5)
    rewired = _ctx(engine)
    rewired.led_indices = np.asarray(ctx.led_indices)[::-1].copy()
    assert np.allclose(fn(pts, 150.0, params, rewired), base, atol=0.5)
    # Every LED of a strand stands at one plan position, so a strand is one colour from top to bottom.
    strand = slice(0, 25)
    assert float(np.ptp(base[strand], axis=0).max()) < 10.0
    # A different venue with the same LED count and wires must not reuse the cached density.
    moved = pts.copy()
    moved[100:900] *= 0.2
    first = fn(moved, 150.0, params, ctx)
    meta["fn"].__globals__["_LIVE"].clear()
    assert np.allclose(fn(moved, 150.0, params, _ctx(engine)), first, atol=1e-3)
    assert not np.allclose(first, base, atol=10.0)


def test_look_dither_timelessness_latency_and_sliders(monkeypatch):
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}

    # The ground is lit and the form is bright: under a tenth of the LEDs below a tenth of full drive, a mean
    # drive of 0.3 or more, and a 95th percentile of 0.7 or more (0.75 or more on the venue). No channel rests in the dither band.
    for ts in (20.0, 70.0, 150.0, 200.0, 384.0, 600.0, 735.0):
        rgb = fn(xyz, ts, params, ctx)
        drive = rgb.max(axis=1) / 255.0
        assert float(drive.min()) >= 6.0 / 255.0
        assert float((drive < 0.1).mean()) < 0.1
        assert float(drive.mean()) >= 0.3 and float(np.percentile(drive, 95)) >= 0.7
        assert not ((rgb > 0.01) & (rgb < 6.0)).any()
        assert _magenta(rgb) >= 20
        step = np.abs(fn(xyz, ts + DT, params, ctx) - rgb)
        assert float(np.percentile(step, 99)) <= TEMPORAL_LIMIT

    # Months of uptime: finite, smooth, and not a repeat of the first minute.
    for t_big in (3600.0, 109036.135, 10_000_000.0, 1.8e9):
        f1, f2 = fn(xyz, t_big, params, ctx), fn(xyz, t_big + DT, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= TEMPORAL_LIMIT
    assert not np.allclose(fn(xyz, 70.0, params, ctx), fn(xyz, 10_000_000.0, params, ctx), atol=10.0)

    best_ms = min(_median_ms(fn, xyz, params, ctx) for _ in range(5))  # best of several runs: the machine is shared
    assert best_ms < 4.0

    # Spectrum folds every daughter back into magenta. Doubling 0 keeps one disc. Speed 0 holds.
    folded = fn(xyz, 200.0, {**params, "spectrum": 0.0}, ctx)
    green = fn(xyz, 200.0, params, ctx)
    assert float(folded[:, 1].mean()) < 0.25 * float(folded[:, 0].mean())
    assert float(green[:, 1].mean()) > float(green[:, 0].mean())
    assert any(not np.allclose(fn(xyz, ts, {**params, "doubling": 0.0}, ctx), fn(xyz, ts, params, ctx), atol=10.0) for ts in (60.0, 120.0, 180.0))
    assert np.array_equal(fn(xyz, 50.0, {**params, "speed": 0.0}, ctx), fn(xyz, 90.0, {**params, "speed": 0.0}, ctx))

    # The same engine times on evenings days apart: other places, other hues.
    evenings = []
    for day in (0.0, 3.0):
        monkeypatch.setenv("LEDMAP_T0", repr(1.8e9 + day * DAY))
        evenings.append(fn(xyz, 90.0, params, ctx))
    assert not np.allclose(evenings[0], evenings[1], atol=10.0)

    # Unpinned, the clock is wall time, so a restart of the engine clock does not replay the last run.
    monkeypatch.delenv("LEDMAP_T0")
    monkeypatch.setattr(time, "time", lambda: 1.9e9)
    fn(xyz, 0.0, params, ctx)
    first = fn(xyz, 90.0, params, ctx)
    # Studio clears effect state when a controller drops or returns. The picture must not jump or rebuild then.
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 5.0)
    assert np.array_equal(fn(xyz, 90.0, params, _ctx(_engine())), first)
    monkeypatch.setattr(time, "time", lambda: 1.9e9 + 7777.0)
    fn(xyz, 0.0, params, ctx)
    assert not np.allclose(fn(xyz, 90.0, params, ctx), first, atol=10.0)


def _median_ms(fn, xyz, params, ctx) -> float:
    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        fn(xyz, 40.0 + k * DT, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(bench_ms))


def test_no_frame_jumps_through_whole_steps_and_a_doubling():
    meta = _effect()
    fn = meta["fn"]
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    # Four minutes holds 24 whole steps of the rings and 14 divisions of the disc.
    prev = fn(xyz, 0.0, params, ctx)
    means = []
    for k in range(1, int(240 * FPS)):
        cur = fn(xyz, k * DT, params, ctx)
        assert float((np.abs(cur - prev).max(axis=1) > 40.0).mean()) <= 0.003, f"jump at {k * DT:.2f} s"
        means.append(float(cur.mean()))
        prev = cur
    assert min(means) > 0.8 * max(means)  # no dimming for an event, and no swing in unison


def test_the_disc_becomes_two_copies_and_one_is_lost():
    meta = _effect()
    fn = meta["fn"]
    mod = fn.__globals__
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    params = {**meta["defaults"], "_float32": True}
    venue = mod["_venue"](xyz)
    gen_s, rim = mod["_GEN_S"], venue["rim"]
    start = (np.floor(mod["_EXTRAS"].show_time(0.0) / gen_s) + 2.0) * gen_s - mod["_EXTRAS"].show_time(0.0)

    def copies(share: float, doubling: float = 1.0):
        return mod["_sources"](venue, mod["_EXTRAS"].show_time(start + share * gen_s), doubling)[0]

    # Before the split there is one disc at full scale. In the hold there are two at 1/phi of it, well apart.
    (a, rim_a, _), (b, rim_b, weight_b) = copies(0.1)
    assert np.allclose(a, b) and rim_a == rim_b == rim
    (a, rim_a, _), (b, rim_b, weight_b) = copies(0.5)
    assert weight_b == 1.0 and abs(rim_a / rim - 1.0 / mod["_PHI"]) < 1e-6 and abs(rim_b - rim_a) < 1e-6
    assert float(np.hypot(*(a - b))) > 0.5 * rim
    # By the end the loser is gone and the survivor is whole again. Without doubling there is never a second copy.
    (_, rim_end, _), (_, _, weight_end) = copies(0.97)
    assert weight_end == 0.0 and abs(rim_end - rim) < 1e-6
    assert all(c[1][2] == 0.0 for c in (copies(k / 10.0, 0.0) for k in range(10)))
    # In the hold a seam of blue ground divides the two copies.
    rgb = fn(xyz, start + 0.5 * gen_s, params, ctx)
    plan = venue["plan"]
    gap = np.abs(np.hypot(*(plan - a).T) - np.hypot(*(plan - b).T))
    seam = rgb[gap < 0.02]
    assert len(seam) and float(np.median(seam[:, 2])) > 2.0 * float(np.median(seam[:, 1]))


def test_renders_with_neutral_extras_and_without_wire_data():
    meta = _effect()
    fn = meta["fn"]
    params = {**meta["defaults"], "_float32": True}
    ctx = _ctx(_engine())
    xyz = ctx.xyz
    # No project file (the fixture removes it): the picture is complete, since it needs only positions.
    full = fn(xyz, 150.0, params, ctx)
    assert np.all(np.isfinite(full)) and float(full.max(axis=1).min()) >= 6.0 and _magenta(full) >= 20
    # No controller or index arrays: every LED is still lit.
    bare = fn(xyz, 150.0, params, EffectContext(xyz=xyz))
    assert np.all(np.isfinite(bare)) and float(bare.max(axis=1).min()) >= 6.0 and _magenta(bare) >= 20


def test_effect_engine_integration():
    engine = _engine()
    engine.update_live(effect_id=EFFECT_ID)
    assert engine.sim_control("reset")["effect_errors"] == {}
    rgb0 = engine.render_once(8.0, dt=0.033)
    rgb1 = engine.render_once(42.0, dt=0.033)
    assert rgb0.shape == (2300, 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
