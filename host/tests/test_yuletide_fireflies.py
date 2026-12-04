"""Unit, invariant, visual-physics, and integration tests for Yuletide Fireflies."""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer

REPO_ROOT = Path(__file__).resolve().parents[2]
CUSTOM_DIR = REPO_ROOT / "host" / "effects_custom"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_effect_preview as preview  # noqa: E402


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "yuletide_fireflies", CUSTOM_DIR / "yuletide_fireflies.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_courtyard() -> tuple[
    list[WLEDController], list[LEDDescriptor], Map3DResult
]:
    """Construct a CI-safe full-scale (~3,944 LED) synthetic courtyard scene."""
    specs = [
        ("ctrl-canopy-a", "PERL4 Canopy West", [550, 449]),
        ("ctrl-canopy-b", "AMMO6 Canopy North", [199, 648]),
        ("ctrl-canopy-c", "AMMO8 Canopy East", [448]),
        ("ctrl-canopy-d", "AMMO4 Outer Loop", [199]),
        ("ctrl-meadow", "AMMO15 Bell Tent", [160, 737]),
        ("ctrl-dense", "Art Space Dense", [272]),
        ("ctrl-stairs", "Stairs And Willow", [150, 99]),
        ("ctrl-edge", "AMMO2 Pathway", [32]),
    ]
    controllers: list[WLEDController] = []
    led_table: list[LEDDescriptor] = []
    mapped: list[MappedLED3D] = []
    gid = 0

    for cid, cname, buses in specs:
        total = sum(buses)
        controllers.append(
            WLEDController(
                id=cid,
                name=cname,
                ip="127.0.0.1",
                led_count=total,
                online=True,
                selected=True,
                bus_lengths=list(buses),
            )
        )
        for lidx in range(total):
            led_table.append(
                LEDDescriptor(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=lidx,
                )
            )
            if cid.startswith("ctrl-canopy"):
                drop = lidx // 25
                u = (lidx % 25) / 24.0
                y = (
                    0.45 - 0.85 * np.sin(np.pi * u)
                    if (drop % 2 == 0)
                    else -0.40 + 0.85 * np.sin(np.pi * u)
                )
                x = -0.65 + 0.10 * (drop % 14) + (0.25 if cid == "ctrl-canopy-a" else -0.1)
                z = -1.15 + 0.14 * (drop // 4)
            elif cid == "ctrl-meadow":
                if lidx < 160:
                    x = -0.25 + 0.85 * (lidx / 159.0)
                    y = -0.25
                    z = 0.6 + 0.7 * (lidx / 159.0)
                elif lidx < 620:
                    u = (lidx - 160) / 459.0
                    x = -0.35 + 0.25 * u
                    y = -0.20 + 0.22 * np.sin(u * 20.0)
                    z = 0.72 + 0.40 * u
                elif lidx < 795:
                    u = (lidx - 620) / 174.0
                    x = -0.7 + 1.8 * u
                    y = -0.35
                    z = -1.2 + 2.2 * np.sin(np.pi * u)
                else:
                    ang = 2.0 * np.pi * (lidx - 795) / max(1, total - 795)
                    x = -0.47 + 0.35 * np.cos(ang)
                    y = -0.34
                    z = -1.15 + 0.35 * np.sin(ang)
            elif cid == "ctrl-dense":
                u = lidx / max(1, total - 1)
                x = -0.97 + 0.03 * np.sin(u * 4.0 * np.pi)
                y = 0.12 + 0.24 * u
                z = 1.37
            elif cid == "ctrl-stairs":
                if lidx < 150:
                    u = lidx / 149.0
                    r = 0.28 * (1.0 - u)
                    ang = u * 8.0 * np.pi
                    x = -0.52 + r * np.cos(ang)
                    y = 0.0 + 0.58 * u
                    z = 2.55 + r * np.sin(ang)
                else:
                    u = (lidx - 150) / max(1, total - 151)
                    x = -0.77 + 0.92 * u
                    y = -0.08 + 0.80 * u
                    z = 3.02 + 0.38 * u
            else:
                u = lidx / max(1, total - 1)
                x = -0.23 + 0.88 * u
                y = -0.27 + 0.55 * np.sin(u * np.pi)
                z = -0.84 + 1.80 * u

            mapped.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=lidx,
                    x=float(x),
                    y=float(y),
                    z=float(z),
                    source="measured",
                )
            )
            gid += 1

    return controllers, led_table, Map3DResult(leds=mapped)


def _make_ctx(engine: EffectEngine, scene_name: str = "synthetic-courtyard") -> EffectContext:
    ctx_t = engine._ctx_template
    return EffectContext(
        scene_name=scene_name,
        xyz=ctx_t.xyz,
        controller_ids=ctx_t.controller_ids,
        controller_names=ctx_t.controller_names,
        led_indices=ctx_t.led_indices,
        global_ids=ctx_t.global_ids,
        bus_lengths=ctx_t.bus_lengths,
        masks_by_name=ctx_t.masks_by_name,
        masks_by_id=ctx_t.masks_by_id,
        state={},
        dt=1.0 / 38.0,
    )


def test_discovery_and_metadata() -> None:
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert errs == {}
    assert "custom:yuletide_fireflies" in effs
    meta = effs["custom:yuletide_fireflies"]
    assert meta["name"] == "Yuletide Fireflies"
    assert meta["wants_ctx"] is True
    expected_keys = {
        "speed",
        "swarm",
        "sync",
        "canopy",
        "canopy_height",
        "cycle_offset",
    }
    assert set(meta["defaults"].keys()) == expected_keys
    assert meta["defaults"]["speed"] == 1.0
    for val in meta["defaults"].values():
        assert 0.0 <= float(val) <= 1.0


def test_empty_single_degenerate_stateless_and_generic_scenes() -> None:
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:yuletide_fireflies"]
    fn = meta["fn"]

    ctx_empty = EffectContext(scene_name="empty", dt=0.026)
    out_u8 = fn(np.zeros((0, 3), dtype=np.float32), 0.0, {}, ctx_empty)
    assert out_u8.shape == (0, 3) and out_u8.dtype == np.uint8

    out_f32 = fn(np.zeros((0, 3), dtype=np.float32), 0.0, {"_float32": True}, ctx_empty)
    assert out_f32.shape == (0, 3) and out_f32.dtype == np.float32

    one_pt = np.array([[0.1, 0.2, -0.3]], dtype=np.float32)
    out_one = fn(one_pt, 12.0, dict(meta["defaults"]), None)
    assert out_one.shape == (1, 3) and out_one.dtype == np.uint8
    assert np.all(np.isfinite(out_one))

    three_pts = np.array(
        [[-0.5, 0.0, 0.2], [0.0, 0.3, -0.1], [0.6, -0.2, 0.4]], dtype=np.float32
    )
    out_three = fn(three_pts, 48.0, {**meta["defaults"], "_float32": True}, None)
    assert out_three.shape == (3, 3) and out_three.dtype == np.float32
    assert np.all(np.isfinite(out_three))

    same_pts = np.ones((60, 3), dtype=np.float32) * 0.25
    ctx_same = EffectContext(
        scene_name="degenerate",
        xyz=same_pts,
        controller_ids=["c0"] * 60,
        controller_names=["Generic"] * 60,
        led_indices=np.arange(60, dtype=np.int32),
        global_ids=np.arange(60, dtype=np.int32),
        bus_lengths={"c0": [60]},
        masks_by_name={"Generic": np.ones(60, dtype=bool)},
        masks_by_id={"c0": np.ones(60, dtype=bool)},
        dt=0.026,
    )
    out_same = fn(same_pts, 4.0, {**meta["defaults"], "_float32": True}, ctx_same)
    assert out_same.shape == (60, 3) and out_same.dtype == np.float32
    assert np.all(np.isfinite(out_same))

    rng = np.random.default_rng(77)
    pts = rng.uniform(-1.0, 1.0, size=(320, 3)).astype(np.float32)
    ctx_gen = EffectContext(
        scene_name="generic",
        xyz=pts,
        controller_ids=["c1"] * 320,
        controller_names=["GenericStrip"] * 320,
        led_indices=np.arange(320, dtype=np.int32),
        global_ids=np.arange(320, dtype=np.int32),
        bus_lengths={"c1": [320]},
        masks_by_name={"GenericStrip": np.ones(320, dtype=bool)},
        masks_by_id={"c1": np.ones(320, dtype=bool)},
        dt=0.026,
    )
    rgb_f32 = fn(pts, 25.0, {**meta["defaults"], "_float32": True}, ctx_gen)
    assert rgb_f32.shape == (320, 3) and rgb_f32.dtype == np.float32
    assert np.all(np.isfinite(rgb_f32))
    assert float(rgb_f32.min()) >= 0.0 and float(rgb_f32.max()) <= 255.0
    assert float(rgb_f32.std()) > 5.0


def test_topo_key_invalidation_equal_count_reordered_and_controller_swap() -> None:
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:yuletide_fireflies"]
    fn = meta["fn"]

    rng = np.random.default_rng(9)
    pts = rng.uniform(-1.0, 1.0, size=(120, 3)).astype(np.float32)
    cids_a = ["c-a"] * 60 + ["c-b"] * 60
    cids_b = ["c-b"] * 60 + ["c-a"] * 60
    names = ["StripA"] * 60 + ["StripB"] * 60

    state: dict = {}
    ctx_a = EffectContext(
        scene_name="swap-test",
        xyz=pts,
        controller_ids=cids_a,
        controller_names=names,
        led_indices=np.arange(120, dtype=np.int32),
        global_ids=np.arange(120, dtype=np.int32),
        bus_lengths={"c-a": [60], "c-b": [60]},
        masks_by_name={},
        masks_by_id={
            "c-a": np.array([c == "c-a" for c in cids_a], dtype=bool),
            "c-b": np.array([c == "c-b" for c in cids_a], dtype=bool),
        },
        state=state,
        dt=0.026,
    )
    _ = fn(pts, 10.0, dict(meta["defaults"]), ctx_a)
    key_a = state["topo_key"]

    # Reordered coordinates with identical length must produce a new cache key
    pts_rev = pts[::-1].copy()
    ctx_rev = EffectContext(
        scene_name="swap-test",
        xyz=pts_rev,
        controller_ids=cids_a,
        controller_names=names,
        led_indices=np.arange(120, dtype=np.int32),
        global_ids=np.arange(120, dtype=np.int32),
        bus_lengths={"c-a": [60], "c-b": [60]},
        masks_by_name={},
        masks_by_id=ctx_a.masks_by_id,
        state=state,
        dt=0.026,
    )
    _ = fn(pts_rev, 10.05, dict(meta["defaults"]), ctx_rev)
    assert state["topo_key"] != key_a

    # Same coordinates with swapped controller_ids must also invalidate the cache key
    _ = fn(pts, 10.10, dict(meta["defaults"]), ctx_a)
    key_restored = state["topo_key"]
    ctx_swap = EffectContext(
        scene_name="swap-test",
        xyz=pts,
        controller_ids=cids_b,
        controller_names=names,
        led_indices=np.arange(120, dtype=np.int32),
        global_ids=np.arange(120, dtype=np.int32),
        bus_lengths={"c-a": [60], "c-b": [60]},
        masks_by_name={},
        masks_by_id={
            "c-a": np.array([c == "c-a" for c in cids_b], dtype=bool),
            "c-b": np.array([c == "c-b" for c in cids_b], dtype=bool),
        },
        state=state,
        dt=0.026,
    )
    _ = fn(pts, 10.15, dict(meta["defaults"]), ctx_swap)
    assert state["topo_key"] != key_restored


def test_lower_green_warm_fireflies_and_concentrated_radii() -> None:
    mod = _load_module()
    # Chartreuse Midsummer firefly baseline was [0.62, 1.00, 0.06] (G/R = 1.613).
    # Yuletide shifts into warm honey-gold / amber with strictly lower green than red.
    for col in (mod._C_FIREFLY_BODY, mod._C_FIREFLY_WARM, mod._C_FIREFLY_CORE):
        r, g, b = float(col[0]), float(col[1]), float(col[2])
        assert r >= g > b
        assert (g / max(r, 1e-6)) < 1.0

    ctrls, table, map3d = _build_synthetic_courtyard()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="synthetic-courtyard", simulation_mode=True)
    ctx = _make_ctx(engine)

    # Run with canopy off so firefly swarm emissions are isolated in output RGB
    params = {**mod.DEFAULTS, "canopy": 0.0, "swarm": 1.0, "_float32": True}
    for k in range(30):
        rgb = mod.render(ctx.xyz, 22.0 + k * (1.0 / 38.0), params, ctx)

    # Bright firefly emissions (warm LEDs excluding cobalt frost meadow) read honey-amber (R > G > B)
    warm_bright = (rgb.max(axis=1) > 80.0) & (rgb[:, 0] > rgb[:, 2] + 15.0)
    assert int(warm_bright.sum()) >= 15
    assert float(rgb[warm_bright, 0].mean()) > float(rgb[warm_bright, 1].mean())

    # Tight concentrated spatial kernel (sigma < 0.03 * span)
    inv_2s2 = ctx.state["inv_2s2"]
    sigma = float(np.sqrt(1.0 / (2.0 * np.mean(inv_2s2))))
    assert sigma < 0.025 * ctx.state["scene_span"]


def test_christmas_canopy_above_fireflies_epochs_and_perf() -> None:
    effs = load_custom_effects(CUSTOM_DIR, scope="custom")
    meta = effs["custom:yuletide_fireflies"]
    fn = meta["fn"]

    ctrls, table, map3d = _build_synthetic_courtyard()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="synthetic-courtyard", simulation_mode=True)
    ctx = _make_ctx(engine)
    params = {**meta["defaults"], "_float32": True}

    dt_38 = 1.0 / 38.0
    # Warm state cleanly first, then check multi-chapter epochs across continuous 38 FPS steps
    _ = fn(ctx.xyz, 20.0, params, ctx)
    epoch_times = [20.0, 135.0, 355.0, 600.0]
    epoch_frames = []
    for ts in epoch_times:
        _ = fn(ctx.xyz, ts, params, ctx)
        _ = fn(ctx.xyz, ts + dt_38, params, ctx)
        rgb = fn(ctx.xyz, ts + 2.0 * dt_38, params, ctx)
        rgb_next = fn(ctx.xyz, ts + 3.0 * dt_38, params, ctx)
        assert rgb.shape == (len(ctx.xyz), 3) and rgb.dtype == np.float32
        assert np.all(np.isfinite(rgb))
        assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 255.0

        # Anti-chatter gate suppresses weak sub-floor wash even on uniform synthetic meshes
        # (real scene gate 20.55% < 25.0% is locked by scripts/render_effect_preview.py --strict-gates)
        low_dither_frac = float(((rgb > 0.01) & (rgb < 6.0)).any(axis=1).mean())
        assert low_dither_frac < float(preview.KPI_GATES["low_dither_pct_lt"]) / 100.0 + 0.05

        step_p99 = float(np.percentile(np.abs(rgb_next - rgb), 99))
        assert step_p99 <= float(preview.KPI_GATES["temporal_p99_255_le"])
        epoch_frames.append(rgb)

    # Chapters remain visually distinct across time
    assert not np.allclose(epoch_frames[0], epoch_frames[1], atol=15.0)
    assert not np.allclose(epoch_frames[1], epoch_frames[2], atol=15.0)
    assert not np.allclose(epoch_frames[2], epoch_frames[3], atol=15.0)

    # Upper Christmas canopy shows crisp emerald pine + ruby crimson clusters above meadow
    y01 = ctx.state["y01"]
    upper = y01 >= 0.68
    up_rgb = epoch_frames[1][upper]
    spruce_count = int(np.sum((up_rgb[:, 1] > up_rgb[:, 0] + 25.0) & (up_rgb[:, 1] > 40.0)))
    ruby_count = int(np.sum((up_rgb[:, 0] > up_rgb[:, 1] + 30.0) & (up_rgb[:, 0] > 40.0)))
    assert spruce_count > 100
    assert ruby_count > 60

    # Art Space dense area obeys luminaire density guard
    art_rgb = epoch_frames[1][ctx.state["art_idxs"]] / 255.0
    art_luma = 0.2126 * art_rgb[:, 0] + 0.7152 * art_rgb[:, 1] + 0.0722 * art_rgb[:, 2]
    assert float(np.mean(art_luma)) <= float(preview.KPI_GATES["art_space_mean_luma_le"])
    assert float(np.mean(art_luma > 0.95)) < float(preview.KPI_GATES["art_space_clip_pct_lt"]) / 100.0

    # Long-horizon float64 phase reduction stays smooth & alive over 10^7 seconds
    for t_big in (3600.0, 109036.135, 10_000_000.0):
        f0 = fn(ctx.xyz, t_big, params, ctx)
        f1 = fn(ctx.xyz, t_big + dt_38, params, ctx)
        f2 = fn(ctx.xyz, t_big + 2.0 * dt_38, params, ctx)
        assert np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))
        assert float(np.percentile(np.abs(f2 - f1), 99)) <= float(preview.KPI_GATES["temporal_p99_255_le"])

    # Real-time performance headroom against preview KPI gate
    bench_ms = []
    for k in range(60):
        t0 = time.perf_counter()
        _ = fn(ctx.xyz, 40.0 + k * dt_38, params, ctx)
        bench_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(bench_ms)) < float(preview.KPI_GATES["render_ms_median_lt"])

    # Slider responsiveness: canopy amplitude, canopy_height elevation, and swarm density
    c_off = fn(ctx.xyz, 135.0, {**params, "canopy": 0.0}, ctx)
    c_on = fn(ctx.xyz, 135.0, {**params, "canopy": 1.0}, ctx)
    assert not np.allclose(c_off, c_on, atol=20.0)

    h_low = fn(ctx.xyz, 135.0, {**params, "canopy_height": 0.2}, ctx)
    h_high = fn(ctx.xyz, 135.0, {**params, "canopy_height": 0.85}, ctx)
    assert not np.allclose(h_low, h_high, atol=15.0)

    s_low = fn(ctx.xyz, 50.0, {**params, "swarm": 0.0, "canopy": 0.0}, ctx)
    s_high = fn(ctx.xyz, 50.0, {**params, "swarm": 1.0, "canopy": 0.0}, ctx)
    assert float(s_high.sum()) > float(s_low.sum())


def test_effect_engine_integration() -> None:
    ctrls, table, map3d = _build_synthetic_courtyard()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.set_scene(ctrls, table, map3d, scene_name="synthetic-courtyard", simulation_mode=True)
    engine.update_live(effect_id="custom:yuletide_fireflies")

    st0 = engine.sim_control("reset")
    assert st0["effect_errors"] == {}
    rgb0 = engine.render_once(10.0, dt=0.026)
    rgb1 = engine.render_once(42.0, dt=0.026)
    assert rgb0.shape == (len(table), 3) and rgb0.dtype == np.uint8
    assert not np.array_equal(rgb0, rgb1)
    assert engine.effect_errors() == {}
