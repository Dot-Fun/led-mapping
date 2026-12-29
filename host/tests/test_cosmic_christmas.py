"""Unit tests for the Cosmic Christmas 3D volumetric shader."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADER_PATH = REPO_ROOT / "host" / "effects_custom" / "cosmic_christmas.py"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_shader():
    if str(SHADER_PATH.parent) not in sys.path:
        sys.path.insert(0, str(SHADER_PATH.parent))
    spec = importlib.util.spec_from_file_location("cosmic_christmas", SHADER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_kpi_gates() -> dict:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import render_effect_preview as r  # type: ignore

    return r.KPI_GATES


def _make_ctx(xyz: np.ndarray, controller_ids: list[str] | None = None) -> SimpleNamespace:
    n = len(xyz)
    cids = controller_ids if controller_ids is not None else ["ctrl_a"] * n
    return SimpleNamespace(
        scene_name="synthetic",
        xyz=xyz,
        controller_ids=cids,
        controller_names=cids,
        led_indices=np.arange(n, dtype=np.int32),
        global_ids=np.arange(n, dtype=np.int32),
        bus_lengths={},
        masks_by_name={},
        masks_by_id={},
        state={},
        dt=1.0 / 60.0,
    )


def _synthetic_scene(n: int = 360, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32)


def test_discovery_and_defaults():
    mod = _load_shader()
    assert mod.NAME == "Cosmic Christmas"
    assert isinstance(mod.DESCRIPTION, str) and len(mod.DESCRIPTION) > 20
    assert mod.DEFAULTS["speed"] == 1.0
    assert mod.DEFAULTS["album_chapter"] == 0.0
    for k, v in mod.DEFAULTS.items():
        assert isinstance(v, (int, float))
        assert 0.0 <= float(v) <= 1.0, f"Slider {k}={v} must stay in [0, 1]"


@pytest.mark.parametrize("count", [0, 1, 3])
def test_edge_counts_and_zero_span(count: int, monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = np.zeros((count, 3), dtype=np.float32)
    out_u8 = mod.render(xyz, 1.5, dict(mod.DEFAULTS), ctx=None)
    assert out_u8.shape == (count, 3)
    assert out_u8.dtype == np.uint8

    out_f32 = mod.render(xyz, 1.5, dict(mod.DEFAULTS, _float32=True), ctx=None)
    assert out_f32.shape == (count, 3)
    assert out_f32.dtype == np.float32
    assert np.all(np.isfinite(out_f32))


def test_cache_collision_safety(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = _synthetic_scene(60, seed=11)
    ctx = _make_ctx(xyz, ["c0"] * 60)

    out1 = mod.render(xyz, 5.0, dict(mod.DEFAULTS, _float32=True), ctx)
    key1 = ctx.state["cosmic_christmas_topo"][0]

    # Swap two interior points while preserving identical bounding box
    xyz_swap = xyz.copy()
    xyz_swap[10], xyz_swap[25] = xyz_swap[25].copy(), xyz_swap[10].copy()
    out2 = mod.render(xyz_swap, 5.0, dict(mod.DEFAULTS, _float32=True), ctx)
    key2 = ctx.state["cosmic_christmas_topo"][0]
    assert key1 != key2
    assert not np.allclose(out1, out2)

    # Reassign controller_ids with identical xyz
    ctx.controller_ids = ["c1"] * 60
    mod.render(xyz_swap, 5.0, dict(mod.DEFAULTS, _float32=True), ctx)
    key3 = ctx.state["cosmic_christmas_topo"][0]
    assert key3 != key2


def test_float32_vs_uint8_and_low_dither(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    kpi = _load_kpi_gates()
    xyz = _synthetic_scene(600, seed=19)
    ctx = _make_ctx(xyz)

    f32 = mod.render(xyz, 42.0, dict(mod.DEFAULTS, _float32=True), ctx)
    u8 = mod.render(xyz, 42.0, dict(mod.DEFAULTS), ctx)

    assert f32.dtype == np.float32 and u8.dtype == np.uint8
    assert np.allclose(np.rint(f32), u8.astype(np.float32), atol=1.0)
    assert float(f32.min()) >= 0.0 and float(f32.max()) <= 255.0

    # Check low-bit dither band (max channel in [1, 12])
    peak = np.max(u8, axis=1)
    low_dither_pct = 100.0 * float(np.mean((peak >= 1) & (peak <= 12)))
    assert low_dither_pct < kpi["low_dither_pct_lt"]


def test_music_silent_parity_active_motion_and_return_to_silence(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = _synthetic_scene(400, seed=23)
    ctx = _make_ctx(xyz)

    base = mod.render(xyz, 18.5, dict(mod.DEFAULTS, _float32=True), ctx)
    zero_music = mod.render(
        xyz,
        18.5,
        dict(mod.DEFAULTS, _float32=True, _music=(0.0, 0.0, 0.0), _music_tail=(0.0, 0.0, 0.0)),
        ctx,
    )
    assert np.allclose(base, zero_music, atol=1e-5)

    active = mod.render(
        xyz,
        18.5,
        dict(mod.DEFAULTS, _float32=True, _music=(0.85, 0.70, 0.80), _music_tail=(0.65, 0.55, 0.60)),
        ctx,
    )
    diff = float(np.mean(np.abs(active - base)))
    assert diff > 2.0, f"Expected visible spatial movement with active music, got mean diff {diff}"

    # Return to silence at the same phase has zero jump/hysteresis
    back_to_silent = mod.render(
        xyz,
        18.5,
        dict(mod.DEFAULTS, _float32=True, _music=(0.0, 0.0, 0.0), _music_tail=(0.0, 0.0, 0.0)),
        ctx,
    )
    assert np.allclose(base, back_to_silent, atol=1e-5)


def test_long_horizon_non_repeating_and_continuity(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = _synthetic_scene(300, seed=31)
    ctx = _make_ctx(xyz)

    # Multi-month timestamp stays finite and smooth at 60 FPS
    t_far = 86400.0 * 180.0 + 12.345
    f0 = mod.render(xyz, t_far, dict(mod.DEFAULTS, _float32=True), ctx)
    f1 = mod.render(xyz, t_far + 1.0 / 60.0, dict(mod.DEFAULTS, _float32=True), ctx)
    assert np.all(np.isfinite(f0)) and np.all(np.isfinite(f1))
    p99_step = float(np.percentile(np.abs(f1 - f0), 99))
    assert p99_step < 14.0, f"Expected smooth 60 FPS step at long horizon, got p99={p99_step}"

    # Two widely separated moments must not repeat
    f_later = mod.render(xyz, t_far + 140.0, dict(mod.DEFAULTS, _float32=True), ctx)
    assert not np.allclose(f0, f_later, atol=5.0)


@pytest.mark.parametrize("chapter", [0.01, 0.505, 1.0])
def test_no_light_snaps_between_adjacent_instants(chapter: float, monkeypatch):
    """Over 1 ms every light barely moves, also where the slow rotations pass a full turn."""
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = _synthetic_scene(3000, seed=53)
    ctx = _make_ctx(xyz)
    p = dict(mod.DEFAULTS, _float32=True, album_chapter=chapter)

    turns = [k * 2.0 * np.pi / rate for rate in (0.2131, 0.3571) for k in (1, 2, 3)]
    for t in [*turns, *np.linspace(1.0, 60.0, 30)]:
        before = mod.render(xyz, t - 0.0005, p, ctx)
        after = mod.render(xyz, t + 0.0005, p, ctx)
        step = float(np.abs(after - before).max())
        assert step < 5.0, f"A light snapped by {step:.0f}/255 at t={t:.2f}s"


def test_slider_sweeps(monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    mod = _load_shader()
    xyz = _synthetic_scene(240, seed=41)
    ctx = _make_ctx(xyz)

    for key in ("shooting_stars", "glitter", "cosmic_depth", "warmth", "album_chapter"):
        for val in (0.0, 0.5, 1.0):
            p = dict(mod.DEFAULTS, _float32=True)
            p[key] = val
            out = mod.render(xyz, 25.0, p, ctx)
            assert out.shape == (240, 3)
            assert np.all(np.isfinite(out))


def test_effect_engine_integration(tmp_path, monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    from unittest.mock import MagicMock
    from ledmap.engine.runner import EffectEngine, load_custom_effects

    errs: dict[str, str] = {}
    effs = load_custom_effects(SHADER_PATH.parent, scope="custom", errors_out=errs)
    assert errs == {}
    assert "custom:cosmic_christmas" in effs
    assert effs["custom:cosmic_christmas"]["wants_ctx"] is True

    engine = EffectEngine(ddp=MagicMock(), custom_dir=SHADER_PATH.parent)
    effects = {e["id"]: e for e in engine.list_effects()}
    assert "custom:cosmic_christmas" in effects
    assert engine.effect_errors().get("custom:cosmic_christmas") is None
