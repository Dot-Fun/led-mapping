"""Tests for the four modes that won the blind contest of 2026-12-23."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_midsummer_synchrony import _sanctuary_ctx

from ledmap.engine.effects import load_custom_effects

CUSTOM_DIR = Path(__file__).resolve().parents[1] / "effects_custom"
MODES = ("crown_flash", "white_is_stillness", "slipped_solid", "burning_through")


@pytest.fixture(scope="module")
def effects():
    errs: dict[str, str] = {}
    out = load_custom_effects(CUSTOM_DIR, errors_out=errs)
    assert errs == {}
    return out


@pytest.mark.parametrize("mode", MODES)
def test_empty_and_degenerate_maps(effects, mode):
    fn = effects[f"custom:{mode}"]["fn"]
    assert fn(np.zeros((0, 3), np.float32), 0.0, {}, None).shape == (0, 3)
    for pts in (np.zeros((1, 3), np.float32), np.zeros((5, 3), np.float32)):
        rgb = fn(pts, 3.0, {}, None)
        assert rgb.dtype == np.uint8 and rgb.shape == pts.shape


@pytest.mark.parametrize("mode", MODES)
def test_light_is_smooth_bright_and_alive(effects, mode):
    xyz, ctx = _sanctuary_ctx()
    meta = effects[f"custom:{mode}"]
    params = {**meta["defaults"], "_float32": True}
    first = prev = meta["fn"](xyz, 0.0, params, ctx)
    for i in range(1, 105):
        rgb = meta["fn"](xyz, i / 52.0, params, ctx)
        assert np.isfinite(rgb).all() and rgb.min() >= 0.0 and rgb.max() <= 255.0
        step = np.abs(rgb - prev).max(axis=1)
        assert (step > 40.0).mean() < 0.003  # no light flashes or clicks
        prev = rgb
    assert (prev.max(axis=1) < 25.0).mean() < 0.05  # no dark holes
    assert np.abs(prev - first).max(axis=1).mean() > 15.0  # it visibly moves within two seconds


@pytest.mark.parametrize("mode", MODES)
def test_survives_map_change_and_time_jump(effects, mode):
    xyz, _ = _sanctuary_ctx()
    meta = effects[f"custom:{mode}"]
    params = {**meta["defaults"], "_float32": True}
    first = meta["fn"](xyz, 442334.0, params, None)
    assert np.isfinite(meta["fn"](xyz[:-200], 3.0, params, None)).all()
    np.testing.assert_allclose(meta["fn"](xyz, 442334.0, params, None), first, atol=1.0)
