"""Tests for the scan data helper that custom modes share."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from ledmap.engine.effects import EffectContext

HELPER = Path(__file__).resolve().parents[1] / "effects_custom" / "_scene_extras.py"


def _helper():
    spec = importlib.util.spec_from_file_location("scene_extras_under_test", HELPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scene_extras_aligns_scan_data_to_ctx_and_falls_back(tmp_path, monkeypatch):
    project = {
        "controllers": [],
        "rounds": [{"round_id": "round_001"}, {"round_id": "round_002"}],
        "valid_from_round": {"7": 2},
        "map_3d": {
            "leds": [
                {"global_id": 7, "source": "interpolated", "confidence": 0.25, "views_count": 1},
                {"global_id": 3, "source": "measured", "confidence": 0.75, "views_count": 4},
                {"global_id": 5, "source": "unmapped"},
            ],
            "cameras": [{"position": [1, 2, 3], "look_dir": [0, 0, -1], "round_id": "round_002"}],
        },
    }
    src = tmp_path / "project.json"
    src.write_text(json.dumps(project))
    monkeypatch.setenv("LEDMAP_SCENE_JSON", str(src))
    mod = _helper()
    ctx = EffectContext(scene_name="t", xyz=np.zeros((3, 3), np.float32), global_ids=np.array([3, 7, 99], np.int32))

    assert mod.scene_extras(None)["real"] is False
    extras = mod.scene_extras(ctx)

    assert extras["real"] and extras["token"]
    np.testing.assert_allclose(extras["confidence"], [0.75, 0.25, 1.0])  # LED 99 is not in the map: neutral value
    np.testing.assert_array_equal(extras["measured"], [True, False, True])
    np.testing.assert_allclose(extras["scan_round"], [0, 2, 0])
    assert not any(k.startswith("cam") for k in extras)  # no camera poses: modes must not aim at a viewpoint
    assert extras["n_rounds"] == 2


def test_show_time_follows_pinned_clock_and_survives_engine_restart(monkeypatch):
    mod = _helper()
    monkeypatch.setenv("LEDMAP_T0", "1000")
    assert mod.show_time(5.0) == 1005.0
    monkeypatch.delenv("LEDMAP_T0")
    a = mod.show_time(50.0)
    b = mod.show_time(0.5)  # the engine clock restarted
    assert abs(a - time.time()) < 1.0 and abs(b - time.time()) < 1.0
