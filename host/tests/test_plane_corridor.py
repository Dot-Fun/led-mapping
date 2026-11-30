"""Unit and API tests for Parallel Planes 3D corridor shader and saved scene presets."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ledmap.api import server
from ledmap.engine.effects import EffectContext
from ledmap.engine.plane_corridor import (
    PLANE_ANIMATIONS,
    build_corridor_lanes,
    effect_plane_corridor,
)
from ledmap.models import ProjectData, StudioSettings
from ledmap.storage import ProjectStore


def _make_u_draped_tree() -> tuple[np.ndarray, EffectContext]:
    """Build a synthetic wire draping down (y: 1 -> 0), around a U-turn (y: 0), and back up (y: 0 -> 1)."""
    # Drop 1: idx 0..19 (y goes +1.0 -> 0.0)
    # U-turn: idx 20..25 (y sits at -0.15..-0.20, below Plane B!)
    # Drop 2: idx 26..45 (y goes 0.0 -> +1.0)
    ys = np.concatenate(
        [
            np.linspace(1.0, 0.05, 20),
            np.array([-0.12, -0.18, -0.22, -0.22, -0.18, -0.12]),
            np.linspace(0.05, 1.0, 20),
        ]
    ).astype(np.float32)
    n = len(ys)
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz[:, 1] = ys
    xyz[26:, 0] = 0.4

    ctx = EffectContext(
        scene_name="test-tree",
        xyz=xyz,
        controller_ids=["tree"] * n,
        controller_names=["PERL4"] * n,
        led_indices=np.arange(n, dtype=np.int32),
        global_ids=np.arange(n, dtype=np.int32),
        bus_lengths={"tree": [n]},
        masks_by_name={"PERL4": np.ones(n, dtype=bool)},
        masks_by_id={"tree": np.ones(n, dtype=bool)},
        state={},
        dt=0.033,
    )
    return xyz, ctx


def test_corridor_clips_u_turn_and_splits_discrete_lanes() -> None:
    xyz, ctx = _make_u_draped_tree()
    normal = np.array([0.0, -1.0, 0.0], dtype=np.float32)  # Top (+Y) -> Bottom (-Y)
    # Plane A at y = +1.0 -> dot(p, -y) = -1.0; Plane B at y = 0.0 -> dot(p, -y) = 0.0
    lanes = build_corridor_lanes(xyz, ctx, normal, d_start=-1.0, d_end=0.0, controller_ids=[])
    assert lanes["num_lanes"] == 2
    # Bottom U-turn (indices 20..25, y < 0) must be outside the corridor (lane_id == -1)
    assert np.all(lanes["lane_id"][20:26] == -1)
    assert len(set(lanes["lane_id"][:20])) == 1 and lanes["lane_id"][0] >= 0
    assert len(set(lanes["lane_id"][26:])) == 1 and lanes["lane_id"][26] != lanes["lane_id"][0]

    # Preview planes mode: Plane A (idx 0, y=+1.0) glows cyan, Plane B edge (idx 19, y=0.05) glows coral, U-turn is OFF
    prev_rgb = effect_plane_corridor(
        xyz,
        0.5,
        {
            "normal": [0.0, -1.0, 0.0],
            "d_start": -1.0,
            "d_end": 0.0,
            "clip_outside": True,
            "preview_planes": True,
        },
        ctx,
    )
    assert prev_rgb.shape == (len(xyz), 3)
    assert int(prev_rgb[0, 2]) > 200 and int(prev_rgb[0, 1]) > 180 and int(prev_rgb[0, 0]) < 40  # Cyan at Plane A
    assert int(prev_rgb[19, 0]) > 120 and int(prev_rgb[19, 2]) < 80  # Coral near Plane B
    assert np.all(prev_rgb[21:25] == 0)  # Bottom U-turn strictly dark


def test_all_six_plane_animations_fast_and_valid() -> None:
    rng = np.random.default_rng(7)
    n = 2000
    xyz = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    ctx = EffectContext(
        scene_name="bench",
        xyz=xyz,
        controller_ids=["c1"] * n,
        controller_names=["PERL4"] * n,
        led_indices=np.arange(n, dtype=np.int32),
        global_ids=np.arange(n, dtype=np.int32),
        bus_lengths={"c1": [n]},
        masks_by_name={"PERL4": np.ones(n, dtype=bool)},
        masks_by_id={"c1": np.ones(n, dtype=bool)},
        state={},
        dt=0.033,
    )

    for anim in PLANE_ANIMATIONS:
        params = {
            "normal": [0.0, -1.0, 0.0],
            "d_start": -0.8,
            "d_end": 0.6,
            "clip_outside": True,
            "animation": anim,
            "density": 0.8,
        }
        # Warmup build
        rgb = effect_plane_corridor(xyz, 0.1, params, ctx)
        assert rgb.shape == (n, 3) and rgb.dtype == np.uint8
        # Steady-state frame speed check
        t0 = time.perf_counter()
        rgb2 = effect_plane_corridor(xyz, 0.2, params, ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert rgb2.shape == (n, 3)
        assert elapsed_ms < 25.0, f"{anim} took {elapsed_ms:.2f}ms"
        # Clipped LEDs (y < -0.6 => dot(p, -y) > 0.6) must be strictly dark
        outside = xyz[:, 1] < -0.62
        assert np.all(rgb2[outside] == 0)


def test_plane_presets_api_crud_and_activate(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path)
    proj = ProjectData(name="flipside-camp", created_at=time.time(), locked=True)
    store.save(proj)
    settings = StudioSettings(active_project="flipside-camp")
    store.save_studio_settings(settings)

    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "studio_settings", settings)

    client = TestClient(server.app)

    # Saving & loading presets works even on a locked scene!
    r_save = client.post(
        "/api/plane-presets",
        json={
            "name": "Tree Icy Stars",
            "corridor": {
                "normal": [0.0, -2.0, 0.0],  # non-unit normal gets normalized!
                "d_start": -0.5,
                "d_end": 0.2,
                "clip_outside": True,
                "feather": 0.05,
                "controller_ids": ["perl4"],
            },
            "animation": "icy_shooting_stars",
            "params": {"speed": 1.2, "density": 0.75},
        },
    )
    assert r_save.status_code == 200
    saved = r_save.json()["preset"]
    assert saved["name"] == "Tree Icy Stars"
    assert saved["corridor"]["normal"] == [0.0, -1.0, 0.0]

    # Persisted on disk
    reloaded = store.load("flipside-camp")
    assert reloaded is not None and len(reloaded.plane_presets) == 1

    r_list = client.get("/api/plane-presets")
    assert r_list.status_code == 200 and len(r_list.json()["presets"]) == 1

    # Activate preset switches engine to plane_corridor with exact saved params
    r_act = client.post(f"/api/plane-presets/{saved['id']}/activate")
    assert r_act.status_code == 200
    st = r_act.json()["state"]
    assert st["effect_id"] == "plane_corridor"
    assert st["params"]["animation"] == "icy_shooting_stars"
    assert st["params"]["d_start"] == -0.5 and st["params"]["d_end"] == 0.2
    assert st["params"]["controller_ids"] == ["perl4"]
    client.post("/api/effects/stop")

    # Delete preset
    r_del = client.delete(f"/api/plane-presets/{saved['id']}")
    assert r_del.status_code == 200 and r_del.json()["presets"] == []
