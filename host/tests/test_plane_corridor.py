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


def test_multi_group_show_isolation_previews_and_api_crud(tmp_path: Path, monkeypatch) -> None:
    from ledmap.engine.group_show import effect_group_show
    from ledmap.models import LEDDescriptor, LEDGroup, Map3DResult, MappedLED3D, PlaneCorridor, WLEDController
    from ledmap.wled.optimize import remap_project_for_pin_trims

    # 1. Multi-group simultaneous isolation: Group A (Tree, indices 0..19) runs icy stars,
    #    Group B (Inside, indices 20..39) runs matrix rain, Group C (Disabled, 40..49) stays OFF!
    n = 50
    xyz = np.zeros((n, 3), dtype=np.float32)
    xyz[:20, 1] = np.linspace(1.0, 0.0, 20)
    xyz[20:40, 1] = np.linspace(1.0, 0.0, 20)
    xyz[40:, 1] = np.linspace(1.0, 0.0, 10)
    ctx = EffectContext(
        scene_name="yard",
        xyz=xyz,
        controller_ids=["tree"] * 20 + ["inside"] * 20 + ["bushes"] * 10,
        controller_names=["PERL4"] * 20 + ["Stairs"] * 20 + ["AMMO15"] * 10,
        led_indices=np.concatenate([np.arange(20), np.arange(20), np.arange(10)]).astype(np.int32),
        global_ids=np.arange(n, dtype=np.int32),
        bus_lengths={"tree": [20], "inside": [20], "bushes": [10]},
        masks_by_name={},
        masks_by_id={
            "tree": np.array([i < 20 for i in range(n)], dtype=bool),
            "inside": np.array([20 <= i < 40 for i in range(n)], dtype=bool),
            "bushes": np.array([i >= 40 for i in range(n)], dtype=bool),
        },
        groups=[
            {
                "id": "g-tree",
                "name": "Tree",
                "color": "#38bdf8",
                "enabled": True,
                "led_ids": list(range(20)),
                "corridor": {"normal": [0.0, -1.0, 0.0], "d_start": -1.0, "d_end": 0.0, "clip_outside": True, "feather": 0.02},
                "animation": "laser_pulse",
                "brightness": 1.0,
                "params": {"speed": 1.0, "tail": 0.6},
            },
            {
                "id": "g-inside",
                "name": "Inside",
                "color": "#34d399",
                "enabled": True,
                "led_ids": list(range(20, 40)),
                "corridor": {"normal": [0.0, -1.0, 0.0], "d_start": -1.0, "d_end": 0.0, "clip_outside": True, "feather": 0.02},
                "animation": "plasma_3d",
                "brightness": 0.8,
                "params": {"speed": 1.0, "scale": 2.0},
            },
            {
                "id": "g-bushes",
                "name": "Bushes",
                "color": "#f59e0b",
                "enabled": False,
                "led_ids": list(range(40, 50)),
                "corridor": {"normal": [0.0, -1.0, 0.0], "d_start": -1.0, "d_end": 0.0, "clip_outside": True, "feather": 0.02},
                "animation": "plasma_3d",
                "brightness": 1.0,
                "params": {"speed": 1.0},
            },
        ],
        state={},
        dt=0.033,
    )

    # Step a couple frames so per-group phase enters [0, 1]
    ctx.dt = 0.1
    effect_group_show(xyz, 0.2, {}, ctx)
    rgb = effect_group_show(xyz, 0.4, {}, ctx)
    assert rgb.shape == (n, 3)
    assert np.any(rgb[:20] > 0)       # Tree active
    assert np.any(rgb[20:40] > 0)     # Inside active simultaneously
    assert np.all(rgb[40:] == 0)      # Disabled Bushes strictly OFF

    # Solo can audition a muted group without changing anyone's saved mute.
    solo = {"solo_group_id": "g-bushes"}
    rgb_solo = effect_group_show(xyz, 0.4, solo, ctx)
    assert not rgb_solo[:40].any() and rgb_solo[40:].any()
    assert [g["enabled"] for g in ctx.groups] == [True, True, False]
    for gid in ("", "deleted"):
        mix = effect_group_show(xyz, 0.4, {"solo_group_id": gid}, ctx)
        assert mix[:20].any() and mix[20:40].any() and not mix[40:].any()

    # Physical paint preview highlights ONLY the editing group's LEDs
    rgb_paint = effect_group_show(xyz, 0.4, {"preview_group_id": "g-bushes", "preview_mode": "paint"}, ctx)
    assert np.all(rgb_paint[:40] == 0)
    assert np.any(rgb_paint[40:, 0] > 150)

    # Physical planes preview lights ONLY the editing group's Cyan/Coral planes
    rgb_planes = effect_group_show(xyz, 0.4, {**solo, "preview_group_id": "g-tree", "preview_mode": "planes"}, ctx)
    assert np.all(rgb_planes[20:] == 0)
    assert int(rgb_planes[0, 2]) > 200  # Cyan Plane A at idx 0

    # 2. Pin-trim remaps LEDGroup.led_ids cleanly when Bus 0 shrinks
    c1 = WLEDController(id="c1", name="PERL4", ip="192.168.0.113", led_count=10, bus_lengths=[6, 4], online=True)
    proj = ProjectData(
        name="groups-test",
        created_at=time.time(),
        locked=True,
        controllers=[c1],
        led_table=[LEDDescriptor(global_id=i, controller_id="c1", controller_name="PERL4", led_index=i) for i in range(10)],
        map_3d=Map3DResult(
            leds=[MappedLED3D(global_id=i, controller_id="c1", controller_name="PERL4", led_index=i, x=0.0, y=float(i) * 0.1, z=0.0, source="measured") for i in range(10)],
            total_leds=10,
            measured_count=10,
        ),
        led_groups=[LEDGroup(id="g1", name="Tree", led_ids=[0, 1, 5, 6, 7], corridor=PlaneCorridor())],
    )
    remap_project_for_pin_trims(proj, {"c1": ([(0, 6), (6, 4)], [4, 4])})
    # LED 5 dropped (ghost tail), LED 6->4, LED 7->5
    assert proj.led_groups[0].led_ids == [0, 1, 4, 5]

    # 3. API CRUD + Play works even on a locked scene
    store = ProjectStore(tmp_path)
    store.save(proj)
    settings = StudioSettings(active_project="groups-test")
    store.save_studio_settings(settings)
    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "studio_settings", settings)
    client = TestClient(server.app)

    r_create = client.post("/api/groups", json={"name": "Sidewalk", "led_ids": [2, 3], "animation": "matrix_rain"})
    assert r_create.status_code == 200
    gid = r_create.json()["group"]["id"]

    r_patch = client.patch(f"/api/groups/{gid}", json={"enabled": False, "brightness": 0.6})
    assert r_patch.status_code == 200
    assert r_patch.json()["group"]["enabled"] is False
    assert r_patch.json()["group"]["brightness"] == 0.6

    r_solo = client.post("/api/effects/update", json={"effect_id": "group_show", "params": {"solo_group_id": gid}})
    assert r_solo.json()["state"]["params"]["solo_group_id"] == gid
    r_play = client.post("/api/groups/play")
    assert r_play.status_code == 200
    assert r_play.json()["state"]["effect_id"] == "group_show"
    assert r_play.json()["state"]["params"]["solo_group_id"] == ""
    assert [g["enabled"] for g in client.get("/api/groups").json()["groups"]] == [True, False]
    client.post("/api/effects/stop")

    r_del = client.delete(f"/api/groups/{gid}")
    assert r_del.status_code == 200
    assert all(g["id"] != gid for g in r_del.json()["groups"])


def test_group_3d_shape_capture_custom_effect_dispatch_and_vortex_reverse(tmp_path, monkeypatch):
    """3D box/prism/sphere capture, custom 4-arg effect inside group_show, and helix_vortex reverse toggle."""
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.engine.effects import BUILTIN_EFFECTS, EffectContext, effect_helix_vortex
    from ledmap.engine.group_show import capture_led_ids_in_shape, effect_group_show
    from ledmap.models import GroupShape, LEDDescriptor, Map3DResult, MappedLED3D, ProjectData, StudioSettings, WLEDController
    from ledmap.storage import ProjectStore

    # 1. Build a small 3x3x3 grid of mapped LEDs in [-1, 0, 1]^3
    leds: list[MappedLED3D] = []
    gid = 0
    for ix, x in enumerate([-1.0, 0.0, 1.0]):
        for iy, y in enumerate([-1.0, 0.0, 1.0]):
            for iz, z in enumerate([-1.0, 0.0, 1.0]):
                leds.append(
                    MappedLED3D(
                        global_id=gid,
                        controller_id="c1",
                        controller_name="PERL4",
                        led_index=gid,
                        x=x,
                        y=y,
                        z=z,
                        source="measured",
                    )
                )
                gid += 1

    # Box around origin captures only (0, 0, 0) -> global_id 13
    box = GroupShape(kind="box", center=[0.0, 0.0, 0.0], size=[0.6, 0.6, 0.6], yaw_deg=45.0)
    assert capture_led_ids_in_shape(leds, box) == [13]

    # Sphere around (1, 1, 1) with radius 0.2 captures only corner (1, 1, 1) -> global_id 26
    sph = GroupShape(kind="sphere", center=[1.0, 1.0, 1.0], radius=0.2)
    assert capture_led_ids_in_shape(leds, sph) == [26]

    # Extruded 3D polygon prism covering x in [-1.2, -0.5], z in [-1.2, 1.2], y in [-0.2, 1.2]
    # Matches x=-1, y in {0, 1}, z in {-1, 0, 1} -> 6 LEDs
    prism = GroupShape(
        kind="prism",
        polygon_xz=[[-1.2, -1.2], [-0.5, -1.2], [-0.5, 1.2], [-1.2, 1.2]],
        y_min=-0.2,
        y_max=1.2,
    )
    prism_ids = capture_led_ids_in_shape(leds, prism)
    assert len(prism_ids) == 6
    assert all(leds[i].x == -1.0 and leds[i].y >= 0.0 for i in prism_ids)

    # 2. Custom 4-arg wants_ctx effect dispatched inside group_show
    def custom_green(sub_xyz, _t, _params, sub_ctx):
        out = np.zeros((len(sub_xyz), 3), dtype=np.uint8)
        out[:, 1] = 220 if sub_ctx is not None else 0
        return out

    xyz = np.array([[l.x, l.y, l.z] for l in leds], dtype=np.float32)
    ctx = EffectContext(
        scene_name="shape-test",
        xyz=xyz,
        controller_ids=["c1"] * len(leds),
        controller_names=["PERL4"] * len(leds),
        led_indices=np.arange(len(leds), dtype=np.int32),
        global_ids=np.arange(len(leds), dtype=np.int32),
        groups=[
            {
                "id": "g-custom",
                "name": "CustomZone",
                "enabled": True,
                "led_ids": [13, 26],
                "animation": "my_custom_green",
                "brightness": 1.0,
                "params": {"speed": 1.0},
            }
        ],
        available_effects={
            "my_custom_green": {
                "id": "my_custom_green",
                "fn": custom_green,
                "defaults": {},
                "wants_ctx": True,
            }
        },
        state={},
        dt=0.033,
    )
    rgb = effect_group_show(xyz, 0.2, {}, ctx)
    assert int(rgb[13, 1]) == 220 and int(rgb[26, 1]) == 220
    assert int(rgb[0, 1]) == 0

    # 3. API shape create + capture_from_shape + clear_shape
    c1 = WLEDController(id="c1", name="PERL4", ip="192.168.0.113", led_count=len(leds), bus_lengths=[len(leds)], online=True)
    proj = ProjectData(
        name="shape-api",
        created_at=time.time(),
        controllers=[c1],
        led_table=[LEDDescriptor(global_id=i, controller_id="c1", controller_name="PERL4", led_index=i) for i in range(len(leds))],
        map_3d=Map3DResult(leds=leds, total_leds=len(leds), measured_count=len(leds)),
    )
    store = ProjectStore(tmp_path)
    store.save(proj)
    settings = StudioSettings(active_project="shape-api")
    store.save_studio_settings(settings)
    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "studio_settings", settings)
    client = TestClient(server.app)

    r_new = client.post("/api/groups", json={"name": "PrismZone", "shape": prism.model_dump(), "capture_from_shape": True})
    assert r_new.status_code == 200
    g_out = r_new.json()["group"]
    assert g_out["shape"]["kind"] == "prism"
    assert g_out["led_ids"] == prism_ids

    r_clr = client.patch(f"/api/groups/{g_out['id']}", json={"clear_shape": True})
    assert r_clr.status_code == 200
    assert r_clr.json()["group"]["shape"] is None
    assert r_clr.json()["group"]["led_ids"] == prism_ids

    # 4. 3D Rainbow Vortex defaults to reverse=True and flips direction when reverse=False
    assert BUILTIN_EFFECTS["helix_vortex"]["defaults"]["reverse"] is True
    ring_xyz = np.array([[np.cos(a), 0.0, np.sin(a)] for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)], dtype=np.float32)
    # Default (reverse=True) matches explicit reverse=True, and differs from reverse=False at t > 0
    rgb_def = effect_helix_vortex(ring_xyz, 0.7, {"speed": 1.0, "scale": 2.0})
    rgb_rev = effect_helix_vortex(ring_xyz, 0.7, {"speed": 1.0, "scale": 2.0, "reverse": True})
    rgb_fwd = effect_helix_vortex(ring_xyz, 0.7, {"speed": 1.0, "scale": 2.0, "reverse": False})
    assert np.array_equal(rgb_def, rgb_rev)
    assert not np.array_equal(rgb_def, rgb_fwd)
    # At -t with reverse=False it matches +t with reverse=True
    rgb_neg = effect_helix_vortex(ring_xyz, -0.7, {"speed": 1.0, "scale": 2.0, "reverse": False})
    assert np.array_equal(rgb_rev, rgb_neg)
