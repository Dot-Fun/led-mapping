"""Tests for Offline Simulation Mode, .ledscene.zip / .ledmodes.zip bundles, MODE_GUIDE.md,
in-browser custom mode scaffolding/editing, and live error diagnostics."""
from __future__ import annotations

import asyncio
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ledmap.api import server
from ledmap.bundles import (
    export_modes_pack,
    export_scene_bundle,
    import_mode_or_pack,
    import_scene_bundle,
    scaffold_custom_effect,
)
from ledmap.engine.runner import EffectEngine
from ledmap.models import (
    CameraIntrinsics,
    Candidate2D,
    LEDDescriptor,
    LEDGroup,
    Map3DResult,
    MappedLED3D,
    PlanePreset,
    ProjectData,
    ScanRound,
    ViewObservations,
    WLEDController,
)
from ledmap.storage import ProjectStore
from ledmap.wled.ddp import DDPStreamer


class _CountingSocket:
    def __init__(self) -> None:
        self.sent = 0

    def sendto(self, data: bytes | memoryview, addr: tuple[str, int]) -> int:
        self.sent += 1
        return len(data)

    def close(self) -> None:
        pass


def _make_sample_project(name: str = "demo-venue") -> ProjectData:
    ctrl = WLEDController(
        id="wled-aaa111",
        name="TreeMain",
        ip="10.9.0.10",
        led_count=12,
        online=False,
        selected=True,
        bus_lengths=[6, 6],
        max_pin_leds=6,
    )
    table = [
        LEDDescriptor(global_id=i, controller_id=ctrl.id, controller_name=ctrl.name, led_index=i)
        for i in range(12)
    ]
    leds = [
        MappedLED3D(
            global_id=i,
            controller_id=ctrl.id,
            controller_name=ctrl.name,
            led_index=i,
            x=float(i) * 0.1,
            y=float(i % 4) * 0.25,
            z=0.5,
            source="measured",
        )
        for i in range(12)
    ]
    rnd = ScanRound(
        round_id="round_001",
        created_at=1.0,
        views=[
            ViewObservations(
                view_id="round_001:cam1",
                round_id="round_001",
                camera_id="cam1",
                camera_name="Cam 1",
                width=1920,
                height=1080,
                intrinsics=CameraIntrinsics(fx=1000, fy=1000, cx=960, cy=540),
                detections={0: [Candidate2D(u=100.0, v=200.0, score=0.95)]},
            )
        ],
    )
    return ProjectData(
        name=name,
        created_at=1.0,
        controllers=[ctrl],
        led_table=table,
        rounds=[rnd],
        map_3d=Map3DResult(leds=leds, total_leds=12, measured_count=12),
        plane_presets=[PlanePreset(id="pp1", name="Canopy Sweep")],
        led_groups=[LEDGroup(id="grp1", name="Tree Trunk", led_ids=[0, 1, 2, 3])],
    )


@pytest.mark.asyncio
async def test_simulation_mode_sends_zero_ddp_and_supports_pause_step_reset() -> None:
    proj = _make_sample_project()
    sock = _CountingSocket()
    ddp = DDPStreamer()
    ddp._sock.close()
    ddp._sock = sock  # type: ignore[assignment]

    engine = EffectEngine(ddp)
    engine.set_scene(
        proj.controllers,
        proj.led_table,
        proj.map_3d,
        scene_name=proj.name,
        simulation_mode=True,
    )
    assert engine.simulation_mode is True

    ws_frames: list[bytes] = []

    async def _capture(b: bytes) -> None:
        ws_frames.append(b)

    await engine.start(
        effect_id="plasma_3d",
        fps=30.0,
        brightness=0.8,
        on_frame_bytes=_capture,
        has_ws_clients=lambda: True,
    )
    try:
        await asyncio.sleep(0.18)
        assert sock.sent == 0
        assert len(ws_frames) >= 2
        assert len(ws_frames[-1]) == 12 * 3

        st_paused = engine.sim_control("pause")
        assert st_paused["paused"] is True
        t_paused = st_paused["phase_t"]
        await asyncio.sleep(0.08)
        assert abs(engine.state_dict()["phase_t"] - t_paused) < 0.05

        engine.sim_control("step", step_dt=0.25)
        await asyncio.sleep(0.08)
        assert engine.state_dict()["phase_t"] >= t_paused + 0.15

        engine.sim_control("reset")
        await asyncio.sleep(0.08)
        assert engine.state_dict()["phase_t"] == pytest.approx(0.0, abs=0.05)
    finally:
        await engine.stop(blackout=True)
        assert sock.sent == 0


def test_scene_bundle_export_includes_mode_guide_strips_rounds_and_roundtrips(tmp_path: Path) -> None:
    src_store = ProjectStore(tmp_path / "src")
    proj = _make_sample_project("venue-alpha")
    src_store.save(proj)
    eff_dir = src_store.project_path("venue-alpha").parent / "effects"
    scaffold_custom_effect(eff_dir, "Aurora Wave", scope="scene")

    fname, raw_zip = export_scene_bundle(src_store, "venue-alpha", include_rounds=False)
    assert fname == "venue-alpha.ledscene.zip"
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "MODE_GUIDE.md" in names
        assert "project.json" in names
        assert "effects/aurora_wave.py" in names
        guide = zf.read("MODE_GUIDE.md").decode("utf-8")
        assert "TreeMain" in guide
        assert "Tree Trunk" in guide
        assert "render(xyz: np.ndarray, t: float, params: dict, ctx)" in guide

    dst_store = ProjectStore(tmp_path / "dst")
    res = import_scene_bundle(dst_store, raw_zip, filename=fname)
    assert res["name"] == "venue-alpha"
    assert res["has_rounds"] is False
    assert res["imported_effects"] == ["aurora_wave.py"]
    loaded = dst_store.load("venue-alpha")
    assert loaded is not None
    assert loaded.rounds == []
    assert loaded.locked is True
    assert len(loaded.led_table) == 12
    assert (dst_store.project_path("venue-alpha").parent / "effects" / "aurora_wave.py").is_file()

    # Re-importing avoids clobbering existing scene
    res2 = import_scene_bundle(dst_store, raw_zip, filename=fname)
    assert res2["name"] == "venue-alpha-2"


def test_bundle_import_rejects_path_traversal_and_bad_filenames(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    proj = _make_sample_project("safe-scene")
    store.save(proj)

    # Zip with ../ path traversal
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("project.json", proj.model_dump_json())
        zf.writestr("../evil.py", "def render(xyz, t, p): return xyz")
    with pytest.raises(ValueError, match="Unsafe zip"):
        import_scene_bundle(store, buf.getvalue(), filename="bad.ledscene.zip")

    # Single .py starting with underscore
    with pytest.raises(ValueError, match="Invalid effect filename"):
        import_mode_or_pack(
            store,
            "safe-scene",
            tmp_path / "custom",
            b"def render(xyz, t, p): return xyz",
            filename="_private.py",
        )


def test_simulation_mode_api_blocks_hardware_routes_and_editor_tracebacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = ProjectStore(tmp_path / "projects")
    custom_dir = tmp_path / "custom"
    proj = _make_sample_project("sim-api-venue")
    store.save(proj)

    monkeypatch.setattr(server, "CUSTOM_EFFECTS_DIR", custom_dir)
    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state.engine, "custom_dir", custom_dir)
    server.state.studio_settings.active_project = proj.name
    server.state.studio_settings.simulation_mode = False

    with TestClient(server.app) as client:
        # Enable Simulation Mode via /api/settings
        r = client.post("/api/settings", json={"simulation_mode": True})
        assert r.status_code == 200
        assert r.json()["settings"]["simulation_mode"] is True

        # Status & controllers reflect simulation mode with virtual-online controllers
        st = client.get("/api/status").json()
        assert st["simulation_mode"] is True
        ctrls_res = client.get("/api/controllers").json()
        assert ctrls_res["simulation_mode"] is True
        assert len(ctrls_res["controllers"]) == 1
        assert ctrls_res["controllers"][0]["online"] is True

        # Hardware-only routes return 409 in Simulation Mode
        assert client.post("/api/scan/start", json={}).status_code == 409
        assert client.post("/api/map/paint-coverage").status_code == 409
        assert client.post("/api/controllers/optimize-all").status_code == 409

        # Scaffold a new custom mode -> edit with syntax error -> verify traceback -> fix -> clears
        new_res = client.post("/api/effects/custom/new", json={"name": "Comet Drift", "scope": "scene"})
        assert new_res.status_code == 200
        eid = new_res.json()["effect_id"]
        assert eid == "scene:comet_drift"

        bad_save = client.put(f"/api/effects/custom/{eid}/source", json={"code": "def render(:\n  pass\n"})
        assert bad_save.status_code == 200
        assert bad_save.json()["ok"] is False
        assert bad_save.json()["error"] is not None
        assert eid in bad_save.json()["state"]["effect_errors"]

        good_code = (
            "import numpy as np\n"
            "NAME = 'Comet Drift'\n"
            "def render(xyz, t, params):\n"
            "    return np.full((len(xyz), 3), 180, dtype=np.uint8)\n"
        )
        good_save = client.put(f"/api/effects/custom/{eid}/source", json={"code": good_code})
        assert good_save.status_code == 200
        assert good_save.json()["ok"] is True
        assert good_save.json()["error"] is None
        assert eid not in good_save.json()["state"]["effect_errors"]

        # Export modes pack & re-import preserves existing rounds & map_3d
        pack_res = client.get(f"/api/projects/{proj.name}/export-modes")
        assert pack_res.status_code == 200
        imp_res = client.post(
            "/api/effects/custom/import?filename=pack.ledmodes.zip&merge_presets=true&activate=false",
            content=pack_res.content,
        )
        assert imp_res.status_code == 200
        assert "scene:comet_drift" in imp_res.json()["imported_effect_ids"]
        assert len(server.state.project.rounds) == 1

        # Restore live mode at end of test
        client.post("/api/settings", json={"simulation_mode": False})
