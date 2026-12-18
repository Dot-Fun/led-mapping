import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ledmap.api import server
from ledmap.engine.acoustic import AcousticField
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, ProjectData, StudioSettings, WLEDController
from ledmap.storage import ProjectStore


def scene():
    project = ProjectData(name="irregular", created_at=1)
    for i, (gid, index, x, zone) in enumerate([(2, 0, 0, 0), (4, 4, 6, 0), (7, 59, 10, 0), (11, 9, 0, 1)]):
        cid = f"box{i}"
        project.controllers.append(WLEDController(id=cid, name=cid, ip=f"192.0.2.{i+1}", led_count=100))
        data = dict(controller_id=cid, controller_name=cid, global_id=gid, led_index=index)
        if not project.map_3d:
            project.map_3d = Map3DResult()
        project.map_3d.leds.append(MappedLED3D(**data, x=x, y=i, z=0, component_id=zone))
    project.led_table = [LEDDescriptor.model_validate(p.model_dump()) for p in project.map_3d.leds]
    return project


def test_sparse_field_peaks_and_component_isolation():
    p = scene()
    f = AcousticField()
    f.configure(p, True)
    f.tick(0)
    assert f.snapshot is None
    assert [m["position"] for m in f.mics] == ["measured", "estimated", "missing", "missing"]
    p.acoustic.enabled = True
    f.configure(p, True)
    f.simulate(0, 0)
    f.simulate(6, 0)
    for i in range(5):
        f.tick(i / 25)
    field, strength = f.snapshot
    assert len(field) == 12 and strength == .8
    assert min(field[2], field[4]) > .9
    assert np.max(field) <= 1 and field[11] == 0
    assert np.count_nonzero(field[[0, 1, 3, 5, 6, 8, 9, 10]]) == 0
    f.mark(.2, 0, 0, "clap")
    assert f.marks[0]["result"] == "heard"
    with pytest.raises(ValueError):
        f.mark(5, 0, 0, "clap")
    f.solo = "box0"
    f.tick(.24)
    assert f.snapshot[0][4] < .05
    f.configure(p, False)
    try:
        assert not f.marks and f.solo is None
        with pytest.raises(ValueError):
            f.simulate(0, 0)
    finally:
        f.signal.close()


def test_field_api_and_manual_placement(tmp_path, monkeypatch):
    p = scene()
    monkeypatch.setenv("LEDMAP_SIMULATION", "1")
    monkeypatch.setattr(server.state, "store", ProjectStore(tmp_path))
    monkeypatch.setattr(server.state, "project", p)
    monkeypatch.setattr(server.state, "studio_settings", StudioSettings(simulation_mode=True))
    monkeypatch.setattr(server.state, "acoustic", AcousticField())
    with TestClient(server.app) as client:
        path = "/api/acoustic"
        def patch(**kwargs):
            return client.patch(path, json={"project":p.name, **kwargs})
        assert not client.get(path).json()["settings"]["enabled"]
        assert patch(controller="box0", microphone={"point":[1e300, 0]}).status_code == 422
        assert patch(settings={"strength":1.1}).status_code == 422
        assert patch(controller="ghost", microphone={"muted":True}).status_code == 404
        assert patch(settings={"microphones":{}}).status_code == 422
        assert client.patch(path, json={"project":"stale"}).status_code == 409
        assert patch(controller="box2", microphone={"point":[9, 0]}, settings={"enabled":True}).is_success
        assert patch(controller="box3", microphone={"installed":False}).json()["excluded"][0]["id"] == "box3"
        stored = server.state.store.load(p.name)
        assert stored.acoustic.microphones["box2"].point == (9, 0)
        assert "bands" not in json.loads(stored.model_dump_json())["acoustic"]
        assert client.post(path+"/calibrate",json={"project":p.name,"action":"simulate","point":[9,0]}).is_success
        with client.websocket_connect("/ws/acoustic") as ws:
            status = ws.receive_json()
            assert status["mics"][2]["position"] == "manual"
            assert ws.receive_json()["mics"][2]["activity"] > .5
        with client.websocket_connect("/ws/acoustic?compact=true") as ws:
            assert set(ws.receive_json()["mics"][0]) == {"online", "activity"}
        assert any("box2" in heard for _, heard in tuple(server.state.acoustic.recent))
        assert patch(controller="box2", microphone={"muted":True}).is_success
        # A simulator tick can already have repopulated history for the other mics.
        assert all("box2" not in heard for _, heard in tuple(server.state.acoustic.recent))
        assert client.post(path+"/calibrate", json={"project":p.name,"action":"solo","controller":"box2"}).status_code == 409
        p.map_3d.leds[0].x += 2
        server.state.sync_engine_scene()
        assert client.get(path).json()["mics"][2]["position"] == "missing"
        assert patch(settings={"enabled":False}).is_success
        assert server.state.acoustic.snapshot is None
