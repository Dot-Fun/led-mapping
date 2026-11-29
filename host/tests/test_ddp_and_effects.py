"""Tests for DDP packet encoding, vectorized scatter, real-time thread, 2D ledmap export, and 3D effects."""
from __future__ import annotations

import asyncio
import struct
import time

import numpy as np
import pytest

from ledmap.engine.effects import BUILTIN_EFFECTS
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, ProjectData, WLEDController
from ledmap.wled.ddp import DDP_PUSH, DDP_VER1, DDPStreamer, build_ddp_packets
from ledmap.wled.optimize import (
    _supports_zero_fps_unlock,
    build_wled_2d_ledmap,
    evaluate_wled_issues,
    optimize_wled_controller,
)


def test_ddp_multi_packet_splitting_and_push_flag():
    # 1,000 LEDs -> 480 + 480 + 40 = 3 packets
    rgb = np.full((1000, 3), 128, dtype=np.uint8)
    pkts = build_ddp_packets(rgb, sequence=5)
    assert len(pkts) == 3

    for i, pkt in enumerate(pkts):
        flags, seq, dtype, out_id, offset, length = struct.unpack("!BBBB I H", pkt[:10])
        assert (flags & DDP_VER1) == DDP_VER1
        assert seq == 5
        assert dtype == 1 and out_id == 1
        assert length == len(pkt) - 10
        if i < 2:
            assert (flags & DDP_PUSH) == 0
            assert length == 480 * 3
        else:
            assert (flags & DDP_PUSH) == DDP_PUSH
            assert offset == 960 * 3
            assert length == 40 * 3


def test_ddp_prepared_layout_fast_and_exact():
    ctrls = [
        WLEDController(id="c1", name="One", ip="127.0.0.1", led_count=600, online=True),
        WLEDController(id="c2", name="Two", ip="127.0.0.1", led_count=250, online=True),
    ]
    table = [
        LEDDescriptor(global_id=i, controller_id="c1", controller_name="One", led_index=i)
        for i in range(600)
    ] + [
        LEDDescriptor(global_id=600 + i, controller_id="c2", controller_name="Two", led_index=i)
        for i in range(250)
    ]
    ddp = DDPStreamer()
    try:
        prepared = ddp.prepare_layout(ctrls, table)
        assert len(prepared) == 2
        assert len(prepared[0].packets) == 2  # 480 + 120
        assert len(prepared[1].packets) == 1  # 250

        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 255, size=(850, 3), dtype=np.uint8)
        # Capture packets without hitting network
        sent: list[tuple[bytes, tuple[str, int]]] = []
        class _DummySock:
            def sendto(self, data, addr):
                sent.append((bytes(data), addr))
        ddp._sock.close()
        ddp._sock = _DummySock()  # type: ignore[assignment]

        t0 = time.perf_counter()
        ddp.send_global_frame(ctrls, table, rgb, brightness=1.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 25.0
        assert len(sent) == 3
        # Verify payload matches reference build_ddp_packets for c2 (last chunk)
        ref_c2 = build_ddp_packets(rgb[600:], sequence=1)[0]
        assert sent[1][0] == ref_c2
    finally:
        pass


def test_all_3d_effects_render_fast_for_2000_leds():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-2.0, 2.0, size=(2000, 3)).astype(np.float32)
    for eid, meta in BUILTIN_EFFECTS.items():
        meta["fn"](xyz, 1.0, meta["defaults"])
        t0 = time.perf_counter()
        rgb = meta["fn"](xyz, 1.25, meta["defaults"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert rgb.shape == (2000, 3) and rgb.dtype == np.uint8
        assert dt_ms < 50.0, f"Effect {eid} took {dt_ms:.2f}ms (expected <50ms)"


@pytest.mark.asyncio
async def test_realtime_effect_thread_pacing_and_telemetry():
    ddp = DDPStreamer()
    class _SinkSock:
        def sendto(self, data, addr):
            return len(data)
        def close(self):
            pass
    ddp._sock.close()
    ddp._sock = _SinkSock()  # type: ignore[assignment]

    ctrls = [WLEDController(id="c1", name="Test", ip="127.0.0.1", led_count=100, online=True)]
    table = [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Test", led_index=i) for i in range(100)]
    engine = EffectEngine(ddp)
    engine.set_scene(ctrls, table, None)

    await engine.start(effect_id="plasma_3d", fps=60.0)
    await asyncio.sleep(0.55)
    st = engine.state_dict()
    await engine.stop(blackout=False)

    assert st["frames_sent"] >= 20
    assert st["actual_fps"] >= 45.0


def test_wled_diagnostics_and_2d_ledmap_export():
    info = {"live": True, "lm": "DDP", "leds": {"count": 426, "fps": 42}, "wifi": {"rssi": -40, "signal": 100}}
    cfg_capped = {
        "wifi": {"sleep": False},
        "hw": {"led": {"fps": 42, "ins": [{"len": 426}]}},
        "if": {"live": {"en": True, "no-gc": True, "timeout": 25}},
    }
    ok, issues, meta = evaluate_wled_issues(info, cfg_capped)
    assert not ok
    assert any("FPS cap" in i for i in issues)
    assert meta["hw_max_fps"] >= 70

    cfg_opt = {
        "wifi": {"sleep": False},
        "hw": {"led": {"fps": 0, "ins": [{"len": 150}, {"len": 100}]}},
        "if": {"live": {"en": True, "no-gc": True, "timeout": 25}},
    }
    ok2, issues2, meta2 = evaluate_wled_issues(info, cfg_opt)
    assert ok2 and issues2 == []
    assert meta2["hw_max_fps"] >= 180

    # Verify 2D ledmap places every mapped LED uniquely
    leds = [
        MappedLED3D(
            global_id=i,
            controller_id="c1",
            controller_name="Tree",
            led_index=i,
            x=float(i % 10) * 0.1,
            y=float(i // 10) * 0.1,
            z=0.0,
            source="measured",
        )
        for i in range(50)
    ]
    proj = ProjectData(name="demo", created_at=0.0, map_3d=Map3DResult(leds=leds, total_leds=50, measured_count=50))
    lm = build_wled_2d_ledmap(proj, "c1", max_dim=32)
    assert lm["width"] * lm["height"] == len(lm["map"])
    placed = sorted(v for v in lm["map"] if v >= 0)
    assert placed == list(range(50))


@pytest.mark.asyncio
async def test_wled_optimize_handles_v014_fps_cap_and_fallback():
    assert not _supports_zero_fps_unlock("0.14.4")
    assert not _supports_zero_fps_unlock("0.15.0")
    assert _supports_zero_fps_unlock("0.15.1")
    assert _supports_zero_fps_unlock("0.15.3")
    assert _supports_zero_fps_unlock("16.0.1")

    class _FakeResp:
        def __init__(self, data: dict):
            self.status_code = 200
            self._data = data
        def raise_for_status(self):
            pass
        def json(self):
            return self._data

    class _FakeWled014Client:
        def __init__(self):
            self.posted_fps: list[int] = []
            self.cfg = {
                "wifi": {"sleep": True},
                "hw": {"led": {"fps": 42, "ins": [{"len": 400}]}},
                "if": {"live": {"en": True, "no-gc": False, "timeout": 25}},
            }
            self.info = {"live": False, "leds": {"count": 400, "fps": 5}, "wifi": {"rssi": -60, "signal": 80}}

        async def get(self, url: str, timeout: float = 3.0):
            return _FakeResp(self.info if url.endswith("/json/info") else self.cfg)

        async def post(self, url: str, json: dict, timeout: float = 4.0):
            if "wifi" in json:
                self.cfg["wifi"] = dict(json["wifi"])
            if "if" in json and "live" in json["if"]:
                self.cfg["if"]["live"] = dict(json["if"]["live"])
            if "hw" in json and "led" in json["hw"]:
                led = dict(json["hw"]["led"])
                fps = int(led.get("fps", 42))
                self.posted_fps.append(fps)
                # WLED 0.14.x rejects fps=0 and clamps back to 42
                led["fps"] = 42 if fps <= 0 else min(120, fps)
                self.cfg["hw"]["led"] = led
            return _FakeResp({"success": True})

    # Known 0.14.4 sends 120 directly on first POST
    c14 = WLEDController(id="w1", name="AMMO2", ip="192.168.0.163", led_count=400, version="0.14.4", online=True)
    client1 = _FakeWled014Client()
    res1 = await optimize_wled_controller(c14, client1)  # type: ignore[arg-type]
    assert client1.posted_fps == [120]
    assert res1["diagnostics"]["optimized"] is True
    assert res1["diagnostics"]["fps_cap"] == 120

    # Unknown version string tries 0, detects clamp to 42, and falls back to 120
    c_unk = WLEDController(id="w2", name="Custom", ip="192.168.0.164", led_count=400, version="", online=True)
    client2 = _FakeWled014Client()
    res2 = await optimize_wled_controller(c_unk, client2)  # type: ignore[arg-type]
    assert client2.posted_fps == [0, 120]
    assert res2["diagnostics"]["optimized"] is True
    assert res2["diagnostics"]["fps_cap"] == 120


def test_paint_coverage_black_mapped_red_unmapped_and_holds(monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.models import Map3DResult, MappedLED3D, ProjectData

    sent_frames = []

    def fake_send(_ctrls, _table, rgb):
        sent_frames.append(rgb.copy())

    monkeypatch.setattr(server.state.ddp, "send_global_frame", fake_send)
    orig_project = server.state.project
    try:
        c_main = WLEDController(id="c1", name="Main", ip="127.0.0.1", led_count=4, online=True, selected=True)
        c_bridge = WLEDController(id="c2", name="Bridge", ip="127.0.0.1", led_count=2, online=True, selected=True, bridge_only=True)
        table = [
            LEDDescriptor(global_id=0, controller_id="c1", controller_name="Main", led_index=0),
            LEDDescriptor(global_id=1, controller_id="c1", controller_name="Main", led_index=1),
            LEDDescriptor(global_id=2, controller_id="c1", controller_name="Main", led_index=2),
            LEDDescriptor(global_id=3, controller_id="c1", controller_name="Main", led_index=3),
            LEDDescriptor(global_id=4, controller_id="c2", controller_name="Bridge", led_index=0),
            LEDDescriptor(global_id=5, controller_id="c2", controller_name="Bridge", led_index=1),
        ]
        m3d = Map3DResult(
            leds=[
                MappedLED3D(global_id=0, controller_id="c1", controller_name="Main", led_index=0, x=0, y=0, z=0, source="measured", reproj_error_px=1.0),
                MappedLED3D(global_id=1, controller_id="c1", controller_name="Main", led_index=1, x=1, y=0, z=0, source="interpolated", reproj_error_px=0.0),
                MappedLED3D(global_id=2, controller_id="c1", controller_name="Main", led_index=2, x=0, y=0, z=0, source="unmapped", views_count=1),
                MappedLED3D(global_id=3, controller_id="c1", controller_name="Main", led_index=3, x=0, y=0, z=0, source="unmapped", views_count=0),
            ],
            total_leds=4,
            measured_count=1,
            interpolated_count=1,
            single_view_count=1,
            unmapped_count=2,
        )
        server.state.project = ProjectData(name="t", created_at=1.0, controllers=[c_main, c_bridge], led_table=table, map_3d=m3d)
        server.state.busy = False
        server.state.scanning = False

        client = TestClient(server.app)
        resp = client.post("/api/map/paint-coverage")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["holding"] is True
        assert body["unmapped_red"] == 2
        assert server.state.paint_holding is True
        assert len(sent_frames) >= 1

        frame = sent_frames[0]
        # Mapped (measured + interpolated) -> BLACK
        assert tuple(frame[0]) == (0, 0, 0)
        assert tuple(frame[1]) == (0, 0, 0)
        # Unmapped (1-view or 0-view) -> RED
        assert tuple(frame[2]) == (255, 0, 0)
        assert tuple(frame[3]) == (255, 0, 0)
        # Temporary bridge -> BLACK
        assert tuple(frame[4]) == (0, 0, 0)
        assert tuple(frame[5]) == (0, 0, 0)

        # Stopping effect cleanly releases the paint hold
        r_stop = client.post("/api/effects/stop")
        assert r_stop.status_code == 200
        assert server.state.paint_holding is False
    finally:
        asyncio.run(server.state.stop_paint_hold())
        server.state.project = orig_project
