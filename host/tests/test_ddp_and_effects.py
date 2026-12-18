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
from ledmap.wled.ddp import (
    DDP_IP_TOS,
    DDP_PUSH,
    DDP_VER1,
    DDPStreamer,
    build_ddp_packets,
    estimate_controller_sync_fps,
)
from ledmap.wled.optimize import (
    _supports_zero_fps_unlock,
    analyze_controller_pin_lengths,
    apply_controller_pin_trim,
    build_wled_2d_ledmap,
    evaluate_wled_issues,
    optimize_wled_controller,
    remap_project_for_pin_trims,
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
        assert DDP_IP_TOS == 0x00
        # Two-phase PUSH barrier: non-PUSH data chunks first (c1 chunk 0), then PUSH chunks slowest-bus-first (c1, then c2)
        assert (sent[0][0][0] & DDP_PUSH) == 0
        assert (sent[1][0][0] & DDP_PUSH) == DDP_PUSH
        assert (sent[2][0][0] & DDP_PUSH) == DDP_PUSH
        ref_c2 = build_ddp_packets(rgb[600:], sequence=1)[0]
        assert sent[2][0] == ref_c2
    finally:
        pass


def test_ddp_sync_latch_lead_skips_empty_and_auto_sync_fps():
    c_big = WLEDController(
        id="ammo6", name="AMMO6", ip="192.168.0.157", led_count=2000, arch="ESP32-C3", max_pin_leds=1000, online=True
    )
    c_small = WLEDController(
        id="stairs", name="Stairs", ip="192.168.20.87", led_count=250, arch="esp32", max_pin_leds=150, online=True
    )
    c_unused = WLEDController(
        id="ammo4", name="AMMO4", ip="192.168.0.120", led_count=600, arch="esp32", max_pin_leds=600, online=True
    )
    table = [
        LEDDescriptor(global_id=i, controller_id="ammo6", controller_name="AMMO6", led_index=i)
        for i in range(2000)
    ] + [
        LEDDescriptor(global_id=2000 + i, controller_id="stairs", controller_name="Stairs", led_index=i)
        for i in range(250)
    ]
    assert estimate_controller_sync_fps(c_big) == 25.0
    assert estimate_controller_sync_fps(c_small) == 60.0

    ddp = DDPStreamer()
    sent: list[tuple[float, str, int]] = []
    class _TimedSock:
        def sendto(self, data, addr):
            sent.append((time.perf_counter(), addr[0], data[0]))
        def close(self):
            pass
    ddp._sock.close()
    ddp._sock = _TimedSock()  # type: ignore[assignment]

    prepared = ddp.prepare_layout([c_big, c_small, c_unused], table)
    # Unused controller with 0 entries in led_table is skipped; slowest bus sorted first
    assert [p.controller_id for p in prepared] == ["ammo6", "stairs"]

    rgb = np.zeros((2250, 3), dtype=np.uint8)
    ddp.send_global_frame(
        [c_big, c_small, c_unused],
        table,
        rgb,
        pace_us=100.0,
        sync_latch=True,
        frame_budget_s=0.035,
    )
    # 4 non-PUSH chunks for AMMO6, then AMMO6 PUSH, then Stairs PUSH delayed by ~25.5ms
    assert len(sent) == 6
    assert all((flags & DDP_PUSH) == 0 for _, _, flags in sent[:4])
    assert sent[4][1] == "192.168.0.157" and (sent[4][2] & DDP_PUSH) == DDP_PUSH
    assert sent[5][1] == "192.168.20.87" and (sent[5][2] & DDP_PUSH) == DDP_PUSH
    latch_lead_ms = (sent[5][0] - sent[4][0]) * 1000.0
    assert 20.0 <= latch_lead_ms <= 32.0

    # Engine auto-caps effective_fps to 25 FPS when sync_fps=True, releases to 60 FPS when False
    engine = EffectEngine(ddp)
    engine.set_scene([c_big, c_small, c_unused], table, None)
    st = engine.state_dict()
    assert st["recommended_fps"] == 25.0
    assert st["effective_fps"] == 25.0
    assert st["bottleneck_controller"] == "AMMO6"
    engine.update_live(sync_fps=False)
    assert engine.state_dict()["effective_fps"] == 60.0


def test_ddp_bus_guard_paces_slow_controllers_and_fast_contiguous_scatter():
    c_slow = WLEDController(
        id="slow", name="Slow750", ip="10.0.0.1", led_count=750, max_pin_leds=750, online=True
    )
    c_fast = WLEDController(
        id="fast", name="Fast150", ip="10.0.0.2", led_count=150, max_pin_leds=150, online=True
    )
    table = [
        LEDDescriptor(global_id=i, controller_id="slow", controller_name="Slow750", led_index=i)
        for i in range(750)
    ] + [
        LEDDescriptor(global_id=750 + i, controller_id="fast", controller_name="Fast150", led_index=i)
        for i in range(150)
    ]

    ddp = DDPStreamer()
    sent_by_ip: dict[str, list[bytes]] = {"10.0.0.1": [], "10.0.0.2": []}

    class _CaptureSock:
        def sendto(self, data, addr):
            sent_by_ip[addr[0]].append(bytes(data))

        def close(self):
            pass

    ddp._sock.close()
    ddp._sock = _CaptureSock()  # type: ignore[assignment]

    prepared = ddp.prepare_layout([c_slow, c_fast], table)
    assert [p.controller_id for p in prepared] == ["slow", "fast"]
    assert prepared[0].src_slice == slice(0, 750)
    assert prepared[1].src_slice == slice(750, 900)
    assert prepared[0].is_full_dst and prepared[1].is_full_dst

    rgb_f32 = np.full((900, 3), 12.25, dtype=np.float32)

    # Tick 0: both controllers fire
    ddp.send_global_frame([c_slow, c_fast], table, rgb_f32, pace_us=0.0, dither=True, bus_guard=True)
    assert len(sent_by_ip["10.0.0.1"]) == 2
    assert len(sent_by_ip["10.0.0.2"]) == 1

    # Contiguous fast slice must match build_ddp_packets() byte-for-byte
    assert ddp._dither_scaled is not None
    ref_fast = build_ddp_packets(ddp._dither_scaled[750:900], sequence=1)[0]
    assert sent_by_ip["10.0.0.2"][0] == ref_fast

    # Tick 1 (~16.7ms later, 60 Hz): Fast150 (~5.4ms min_interval) fires, Slow750 (~25.5ms) skips!
    err_before_slow = ddp._dither_err[:750].copy()
    time.sleep(0.017)
    ddp.send_global_frame([c_slow, c_fast], table, rgb_f32, pace_us=0.0, dither=True, bus_guard=True)
    assert len(sent_by_ip["10.0.0.1"]) == 2  # skipped
    assert len(sent_by_ip["10.0.0.2"]) == 2  # sent
    assert np.allclose(ddp._dither_err[:750], err_before_slow)

    # Tick 2 (~17ms later, ~34ms total > 25.5ms): both controllers fire again!
    time.sleep(0.017)
    ddp.send_global_frame([c_slow, c_fast], table, rgb_f32, pace_us=0.0, dither=True, bus_guard=True)
    assert len(sent_by_ip["10.0.0.1"]) == 4
    assert len(sent_by_ip["10.0.0.2"]) == 3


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


@pytest.mark.asyncio
async def test_effect_engine_continuous_phase_and_binary_ws_mirror():
    ddp = DDPStreamer()
    class _SinkSock:
        def sendto(self, data, addr):
            return len(data)
        def close(self):
            pass
    ddp._sock.close()
    ddp._sock = _SinkSock()  # type: ignore[assignment]

    ctrls = [WLEDController(id="c1", name="Test", ip="127.0.0.1", led_count=20, online=True)]
    table = [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Test", led_index=i) for i in range(20)]
    engine = EffectEngine(ddp)
    engine.set_scene(ctrls, table, None)

    # Record binary WS frames only when clients are connected
    clients_connected = False
    ws_frames: list[bytes] = []
    async def on_bytes(raw: bytes) -> None:
        ws_frames.append(raw)

    await engine.start(
        effect_id="helix_vortex",
        fps=50.0,
        params={"speed": 1.0, "scale": 2.0},
        on_frame_bytes=on_bytes,
        has_ws_clients=lambda: clients_connected,
    )
    await asyncio.sleep(0.16)
    assert len(ws_frames) == 0  # Zero wasted WS frame encoding when no browsers connected

    clients_connected = True
    await asyncio.sleep(0.22)
    # Change speed mid-stream and verify continuous frames still arrive cleanly without stall
    engine.update_live(params={"speed": 2.5})
    await asyncio.sleep(0.18)
    await engine.stop(blackout=False)

    assert len(ws_frames) >= 2
    assert all(len(b) == 20 * 3 for b in ws_frames)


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
        assert body["interpolated_blue"] == 1
        assert server.state.paint_holding is True
        assert len(sent_frames) >= 1

        frame = sent_frames[0]
        # Measured -> BLACK (off), Interpolated -> BLUE
        assert tuple(frame[0]) == (0, 0, 0)
        assert tuple(frame[1]) == (0, 0, 255)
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

        # Phones and Studio read the on/off state from /api/status and switch it off with the stop route
        assert client.get("/api/status").json()["paint_holding"] is False
        assert client.post("/api/map/paint-coverage").json()["holding"] is True
        assert client.get("/api/status").json()["paint_holding"] is True
        r_off = client.post("/api/map/paint-coverage/stop")
        assert r_off.status_code == 200
        assert r_off.json()["holding"] is False
        assert client.get("/api/status").json()["paint_holding"] is False
    finally:
        asyncio.run(server.state.stop_paint_hold())
        server.state.project = orig_project


@pytest.mark.asyncio
async def test_wled_pin_trim_analysis_apply_and_lossless_remap():
    from ledmap.models import CameraIntrinsics, Candidate2D, ScanRound, ViewObservations

    # Simulate AMMO6-like 2x1000 controller where Bus 0 physically ends at 198 (+ 2 stray noise hits at 956/964)
    # and Bus 1 physically ends at 649 (+ 1 stray noise hit at 961)
    c_big = WLEDController(
        id="ammo6", name="AMMO6", ip="192.168.0.157", led_count=2000, arch="ESP32-C3", max_pin_leds=1000, online=True
    )
    c_small = WLEDController(
        id="stairs", name="Stairs", ip="192.168.20.87", led_count=50, arch="esp32", max_pin_leds=50, online=True
    )
    table = [
        LEDDescriptor(global_id=i, controller_id="ammo6", controller_name="AMMO6", led_index=i)
        for i in range(2000)
    ] + [
        LEDDescriptor(global_id=2000 + i, controller_id="stairs", controller_name="Stairs", led_index=i)
        for i in range(50)
    ]

    mapped_leds = [
        MappedLED3D(global_id=i, controller_id="ammo6", controller_name="AMMO6", led_index=i, x=0.0, y=0.0, z=0.0, source="measured")
        for i in list(range(199)) + [956, 964] + list(range(1000, 1650)) + [1961]
    ]
    # Include a ScanRound with detections on Bus 0 (idx 10), ghost Bus 0 (idx 956), Bus 1 (idx 1005 -> shifts to 205), and Stairs (idx 12)
    intr = CameraIntrinsics(fx=1000, fy=1000, cx=500, cy=500)
    rnd = ScanRound(
        round_id="round_001",
        created_at=1.0,
        views=[
            ViewObservations(
                view_id="round_001:cam1",
                round_id="round_001",
                camera_id="cam1",
                camera_name="Cam 1",
                width=1000,
                height=1000,
                intrinsics=intr,
                detections={
                    10: [Candidate2D(u=100.0, v=100.0, score=0.9)],
                    956: [Candidate2D(u=200.0, v=200.0, score=0.5)],
                    1005: [Candidate2D(u=300.0, v=300.0, score=0.95)],
                    2012: [Candidate2D(u=400.0, v=400.0, score=0.92)],
                },
            )
        ],
    )
    proj = ProjectData(
        name="trim_test",
        created_at=1.0,
        controllers=[c_big, c_small],
        led_table=table,
        rounds=[rnd],
        map_3d=Map3DResult(leds=mapped_leds, total_leds=2050, measured_count=len(mapped_leds)),
    )

    cfg = {
        "hw": {
            "led": {
                "total": 2000,
                "ins": [
                    {"start": 0, "len": 1000, "pin": [2], "type": 22, "order": 1},
                    {"start": 1000, "len": 1000, "pin": [4], "type": 22, "order": 1},
                ],
            }
        }
    }
    rep = analyze_controller_pin_lengths(proj, c_big, cfg)
    assert rep["can_trim"] is True
    assert [b["suggested_len"] for b in rep["buses"]] == [200, 650]
    assert rep["current_pkts"] == 5 and rep["suggested_pkts"] == 2
    assert rep["suggested_hw_max_fps"] >= 50

    # Mock WLED client for apply_controller_pin_trim
    class _FakeResp:
        def __init__(self, data: dict):
            self.status_code = 200
            self._data = data
        def raise_for_status(self):
            pass
        def json(self):
            return self._data

    class _FakeTrimClient:
        def __init__(self):
            self.cfg = cfg
            self.live_count = 2000
            self.seg_posts: list[dict] = []

        async def get(self, url: str, timeout: float = 3.0):
            if url.endswith("/json/cfg"):
                return _FakeResp(self.cfg)
            return _FakeResp({"leds": {"count": self.live_count}})

        async def post(self, url: str, json: dict, timeout: float = 4.0):
            if url.endswith("/json/cfg"):
                self.cfg["hw"]["led"] = json["hw"]["led"]
                self.live_count = int(json["hw"]["led"]["total"])
            elif url.endswith("/json/state"):
                self.seg_posts.append(json)
            return _FakeResp({"success": True})

    fake_client = _FakeTrimClient()
    res = await apply_controller_pin_trim(c_big, [200, 650], fake_client)  # type: ignore[arg-type]
    assert res["ok"] is True
    assert res["new_total"] == 850
    assert fake_client.cfg["hw"]["led"]["ins"][0]["start"] == 0
    assert fake_client.cfg["hw"]["led"]["ins"][0]["len"] == 200
    assert fake_client.cfg["hw"]["led"]["ins"][1]["start"] == 200
    assert fake_client.cfg["hw"]["led"]["ins"][1]["len"] == 650
    assert fake_client.cfg["hw"]["led"]["ins"][1]["pin"] == [4]  # preserved

    # Lossless project remap: Bus 1 led_index 1005 -> 205, ghost 956 dropped, global_ids contiguous 0..899
    stats = remap_project_for_pin_trims(proj, {"ammo6": (res["old_buses"], res["new_lengths"])})
    assert stats["old_total_leds"] == 2050
    assert stats["new_total_leds"] == 900
    assert stats["removed_ghost_leds"] == 1150
    assert [d.global_id for d in proj.led_table] == list(range(900))
    assert proj.controllers[0].led_count == 850
    assert proj.controllers[0].max_pin_leds == 650
    assert proj.controllers[0].bus_lengths == [200, 650]
    # Trimmed ESP32-C3 with 850 LEDs is no longer capped at 25 FPS
    assert estimate_controller_sync_fps(proj.controllers[0]) >= 35.0

    # Verify Bus 0 (10 -> gid 10), shifted Bus 1 (1005 -> new_idx 205 -> gid 205), Stairs (2012 -> gid 862)
    dets = proj.rounds[0].views[0].detections
    assert len(dets) == 3  # ghost 956 dropped
    assert dets[10][0].u == 100.0
    assert dets[205][0].u == 300.0 and proj.led_table[205].led_index == 205
    assert dets[862][0].u == 400.0 and proj.led_table[862].controller_id == "stairs" and proj.led_table[862].led_index == 12


def test_pin_trim_analysis_ignores_far_tail_interpolated_noise():
    # Reproduces AMMO6 Bus 0: 0..198 real measured + stray 956..964 interpolated noise cluster
    c = WLEDController(id="ammo6", name="AMMO6", ip="192.168.0.157", led_count=1000, arch="ESP32-C3", online=True)
    leds = [
        MappedLED3D(global_id=i, controller_id="ammo6", controller_name="AMMO6", led_index=i, x=0.0, y=0.0, z=0.0, source="measured")
        for i in range(199)
    ] + [
        MappedLED3D(global_id=956, controller_id="ammo6", controller_name="AMMO6", led_index=956, x=0.0, y=0.0, z=0.0, source="measured"),
        MappedLED3D(global_id=964, controller_id="ammo6", controller_name="AMMO6", led_index=964, x=0.0, y=0.0, z=0.0, source="measured"),
    ] + [
        MappedLED3D(global_id=k, controller_id="ammo6", controller_name="AMMO6", led_index=k, x=0.0, y=0.0, z=0.0, source="interpolated")
        for k in range(957, 964)
    ]
    proj = ProjectData(name="t", created_at=1.0, controllers=[c], map_3d=Map3DResult(leds=leds, total_leds=1000, measured_count=201))
    cfg = {"hw": {"led": {"total": 1000, "ins": [{"start": 0, "len": 1000, "pin": [2], "type": 22}]}}}
    rep = analyze_controller_pin_lengths(proj, c, cfg)
    assert rep["buses"][0]["suggested_len"] == 200


def test_project_poll_reuses_only_unchanged_files(tmp_path, monkeypatch):
    from ledmap.storage import ProjectStore

    store = ProjectStore(tmp_path)
    scene = ProjectData(name="yard", created_at=1)
    path = store.save(scene)
    store.list_projects()[0]["locked"] = True
    with monkeypatch.context() as patch:
        patch.setattr(type(path), "read_text", lambda *_: pytest.fail("read unchanged scene"))
        assert store.list_projects()[0]["locked"] is False
    scene.locked = True
    store.save(scene)
    assert store.list_projects()[0]["locked"] is True
    path.unlink()
    assert store.list_projects() == []


def test_studio_settings_persistence_and_scene_lifecycle(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.models import SceneEffectSettings, StudioSettings
    from ledmap.storage import ProjectStore

    store = ProjectStore(tmp_path)
    monkeypatch.setattr(server.state.engine, "master_speed", 1.0)
    orig_store = server.state.store
    orig_project = server.state.project
    orig_settings = server.state.studio_settings
    try:
        server.state.store = store
        p1 = ProjectData(
            name="scene-a",
            created_at=1.0,
            effect_settings=SceneEffectSettings(
                effect_id="helix_vortex", fps=45.0, brightness=0.85, params={"speed": 1.7, "scale": 2.0}
            ),
        )
        store.save(p1)
        server.state.project = p1
        server.state.studio_settings = StudioSettings(active_project="scene-a")
        store.save_studio_settings(server.state.studio_settings)
        server.state.restore_project_effect_settings()

        client = TestClient(server.app)

        assert client.post("/api/effects/update", json={"master_speed": 3.1}).status_code == 422
        updated = client.post("/api/effects/update", json={"master_speed": 1.6}).json()["state"]
        assert updated["master_speed"] == 1.6
        store.save(p1)

        # 1. Shared settings persist across reload
        r_upd = client.post("/api/settings", json={"color_mode": "coverage", "show_cameras": False, "scan_settle_ms": 150})
        assert r_upd.status_code == 200
        reloaded_settings = store.load_studio_settings()
        assert reloaded_settings.color_mode == "coverage"
        assert reloaded_settings.show_cameras is False
        assert reloaded_settings.scan_settle_ms == 150

        # 2. Create scene-b, verify active_project persists, rename it, switch back to scene-a, and delete scene-b
        r_new = client.post("/api/projects", json={"name": "scene-b"})
        assert r_new.status_code == 200
        assert store.load_studio_settings().active_project == "scene-b"
        assert client.get("/api/effects").json()["state"]["master_speed"] == 1.0

        r_ren = client.post("/api/projects/scene-b/rename", json={"new_name": "scene-b2"})
        assert r_ren.status_code == 200
        assert store.load_studio_settings().active_project == "scene-b2"

        r_load = client.post("/api/projects/scene-a/load")
        assert r_load.status_code == 200
        assert store.load_last_active_or_default().name == "scene-a"
        # Per-scene effect settings restored automatically on load
        est = client.get("/api/effects").json()["state"]
        assert est["effect_id"] == "helix_vortex"
        assert est["brightness"] == 0.85
        assert est["master_speed"] == 1.6
        assert est["params"]["speed"] == 1.7

        r_del = client.delete("/api/projects/scene-b2")
        assert r_del.status_code == 200
        assert len(store.list_projects()) == 1
        # Guard against deleting the sole remaining scene
        assert client.delete("/api/projects/scene-a").status_code == 400
    finally:
        server.state.store = orig_store
        server.state.project = orig_project
        server.state.studio_settings = orig_settings


def test_scene_lock_blocks_scans_round_edits_and_delete(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.models import ProjectData, ScanRound, StudioSettings
    from ledmap.storage import ProjectStore

    orig_store = server.state.store
    orig_project = server.state.project
    orig_settings = server.state.studio_settings
    try:
        store = ProjectStore(tmp_path / "projects")
        p1 = ProjectData(
            name="locked-scene",
            created_at=1.0,
            rounds=[ScanRound(round_id="round_001", label="Round 1", mode="ternary_ecc", created_at=1.0)],
        )
        p2 = ProjectData(name="other-scene", created_at=2.0)
        store.save(p1)
        store.save(p2)
        server.state.store = store
        server.state.project = p1
        server.state.studio_settings = StudioSettings(active_project="locked-scene")
        server.state.busy = False
        server.state.scanning = False
        server.state.bump_project_rev()

        client = TestClient(server.app)

        # Lock active scene via API
        r_lock = client.post("/api/projects/locked-scene/lock", json={"locked": True})
        assert r_lock.status_code == 200
        assert r_lock.json()["locked"] is True

        # Persisted in both GET /api/project and GET /api/projects
        response = client.get("/api/project")
        assert response.json()["project"]["locked"] is True
        assert client.get("/api/project").content == response.content
        assert "led_table" in client.get("/api/project?full=true").json()["project"]
        with monkeypatch.context() as patch:
            patch.setattr(server.state, "scan_progress", {"step": 3})
            assert client.get("/api/project").json()["scan_progress"] == {"step": 3}
        projs = {p["name"]: p for p in client.get("/api/projects").json()["projects"]}
        assert projs["locked-scene"]["locked"] is True
        assert projs["other-scene"]["locked"] is False

        # Scans, round mutations, and deleting the locked scene all return 423 Locked
        assert client.post("/api/scan/start", json={}).status_code == 423
        assert client.post("/api/rounds/round_001/toggle", json={"enabled": False}).status_code == 423
        assert client.post("/api/rounds/undo-last").status_code == 423
        assert client.delete("/api/rounds/round_001").status_code == 423
        assert client.delete("/api/rounds/round_001/views/cam1").status_code == 423
        assert client.delete("/api/projects/locked-scene").status_code == 423

        # Unlock restores normal round toggle & delete
        r_unlock = client.post("/api/projects/locked-scene/lock", json={"locked": False})
        assert r_unlock.status_code == 200
        assert client.get("/api/project").json()["project"]["locked"] is False
        assert r_unlock.json()["locked"] is False
        assert client.post("/api/rounds/round_001/toggle", json={"enabled": False}).status_code == 200
        assert client.delete("/api/projects/locked-scene").status_code == 200
    finally:
        server.state.store = orig_store
        server.state.project = orig_project
        server.state.studio_settings = orig_settings


def test_sync_controllers_shrink_grow_add_remove_reset_and_duplicate(tmp_path):
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.models import (
        CameraIntrinsics,
        Candidate2D,
        Map3DResult,
        MappedLED3D,
        ProjectData,
        ScanRound,
        StudioSettings,
        ViewObservations,
    )
    from ledmap.storage import ProjectStore
    from ledmap.wled.optimize import sync_project_controllers_with_live

    orig_store = server.state.store
    orig_project = server.state.project
    orig_settings = server.state.studio_settings
    orig_ctrls = dict(server.state.wled.controllers)
    try:
        store = ProjectStore(tmp_path / "projects")
        c1 = WLEDController(id="c1", name="PERL4", ip="10.0.0.1", led_count=6, online=True, selected=True)
        c2 = WLEDController(id="c2", name="Stairs", ip="10.0.0.2", led_count=4, online=True, selected=True)
        table = (
            [LEDDescriptor(global_id=i, controller_id="c1", controller_name="PERL4", led_index=i) for i in range(6)]
            + [LEDDescriptor(global_id=6 + i, controller_id="c2", controller_name="Stairs", led_index=i) for i in range(4)]
        )
        m3d = Map3DResult(
            leds=[
                MappedLED3D(
                    global_id=d.global_id,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=float(d.led_index),
                    y=0.0,
                    z=0.0,
                    source="measured",
                    views_count=3,
                    reproj_error_px=1.0,
                )
                for d in table
            ],
            total_leds=10,
            measured_count=10,
        )
        rnd = ScanRound(
            round_id="round_001",
            label="R1",
            mode="ternary_ecc",
            created_at=1.0,
            views=[
                ViewObservations(
                    view_id="r1:cam1",
                    round_id="round_001",
                    camera_id="cam1",
                    camera_name="Cam1",
                    width=1920,
                    height=1080,
                    intrinsics=CameraIntrinsics(fx=1200, fy=1200, cx=960, cy=540),
                    detections={i: [Candidate2D(u=100.0 + i, v=100.0, score=0.9)] for i in range(10)},
                )
            ],
        )
        proj = ProjectData(name="live-scene", created_at=1.0, controllers=[c1, c2], led_table=table, rounds=[rnd], map_3d=m3d)
        store.save(proj)

        # 1. Sync live hardware: c1 shrank 6->4 (split!), c2 grew 4->6 (new pin!), c3 added (3 LEDs)
        c1_live = WLEDController(id="c1", name="PERL4", ip="10.0.0.1", led_count=4, online=True, selected=True)
        c2_live = WLEDController(id="c2", name="Stairs", ip="10.0.0.2", led_count=6, online=True, selected=True)
        c3_live = WLEDController(id="c3", name="PERL5", ip="10.0.0.3", led_count=3, online=True, selected=True)
        stats = sync_project_controllers_with_live(
            proj,
            {"c1": c1_live, "c2": c2_live, "c3": c3_live},
            [c1_live, c2_live, c3_live],
        )
        assert stats["changed"] is True
        assert stats["dropped_leds"] == 2
        assert stats["appended_leds"] == 5  # +2 on c2 + 3 on c3
        assert len(proj.led_table) == 13  # 4 + 6 + 3
        # Existing 8 surviving LEDs stayed measured; 5 new LEDs are unmapped in map_3d
        assert proj.map_3d is not None
        assert proj.map_3d.measured_count == 8
        assert proj.map_3d.unmapped_count == 5
        assert len(proj.rounds[0].views[0].detections) == 8

        # 2. Test API endpoints: duplicate (even when locked!), reset-controller, remove-from-scene
        store.save(proj)
        server.state.store = store
        server.state.project = proj
        server.state.studio_settings = StudioSettings(active_project="live-scene")
        server.state.wled.controllers = {"c1": c1_live, "c2": c2_live, "c3": c3_live}
        server.state.busy = False
        server.state.scanning = False
        server.state.bump_project_rev()

        client = TestClient(server.app)

        # Lock scene: duplicate still succeeds (creating unlocked copy), while reset/remove return 423
        assert client.post("/api/projects/live-scene/lock", json={"locked": True}).status_code == 200
        r_dup = client.post("/api/projects/live-scene/duplicate", json={"new_name": "live-scene-backup"})
        assert r_dup.status_code == 200
        assert r_dup.json()["locked"] is False
        assert client.post("/api/map/reset-controller", json={"controller_id": "c2"}).status_code == 423
        assert client.delete("/api/projects/controllers/c3").status_code == 423

        # Unlock: reset-controller marks c2 unmapped + sets valid_from_round = 2 without touching c1
        assert client.post("/api/projects/live-scene/lock", json={"locked": False}).status_code == 200
        r_reset = client.post("/api/map/reset-controller", json={"controller_id": "c2"})
        assert r_reset.status_code == 200
        assert r_reset.json()["invalidated_count"] == 6
        assert server.state.project.map_3d.measured_count == 4  # c1 untouched!
        assert all(v == 2 for v in server.state.project.valid_from_round.values())

        # Remove retired controller c3 cleanly
        r_rm = client.delete("/api/projects/controllers/c3")
        assert r_rm.status_code == 200
        assert r_rm.json()["removed_leds"] == 3
        assert [c.id for c in server.state.project.controllers] == ["c1", "c2"]
        assert len(server.state.project.led_table) == 10
    finally:
        server.state.store = orig_store
        server.state.project = orig_project
        server.state.studio_settings = orig_settings
        server.state.wled.controllers = orig_ctrls


def test_per_scene_custom_effects_context_and_pin_trim_in_place_map3d(tmp_path):
    # 1. Per-scene 4-arg EffectContext + persistent ctx.state + 3-arg backwards compatibility
    scene_dir = tmp_path / "scene_fx"
    global_dir = tmp_path / "global_fx"
    scene_dir.mkdir()
    global_dir.mkdir()

    (scene_dir / "zone_pulse.py").write_text(
        """
import numpy as np
NAME = "Zone Pulse"
DESCRIPTION = "Per-scene stateful shader"
DEFAULTS = {"speed": 1.0, "bottom_cut": 0.2}

def render(xyz, t, params, ctx):
    ctx.state["calls"] = ctx.state.get("calls", 0) + 1
    out = np.zeros((len(xyz), 3), dtype=np.uint8)
    tree_mask = ctx.masks_by_name.get("Tree")
    if tree_mask is not None:
        out[tree_mask] = (255, 255, 255) if ctx.state["calls"] == 1 else (0, 180, 255)
    return out
"""
    )
    (global_dir / "legacy_three_arg.py").write_text(
        """
import numpy as np
NAME = "Legacy 3-Arg"
DEFAULTS = {"speed": 1.0}

def render(xyz, t, params):
    return np.full((len(xyz), 3), (10, 20, 30), dtype=np.uint8)
"""
    )

    ddp = DDPStreamer()
    eng = EffectEngine(ddp, custom_dir=global_dir)
    c_tree = WLEDController(id="tree", name="Tree", ip="192.168.0.10", led_count=4, bus_lengths=[4], online=True)
    c_stairs = WLEDController(id="stairs", name="Stairs", ip="192.168.0.11", led_count=2, bus_lengths=[2], online=True)
    table = [
        LEDDescriptor(global_id=i, controller_id="tree", controller_name="Tree", led_index=i) for i in range(4)
    ] + [
        LEDDescriptor(global_id=4 + i, controller_id="stairs", controller_name="Stairs", led_index=i) for i in range(2)
    ]
    map_3d = Map3DResult(
        leds=[
            MappedLED3D(global_id=d.global_id, controller_id=d.controller_id, controller_name=d.controller_name, led_index=d.led_index, x=float(d.led_index), y=0.0, z=0.0, source="measured")
            for d in table
        ],
        total_leds=6,
        measured_count=6,
    )
    eng.set_scene([c_tree, c_stairs], table, map_3d, scene_name="yard", scene_effects_dir=scene_dir)

    listed = eng.list_effects()
    assert listed[0]["id"] == "scene:zone_pulse" and listed[0]["scope"] == "scene"
    assert any(e["id"] == "custom:legacy_three_arg" and e["scope"] == "custom" for e in listed)

    eng.effect_id = "scene:zone_pulse"
    f1 = eng.render_once(0.1)
    legacy = eng._custom_cache["custom:legacy_three_arg"]
    assert eng.list_effects() == listed
    assert eng._custom_cache["custom:legacy_three_arg"] is legacy
    f2 = eng.render_once(0.2)
    assert tuple(f1[0]) == (255, 255, 255) and tuple(f1[4]) == (0, 0, 0)
    assert tuple(f2[0]) == (0, 180, 255) and tuple(f2[4]) == (0, 0, 0)

    eng.effect_id = "custom:legacy_three_arg"
    f3 = eng.render_once(0.3)
    assert tuple(f3[0]) == (10, 20, 30) and tuple(f3[5]) == (10, 20, 30)
    (global_dir / "legacy_three_arg.py").unlink()
    assert not any(e["id"] == eng.effect_id for e in eng.list_effects())
    ddp.close()

    # 2. remap_project_for_pin_trims preserves calibrated map_3d.leds in place with shifted Bus 1 indices
    c_multi = WLEDController(id="perl", name="PERL4", ip="192.168.0.113", led_count=10, bus_lengths=[6, 4], online=True)
    p_table = [
        LEDDescriptor(global_id=i, controller_id="perl", controller_name="PERL4", led_index=i) for i in range(10)
    ]
    p_map = Map3DResult(
        leds=[
            MappedLED3D(global_id=i, controller_id="perl", controller_name="PERL4", led_index=i, x=float(i), y=float(i) * 0.1, z=1.0, source="measured")
            for i in range(10)
        ],
        total_leds=10,
        measured_count=10,
    )
    proj = ProjectData(name="trim-test", created_at=1.0, controllers=[c_multi], led_table=p_table, map_3d=p_map)
    stats = remap_project_for_pin_trims(proj, {"perl": ([(0, 6), (6, 4)], [4, 4])})
    assert stats["removed_ghost_leds"] == 2
    assert len(proj.led_table) == 8
    assert proj.map_3d is not None and proj.map_3d.measured_count == 8
    # Old Bus 1 LED #6 (x=6.0) now lives at led_index=4, global_id=4 with its exact original x=6.0 preserved!
    led4 = next(l for l in proj.map_3d.leds if l.global_id == 4)
    assert led4.led_index == 4 and led4.x == 6.0 and led4.y == pytest.approx(0.6)


def test_temporal_dithering_preserves_fractional_brightness_and_zero_black() -> None:
    """1st-order delta-sigma temporal dithering eliminates 8-bit stepping while keeping true black at 0."""
    ddp = DDPStreamer()
    captured: list[np.ndarray] = []

    class _CaptureSock:
        def sendto(self, data: bytes, _addr):
            payload = np.frombuffer(bytes(data[10:]), dtype=np.uint8).reshape(-1, 3).copy()
            captured.append(payload)
            return len(data)
        def close(self):
            pass

    ddp._sock.close()
    ddp._sock = _CaptureSock()  # type: ignore[assignment]

    ctrl = WLEDController(id="c1", name="Test", ip="127.0.0.1", led_count=4, online=True)
    tbl = [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Test", led_index=i) for i in range(4)]

    # LED 0 = exact black (0.0); LED 1 = fractional (2.25, 0.40, 10.75)
    rgb_f = np.zeros((4, 3), dtype=np.float32)
    rgb_f[1] = [2.25, 0.40, 10.75]
    rgb_f[2] = [1.50, 1.50, 1.50]

    for _ in range(80):
        ddp.send_global_frame([ctrl], tbl, rgb_f, brightness=1.0, dither=True)

    stack = np.stack(captured, axis=0).astype(np.float32)
    # Zero black must stay strictly 0 on every single frame
    assert np.all(stack[:, 0, :] == 0.0)
    # Fractional values must time-average accurately within +/-0.05 LSB
    assert stack[:, 1, 0].mean() == pytest.approx(2.25, abs=0.05)
    assert stack[:, 1, 1].mean() == pytest.approx(0.40, abs=0.05)
    assert stack[:, 1, 2].mean() == pytest.approx(10.75, abs=0.05)
    assert stack[:, 2, 0].mean() == pytest.approx(1.50, abs=0.05)

    # Built-in effects preserve float32 when _float32=True and stay uint8 by default
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.5]], dtype=np.float32)
    f32 = BUILTIN_EFFECTS["plasma_3d"]["fn"](xyz, 0.5, {"speed": 0.4, "scale": 2.4, "_float32": True})
    u8 = BUILTIN_EFFECTS["plasma_3d"]["fn"](xyz, 0.5, {"speed": 0.4, "scale": 2.4})
    assert f32.dtype == np.float32 and u8.dtype == np.uint8
    ddp.close()


@pytest.mark.asyncio
async def test_effect_engine_fades_from_the_last_frame_into_a_new_mode(tmp_path, monkeypatch):
    from ledmap.engine import runner

    monkeypatch.setattr(runner, "MODE_FADE_S", 1.0)
    for name, rgb in (("red", (200, 0, 0)), ("blue", (0, 0, 200))):
        (tmp_path / f"{name}.py").write_text(
            "import numpy as np\n"
            f"NAME = '{name}'\nDEFAULTS = {{'speed': 1.0}}\n"
            f"def render(xyz, t, params):\n    return np.full((len(xyz), 3), {rgb}, dtype=np.float32)\n"
        )
    ctrls = [WLEDController(id="c1", name="Test", ip="127.0.0.1", led_count=8, online=True)]
    table = [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Test", led_index=i) for i in range(8)]
    engine = EffectEngine(DDPStreamer(), custom_dir=tmp_path)
    engine.set_scene(ctrls, table, None, simulation_mode=True)

    def frame() -> tuple[int, int, int]:
        return tuple(np.frombuffer(engine._latest_rgb, dtype=np.uint8).reshape(-1, 3)[0])

    assert engine.state_dict()["mode_fade"] is True  # on by default
    await engine.start(effect_id="custom:red", fps=50.0, brightness=1.0)
    await asyncio.sleep(0.4)
    r, g, b = frame()
    assert 0 < r < 200 and b == 0  # the first start fades in from black
    await asyncio.sleep(1.0)
    assert frame() == (200, 0, 0)

    engine.update_live(effect_id="custom:blue")
    await asyncio.sleep(0.4)
    r, g, b = frame()
    assert 0 < r < 200 and 0 < b < 200 and abs(int(r) + int(b) - 200) <= 1  # part way from red to blue
    await asyncio.sleep(1.0)
    assert frame() == (0, 0, 200)

    engine.update_live(effect_id="custom:red", mode_fade=False)
    await asyncio.sleep(0.2)
    assert frame() == (200, 0, 0)  # switched off: the mode changes at once
    await engine.stop(blackout=False)
