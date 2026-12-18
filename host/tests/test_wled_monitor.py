"""Unit and API tests for the lock-aware talking WLED monitor and auto length sync."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from ledmap.api import server
from ledmap.models import LEDDescriptor, ProjectData, ScanRound, StudioSettings, WLEDController
from ledmap.storage import ProjectStore
from ledmap.wled.announcer import WLEDAnnouncer, format_name_for_speech
from ledmap.wled.discovery import WLEDRegistry


def test_format_name_for_speech() -> None:
    assert format_name_for_speech("AMMO6") == "Ammo 6"
    assert format_name_for_speech("PERL4") == "Perl 4"
    assert format_name_for_speech("AMMO11 LEADER") == "Ammo 11 Leader"
    assert format_name_for_speech("WLED", "wled-ammo11.localdomain") == "Ammo 11"
    assert format_name_for_speech("Art Bar Floor") == "Art Bar Floor"
    assert format_name_for_speech("", "") == "Unknown controller"


@pytest.mark.asyncio
async def test_announcer_bleep_then_terran_clip_and_fallback(tmp_path: Path) -> None:
    # Default muted inside pytest
    assert WLEDAnnouncer().muted is True

    bleep = tmp_path / "bleep.mp3"
    bleep.write_bytes(b"FAKE-MP3")

    played: list[tuple[str, float, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/text-to-speech/terran-advisor"
        return httpx.Response(200, content=b"RIFF....WAVE")

    transport = httpx.MockTransport(handler)
    announcer = WLEDAnnouncer(
        tts_url="http://127.0.0.1:5002/v1/text-to-speech/terran-advisor?speed=1.6&format=wav",
        bleep_path=str(bleep),
        player_sock=str(tmp_path / "missing.sock"),
        playback_rate=1.5,
        volume=0.33,
        muted=False,
    )

    async def fake_play_clip(path: str, volume: float = 1.0, rate: float = 1.0) -> bool:
        assert Path(path).is_file()
        played.append((Path(path).suffix, volume, rate))
        return True

    async def fake_render(src: str, dst: str, *, rate: float, volume: float) -> bool:
        assert rate == 1.5 and volume == 0.33
        Path(dst).write_bytes(b"RIFF" + b"0" * 64)
        return True

    announcer._play_clip = fake_play_clip  # type: ignore[method-assign]
    announcer._render_tempo_wav = fake_render  # type: ignore[method-assign]

    async with httpx.AsyncClient(transport=transport) as client:
        ok = await announcer.speak_once("Ammo 11 online.", client=client)

    assert ok is True
    assert played == [(".mp3", 0.33, 1.0), (".wav", 1.0, 1.0)]

    # By default when local TTS is configured, transient failures do NOT degrade into wrong-voice macOS `say`
    fallback_texts: list[str] = []

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async def fake_fallback(text: str) -> bool:
        fallback_texts.append(text)
        return True

    announcer._speak_system_fallback = fake_fallback  # type: ignore[method-assign]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        ok_default_fb = await announcer.speak_once("Perl 4 online.", client=client)

    assert ok_default_fb is False
    assert fallback_texts == []

    # Explicit opt-in system speech fallback still works when requested
    announcer.allow_system_fallback = True
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        ok_fb = await announcer.speak_once("Perl 4 online.", client=client)

    assert ok_fb is True
    assert fallback_texts == ["Perl 4 online."]


@pytest.mark.asyncio
async def test_registry_gossip_dedup_and_offline_debounce() -> None:
    nodes_online = {
        "192.168.0.57": {
            "info": {"name": "AMMO15", "mac": "a842e38dc1c0", "ver": "0.15.0", "arch": "esp32", "leds": {"count": 910}},
            "cfg": {"hw": {"led": {"ins": [{"len": 910}]}}},
            "nodes": [{"name": "AMMO11", "ip": "192.168.0.100"}],
        },
        "192.168.0.100": {
            "info": {"name": "AMMO11", "mac": "4022d83d50cc", "ver": "0.15.0", "arch": "esp32", "leds": {"count": 850}},
            "cfg": {"hw": {"led": {"ins": [{"len": 850}]}}},
            "nodes": [],
        },
    }
    offline_ips: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in offline_ips or host not in nodes_online:
            raise httpx.ConnectError("offline")
        entry = nodes_online[host]
        if request.url.path == "/json/info":
            return httpx.Response(200, json=entry["info"])
        if request.url.path == "/json/cfg":
            return httpx.Response(200, json=entry["cfg"])
        if request.url.path == "/json/nodes":
            return httpx.Response(200, json={"nodes": entry["nodes"]})
        return httpx.Response(404)

    reg = WLEDRegistry(
        gossip_interval_sec=60.0,
        heartbeat_interval_sec=60.0,
        offline_miss_threshold=2,
        startup_warmup_sec=0.0,
        enable_mdns=False,
    )
    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    events: list[tuple[str, bool]] = []
    offline_events: list[str] = []
    reg.on_controller_online = lambda c, is_new: events.append((c.name, is_new))
    reg.on_controller_offline = lambda c: offline_events.append(c.name)

    # Seed an already-offline controller -> must NOT fire offline announcement when unreachable
    reg.seed_known_baseline(
        controllers=[
            WLEDController(id="wled-dead", name="AMMO4", ip="192.168.0.240", led_count=100, mac="aabbccddeeff", online=True)
        ],
        mark_seeded_offline=True,
    )
    assert reg.controllers["wled-dead"].online is False

    # 1. Baseline controller probed BEFORE armed -> silent (is_new=False)
    reg._armed = False
    c1 = await reg.probe_ip("192.168.0.57", hint_id="wled-ammo15")
    assert c1 is not None and c1.id == "wled-ammo15"
    assert events == [("AMMO15", False)]

    # 2. Arm watcher and run /json/nodes gossip -> discovers AMMO11 & fires is_new=True
    reg._armed = True
    found = await reg.poll_nodes_gossip_once()
    assert len(found) == 1 and found[0].name == "AMMO11"
    assert events == [("AMMO15", False), ("AMMO11", True)]

    # 3. Probing same MAC with a different mDNS hint_id must deduplicate (no duplicate entry or re-announce)
    c_dup = await reg.probe_ip("192.168.0.100", hint_id="wled-ammo11-mdns")
    assert c_dup is not None
    assert len(reg.controllers) == 3  # AMMO4 (seeded offline) + AMMO15 + AMMO11
    assert len(events) == 2

    # 4. Offline debounce: 1 missed heartbeat keeps AMMO11 online; 2nd marks offline & fires offline event (NOT AMMO4!)
    offline_ips.add("192.168.0.100")
    await reg.heartbeat_known_once()
    assert reg.controllers[found[0].id].online is True
    assert offline_events == []
    await reg.heartbeat_known_once()
    assert reg.controllers[found[0].id].online is False
    assert "4022d83d50cc" not in reg.online_macs_snapshot()
    assert offline_events == ["AMMO11"]

    offline_ips.remove("192.168.0.100")
    await reg.heartbeat_known_once()
    assert reg.controllers[found[0].id].online is True
    assert events == [("AMMO15", False), ("AMMO11", True), ("AMMO11", True)]

    # 5. Announcer offline phrasing
    queued: list[str] = []
    ann = WLEDAnnouncer(muted=False)
    ann.enqueue = queued.append  # type: ignore[method-assign]
    assert ann.announce_controller_offline("AMMO11") == "Ammo 11"
    assert queued == ["Ammo 11 offline."]

    await reg.aclose()


def test_lock_pauses_watcher_unlock_announces_new_and_auto_syncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ProjectStore(tmp_path)
    perl4 = WLEDController(
        id="wled-perl4",
        name="PERL4",
        ip="192.168.0.113",
        led_count=10,
        mac="48e7298bedec",
        online=True,
        selected=True,
        bus_lengths=[10],
        max_pin_leds=10,
    )
    proj = ProjectData(
        name="yard",
        created_at=time.time(),
        locked=False,
        controllers=[perl4],
        led_table=[
            LEDDescriptor(global_id=i, controller_id="wled-perl4", controller_name="PERL4", led_index=i)
            for i in range(10)
        ],
    )
    store.save(proj)
    settings = StudioSettings(active_project="yard")
    store.save_studio_settings(settings)

    reg = WLEDRegistry(
        gossip_interval_sec=60.0,
        heartbeat_interval_sec=60.0,
        startup_warmup_sec=0.0,
        enable_mdns=False,
    )
    announced: list[tuple[str, str]] = []
    announcer = WLEDAnnouncer(muted=True)

    def fake_announce(name: str, ip: str = "", hostname: str = "") -> str:
        announced.append((name, ip))
        return format_name_for_speech(name, hostname)

    announcer.announce_controller = fake_announce  # type: ignore[method-assign]

    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "studio_settings", settings)
    monkeypatch.setattr(server.state, "wled", reg)
    monkeypatch.setattr(server.state, "announcer", announcer)
    monkeypatch.setattr(server.state, "_has_wled_baseline", True)

    reg.on_controller_online = server.state._on_wled_online
    reg.on_online_baseline_changed = server.state._on_wled_baseline_changed
    reg.default_selected_fn = server.state._default_wled_selected
    reg.seed_known_baseline(controllers=[perl4], online_macs=["48e7298bedec"])

    # Mock live HTTP responses: PERL4 shrank from 10 -> 6 LEDs, and new AMMO11 (4 LEDs) appeared in /json/nodes!
    ammo11_plugged_in = False

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "192.168.0.113":
            if request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "PERL4", "mac": "48e7298bedec", "ver": "0.15.0", "arch": "esp32", "leds": {"count": 6}},
                )
            if request.url.path == "/json/cfg":
                return httpx.Response(200, json={"hw": {"led": {"ins": [{"len": 6}]}}})
            if request.url.path == "/json/nodes":
                nodes = [{"name": "AMMO11", "ip": "192.168.0.100"}] if ammo11_plugged_in else []
                return httpx.Response(200, json={"nodes": nodes})
        if host == "192.168.0.100" and ammo11_plugged_in:
            if request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "AMMO11", "mac": "4022d83d50cc", "ver": "0.15.0", "arch": "esp32", "leds": {"count": 4}},
                )
            if request.url.path == "/json/cfg":
                return httpx.Response(200, json={"hw": {"led": {"ins": [{"len": 4}]}}})
            if request.url.path == "/json/nodes":
                return httpx.Response(200, json={"nodes": []})
        raise httpx.ConnectError("unreachable")

    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # Avoid spinning up real camera fleet / TLS sidecar inside unit test
    monkeypatch.setattr(server.state.fleet, "start", AsyncMock())
    monkeypatch.setattr(server.state.fleet, "stop", AsyncMock())
    monkeypatch.setattr(server.HttpsSidecar, "start", AsyncMock())
    monkeypatch.setattr(server.HttpsSidecar, "stop", AsyncMock())

    with TestClient(server.app) as client:
        # Initially unlocked -> watcher running
        r = client.get("/api/controllers")
        assert r.status_code == 200
        assert r.json()["watching"] is True

        # Lock scene -> watcher stops completely!
        r_lock = client.post("/api/projects/yard/lock", json={"locked": True})
        assert r_lock.status_code == 200
        assert r_lock.json()["locked"] is True
        assert r_lock.json()["wled_watching"] is False
        assert reg.is_watching is False

        # Plug in AMMO11 while locked -> nothing announced while locked!
        ammo11_plugged_in = True
        assert announced == []

        # sync-scene blocked with 423 while locked
        r_blocked = client.post("/api/controllers/sync-scene")
        assert r_blocked.status_code == 423

        # Unlock scene -> watcher resumes immediately & discovers + announces AMMO11 (NOT baseline PERL4!)
        r_unlock = client.post("/api/projects/yard/lock", json={"locked": False})
        assert r_unlock.status_code == 200
        assert r_unlock.json()["wled_watching"] is True
        assert reg.is_watching is True

        # Wait briefly for immediate gossip pass (0.35s delay)
        deadline = time.time() + 2.5
        while not announced and time.time() < deadline:
            time.sleep(0.05)

        assert announced == [("AMMO11", "192.168.0.100")]

        # POST /api/controllers/sync-scene works (regression test for refresh_all_online bug)
        # and shrinks PERL4 (10 -> 6) + appends AMMO11 (4) automatically!
        r_sync = client.post("/api/controllers/sync-scene")
        assert r_sync.status_code == 200
        body = r_sync.json()
        assert body["ok"] is True
        assert len(body["shrunk"]) == 1 and body["shrunk"][0]["new_count"] == 6
        assert len(body["added"]) == 1 and body["added"][0]["name"] == "AMMO11"
        assert len(server.state.project.led_table) == 10  # 6 (PERL4) + 4 (AMMO11)

        # Now shrink PERL4 again (6 -> 5) and verify start_scan_round auto-refreshes without Sync Lengths!
        def handler_shrink2(request: httpx.Request) -> httpx.Response:
            if request.url.host == "192.168.0.113" and request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "PERL4", "mac": "48e7298bedec", "ver": "0.15.0", "arch": "esp32", "leds": {"count": 5}},
                )
            return handler(request)

        reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler_shrink2))

        async def fake_run_scan_round(**kwargs) -> ScanRound:
            # Verify PERL4 was ALREADY auto-refreshed & synced to 5 LEDs before flashing started!
            perl_leds = [d for d in kwargs["led_table"] if d.controller_id == "wled-perl4"]
            ammo_leds = [d for d in kwargs["led_table"] if d.controller_name == "AMMO11"]
            assert len(perl_leds) == 5
            assert len(ammo_leds) == 4
            return ScanRound(round_id=kwargs["round_id"], label="test", mode=kwargs["mode"], created_at=time.time(), views=[])

        monkeypatch.setattr(server, "run_scan_round", fake_run_scan_round)
        r_scan = client.post("/api/scan/start", json={"mode": "patch_update", "label": "auto-sync-test"})
        assert r_scan.status_code == 200
        assert len(server.state.project.led_table) == 9

        # Phone remote sending legacy ternary_ecc while studio_settings.scan_mode == patch_update
        # honors patch_update when a solved map with >= 20 measured LEDs exists
        from ledmap.models import Map3DResult, MappedLED3D

        server.state.studio_settings.scan_mode = "patch_update"
        server.state.project.map_3d = Map3DResult(
            leds=[
                MappedLED3D(global_id=i, controller_id="wled-perl4", controller_name="PERL4", led_index=i, x=float(i), y=0.0, z=0.0, source="measured")
                for i in range(25)
            ],
            total_leds=25,
            measured_count=25,
        )
        seen_modes: list[str] = []

        async def fake_phone_scan(**kwargs) -> ScanRound:
            seen_modes.append(kwargs["mode"])
            return ScanRound(round_id=kwargs["round_id"], label="phone", mode=kwargs["mode"], created_at=time.time(), views=[])

        monkeypatch.setattr(server, "run_scan_round", fake_phone_scan)
        r_phone = client.post("/api/scan/start", json={"mode": "ternary_ecc", "label": "phone-trigger"})
        assert r_phone.status_code == 200
        assert seen_modes == ["patch_update"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,paint,send_error", [
    ("ternary_ecc", False, False),
    ("ternary_ecc", True, False),
    ("patch_update", True, False),
    ("patch_update", True, True),
])
async def test_scan_paint_handoff(tmp_path, monkeypatch, mode, paint, send_error):
    from ledmap.models import Map3DResult

    s = server.state
    ctrl = WLEDController(id="x", name="X", ip="127.0.0.1", led_count=1)
    led = LEDDescriptor(global_id=5, controller_id="x", controller_name="X", led_index=0)
    project = ProjectData(name="paint-test", created_at=time.time(), controllers=[ctrl], led_table=[led],
                          map_3d=Map3DResult(measured_count=20))
    monkeypatch.setattr(s, "project", project)
    monkeypatch.setattr(s, "store", ProjectStore(tmp_path))
    monkeypatch.setattr(s, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(s, "wled", WLEDRegistry(enable_mdns=False))
    monkeypatch.setattr(s.wled, "poll_nodes_gossip_once", AsyncMock())
    monkeypatch.setattr(s.wled, "refresh_all", AsyncMock())
    monkeypatch.setattr(s.fleet, "lock_all_for_leds", AsyncMock())
    monkeypatch.setattr(s, "sync_engine_scene", Mock())
    monkeypatch.setattr(s, "broadcast", AsyncMock())
    rnd = ScanRound(round_id="round_001", created_at=time.time())
    monkeypatch.setattr(server, "run_scan_round", AsyncMock(return_value=rnd))
    solved = Map3DResult(total_leds=1, unmapped_count=1)
    monkeypatch.setattr(server, "solve_multi_round_3d", lambda *args: solved)
    monkeypatch.setattr(server, "solve_anchored_patch_3d", lambda *args: (solved, {"moved": 0}))
    send = Mock(side_effect=OSError("unavailable") if send_error else None)
    monkeypatch.setattr(s.ddp, "send_global_frame", send)
    req = server.ScanStartRequest(mode=mode)
    if paint:
        req.paint_after_scan = True
    try:
        res = await server.start_scan_round(req)
        assert s.store.load(project.name).rounds == [rnd]
        assert s.last_completion_status == "ok"
        assert ("patch_info" in res) == (mode == "patch_update")
        assert ("Paint could not start" in res["summary_text"]) == send_error
        assert send.call_count == int(paint)
        holding = paint and not send_error
        assert res["paint_holding"] == s.status_dict()["paint_holding"] == holding
        complete = s.broadcast.await_args.args[0]
        assert complete["type"] == "scan_complete" and complete["paint_holding"] == holding
        if holding:
            s.broadcast.assert_any_await({"type": "paint_state", "holding": True})
            frame = send.call_args.args[2]
            assert not frame[:5].any() and tuple(frame[5]) == (255, 0, 0)
    finally:
        await s.stop_paint_hold()
        await s.wled.aclose()


@pytest.mark.asyncio
async def test_cancel_scan_stops_running_round(monkeypatch):
    """POST /api/scan/cancel stops a scan mid-capture: the start call answers 409 and Studio is free again."""
    from fastapi import HTTPException

    led = LEDDescriptor(global_id=0, controller_id="wled-x", controller_name="X", led_index=0)
    # An older round that already carries the id the new scan will get (ids repeat after a round is deleted).
    kept = ScanRound(round_id="round_002", created_at=time.time())
    monkeypatch.setattr(
        server.state, "project", ProjectData(name="cancel-test", created_at=time.time(), led_table=[led], rounds=[kept])
    )
    monkeypatch.setattr(server.state, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(server.state.wled, "poll_nodes_gossip_once", AsyncMock())
    monkeypatch.setattr(server.state.wled, "refresh_all", AsyncMock())
    monkeypatch.setattr(server.state.fleet, "lock_all_for_leds", AsyncMock())
    started = asyncio.Event()

    async def hanging_scan(**kwargs) -> ScanRound:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "run_scan_round", hanging_scan)

    with pytest.raises(HTTPException, match="No scan is running"):
        await server.cancel_scan()
    paint = AsyncMock()
    monkeypatch.setattr(server, "_hold_coverage", paint)
    scan = asyncio.create_task(server.start_scan_round(server.ScanStartRequest(paint_after_scan=True)))
    await asyncio.wait_for(started.wait(), 5)
    assert server.state.status_dict()["scanning"] is True
    for action in (server.paint_coverage, server.play_groups_show, lambda: server.start_effect(server.EffectStartRequest())):
        with pytest.raises(HTTPException) as conflict:
            await action()
        assert conflict.value.status_code == 409
    assert (await server.cancel_scan())["ok"] is True
    with pytest.raises(HTTPException) as exc:
        await scan
    assert (exc.value.status_code, exc.value.detail) == (409, "Scan cancelled")
    assert server.state.status_dict()["busy"] is False
    assert server.state.last_completion_message == "Scan cancelled"
    assert server.state.project.rounds == [kept] and server.state.scan_task is None
    paint.assert_not_awaited()


@pytest.mark.asyncio
async def test_power_cycle_uptime_drop_auto_resyncs_online_callback():
    """Brief power cycle (<60s offline debounce) detected via uptime drop must fire on_controller_online."""
    reg = WLEDRegistry(enable_mdns=False, startup_warmup_sec=0.0)
    reg._armed = True
    events: list[tuple[str, bool]] = []

    async def on_online(ctrl: WLEDController, is_new: bool) -> None:
        events.append((ctrl.id, is_new))

    reg.on_controller_online = on_online

    uptime_val = 500

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/json/info":
            return httpx.Response(
                200,
                json={
                    "name": "AMMO4",
                    "mac": "58bf25186d54",
                    "ver": "0.15.0",
                    "arch": "esp32",
                    "uptime": uptime_val,
                    "leds": {"count": 200},
                },
            )
        if request.url.path == "/json/cfg":
            return httpx.Response(200, json={"hw": {"led": {"ins": [{"len": 200}]}}})
        raise httpx.ConnectError("unexpected")

    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    # First probe -> initial discovery (is_new=True)
    c1 = await reg.probe_ip("192.168.0.120")
    assert c1 is not None
    assert len(events) == 1

    # Normal heartbeat with rising uptime -> no redundant callback
    uptime_val = 510
    await reg.probe_ip("192.168.0.120")
    assert len(events) == 1

    # Brief power cycle: uptime drops from 510 -> 4s! Must re-fire on_controller_online (silent, is_new=False)
    uptime_val = 4
    await reg.probe_ip("192.168.0.120")
    assert len(events) == 2
    assert events[-1] == (c1.id, False)
    await reg.aclose()


@pytest.mark.asyncio
async def test_optimize_and_trim_enforce_hw_led_ld_and_reboot() -> None:
    """Any WLED controller with hw.led.ld=false must be patched to ld=true + maxbri=true and rebooted."""
    from ledmap.wled.optimize import apply_controller_pin_trim, evaluate_wled_issues, optimize_wled_controller

    # 1. Diagnostics must flag hw.led.ld == False
    ok, issues, _ = evaluate_wled_issues(
        {"leds": {"count": 450}, "wifi": {}},
        {"wifi": {"sleep": False}, "hw": {"led": {"fps": 120, "ld": False, "ins": [{"len": 450}]}}, "if": {"live": {"en": True, "no-gc": True}}},
    )
    assert ok is False
    assert any("hw.led.ld=false" in i for i in issues)

    # 2. optimize_wled_controller must set ld=True, maxbri=True, and reboot when ld was False
    cfg_state = {
        "wifi": {"sleep": True},
        "hw": {"led": {"total": 450, "fps": 42, "ld": False, "ins": [{"start": 0, "len": 450, "pin": [2]}]}},
        "if": {"live": {"en": True, "no-gc": False, "maxbri": False, "timeout": 25}},
    }
    reboot_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal reboot_calls
        if request.url.path == "/json/cfg" and request.method == "GET":
            return httpx.Response(200, json=cfg_state)
        if request.url.path == "/json/cfg" and request.method == "POST":
            body = request.read()
            import json as _json
            patch = _json.loads(body)
            if "hw" in patch and "led" in patch["hw"]:
                cfg_state["hw"]["led"] = patch["hw"]["led"]
            if "if" in patch and "live" in patch["if"]:
                cfg_state["if"]["live"] = patch["if"]["live"]
            if "wifi" in patch:
                cfg_state["wifi"] = patch["wifi"]
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/json/state" and request.method == "POST":
            import json as _json
            if _json.loads(request.read()).get("rb"):
                reboot_calls += 1
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/json/info":
            return httpx.Response(200, json={"leds": {"count": cfg_state["hw"]["led"]["total"]}, "wifi": {}})
        return httpx.Response(404)

    ctrl = WLEDController(id="wled-05167c", name="AMMO8", ip="192.168.0.213", led_count=450, version="0.15.0")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await optimize_wled_controller(ctrl, client)
        assert res["ok"] is True
        assert res["rebooted"] is True
        assert cfg_state["hw"]["led"]["ld"] is True
        assert cfg_state["if"]["live"]["maxbri"] is True
        assert reboot_calls == 1

        # 3. apply_controller_pin_trim on 0.15.0 must also enforce ld=True, maxbri=True, and reboot
        cfg_state["hw"]["led"]["ld"] = False
        cfg_state["if"]["live"]["maxbri"] = False
        trim_res = await apply_controller_pin_trim(ctrl, [400], client)
        assert trim_res["ok"] is True
        assert trim_res["rebooted"] is True
        assert cfg_state["hw"]["led"]["ld"] is True
        assert cfg_state["if"]["live"]["maxbri"] is True
        assert reboot_calls == 2


@pytest.mark.asyncio
async def test_announcer_clear_queue_drops_pending_on_lock() -> None:
    ann = WLEDAnnouncer(muted=False)
    ann._queue = asyncio.Queue()
    ann._running = True
    ann.enqueue("Stairs offline.")
    ann.enqueue("Stairs online.")
    assert ann._queue.qsize() == 2
    dropped = ann.clear_queue()
    assert dropped == 2
    assert ann._queue.empty()


def test_status_exposes_server_boot_id_and_effect_running_persists() -> None:
    from ledmap.models import SceneEffectSettings

    st = server.state.status_dict()
    assert isinstance(st.get("server_boot_id"), str) and len(st["server_boot_id"]) >= 8
    es = SceneEffectSettings(effect_id="helix_vortex", running=True)
    assert es.running is True
    assert SceneEffectSettings().running is False


def test_sync_engine_scene_preserves_full_led_table_when_middle_controller_unselected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unselecting a controller in the middle of led_table must NOT truncate trailing controllers' global_ids."""
    from ledmap.models import Map3DResult, MappedLED3D

    c1 = WLEDController(id="c1", name="First", ip="192.168.0.10", led_count=3, selected=True, online=True)
    c2 = WLEDController(id="c2", name="UnselectedMid", ip="192.168.20.53", led_count=4, selected=False, online=True)
    c3 = WLEDController(id="c3", name="AMMO8Tail", ip="192.168.0.213", led_count=5, selected=True, online=True)
    table = []
    leds = []
    gid = 0
    for c in (c1, c2, c3):
        for i in range(c.led_count):
            table.append(LEDDescriptor(global_id=gid, controller_id=c.id, controller_name=c.name, led_index=i))
            leds.append(MappedLED3D(global_id=gid, controller_id=c.id, controller_name=c.name, led_index=i, x=float(gid), y=0.0, z=0.0, source="measured"))
            gid += 1
    proj = ProjectData(
        name="mid-unsel",
        created_at=time.time(),
        controllers=[c1, c2, c3],
        led_table=table,
        map_3d=Map3DResult(leds=leds, total_leds=len(leds), measured_count=len(leds)),
    )
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state.wled, "controllers", {c.id: c for c in (c1, c2, c3)})

    server.state.sync_engine_scene()
    # Unselected c2 is excluded from DDP controllers, but full 12-entry led_table is preserved!
    assert [c.id for c in server.state.engine._controllers] == ["c1", "c3"]
    assert len(server.state.engine._led_table) == 12
    assert bool(server.state.engine._mapped_mask[11]) is True  # last LED of c3 (AMMO8Tail) must stay mapped!


def test_locked_scene_silent_liveness_heals_offline_and_ip_change_without_discovery_or_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locked startup & liveness probes heal stale online=False and DHCP IP changes silently."""
    from ledmap.models import Map3DResult, MappedLED3D

    store = ProjectStore(tmp_path)
    perl4 = WLEDController(
        id="wled-perl4",
        name="PERL4",
        ip="192.168.0.113",
        led_count=5,
        mac="48e7298bedec",
        online=True,
        selected=True,
        bus_lengths=[5],
        max_pin_leds=5,
    )
    # AMMO8 was saved/seeded with stale online=False and is missing from last_online_wled_macs
    ammo8 = WLEDController(
        id="wled-ammo8",
        name="AMMO8",
        ip="192.168.0.213",
        led_count=5,
        mac="aabbccddeeff",
        online=False,
        selected=True,
        bus_lengths=[5],
        max_pin_leds=5,
    )
    table = [
        LEDDescriptor(global_id=i, controller_id="wled-perl4", controller_name="PERL4", led_index=i)
        for i in range(5)
    ] + [
        LEDDescriptor(global_id=5 + i, controller_id="wled-ammo8", controller_name="AMMO8", led_index=i)
        for i in range(5)
    ]
    leds = [
        MappedLED3D(
            global_id=d.global_id,
            controller_id=d.controller_id,
            controller_name=d.controller_name,
            led_index=d.led_index,
            x=float(d.global_id),
            y=0.0,
            z=0.0,
            source="measured",
        )
        for d in table
    ]
    proj = ProjectData(
        name="locked-yard",
        created_at=time.time(),
        locked=True,
        controllers=[perl4, ammo8],
        led_table=table,
        map_3d=Map3DResult(leds=leds, total_leds=len(leds), measured_count=len(leds)),
    )
    store.save(proj)
    # Stale baseline only has PERL4, missing AMMO8
    settings = StudioSettings(active_project="locked-yard", last_online_wled_macs=["48e7298bedec"])
    store.save_studio_settings(settings)

    reg = WLEDRegistry(
        gossip_interval_sec=60.0,
        heartbeat_interval_sec=60.0,
        locked_liveness_interval_sec=60.0,
        startup_warmup_sec=0.0,
        enable_mdns=False,
    )
    announced_online: list[tuple[str, str]] = []
    announced_offline: list[tuple[str, str]] = []
    announcer = WLEDAnnouncer(muted=True)
    announcer.announce_controller = lambda name, ip="", hostname="": (  # type: ignore[method-assign]
        announced_online.append((name, ip)) or format_name_for_speech(name, hostname)
    )
    announcer.announce_controller_offline = lambda name, ip="", hostname="": (  # type: ignore[method-assign]
        announced_offline.append((name, ip)) or format_name_for_speech(name, hostname)
    )

    monkeypatch.setattr(server.state, "store", store)
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "studio_settings", settings)
    monkeypatch.setattr(server.state, "wled", reg)
    monkeypatch.setattr(server.state, "announcer", announcer)
    monkeypatch.setattr(server.state, "_has_wled_baseline", True)
    monkeypatch.setattr(server.state, "_allow_locked_liveness_in_tests", True)

    reg.on_controller_online = server.state._on_wled_online
    reg.on_controller_offline = server.state._on_wled_offline
    reg.on_online_baseline_changed = server.state._on_wled_baseline_changed
    reg.default_selected_fn = server.state._default_wled_selected
    reg.seed_known_baseline(
        controllers=proj.controllers,
        online_macs=settings.last_online_wled_macs,
        mark_seeded_offline=False,
    )
    assert reg.controllers["wled-ammo8"].online is False

    ammo8_ip = "192.168.0.213"
    ammo8_uptime = 120
    probed_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        probed_hosts.append(f"{host}{request.url.path}")
        if host == "192.168.0.113":
            if request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "PERL4", "mac": "48e7298bedec", "ver": "0.15.0", "arch": "esp32", "uptime": 500, "leds": {"count": 5}},
                )
            if request.url.path == "/json/nodes":
                return httpx.Response(
                    200,
                    json={
                        "nodes": [
                            {"name": "AMMO8", "ip": ammo8_ip},
                            {"name": "UNKNOWN_NEW", "ip": "192.168.0.99"},
                        ]
                    },
                )
        if host == ammo8_ip:
            if request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "AMMO8", "mac": "aabbccddeeff", "ver": "0.15.0", "arch": "esp32", "uptime": ammo8_uptime, "leds": {"count": 5}},
                )
            if request.url.path == "/json/cfg":
                return httpx.Response(200, json={"hw": {"led": {"ins": [{"len": 5}]}}})
        if host == "192.168.0.99":
            if request.url.path == "/json/info":
                return httpx.Response(
                    200,
                    json={"name": "UNKNOWN_NEW", "mac": "999999999999", "ver": "0.15.0", "arch": "esp32", "uptime": 50, "leds": {"count": 10}},
                )
        raise httpx.ConnectError("unreachable")

    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(server.state.fleet, "start", AsyncMock())
    monkeypatch.setattr(server.state.fleet, "stop", AsyncMock())
    monkeypatch.setattr(server.HttpsSidecar, "start", AsyncMock())
    monkeypatch.setattr(server.HttpsSidecar, "stop", AsyncMock())

    with TestClient(server.app) as client:
        # Wait briefly for startup silent liveness probe to heal AMMO8
        deadline = time.time() + 2.5
        while not reg.controllers["wled-ammo8"].online and time.time() < deadline:
            time.sleep(0.05)

        assert reg.is_watching is False
        assert reg._zc is None
        assert reg.controllers["wled-ammo8"].online is True
        assert set(reg.controllers.keys()) == {"wled-perl4", "wled-ammo8"}  # UNKNOWN_NEW never added
        assert announced_online == []
        assert announced_offline == []

        # EffectEngine must have both controllers online so DDPStreamer streams to AMMO8
        eng_by_id = {c.id: c for c in server.state.engine._controllers}
        assert eng_by_id["wled-perl4"].online is True
        assert eng_by_id["wled-ammo8"].online is True

        # Now simulate AMMO8 power-cycling onto a new DHCP IP (.220); silent liveness recovers IP via /json/nodes
        ammo8_ip = "192.168.0.220"
        ammo8_uptime = 3
        changed = asyncio.run(server.state.probe_locked_controllers_once())
        assert changed is True
        assert reg.controllers["wled-ammo8"].online is True
        assert reg.controllers["wled-ammo8"].ip == "192.168.0.220"
        assert set(reg.controllers.keys()) == {"wled-perl4", "wled-ammo8"}  # UNKNOWN_NEW still rejected
        assert announced_online == []
        assert announced_offline == []
        eng_by_id = {c.id: c for c in server.state.engine._controllers}
        assert eng_by_id["wled-ammo8"].ip == "192.168.0.220"
        assert eng_by_id["wled-ammo8"].online is True

        # Simulation mode suppresses locked liveness probes completely
        probed_before = len(probed_hosts)
        monkeypatch.setattr(server.state, "simulation_mode", True, raising=False)
        assert server.state._should_probe_locked_liveness() is False
        assert asyncio.run(server.state.probe_locked_controllers_once()) is False
        assert len(probed_hosts) == probed_before

        r = client.get("/api/controllers")
        assert r.status_code == 200
        assert r.json()["watching"] is False


@pytest.mark.asyncio
async def test_locked_liveness_silent_offline_debounce_and_recovery() -> None:
    """Locked liveness debounces offline silently (no offline callback) and heals on reconnect."""
    ammo8 = WLEDController(
        id="wled-ammo8",
        name="AMMO8",
        ip="192.168.0.213",
        led_count=10,
        mac="aabbccddeeff",
        online=True,
        selected=True,
        bus_lengths=[10],
        max_pin_leds=10,
    )
    reachable = False

    def handler(request: httpx.Request) -> httpx.Response:
        if reachable and request.url.host == "192.168.0.213" and request.url.path == "/json/info":
            return httpx.Response(
                200,
                json={"name": "AMMO8", "mac": "aabbccddeeff", "ver": "0.15.0", "arch": "esp32", "uptime": 12, "leds": {"count": 10}},
            )
        raise httpx.ConnectError("offline")

    reg = WLEDRegistry(
        locked_liveness_interval_sec=45.0,
        locked_offline_miss_threshold=2,
        enable_mdns=False,
    )
    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    reg.seed_known_baseline(controllers=[ammo8], online_macs=["aabbccddeeff"], mark_seeded_offline=False)

    online_events: list[tuple[str, bool]] = []
    offline_events: list[str] = []
    baseline_updates: list[list[str]] = []
    reg.on_controller_online = lambda c, is_new: online_events.append((c.id, is_new))
    reg.on_controller_offline = lambda c: offline_events.append(c.id)
    reg.on_online_baseline_changed = lambda macs: baseline_updates.append(list(macs))

    # 1st miss -> still online (debounced)
    assert await reg.probe_known_liveness_once(["wled-ammo8"]) is False
    assert reg.controllers["wled-ammo8"].online is True
    assert offline_events == []

    # 2nd miss -> silently marked offline (baseline updated, NO offline voice callback)
    assert await reg.probe_known_liveness_once(["wled-ammo8"]) is True
    assert reg.controllers["wled-ammo8"].online is False
    assert offline_events == []
    assert baseline_updates and baseline_updates[-1] == []

    # Reconnect -> silently flips back online with is_new=False
    reachable = True
    assert await reg.probe_known_liveness_once(["wled-ammo8"]) is True
    assert reg.controllers["wled-ammo8"].online is True
    assert online_events == [("wled-ammo8", False)]
    assert offline_events == []
    await reg.aclose()


@pytest.mark.asyncio
async def test_delete_controller_leaves_scene_and_list_and_stays_deleted_until_added_by_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting works for an offline controller, removes it from the scene and the list, and
    discovery must not bring it back. Adding it by IP restores it.
    """
    keep = WLEDController(id="wled-aaaaaa", name="Keep", ip="192.168.0.10", led_count=3, mac="0000aaaaaaaa")
    gone = WLEDController(id="wled-bbbbbb", name="Gone", ip="192.168.0.11", led_count=2, mac="0000bbbbbbbb", online=False)
    table = [LEDDescriptor(global_id=i, controller_id=keep.id, controller_name=keep.name, led_index=i) for i in range(3)]
    table += [LEDDescriptor(global_id=3 + i, controller_id=gone.id, controller_name=gone.name, led_index=i) for i in range(2)]
    proj = ProjectData(name="del-ctrl", created_at=time.time(), controllers=[keep, gone], led_table=table)
    reg = WLEDRegistry(enable_mdns=False, startup_warmup_sec=0.0)
    reg.controllers = {c.id: c.model_copy() for c in (keep, gone)}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/json/info":
            return httpx.Response(200, json={"name": "Gone", "mac": "0000bbbbbbbb", "leds": {"count": 2}})
        return httpx.Response(200, json={"hw": {"led": {"ins": [{"len": 2}]}}})

    reg._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(server.state, "project", proj)
    monkeypatch.setattr(server.state, "wled", reg)
    monkeypatch.setattr(server.state, "store", ProjectStore(tmp_path))
    monkeypatch.setattr(server.state, "studio_settings", StudioSettings(active_project="del-ctrl"))

    res = await server.delete_controller(gone.id)

    assert res["removed_leds"] == 2
    assert [c.id for c in server.state.project.controllers] == [keep.id]
    assert gone.id not in reg.controllers
    assert server.state.studio_settings.forgotten_wled == ["0000bbbbbbbb"]
    assert await reg.probe_ip("192.168.0.11") is None  # discovery finds it again and must skip it
    back = await reg.probe_ip("192.168.0.11", unforget=True)  # the Add-by-IP path
    assert back is not None and back.id in reg.controllers and not reg.forgotten
    await reg.aclose()


@pytest.mark.asyncio
async def test_daily_reboot_waits_for_noon_and_reboots_each_controller_in_order() -> None:
    """The daily reboot fires at the next local noon and sends WLED's reboot request to each box."""
    from datetime import datetime

    from ledmap.wled.optimize import reboot_wled_controllers, seconds_until_daily_reboot

    assert seconds_until_daily_reboot(datetime(2026, 12, 8, 11, 30)) == 1800.0
    assert seconds_until_daily_reboot(datetime(2026, 12, 8, 12, 0)) == 86400.0
    assert seconds_until_daily_reboot(datetime(2026, 12, 8, 23, 0)) == 13 * 3600.0

    seen: list[tuple[str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.content))
        if request.url.host == "10.0.0.2":
            raise httpx.ConnectTimeout("unreachable")
        return httpx.Response(200, json={})

    ctrls = [WLEDController(id=f"w{i}", name=f"Box {i}", ip=f"10.0.0.{i}", led_count=10) for i in (1, 2, 3)]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await reboot_wled_controllers(ctrls, client, gap_s=0.0) == ["Box 1", "Box 3"]
    assert [host for host, _ in seen] == ["10.0.0.1", "10.0.0.2", "10.0.0.2", "10.0.0.2", "10.0.0.3"]
    assert all(body == b'{"rb":true}' for _, body in seen)

