"""Tests for iOS camera node registration, LED preset locking, and intrinsics handling."""
from __future__ import annotations

import asyncio
import json

import httpx
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from ledmap.cameras.manager import CameraFleetManager
from ledmap.mapping.reconstruct import _dist_from_intrinsics
from ledmap.models import CameraIntrinsics


def test_ios_camera_registration_and_lock_all():
    recorded_configs: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(
                200,
                json={
                    "id": "ios:iPhone8-1-a1b2c3",
                    "name": "iPhone",
                    "model": "iPhone8,1",
                    "platform": "ios",
                    "width": 1080,
                    "height": 1920,
                    "hardware_level": "AVFOUNDATION",
                    "battery": 84,
                    "supports_manual_exposure": True,
                    "supports_manual_focus": True,
                    "ev_min": -8,
                    "ev_max": 8,
                    "exposure_min_ns": 13_000,
                    "exposure_max_ns": 333_333_333,
                    "iso_min": 29,
                    "iso_max": 1856,
                    "gravity_cam": [0.0, 1.0, 0.0],
                    "intrinsics": {
                        "fx": 1640.0,
                        "fy": 1640.0,
                        "cx": 540.0,
                        "cy": 960.0,
                        "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
                        "source": "avfoundation_intrinsic",
                    },
                },
            )
        if request.url.path == "/config":
            body = json.loads(request.content.decode("utf-8"))
            recorded_configs.append(body)
            return httpx.Response(200, json={"ok": True, "manual_exposure": True, **body})
        return httpx.Response(404)

    async def run():
        fleet = CameraFleetManager()
        await fleet._client.aclose()
        fleet._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            node = await fleet.register_http_camera("http://192.168.0.55:8788", transport="wifi")
            assert node is not None
            assert node.platform == "ios"
            assert node.id == "ios:iPhone8-1-a1b2c3"
            assert node.supports_manual_exposure is True
            assert node.supports_manual_focus is True
            assert node.gravity_cam == [0.0, 1.0, 0.0]
            assert node.intrinsics is not None
            assert node.intrinsics.source == "avfoundation_intrinsic"

            res = await fleet.lock_all_for_leds()
            assert res[node.id]["ok"] is True
            assert recorded_configs == [{"led_preset": True}]
        finally:
            await fleet._client.aclose()

    asyncio.run(run())


def test_ios_intrinsics_zero_distortion_unless_charuco():
    intr = CameraIntrinsics(
        fx=1640.0,
        fy=1640.0,
        cx=540.0,
        cy=960.0,
        dist=[0.1, -0.2, 0.0, 0.0, 0.0],
        source="avfoundation_intrinsic",
    )
    assert np.allclose(_dist_from_intrinsics(intr), np.zeros(5))


def test_install_qr_auto_routes_iphone_vs_android(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import ledmap.api.server as srv

    fake_ipa = tmp_path / "ledmap-cam.ipa"
    fake_ipa.write_bytes(b"PK\x03\x04fake-ipa-bytes")
    fake_apk = tmp_path / "app-debug.apk"
    fake_apk.write_bytes(b"PK\x03\x04fake-apk-bytes")
    monkeypatch.setattr(srv, "IPA_PATH", fake_ipa)
    monkeypatch.setattr(srv, "APK_PATH", fake_apk)
    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    monkeypatch.delenv("LEDMAP_PUBLIC_ORIGIN", raising=False)
    monkeypatch.setattr(srv.state, "https_sidecar", None)

    client = TestClient(srv.app)

    # Android UA -> APK download
    r_android = client.get("/install", headers={"User-Agent": "Mozilla/5.0 (Linux; Android 14; Pixel 8)"})
    assert r_android.status_code == 200
    assert "Android 7.0+" in r_android.text
    assert "/download/ledmap-cam.apk" in r_android.text

    # iPhone UA over plain HTTP -> Instant Web Cam (:8443/cam) + direct .ipa fallback
    r_ios_http = client.get("/install", headers={"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X)"})
    assert r_ios_http.status_code == 200
    assert "iOS 15.0+" in r_ios_http.text
    assert ":8443/cam" in r_ios_http.text
    assert "/download/ledmap-cam.ipa" in r_ios_http.text

    # iPhone UA over HTTPS -> Instant Web Cam (same-origin https://.../cam, NOT :8443) + Apple 1-tap itms-services OTA link
    r_ios_https = client.get(
        "/install",
        headers={
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X)",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "studio.example.ts.net",
        },
    )
    assert r_ios_https.status_code == 200
    assert 'href="https://studio.example.ts.net/cam"' in r_ios_https.text
    assert ":8443/cam" not in r_ios_https.text
    assert "itms-services://?action=download-manifest&url=" in r_ios_https.text
    assert "studio.example.ts.net" in r_ios_https.text

    # Manifest plist references the matching origin + IPA path
    r_plist = client.get(
        "/download/ios-manifest.plist",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example.ts.net"},
    )
    assert r_plist.status_code == 200
    assert "https://studio.example.ts.net/download/ledmap-cam.ipa" in r_plist.text
    assert "com.ledmapping.cam" in r_plist.text

    # /api/install-urls over forwarded HTTPS on loopback returns ONLY the validated HTTPS origin URLs
    r_urls = client.get(
        "/api/install-urls",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example.ts.net"},
    )
    assert r_urls.status_code == 200
    payload = r_urls.json()
    assert payload["apk_available"] is True
    assert payload["ipa_available"] is True
    url_list = [u["url"] for u in payload["urls"]]
    assert url_list == [
        "https://studio.example.ts.net/cam",
        "https://studio.example.ts.net/install",
    ]
    assert not any(":8443" in u or u.startswith("http://") for u in url_list)

    # /api/install-qr.png generates PNG for valid URL and rejects oversized inputs
    r_qr = client.get("/api/install-qr.png", params={"url": "https://studio.example.ts.net/cam"})
    assert r_qr.status_code == 200
    assert r_qr.headers["content-type"] == "image/png"
    r_qr_huge = client.get("/api/install-qr.png", params={"url": "https://studio.example.ts.net/" + ("a" * 2100)})
    assert r_qr_huge.status_code == 400

    # /cam serves standalone Safari Web Cam page
    r_cam = client.get("/cam")
    assert r_cam.status_code == 200
    assert "getUserMedia" in r_cam.text
    assert "/api/webcam/register" in r_cam.text

    poisoned = client.get(
        "/install",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example/<script>"},
    )
    assert poisoned.status_code == 400

    bad_proto = client.get(
        "/install",
        headers={"X-Forwarded-Proto": "javascript", "X-Forwarded-Host": "studio.example.ts.net"},
    )
    assert bad_proto.status_code == 400

    # Comma-separated X-Forwarded-Host only uses the validated first hop for webcam_url
    multi_hop = client.get(
        "/install",
        headers={
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X)",
            "X-Forwarded-Proto": "http",
            "X-Forwarded-Host": "studio.example.ts.net, <script>alert(1)</script>",
        },
    )
    assert multi_hop.status_code == 200
    assert "https://studio.example.ts.net:8443/cam" in multi_hop.text
    assert "<script>alert(1)</script>" not in multi_hop.text


def test_api_rejects_cross_origin_writes_and_oversized_webcam_frames():
    from fastapi.testclient import TestClient
    from ledmap.api import server

    client = TestClient(server.app)
    cross_origin = client.post(
        "/api/webcam/register",
        json={"id": "blocked", "name": "Blocked"},
        headers={"Origin": "https://attacker.example"},
    )
    assert cross_origin.status_code == 403

    same_origin = client.post(
        "/api/webcam/register",
        json={"id": "ios-web:sameorigin", "name": "Same Origin"},
        headers={"Origin": "http://testserver", "Host": "testserver"},
    )
    assert same_origin.status_code == 200

    oversized_preview = client.post(
        "/api/webcam/missing/preview-frame",
        content=b"x",
        headers={"Content-Length": str(4 * 1024 * 1024 + 1)},
    )
    assert oversized_preview.status_code == 413

    oversized_frame = client.post(
        "/api/webcam/missing/frame",
        content=b"x",
        headers={"Content-Length": str(20 * 1024 * 1024 + 1)},
    )
    assert oversized_frame.status_code == 413

    invalid_len = client.post(
        "/api/webcam/missing/preview-frame",
        content=b"x",
        headers={"Content-Length": "not-a-number"},
    )
    assert invalid_len.status_code == 400

    assert server._same_origin("https://studio.example.ts.net", "studio.example.ts.net")
    assert server._same_origin("https://studio.example.ts.net", "studio.example.ts.net", expected_scheme="https")
    assert not server._same_origin("http://studio.example.ts.net", "studio.example.ts.net", expected_scheme="https")
    assert not server._same_origin("https://attacker.example", "studio.example.ts.net")
    assert not server._same_origin("null", "studio.example.ts.net")
    assert not server._same_origin("https://", "")

    # Scheme mismatch: HTTP Origin against HTTPS request (X-Forwarded-Proto: https) is rejected
    downgraded_post = client.post(
        "/api/webcam/register",
        json={"id": "blocked-scheme", "name": "Blocked Scheme"},
        headers={
            "Origin": "http://studio.example.ts.net",
            "Host": "studio.example.ts.net",
            "X-Forwarded-Proto": "https",
        },
    )
    assert downgraded_post.status_code == 403

    matching_https_post = client.post(
        "/api/webcam/register",
        json={"id": "ios-web:httpsok", "name": "HTTPS OK"},
        headers={
            "Origin": "https://studio.example.ts.net",
            "Host": "studio.example.ts.net",
            "X-Forwarded-Proto": "https",
        },
    )
    assert matching_https_post.status_code == 200

    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws", headers={"Origin": "https://attacker.example"}):
            pass
    assert closed.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as closed_scheme:
        with client.websocket_connect(
            "/ws",
            headers={
                "Origin": "http://studio.example.ts.net",
                "Host": "studio.example.ts.net",
                "X-Forwarded-Proto": "https",
            },
        ):
            pass
    assert closed_scheme.value.code == 1008

    with client.websocket_connect(
        "/ws",
        headers={
            "Origin": "https://studio.example.ts.net",
            "Host": "studio.example.ts.net",
            "X-Forwarded-Proto": "https",
        },
    ) as ws_ok:
        first_msg = json.loads(ws_ok.receive_text())
        assert first_msg["type"] == "sync_status"


def test_install_urls_public_origin_and_lan_opt_in(monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    import ledmap.api.server as srv

    client = TestClient(srv.app)

    # 1. Localhost HTTP request with LEDMAP_PUBLIC_ORIGIN returns configured HTTPS origin (no :8443 or LAN URLs)
    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", "https://studio.example.ts.net")
    monkeypatch.setattr(srv.state, "https_sidecar", None)

    r_local = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
    assert r_local.status_code == 200
    local_urls = [u["url"] for u in r_local.json()["urls"]]
    assert local_urls == [
        "https://studio.example.ts.net/cam",
        "https://studio.example.ts.net/install",
    ]
    assert not any(":8443" in u or u.startswith("http://") for u in local_urls)

    # 2. Validated HTTPS forwarded request takes precedence over LEDMAP_PUBLIC_ORIGIN
    r_proxy = client.get(
        "/api/install-urls",
        headers={
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "proxy.example.ts.net",
        },
    )
    assert r_proxy.status_code == 200
    assert [u["url"] for u in r_proxy.json()["urls"]] == [
        "https://proxy.example.ts.net/cam",
        "https://proxy.example.ts.net/install",
    ]

    # 3. Invalid / non-HTTPS / loopback / poisoned LEDMAP_PUBLIC_ORIGIN values are safely ignored
    for bad_origin in (
        "http://studio.example.ts.net",
        "https://127.0.0.1",
        "https://localhost",
        "https://[::1]",
        "https://0.0.0.0",
        "https://studio.example.ts.net/evil",
        "https://user@studio.example.ts.net",
        "https://studio.example.ts.net?x=1",
        "https://studio.example.ts.net#frag",
        "https://studio.example.ts.net\r\nX-Test: 1",
    ):
        monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", bad_origin)
        assert srv._configured_public_origin() is None
        r_ignored = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
        assert r_ignored.status_code == 200
        assert r_ignored.json()["urls"] == []

    # 4. Trusted LAN opt-in (LEDMAP_BIND_HOST=0.0.0.0) with active sidecar advertises LAN :8443/cam + :8780/install
    monkeypatch.delenv("LEDMAP_PUBLIC_ORIGIN", raising=False)
    monkeypatch.setenv("LEDMAP_BIND_HOST", "0.0.0.0")
    monkeypatch.setattr(srv.state, "https_sidecar", SimpleNamespace(active=True))

    r_lan = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
    assert r_lan.status_code == 200
    lan_urls = [u["url"] for u in r_lan.json()["urls"]]
    assert any(u.endswith(":8443/cam") for u in lan_urls)
    assert any(u.endswith(":8780/install") for u in lan_urls)

    # 5. Trusted LAN opt-in with HTTPS sidecar disabled omits dead :8443/cam URL
    monkeypatch.setattr(srv.state, "https_sidecar", SimpleNamespace(active=False, bind_host=""))
    r_lan_no_tls = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
    assert r_lan_no_tls.status_code == 200
    lan_no_tls_urls = [u["url"] for u in r_lan_no_tls.json()["urls"]]
    assert not any(":8443/cam" in u for u in lan_no_tls_urls)
    assert any(u.endswith(":8780/install") for u in lan_no_tls_urls)

    # 5b. Tailnet + LAN Web Cam (--lan-cam: loopback HTTP + non-loopback :8443 sidecar)
    # advertises BOTH Tailnet HTTPS URLs AND Wi-Fi LAN :8443/cam (omitting dead loopback :8780 HTTP)
    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", "https://studio.example.ts.net")
    monkeypatch.setattr(srv.state, "https_sidecar", SimpleNamespace(active=True, bind_host="192.168.50.10"))
    r_hybrid = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
    assert r_hybrid.status_code == 200
    hybrid_urls = [u["url"] for u in r_hybrid.json()["urls"]]
    assert hybrid_urls == [
        "https://studio.example.ts.net/cam",
        "https://studio.example.ts.net/install",
        "https://192.168.50.10:8443/cam",
    ]

    # Loopback-only :8443 sidecar must NOT advertise LAN :8443/cam
    monkeypatch.setattr(srv.state, "https_sidecar", SimpleNamespace(active=True, bind_host="127.0.0.1"))
    r_loopback_tls = client.get("/api/install-urls", headers={"Host": "127.0.0.1:8780"})
    assert r_loopback_tls.status_code == 200
    assert [u["url"] for u in r_loopback_tls.json()["urls"]] == [
        "https://studio.example.ts.net/cam",
        "https://studio.example.ts.net/install",
    ]

    # 6. Poisoned X-Forwarded-Host on /api/install-urls is rejected with 400
    r_bad = client.get(
        "/api/install-urls",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example/<script>"},
    )
    assert r_bad.status_code == 400


def test_https_sidecar_bind_host_defaults_and_env(tmp_path, monkeypatch):
    import socket as real_socket
    from types import SimpleNamespace
    from ledmap.api import tls

    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    monkeypatch.delenv("LEDMAP_HTTPS_BIND_HOST", raising=False)
    monkeypatch.delenv("LEDMAP_DISABLE_HTTPS", raising=False)

    created_configs: list[object] = []
    probed_targets: list[tuple[str, int]] = []

    class FakeServer:
        def __init__(self, config):
            self.config = config
            self.should_exit = False
            created_configs.append(config)

        async def serve(self):
            return None

    class FakeSocket:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def settimeout(self, _timeout):
            pass

        def connect_ex(self, addr):
            probed_targets.append(addr)
            return 1  # port not yet bound

    fake_socket_mod = SimpleNamespace(
        AF_INET=real_socket.AF_INET,
        AF_INET6=real_socket.AF_INET6,
        SOCK_STREAM=real_socket.SOCK_STREAM,
        socket=FakeSocket,
    )
    monkeypatch.setattr(tls, "ensure_self_signed_cert", lambda d: (d / "cert.pem", d / "key.pem"))
    monkeypatch.setattr(tls.uvicorn, "Server", FakeServer)
    monkeypatch.setattr(tls, "socket", fake_socket_mod)

    async def run():
        # 1. Default loopback bind
        s_default = tls.HttpsSidecar(object(), tmp_path / "tls1", port=18443)
        assert s_default.resolved_host() == "127.0.0.1"
        assert await s_default.start() is True
        assert s_default.bind_host == "127.0.0.1"
        assert created_configs[-1].host == "127.0.0.1"
        assert probed_targets[-1] == ("127.0.0.1", 18443)
        await s_default.stop()

        # 2. Explicit wildcard opt-in via LEDMAP_BIND_HOST probes 127.0.0.1 and binds 0.0.0.0
        monkeypatch.setenv("LEDMAP_BIND_HOST", "0.0.0.0")
        s_wild = tls.HttpsSidecar(object(), tmp_path / "tls2", port=18444)
        assert s_wild.resolved_host() == "0.0.0.0"
        assert await s_wild.start() is True
        assert s_wild.bind_host == "0.0.0.0"
        assert created_configs[-1].host == "0.0.0.0"
        assert probed_targets[-1] == ("127.0.0.1", 18444)
        await s_wild.stop()

        # 2b. LEDMAP_HTTPS_BIND_HOST overrides loopback LEDMAP_BIND_HOST for LAN Web Cam mode
        monkeypatch.setenv("LEDMAP_BIND_HOST", "127.0.0.1")
        monkeypatch.setenv("LEDMAP_HTTPS_BIND_HOST", "0.0.0.0")
        s_lan_cam = tls.HttpsSidecar(object(), tmp_path / "tls2b", port=18447)
        assert s_lan_cam.resolved_host() == "0.0.0.0"
        assert await s_lan_cam.start() is True
        assert s_lan_cam.bind_host == "0.0.0.0"
        assert probed_targets[-1] == ("127.0.0.1", 18447)
        await s_lan_cam.stop()
        monkeypatch.delenv("LEDMAP_HTTPS_BIND_HOST", raising=False)

        # 3. Specific interface bind via LEDMAP_BIND_HOST
        monkeypatch.setenv("LEDMAP_BIND_HOST", "100.64.1.2")
        s_iface = tls.HttpsSidecar(object(), tmp_path / "tls3", port=18445)
        assert await s_iface.start() is True
        assert created_configs[-1].host == "100.64.1.2"
        assert probed_targets[-1] == ("100.64.1.2", 18445)
        await s_iface.stop()

        # 4. LEDMAP_DISABLE_HTTPS=1 disables sidecar completely
        before_count = len(created_configs)
        monkeypatch.setenv("LEDMAP_DISABLE_HTTPS", "1")
        s_disabled = tls.HttpsSidecar(object(), tmp_path / "tls4", port=18446)
        assert await s_disabled.start() is False
        assert s_disabled.active is False
        assert len(created_configs) == before_count

    asyncio.run(run())


def test_browser_webcam_longpoll_capture_and_tls_cert(tmp_path):
    import cv2
    from ledmap.api.tls import ensure_self_signed_cert

    # 1. Verify self-signed LAN TLS cert generation
    cert_path, key_path = ensure_self_signed_cert(tmp_path / "tls", ips=["192.168.0.99"])
    assert cert_path.exists() and key_path.exists()
    assert "BEGIN CERTIFICATE" in cert_path.read_text()

    # 2. Verify full browser webcam register -> capture_single -> long-poll -> frame upload round-trip
    async def run():
        fleet = CameraFleetManager()
        try:
            node = fleet.register_webcam(
                camera_id="ios-web:abc123",
                name="iPhone Web (abc123)",
                model="iPhone Safari",
                platform="ios",
                width=64,
                height=48,
                gravity_cam=[0.0, 1.0, 0.0],
            )
            assert node.transport == "browser"
            assert node.platform == "ios"

            # Encode a real test JPEG
            raw = np.zeros((48, 64, 3), dtype=np.uint8)
            raw[20:28, 28:36] = (0, 255, 128)
            ok_enc, buf = cv2.imencode(".jpg", raw)
            assert ok_enc
            jpeg_bytes = buf.tobytes()

            async def simulated_safari():
                cmd = await fleet.poll_webcam_command(node.id, timeout=3.0)
                assert cmd is not None and cmd["cmd"] == "capture"
                submitted = fleet.submit_webcam_frame(
                    node.id,
                    req_id=cmd["req_id"],
                    jpeg_bytes=jpeg_bytes,
                    timestamp_ns=123456789,
                    width=64,
                    height=48,
                )
                assert submitted is True

            safari_task = asyncio.create_task(simulated_safari())
            img, ts = await fleet.capture_single(node)
            await safari_task

            assert img.shape == (48, 64, 3)
            assert ts == 123456789
            assert fleet.get_webcam_latest_jpeg(node.id) == jpeg_bytes

            cfg_res = await fleet.configure_camera(node.id, {"led_preset": True})
            assert cfg_res["ok"] is True and cfg_res["browser_best_effort"] is True

            pending = asyncio.create_task(fleet.capture_single(node))
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="capture"):
                fleet.pause_webcam(node.id)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            fleet.pause_webcam(node.id)
            assert not node.online and node.enabled
            assert node not in fleet.get_enabled_cameras()
            assert not fleet.submit_webcam_preview(node.id, jpeg_bytes)
            assert await fleet.poll_webcam_command(node.id) is None
            resumed = fleet.register_webcam(node.id, node.name)
            assert resumed in fleet.get_enabled_cameras()
            assert await fleet.poll_webcam_command(node.id, timeout=0.01) == {"cmd": "noop"}
        finally:
            await fleet._client.aclose()

    asyncio.run(run())


def test_studio_busy_status_and_phone_completion_chime():
    from fastapi.testclient import TestClient
    from ledmap.api import server

    client = TestClient(server.app)

    # Reset status cleanly for test isolation
    server.state.busy = False
    server.state.scanning = False
    base_seq = server.state.completion_seq

    r0 = client.get("/api/status")
    assert r0.status_code == 200
    s0 = r0.json()
    assert s0["busy"] is False
    assert s0["completion_seq"] == base_seq

    # Register a webcam and verify status is embedded in register & preview-frame responses
    reg = client.post(
        "/api/webcam/register",
        json={"id": "ios-web:stattest", "name": "iPhone Status Test", "platform": "ios", "width": 64, "height": 48},
    )
    assert reg.status_code == 200
    assert reg.json()["status"]["busy"] is False

    # Enter busy state -> /api/status reports busy, mutating endpoints return 409 Conflict
    server.state.begin_work("scan", "Scanning LEDs...", stage="coding", pct=42)
    try:
        r_busy = client.get("/api/status")
        assert r_busy.status_code == 200
        sb = r_busy.json()
        assert sb["busy"] is True
        assert sb["pct"] == 42
        assert sb["message"] == "Scanning LEDs..."

        r_conflict = client.post("/api/map/paint-coverage")
        assert r_conflict.status_code == 409
        assert client.post("/api/webcam/ios-web:stattest/pause").status_code == 409

        r_prev = client.post(
            "/api/webcam/ios-web:stattest/preview-frame?w=64&h=48",
            content=b"\xff\xd8\xff\xd9",
            headers={"Content-Type": "image/jpeg"},
        )
        assert r_prev.status_code == 200
        assert r_prev.json()["status"]["busy"] is True
    finally:
        server.state.finish_work("ok", "R99: 500/500 LEDs")

    r_done = client.get("/api/status")
    sd = r_done.json()
    assert sd["busy"] is False
    assert sd["completion_seq"] == base_seq + 1
    assert sd["last_completion_status"] == "ok"
    assert sd["last_completion_message"] == "R99: 500/500 LEDs"
    assert client.post("/api/webcam/ios-web:stattest/pause").status_code == 200
    assert client.post("/api/webcam/missing/pause").status_code == 404

    # /cam page includes busy lock + Terran advisor voice playback
    r_cam = client.get("/cam")
    assert r_cam.status_code == 200
    assert "playDoneSound" in r_cam.text
    assert "playScanStartedSound" in r_cam.text
    assert "applyStudioStatus" in r_cam.text
    assert "is-busy" in r_cam.text
    assert "paint_after_scan: true" in r_cam.text
    assert "/?touch=1" in r_cam.text

    # /api/audio serves both Terran advisor MP3 clips
    for clip in ("scan_started.mp3", "scan_complete.mp3"):
        ra = client.get(f"/api/audio/{clip}")
        assert ra.status_code == 200
        assert ra.headers["content-type"].startswith("audio/mpeg")
        assert len(ra.content) > 5000

