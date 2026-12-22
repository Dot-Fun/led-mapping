"""Focused tests for RAD-815 LEDMAP_PUBLIC_ORIGIN validation and X-Studio-Host resolution."""
from __future__ import annotations

import pytest

from ledmap.api import server as srv
from ledmap.cameras import manager as cam_manager
from ledmap.cameras.manager import CameraFleetManager, configured_public_origin


def test_configured_public_origin_valid_https(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        ("https://studio.example.ts.net", "https://studio.example.ts.net"),
        ("HTTPS://Studio.Example.ts.net:443/", "https://studio.example.ts.net"),
        ("  https://studio.example.ts.net:8443/  ", "https://studio.example.ts.net:8443"),
        ("https://100.64.10.20", "https://100.64.10.20"),
        ("https://[fd7a:115c:a1e0::1]:8443", "https://[fd7a:115c:a1e0::1]:8443"),
    ]
    for raw, expected in cases:
        monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", raw)
        assert configured_public_origin() == expected


def test_configured_public_origin_rejects_invalid_and_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEDMAP_PUBLIC_ORIGIN", raising=False)
    assert configured_public_origin() is None

    bad_values = [
        "",
        "http://studio.example.ts.net",
        "https://localhost",
        "https://sub.localhost",
        "https://127.0.0.1:8780",
        "https://127.42.0.1",
        "https://[::1]",
        "https://0.0.0.0",
        "https://[::]",
        "https://user:pass@studio.example.ts.net",
        "https://studio.example.ts.net/subpath",
        "https://studio.example.ts.net?foo=1",
        "https://studio.example.ts.net#frag",
        "https://studio.example.ts.net:0",
        "https://studio.example.ts.net:99999",
        "https://studio.example.ts.net:",
        "https://studio.example.ts.net\r\nX-Injected: 1",
        "https://[::1",
        "https://intranet",
        "https://-bad.example.ts.net",
    ]
    for bad in bad_values:
        monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", bad)
        assert configured_public_origin() is None


def test_detect_studio_host_url_prefers_public_origin_and_falls_back_on_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cam_manager, "_detect_lan_ipv4", lambda: "192.168.1.44")

    monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", "https://studio.example.ts.net:443/")
    for bind_host in (None, "127.0.0.1", "0.0.0.0"):
        if bind_host is None:
            monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
        else:
            monkeypatch.setenv("LEDMAP_BIND_HOST", bind_host)
        assert CameraFleetManager._detect_studio_host_url(8780) == "https://studio.example.ts.net"

    monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", "http://studio.example.ts.net/evil")
    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    assert CameraFleetManager._detect_studio_host_url(8780) == "http://127.0.0.1:8780"
    monkeypatch.setenv("LEDMAP_BIND_HOST", "0.0.0.0")
    assert CameraFleetManager._detect_studio_host_url(8780) == "http://192.168.1.44:8780"


def test_detect_studio_host_url_loopback_default_and_non_loopback_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LEDMAP_PUBLIC_ORIGIN", raising=False)
    monkeypatch.setattr(cam_manager, "_detect_lan_ipv4", lambda: "192.168.1.44")

    for loopback in (None, "", "127.0.0.1", "::1", "localhost"):
        if loopback is None:
            monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
        else:
            monkeypatch.setenv("LEDMAP_BIND_HOST", loopback)
        assert CameraFleetManager._detect_studio_host_url(8780) == "http://127.0.0.1:8780"

    monkeypatch.setenv("LEDMAP_BIND_HOST", "0.0.0.0")
    assert CameraFleetManager._detect_studio_host_url(8780) == "http://192.168.1.44:8780"

    monkeypatch.setenv("LEDMAP_BIND_HOST", "10.0.0.25")
    assert CameraFleetManager._detect_studio_host_url(8780) == "http://10.0.0.25:8780"


def test_detect_lan_ipv4_works_on_linux_without_ifconfig(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FailingSocket:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def connect(self, *args: object, **kwargs: object) -> None:
            raise OSError("network unreachable")

        def close(self) -> None:
            pass

    monkeypatch.setattr(cam_manager.socket, "socket", _FailingSocket)
    monkeypatch.setattr(cam_manager.socket, "getaddrinfo", lambda *a, **kw: [])
    monkeypatch.setattr(cam_manager.shutil, "which", lambda cmd: "/sbin/ip" if cmd == "ip" else None)
    ip_out = (
        "1: lo    inet 127.0.0.1/8 scope host lo\n"
        "2: eth0  inet 10.20.30.40/24 brd 10.20.30.255 scope global eth0\n"
    )
    monkeypatch.setattr(cam_manager.subprocess, "check_output", lambda *a, **kw: ip_out)

    assert cam_manager._detect_lan_ipv4() == "10.20.30.40"


def test_camera_fleet_manager_and_server_share_public_origin_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert srv._configured_public_origin is configured_public_origin

    monkeypatch.setenv("LEDMAP_PUBLIC_ORIGIN", "https://studio.example.ts.net")
    monkeypatch.delenv("LEDMAP_BIND_HOST", raising=False)
    monkeypatch.delenv("LEDMAP_PORT", raising=False)

    mgr = CameraFleetManager()
    assert mgr._studio_host_url == "https://studio.example.ts.net"
    assert mgr._client.headers["X-Studio-Host"] == "https://studio.example.ts.net"


def test_set_lan_https_fallback_headers_and_cert_sha256(tmp_path) -> None:
    from ledmap.api.tls import cert_sha256_hex, ensure_self_signed_cert

    cert_path, _ = ensure_self_signed_cert(tmp_path, ips=["192.168.1.44"])
    sha = cert_sha256_hex(cert_path)
    assert sha is not None and len(sha) == 64

    mgr = CameraFleetManager()
    mgr.set_lan_https_fallback(8443, sha)
    assert mgr._client.headers["X-Studio-Lan-Port"] == "8443"
    assert mgr._client.headers["X-Studio-Cert-Sha256"] == sha

    mgr.set_lan_https_fallback(8443, None)
    assert "X-Studio-Lan-Port" not in mgr._client.headers
    assert "X-Studio-Cert-Sha256" not in mgr._client.headers


def test_reissued_lan_cert_keeps_its_key(tmp_path) -> None:
    from ledmap.api.tls import cert_sha256_hex, ensure_self_signed_cert

    cert_path, key_path = ensure_self_signed_cert(tmp_path, ips=["192.168.1.44"])
    first_cert, first_key = cert_sha256_hex(cert_path), key_path.read_bytes()

    ensure_self_signed_cert(tmp_path, ips=["10.0.0.7"])
    assert cert_sha256_hex(cert_path) != first_cert
    assert key_path.read_bytes() == first_key

    key_path.write_text("not a key")
    ensure_self_signed_cert(tmp_path, ips=["10.0.0.8"])
    assert b"PRIVATE KEY" in key_path.read_bytes()
