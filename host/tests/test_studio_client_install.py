from __future__ import annotations

from fastapi.testclient import TestClient

from ledmap.api import server


def test_install_urls_expose_studio_client_artifacts(monkeypatch, tmp_path):
    studio_apk = tmp_path / "studio.apk"
    studio_ipa = tmp_path / "studio.ipa"
    studio_apk.write_bytes(b"apk")
    studio_ipa.write_bytes(b"ipa")
    monkeypatch.setattr(server, "STUDIO_ANDROID_APK_PATH", studio_apk)
    monkeypatch.setattr(server, "STUDIO_IOS_IPA_PATH", studio_ipa)
    monkeypatch.setattr(server, "_is_loopback_bind", lambda: True)

    with TestClient(server.app) as client:
        response = client.get(
            "/api/install-urls",
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example.ts.net"},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["studio_android_available"] is True
    assert payload["studio_ios_available"] is True
    assert payload["studio_android_size_mb"] == 0.0
    assert payload["studio_ios_size_mb"] == 0.0


def test_studio_install_page_keeps_browser_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "STUDIO_ANDROID_APK_PATH", tmp_path / "missing.apk")
    monkeypatch.setattr(server, "STUDIO_IOS_IPA_PATH", tmp_path / "missing.ipa")

    with TestClient(server.app) as client:
        response = client.get(
            "/install?app=studio&platform=ios",
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "studio.example.ts.net"},
        )

    assert response.status_code == 200
    assert "Open Studio in Safari" in response.text
    assert "signed IPA" in response.text
