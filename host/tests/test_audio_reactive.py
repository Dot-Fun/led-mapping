import asyncio
import os
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from fastapi import WebSocketDisconnect

from ledmap.api import server
from ledmap.engine import audio
from ledmap.engine.runner import _motion_scale
from ledmap.models import StudioSettings
from ledmap.storage import ProjectStore


def route(uid):
    return dict(type="route", uid=uid, name=uid, transport="bluetooth", latency_ms=180)


async def test_sync_is_repeatable_per_device_and_failure_preserves_profile(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path)
    settings = StudioSettings()
    capture = audio.AudioReactive(lambda: settings, lambda: store.save_studio_settings(settings))
    capture.process = Mock()
    capture.process.stdin.is_closing.return_value = False
    await capture._event(route("a"))
    capture.update("a", 25, True)
    capture.process.stdin.write.assert_called_once_with(b"calibrate\n")
    with pytest.raises(ValueError):
        capture.update("a", None, True)
    with monkeypatch.context() as patch:
        patch.setattr(audio, "estimate_delay_ms", lambda *_: 195)
        await capture._event({"type": "mic_done"})
    saved = capture.state()
    assert saved["measured_ms"] == 195 and saved["calibrated_at"]
    capture.update("a", None, True)
    await capture._event({"type": "mic_done"})
    assert capture.state()["error"] and capture.profile.measured_ms == 195
    capture.update("a", None, True)
    await capture._event(route("b"))
    await capture._event({"type": "mic_done"})
    assert capture.profile.measured_ms is None and capture.profile.trim_ms == 0
    with pytest.raises(ValueError):
        capture.update("a", 0, False)
    settings = store.load_studio_settings()
    await capture._event(route("a"))
    assert capture.state() == saved


def test_legacy_strength_maps_once_and_preserves_speaker_settings(tmp_path):
    store = ProjectStore(tmp_path)
    assert store.load_studio_settings().audio_strength == 0.5
    store.settings_path().write_text('{"audio_strength":1,"audio_speakers":{"bt":{"trim_ms":15}}}')
    settings = store.load_studio_settings()
    assert settings.audio_strength == 0.5 and settings.audio_speakers["bt"].trim_ms == 15
    settings.audio_strength = 0.8
    store.save_studio_settings(settings)
    assert store.load_studio_settings() == settings


async def test_audio_clock_interpolates_and_recovers_from_stale_samples():
    st = StudioSettings()
    capture = audio.AudioReactive(lambda: st, lambda: None)
    await capture._event(route("a"))
    frame = (0.1, 0., 0., 0.1, 0., 0., 0., 0., 0.)
    capture.history.extend([(9.85, audio.SILENCE), (9.95, frame)])
    # 180ms output less 20ms light pipeline and 60ms attack gives 100ms of history.
    assert capture.sample(10, 20) == pytest.approx(tuple(v * 0.5 for v in frame))
    capture.update("a", 50, False)
    assert capture.sample(10.02, 20) == pytest.approx(tuple(v * 0.2 for v in frame))
    capture.update("a", -500, False)
    assert capture.sample(10.08, 20) == pytest.approx(frame)
    assert capture.state()["limited"]
    assert capture.sample(11, 20) == audio.SILENCE


async def test_subprocess_pipe_lifecycle(tmp_path, monkeypatch):
    helper = tmp_path / "open"
    helper.write_text("""#!/bin/sh
test "$1 $2 $3 $4 $6" = "-n -g -W -i -o" && test -p "$5" && test -p "$7" || exit 1
exec <"$5" >"$7"
echo '{"type":"route","uid":"usb","name":"Speaker","transport":"other","latency_ms":0}'
echo '{"type":"sample","t":1,"level":0.2,"bass":0.1,"mid":0.1,"high":0}'
while read command; do
  echo '{"type":"mic_error","message":"Microphone denied"}'
done
""")
    helper.chmod(0o700)
    monkeypatch.setattr(audio, "HELPER", tmp_path)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    capture = audio.AudioReactive(StudioSettings, lambda: None)
    await capture.start()
    try:
        async with asyncio.timeout(3):
            while not capture.history:
                await asyncio.sleep(0.01)
            capture.update("usb", None, True)
            while capture.status == "calibrating":
                await asyncio.sleep(0.01)
            assert capture.error == "Microphone denied"
    finally:
        await capture.stop()
    assert not capture.history and capture.status == "off"
    assert list(tmp_path.iterdir()) == [helper]


def test_audio_api_validation_and_missing_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "HELPER", tmp_path / "missing")
    monkeypatch.setattr(server.state, "store", ProjectStore(tmp_path))
    monkeypatch.setattr(server.state, "studio_settings", StudioSettings())
    with TestClient(server.app) as client:
        assert client.get("/api/audio-reactive").json()["status"] == "off"
        assert client.post("/api/settings", json={"audio_strength": 2}).status_code == 422
        for key in ("audio_sensitivity", "audio_pulse", "audio_flow", "audio_shimmer"):
            assert client.post("/api/settings", json={key: -0.01}).status_code == 422
        mix = dict(audio_sensitivity=0.8, audio_pulse=0, audio_flow=2, audio_shimmer=0.5)
        saved = client.post("/api/settings", json=mix).json()["settings"]
        assert all(saved[key] == value for key, value in mix.items())
        assert client.post("/api/audio-reactive", json={"uid": "a", "trim_ms": -501}).status_code == 422
        assert client.post("/api/audio-reactive", json={"uid": "a", "calibrate": True},
                           headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 403
        assert client.post("/api/audio-reactive", json={"uid": "a", "trim_ms": 0}).status_code == 409
        assert client.post("/api/settings", json={"audio_enabled": True}).is_success
        assert client.get("/api/effects").json()["state"]["audio"]["status"] == "error"
        assert client.post("/api/settings", json={"audio_enabled": False}).is_success
        assert not server.state.store.load_studio_settings().audio_enabled


async def test_delayed_output_plays_the_last_buffered_frames_after_capture_stops():
    capture = audio.AudioReactive(StudioSettings, lambda: None)
    await capture._event(route("bluetooth"))
    capture.profile.measured_ms = 800
    frame = (0.1,) + (0.,) * 8
    capture.history.extend([(10., frame), (10.1, frame)])
    assert capture.sample(10.75, 20)[0] == pytest.approx(0.1)
    assert capture.sample(11., 20) == audio.SILENCE


def test_motion_mix_is_independent_and_bounded():
    settings = StudioSettings(audio_strength=1., audio_pulse=2., audio_flow=0., audio_shimmer=0.5)
    capture = audio.AudioReactive(lambda: settings, lambda: None)
    capture.history.extend([(1., (1.,) * 9), (2., (1.,) * 9)])
    for i in range(50):
        frame = capture.sample(1 + i / 100, 0)
    assert frame == pytest.approx((1., 0., 0.5, 1.5, 0., 0.75, 1.5, 0., 0.75))
    settings.audio_strength = 0.
    for i in range(50, 110):
        frame = capture.sample(1 + i / 100, 0)
    assert frame == audio.SILENCE


@pytest.mark.parametrize("strength, peak", [(0.5, 1.), (1., 1.5)])
async def test_kick_accelerates_smoothly_and_settles(strength, peak):
    settings = StudioSettings(audio_strength=strength)
    capture = audio.AudioReactive(lambda: settings, lambda: None)
    await capture._event(route("speaker"))
    capture.profile.measured_ms = 300
    for i in range(60):
        bass = 0.1 if 10 <= i < 22 else 0.
        await capture._event(dict(type="sample", t=i / 100, bass=bass, mid=0., high=0., level=bass))
    frames = [capture.sample(i / 1000, 20) for i in range(300, 1201, 20)]
    pulse = [frame[3] for frame in frames]
    tail = [frame[6] for frame in frames]
    assert pulse[0] == pulse[-1] == 0 and max(pulse) > 0.9 * peak
    assert tail.index(max(tail)) > pulse.index(max(pulse)) + 5
    assert max(abs(b - a) for a, b in zip(pulse, pulse[1:])) <= 0.16001 * peak
    assert (2 if strength == 0.5 else 3) < max(map(_motion_scale, frames)) < (3 if strength == 0.5 else 4.2)
    assert _motion_scale(frames[-1]) == 1


async def test_audio_trace_matches_light_attack_and_resets_on_route(monkeypatch):
    # Exercise the old gentle 35% setting on the expanded slider.
    capture = audio.AudioReactive(lambda: StudioSettings(audio_strength=0.175), lambda: None)
    await capture._event(route("speaker"))
    capture.profile.measured_ms = 300
    capture.update("speaker", 25, False)
    for i in range(60):
        await capture._event(dict(type="sample", t=i / 100, bass=0.1 if 10 <= i < 22 else 0,
                                  mid=0., high=0., level=0.1))
    with TestClient(server.app) as client, monkeypatch.context() as patch:
        patch.setattr(server.state, "audio", capture)
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect("/ws/audio", headers={"Origin": "https://other.example"}):
                pass
        assert closed.value.code == 1008
        with client.websocket_connect("/ws/audio") as ws:
            msg = ws.receive_json()
            assert msg["delay_ms"] == 300 and msg["trim_ms"] == 25
            assert [t for t, _, beat, _ in msg["samples"] if beat] == [0.1]
            assert msg["bpm"] is None
            assert len(msg["motion"]) == len(msg["samples"])
            assert msg["motion"][22][0] > 0.9
            ws.send_text("ping")
            while not (reply := ws.receive_json()).get("pong"):
                assert not reply["samples"]
            assert reply["now"] >= msg["now"]
    # At 300ms speaker delay + 25ms trim - 20ms LED lag, the kick is halfway up.
    pulse = [capture.sample(i / 1000, 20)[3] for i in range(305, 606, 10)]
    assert pulse[3] == 0 and 0.18 < pulse[10] < 0.37 and max(pulse) > 0.4
    assert max(abs(b-a) for a, b in zip(pulse, pulse[1:])) <= 0.03501
    await capture._event(route("new"))
    assert not capture.trace
