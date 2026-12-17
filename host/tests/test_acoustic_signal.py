"""Audio Sync fixtures use ESP32 byte offsets, independent of the decoder."""
import struct

import pytest

from ledmap.engine.acoustic_signal import AcousticSignal


def packet(raw=12, bands=None):
    data = bytearray(44)
    data[:6] = b"00002\0"
    struct.pack_into("<ffB", data, 8, raw, 10., 1)
    data[18:34] = bytes(bands if bands is not None else [raw] * 16)
    struct.pack_into("<ff", data, 36, 1024., 440.)
    return bytes(data)


@pytest.fixture
def live():
    engine = AcousticSignal()
    engine._listen = engine._stop.wait  # Drive packet arrival and time deterministically.
    engine.configure({"192.0.2.1": "a", "192.0.2.2": "b", "192.0.2.3": "c"}, 11988, False)
    yield engine
    engine.close()


def test_v2_and_allowlist(live):
    valid = packet(200, range(16))
    for bad in (valid[:-1], valid + b"\0", b"00001\0" + valid[6:],
                packet(float('nan'), range(16)), packet(-1, range(16)),
                valid[:-4] + struct.pack("<f", float("inf"))):
        live._receive("192.0.2.1", bad, 0.)
    live._receive("192.0.2.4", valid, 0.)
    assert not any(mic["online"] for mic in live.sample(.01, .5, .65).values())
    live._receive("192.0.2.1", valid, .05)
    live._receive("192.0.2.1", valid, .051)
    a = live.sample(.06, .5, .65)["a"]
    assert a["pps"] == 1 and a["online"] and a["age_ms"] == pytest.approx(10)
    assert a["level"] == pytest.approx(200 / 255)
    assert a["bands"] == pytest.approx([i / 255 for i in range(16)])
    assert a["activity"] == 0 and a["learning"] == 15.


def feed(live, tick, levels, suppression=.8, music=0.):
    now = tick / 25.
    for i, level in enumerate(levels, start=1):
        live._receive(f"192.0.2.{i}", packet(level), now)
    return live.sample(now, .5, suppression, music)


def test_independent_learning_distributed_music_and_local_hit(live):
    room = [10, 45, 22]
    for t in range(400):
        state = feed(live, t, room)
    assert [mic["background"] for mic in state.values()] == pytest.approx([v / 255 for v in room])
    assert not any(m["activity"] or m["learning"] for m in state.values())
    # A loud shared beat arrives at the other two nodes 40 and 80 ms later.
    for t in range(400, 410):
        levels = room.copy()
        if t < 403:
            levels[t - 400] = 255
        state = feed(live, t, levels, music=1.)
        assert all(m["activity"] < .2 for m in state.values())
    for t in range(410, 421):
        state = feed(live, t, [150, 45, 22])
    assert state["a"]["activity"] > .95
    assert state["b"]["activity"] < .2
    assert state["a"]["background"] == pytest.approx(10 / 255)
    live.reset("a")
    state = feed(live, 421, room)
    assert state["a"]["learning"] == 15
    assert state["b"]["learning"] == 0


def test_offline_fade_and_relearn(live):
    for t in range(380):
        feed(live, t, [10])
    for t in range(380, 390):
        state = feed(live, t, [130])
    assert state["a"]["activity"] > .95
    for t in range(390, 455):
        state = feed(live, t, [])
    assert not state["a"]["online"] and state["a"]["activity"] == 0
    assert feed(live, 455, [200])["a"]["learning"] == 15.


def test_simulation_lifecycle():
    engine = AcousticSignal()
    sources = {"a": "a", "b": "b"}
    engine.configure(sources, 11988, True)
    assert engine._thread is None
    engine.inject({"a": .85, "b": .3, "unknown": 1})
    engine.configure(sources, 11988, True)
    initial = engine.sample(0., .5, .65)
    assert 0 < initial["b"]["activity"] < initial["a"]["activity"]
    for t in range(1, 20):
        state = engine.sample(t / 25., .5, .65)
    assert state["a"]["activity"] == pytest.approx(.85)
    assert state["b"]["activity"] == pytest.approx(.3)
    for t in range(20, 150):
        state = engine.sample(t / 25., .5, .65)
    assert state["a"]["activity"] < .01
    engine.configure({}, 11988, False)
    assert engine.sample(6., .5, .65) == {}


def test_source_change_and_short_packet_gap(live):
    feed(live, 0, [11, 15])
    live.configure({"192.0.2.4": "a"}, 11988, False)
    live._receive("192.0.2.1", packet(200), .1)
    state = live.sample(.1, .5, 0.)
    assert list(state) == ["a"] and state["a"]["pps"] == 1
    live._receive("192.0.2.4", packet(90), .2)
    state = live.sample(.2, .5, 0.)
    assert state["a"]["pps"] == 2 and state["a"]["level"] == pytest.approx(90/255)
    assert state["a"]["learning"] == pytest.approx(14.8)
    live.configure({}, 11988, False)
    assert live._thread is None and live.sample(.3, .5, 0.) == {}
