import numpy as np
import pytest

from ledmap.engine.audio_dsp import Envelope, estimate_delay_ms


def test_band_envelopes_are_independent_and_fade_to_black():
    env = Envelope()
    assert env.push(0, 0.0001, 0, 0) == (0, 0, 0)
    burst = env.push(0.01, 1, 0, 0)
    assert 0 < burst[0] < 0.12 and burst[1:] == (0, 0)
    assert env.push(0.009, 0, 1, 1) == burst
    assert burst[0] * 0.95 < env.push(0.02, 0, 0, 0)[0] < burst[0]
    assert env.push(0.03, np.nan, 0, 0)[1:] == (0, 0)
    for i in range(4, 400):
        value = env.push(i / 100, 0, 0, 0)
    assert value == (0, 0, 0)


def test_steady_music_adapts_without_pinning_the_loudest_band():
    env = Envelope()
    for i in range(1500):
        levels = env.push(i / 100, 0.8, 0.1, 0.01)
    assert levels == pytest.approx((0.5, 0.5, 0.5), abs=0.01)
    assert env.push(15, 0.8, 0.3, 0.01)[1] > levels[1]


def test_distinct_beats_without_retriggering_sustained_notes():
    env = Envelope()
    hits = []
    for i in range(500):
        env.push(i / 100, 0.2 if i < 150 or 200 <= i < 215 or 240 <= i < 255 else 0., 0., 0.)
        if env.trace[1]:
            hits.append(i)
    assert hits == [0, 200, 240]
    assert env.motion == (0., 0., 0.)


@pytest.mark.parametrize("mid, high", [(0.08, 0.), (0., 0.08)])
def test_fast_beats_without_bass_drive_trace_and_smooth_motion(mid, high):
    env = Envelope()
    hits, motion = [], []
    for i in range(100):
        env.push(i / 100, 0., mid if i in (0, 25) else 0., high if i in (0, 25) else 0.)
        if env.trace[1]:
            hits.append(i)
        motion.append(env.motion[0])
    assert hits == [0, 25]
    assert motion[12] > 0.9 and motion[37] > 0.9
    assert max(abs(np.diff(motion))) < 0.13


@pytest.mark.parametrize("period", [40, 50, 60])
def test_tracks_soft_beats_through_offbeat_treble_then_stops(period):
    env = Envelope()
    hits = []
    for i in range(24 * period):
        beat, tick = divmod(i, period)
        mid = 0.015
        high = 0.01
        if tick < 4:
            mid += 0.1 if beat < 8 else 0.01
        if beat >= 10 and period // 2 <= tick < period // 2 + 3:
            high += 0.005
        if beat >= 20:
            mid = high = 0.
        env.push(i / 100, 0., mid, high)
        if env.trace[1]:
            hits.append(i)
    assert hits == list(range(0, 20 * period, period))
    assert env.motion[0] == 0.


def test_fractional_hops_and_tempo_change():
    env = Envelope()
    for start, bpm in [(0, 163), (1200, 120)]:
        for i in range(1200):
            nearest = round(i * bpm / 6000) * 6000 / bpm
            t = (start + i) / 100
            env.push(t, 0.2 if abs(i - nearest) < 0.5 else 0., 0., 0.)
            if i >= 800:
                assert env.bpm(t) == pytest.approx(bpm, abs=1)


def test_sensitivity_finds_soft_notes_and_tempo_expires_in_silence():
    quiet, sensitive = Envelope(), Envelope()
    counts = [0, 0]
    for tick in range(1000):
        mid = 0.035 if tick % 50 < 4 else 0.02
        for i, env in enumerate((quiet, sensitive)):
            env.push(tick / 100, 0., mid, 0., sensitivity=i)
            counts[i] += bool(env.trace[1])
    assert counts[1] > counts[0]
    assert sensitive.bpm(10) == 120
    assert sensitive.bpm(12) is None


@pytest.mark.parametrize("delay", [0.0, 0.187, 0.85, 1.24])
def test_delay_matches_noisy_unevenly_sampled_music(delay):
    rng = np.random.default_rng(13)
    times = np.arange(0, 8, 0.01)
    ref = times + rng.uniform(-0.001, 0.001, len(times))
    mic = times[20:] + rng.uniform(-0.002, 0.002, len(times) - 20)
    music = np.convolve(rng.exponential(0.1, len(ref)), np.ones(5) / 5, "same")
    direct = np.interp(mic - delay, ref, music)
    echo = np.interp(mic - delay - 0.035, ref, music)
    room = 0.09 * direct + 0.03 * echo + rng.uniform(0, 0.003, len(mic))
    previous = [(-3.0, 0.0)]  # Playback had paused before this sync check.
    ms = estimate_delay_ms(previous + list(zip(ref, music)), list(zip(mic, room)))
    assert ms == pytest.approx(delay * 1000, abs=10)


def test_uncertain_sync_rejected():
    rng = np.random.default_rng(99)
    t = np.arange(0, 8, 0.01)
    music = list(zip(t, rng.random(len(t))))
    beats = list(zip(t, 0.2 + 0.1 * np.cos(4 * np.pi * t)))
    for heard in ([], music[:300], music[:200] + music[300:],
                  list(zip(t, t * 0)), list(zip(t, rng.random(len(t))))):
        with pytest.raises(ValueError):
            estimate_delay_ms(music, heard)
    with pytest.raises(ValueError, match="repetitive"):
        estimate_delay_ms(beats, beats)
