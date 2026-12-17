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
