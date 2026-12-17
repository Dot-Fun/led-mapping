"""Smooth live band levels and measure acoustic delay from RMS histories."""
import math

import numpy as np


ENVELOPE_DELAY_MS = 60.0  # Time to half amplitude on a rising edge.


class Envelope:
    def __init__(self):
        self._last: float | None = None
        self._mean = [0.03] * 3
        self._value = [0.0] * 3

    def push(self, t: float, bass: float, mid: float, high: float) -> tuple[float, float, float]:
        """Normalize against each band's recent energy, then ease into changes."""
        if not math.isfinite(t) or (self._last is not None and t <= self._last):
            return tuple(self._value)
        dt = 0.01 if self._last is None else min(0.05, t - self._last)
        self._last = t
        adapt = 1 - math.exp(-dt / 3)
        attack = 1 - 2 ** (-dt * 1000 / ENVELOPE_DELAY_MS)
        release = 1 - math.exp(-dt / 0.32)
        for i, level in enumerate((bass, mid, high)):
            rms = max(0, level - 0.0005) if math.isfinite(level) else 0
            self._mean[i] += adapt * (rms - self._mean[i])
            target = rms / (rms + max(0.005, self._mean[i]))
            value = self._value[i]
            value += (attack if target > value else release) * (target - value)
            self._value[i] = value if value > 0.0001 else 0.0
        return tuple(self._value)


def estimate_delay_ms(output: list[tuple[float, float]], mic: list[tuple[float, float]]) -> float:
    """Find a distinct, repeatable match between output and microphone RMS."""
    incomplete = "Audio capture was interrupted. Keep music playing and try again."
    if len(output) < 100 or len(mic) < 100:
        raise ValueError(incomplete)
    end = min(output[-1][0], mic[-1][0])
    start = max(output[0][0], mic[0][0], end - 8)
    if not 5 <= end - start <= 8:
        raise ValueError(incomplete)
    grid = np.arange(start, end, 0.005)

    def changes(samples):
        t, rms = np.asarray(samples).T
        # The output history can contain gaps before the mic started listening.
        keep = (t >= start) & (t <= end)
        t, rms = t[keep], rms[keep]
        gaps = np.diff(t)
        if (len(t) < 100 or gaps.min() <= 0 or gaps.max() > 0.15
                or t[0] - start > 0.15 or end - t[-1] > 0.15 or not np.isfinite(rms).all()):
            raise ValueError(incomplete)
        levels = np.interp(grid, t, rms)
        peak = np.percentile(levels, 95)
        if peak < 0.0001 or levels.std() < 0.02 * peak:
            raise ValueError("Play audible music with a changing rhythm near the microphone.")
        # Remove slow changes in gain and tame the effect of loud room noise.
        log = np.log(np.clip(levels / peak, 0.08, 2))
        return log[20:-20] - np.convolve(log, np.ones(41) / 41, "valid")

    source = changes(output)
    heard = changes(mic)
    # Compare the same music at every delay from 0 to 1.5 seconds.
    max_lag = 300
    scores = []
    for section in np.array_split(np.arange(len(source) - max_lag), 2):
        x = source[section]
        y = heard[section[0]:section[-1] + 1 + max_lag]
        power = np.correlate(y * y, np.ones(len(x)))
        scores.append(np.correlate(y, x) / np.sqrt(np.maximum(power * (x @ x), 1e-16)))

    score = np.mean(scores, axis=0)
    best = int(score.argmax())
    alternative = score[np.abs(np.arange(len(score)) - best) > 12].max()
    if (best == max_lag or score[best] < 0.38 or score[best] - alternative < 0.08
            or min(s[best] for s in scores) < 0.25):
        raise ValueError("No clear timing match. Reduce room noise or try a less repetitive passage.")
    return best * 5.0
