"""Smooth live band levels and measure acoustic delay from RMS histories."""
import math
from collections import deque

import numpy as np


ENVELOPE_DELAY_MS = 60.0  # Time to half amplitude on a rising edge.


class BeatTracker:
    """Find attacks in the three 10 ms meter bands and favor a repeating pulse."""

    def __init__(self):
        self._background = [0.] * 3
        self._flux = deque(maxlen=600)
        self._mean = 0.04
        self._power = 0.004
        self._next_fit = 0.
        self._period = self._phase = 0.
        self._stable = 0

    @property
    def bpm(self) -> int | None:
        return round(60 / self._period) if self._stable >= 3 else None

    def _fit(self, t: float):
        # Autocorrelate a short history of attacks. Reward repetition at multiples
        # of the period too, so alternating kicks and snares share one pulse.
        x = np.convolve(self._flux, [1., 2., 3., 2., 1.], mode="same")
        x -= x.mean()
        corr = np.correlate(x, x, mode="full")[len(x) - 1:]
        # Fractional hops keep the eighth beat aligned even at non-integer tempos.
        periods = np.arange(32., 85.25, 0.25)
        hops = np.arange(len(corr))
        scores = sum(w * np.interp(k * periods, hops, corr, right=0.)
                     for k, w in enumerate((1., 0.7, 0.5, 0.4), 1))
        scores *= np.exp(-np.log(periods / 48.) ** 2)
        # Stay on the current pulse through competing subdivisions.
        scores[np.abs(periods - self._period * 100) <= 1] *= 1.45
        period = float(periods[scores.argmax()])
        if scores.max() < 0.27 * corr[0] or corr[0] < 1e-6:
            self._period = 0.
            self._stable = 0
            return
        # Fold up to eight beats by age and favor the previous phase within 40 ms.
        stable = abs(period / 100 - self._period) < 0.02
        if stable:
            period = 0.75 * self._period * 100 + 0.25 * period
        offsets = np.arange(min(len(x) // period, 8))[:, None] * period
        phase = np.interp(offsets + np.arange(round(period)), hops, x[::-1]).sum(axis=0)
        if stable:
            self._stable += 1
            expected = round((t - self._phase) * 100)
            phase[(expected + np.arange(-4, 5)) % len(phase)] *= 1.5
        else:
            self._stable = 1
        self._period = period / 100
        self._phase = t - int(phase.argmax()) / 100

    def push(self, t: float, levels: list[float], age: float, sensitivity: float) -> float:
        flux = 0.
        for i, weight in enumerate((0.5, 0.4, 0.4)):
            delta = levels[i] - self._background[i]
            self._background[i] += 0.15 * delta
            flux += weight * max(0., delta)
        self._mean += 0.01 * (flux - self._mean)
        self._power += 0.01 * (flux * flux - self._power)
        deviation = math.sqrt(max(0., self._power - self._mean ** 2))
        self._flux.append(max(0., flux - self._mean))
        if t >= self._next_fit and len(self._flux) >= 260:
            self._fit(t)
            self._next_fit = t + 0.25
        if age < 0.23:
            return 0.
        threshold = max(0.06, self._mean + 1.9 * deviation)
        if self._period:
            distance = abs(math.remainder(t - self._phase, self._period))
            if distance < 0.022:
                threshold = max(0.018, self._mean * 0.65)
            elif age < 1.35 * self._period:
                threshold *= 3.3
        threshold *= 2 ** (1 - 2 * sensitivity)
        return min(1., 0.56 + 2.5 * flux) if flux > threshold else 0.


class Envelope:
    def __init__(self):
        self._last: float | None = None
        self._mean = [0.03] * 3
        self._value = [0.0] * 3
        self._recent_high = 0.
        self._tracker = BeatTracker()
        self._last_hit = -math.inf
        self._hit = self._start = 0.
        self._swell = self._air = 0.0
        self.motion = (0., 0., 0.)
        self.trace = (0., 0., 0.)

    def bpm(self, now: float) -> int | None:
        return self._tracker.bpm if now - self._last_hit < 1.5 else None

    def push(self, t: float, bass: float, mid: float, high: float,
             sensitivity: float = 0.5) -> tuple[float, float, float]:
        """Normalize against each band's recent energy, then ease into changes."""
        if not math.isfinite(t) or (self._last is not None and t <= self._last):
            return tuple(self._value)
        if self._last is not None and t - self._last > 0.05:
            self._tracker = BeatTracker()
        dt = 0.01 if self._last is None else min(0.05, t - self._last)
        self._last = t
        adapt = 1 - math.exp(-dt / 3)
        attack = 1 - 2 ** (-dt * 1000 / ENVELOPE_DELAY_MS)
        release = 1 - math.exp(-dt / 0.32)
        follow = 1 - math.exp(-dt / 0.14)
        levels = []
        for i, level in enumerate((bass, mid, high)):
            rms = max(0, level - 0.0005) if math.isfinite(level) else 0
            self._mean[i] += adapt * (rms - self._mean[i])
            target = rms / (rms + max(0.005, self._mean[i]))
            levels.append(target)
            value = self._value[i]
            value += (attack if target > value else release) * (target - value)
            self._value[i] = value if value > 0.0001 else 0.0

        beat = self._tracker.push(t, levels, t - self._last_hit, sensitivity)
        if beat:
            # A fast beat can arrive while the previous pulse is still fading.
            self._start = self.motion[0] if dt < 0.05 else 0.
            self._last_hit = t
            self._hit = beat
        self.trace = (max(levels), beat, levels[2])

        # Halfway up the arc at ENVELOPE_DELAY_MS, with a longer, soft landing.
        age = t - self._last_hit
        rise = 2 * ENVELOPE_DELAY_MS / 1000
        x = age / rise if age < rise else max(0., 1 - (age - rise) / 0.29)
        start = self._start if age < rise else 0.
        pulse = start + (self._hit - start) * x * x * (3 - 2 * x)
        # Let phrases open up with the midrange and settle more slowly than percussion.
        body = levels[1]
        contour = body * body * (3 - 2 * body)
        self._swell += (follow if contour > self._swell else release) * (contour - self._swell)
        high_rise = max(0., levels[2] - self._recent_high)
        self._recent_high += follow * (levels[2] - self._recent_high)
        self._air += attack * (min(1., 3.5 * high_rise) - self._air)
        self.motion = (pulse, self._swell if self._swell > 0.001 else 0.,
                       self._air if self._air > 0.001 else 0.)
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
