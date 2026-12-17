"""Host-local audio meter. Only time-stamped energy readings cross the helper pipe."""
from __future__ import annotations

import asyncio
import json
import time
from bisect import bisect_left
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ledmap.engine.audio_dsp import ENVELOPE_DELAY_MS, Envelope, estimate_delay_ms
from ledmap.models import SpeakerSync, StudioSettings

ROOT = Path(__file__).resolve().parents[4]
HELPER = ROOT / "macos-audio/.build/StudioAudio.app"
LAUNCHER = ROOT / "scripts/run-macos-audio.sh"
SILENCE = (0.,) * 6


class AudioReactive:
    def __init__(self, settings: Callable[[], StudioSettings], save: Callable[[], None]):
        self.settings = settings
        self.save = save
        self._transition = asyncio.Lock()
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task | None = None
        self.status = "off"
        self.error = None
        self.uid = self.name = self.transport = ""
        self.latency_ms = 0.
        self.profile = SpeakerSync()
        self.limited = False
        self.history = deque(maxlen=250)
        self.trace = deque(maxlen=500)
        self.envelope = Envelope()
        self.output = deque(maxlen=1500)
        self.mic = []
        self.last_bands = SILENCE
        self.last_frame = 0.

    def state(self):
        level = 0.
        if self.history and time.monotonic() - self.history[-1][0] < 0.3:
            level = max(self.history[-1][1][:3])
        return dict(status=self.status, error=self.error, uid=self.uid, name=self.name,
                    transport=self.transport, level=level, latency_ms=self.latency_ms,
                    limited=self.limited, **self.profile.model_dump())

    @property
    def delay_ms(self) -> float:
        return self.latency_ms if self.profile.measured_ms is None else self.profile.measured_ms

    async def set_enabled(self, enabled: bool):
        async with self._transition:
            if enabled:
                await self.start()
            else:
                await self.stop()

    async def start(self):
        if self.process is not None:
            return
        self.status, self.error = "starting", None
        try:
            if not HELPER.is_dir():
                raise FileNotFoundError(HELPER)
            self.process = await asyncio.create_subprocess_exec(
                str(LAUNCHER), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
        except OSError:
            self.status = "error"
            self.error = "Build the macOS audio helper with scripts/build-macos-audio.sh on the Studio host."
            return
        self.reader = asyncio.create_task(self._read(self.process))

    async def stop(self):
        if self.process:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(asyncio.shield(self.reader), 2)
            except TimeoutError:
                if self.process.returncode is None:
                    self.process.terminate()
                await self.reader
            self.process = self.reader = None
        self.status, self.error = "off", None
        self.uid = self.name = self.transport = ""
        self.profile = SpeakerSync()
        self.latency_ms = 0.
        self._clear()

    def _clear(self):
        self.mic.clear()
        self.output.clear()
        self.history.clear()
        self.trace.clear()
        self.envelope = Envelope()
        self.limited = False

    async def _read(self, proc):
        try:
            while line := await proc.stdout.readline():
                await self._event(json.loads(line))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.error = f"Audio helper failed: {exc}"
            if proc.returncode is None:
                proc.terminate()
        finally:
            await proc.wait()
            self.status = "error"
            self.error = self.error or "Audio capture stopped. Check System Audio Recording access and toggle Audio Reactive."
            self._clear()

    def update(self, uid: str, trim_ms: int | None, calibrate: bool):
        if not uid or uid != self.uid or self.status != "listening":
            raise ValueError("Wait for the current output to be ready.")
        if trim_ms is not None:
            self.profile.trim_ms = trim_ms
            self._save_profile()
        if calibrate:
            if not self.process or self.process.stdin.is_closing():
                raise ValueError("Audio capture is unavailable.")
            self.error = None
            self.mic.clear()
            self.process.stdin.write(b"calibrate\n")
            self.status = "calibrating"

    def _save_profile(self):
        self.settings().audio_speakers[self.uid] = self.profile
        self.save()

    async def _event(self, event):
        kind = event["type"]
        if kind == "route":
            self._clear()
            self.uid, self.name, self.transport = event["uid"], event["name"], event["transport"]
            self.latency_ms = event["latency_ms"]
            self.profile = self.settings().audio_speakers.get(self.uid, SpeakerSync())
            self.status, self.error = "listening", None
        elif kind == "sample":
            t = event["t"]
            if self.history and t <= self.history[-1][0]:
                return
            self.output.append((t, event["level"]))
            bands = self.envelope.push(t, event["bass"], event["mid"], event["high"])
            self.history.append((t, bands + self.envelope.motion))
            self.trace.append((t, *self.envelope.trace))
        elif kind == "error":
            self._clear()
            self.status, self.error = "error", event["message"]
        elif self.status == "calibrating":
            if kind == "mic":
                self.mic.append((event["t"], event["level"]))
            elif kind == "mic_error":
                self.status, self.error = "listening", event["message"]
                self.mic.clear()
            elif kind == "mic_done":
                try:
                    delay = await asyncio.to_thread(estimate_delay_ms, list(self.output), self.mic)
                    self.profile.measured_ms = round(delay, 1)
                    self.profile.calibrated_at = datetime.now(timezone.utc).isoformat()
                    self._save_profile()
                except ValueError as exc:
                    self.error = str(exc)
                finally:
                    self.mic.clear()
                    self.status = "listening"

    def sample(self, now: float, light_ms: float) -> tuple[float, ...]:
        """Read on the DDP thread without waiting for capture or calibration."""
        if not self.history and self.last_bands == SILENCE:
            return SILENCE
        frames = tuple(self.history)
        target = SILENCE
        if frames:
            # Align the envelope's attack with audible playback at the LED latch.
            t = now - (self.delay_ms + self.profile.trim_ms - light_ms - ENVELOPE_DELAY_MS) / 1000
            self.limited = t > frames[-1][0] + 0.02
            i = bisect_left(frames, (t,))
            if i < len(frames) and frames[i][0] == t:
                target = frames[i][1]
            elif i == len(frames):
                if now - frames[-1][0] < 0.25:
                    target = frames[-1][1]
            elif i:
                a, left = frames[i - 1]
                b, right = frames[i]
                f = (t - a) / (b - a)
                target = tuple(x + (y - x) * f for x, y in zip(left, right))
        # Bound changes on seeks, route changes, loss of input and live trim adjustments.
        strength = self.settings().audio_strength
        dt = max(0., now - self.last_frame)
        self.last_frame = now
        # Give motion more range than shading at moderate strength, without
        # raising peak brightness. Limit the slope even when trim changes.
        motion = strength * (2 - strength)
        gains = (strength,) * 3 + (motion,) * 3
        # At high strength a fixed slew limit flattens short kicks and delays their peak.
        drive = max(0., (strength - 0.35) / 0.65)
        beat_step = min(0.1 + 0.06 * drive, dt * (3.5 + 4.5 * drive))
        steps = (min(0.1, dt * 2.5),) * 3 + (beat_step,) + (min(0.1, dt * 3.5),) * 2
        self.last_bands = tuple(max(old - step, min(old + step, gain * value))
                                for old, value, gain, step in zip(self.last_bands, target, gains, steps))
        return self.last_bands
