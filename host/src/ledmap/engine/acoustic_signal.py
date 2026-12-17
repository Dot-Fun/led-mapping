"""WLED Audio Sync v2 feature receiver and per-microphone adaptive detector."""
import math
import socket
import struct
import threading
import time
from collections import deque

import numpy as np

# The ESP32 ABI pads the struct in 0.14.4. 0.15 reserves the same bytes explicitly.
_PACKET = struct.Struct("<6s2xffBB16B2xff")
_LEARN = 15.0
_ZERO = np.zeros(17)


def _decode(data: bytes) -> tuple[float, ...] | None:
    if len(data) != _PACKET.size:
        return None
    header, raw, smooth, peak, _, *features = _PACKET.unpack(data)
    magnitude, frequency = features[-2:]
    if (header != b"00002\0" or not 0 <= raw <= 255 or not 0 <= smooth <= 255
            or peak > 1 or not 0 <= frequency <= 11025 or not 0 <= magnitude < math.inf):
        return None
    return (raw, *features[:16])


class _Mic:
    def __init__(self):
        self.packets = deque(maxlen=128)
        self.history = deque(maxlen=60 * 25)
        self.recent = deque(maxlen=8)
        self.last = self.tick = self.hold = self.next_fit = -math.inf
        self.start = None
        self.frame = self.floor = self.mad = _ZERO
        self.activity = self.target = 0.

    def observe(self, now, frames, sensitivity, simulate):
        fresh = bool(frames)
        if fresh:
            # Preserve brief peaks even when two packets land in one processing tick.
            self.frame = np.max([f for _, f in frames], axis=0) / 255.
            self.last = frames[-1][0]
            self.packets.extend(t for t, _ in frames)
            if self.start is None:
                self.start = now
        else:
            self.frame = _ZERO
        while self.packets and self.packets[0] <= now - 1:
            self.packets.popleft()
        online = simulate or bool(self.packets)
        remaining = 0. if simulate else _LEARN if self.start is None else max(0., _LEARN - (now - self.start))
        if fresh and not simulate:
            while self.history and self.history[0][0] < now - 60:
                self.history.popleft()
            # Winsorize loud events after learning to avoid teaching the room a clap.
            limit = self.floor + 4 * self.mad + .06
            self.history.append((now, self.frame if remaining else np.minimum(limit, self.frame)))
            if now >= self.next_fit:
                history = np.array([f for _, f in self.history])
                self.floor = np.median(history, axis=0)
                self.mad = np.median(np.abs(history - self.floor), axis=0)
                self.next_fit = now + 1
        if remaining:
            novelty = _ZERO
        elif simulate:
            # Simulation supplies normalized events without ambient noise.
            novelty = self.frame * 12 * (.5 + sensitivity)
        else:
            scale = .02 + 1.4826 * self.mad
            novelty = np.maximum(0., (self.frame - self.floor) / scale - (4 - 3.5 * sensitivity))
        # Raw amplitude stays separate from adaptive spectral novelty. Wind often
        # dominates the lowest bands, so a bass-only rise needs much more energy.
        self.recent.append((now, novelty))
        return online, remaining

    def envelope(self, now, level, release, online):
        dt = min(.1, now - self.tick) if math.isfinite(self.tick) else .04
        self.tick = now
        if not online:
            self.target = 0.
            self.hold = now
        elif level >= self.target or now >= self.hold:
            self.target = level
            self.hold = now + .75
        tau = max(.01, release / 4) if online else .18
        if self.target > self.activity:
            tau = .04
        self.activity += (self.target - self.activity) * (1 - math.exp(-max(0., dt) / tau))
        if self.activity < .001:
            self.activity = 0.


class AcousticSignal:
    """Only the bounded inbox is shared with the UDP reader. The owner samples at 25 Hz."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._mics = {}
        self._sources = {}
        self._inbox = {}
        self._port = None
        self._simulate = False
        self.error = ""

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None
        self._sources.clear()
        self._mics.clear()
        self._inbox.clear()
        self.error = ""

    def configure(self, sources: dict[str, str], port: int, simulate: bool):
        if self._sources == sources and self._port == port and self._simulate == simulate:
            return
        if not sources or self._port != port or self._simulate != simulate:
            self.close()
        self._port, self._simulate = port, simulate
        with self._lock:
            self._sources = sources.copy()
            self._mics = {key: self._mics.get(key) or _Mic() for key in sources.values()}
            self._inbox = {key: deque(maxlen=16) for key in self._mics}
        if sources and not simulate and not self._thread:
            self._stop.clear()
            self._thread = threading.Thread(target=self._listen, name="acoustic-udp", daemon=True)
            self._thread.start()

    def _listen(self):
        while not self._stop.is_set():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    sock.bind(("", self._port))
                    membership = socket.inet_aton("239.0.0.1") + socket.inet_aton("0.0.0.0")
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
                    sock.settimeout(.05)
                    self.error = ""
                    count, start = 0, time.monotonic()
                    while not self._stop.is_set():
                        try:
                            data, (ip, _) = sock.recvfrom(_PACKET.size + 1)
                        except TimeoutError:
                            continue
                        self._receive(ip, data, time.monotonic())
                        count += 1
                        if count >= 256:
                            self._stop.wait(max(0., .05 - (time.monotonic() - start)))
                            count, start = 0, time.monotonic()
            except OSError as exc:
                self.error = str(exc)
                self._stop.wait(2.)

    def _receive(self, ip, data, now):
        with self._lock:
            key = self._sources.get(ip)
            if key is None or self._simulate:
                return
            queue = self._inbox[key]
            if queue and now - queue[-1][0] < .01:
                return
            frame = _decode(data)
            if frame is not None:
                queue.append((now, frame))

    def reset(self, controller_id: str | None = None):
        with self._lock:
            for key in self._mics:
                if controller_id is None or key == controller_id:
                    self._mics[key] = _Mic()
                    self._inbox[key].clear()

    def inject(self, levels: dict[str, float]):
        if self._simulate:
            for key, level in levels.items():
                if key in self._inbox and 0 <= level <= 1:
                    self._inbox[key].append((None, (255 * level,) * 17))

    def sample(self, now: float, sensitivity: float, suppression: float, music: float = 0.,
               release: float = 4.) -> dict[str, dict]:
        with self._lock:
            pending = {key: list(q) for key, q in self._inbox.items()}
            for queue in self._inbox.values():
                queue.clear()
        status, spectra = {}, []
        for key, mic in self._mics.items():
            frames = pending[key]
            if self._simulate:
                frames = [(now, f) for _, f in frames]
            if not self._simulate and frames and now - mic.last > 1 and mic.start is not None:
                self._mics[key] = mic = _Mic()
            online, learning = mic.observe(now, frames, sensitivity, self._simulate)
            status[key] = dict(online=online, learning=learning, level=float(mic.frame[0]),
                               background=float(mic.floor[0]), bands=mic.frame[1:].tolist(),
                               age_ms=max(0., now - mic.last) * 1000 if mic.start is not None else None,
                               pps=len(mic.packets))
            if online and not learning:
                spectra.append(np.max([v for t, v in mic.recent if now - t <= .2], axis=0))

        # A short lookahead lets a shared beat arrive at more distant microphones
        # before opening the hold envelope. Arrival order is never a range estimate.
        compare = len(spectra) >= 3 and suppression > 0 and not self._simulate
        common = np.median(spectra, axis=0) if compare else _ZERO
        for key, mic in self._mics.items():
            delay = .08 if compare else 0.
            window = [v for t, v in mic.recent if delay - 1e-6 <= now - t < delay + .08]
            signal = np.max(window, axis=0) if window else _ZERO
            # Limit before subtraction so even a full-scale common beat attenuates.
            shared = np.minimum(1., common / np.maximum(signal, .001))
            local = np.minimum(signal, 12.) * (1 - suppression * shared)
            score = max(local[0] * .35, local[1:4].max() * .18, local[4:].max())
            level = min(1., score / 12) * (1 - .35 * suppression * music)
            mic.envelope(now, level, release, status[key]["online"])
            status[key]["activity"] = float(mic.activity)
        return status
