"""Acoustic activity in map coordinates. Geometry is independent of signal availability."""
from __future__ import annotations

import hashlib
import math
from collections import deque

import numpy as np

from ledmap.engine.acoustic_signal import AcousticSignal
from ledmap.models import Microphone, ProjectData, led_table_capacity


class AcousticField:
    def __init__(self):
        self.signal = AcousticSignal()
        self.project = None
        self.simulation = False
        self.frame = ""
        self.pins = {}
        self.snapshot = None
        self.mics = []
        self.marks = []
        self.solo = None
        self.recent = deque(maxlen=50)
        self.error = ""

    def configure(self, project: ProjectData, simulation: bool):
        cfg = project.acoustic
        controllers = [c for c in project.controllers if c.selected and not c.bridge_only]
        leds = [p for p in project.map_3d.leds if p.source in ("measured", "interpolated")] if project.map_3d else []
        coords = np.array([(p.x, p.z) for p in leds], dtype=np.float32).reshape(-1, 2)
        frame = hashlib.sha256(coords.tobytes()).hexdigest()[:20]
        if self.project is not project or self.simulation != simulation or self.frame != frame:
            self.marks.clear()
            self.solo = None
            self.signal.close()
        self.recent.clear()
        self.snapshot = None
        self.project, self.simulation, self.frame = project, simulation, frame
        self.pins = {}
        self.error = ""
        self.excluded = [{"id": c.id, "name": c.name} for c in controllers
                         if c.id in cfg.microphones and not cfg.microphones[c.id].installed]
        controllers = [c for c in controllers if c.id not in cfg.microphones or cfg.microphones[c.id].installed]
        if len(controllers) > 64:
            self.error = "Acoustic Field supports up to 64 active controllers."
            controllers = []
        self.capacity = led_table_capacity(project.led_table)
        self.ids = np.array([p.global_id for p in leds], dtype=np.intp)
        components = np.array([p.component_id for p in leds])
        span = max(1e-4, float(np.max(np.ptp(coords, axis=0)))) if leds else 1.
        first = {}
        for p in leds:
            if p.source == "measured" and p.led_index < 5:
                if p.controller_id not in first or p.led_index < first[p.controller_id].led_index:
                    first[p.controller_id] = p
        sources = {}
        for c in controllers:
            mic = cfg.microphones.get(c.id, Microphone())
            anchor = first.get(c.id)
            x = z = component = None
            position = "missing"
            if mic.point and mic.frame == frame and leds:
                x, z = mic.point
                component = int(components[np.argmin(np.sum((coords - mic.point) ** 2, axis=1))])
                position = "manual"
            elif anchor is not None:
                x, z, component = anchor.x, anchor.z, anchor.component_id
                position = "measured" if anchor.led_index == 0 else "estimated"
            self.pins[c.id] = dict(id=c.id, name=c.name, x=x, z=z, component=component,
                                   position=position, sensitivity=mic.sensitivity, spread=mic.spread, muted=mic.muted)
            if simulation:
                sources[c.id] = c.id
            elif c.ip and sum(other.ip == c.ip for other in controllers) == 1:
                sources[c.ip] = c.id
        if self.solo not in self.pins or self.pins[self.solo]["muted"] or not cfg.enabled:
            self.solo = None
        self.weights = np.zeros((len(self.pins), len(leds) if cfg.enabled else 0), dtype=np.float32)
        for row, pin in zip(self.weights, self.pins.values()):
            pin["radius"] = 0.
            if pin["x"] is None:
                continue
            neighbors = [math.hypot(other["x"] - pin["x"], other["z"] - pin["z"])
                         for other in self.pins.values() if other is not pin and other["component"] == pin["component"]]
            radius = min(span * 0.22, max(span * 0.045, min(neighbors, default=span * 0.3) * 0.55))
            radius *= cfg.spread * pin["spread"]
            pin["radius"] = radius
            if not cfg.enabled:
                continue
            distance = np.sum((coords - (pin["x"], pin["z"])) ** 2, axis=1)
            row[:] = np.exp(-distance / (2 * radius ** 2))
            row[components != pin["component"]] = 0
        self.signal.configure(sources if cfg.enabled else {}, cfg.port, simulation)
        self.mics = [dict(pin, online=False, activity=0., bands=[], level=0., background=0.,
                          learning=0., pps=0, age_ms=None) for pin in self.pins.values()]

    def tick(self, now, music=0.):
        cfg = self.project.acoustic
        if not cfg.enabled:
            self.snapshot = None
            return
        samples = self.signal.sample(now, cfg.sensitivity, cfg.suppression, music, cfg.release)
        mics, levels, heard = [], [], {}
        for pin, prev in zip(self.pins.values(), self.mics):
            cid = pin["id"]
            mic = {**prev, **samples.get(cid, {})}
            muted = pin["muted"] or bool(self.solo and self.solo != cid)
            value = min(1., samples.get(cid, {}).get("activity", 0.) * pin["sensitivity"])
            mic["activity"] = 0. if muted else value
            if mic["online"] and not mic["learning"] and not muted:
                heard[cid] = value
            mics.append(mic)
            levels.append(mic["activity"])
        self.mics = mics
        self.recent.append((now, heard))
        field = np.zeros(self.capacity, dtype=np.float32)
        if levels:
            gains = np.asarray(levels, dtype=np.float32)[:, None]
            valid = (self.ids >= 0) & (self.ids < self.capacity)
            field[self.ids[valid]] = (1 - np.prod(1 - self.weights * gains, axis=0))[valid]
        self.snapshot = (field, cfg.strength)

    def simulate(self, x, z):
        if not self.simulation:
            raise ValueError("Switch Studio to Simulation Mode first.")
        self.signal.inject({cid: math.exp(-0.5 * (((x - p["x"]) / p["radius"]) ** 2 +
                                                   ((z - p["z"]) / p["radius"]) ** 2))
                            for cid, p in self.pins.items() if p["radius"]})

    def mark(self, now, x, z, kind):
        peaks = {}
        for t, activities in self.recent:
            if now - t < 2:
                for cid, level in activities.items():
                    peaks[cid] = max(peaks.get(cid, 0), level)
        if not peaks:
            raise ValueError("Wait for a listening microphone to finish learning.")
        peak = max(peaks.values())
        result = "heard" if peak >= .45 else "weak" if peak >= .12 else "missed"
        self.marks.append(dict(x=x, z=z, kind=kind, result=result, peaks=peaks))
        self.marks = self.marks[-100:]

    def status(self):
        return dict(project=self.project.name, settings=self.project.acoustic.model_dump(exclude={"microphones"}),
                    simulation=self.simulation, excluded=self.excluded, solo=self.solo, mics=self.mics, marks=self.marks,
                    error=self.error or self.signal.error)
