"""Shared base of the living-light modes: a scale-free venue frame, a stirring flow, and the output stage.

These modes do not paint a pattern on the lights. Each one simulates a small world (a soap film, a sea
surface, two stars, swimming animals) and reads the light that arrives at each LED.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_shared() -> Any:
    """The engine loads modes by file path, so a plain import of a neighbour file would fail."""
    name = "ledmap_scene_extras"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("_scene_extras.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return sys.modules[name]


show_time = _load_shared().show_time

TAU = 2.0 * math.pi
_frames: list[tuple[Any, np.ndarray]] = []


def venue(xyz: np.ndarray) -> np.ndarray:
    """Positions centred on the densest part of the venue, in units where half of all LEDs lie within 0.75."""
    for ref, pts in _frames:  # the engine passes a new array each frame, so compare content
        if ref.shape == xyz.shape and np.array_equal(ref, xyz):
            return pts
    centre = np.median(xyz, axis=0)
    radius = float(np.median(np.linalg.norm(xyz - centre, axis=1)))
    pts = ((xyz - centre) * (0.75 / radius if radius > 1e-6 else 1.0)).astype(np.float32)
    _frames.insert(0, (xyz.copy(), pts))
    del _frames[4:]
    return pts


def turn(tt: float, period_s: float, offset: float = 0.0) -> float:
    """Phase in radians of a cycle, reduced in float64 so wall-clock time loses no precision."""
    return TAU * math.fmod(tt / period_s + offset, 1.0)


def smooth(a: float, b: float, x: Any) -> Any:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class Flow:
    """A stirring, divergence-free flow. `carry` follows each point back to where its dye came from."""

    def __init__(self, seed: int, size: float, modes: int = 7) -> None:
        rng = np.random.default_rng(seed)
        k = rng.normal(size=(modes, 3))
        k *= (TAU / (size * rng.uniform(0.75, 1.6, modes)) / np.linalg.norm(k, axis=1))[:, None]
        push = np.cross(k, rng.normal(size=(modes, 3)))  # a push across the wave vector has no divergence
        self.k = k.T.astype(np.float32)
        self.push = (push / np.linalg.norm(push, axis=1)[:, None] / math.sqrt(modes / 2)).astype(np.float32)
        self.period = 17.0 * 1.6180339887 ** np.linspace(0.0, 2.0, modes)

    def carry(self, p: np.ndarray, tt: float, reach: float, steps: int = 5) -> np.ndarray:
        for i in range(steps):
            phase = np.array([turn(tt - i * 0.7, s, 0.31 * j) for j, s in enumerate(self.period)], np.float32)
            p = p - np.cos(p @ self.k + phase) @ self.push * np.float32(reach / steps)
        return p


def finish(rgb: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Linear light in [0, 1] to the output type that the engine asked for."""
    out = np.clip(rgb * np.float32(255.0), 0.0, 255.0).astype(np.float32, copy=False)
    return out if params.get("_float32") else np.rint(out).astype(np.uint8)
