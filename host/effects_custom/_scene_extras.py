"""Scan data and a wall-clock show time for custom modes.

EffectContext carries LED positions only. This module reads from the scene's project.json how well and in
which scan round each LED was mapped. It gives no camera poses on purpose: a mode must look right from every
side, so it must not know where anyone stood.

    extras = scene_extras(ctx)   # always a dict, see scene_extras()
    tt = show_time(t)            # engine time moved onto the wall clock, so no two runs show the same thing

The project file is tens of megabytes. A child process reads it, so the render thread never waits on it.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_PROJECTS = Path(__file__).resolve().parents[2] / "projects"
_SCENE_ENV = "LEDMAP_SCENE_JSON"  # previews and tests point this at a project.json snapshot
_T0_ENV = "LEDMAP_T0"  # previews and tests pin the wall clock of engine time zero
_RECHECK_S = 30.0
_scenes: dict[str, dict[str, Any]] = {}
_clock: list[Any] = []


def show_time(t: float) -> float:
    """Engine time plus the wall-clock time of engine time zero, as float64 seconds."""
    pin = os.environ.get(_T0_ENV)
    if not _clock or _clock[2] != pin or t < _clock[1] - 1.0:  # first frame, or the engine clock restarted
        _clock[:] = [float(pin) if pin is not None else time.time() - t, t, pin]
    _clock[1] = t
    return _clock[0] + t


def _source(scene_name: str) -> Path:
    env = os.environ.get(_SCENE_ENV)
    if env:
        return Path(env)
    safe = "".join(c if c.isalnum() or c in "._-" else "-" for c in scene_name.strip()).strip("-")
    return _PROJECTS / (safe or "default") / "project.json"


def extract(src: Path, out: Path) -> None:
    """Write the small arrays that modes need from project.json to an .npz file."""
    raw = json.loads(src.read_text(encoding="utf-8"))
    proj = raw["project"] if "controllers" not in raw and isinstance(raw.get("project"), dict) else raw
    m3d = proj.get("map_3d") or {}
    leds = [led for led in m3d.get("leds", []) if led.get("source") in ("measured", "interpolated")]
    valid_from = proj.get("valid_from_round") or {}
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        gid=np.array([led["global_id"] for led in leds], dtype=np.int64),
        confidence=np.array([led.get("confidence") or 0.0 for led in leds], dtype=np.float32),
        views=np.array([led.get("views_count") or 0 for led in leds], dtype=np.float32),
        measured=np.array([led.get("source") == "measured" for led in leds], dtype=bool),
        scan_round=np.array([valid_from.get(str(led["global_id"]), 0) for led in leds], dtype=np.float32),
        n_rounds=np.float32(max(1, len(proj.get("rounds", [])))),
    )
    os.replace(tmp, out)


def _refresh(entry: dict[str, Any], scene_name: str) -> None:
    proc = entry.get("proc")
    if proc is not None and proc.poll() is None:
        return
    src = _source(scene_name)
    out = Path(tempfile.gettempdir()) / f"ledmap_extras_{hashlib.blake2b(str(src).encode(), digest_size=8).hexdigest()}.npz"
    if proc is None:
        now = time.monotonic()
        if now - entry.get("checked", -1e9) < _RECHECK_S:
            return
        entry["checked"] = now
        try:
            st = src.stat()
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if sig == entry.get("sig"):
            return
        entry["sig"] = sig
        if not (out.exists() and out.stat().st_mtime_ns >= st.st_mtime_ns):
            entry["proc"] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(src), str(out)])
            if not os.environ.get(_SCENE_ENV):
                return
            entry["proc"].wait()  # previews and tests get the data on the first frame
    entry["proc"] = None
    try:
        with np.load(out) as z:
            data = {k: z[k] for k in z.files}
    except (OSError, ValueError):
        return
    token = hashlib.blake2b(b"".join(np.ascontiguousarray(v).tobytes() for v in data.values()), digest_size=8).hexdigest()
    if token != entry.get("token"):  # project.json is rewritten often with the same map, so compare content
        entry.update(token=token, data=data, aligned={})


def scene_extras(ctx: Any) -> dict[str, Any]:
    """Scan data for the scene in ``ctx``. Arrays with one value per LED follow ``ctx.xyz``.

    real        False while the project file is missing or still loading. The other keys then hold neutral values.
    token       Changes when the data changes. Put it in the key of any cache built from these arrays.
    n_rounds    Number of scan rounds.
    confidence  (N,) solver confidence of each LED position, 0 to 1.
    views       (N,) number of cameras that saw each LED.
    measured    (N,) True for a triangulated LED, False for one interpolated along its strand.
    scan_round  (N,) scan round from which each LED's position holds. 0 means the first full scan.
    """
    xyz = getattr(ctx, "xyz", None)
    n = 0 if xyz is None else len(xyz)
    neutral = {
        "real": False, "token": "", "n_rounds": 1.0,
        "confidence": np.ones(n, np.float32), "views": np.full(n, 2.0, np.float32),
        "measured": np.ones(n, bool), "scan_round": np.zeros(n, np.float32),
    }  # fmt: skip
    scene_name = getattr(ctx, "scene_name", "") or ""
    gids = getattr(ctx, "global_ids", None)
    if ctx is None or gids is None or len(gids) != n or not (scene_name or os.environ.get(_SCENE_ENV)):
        return neutral
    entry = _scenes.setdefault(scene_name, {})
    _refresh(entry, scene_name)
    data = entry.get("data")
    if data is None:
        return neutral
    gids = np.asarray(gids, dtype=np.int64)
    key = hashlib.blake2b(gids.tobytes(), digest_size=8).digest()
    hit = entry["aligned"].get(key)
    if hit is None:
        order = np.argsort(data["gid"])
        sorted_gid = data["gid"][order]
        pos = np.clip(np.searchsorted(sorted_gid, gids), 0, max(0, len(sorted_gid) - 1))
        found = sorted_gid[pos] == gids if len(sorted_gid) else np.zeros(n, bool)
        hit = dict(neutral, real=True, token=entry["token"], n_rounds=float(data["n_rounds"]))
        for k in ("confidence", "views", "measured", "scan_round"):
            hit[k] = np.where(found, data[k][order][pos], neutral[k]) if len(sorted_gid) else neutral[k]
        entry["aligned"] = {key: hit}
    return hit


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
