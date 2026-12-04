#!/usr/bin/env python3
"""Offline Photorealistic Nighttime 3D LED Bloom Visualizer & 7-KPI Beauty Telemetry Harness.

Renders multi-angle nighttime street views, epoch evolutions, rapid motion strips,
side-by-side shader comparisons, and optional 30 FPS street-view MP4 previews using the
exact EffectContext contract from ledmap.engine.runner.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

REPO_WORKTREE = Path(__file__).resolve().parents[1]
HOST_SRC = REPO_WORKTREE / "host" / "src"
if str(HOST_SRC) not in sys.path:
    sys.path.insert(0, str(HOST_SRC))

from ledmap.engine.effects import BUILTIN_EFFECTS, EffectContext  # noqa: E402


def _resolve_main_checkout() -> Path:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_WORKTREE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return Path(out).parent
    except Exception:
        pass
    return REPO_WORKTREE


MAIN_CHECKOUT = _resolve_main_checkout()
DEFAULT_PROJECT = (
    REPO_WORKTREE / "projects" / "tree-evening" / "project.json"
    if (REPO_WORKTREE / "projects" / "tree-evening" / "project.json").exists()
    else MAIN_CHECKOUT / "projects" / "tree-evening" / "project.json"
)

# Virtual camera rig calibrated 1:1 to tree-evening's street orientation (-Z -> +Z)
CAMERAS: dict[str, dict[str, Any]] = {
    "street_hero": {
        "label": "Street Hero (-Z Curb View)",
        "pos": np.array([0.05, 0.02, -3.40], dtype=np.float32),
        "target": np.array([0.05, 0.02, -0.40], dtype=np.float32),
        "up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "fov_deg": 32.0,
    },
    "oblique_left": {
        "label": "Street Oblique Left (-38 deg)",
        "pos": np.array([-2.05, 0.05, -2.85], dtype=np.float32),
        "target": np.array([0.08, 0.00, -0.45], dtype=np.float32),
        "up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "fov_deg": 36.0,
    },
    "oblique_right": {
        "label": "Street Oblique Right (+38 deg)",
        "pos": np.array([2.15, 0.05, -2.85], dtype=np.float32),
        "target": np.array([0.08, 0.00, -0.45], dtype=np.float32),
        "up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "fov_deg": 36.0,
    },
    "courtyard": {
        "label": "Courtyard Inside Looking Out",
        "pos": np.array([-0.15, -0.22, 0.95], dtype=np.float32),
        "target": np.array([0.10, 0.12, -0.75], dtype=np.float32),
        "up": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "fov_deg": 52.0,
    },
    "top_down": {
        "label": "Top-Down Plan (+Y, Street Bottom)",
        "pos": np.array([0.10, 4.60, 0.55], dtype=np.float32),
        "target": np.array([0.10, 0.00, 0.55], dtype=np.float32),
        "up": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "fov_deg": 56.0,
    },
}

KPI_GATES = {
    "render_ms_median_lt": 4.5,
    "render_ms_p99_lt": 8.0,
    "dark_void_pct_range": (25.0, 42.0),
    "mid_nebula_pct_range": (40.0, 60.0),
    "radiant_rim_pct_range": (10.0, 24.0),
    "mean_chroma_ge": 0.55,
    "mud_pct_lt": 2.0,
    "low_dither_pct_lt": 25.0,
    "seam_ratio_le": 1.35,
    "temporal_p99_255_le": 14.0,
    "art_space_mean_luma_le": 0.65,
    "art_space_clip_pct_lt": 5.0,
    "cross_epoch_cosine_sim_lt": 0.82,
}

AESTHETIC_EXEMPTABLE_GATES: frozenset[str] = frozenset({"chiaroscuro", "chroma_and_mud"})


def build_auto_cameras(
    xyz: np.ndarray,
    street_dir: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Construct a 5-camera nighttime optical inspection rig framed to any 3D LED point cloud.

    ``street_dir`` points from scene center toward the primary viewer/street vantage in XZ
    (defaults to ``[0, 0, -1]`` when omitted).
    """
    pts = np.asarray(xyz, dtype=np.float32)
    if len(pts) == 0:
        return dict(CAMERAS)

    lo = np.percentile(pts, 2.0, axis=0)
    hi = np.percentile(pts, 98.0, axis=0)
    center = (0.5 * (lo + hi)).astype(np.float32)
    span = np.maximum(hi - lo, np.float32(0.5))
    radius = max(0.8, 0.5 * float(np.linalg.norm(span)))

    if street_dir is None:
        v_street = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        v_street = np.asarray(street_dir, dtype=np.float32).reshape(3)
        nrm = float(np.linalg.norm(v_street))
        v_street = (v_street / nrm) if nrm > 1e-5 else np.array([0.0, 0.0, -1.0], dtype=np.float32)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fwd_hero = -v_street
    right = np.cross(fwd_hero, up)
    r_nrm = float(np.linalg.norm(right))
    right = (right / r_nrm) if r_nrm > 1e-5 else np.array([-1.0, 0.0, 0.0], dtype=np.float32)

    dist_hero = max(1.8, radius * 1.75)
    dist_obl = max(2.2, radius * 2.05)
    ang = math.radians(38.0)
    dir_obl_l = v_street * math.cos(ang) + right * math.sin(ang)
    dir_obl_r = v_street * math.cos(ang) - right * math.sin(ang)

    return {
        "street_hero": {
            "label": "Street Hero (Primary Vantage)",
            "pos": (center + v_street * dist_hero).astype(np.float32),
            "target": center.copy(),
            "up": up,
            "fov_deg": 34.0,
        },
        "oblique_left": {
            "label": "Oblique Left (-38 deg)",
            "pos": (center + dir_obl_l * dist_obl).astype(np.float32),
            "target": center.copy(),
            "up": up,
            "fov_deg": 38.0,
        },
        "oblique_right": {
            "label": "Oblique Right (+38 deg)",
            "pos": (center + dir_obl_r * dist_obl).astype(np.float32),
            "target": center.copy(),
            "up": up,
            "fov_deg": 38.0,
        },
        "courtyard": {
            "label": "Interior Looking Toward Street",
            "pos": (center - v_street * (radius * 0.55) - up * (0.15 * float(span[1]))).astype(np.float32),
            "target": (center + v_street * (radius * 0.35)).astype(np.float32),
            "up": up,
            "fov_deg": 54.0,
        },
        "top_down": {
            "label": "Top-Down Plan (+Y, Primary Bottom)",
            "pos": (center + up * (radius * 2.55)).astype(np.float32),
            "target": center.copy(),
            "up": fwd_hero.astype(np.float32),
            "fov_deg": 56.0,
        },
    }


def evaluate_gates(
    kpis: dict[str, Any],
    *,
    exempt_gates: list[str] | set[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate the 7 quantitative beauty & engineering gates against computed KPI metrics."""
    exempt = {str(g) for g in (exempt_gates or ())}
    invalid = exempt - AESTHETIC_EXEMPTABLE_GATES
    if invalid:
        raise ValueError(
            f"Only aesthetic gates {sorted(AESTHETIC_EXEMPTABLE_GATES)} may be exempted, got {sorted(invalid)}"
        )

    seam_app = bool(kpis.get("seam_applicable", True))
    dense_app = bool(kpis.get("dense_applicable", True))
    temp_ceil = float(kpis.get("temporal_gate_255", KPI_GATES["temporal_p99_255_le"]))

    checks = {
        "render_ms": {
            "applicable": True,
            "passed": (
                float(kpis["render_ms_median"]) < KPI_GATES["render_ms_median_lt"]
                and float(kpis["render_ms_p99"]) < KPI_GATES["render_ms_p99_lt"]
            ),
            "detail": f"median={kpis['render_ms_median']}ms (<4.5), p99={kpis['render_ms_p99']}ms (<8.0)",
        },
        "chiaroscuro": {
            "applicable": True,
            "passed": (
                KPI_GATES["dark_void_pct_range"][0] <= float(kpis["dark_void_pct"]) <= KPI_GATES["dark_void_pct_range"][1]
                and KPI_GATES["mid_nebula_pct_range"][0] <= float(kpis["mid_nebula_pct"]) <= KPI_GATES["mid_nebula_pct_range"][1]
                and KPI_GATES["radiant_rim_pct_range"][0] <= float(kpis["radiant_rim_pct"]) <= KPI_GATES["radiant_rim_pct_range"][1]
            ),
            "detail": (
                f"void={kpis['dark_void_pct']}% [25-42], "
                f"mid={kpis['mid_nebula_pct']}% [40-60], "
                f"rim={kpis['radiant_rim_pct']}% [10-24]"
            ),
        },
        "chroma_and_mud": {
            "applicable": True,
            "passed": (
                float(kpis["mean_chroma"]) >= KPI_GATES["mean_chroma_ge"]
                and float(kpis["mud_pct"]) < KPI_GATES["mud_pct_lt"]
            ),
            "detail": f"chroma={kpis['mean_chroma']} (>=0.55), mud={kpis['mud_pct']}% (<2.0)",
        },
        "seam_ratio": {
            "applicable": seam_app,
            "passed": (not seam_app) or float(kpis["seam_ratio"]) <= KPI_GATES["seam_ratio_le"],
            "detail": (
                f"seam_ratio={kpis['seam_ratio']} (<=1.35)"
                if seam_app
                else "n/a (single controller or zero close inter-controller pairs)"
            ),
        },
        "temporal_fluidity": {
            "applicable": True,
            "passed": float(kpis["temporal_p99_255"]) <= temp_ceil,
            "detail": f"temporal_p99={kpis['temporal_p99_255']} (<={temp_ceil:.1f}/255 @{kpis.get('target_fps', 38.0)}fps)",
        },
        "art_space_density": {
            "applicable": dense_app,
            "passed": (not dense_app) or (
                float(kpis["art_space_mean_luma"]) <= KPI_GATES["art_space_mean_luma_le"]
                and float(kpis["art_space_clip_pct"]) < KPI_GATES["art_space_clip_pct_lt"]
            ),
            "detail": (
                f"luma={kpis['art_space_mean_luma']} (<=0.65), clip={kpis['art_space_clip_pct']}% (<5.0)"
                if dense_app
                else "n/a (no high-density cluster detected)"
            ),
        },
        "timelessness": {
            "applicable": True,
            "passed": (
                bool(kpis["timeless_ok"])
                and float(kpis["cross_epoch_cosine_sim"]) < KPI_GATES["cross_epoch_cosine_sim_lt"]
            ),
            "detail": f"timeless_ok={kpis['timeless_ok']}, cross_epoch_cos={kpis['cross_epoch_cosine_sim']} (<0.82)",
        },
    }
    for name, c in checks.items():
        is_exempt = name in exempt
        c["exempt"] = is_exempt
        if is_exempt:
            c["passed"] = True
            c["detail"] = f"exempted by artistic preset ({c['detail']})"
    passed_count = sum(1 for c in checks.values() if c["passed"])
    return {
        "all_passed": passed_count == len(checks),
        "passed_count": passed_count,
        "total": len(checks),
        "exempt_gates": sorted(exempt),
        "checks": checks,
    }


def load_scene(project_path: Path) -> dict[str, Any]:
    """Load mapped 3D LEDs and build EffectContext fields matching EffectEngine.set_scene().

    Supports raw ``project.json`` files and unwrapped or wrapped ``GET /api/project?full=true``
    API snapshots (``{"project": ...}``). Raises ``ValueError`` if zero mapped LEDs exist.
    """
    with project_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    proj = raw["project"] if ("controllers" not in raw and isinstance(raw.get("project"), dict)) else raw

    ctrls = proj.get("controllers", [])
    ctrl_by_id = {c["id"]: c for c in ctrls}
    active_ids = {c["id"] for c in ctrls if not c.get("bridge_only", False)}
    desc_by_gid = {
        int(d["global_id"]): d
        for d in proj.get("led_table", [])
        if int(d.get("global_id", -1)) >= 0
    }
    m3d = proj.get("map_3d") or {}

    resolved_leds = []
    for l in m3d.get("leds", []):
        if l.get("source") not in ("measured", "interpolated"):
            continue
        gid = int(l.get("global_id", 0))
        desc = desc_by_gid.get(gid, {})
        cid = str(l.get("controller_id") or desc.get("controller_id") or "")
        if active_ids and cid not in active_ids:
            continue
        cname = str(
            ctrl_by_id.get(cid, {}).get("name")
            or l.get("controller_name")
            or desc.get("controller_name")
            or cid
        )
        lidx_val = int(l.get("led_index") if l.get("led_index") is not None else desc.get("led_index", 0))
        resolved_leds.append((gid, cid, cname, lidx_val, [l["x"], l["y"], l["z"]]))

    if not resolved_leds:
        scene_lbl = proj.get("name", project_path.parent.name)
        raise ValueError(f"Scene {scene_lbl!r} has 0 mapped measured/interpolated LEDs in map_3d.")

    resolved_leds.sort(key=lambda item: item[0])

    xyz = (
        np.array([item[4] for item in resolved_leds], dtype=np.float32)
        if resolved_leds
        else np.zeros((0, 3), dtype=np.float32)
    )
    cids = [item[1] for item in resolved_leds]
    cnames = [item[2] for item in resolved_leds]
    lidx = np.array([item[3] for item in resolved_leds], dtype=np.int32)
    gids = np.array([item[0] for item in resolved_leds], dtype=np.int32)

    masks_by_name: dict[str, np.ndarray] = {}
    masks_by_id: dict[str, np.ndarray] = {}
    for cname in set(cnames):
        masks_by_name[cname] = np.array([x == cname for x in cnames], dtype=bool)
    for cid in set(cids):
        masks_by_id[cid] = np.array([x == cid for x in cids], dtype=bool)

    bus_lengths = {
        c["id"]: list(c.get("bus_lengths") or ([int(c["led_count"])] if c.get("led_count", 0) > 0 else []))
        for c in ctrls
    }

    return {
        "scene_name": str(proj.get("name", project_path.parent.name)),
        "xyz": xyz,
        "controller_ids": cids,
        "controller_names": cnames,
        "led_indices": lidx,
        "global_ids": gids,
        "bus_lengths": bus_lengths,
        "masks_by_name": masks_by_name,
        "masks_by_id": masks_by_id,
        "groups": list(proj.get("led_groups", [])),
    }


def _accepts_ctx(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos = 0
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos += 1
    return pos >= 4


def load_effect(
    spec_str: str,
    *,
    project_path: Path | None = None,
    scene_name: str | None = None,
) -> dict[str, Any]:
    """Load an effect from file path, 'custom:<stem>', 'scene:<stem>', or 'builtin:<id>'."""
    p = Path(spec_str)
    if p.suffix == ".py" and p.exists():
        mod_path = p.resolve()
        eid = f"custom:{mod_path.stem}"
    elif spec_str.startswith("custom:"):
        stem = spec_str.split(":", 1)[1]
        mod_path = REPO_WORKTREE / "host" / "effects_custom" / f"{stem}.py"
        if not mod_path.exists():
            mod_path = MAIN_CHECKOUT / "host" / "effects_custom" / f"{stem}.py"
        eid = spec_str
    elif spec_str.startswith("scene:"):
        stem = spec_str.split(":", 1)[1]
        sname = scene_name or (project_path.parent.name if project_path is not None else DEFAULT_PROJECT.parent.name)
        candidates: list[Path] = []
        if project_path is not None:
            candidates.append(project_path.parent / "effects" / f"{stem}.py")
        candidates.append(REPO_WORKTREE / "projects" / sname / "effects" / f"{stem}.py")
        candidates.append(MAIN_CHECKOUT / "projects" / sname / "effects" / f"{stem}.py")
        mod_path = next((cand for cand in candidates if cand.exists()), candidates[0])
        eid = spec_str
    elif spec_str.startswith("builtin:"):
        bid = spec_str.split(":", 1)[1]
        eff = dict(BUILTIN_EFFECTS[bid])
        eff.setdefault("wants_ctx", _accepts_ctx(eff["fn"]))
        return eff
    elif spec_str in BUILTIN_EFFECTS:
        eff = dict(BUILTIN_EFFECTS[spec_str])
        eff.setdefault("wants_ctx", _accepts_ctx(eff["fn"]))
        return eff
    else:
        raise FileNotFoundError(f"Cannot resolve effect '{spec_str}'")

    spec = importlib.util.spec_from_file_location(f"preview_eff_{mod_path.stem}_{abs(hash(str(mod_path))) % 100000}", mod_path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Failed loading spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "render")
    return {
        "id": eid,
        "name": str(getattr(mod, "NAME", mod_path.stem)),
        "description": str(getattr(mod, "DESCRIPTION", "")),
        "fn": fn,
        "defaults": dict(getattr(mod, "DEFAULTS", {})),
        "wants_ctx": _accepts_ctx(fn),
        "path": str(mod_path),
    }


def eval_effect(
    eff: dict[str, Any],
    scene: dict[str, Any],
    t: float,
    dt: float,
    state: dict[str, Any],
    params_override: dict[str, Any] | None = None,
) -> np.ndarray:
    """Invoke shader matching EffectEngine._invoke_effect() and return float32 (N, 3) [0..255]."""
    params = dict(eff["defaults"])
    params["_float32"] = True
    if params_override:
        params.update(params_override)

    xyz = scene["xyz"]
    if eff["wants_ctx"]:
        ctx = EffectContext(
            scene_name=scene["scene_name"],
            xyz=xyz,
            controller_ids=scene["controller_ids"],
            controller_names=scene["controller_names"],
            led_indices=scene["led_indices"],
            global_ids=scene["global_ids"],
            bus_lengths=scene["bus_lengths"],
            masks_by_name=scene["masks_by_name"],
            masks_by_id=scene["masks_by_id"],
            groups=scene["groups"],
            available_effects={},
            state=state,
            dt=float(dt),
        )
        out = eff["fn"](xyz, float(t), params, ctx)
    else:
        out = eff["fn"](xyz, float(t), params)
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 255.0)


def project_points(xyz: np.ndarray, cam: dict[str, Any], width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pin-hole perspective projection returning (px, py, depth) arrays."""
    fwd = cam["target"] - cam["pos"]
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    up0 = cam["up"]
    right = np.cross(fwd, up0)
    right = right / max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)

    d = xyz - cam["pos"][None, :]
    depth = d @ fwd
    cx_cam = d @ right
    cy_cam = d @ up

    fy = 0.5 * height / np.tan(np.deg2rad(cam["fov_deg"] * 0.5))
    safe_z = np.maximum(depth, 0.15)
    px = (width * 0.5) + (cx_cam / safe_z) * fy
    py = (height * 0.5) - (cy_cam / safe_z) * fy
    return px.astype(np.float32), py.astype(np.float32), depth.astype(np.float32)


def render_bloom_frame(
    xyz: np.ndarray,
    rgb_255: np.ndarray,
    cam: dict[str, Any],
    width: int,
    height: int,
    *,
    exposure: float = 1.45,
    label: str | None = None,
    sublabel: str | None = None,
) -> np.ndarray:
    """Render a photorealistic pitch-black nighttime LED exposure with dual-scale optical bloom."""
    px, py, depth = project_points(xyz, cam, width, height)
    valid = (depth > 0.20) & (px >= 1) & (px < width - 2) & (py >= 1) & (py < height - 2)

    hdr = np.zeros((height, width, 3), dtype=np.float32)
    # True pitch-black night sky floor
    hdr[:, :, 0] = 0.0003
    hdr[:, :, 1] = 0.0003
    hdr[:, :, 2] = 0.0010

    if np.any(valid):
        vx = px[valid]
        vy = py[valid]
        vz = depth[valid]
        # Physical WS2812B LED radiance curve (gamma ~1.8) + inverse-distance falloff
        rad = np.power(np.clip(rgb_255[valid] / 255.0, 0.0, 1.0), 1.80).astype(np.float32)
        dist_gain = np.clip((3.1 / np.maximum(vz, 0.6)) ** 0.75, 0.45, 1.85)[:, None].astype(np.float32)
        # Tiny geometric hint on unlit diodes while preserving deep dark negative space
        emit = (rad * 2.35 + 0.0035) * dist_gain

        # Sub-pixel bilinear splatting onto float32 HDR canvas
        x0 = np.floor(vx).astype(np.int32)
        y0 = np.floor(vy).astype(np.int32)
        fx = (vx - x0)[:, None]
        fy = (vy - y0)[:, None]
        np.add.at(hdr, (y0, x0), emit * ((1.0 - fx) * (1.0 - fy)))
        np.add.at(hdr, (y0, x0 + 1), emit * (fx * (1.0 - fy)))
        np.add.at(hdr, (y0 + 1, x0), emit * ((1.0 - fx) * fy))
        np.add.at(hdr, (y0 + 1, x0 + 1), emit * (fx * fy))

    # Three-scale optical PSF: crisp diode core + tight halo + wide atmospheric scatter
    scale_ref = width / 960.0
    core = cv2.GaussianBlur(hdr, (0, 0), sigmaX=max(0.85, 1.15 * scale_ref))
    halo = cv2.GaussianBlur(hdr, (0, 0), sigmaX=max(2.2, 3.6 * scale_ref))
    atmos = cv2.GaussianBlur(hdr, (0, 0), sigmaX=max(8.0, 15.0 * scale_ref))
    radiance = core * 1.45 + halo * 0.68 + atmos * 0.28

    # Filmic exponential exposure curve -> sRGB
    tonemapped = 1.0 - np.exp(-radiance * np.float32(exposure))
    srgb = np.power(np.clip(tonemapped, 0.0, 1.0), 1.0 / 2.2)
    img_rgb = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    if label:
        cv2.putText(img_bgr, label, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 228, 240), 1, cv2.LINE_AA)
    if sublabel:
        cv2.putText(img_bgr, sublabel, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 162, 185), 1, cv2.LINE_AA)
    return img_bgr


def _rgb_to_hsv_metrics(rgb_01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mx = rgb_01.max(axis=1)
    mn = rgb_01.min(axis=1)
    delta = mx - mn
    sat = np.where(mx > 1e-5, delta / np.maximum(mx, 1e-5), 0.0)
    luma = 0.2126 * rgb_01[:, 0] + 0.7152 * rgb_01[:, 1] + 0.0722 * rgb_01[:, 2]
    return mx, sat, luma


def compute_kpis(eff: dict[str, Any], scene: dict[str, Any], *, target_fps: float = 38.0) -> dict[str, Any]:
    """Compute all 7 beauty & engineering KPIs cleanly for any mapped 3D venue."""
    xyz = scene["xyz"]
    n = len(xyz)
    fps_safe = max(10.0, float(target_fps))
    dt = 1.0 / fps_safe
    temporal_gate = round(14.0 * (38.0 / fps_safe), 2)

    # 1. Warm render latency (200 frames via direct shader invocation matching EffectEngine hot loop)
    st_perf: dict[str, Any] = {}
    perf_params = dict(eff["defaults"])
    perf_params["_float32"] = True
    perf_ctx = EffectContext(
        scene_name=scene["scene_name"],
        xyz=xyz,
        controller_ids=scene["controller_ids"],
        controller_names=scene["controller_names"],
        led_indices=scene["led_indices"],
        global_ids=scene["global_ids"],
        bus_lengths=scene["bus_lengths"],
        masks_by_name=scene["masks_by_name"],
        masks_by_id=scene["masks_by_id"],
        groups=scene["groups"],
        available_effects={},
        state=st_perf,
        dt=float(dt),
    )
    fn = eff["fn"]
    wants_ctx = eff["wants_ctx"]
    for tw in range(10):
        if wants_ctx:
            fn(xyz, 5.0 + tw * dt, perf_params, perf_ctx)  # warmup
        else:
            fn(xyz, 5.0 + tw * dt, perf_params)
    times_ms = []
    t_cur = 10.0
    gc_was = gc.isenabled()
    gc.disable()
    try:
        for _ in range(200):
            t0 = time.perf_counter()
            if wants_ctx:
                fn(xyz, t_cur, perf_params, perf_ctx)
            else:
                fn(xyz, t_cur, perf_params)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            t_cur += dt
    finally:
        if gc_was:
            gc.enable()
    render_ms_med = float(np.median(times_ms))
    render_ms_p99 = float(np.percentile(times_ms, 99))

    # 2 & 3 & 6. Chiaroscuro, Chroma Purity, Low-Dither Chatter & Dense-Cluster Safety over 40 samples
    canopy_mask = np.zeros(n, dtype=bool)
    art_mask = np.zeros(n, dtype=bool)
    for cname, m in scene["masks_by_name"].items():
        cl = cname.lower()
        if any(tok in cl for tok in ("perl4", "ammo6", "ammo8", "ammo4")):
            canopy_mask |= m
        if "art space" in cl or "tuirya" in cl:
            art_mask |= m

    # Venue-agnostic geometric fallback if no explicit high-density ribbon controller name exists
    if not np.any(art_mask) and n > 30:
        span_xyz = max(0.35, 0.5 * float(np.max(np.ptp(xyz, axis=0))))
        tree_d = cKDTree(xyz)
        counts_d = np.array([len(nb) for nb in tree_d.query_ball_point(xyz, r=0.045 * span_xyz)], dtype=np.float32)
        med_d = max(1.0, float(np.median(counts_d)))
        dense_pts = counts_d > (2.5 * med_d)
        if int(np.sum(dense_pts)) >= 12:
            art_mask = dense_pts

    dense_applicable = bool(np.any(art_mask))
    seam_mask = canopy_mask if np.any(canopy_mask) else np.ones(n, dtype=bool)

    st_scan: dict[str, Any] = {}
    eval_effect(eff, scene, 0.0, dt, st_scan)
    sample_times = np.linspace(12.0, 888.0, 40)
    void_fracs, mid_fracs, rim_fracs = [], [], []
    chromas, mud_fracs, dither_fracs = [], [], []
    art_lumas, art_clips = [], []
    epoch_vecs = []

    for ts in sample_times:
        rgb_255 = eval_effect(eff, scene, float(ts), 0.5, st_scan)
        dither_fracs.append(float(((rgb_255 > 0.01) & (rgb_255 < 6.0)).any(axis=1).mean()))
        rgb = rgb_255 / 255.0
        mx, sat, luma = _rgb_to_hsv_metrics(rgb)
        void_fracs.append(float(np.mean(luma < 0.12)))
        mid_fracs.append(float(np.mean((luma >= 0.12) & (luma <= 0.65))))
        rim_fracs.append(float(np.mean(luma > 0.65)))
        lit = luma > 0.12
        if np.any(lit):
            chromas.append(float(np.mean(sat[lit])))
        mud_fracs.append(float(np.mean((luma > 0.15) & (luma < 0.65) & (sat < 0.25))))
        if dense_applicable:
            al = luma[art_mask]
            art_lumas.append(float(np.mean(al)))
            art_clips.append(float(np.mean(al > 0.95)))
        epoch_vecs.append(rgb.reshape(-1))

    # 4. 3D Seam Ratio across adjacent controllers
    seam_ratio = 1.0
    seam_applicable = False
    if np.any(seam_mask):
        c_idx = np.flatnonzero(seam_mask)
        c_pts = xyz[c_idx]
        c_cids = [scene["controller_ids"][i] for i in c_idx]
        if len(set(c_cids)) >= 2:
            span_s = max(0.35, float(np.max(np.ptp(c_pts, axis=0))))
            rad_s = 0.12 if np.any(canopy_mask) else max(0.06, 0.045 * span_s)
            tree = cKDTree(c_pts)
            pairs = tree.query_pairs(rad_s)
            intra_pairs = [(i, j) for i, j in pairs if c_cids[i] == c_cids[j]]
            inter_pairs = [(i, j) for i, j in pairs if c_cids[i] != c_cids[j]]
            if intra_pairs and inter_pairs:
                seam_applicable = True
                ia = np.array(intra_pairs)
                ea = np.array(inter_pairs)
                intra_diffs, inter_diffs = [], []
                for ts in (45.0, 250.0, 520.0, 760.0):
                    rgb = eval_effect(eff, scene, ts, dt, st_scan) / 255.0
                    crgb = rgb[c_idx]
                    intra_diffs.append(float(np.mean(np.linalg.norm(crgb[ia[:, 0]] - crgb[ia[:, 1]], axis=1))))
                    inter_diffs.append(float(np.mean(np.linalg.norm(crgb[ea[:, 0]] - crgb[ea[:, 1]], axis=1))))
                seam_ratio = float(np.mean(inter_diffs) / max(1e-5, np.mean(intra_diffs)))

    # 5. Temporal Fluidity at target FPS (120 frames)
    st_fluid: dict[str, Any] = {}
    prev = eval_effect(eff, scene, 120.0, dt, st_fluid)
    deltas = []
    for k in range(1, 121):
        cur = eval_effect(eff, scene, 120.0 + k * dt, dt, st_fluid)
        deltas.append(np.abs(cur - prev))
        prev = cur
    temporal_p99 = float(np.percentile(np.concatenate(deltas, axis=0), 99))

    # 7. Long-Horizon Infinite Timelessness (t=0, 3600, 109036.135, 10_000_000 s)
    st_long: dict[str, Any] = {}
    timeless_ok = True
    for t_big in (0.0, 3600.0, 109036.135, 10_000_000.0):
        f1 = eval_effect(eff, scene, t_big, dt, st_long)
        f2 = eval_effect(eff, scene, t_big + dt, dt, st_long)
        if not (np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))):
            timeless_ok = False
        if float(np.percentile(np.abs(f2 - f1), 99)) > max(25.0, temporal_gate * 1.8):
            timeless_ok = False
    sims = []
    for i in range(0, len(epoch_vecs), 5):
        for j in range(i + 5, len(epoch_vecs), 5):
            a, b = epoch_vecs[i], epoch_vecs[j]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            if na > 1e-5 and nb > 1e-5:
                sims.append(float(np.dot(a, b) / (na * nb)))
    cross_epoch_cos = float(np.mean(sims)) if sims else 0.0

    return {
        "effect_id": eff["id"],
        "effect_name": eff["name"],
        "target_fps": round(fps_safe, 1),
        "temporal_gate_255": temporal_gate,
        "render_ms_median": round(render_ms_med, 3),
        "render_ms_p99": round(render_ms_p99, 3),
        "dark_void_pct": round(100.0 * float(np.mean(void_fracs)), 2),
        "mid_nebula_pct": round(100.0 * float(np.mean(mid_fracs)), 2),
        "radiant_rim_pct": round(100.0 * float(np.mean(rim_fracs)), 2),
        "mean_chroma": round(float(np.mean(chromas)) if chromas else 0.0, 3),
        "mud_pct": round(100.0 * float(np.mean(mud_fracs)), 2),
        "low_dither_pct": round(100.0 * float(np.mean(dither_fracs)), 2),
        "seam_ratio": round(seam_ratio, 3),
        "seam_applicable": seam_applicable,
        "temporal_p99_255": round(temporal_p99, 2),
        "art_space_mean_luma": round(float(np.mean(art_lumas)) if art_lumas else 0.0, 3),
        "art_space_clip_pct": round(100.0 * float(np.mean(art_clips)) if art_clips else 0.0, 2),
        "dense_applicable": dense_applicable,
        "timeless_ok": bool(timeless_ok),
        "cross_epoch_cosine_sim": round(cross_epoch_cos, 3),
    }


def _grid(panels: list[np.ndarray], cols: int, pad: int = 8) -> np.ndarray:
    if not panels:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    h, w = panels[0].shape[:2]
    rows = (len(panels) + cols - 1) // cols
    canvas = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), 10, dtype=np.uint8)
    for idx, p in enumerate(panels):
        r, c = divmod(idx, cols)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        canvas[y : y + h, x : x + w] = p
    return canvas


def build_visual_suite(
    eff: dict[str, Any],
    scene: dict[str, Any],
    out_dir: Path,
    *,
    hero_t: float = 135.0,
    compare_specs: list[str] | None = None,
    mp4_seconds: int = 0,
    exposure: float = 1.45,
    cameras: dict[str, dict[str, Any]] | None = None,
    check_gates: bool = False,
    exempt_gates: list[str] | set[str] | tuple[str, ...] | None = None,
    project_path: Path | None = None,
    target_fps: float = 38.0,
    anonymize_compare: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    xyz = scene["xyz"]
    cams = cameras or CAMERAS

    # 1. Multiview (top wide Street Hero + 2x2 secondary angles)
    st: dict[str, Any] = {}
    # Warm state over a few steps so stateful stars/trails settle cleanly
    for tw in np.linspace(max(0.0, hero_t - 6.0), hero_t, 12):
        rgb_hero = eval_effect(eff, scene, float(tw), 0.5, st)

    hero_img = render_bloom_frame(
        xyz,
        rgb_hero,
        cams["street_hero"],
        1440,
        580,
        exposure=exposure,
        label=f"{eff['name']}  |  {cams['street_hero']['label']}",
        sublabel=f"t = {hero_t:.1f}s  |  {len(xyz):,} mapped 3D LEDs",
    )
    sub_panels = [
        render_bloom_frame(
            xyz,
            rgb_hero,
            cams[key],
            716,
            400,
            exposure=exposure,
            label=cams[key]["label"],
        )
        for key in ("oblique_left", "oblique_right", "courtyard", "top_down")
    ]
    sub_grid = _grid(sub_panels, cols=2, pad=8)
    pad = 8
    mw = max(hero_img.shape[1] + 2 * pad, sub_grid.shape[1])
    mv_canvas = np.full((hero_img.shape[0] + sub_grid.shape[0] + pad, mw, 3), 10, dtype=np.uint8)
    x_off = (mw - hero_img.shape[1]) // 2
    mv_canvas[pad : pad + hero_img.shape[0], x_off : x_off + hero_img.shape[1]] = hero_img
    gx_off = (mw - sub_grid.shape[1]) // 2
    gy_off = pad + hero_img.shape[0]
    mv_canvas[gy_off : gy_off + sub_grid.shape[0], gx_off : gx_off + sub_grid.shape[1]] = sub_grid
    cv2.imwrite(str(out_dir / "multiview.png"), mv_canvas)

    # 2. 8-Epoch Evolution Strip (4x2 across 15 minutes)
    evo_times = [20.0, 125.0, 235.0, 355.0, 475.0, 600.0, 735.0, 865.0]
    evo_panels = []
    st_evo: dict[str, Any] = {}
    prev_t = 0.0
    for ts in evo_times:
        # Step several frames approaching ts so particle/star states match real playback
        for step_t in np.linspace(max(prev_t, ts - 3.0), ts, 8):
            rgb = eval_effect(eff, scene, float(step_t), 0.375, st_evo)
        prev_t = ts
        evo_panels.append(
            render_bloom_frame(
                xyz,
                rgb,
                cams["street_hero"],
                720,
                310,
                exposure=exposure,
                label=f"t = {ts:.0f}s",
            )
        )
    cv2.imwrite(str(out_dir / "evolution.png"), _grid(evo_panels, cols=2, pad=8))

    # 3. 6-Frame Rapid Motion Strip (dt = 0.65 s)
    motion_panels = []
    st_mot: dict[str, Any] = {}
    t_start = hero_t
    for tw in np.linspace(max(0.0, t_start - 3.0), t_start, 8):
        eval_effect(eff, scene, float(tw), 0.375, st_mot)
    for k in range(6):
        tm = t_start + k * 0.65
        rgb_m = eval_effect(eff, scene, tm, 0.65 if k > 0 else 0.033, st_mot)
        motion_panels.append(
            render_bloom_frame(
                xyz,
                rgb_m,
                cams["street_hero"],
                720,
                310,
                exposure=exposure,
                label=f"Motion +{k * 0.65:.2f}s (t={tm:.2f}s)",
            )
        )
    cv2.imwrite(str(out_dir / "motion.png"), _grid(motion_panels, cols=2, pad=8))

    # 4. Side-by-Side Comparison Sheet (identical exposure & Street Hero camera)
    if compare_specs:
        cmp_specs = [eff] + [
            load_effect(s, project_path=project_path, scene_name=scene.get("scene_name"))
            for s in compare_specs
        ]
        cmp_panels = []
        for c_idx_lbl, ce in enumerate(cmp_specs):
            cst: dict[str, Any] = {}
            t_cmp = hero_t if ce["id"] == eff["id"] else 48.0
            for tw in np.linspace(max(0.0, t_cmp - 4.0), t_cmp, 16):
                rgb_c = eval_effect(ce, scene, float(tw), 0.25, cst)
            lbl = (
                f"Candidate {chr(65 + c_idx_lbl)}"
                if anonymize_compare
                else f"{ce['name']}  ({ce['id']})"
            )
            cmp_panels.append(
                render_bloom_frame(
                    xyz,
                    rgb_c,
                    cams["street_hero"],
                    800,
                    360,
                    exposure=exposure,
                    label=lbl,
                    sublabel=f"Street Hero View @ t={t_cmp:.0f}s (identical optical exposure)",
                )
            )
        cv2.imwrite(str(out_dir / "compare.png"), _grid(cmp_panels, cols=2, pad=10))

    # 5. Optional 30 FPS Street Hero MP4 preview
    if mp4_seconds > 0:
        mp4_path = out_dir / "street_preview.mp4"
        w_v, h_v, fps_v = 1280, 520, 30
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w_v}x{h_v}",
            "-r",
            str(fps_v),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        st_vid: dict[str, Any] = {}
        dt_v = 1.0 / fps_v
        total_frames = int(mp4_seconds * fps_v)
        # Render accelerated time-lapse or real-time 1x around hero_t
        t_v = max(0.0, hero_t - 4.0)
        assert proc.stdin is not None
        for f_i in range(total_frames):
            rgb_v = eval_effect(eff, scene, t_v, dt_v, st_vid)
            frame_bgr = render_bloom_frame(
                xyz,
                rgb_v,
                cams["street_hero"],
                w_v,
                h_v,
                exposure=exposure,
                label=f"{eff['name']}  |  Street View (30 FPS Night Exposure)",
                sublabel=f"t = {t_v:.1f}s",
            )
            proc.stdin.write(frame_bgr.tobytes())
            t_v += dt_v
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {stderr[-400:]}")

    kpis = compute_kpis(eff, scene, target_fps=target_fps)
    if check_gates:
        kpis["gates"] = evaluate_gates(kpis, exempt_gates=exempt_gates)
    (out_dir / "metrics.json").write_text(json.dumps(kpis, indent=2), encoding="utf-8")
    return kpis


def main() -> None:
    parser = argparse.ArgumentParser(description="Nighttime 3D LED Optical Bloom Visualizer & KPI Critic")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--effect", required=True, help="Effect path, custom:<name>, scene:<name>, or builtin:<name>")
    parser.add_argument("--compare", nargs="*", default=[], help="Additional effects for side-by-side compare.png")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hero-t", type=float, default=135.0)
    parser.add_argument("--exposure", type=float, default=1.45)
    parser.add_argument("--mp4", type=int, default=0, help="Render N-second 30 FPS Street Hero MP4")
    parser.add_argument("--auto-cameras", action="store_true", help="Auto-frame 5 cameras from scene 3D bounding box")
    parser.add_argument("--street-dir", type=str, default="", help="Viewer direction from scene center as 'x,y,z'")
    parser.add_argument("--target-fps", type=float, default=38.0, help="Fleet target FPS for temporal fluidity check")
    parser.add_argument("--anonymize-compare", action="store_true", help="Label compare.png candidates A/B/C/D for blind review")
    parser.add_argument("--check-gates", action="store_true", help="Evaluate and include the 7 KPI gates in metrics.json")
    parser.add_argument("--strict-gates", action="store_true", help="Exit with code 2 if any KPI gate fails (implies --check-gates)")
    parser.add_argument(
        "--exempt-gates",
        nargs="*",
        choices=sorted(AESTHETIC_EXEMPTABLE_GATES),
        default=[],
        help="Individually exempt aesthetic gates while strictly enforcing all other applicable gates",
    )
    args = parser.parse_args()

    scene = load_scene(args.project)
    eff = load_effect(args.effect, project_path=args.project, scene_name=scene.get("scene_name"))
    street_vec: np.ndarray | None = None
    if args.street_dir.strip():
        parts = [float(v.strip()) for v in args.street_dir.split(",")]
        if len(parts) != 3:
            raise ValueError(f"--street-dir must be 'x,y,z', got {args.street_dir!r}")
        street_vec = np.array(parts, dtype=np.float32)

    use_auto = args.auto_cameras or street_vec is not None or scene["scene_name"] != "tree-evening"
    cameras = build_auto_cameras(scene["xyz"], street_dir=street_vec) if use_auto else CAMERAS
    check_gates = args.check_gates or args.strict_gates

    kpis = build_visual_suite(
        eff,
        scene,
        args.out_dir,
        hero_t=args.hero_t,
        compare_specs=args.compare,
        mp4_seconds=args.mp4,
        exposure=args.exposure,
        cameras=cameras,
        check_gates=check_gates,
        exempt_gates=args.exempt_gates,
        project_path=args.project,
        target_fps=args.target_fps,
        anonymize_compare=args.anonymize_compare,
    )
    print(json.dumps(kpis, indent=2))
    if args.strict_gates and not kpis.get("gates", {}).get("all_passed", False):
        sys.exit(2)


if __name__ == "__main__":
    main()
