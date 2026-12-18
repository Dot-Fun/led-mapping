"""Multi-Group Show Composer — run independent animations & parallel planes per painted LED group."""
from __future__ import annotations

from typing import Any

import numpy as np

from ledmap.engine.plane_corridor import (
    PLANE_ANIMATIONS,
    effect_plane_corridor,
)

GROUP_SHOW_DEFAULTS: dict[str, Any] = {
    "speed": 1.0,
    "solo_group_id": "",
    "preview_group_id": "",
    "preview_mode": "",  # "" | "paint" | "planes"
}


def _point_in_polygon_2d(px: float, pz: float, poly: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test in 2D XZ plane."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = float(poly[i][0]), float(poly[i][1])
        xj, zj = float(poly[j][0]), float(poly[j][1])
        if ((zi > pz) != (zj > pz)) and (px < (xj - xi) * (pz - zi) / ((zj - zi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def capture_led_ids_in_shape(leds: list[Any], shape: dict[str, Any] | Any) -> list[int]:
    """Return sorted global_ids of all mapped LEDs inside a 3D GroupShape (box, prism, or sphere)."""
    if not leds or shape is None:
        return []
    s = shape.model_dump() if hasattr(shape, "model_dump") else dict(shape)
    kind = str(s.get("kind") or "box")
    out: list[int] = []

    if kind == "sphere":
        cx, cy, cz = [float(v) for v in (s.get("center") or [0.0, 0.0, 0.0])[:3]]
        r = max(0.01, float(s.get("radius", 0.35)))
        r2 = r * r
        for led in leds:
            if getattr(led, "source", "") == "unmapped":
                continue
            dx = float(led.x) - cx
            dy = float(led.y) - cy
            dz = float(led.z) - cz
            if dx * dx + dy * dy + dz * dz <= r2:
                out.append(int(led.global_id))
        return sorted(set(out))

    if kind == "prism":
        poly = s.get("polygon_xz") or []
        if len(poly) < 3:
            return []
        y_lo = float(min(s.get("y_min", -1e9), s.get("y_max", 1e9)))
        y_hi = float(max(s.get("y_min", -1e9), s.get("y_max", 1e9)))
        xs = [float(p[0]) for p in poly]
        zs = [float(p[1]) for p in poly]
        x_lo, x_hi = min(xs), max(xs)
        z_lo, z_hi = min(zs), max(zs)
        for led in leds:
            if getattr(led, "source", "") == "unmapped":
                continue
            lx, ly, lz = float(led.x), float(led.y), float(led.z)
            if ly < y_lo or ly > y_hi or lx < x_lo or lx > x_hi or lz < z_lo or lz > z_hi:
                continue
            if _point_in_polygon_2d(lx, lz, poly):
                out.append(int(led.global_id))
        return sorted(set(out))

    # Default: oriented 3D box (rotated around Y by yaw_deg)
    cx, cy, cz = [float(v) for v in (s.get("center") or [0.0, 0.0, 0.0])[:3]]
    sx, sy, sz = [max(0.02, float(v)) for v in (s.get("size") or [0.5, 0.5, 0.5])[:3]]
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    yaw = np.deg2rad(float(s.get("yaw_deg", 0.0)))
    cos_y = float(np.cos(-yaw))
    sin_y = float(np.sin(-yaw))
    for led in leds:
        if getattr(led, "source", "") == "unmapped":
            continue
        dx = float(led.x) - cx
        dy = float(led.y) - cy
        dz = float(led.z) - cz
        if abs(dy) > hy:
            continue
        rx = dx * cos_y + dz * sin_y
        rz = -dx * sin_y + dz * cos_y
        if abs(rx) <= hx and abs(rz) <= hz:
            out.append(int(led.global_id))
    return sorted(set(out))


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    raw = (hex_color or "#38bdf8").strip().lstrip("#")
    if len(raw) == 6:
        try:
            return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
        except ValueError:
            pass
    return (56, 189, 248)


def _sub_context(ctx: Any, sub_pos: np.ndarray, sub_xyz: np.ndarray, grp_state: dict[str, Any], dt: float) -> Any:
    """Slice EffectContext strictly to one group's mapped LED indices."""
    from ledmap.engine.effects import EffectContext

    cids = [ctx.controller_ids[int(i)] for i in sub_pos]
    cnames = [ctx.controller_names[int(i)] for i in sub_pos]
    lidx = ctx.led_indices[sub_pos]
    gids = ctx.global_ids[sub_pos]
    masks_by_id: dict[str, np.ndarray] = {}
    masks_by_name: dict[str, np.ndarray] = {}
    for cid in set(cids):
        masks_by_id[cid] = np.array([x == cid for x in cids], dtype=bool)
    for cname in set(cnames):
        masks_by_name[cname] = np.array([x == cname for x in cnames], dtype=bool)
    return EffectContext(
        scene_name=ctx.scene_name,
        xyz=sub_xyz,
        controller_ids=cids,
        controller_names=cnames,
        led_indices=lidx,
        global_ids=gids,
        bus_lengths=ctx.bus_lengths,
        masks_by_name=masks_by_name,
        masks_by_id=masks_by_id,
        state=grp_state,
        dt=dt,
    )


def effect_group_show(xyz: np.ndarray, t: float, params: dict[str, Any], ctx: Any = None) -> np.ndarray:
    """Render every enabled LEDGroup simultaneously with its own isolated corridor & animation."""
    from ledmap.engine.effects import BUILTIN_EFFECTS

    n = len(xyz)
    if n == 0 or ctx is None:
        return np.zeros((n, 3), dtype=np.uint8)

    groups = params.get("groups")
    if groups is None:
        groups = getattr(ctx, "groups", None) or []
    if not groups:
        return np.zeros((n, 3), dtype=np.uint8)

    # Map global_id -> local index inside ctx.xyz (cached per scene size)
    st = ctx.state
    if st.get("_gid_n") != n or "_gid_to_pos" not in st:
        st["_gid_n"] = n
        st["_gid_to_pos"] = {int(g): idx for idx, g in enumerate(ctx.global_ids)}
        st["_sub_cache"] = {}
        st["_grp_states"] = {}
        st["_grp_phase"] = {}

    gid_to_pos: dict[int, int] = st["_gid_to_pos"]
    sub_cache: dict[str, tuple[tuple[int, ...], np.ndarray]] = st["_sub_cache"]
    grp_states: dict[str, dict[str, Any]] = st["_grp_states"]
    grp_phase: dict[str, float] = st["_grp_phase"]

    preview_gid = str(params.get("preview_group_id") or "")
    preview_mode = str(params.get("preview_mode") or "")

    out = np.zeros((n, 3), dtype=np.uint8)
    # The engine bounds frame time before applying master speed and music.
    base_dt = max(0.0, float(getattr(ctx, "dt", 0.033)))

    def _positions_for_group(grp: dict[str, Any]) -> np.ndarray:
        gid = str(grp.get("id") or "")
        raw_ids = grp.get("led_ids") or []
        key = tuple(int(x) for x in raw_ids)
        cached = sub_cache.get(gid)
        if cached is not None and cached[0] == key:
            return cached[1]
        pos = np.array([gid_to_pos[g] for g in key if g in gid_to_pos], dtype=np.int32)
        sub_cache[gid] = (key, pos)
        return pos

    # ── Dedicated physical preview mode for the group currently being edited ──
    if preview_gid and preview_mode in ("paint", "planes"):
        target = next((g for g in groups if str(g.get("id") or "") == preview_gid), None)
        if target is None:
            return out
        pos = _positions_for_group(target)
        if len(pos) == 0:
            return out
        if preview_mode == "paint":
            # Light every LED painted into this group in its vivid color (everything else OFF!)
            r, g_c, b = _hex_to_rgb(str(target.get("color") or "#38bdf8"))
            # Gentle breathing pulse so it's unmistakable outdoors
            pulse = 0.82 + 0.18 * float(np.sin(t * 4.5))
            out[pos] = (
                int(min(255, r * pulse)),
                int(min(255, g_c * pulse)),
                int(min(255, b * pulse)),
            )
            return out
        # preview_mode == "planes": Cyan Start / Coral End slice strictly on THIS group's LEDs!
        corridor = target.get("corridor") or {}
        sub_xyz = xyz[pos]
        g_st = grp_states.setdefault(f"preview:{preview_gid}", {})
        sub_ctx = _sub_context(ctx, pos, sub_xyz, g_st, base_dt)
        sub_rgb = effect_plane_corridor(
            sub_xyz,
            t,
            {
                "normal": corridor.get("normal", [0.0, -1.0, 0.0]),
                "d_start": float(corridor.get("d_start", -0.35)),
                "d_end": float(corridor.get("d_end", 0.25)),
                "clip_outside": True,
                "preview_planes": True,
                "controller_ids": [],
            },
            sub_ctx,
        )
        out[pos] = sub_rgb
        return out

    # Solo temporarily overrides mutes, including the target's. Deleting the
    # soloed group immediately restores the enabled mix.
    solo_gid = str(params.get("solo_group_id") or "")
    solo = next((g for g in groups if g.get("id") == solo_gid), None) if solo_gid else None
    active_groups = [solo] if solo is not None else (g for g in groups if g.get("enabled", True))
    for grp in active_groups:
        gid = str(grp.get("id") or "")
        pos = _positions_for_group(grp)
        if len(pos) == 0:
            continue

        anim = str(grp.get("animation") or "icy_shooting_stars")
        g_params = dict(grp.get("params") or {})
        for key in ("_audio", "_music", "_music_tail"):
            g_params.pop(key, None)
            if key in params:
                g_params[key] = params[key]
        g_params.pop("_activity", None)
        if "_activity" in params:
            g_params["_activity"] = params["_activity"][pos]
        g_speed = float(g_params.get("speed", 1.0))
        g_bri = float(np.clip(grp.get("brightness", 1.0), 0.0, 1.0))
        dt_g = base_dt * max(0.05, g_speed)
        phase_g = grp_phase.get(gid, 0.0) + dt_g
        grp_phase[gid] = phase_g

        sub_xyz = xyz[pos]
        g_st = grp_states.setdefault(gid, {})

        if anim in PLANE_ANIMATIONS:
            corridor = grp.get("corridor") or {}
            sub_ctx = _sub_context(ctx, pos, sub_xyz, g_st, dt_g)
            merged_p = {
                **g_params,
                "speed": 1.0,
                "normal": corridor.get("normal", [0.0, -1.0, 0.0]),
                "d_start": float(corridor.get("d_start", -0.35)),
                "d_end": float(corridor.get("d_end", 0.25)),
                "clip_outside": bool(corridor.get("clip_outside", True)),
                "feather": float(corridor.get("feather", 0.06)),
                "controller_ids": [],
                "animation": anim,
                "preview_planes": False,
            }
            sub_rgb = effect_plane_corridor(sub_xyz, phase_g, merged_p, sub_ctx)
        else:
            avail = getattr(ctx, "available_effects", None) or {}
            eff_meta = avail.get(anim) or BUILTIN_EFFECTS.get(anim)
            if eff_meta is None or anim in ("plane_corridor", "group_show"):
                eff_meta = BUILTIN_EFFECTS["plasma_3d"]
            run_p = {**eff_meta.get("defaults", {}), **g_params, "speed": 1.0}
            if eff_meta.get("wants_ctx"):
                sub_ctx = _sub_context(ctx, pos, sub_xyz, g_st, dt_g)
                sub_rgb = eff_meta["fn"](sub_xyz, phase_g, run_p, sub_ctx)
            else:
                sub_rgb = eff_meta["fn"](sub_xyz, phase_g, run_p)

        if g_bri < 0.999:
            sub_rgb = np.clip(sub_rgb.astype(np.float32) * g_bri, 0, 255).astype(np.uint8)
        out[pos] = sub_rgb

    return out
