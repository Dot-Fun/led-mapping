"""Safe export/import of shareable 3D scene bundles (.ledscene.zip), mode packs (.ledmodes.zip),
single custom Python shaders (.py), starter scaffolding, and AI-ready MODE_GUIDE.md docs."""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

from ledmap.models import LEDGroup, PlanePreset, ProjectData, SceneEffectSettings
from ledmap.storage import ProjectStore, _safe_name

MAX_SCENE_ZIP_BYTES = 50 * 1024 * 1024
MAX_SCENE_UNCOMPRESSED_BYTES = 120 * 1024 * 1024
MAX_MODE_PY_BYTES = 512 * 1024
_EFFECT_FILE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}\.py$")
_EFFECT_STEM_RE = re.compile(r"[^A-Za-z0-9_]+")


def validate_effect_filename(filename: str) -> str:
    """Validate and return a safe Python mode filename (no traversal, no leading underscore)."""
    base = filename.strip()
    if "/" in base or "\\" in base or ".." in base:
        raise ValueError(f"Invalid effect filename '{filename}': path separators are not allowed")
    if not _EFFECT_FILE_RE.match(base):
        raise ValueError(
            f"Invalid effect filename '{filename}': must start with a letter and use only letters, digits, or underscores ending in .py"
        )
    return base


def sanitize_effect_stem(name: str) -> str:
    """Convert a human-friendly mode name into a safe Python module stem."""
    raw = _EFFECT_STEM_RE.sub("_", name.strip().lower()).strip("_")
    if not raw or not raw[0].isalpha():
        raw = f"mode_{raw}" if raw else "custom_mode"
    return raw[:64]


def _check_safe_zip_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    if not name or name.startswith("/") or name.startswith("\\"):
        raise ValueError(f"Unsafe zip entry path: {name!r}")
    parts = Path(name).parts
    if any(p in ("..", "") for p in parts):
        raise ValueError(f"Unsafe zip entry traversal: {name!r}")
    # Reject symlinks (Unix mode 0o120000 in upper 16 bits of external_attr)
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0o120000:
        raise ValueError(f"Symlink entries are not allowed in bundles: {name!r}")


def _read_zip_safe(raw_bytes: bytes, *, max_compressed: int, max_uncompressed: int) -> zipfile.ZipFile:
    if len(raw_bytes) > max_compressed:
        raise ValueError(f"Bundle exceeds maximum size ({max_compressed // (1024 * 1024)} MiB)")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid zip archive") from exc
    total_uncompressed = 0
    for info in zf.infolist():
        _check_safe_zip_member(info)
        total_uncompressed += info.file_size
        if total_uncompressed > max_uncompressed:
            zf.close()
            raise ValueError(
                f"Uncompressed bundle exceeds limit ({max_uncompressed // (1024 * 1024)} MiB)"
            )
    return zf


def _pick_unique_scene_name(store: ProjectStore, desired: str) -> str:
    base = _safe_name(desired)
    if not store.project_path(base).exists():
        return base
    idx = 2
    while store.project_path(f"{base}-{idx}").exists():
        idx += 1
    return f"{base}-{idx}"


def generate_mode_guide_md(project: ProjectData, effect_files: list[str] | None = None) -> str:
    """Generate an AI- and human-ready MODE_GUIDE.md describing this scene's exact 3D geometry & API."""
    mapped = [l for l in (project.map_3d.leds if project.map_3d else []) if l.source != "unmapped"]
    total_leds = len(project.led_table) or (project.map_3d.total_leds if project.map_3d else 0)
    mapped_by_ctrl: dict[str, int] = {}
    for l in mapped:
        mapped_by_ctrl[l.controller_id] = mapped_by_ctrl.get(l.controller_id, 0) + 1

    if mapped:
        xs = [l.x for l in mapped]
        ys = [l.y for l in mapped]
        zs = [l.z for l in mapped]
        bbox_line = (
            f"X `[{min(xs):.2f}, {max(xs):.2f}]`, "
            f"Y `[{min(ys):.2f}, {max(ys):.2f}]` (up), "
            f"Z `[{min(zs):.2f}, {max(zs):.2f}]` "
            f"(span `{max(xs)-min(xs):.2f} × {max(ys)-min(ys):.2f} × {max(zs)-min(zs):.2f}`)"
        )
    else:
        bbox_line = "No solved 3D map yet (falls back to synthetic 1D X-axis line `[-1, 1]`)."

    lines = [
        f"# Mode Development Guide — `{project.name}`",
        "",
        "This scene bundle is ready for offline **Simulation Mode** in 3D LED Mapping Studio.",
        "",
        "## Quick Start (Zero Hardware Needed)",
        "",
        "```bash",
        f"./scripts/sim.sh {project.name}.ledscene.zip",
        "```",
        "",
        "Or drag-and-drop this `.ledscene.zip` directly onto the 3D Studio canvas in your browser.",
        "Edit any `.py` file under `projects/<scene>/effects/` (or use Studio's built-in Code Editor with `⌘S`) — changes hot-reload live in ~0.5 s.",
        "",
        "## Scene Geometry",
        "",
        f"- **Mapped LEDs:** `{len(mapped)}` / `{total_leds}`",
        f"- **3D Bounding Box:** {bbox_line}",
        "",
        "### Controllers (`ctx.masks_by_name` / `ctx.masks_by_id`)",
        "",
        "| Name | ID | LED Count | Bus Lengths | Mapped | Role |",
        "|---|---|---:|---|---:|---|",
    ]
    for c in project.controllers:
        buses = ", ".join(str(b) for b in c.bus_lengths) if c.bus_lengths else str(c.led_count)
        role = "bridge_only" if c.bridge_only else ("active" if c.selected else "unselected")
        lines.append(
            f"| `{c.name}` | `{c.id}` | {c.led_count} | `{buses}` | {mapped_by_ctrl.get(c.id, 0)} | {role} |"
        )

    if project.led_groups:
        lines.extend([
            "",
            "### LED Groups (`ctx.groups`)",
            "",
            "| Group Name | ID | LEDs | Default Animation |",
            "|---|---|---:|---|",
        ])
        for g in project.led_groups:
            lines.append(f"| `{g.name}` | `{g.id}` | {len(g.led_ids)} | `{g.animation}` |")

    if effect_files:
        lines.extend(["", "### Bundled Scene Effects", ""])
        for fn in effect_files:
            lines.append(f"- `effects/{fn}`")

    lines.extend([
        "",
        "## Custom Mode Python API",
        "",
        "Drop a `.py` file into `projects/<scene>/effects/` (scene-scoped) or `host/effects_custom/` (global).",
        "Numeric entries in `DEFAULTS` automatically become live sliders in the Studio UI.",
        "",
        "```python",
        "import numpy as np",
        "from ledmap.engine.effects import _hsv_to_rgb_f32, _normalize_bbox, _finalize_rgb",
        "",
        'NAME = "My Custom Mode"',
        'DESCRIPTION = "Short description shown in Studio."',
        'DEFAULTS = {"speed": 1.0, "scale": 2.0, "hue": 0.58}',
        "",
        "def render(xyz: np.ndarray, t: float, params: dict, ctx) -> np.ndarray:",
        "    # xyz: float32 (N, 3) raw world coordinates of all active mapped LEDs",
        "    # t: continuous integrated phase time in seconds (speed already applied)",
        "    # ctx.masks_by_name[ctrl_name]: bool (N,) mask for a specific controller",
        "    # ctx.led_indices: int32 (N,) per-controller physical LED index",
        "    # ctx.global_ids: int32 (N,) scene global LED IDs",
        "    # ctx.state: persistent dict across frames for stateful/particle effects",
        "    # ctx.dt: delta time since previous frame",
        "    p = _normalize_bbox(xyz)  # isotropic [-1, 1] cube",
        '    scale = float(params.get("scale", 2.0))',
        '    hue_base = float(params.get("hue", 0.58))',
        '    beat, swell, air = params.get("_music", (0., 0., 0.))',
        '    echo = params.get("_music_tail", (0., 0., 0.))[0]',
        "    bend = beat + (echo - beat) * p[:, 0] ** 2 + swell * p[:, 0] + air * p[:, 2]",
        "    wave = 0.5 + 0.5 * np.sin(p[:, 1] * scale * np.pi - t * 2.4 - bend)",
        "    hue = (hue_base + 0.18 * p[:, 0] + 0.05 * t) % 1.0",
        "    sat = np.full(len(p), 0.85, dtype=np.float32)",
        "    val = (wave ** 1.6).astype(np.float32)",
        "    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val), params)",
        "```",
        "",
        "### Music and motion",
        "Studio already varies the animation clock with the rhythm. Map the optional",
        "beat, midrange swell and treble accents to the shapes in your mode. Each ranges",
        "from 0 to 1 at the default mix and can reach 1.5. Use _music_tail for follow-through.",
        "Use bounded offsets or widths. Multiplying elapsed time by a live level causes jumps.",
        "Keep the silent defaults and leave microphone and timing work to Studio.",
        "",
        "### Performance Tips",
        "- Keep `render()` vectorized with NumPy (< 2 ms for 4,000+ LEDs).",
        "- Use `_finalize_rgb(rgb_f32, params)` so the live venue gets temporal dithering automatically.",
        "- Share your finished mode by clicking **↓ .py** (code only) or **Export Pack** (`.ledmodes.zip` with groups/presets).",
        "",
    ])
    return "\n".join(lines)


def export_scene_bundle(
    store: ProjectStore,
    scene_name: str,
    *,
    include_rounds: bool = False,
) -> tuple[str, bytes]:
    """Export a scene into a compact, shareable .ledscene.zip archive."""
    proj = store.load(scene_name)
    if proj is None:
        raise FileNotFoundError(f"Scene '{scene_name}' not found")

    if include_rounds:
        export_proj = proj.model_copy(deep=True)
    else:
        export_proj = proj.model_copy(
            deep=True,
            update={"rounds": [], "locked": True},
        )

    effects_dir = store.project_path(proj.name).parent / "effects"
    effect_files: list[Path] = []
    if effects_dir.exists():
        for py_file in sorted(effects_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            try:
                validate_effect_filename(py_file.name)
            except ValueError:
                continue
            if py_file.stat().st_size <= MAX_MODE_PY_BYTES:
                effect_files.append(py_file)

    mapped_count = (
        sum(1 for l in export_proj.map_3d.leds if l.source != "unmapped")
        if export_proj.map_3d
        else 0
    )
    manifest = {
        "format": "ledmap-scene-v1",
        "name": export_proj.name,
        "exported_at": time.time(),
        "include_rounds": bool(include_rounds),
        "rounds_count": len(export_proj.rounds),
        "total_leds": len(export_proj.led_table),
        "mapped_count": mapped_count,
        "controllers_count": len(export_proj.controllers),
        "effects": [p.name for p in effect_files],
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("MODE_GUIDE.md", generate_mode_guide_md(export_proj, [p.name for p in effect_files]))
        zf.writestr("project.json", export_proj.model_dump_json(indent=2))
        for py_file in effect_files:
            zf.writestr(f"effects/{py_file.name}", py_file.read_text(encoding="utf-8"))

    filename = f"{_safe_name(export_proj.name)}.ledscene.zip"
    return filename, buf.getvalue()


def import_scene_bundle(
    store: ProjectStore,
    raw_bytes: bytes,
    *,
    target_name: str | None = None,
    filename: str = "",
) -> dict[str, Any]:
    """Import a .ledscene.zip (or raw project.json) into ProjectStore without clobbering existing scenes."""
    is_zip = raw_bytes[:4] == b"PK\x03\x04" or filename.lower().endswith(".zip")
    imported_effects: list[str] = []

    if is_zip:
        with _read_zip_safe(
            raw_bytes,
            max_compressed=MAX_SCENE_ZIP_BYTES,
            max_uncompressed=MAX_SCENE_UNCOMPRESSED_BYTES,
        ) as zf:
            names = set(zf.namelist())
            if "project.json" not in names:
                raise ValueError("Scene archive is missing project.json")
            proj_raw = zf.read("project.json").decode("utf-8")
            proj = ProjectData.model_validate_json(proj_raw)

            desired = (target_name or "").strip() or proj.name or Path(filename).stem.replace(".ledscene", "")
            final_name = _pick_unique_scene_name(store, desired)
            proj.name = final_name
            store.save(proj)

            effects_dir = store.project_path(final_name).parent / "effects"
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if info.filename.startswith("effects/") and info.filename.endswith(".py"):
                    sub_name = info.filename[len("effects/") :]
                    safe_fn = validate_effect_filename(sub_name)
                    if info.file_size > MAX_MODE_PY_BYTES:
                        raise ValueError(f"Effect file '{safe_fn}' exceeds 512 KiB limit")
                    effects_dir.mkdir(parents=True, exist_ok=True)
                    (effects_dir / safe_fn).write_bytes(zf.read(info.filename))
                    imported_effects.append(safe_fn)
    else:
        if len(raw_bytes) > MAX_SCENE_UNCOMPRESSED_BYTES:
            raise ValueError("project.json exceeds size limit")
        proj = ProjectData.model_validate_json(raw_bytes.decode("utf-8"))
        desired = (target_name or "").strip() or proj.name or Path(filename).stem
        final_name = _pick_unique_scene_name(store, desired)
        proj.name = final_name
        store.save(proj)

    mapped_count = (
        sum(1 for l in proj.map_3d.leds if l.source != "unmapped")
        if proj.map_3d
        else 0
    )
    return {
        "name": proj.name,
        "imported_effects": imported_effects,
        "mapped_count": mapped_count,
        "total_leds": len(proj.led_table),
        "has_rounds": len(proj.rounds) > 0,
    }


def export_modes_pack(
    store: ProjectStore,
    scene_name: str,
    custom_dir: Path | None = None,
    *,
    include_global: bool = False,
) -> tuple[str, bytes]:
    """Export a scene's custom .py modes + plane_presets + led_groups + effect_settings as .ledmodes.zip."""
    proj = store.load(scene_name)
    if proj is None:
        raise FileNotFoundError(f"Scene '{scene_name}' not found")

    scene_eff_dir = store.project_path(proj.name).parent / "effects"
    scene_files: list[Path] = []
    if scene_eff_dir.exists():
        for p in sorted(scene_eff_dir.glob("*.py")):
            if not p.name.startswith("_") and p.stat().st_size <= MAX_MODE_PY_BYTES:
                try:
                    validate_effect_filename(p.name)
                    scene_files.append(p)
                except ValueError:
                    pass

    global_files: list[Path] = []
    if include_global and custom_dir and custom_dir.exists():
        for p in sorted(custom_dir.glob("*.py")):
            if not p.name.startswith("_") and p.stat().st_size <= MAX_MODE_PY_BYTES:
                try:
                    validate_effect_filename(p.name)
                    global_files.append(p)
                except ValueError:
                    pass

    presets_payload = {
        "source_scene": proj.name,
        "plane_presets": [pp.model_dump() for pp in proj.plane_presets],
        "led_groups": [g.model_dump() for g in proj.led_groups],
        "effect_settings": proj.effect_settings.model_dump() if proj.effect_settings else None,
    }
    manifest = {
        "format": "ledmap-modes-v1",
        "source_scene": proj.name,
        "exported_at": time.time(),
        "scene_effects": [p.name for p in scene_files],
        "custom_effects": [p.name for p in global_files],
        "plane_presets_count": len(proj.plane_presets),
        "led_groups_count": len(proj.led_groups),
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("MODE_GUIDE.md", generate_mode_guide_md(proj, [p.name for p in scene_files]))
        zf.writestr("presets.json", json.dumps(presets_payload, indent=2))
        for p in scene_files:
            zf.writestr(f"scene_effects/{p.name}", p.read_text(encoding="utf-8"))
        for p in global_files:
            zf.writestr(f"custom_effects/{p.name}", p.read_text(encoding="utf-8"))

    return f"{_safe_name(proj.name)}.ledmodes.zip", buf.getvalue()


def import_mode_or_pack(
    store: ProjectStore,
    scene_name: str,
    custom_dir: Path,
    raw_bytes: bytes,
    *,
    filename: str = "",
    scope: str = "scene",
    merge_presets: bool = True,
) -> dict[str, Any]:
    """Import either a single .py shader or a .ledmodes.zip pack into the active scene."""
    proj = store.load(scene_name)
    if proj is None:
        raise FileNotFoundError(f"Scene '{scene_name}' not found")

    is_zip = raw_bytes[:4] == b"PK\x03\x04" or filename.lower().endswith(".zip")
    imported_effect_ids: list[str] = []
    merged_presets = 0
    merged_groups = 0

    scene_eff_dir = store.project_path(proj.name).parent / "effects"

    if not is_zip:
        if len(raw_bytes) > MAX_MODE_PY_BYTES:
            raise ValueError("Python effect file exceeds 512 KiB limit")
        safe_fn = validate_effect_filename(filename or "custom_mode.py")
        target_dir = custom_dir if scope == "custom" else scene_eff_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        code = raw_bytes.decode("utf-8")
        (target_dir / safe_fn).write_text(code, encoding="utf-8")
        prefix = "custom" if scope == "custom" else "scene"
        imported_effect_ids.append(f"{prefix}:{Path(safe_fn).stem}")
        return {
            "imported_effect_ids": imported_effect_ids,
            "merged_presets": 0,
            "merged_groups": 0,
            "project_modified": False,
        }

    project_modified = False
    with _read_zip_safe(
        raw_bytes,
        max_compressed=10 * 1024 * 1024,
        max_uncompressed=25 * 1024 * 1024,
    ) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if info.filename.startswith("scene_effects/") and info.filename.endswith(".py"):
                safe_fn = validate_effect_filename(info.filename[len("scene_effects/") :])
                if info.file_size > MAX_MODE_PY_BYTES:
                    raise ValueError(f"Effect '{safe_fn}' exceeds 512 KiB limit")
                scene_eff_dir.mkdir(parents=True, exist_ok=True)
                (scene_eff_dir / safe_fn).write_bytes(zf.read(info.filename))
                imported_effect_ids.append(f"scene:{Path(safe_fn).stem}")
            elif info.filename.startswith("custom_effects/") and info.filename.endswith(".py"):
                safe_fn = validate_effect_filename(info.filename[len("custom_effects/") :])
                if info.file_size > MAX_MODE_PY_BYTES:
                    raise ValueError(f"Effect '{safe_fn}' exceeds 512 KiB limit")
                custom_dir.mkdir(parents=True, exist_ok=True)
                (custom_dir / safe_fn).write_bytes(zf.read(info.filename))
                imported_effect_ids.append(f"custom:{Path(safe_fn).stem}")
            elif info.filename.startswith("effects/") and info.filename.endswith(".py"):
                # Also accept effects/*.py if someone drops a scene zip into mode import
                safe_fn = validate_effect_filename(info.filename[len("effects/") :])
                if info.file_size > MAX_MODE_PY_BYTES:
                    raise ValueError(f"Effect '{safe_fn}' exceeds 512 KiB limit")
                scene_eff_dir.mkdir(parents=True, exist_ok=True)
                (scene_eff_dir / safe_fn).write_bytes(zf.read(info.filename))
                imported_effect_ids.append(f"scene:{Path(safe_fn).stem}")

        if merge_presets and "presets.json" in zf.namelist():
            pdata = json.loads(zf.read("presets.json").decode("utf-8"))
            existing_pp = {pp.id: i for i, pp in enumerate(proj.plane_presets)}
            for raw_pp in pdata.get("plane_presets") or []:
                pp = PlanePreset.model_validate(raw_pp)
                if pp.id in existing_pp:
                    proj.plane_presets[existing_pp[pp.id]] = pp
                else:
                    existing_pp[pp.id] = len(proj.plane_presets)
                    proj.plane_presets.append(pp)
                merged_presets += 1
                project_modified = True

            existing_grp = {g.id: i for i, g in enumerate(proj.led_groups)}
            for raw_g in pdata.get("led_groups") or []:
                grp = LEDGroup.model_validate(raw_g)
                if grp.id in existing_grp:
                    proj.led_groups[existing_grp[grp.id]] = grp
                else:
                    existing_grp[grp.id] = len(proj.led_groups)
                    proj.led_groups.append(grp)
                merged_groups += 1
                project_modified = True

            if pdata.get("effect_settings") and not imported_effect_ids:
                # Validate cleanly without clobbering active playback unless desired
                SceneEffectSettings.model_validate(pdata["effect_settings"])

    if project_modified:
        store.save(proj)

    return {
        "imported_effect_ids": imported_effect_ids,
        "merged_presets": merged_presets,
        "merged_groups": merged_groups,
        "project_modified": project_modified,
    }


def scaffold_custom_effect(target_dir: Path, name: str, *, scope: str = "scene") -> tuple[str, Path, str]:
    """Create a starter custom 3D Python effect file with live sliders and EffectContext."""
    stem = sanitize_effect_stem(name)
    target_dir.mkdir(parents=True, exist_ok=True)
    candidate = stem
    idx = 2
    while (target_dir / f"{candidate}.py").exists():
        candidate = f"{stem}_{idx}"
        idx += 1
    filename = validate_effect_filename(f"{candidate}.py")
    pretty_name = name.strip() or candidate.replace("_", " ").title()
    code = f'''"""Custom 3D spatial LED effect — edits hot-reload live in Studio."""
from __future__ import annotations

import numpy as np

from ledmap.engine.effects import _finalize_rgb, _hsv_to_rgb_f32, _normalize_bbox

NAME = {pretty_name!r}
DESCRIPTION = "Custom 3D spatial wave shader (edit live in Studio or your IDE)."
DEFAULTS = {{
    "speed": 1.0,
    "scale": 2.2,
    "hue": 0.56,
    "saturation": 0.88,
}}


def render(xyz: np.ndarray, t: float, params: dict, ctx) -> np.ndarray:
    """Compute RGB [0..255] for every active mapped 3D LED.

    Args:
        xyz: float32 (N, 3) raw world coordinates.
        t: continuous integrated phase time (seconds).
        params: live slider values from DEFAULTS.
        ctx: EffectContext with ctx.masks_by_name, ctx.led_indices, ctx.global_ids, ctx.state, ctx.dt.
    """
    p = _normalize_bbox(xyz)
    scale = float(params.get("scale", 2.2))
    hue_base = float(params.get("hue", 0.56))
    sat_val = float(params.get("saturation", 0.88))

    # Smooth 3D diagonal wave with gentle vertical shimmer
    phase = (p[:, 1] * 1.2 + p[:, 0] * 0.65 + p[:, 2] * 0.45) * scale - t * 2.4
    # Let the centre lead the edges without resetting time.
    beat, swell, air = params.get("_music", (0., 0., 0.))
    echo = params.get("_music_tail", (0., 0., 0.))[0]
    phase -= beat + (echo - beat) * p[:, 0] ** 2 + swell * p[:, 0] + air * p[:, 2]
    val = (0.5 + 0.5 * np.sin(phase)) ** 1.7
    hue = (hue_base + 0.16 * p[:, 1] + 0.04 * t) % 1.0
    sat = np.full(len(p), np.clip(sat_val, 0.0, 1.0), dtype=np.float32)

    return _finalize_rgb(_hsv_to_rgb_f32(hue, sat, val.astype(np.float32)), params)
'''
    path = target_dir / filename
    path.write_text(code, encoding="utf-8")
    prefix = "custom" if scope == "custom" else "scene"
    return f"{prefix}:{candidate}", path, code
