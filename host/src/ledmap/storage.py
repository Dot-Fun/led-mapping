"""Project & studio settings persistence: saves/loads multi-round scenes and shared UI settings as JSON."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from ledmap.models import ProjectData, StudioSettings


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-")
    return clean or "default"


class ProjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._summaries: dict[tuple[Path, int, int, int], dict[str, object]] = {}

    def project_path(self, name: str) -> Path:
        return self.root / _safe_name(name) / "project.json"

    def settings_path(self) -> Path:
        return self.root / ".studio_settings.json"

    def load_studio_settings(self) -> StudioSettings:
        p = self.settings_path()
        if p.exists():
            try:
                data = json.loads(p.read_text())
                settings = StudioSettings.model_validate(data)
                # Pre-mixer saves used the entire slider for today's lower half.
                if "audio_strength" in data and "audio_pulse" not in data:
                    settings.audio_strength *= 0.5
                return settings
            except Exception:
                pass
        return StudioSettings()

    def save_studio_settings(self, settings: StudioSettings) -> Path:
        p = self.settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(settings.model_dump_json(indent=2))
        tmp.replace(p)
        return p

    def list_projects(self) -> list[dict[str, object]]:
        # Re-parsing all scan observations on every Studio poll stalls the render thread.
        current = {}
        for p in sorted(self.root.glob("*/project.json")):
            try:
                stat = p.stat()
                key = (p, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                if key in self._summaries:
                    current[key] = self._summaries[key]
                    continue
                raw = json.loads(p.read_text())
                m3d = raw.get("map_3d") or {}
                current[key] = {
                    "name": raw.get("name", p.parent.name),
                    "dir_name": p.parent.name,
                    "locked": bool(raw.get("locked", False)),
                    "rounds": len(raw.get("rounds", [])),
                    "total_leds": m3d.get("total_leds") or len(raw.get("led_table", [])),
                    "measured_count": m3d.get("measured_count", 0),
                    "interpolated_count": m3d.get("interpolated_count", 0),
                    "median_reproj_px": m3d.get("median_reproj_px", 0.0),
                    "created_at": raw.get("created_at", 0),
                }
            except Exception:
                continue
        self._summaries = current
        return [item.copy() for item in current.values()]

    def save(self, project: ProjectData) -> Path:
        path = self.project_path(project.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(project.model_dump_json(indent=2))
        tmp.replace(path)
        return path

    def load(self, name: str) -> ProjectData | None:
        path = self.project_path(name)
        if not path.exists():
            return None
        return ProjectData.model_validate_json(path.read_text())

    def get_or_create_default(self) -> ProjectData:
        existing = self.load("default")
        if existing:
            return existing
        proj = ProjectData(name="default", created_at=time.time())
        self.save(proj)
        return proj

    def load_last_active_or_default(self, settings: StudioSettings | None = None) -> ProjectData:
        st = settings or self.load_studio_settings()
        if st.active_project:
            existing = self.load(st.active_project)
            if existing is not None:
                return existing
        return self.get_or_create_default()

    def rename_project(self, old_name: str, new_name: str) -> ProjectData | None:
        old_safe = _safe_name(old_name)
        new_safe = _safe_name(new_name)
        old_dir = self.root / old_safe
        new_dir = self.root / new_safe
        if not (old_dir / "project.json").exists():
            return None
        if old_safe != new_safe and (new_dir / "project.json").exists():
            raise ValueError(f"Scene '{new_safe}' already exists")
        proj = self.load(old_safe)
        if proj is None:
            return None
        proj.name = new_safe
        if old_safe != new_safe:
            shutil.move(str(old_dir), str(new_dir))
        self.save(proj)
        return proj

    def duplicate_project(self, src_name: str, new_name: str) -> ProjectData | None:
        src_safe = _safe_name(src_name)
        new_safe = _safe_name(new_name)
        if not (self.root / src_safe / "project.json").exists():
            return None
        if (self.root / new_safe / "project.json").exists():
            raise ValueError(f"Scene '{new_safe}' already exists")
        src = self.load(src_safe)
        if src is None:
            return None
        copy_proj = src.model_copy(
            deep=True,
            update={"name": new_safe, "created_at": time.time(), "locked": False},
        )
        self.save(copy_proj)
        return copy_proj

    def delete_project(self, name: str) -> bool:
        safe = _safe_name(name)
        target_dir = self.root / safe
        if not (target_dir / "project.json").exists():
            return False
        shutil.rmtree(target_dir)
        return True
