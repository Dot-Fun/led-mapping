"""FastAPI backend for 3D Multi-Camera WLED Mapping & Spatial Effect Studio."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import socket
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
import numpy as np
import qrcode
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ledmap.api.tls import HttpsSidecar
from ledmap.api.webcam_page import render_webcam_html
from ledmap.bundles import (
    MAX_MODE_PY_BYTES,
    MAX_SCENE_ZIP_BYTES,
    export_modes_pack,
    export_scene_bundle,
    import_mode_or_pack,
    import_scene_bundle,
    scaffold_custom_effect,
    validate_effect_filename,
)
from ledmap.cameras.manager import (
    CameraFleetManager,
    configured_public_origin as _configured_public_origin,
)
from ledmap.engine.acoustic import AcousticField
from ledmap.engine.audio import AudioReactive
from ledmap.engine.group_show import capture_led_ids_in_shape
from ledmap.engine.runner import EffectEngine
from ledmap.mapping.calibration import calibrate_camera_from_frames, render_charuco_png
from ledmap.mapping.reconstruct import solve_anchored_patch_3d, solve_multi_round_3d
from ledmap.mapping.scanner import run_scan_round
from ledmap.models import (
    AcousticPoint,
    AcousticSettings,
    Microphone,
    GroupShape,
    LEDDescriptor,
    LEDGroup,
    PlaneCorridor,
    PlanePreset,
    ProjectData,
    ScanRound,
    SceneEffectSettings,
    StudioSettings,
    WLEDController,
    led_table_capacity,
    validate_project_integrity,
)
from ledmap.storage import ProjectStore
from ledmap.wled.announcer import WLEDAnnouncer
from ledmap.wled.ddp import DDPStreamer
from ledmap.wled.discovery import WLEDRegistry
from ledmap.wled.optimize import (
    _recompute_map3d_counts,
    analyze_controller_pin_lengths,
    apply_controller_pin_trim,
    build_wled_2d_ledmap,
    inspect_wled_controller,
    optimize_wled_controller,
    reboot_wled_controllers,
    remap_project_for_pin_trims,
    remove_controller_from_project,
    seconds_until_daily_reboot,
    sync_project_controllers_with_live,
    upload_wled_2d_ledmap,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
PROJECTS_DIR = REPO_ROOT / "projects"
CUSTOM_EFFECTS_DIR = REPO_ROOT / "host" / "effects_custom"
APK_PATH = REPO_ROOT / "android-cam" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
IPA_PATH = REPO_ROOT / "ios-cam" / "build" / "ledmap-cam.ipa"
STUDIO_ANDROID_APK_PATH = REPO_ROOT / "android-studio-client" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
STUDIO_IOS_IPA_PATH = REPO_ROOT / "ios-studio-client" / "build" / "ledmap-studio-client.ipa"


class AppState:
    def __init__(self) -> None:
        self.store = ProjectStore(PROJECTS_DIR)
        self.wled = WLEDRegistry()
        self.announcer = WLEDAnnouncer()
        self.ddp = DDPStreamer()
        self.fleet = CameraFleetManager(profiles_path=PROJECTS_DIR / "camera_profiles.json")
        self.engine = EffectEngine(self.ddp, custom_dir=CUSTOM_EFFECTS_DIR)
        self.studio_settings: StudioSettings = self.store.load_studio_settings()
        self.audio = AudioReactive(lambda: self.studio_settings, lambda: self.store.save_studio_settings(self.studio_settings))
        self.engine.audio_source = self.audio.sample
        self.acoustic = AcousticField()
        self.engine.acoustic_source = lambda: self.acoustic.snapshot
        if os.environ.get("LEDMAP_SIMULATION", "").strip().lower() in ("1", "true", "yes", "on"):
            self.studio_settings.simulation_mode = True
        self.project: ProjectData = self.store.load_last_active_or_default(self.studio_settings)
        self.studio_settings.active_project = self.project.name
        self.ws_clients: set[WebSocket] = set()
        self.scan_lock = asyncio.Lock()
        self.scan_task: asyncio.Task | None = None
        self.scanning = False
        self.scan_progress: dict[str, Any] | None = None
        self.busy: bool = False
        self.busy_task: str = ""
        self.busy_stage: str = ""
        self.busy_pct: int = 0
        self.busy_message: str = ""
        self.server_boot_id: str = uuid.uuid4().hex[:12]
        self.integrity_warnings: list[str] = []
        self.work_seq: int = 0
        self.completion_seq: int = 0
        self.last_completion_status: str = ""
        self.last_completion_message: str = ""
        self.project_rev: int = 1
        self._project_summary_cache_rev: int = -1
        self._project_summary_cache: dict[str, Any] | None = None
        self.idle_project_json: bytes | None = None
        self._proxy_client = httpx.AsyncClient(timeout=10.0)
        self.https_port = 8443
        self.https_sidecar: HttpsSidecar | None = None
        self._paint_hold_task: asyncio.Task | None = None
        self.paint_holding: bool = False
        self._effect_save_task: asyncio.Task[None] | None = None
        self._allow_locked_liveness_in_tests: bool = False
        self._has_wled_baseline: bool = bool(self.project.locked and self.studio_settings.last_online_wled_macs)
        self.wled.on_controller_online = self._on_wled_online
        self.wled.on_controller_offline = self._on_wled_offline
        self.wled.on_online_baseline_changed = self._on_wled_baseline_changed
        self.wled.default_selected_fn = self._default_wled_selected
        self.wled.forgotten = set(self.studio_settings.forgotten_wled)
        self.wled.seed_known_baseline(
            controllers=self.project.controllers,
            online_macs=self.studio_settings.last_online_wled_macs if self.project.locked else None,
            mark_seeded_offline=not self.project.locked,
        )
        self.restore_project_effect_settings()

    def _default_wled_selected(self, ctrl: WLEDController, is_new_event: bool) -> bool:
        if is_new_event or not self.project.controllers:
            return True
        cmac = (ctrl.mac or "").strip().lower().replace(":", "")
        for pc in self.project.controllers:
            if pc.id == ctrl.id:
                return True
            pmac = (pc.mac or "").strip().lower().replace(":", "")
            if cmac and pmac and cmac == pmac:
                return True
        return False

    def _on_wled_baseline_changed(self, online_macs: list[str]) -> None:
        self.sync_engine_scene()
        if not self.wled.is_armed:
            return
        if list(self.studio_settings.last_online_wled_macs) != online_macs:
            self.studio_settings.last_online_wled_macs = list(online_macs)
            try:
                self.store.save_studio_settings(self.studio_settings)
            except Exception:
                pass

    async def _on_wled_online(self, ctrl: WLEDController, is_new_event: bool) -> None:
        self.sync_engine_scene()
        if is_new_event and not self.project.locked:
            spoken = self.announcer.announce_controller(ctrl.name, ip=ctrl.ip)
            await self.broadcast(
                {
                    "type": "wled_discovered",
                    "controller": ctrl.model_dump(),
                    "spoken": spoken,
                }
            )
            await self.notify_state_changed("controllers")

    async def _on_wled_offline(self, ctrl: WLEDController) -> None:
        self.sync_engine_scene()
        if not self.project.locked:
            spoken = self.announcer.announce_controller_offline(ctrl.name, ip=ctrl.ip)
            await self.broadcast(
                {
                    "type": "wled_offline",
                    "controller": ctrl.model_dump(),
                    "spoken": spoken,
                }
            )
            await self.notify_state_changed("controllers")

    def is_simulation_mode(self) -> bool:
        return bool(
            getattr(self.studio_settings, "simulation_mode", False)
            or getattr(self, "simulation_mode", False)
        )

    def require_live_hardware(self, action: str = "perform hardware operations") -> None:
        if self.is_simulation_mode():
            raise HTTPException(
                status_code=409,
                detail=f"Unavailable in Simulation Mode — disable SIM mode to {action}.",
            )

    def _should_probe_locked_liveness(self) -> bool:
        if not self.project.locked or self.is_simulation_mode():
            return False
        if "PYTEST_CURRENT_TEST" in os.environ and not self._allow_locked_liveness_in_tests:
            return False
        return bool(self.project.controllers)

    async def _on_locked_liveness_change(self) -> None:
        self.sync_engine_scene()
        await self.notify_state_changed("controllers")

    async def probe_locked_controllers_once(self) -> bool:
        """Silently probe the locked scene's saved controllers once and re-sync if anything changed."""
        if not self.project.locked or self.is_simulation_mode() or not self.project.controllers:
            return False
        self.wled.seed_known_baseline(controllers=self.project.controllers)
        changed = await self.wled.probe_known_liveness_once(
            controller_ids=[c.id for c in self.project.controllers]
        )
        if changed:
            await self._on_locked_liveness_change()
        return changed

    def sync_wled_watcher(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Start WLED discovery/voice monitor when unlocked & live; stop completely in Simulation Mode;
        when locked & live, stop discovery/voice alerts and run silent known-controller liveness probes."""
        if self.is_simulation_mode():
            if self.wled.is_watching:
                self._has_wled_baseline = True
            self.wled.stop()
            self.wled.stop_locked_liveness()
            self.announcer.clear_queue()
            return
        if self.project.locked:
            if self.wled.is_watching:
                self._has_wled_baseline = True
            self.wled.stop()
            self.announcer.clear_queue()
            self.wled.seed_known_baseline(controllers=self.project.controllers)
            if self._should_probe_locked_liveness():
                try:
                    active_loop = loop or asyncio.get_running_loop()
                except RuntimeError:
                    return
                self.wled.start_locked_liveness(
                    active_loop,
                    controller_ids_fn=lambda: [c.id for c in self.project.controllers],
                    should_probe_fn=self._should_probe_locked_liveness,
                    on_change=self._on_locked_liveness_change,
                )
            return
        if not self.wled.is_watching:
            try:
                active_loop = loop or asyncio.get_running_loop()
            except RuntimeError:
                return
            self.wled.seed_known_baseline(controllers=self.project.controllers)
            self.wled.start(active_loop, armed_immediately=self._has_wled_baseline)
            self._has_wled_baseline = True

    def restore_project_effect_settings(self) -> None:
        es = self.project.effect_settings
        with self.engine._lock:
            self.engine.master_speed = es.master_speed if es else 1.0
            if es is None:
                return
            self.engine.effect_id = es.effect_id
            self.engine.fps = max(5.0, min(120.0, float(es.fps)))
            self.engine.brightness = max(0.05, min(1.0, float(es.brightness)))
            if es.params:
                self.engine.params = dict(es.params)
            self.engine.sync_fps = bool(es.sync_fps)
            self.engine.sync_latch = bool(es.sync_latch)
            self.engine.mode_fade = bool(es.mode_fade)

    def capture_project_effect_settings(self) -> SceneEffectSettings:
        st = self.engine.state_dict()
        es = SceneEffectSettings(
            effect_id=str(st["effect_id"]),
            fps=float(st["fps"]),
            brightness=float(st["brightness"]),
            master_speed=st["master_speed"],
            params=dict(st["params"]),
            sync_fps=bool(st["sync_fps"]),
            sync_latch=bool(st["sync_latch"]),
            mode_fade=bool(st["mode_fade"]),
            running=bool(st["running"]),
        )
        self.project.effect_settings = es
        return es

    def schedule_save_effect_settings(self, delay_s: float = 0.4) -> None:
        self.capture_project_effect_settings()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.store.save(self.project)
            return
        if self._effect_save_task is not None and not self._effect_save_task.done():
            self._effect_save_task.cancel()

        async def _delayed() -> None:
            try:
                await asyncio.sleep(delay_s)
                self.capture_project_effect_settings()
                self.store.save(self.project)
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        self._effect_save_task = loop.create_task(_delayed())

    def bump_project_rev(self) -> None:
        self.project_rev += 1
        self._project_summary_cache = None
        self.idle_project_json = None

    def get_project_ui_summary(self) -> dict[str, Any]:
        """Return a lean cached project payload for Studio UI polling.

        Omits led_table, raw per-pixel 2D detection lists, and unmapped LED rows (none of which
        the Studio UI renders), while preserving exact detection counts, solved 3D points, cameras,
        and component summaries. Full raw data remains available via /api/project?full=true.
        """
        if self._project_summary_cache is not None and self._project_summary_cache_rev == self.project_rev:
            return self._project_summary_cache
        p = self.project
        rounds_out = []
        for r in p.rounds:
            rounds_out.append(
                {
                    "round_id": r.round_id,
                    "label": r.label,
                    "mode": r.mode,
                    "created_at": r.created_at,
                    "duration_sec": r.duration_sec,
                    "enabled": r.enabled,
                    "views": [
                        {
                            "view_id": v.view_id,
                            "round_id": v.round_id,
                            "camera_id": v.camera_id,
                            "camera_name": v.camera_name,
                            "width": v.width,
                            "height": v.height,
                            "detection_count": len(v.detections),
                        }
                        for v in r.views
                    ],
                }
            )
        map_out = None
        if p.map_3d is not None:
            m = p.map_3d
            map_out = {
                "leds": [l.model_dump() for l in m.leds if l.source != "unmapped"],
                "cameras": [c.model_dump() for c in m.cameras],
                "components": [cs.model_dump() for cs in m.components],
                "total_leds": m.total_leds,
                "measured_count": m.measured_count,
                "interpolated_count": m.interpolated_count,
                "single_view_count": m.single_view_count,
                "unmapped_count": m.unmapped_count,
                "bridge_led_count": m.bridge_led_count,
                "median_reproj_px": m.median_reproj_px,
                "solve_time_sec": m.solve_time_sec,
                "scale_meters_per_unit": m.scale_meters_per_unit,
                "rotation_euler_deg": list(m.rotation_euler_deg),
            }
        summary = {
            "name": p.name,
            "created_at": p.created_at,
            "locked": bool(p.locked),
            "controllers": [c.model_dump() for c in p.controllers],
            "led_count": len(p.led_table),
            "rounds": rounds_out,
            "map_3d": map_out,
            "plane_presets": [pp.model_dump() for pp in p.plane_presets],
            "led_groups": [g.model_dump() for g in p.led_groups],
        }
        self._project_summary_cache = summary
        self._project_summary_cache_rev = self.project_rev
        return summary

    async def broadcast(self, msg: dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        text = json.dumps(msg)
        dead: list[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=0.08)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def broadcast_bytes(self, data: bytes) -> None:
        if not self.ws_clients:
            return
        dead: list[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await asyncio.wait_for(ws.send_bytes(data), timeout=0.04)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def broadcast_effect_state(self) -> None:
        await self.broadcast({"type": "effect_state", "state": self.engine.state_dict()})

    async def broadcast_ui_settings(self) -> None:
        await self.broadcast({"type": "ui_settings", "settings": self.studio_settings.model_dump()})

    async def emit_scan_progress(self, msg: dict[str, Any]) -> None:
        step = int(msg.get("step", 0))
        total = max(1, int(msg.get("total", 1)))
        stage = str(msg.get("stage", ""))
        # Map stages smoothly across 0..99% so multi-pass recovery + 3D solve never look stuck at 100%
        if stage == "starting":
            pct = 2
        elif stage == "preamble":
            pct = min(20, int(round((step / total) * 20)))
        elif stage == "coding":
            pct = min(65, 20 + int(round((step / total) * 45)))
        elif stage == "decoding":
            pct = 70
        elif stage == "diffused_recovery":
            pct = min(92, 70 + int(round((step / total) * 22)))
        elif stage == "solving":
            pct = 95
        else:
            pct = min(98, int(round((step / total) * 95)))
        payload = {
            **msg,
            "type": "scan_progress",
            "pct": pct,
            "scanning": True,
        }
        self.scan_progress = payload
        self.busy = True
        self.busy_task = self.busy_task or "scan"
        self.busy_stage = stage
        self.busy_pct = pct
        self.busy_message = str(msg.get("message", ""))
        await self.broadcast(payload)

    def begin_work(self, task: str, message: str, stage: str = "working", pct: int = 10) -> None:
        self.busy = True
        self.busy_task = task
        self.busy_stage = stage
        self.busy_pct = pct
        self.busy_message = message
        self.work_seq += 1

    def finish_work(self, status: str = "ok", message: str = "") -> None:
        self.busy = False
        self.busy_task = ""
        self.busy_stage = ""
        self.busy_pct = 0
        self.busy_message = ""
        self.completion_seq += 1
        self.last_completion_status = status
        self.last_completion_message = message

    def status_dict(self) -> dict[str, Any]:
        return {
            "busy": bool(self.busy or self.scanning),
            "scanning": bool(self.scanning),
            "task": self.busy_task or ("scan" if self.scanning else ""),
            "stage": self.busy_stage,
            "pct": self.busy_pct,
            "message": self.busy_message,
            "work_seq": self.work_seq,
            "completion_seq": self.completion_seq,
            "last_completion_status": self.last_completion_status,
            "last_completion_message": self.last_completion_message,
            "wled_watching": bool(self.wled.is_watching),
            "paint_holding": bool(self.paint_holding),
            "simulation_mode": self.is_simulation_mode(),
            "server_boot_id": self.server_boot_id,
            "integrity_warnings": list(self.integrity_warnings),
        }

    def require_not_busy(self) -> None:
        if self.busy or self.scanning:
            detail = self.busy_message or f"Studio is busy ({self.busy_task or 'working'})"
            raise HTTPException(status_code=409, detail=detail)

    def require_unlocked(self, action: str = "run scans or modify rounds") -> None:
        if self.project.locked:
            raise HTTPException(
                status_code=423,
                detail=f"Scene '{self.project.name}' is locked — unlock it in the Scene Picker to {action}.",
            )

    def backup_project_json(self) -> Path | None:
        proj_path = self.store.project_path(self.project.name)
        if proj_path.exists():
            backup_path = proj_path.with_name(f"project.backup-{int(time.time())}.json")
            backup_path.write_text(proj_path.read_text())
            return backup_path
        return None

    async def _set_paint_holding(self, holding: bool) -> None:
        if self.paint_holding != holding:
            self.paint_holding = holding
            await self.broadcast({"type": "paint_state", "holding": holding})

    async def stop_paint_hold(self) -> None:
        await self._cancel_paint_task()
        await self._set_paint_holding(False)

    async def _cancel_paint_task(self) -> None:
        task = self._paint_hold_task
        self._paint_hold_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def start_paint_hold(
        self,
        controllers: list,
        led_table: list,
        rgb: np.ndarray,
        interval_sec: float = 0.8,
    ) -> None:
        """Hold a static DDP frame indefinitely so WLED's ~2.5s DDP live timeout never reverts it."""
        # Cancel without clearing the flag, so a refresh does not flash the buttons off and on.
        await self._cancel_paint_task()
        ctrls_copy = list(controllers)
        table_copy = list(led_table)
        rgb_copy = rgb.copy()
        try:
            self.ddp.send_global_frame(ctrls_copy, table_copy, rgb_copy)
        except Exception:
            await self._set_paint_holding(False)
            raise

        async def _hold_loop() -> None:
            try:
                while self.paint_holding:
                    await asyncio.sleep(interval_sec)
                    if not self.paint_holding or self.scanning or self.engine.running:
                        await self._set_paint_holding(False)
                        break
                    try:
                        self.ddp.send_global_frame(ctrls_copy, table_copy, rgb_copy)
                    except Exception:
                        pass
            except asyncio.CancelledError:
                pass

        self._paint_hold_task = asyncio.create_task(_hold_loop())
        await self._set_paint_holding(True)

    async def notify_state_changed(self, reason: str = "update") -> None:
        await self.broadcast({"type": "state_changed", "reason": reason})

    def bridge_controller_ids(self) -> set[str]:
        proj_ids = {c.id for c in self.project.controllers}
        ids = {c.id for c in self.project.controllers if c.bridge_only}
        # Only fall back to live WLEDRegistry bridge_only for controllers not yet saved in the project
        ids |= {c.id for c in self.wled.controllers.values() if c.bridge_only and c.id not in proj_ids}
        return ids

    def controller_bus_lengths(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for c in self.project.controllers:
            if c.bus_lengths:
                out[c.id] = list(c.bus_lengths)
        for cid, c in self.wled.controllers.items():
            if c.bus_lengths:
                out[cid] = list(c.bus_lengths)
        return out

    def sync_engine_scene(self) -> None:
        sim_mode = self.is_simulation_mode()
        bridge_ids = self.bridge_controller_ids()
        live_by_id = self.wled.controllers
        all_ctrls = self.project.controllers or ([] if sim_mode else self.wled.list_controllers())
        fx_ctrls: list[WLEDController] = []
        for c in all_ctrls:
            if c.id in bridge_ids or not c.selected:
                continue
            if sim_mode:
                fx_ctrls.append(c.model_copy(update={"online": True}))
                continue
            live = live_by_id.get(c.id)
            if live is not None:
                c.ip = live.ip
                c.online = live.online
                if live.arch:
                    c.arch = live.arch
                if live.version:
                    c.version = live.version
                if live.max_pin_leds > 0:
                    c.max_pin_leds = live.max_pin_leds
                if live.bus_lengths:
                    c.bus_lengths = list(live.bus_lengths)
            fx_ctrls.append(c)
        # Keep the full led_table so global_id indices stay 1:1 aligned across EffectEngine,
        # DDPStreamer, and Viewport3D; DDPStreamer already skips controllers absent from fx_ctrls.
        fx_table = list(self.project.led_table)
        scene_effects_dir = self.store.project_path(self.project.name).parent / "effects"
        self.acoustic.configure(self.project, sim_mode)
        self.engine.set_scene(
            fx_ctrls,
            fx_table,
            self.project.map_3d,
            scene_name=self.project.name,
            scene_effects_dir=scene_effects_dir,
            groups=[g.model_dump() for g in self.project.led_groups],
            simulation_mode=sim_mode,
        )
        self.integrity_warnings = validate_project_integrity(
            self.project,
            active_controllers=fx_ctrls,
            engine_rgb_len=self.engine._rgb_capacity,
        )
        if self.integrity_warnings:
            import logging as _logging
            _logging.getLogger("ledmap.api").warning(
                "Project integrity warnings (%s): %s",
                self.project.name,
                "; ".join(self.integrity_warnings),
            )
        self.bump_project_rev()


state = AppState()


class _StudioMdnsAdvertiser:
    """Broadcasts `_ledmap._tcp.local.` over Wi-Fi/LAN Bonjour so nearby Macs & tools can discover Studio."""

    SERVICE_TYPE = "_ledmap._tcp.local."

    def __init__(self) -> None:
        self._azc: Any = None
        self._info: Any = None

    @staticmethod
    def _detect_lan_ipv4() -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.0.2.1", 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            pass
        return ""

    async def start(self, *, port: int, boot_id: str, project_name: str, https_port: int, https_active: bool) -> None:
        if "PYTEST_CURRENT_TEST" in os.environ:
            return
        try:
            from zeroconf import ServiceInfo
            from zeroconf.asyncio import AsyncZeroconf

            lan_ip = self._detect_lan_ipv4()
            if not lan_ip:
                return
            host_label = (socket.gethostname().split(".")[0] or "ledmap").strip()
            bind_host = os.environ.get("LEDMAP_BIND_HOST", "127.0.0.1").strip()
            https_bind = os.environ.get("LEDMAP_HTTPS_BIND_HOST", bind_host).strip()
            public_origin = _configured_public_origin() or ""
            lan_url = f"http://{lan_ip}:{port}" if bind_host not in ("127.0.0.1", "localhost", "::1") else ""
            if not lan_url and https_active and https_bind not in ("127.0.0.1", "localhost", "::1"):
                lan_url = f"https://{lan_ip}:{https_port}"
            primary_url = public_origin or lan_url
            if not primary_url:
                return
            props = {
                "url": primary_url,
                "lan_url": lan_url,
                "boot_id": boot_id,
                "project": project_name,
                "host": host_label,
            }
            adv_port = 443 if primary_url.startswith("https://") and f":{https_port}" not in primary_url else port
            service_label = host_label if port == 8780 else f"{host_label}-{port}"
            self._info = ServiceInfo(
                self.SERVICE_TYPE,
                f"{service_label}.{self.SERVICE_TYPE}",
                addresses=[socket.inet_aton(lan_ip)],
                port=adv_port,
                properties={k: v.encode("utf-8") for k, v in props.items() if v},
                server=f"{host_label}.local.",
            )
            self._azc = AsyncZeroconf()
            await self._azc.async_register_service(self._info, allow_name_change=True)
        except Exception:
            self._azc = None
            self._info = None

    async def stop(self) -> None:
        if self._azc is not None:
            try:
                if self._info is not None:
                    await self._azc.async_unregister_service(self._info)
                await self._azc.async_close()
            except Exception:
                pass
            finally:
                self._azc = None
                self._info = None


_studio_mdns = _StudioMdnsAdvertiser()


async def _daily_wled_reboot_loop() -> None:
    """Reboot the scene's in-use WLED controllers once a day (see ``reboot_wled_controllers``)."""
    while True:
        await asyncio.sleep(seconds_until_daily_reboot(datetime.now()))
        while state.busy or state.scanning:  # never interrupt a scan or a hardware job
            await asyncio.sleep(600.0)
        if not state.is_simulation_mode():
            ctrls = [c for c in state.project.controllers if c.selected and not c.bridge_only and c.online]
            await reboot_wled_controllers(ctrls, state._proxy_client)
        await asyncio.sleep(60.0)  # step past the hour so a clock correction cannot fire it twice


async def _acoustic_loop():
    while True:
        start = time.monotonic()
        field = state.acoustic
        if state.project.acoustic.enabled and field.project is state.project:
            try:
                field.tick(start, 0. if field.simulation else state.audio.state()["level"])
            except Exception:
                field.snapshot = None
                logging.exception("Acoustic processing failed")
                field.error = "Processing interrupted. Retrying…"
                await asyncio.sleep(1)
                field.error = ""
        await asyncio.sleep(max(.001, .04 - (time.monotonic() - start)))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    sim_env = os.environ.get("LEDMAP_SIMULATION", "").strip().lower() in ("1", "true", "yes", "on")
    import_path_raw = os.environ.get("LEDMAP_SIM_IMPORT_PATH", "").strip()
    if import_path_raw:
        imp_path = Path(import_path_raw).expanduser()
        if imp_path.is_file():
            try:
                res = import_scene_bundle(state.store, imp_path.read_bytes(), filename=imp_path.name)
                loaded = state.store.load(res["name"])
                if loaded is not None:
                    state.project = loaded
                    state.restore_project_effect_settings()
                    state.studio_settings.active_project = loaded.name
                    state.studio_settings.simulation_mode = True
                    state.store.save_studio_settings(state.studio_settings)
            except Exception:
                pass
    if state.studio_settings.audio_enabled:
        await state.audio.start()
    state.announcer.start(loop)
    state.sync_wled_watcher(loop)
    if not sim_env:
        await state.fleet.start()
        state.https_sidecar = HttpsSidecar(_app, tls_dir=PROJECTS_DIR / ".tls", port=state.https_port)
        await state.https_sidecar.start()
        if state.https_sidecar.active and state.https_sidecar.cert_sha256:
            if state.https_sidecar.bind_host not in ("127.0.0.1", "::1", "localhost"):
                state.fleet.set_lan_https_fallback(state.https_port, state.https_sidecar.cert_sha256)
        await _studio_mdns.start(
            port=int(os.environ.get("LEDMAP_PORT", "8780")),
            boot_id=state.server_boot_id,
            project_name=state.project.name,
            https_port=state.https_port,
            https_active=bool(state.https_sidecar and state.https_sidecar.active),
        )
    reboot_task = None
    if not sim_env and "PYTEST_CURRENT_TEST" not in os.environ:
        reboot_task = loop.create_task(_daily_wled_reboot_loop(), name="wled-daily-reboot")
    state.sync_engine_scene()
    if (
        "PYTEST_CURRENT_TEST" not in os.environ
        and state.project.map_3d is not None
        and (
            (state.project.effect_settings is not None and state.project.effect_settings.running)
            or sim_env
        )
    ):
        try:
            await state.engine.start(
                on_frame_bytes=state.broadcast_bytes,
                has_ws_clients=lambda: bool(state.ws_clients),
            )
        except Exception:
            pass
    acoustic_task = loop.create_task(_acoustic_loop(), name="acoustic-field")
    yield
    acoustic_task.cancel()
    await asyncio.gather(acoustic_task, return_exceptions=True)
    state.acoustic.signal.close()
    await state.audio.stop()
    if reboot_task is not None:
        reboot_task.cancel()
    await state.stop_paint_hold()
    if state._effect_save_task is not None and not state._effect_save_task.done():
        state._effect_save_task.cancel()
        try:
            state.capture_project_effect_settings()
            state.store.save(state.project)
        except Exception:
            pass
    await _studio_mdns.stop()
    if state.https_sidecar:
        await state.https_sidecar.stop()
    await state.engine.stop(blackout=False)
    await state.fleet.stop()
    await state.wled.aclose()
    await state.announcer.stop()
    state.ddp.close()
    await state._proxy_client.aclose()


app = FastAPI(title="3D WLED Mapping Studio", lifespan=lifespan)


def _same_origin(origin: str, host: str, expected_scheme: str | None = None) -> bool:
    host = host.strip()
    if not host:
        return False
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    if expected_scheme is not None:
        exp = expected_scheme.strip().lower()
        if exp not in {"http", "https"} or parsed.scheme != exp:
            return False
    return (
        bool(parsed.netloc)
        and not parsed.path
        and not parsed.query
        and not parsed.fragment
        and parsed.username is None
        and parsed.netloc.casefold() == host.casefold()
    )


@app.middleware("http")
async def reject_cross_origin_writes(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
        req_scheme = (
            request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
        ).split(",")[0].strip().lower()
        if not _same_origin(origin, request.headers.get("host", ""), expected_scheme=req_scheme):
            return Response(status_code=403, content="Cross-origin request rejected")
    response = await call_next(request)
    if request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# ── Request Bodies ──────────────────────────────────────────────────────────

class AddIpRequest(BaseModel):
    ip: str


class SelectRequest(BaseModel):
    selected: bool


class BridgeRequest(BaseModel):
    bridge_only: bool


class TrimPinsRequest(BaseModel):
    # Optional explicit map {controller_id: [bus0_len, bus1_len, ...]}; if omitted, auto-uses preview suggestions
    targets: dict[str, list[int]] | None = None


class EnableRequest(BaseModel):
    enabled: bool


class AddCameraRequest(BaseModel):
    base_url: str


class ProjectCreateRequest(BaseModel):
    name: str


class ProjectRenameRequest(BaseModel):
    new_name: str


class ProjectLockRequest(BaseModel):
    locked: bool


class ProjectDuplicateRequest(BaseModel):
    new_name: str


class ResetControllerRequest(BaseModel):
    controller_id: str


class AudioSyncRequest(BaseModel):
    uid: str
    trim_ms: int | None = Field(default=None, ge=-500, le=500)
    calibrate: bool = False


class StudioSettingsPatch(BaseModel):
    audio_enabled: bool | None = None
    audio_strength: float | None = Field(default=None, ge=0, le=1)
    audio_sensitivity: float | None = Field(default=None, ge=0, le=1)
    audio_pulse: float | None = Field(default=None, ge=0, le=2)
    audio_flow: float | None = Field(default=None, ge=0, le=2)
    audio_shimmer: float | None = Field(default=None, ge=0, le=2)
    color_mode: str | None = None
    show_cameras: bool | None = None
    show_pip: bool | None = None
    auto_pause_pip: bool | None = None
    scan_mode: str | None = None
    scan_brightness: int | None = None
    scan_settle_ms: int | None = None
    walk_interval_sec: int | None = None
    diffused_recovery: bool | None = None
    simulation_mode: bool | None = None


class ScanStartRequest(BaseModel):
    mode: str = "ternary_ecc"  # ternary_ecc | delta_ternary | sequential
    label: str = ""
    brightness: int = 140
    settle_ms: int = 110
    diffused_recovery: bool | None = None
    paint_after_scan: bool = False


class SolveRequest(BaseModel):
    interpolate_occluded: bool = True
    max_interp_gap: int = 8
    scale_meters_per_unit: float = 1.0
    rotation_euler_deg: list[float] = [0.0, 0.0, 0.0]


class EffectStartRequest(BaseModel):
    effect_id: str | None = None
    fps: float | None = None
    brightness: float | None = None
    master_speed: float | None = Field(default=None, ge=0.1, le=3.0)
    params: dict[str, Any] | None = None
    sync_fps: bool | None = None
    sync_latch: bool | None = None
    mode_fade: bool | None = None


class BlinkLedRequest(BaseModel):
    global_id: int
    duration_ms: int = 1200


class CalibrateRequest(BaseModel):
    num_frames: int = 8
    delay_ms: int = 900


class WebCamRegisterRequest(BaseModel):
    id: str
    name: str = "Browser Camera"
    model: str = "iPhone Safari"
    platform: str = "ios"
    width: int = 1280
    height: int = 720
    intrinsics: dict[str, Any] | None = None
    gravity_cam: list[float] | None = None


async def _read_limited_body(request: Request, limit: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            length = int(content_length)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length") from None
        if length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length")
        if length > limit:
            raise HTTPException(status_code=413, detail="JPEG body too large")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(status_code=413, detail="JPEG body too large")
        body.extend(chunk)
    return bytes(body)


# ── WLED Controllers ────────────────────────────────────────────────────────

@app.get("/api/controllers")
async def get_controllers():
    if state.is_simulation_mode():
        sim_ctrls = [c.model_copy(update={"online": True}).model_dump() for c in state.project.controllers]
        return {
            "controllers": sim_ctrls,
            "watching": False,
            "simulation_mode": True,
        }
    return {
        "controllers": [c.model_dump() for c in state.wled.list_controllers()],
        "watching": bool(state.wled.is_watching),
        "simulation_mode": False,
    }


@app.post("/api/controllers/refresh")
async def refresh_controllers():
    if state.is_simulation_mode():
        return await get_controllers()
    if not state.project.locked:
        await state.wled.poll_nodes_gossip_once()
    ctrls = await state.wled.refresh_all()
    state.sync_engine_scene()
    return {
        "controllers": [c.model_dump() for c in ctrls],
        "watching": bool(state.wled.is_watching),
        "simulation_mode": False,
    }


@app.post("/api/controllers/add")
async def add_controller(req: AddIpRequest):
    ctrl = await state.wled.probe_ip(req.ip.strip(), unforget=True)
    if not ctrl:
        raise HTTPException(status_code=404, detail=f"No WLED controller found at {req.ip}")
    return {"controller": ctrl.model_dump()}


@app.delete("/api/controllers/{controller_id}")
async def delete_controller(controller_id: str):
    """Delete a controller from Studio, online or not: out of the active scene (auto-backup) and
    out of the controller list. Discovery skips it until it is added again by IP.
    """
    state.require_not_busy()
    scene_ctrl = next((c for c in state.project.controllers if c.id == controller_id), None)
    live = state.wled.controllers.get(controller_id)
    if scene_ctrl is None and live is None:
        raise HTTPException(status_code=404, detail="Controller not found")
    name = (live or scene_ctrl).name
    removed_leds = 0
    if scene_ctrl is not None:
        state.require_unlocked("delete a controller that is in this scene")
        await state.stop_paint_hold()
        state.backup_project_json()
        removed_leds = int(remove_controller_from_project(state.project, controller_id)["removed_leds"])
        state.store.save(state.project)
        state.bump_project_rev()
    state.wled.forget(controller_id, mac=scene_ctrl.mac if scene_ctrl else "")
    state.studio_settings.forgotten_wled = sorted(state.wled.forgotten)
    state.store.save_studio_settings(state.studio_settings)
    state.sync_engine_scene()
    await state.notify_state_changed("controllers")
    scene_note = f" and from scene (-{removed_leds} LEDs)" if scene_ctrl is not None else ""
    return {"ok": True, "controller_id": controller_id, "name": name, "removed_leds": removed_leds,
            "summary_text": f"Deleted {name} from Studio{scene_note}."}


@app.post("/api/controllers/{controller_id}/select")
async def select_controller(controller_id: str, req: SelectRequest):
    c = state.wled.set_selected(controller_id, req.selected)
    if not c:
        raise HTTPException(status_code=404, detail="Controller not found")
    await state.notify_state_changed("controllers")
    return {"controller": c.model_dump()}


@app.post("/api/controllers/select-all")
async def select_all_controllers(req: SelectRequest):
    for c in state.wled.controllers.values():
        c.selected = req.selected
    await state.notify_state_changed("controllers")
    return {"controllers": [c.model_dump() for c in state.wled.list_controllers()]}


@app.post("/api/controllers/{controller_id}/bridge")
async def set_controller_bridge(controller_id: str, req: BridgeRequest):
    """Mark/unmark a WLED controller as a temporary movable light bridge (per-round tie points, excluded from fused map & FX)."""
    c = state.wled.set_bridge_only(controller_id, req.bridge_only)
    proj_ctrl = next((pc for pc in state.project.controllers if pc.id == controller_id), None)
    if not c and not proj_ctrl:
        raise HTTPException(status_code=404, detail="Controller not found")
    if proj_ctrl:
        proj_ctrl.bridge_only = req.bridge_only
        if req.bridge_only:
            proj_ctrl.selected = True
    if state.project.rounds and state.project.led_table:
        prev_scale = state.project.map_3d.scale_meters_per_unit if state.project.map_3d else 1.0
        prev_rot = state.project.map_3d.rotation_euler_deg if state.project.map_3d else [0.0, 0.0, 0.0]
        state.project.map_3d = await asyncio.to_thread(
            solve_multi_round_3d,
            state.project.rounds,
            state.project.led_table,
            True,
            8,
            prev_scale,
            prev_rot,
            state.bridge_controller_ids(),
            state.controller_bus_lengths(),
            state.project.valid_from_round,
        )
        state.store.save(state.project)
    state.sync_engine_scene()
    await state.notify_state_changed("controllers")
    return {"controller": (c or proj_ctrl).model_dump()}  # type: ignore[union-attr]


@app.post("/api/controllers/{controller_id}/identify")
async def identify_controller(controller_id: str):
    state.require_live_hardware("identify physical WLED controllers")
    state.require_not_busy()
    c = state.wled.controllers.get(controller_id)
    if not c:
        raise HTTPException(status_code=404, detail="Controller not found")
    await state.stop_paint_hold()
    await state.engine.stop(blackout=False)
    for col in ((255, 255, 255), (0, 220, 255), (255, 255, 255), (0, 0, 0)):
        state.ddp.fill_solid([c], *col)
        await asyncio.sleep(0.18)
    return {"ok": True}


@app.get("/api/controllers/diagnostics")
async def controllers_diagnostics():
    ctrls = state.wled.list_controllers()
    diags = await asyncio.gather(
        *(inspect_wled_controller(c, state._proxy_client) for c in ctrls)
    )
    changed = False
    for c, d in zip(ctrls, diags):
        reachable = bool(d.get("reachable", False))
        if c.online != reachable:
            c.online = reachable
            changed = True
        mp = int(d.get("max_pin_leds", 0) or 0)
        if mp > 0 and c.max_pin_leds != mp:
            c.max_pin_leds = mp
            changed = True
        bl = [int(x) for x in (d.get("bus_lengths") or []) if int(x) > 0]
        if bl and c.bus_lengths != bl:
            c.bus_lengths = bl
            changed = True
    if changed:
        state.sync_engine_scene()
    opt_count = sum(1 for d in diags if d.get("optimized"))
    need_count = sum(1 for d in diags if d.get("reachable") and not d.get("optimized"))
    return {
        "diagnostics": list(diags),
        "optimized_count": opt_count,
        "needs_tune_count": need_count,
    }


@app.get("/api/controllers/pin-trim-preview")
async def pin_trim_preview():
    """Analyze every project WLED controller's per-pin mapped LEDs vs configured hw.led.ins lengths."""
    ctrls = [c for c in state.project.controllers if c.selected and not c.bridge_only]
    if not ctrls:
        ctrls = [c for c in state.wled.list_controllers() if c.selected and not c.bridge_only]

    async def _probe_one(c: WLEDController) -> dict[str, Any]:
        live = state.wled.controllers.get(c.id)
        ip = live.ip if live else c.ip
        try:
            r = await state._proxy_client.get(f"http://{ip}/json/cfg", timeout=3.0)
            if r.status_code != 200:
                return {"controller_id": c.id, "name": c.name, "ip": ip, "reachable": False, "can_trim": False}
            rep = analyze_controller_pin_lengths(state.project, c, r.json())
            rep["reachable"] = True
            return rep
        except Exception as exc:
            return {
                "controller_id": c.id,
                "name": c.name,
                "ip": ip,
                "reachable": False,
                "can_trim": False,
                "error": str(exc),
            }

    reports = list(await asyncio.gather(*(_probe_one(c) for c in ctrls)))
    total_ghost = sum(int(r.get("ghost_leds", 0)) for r in reports if r.get("can_trim"))
    cur_pkts = sum(int(r.get("current_pkts", 0)) for r in reports if r.get("reachable"))
    new_pkts = sum(int(r.get("suggested_pkts", 0)) for r in reports if r.get("reachable"))
    return {
        "controllers": reports,
        "total_ghost_leds": total_ghost,
        "current_total_pkts": cur_pkts,
        "suggested_total_pkts": new_pkts,
    }


@app.post("/api/controllers/trim-pins")
async def trim_controller_pins(req: TrimPinsRequest):
    """Safely trim oversized WLED per-pin lengths, back up project.json, remap indices, and re-solve 3D map."""
    state.require_live_hardware("trim physical WLED pin lengths")
    state.require_not_busy()
    if not state.project.led_table:
        raise HTTPException(status_code=400, detail="No active project LED table to remap")

    async with state.scan_lock:
        state.begin_work("trim_pins", "Trimming WLED per-pin lengths & remapping project...", stage="trimming", pct=10)
        try:
            await state.stop_paint_hold()
            await state.engine.stop(blackout=False)

            ctrl_by_id = {c.id: c for c in state.project.controllers}
            targets: dict[str, list[int]] = {}
            if req.targets:
                for cid, lens in req.targets.items():
                    if cid not in ctrl_by_id:
                        raise HTTPException(status_code=404, detail=f"Controller {cid} not in active project")
                    targets[cid] = [int(x) for x in lens]
            else:
                preview = await pin_trim_preview()
                for rep in preview["controllers"]:
                    if rep.get("reachable") and rep.get("can_trim"):
                        targets[rep["controller_id"]] = [int(b["suggested_len"]) for b in rep["buses"]]

            if not targets:
                state.finish_work("ok", "No controllers needed pin trimming")
                return {"ok": True, "trimmed": [], "message": "No controllers needed pin trimming"}

            # 1. Backup project.json BEFORE touching any WLED or project state
            src_path = state.store.project_path(state.project.name)
            backup_path: Path | None = None
            if src_path.exists():
                backup_path = src_path.with_name(f"project.backup-{int(time.time())}.json")
                backup_path.write_text(src_path.read_text())

            # 2. Apply WLED /json/cfg pin trims and verify live leds.count on each hardware box
            applied_results: list[dict[str, Any]] = []
            trim_specs: dict[str, tuple[list[tuple[int, int]], list[int]]] = {}
            for idx, (cid, new_lens) in enumerate(targets.items(), start=1):
                c = ctrl_by_id[cid]
                live = state.wled.controllers.get(cid)
                target_ctrl = c.model_copy(update={"ip": live.ip}) if live else c
                state.busy_pct = 15 + int(40 * idx / max(1, len(targets)))
                state.busy_message = f"Trimming {target_ctrl.name} ({'+'.join(map(str, new_lens))})..."
                res = await apply_controller_pin_trim(target_ctrl, new_lens, state._proxy_client)
                applied_results.append(res)
                if not res.get("ok"):
                    raise RuntimeError(
                        f"{target_ctrl.name} reported leds.count={res.get('applied_count')} "
                        f"(expected {res.get('new_total')}); aborting project remap — backup at {backup_path}"
                    )
                trim_specs[cid] = (res["old_buses"], res["new_lengths"])

            # 3. Atomically remap project.led_table + all ScanRound detections + controller metadata
            state.busy_pct = 62
            state.busy_message = "Remapping project LED indices & scan rounds..."
            remap_stats = remap_project_for_pin_trims(state.project, trim_specs)

            # Sync WLEDRegistry live controller records immediately
            for cid, (_, new_lens) in trim_specs.items():
                live = state.wled.controllers.get(cid)
                if live:
                    live.led_count = sum(new_lens)
                    live.max_pin_leds = max(new_lens)
                    live.bus_lengths = list(new_lens)

            # 4. Preserve existing calibrated map_3d via in-place remap (only solve if no map_3d exists yet)
            if state.project.rounds and state.project.map_3d is None:
                state.busy_pct = 75
                state.busy_message = "Solving 3D map with trimmed pins..."
                state.project.map_3d = await asyncio.to_thread(
                    solve_multi_round_3d,
                    state.project.rounds,
                    state.project.led_table,
                    True,
                    8,
                    1.0,
                    [0.0, 0.0, 0.0],
                    state.bridge_controller_ids(),
                    state.controller_bus_lengths(),
                    state.project.valid_from_round,
                )

            state.store.save(state.project)
            state.sync_engine_scene()
            m = state.project.map_3d
            summary = (
                f"Trimmed {len(applied_results)} WLEDs (-{remap_stats['removed_ghost_leds']} ghost LEDs) · "
                f"{m.measured_count}+{m.interpolated_count}/{m.total_leds} mapped"
                if m
                else f"Trimmed {len(applied_results)} WLEDs (-{remap_stats['removed_ghost_leds']} ghost LEDs)"
            )
            state.finish_work("ok", summary)
            await state.notify_state_changed("controllers")
            return {
                "ok": True,
                "backup_path": str(backup_path) if backup_path else None,
                "trimmed": applied_results,
                "remap": remap_stats,
                "effect_state": state.engine.state_dict(),
                "summary_text": summary,
            }
        except HTTPException:
            if state.busy:
                state.finish_work("error", "Pin trim failed")
            raise
        except Exception as exc:
            state.finish_work("error", str(exc))
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/controllers/optimize-all")
async def optimize_all_controllers():
    state.require_live_hardware("optimize physical WLED controllers")
    ctrls = state.wled.list_controllers()
    diags = await asyncio.gather(
        *(inspect_wled_controller(c, state._proxy_client) for c in ctrls)
    )
    to_tune = [
        c for c, d in zip(ctrls, diags) if d.get("reachable") and not d.get("optimized")
    ]
    tuned = 0
    errors: list[str] = []
    for c in to_tune:
        try:
            await optimize_wled_controller(c, state._proxy_client)
            tuned += 1
        except Exception as exc:
            errors.append(f"{c.name}: {exc}")
    updated = await asyncio.gather(
        *(inspect_wled_controller(c, state._proxy_client) for c in ctrls)
    )
    return {
        "ok": len(errors) == 0,
        "tuned_count": tuned,
        "errors": errors,
        "diagnostics": list(updated),
        "optimized_count": sum(1 for d in updated if d.get("optimized")),
        "needs_tune_count": sum(1 for d in updated if d.get("reachable") and not d.get("optimized")),
    }


@app.post("/api/controllers/{controller_id}/optimize")
async def optimize_one_controller(controller_id: str):
    state.require_live_hardware("optimize physical WLED controllers")
    c = state.wled.controllers.get(controller_id)
    if not c:
        raise HTTPException(status_code=404, detail="Controller not found")
    try:
        return await optimize_wled_controller(c, state._proxy_client)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to optimize {c.name}: {exc}")


@app.get("/api/controllers/{controller_id}/ledmap2d.json")
async def download_controller_ledmap_2d(controller_id: str, max_dim: int = 40):
    try:
        return build_wled_2d_ledmap(state.project, controller_id, max_dim=max_dim)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/controllers/{controller_id}/upload-ledmap2d")
async def upload_controller_ledmap_2d(controller_id: str, max_dim: int = 40):
    c = state.wled.controllers.get(controller_id) or next(
        (pc for pc in state.project.controllers if pc.id == controller_id), None
    )
    if not c:
        raise HTTPException(status_code=404, detail="Controller not found")
    try:
        ledmap = build_wled_2d_ledmap(state.project, controller_id, max_dim=max_dim)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        return await upload_wled_2d_ledmap(c, ledmap, state._proxy_client)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to upload ledmap.json to {c.name}: {exc}")


# ── Unlimited Camera Fleet ──────────────────────────────────────────────────

@app.get("/api/cameras")
async def get_cameras():
    return {"cameras": [c.model_dump() for c in state.fleet.list_cameras()]}


@app.post("/api/cameras/refresh")
async def refresh_cameras():
    cams = await state.fleet.refresh_all()
    return {"cameras": [c.model_dump() for c in cams]}


@app.post("/api/cameras/add")
async def add_camera(req: AddCameraRequest):
    cam = await state.fleet.register_http_camera(req.base_url.strip(), transport="manual")
    if not cam:
        raise HTTPException(status_code=404, detail=f"No camera node reachable at {req.base_url}")
    return {"camera": cam.model_dump()}


@app.post("/api/cameras/{camera_id:path}/enable")
async def enable_camera(camera_id: str, req: EnableRequest):
    cam = state.fleet.set_enabled(camera_id, req.enabled)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {"camera": cam.model_dump()}


@app.post("/api/cameras/{camera_id:path}/config")
async def config_camera(camera_id: str, body: dict[str, Any]):
    try:
        res = await state.fleet.configure_camera(camera_id, body)
        return res
    except KeyError:
        raise HTTPException(status_code=404, detail="Camera not found")
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/cameras/lock-all")
async def lock_all_cameras():
    res = await state.fleet.lock_all_for_leds()
    return {"results": res}


@app.get("/api/cameras/{camera_id:path}/snapshot")
async def proxy_camera_snapshot(camera_id: str):
    cam = state.fleet.cameras.get(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if cam.transport == "browser":
        jpeg = state.fleet.get_webcam_latest_jpeg(camera_id, preview=True)
        if not jpeg:
            raise HTTPException(status_code=503, detail="No browser camera frame received yet")
        return Response(content=jpeg, media_type="image/jpeg")
    suffix = f"?device={cam.device_param}&fresh=0" if cam.device_param else "?fresh=0"
    try:
        r = await state._proxy_client.get(f"{cam.base_url}/capture{suffix}", timeout=2.0)
        if r.status_code != 200 or not r.content:
            raise HTTPException(status_code=502, detail="Camera returned empty frame")
        return Response(content=r.content, media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/cameras/{camera_id:path}/preview")
async def proxy_camera_preview(camera_id: str):
    cam = state.fleet.cameras.get(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if cam.transport == "browser":
        async def gen_browser():
            boundary = b"ledcamframe"
            while camera_id in state.fleet.cameras:
                jpeg = state.fleet.get_webcam_latest_jpeg(camera_id, preview=True)
                if jpeg:
                    yield (
                        b"--" + boundary + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.25)

        return StreamingResponse(gen_browser(), media_type="multipart/x-mixed-replace; boundary=ledcamframe")

    suffix = f"?device={cam.device_param}" if cam.device_param else ""
    url = f"{cam.base_url}/preview{suffix}"

    async def gen():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("GET", url) as resp:
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    yield chunk

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=ledcamframe")


# ── Zero-Install Browser / iPhone Safari Web Camera ─────────────────────────

@app.get("/cam", response_class=HTMLResponse)
async def webcam_page():
    return render_webcam_html()


AUDIO_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@app.get("/api/audio/{clip_name}")
async def get_audio_clip(clip_name: str):
    allowed = {"scan_started.mp3", "scan_complete.mp3"}
    if clip_name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown audio clip")
    path = AUDIO_ASSETS_DIR / clip_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio clip missing")
    return FileResponse(
        path=str(path),
        media_type="audio/mpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/status")
async def get_studio_status():
    return state.status_dict()


@app.post("/api/webcam/register")
async def register_webcam(req: WebCamRegisterRequest):
    node = state.fleet.register_webcam(
        camera_id=req.id,
        name=req.name,
        model=req.model,
        platform=req.platform,
        width=req.width,
        height=req.height,
        intrinsics=req.intrinsics,
        gravity_cam=req.gravity_cam,
    )
    await state.notify_state_changed("cameras")
    return {"ok": True, "camera": node.model_dump(), "status": state.status_dict()}


@app.post("/api/webcam/{camera_id:path}/pause")
async def pause_webcam(camera_id: str):
    state.require_not_busy()
    try:
        state.fleet.pause_webcam(camera_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Webcam not registered")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    await state.notify_state_changed("cameras")
    return {"ok": True}


@app.get("/api/webcam/{camera_id:path}/poll")
async def poll_webcam(camera_id: str):
    cmd = await state.fleet.poll_webcam_command(camera_id, timeout=15.0)
    if cmd is None:
        raise HTTPException(status_code=404, detail="Webcam not registered")
    if isinstance(cmd, dict):
        return {**cmd, "status": state.status_dict()}
    return cmd


@app.post("/api/webcam/{camera_id:path}/frame")
async def upload_webcam_frame(
    camera_id: str,
    request: Request,
    req_id: str = "",
    ts_ns: int = 0,
    w: int = 0,
    h: int = 0,
):
    body = await _read_limited_body(request, 20 * 1024 * 1024)
    if not body:
        raise HTTPException(status_code=400, detail="Empty JPEG body")
    ok = state.fleet.submit_webcam_frame(
        camera_id=camera_id,
        req_id=req_id,
        jpeg_bytes=body,
        timestamp_ns=ts_ns,
        width=w,
        height=h,
    )
    if not ok:
        raise HTTPException(status_code=400, detail="Unknown webcam or invalid JPEG")
    return {"ok": True}


@app.post("/api/webcam/{camera_id:path}/preview-frame")
async def upload_webcam_preview(
    camera_id: str,
    request: Request,
    w: int = 0,
    h: int = 0,
    gx: float | None = None,
    gy: float | None = None,
    gz: float | None = None,
):
    body = await _read_limited_body(request, 4 * 1024 * 1024)
    if not body:
        return {"ok": False}
    grav = [gx, gy, gz] if (gx is not None and gy is not None and gz is not None) else None
    ok = state.fleet.submit_webcam_preview(
        camera_id=camera_id,
        jpeg_bytes=body,
        width=w,
        height=h,
        gravity_cam=grav,
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Webcam not registered")
    return {"ok": True, "status": state.status_dict()}


@app.get("/api/calibration/charuco.png")
async def get_charuco_board():
    return Response(content=render_charuco_png(), media_type="image/png")


@app.post("/api/cameras/{camera_id:path}/calibrate")
async def calibrate_camera(camera_id: str, req: CalibrateRequest):
    state.require_not_busy()
    cam = state.fleet.cameras.get(camera_id)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    async with state.scan_lock:
        total_f = max(4, min(20, req.num_frames))
        state.begin_work("calibrate", f"Calibrating {cam.name}...", stage="calibrating", pct=5)
        try:
            frames = []
            for i in range(total_f):
                state.busy_pct = int(round(((i + 1) / total_f) * 85))
                state.busy_message = f"Move ChArUco board ({i + 1}/{total_f})"
                await state.broadcast(
                    {
                        "type": "cal_progress",
                        "camera_id": camera_id,
                        "step": i + 1,
                        "total": total_f,
                        "message": state.busy_message,
                    }
                )
                img, _ = await state.fleet.capture_single(cam)
                frames.append(img)
                await asyncio.sleep(req.delay_ms / 1000.0)
            state.busy_pct = 92
            state.busy_message = f"Solving intrinsics for {cam.name}..."
            try:
                intr, rms, usable = await asyncio.to_thread(calibrate_camera_from_frames, frames)
            except ValueError as e:
                state.finish_work("error", str(e))
                raise HTTPException(status_code=400, detail=str(e))
            state.fleet.save_calibrated_profile(camera_id, intr)
            msg = f"Calibrated {cam.name} ({round(rms, 2)}px RMS, {usable} frames)"
            state.finish_work("ok", msg)
            return {"intrinsics": intr.model_dump(), "rms_px": round(rms, 3), "usable_frames": usable, "summary_text": msg}
        except HTTPException:
            if state.busy:
                state.finish_work("error", "Calibration failed")
            raise
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


# ── Shared Studio UI Settings (Persisted + Live-Synced Across All Open UIs) ─

@app.get("/api/settings")
async def get_studio_settings():
    return {"settings": state.studio_settings.model_dump()}


@app.post("/api/settings")
async def update_studio_settings(req: StudioSettingsPatch):
    prev_sim = state.is_simulation_mode()
    data = state.studio_settings.model_dump()
    patch = req.model_dump(exclude_none=True)
    if "color_mode" in patch and patch["color_mode"] not in ("live", "coverage", "controller"):
        raise HTTPException(status_code=400, detail="Invalid color_mode")
    if "scan_mode" in patch and patch["scan_mode"] not in ("ternary_ecc", "patch_update", "delta_ternary", "sequential"):
        raise HTTPException(status_code=400, detail="Invalid scan_mode")
    if "scan_brightness" in patch:
        patch["scan_brightness"] = max(40, min(255, int(patch["scan_brightness"])))
    if "scan_settle_ms" in patch:
        patch["scan_settle_ms"] = max(50, min(500, int(patch["scan_settle_ms"])))
    if "walk_interval_sec" in patch:
        patch["walk_interval_sec"] = max(5, min(20, int(patch["walk_interval_sec"])))
    data.update(patch)
    state.studio_settings = StudioSettings(**data)
    state.store.save_studio_settings(state.studio_settings)
    if "audio_enabled" in patch:
        await state.audio.set_enabled(state.studio_settings.audio_enabled)
    if state.is_simulation_mode() != prev_sim:
        if state.is_simulation_mode():
            await state.stop_paint_hold()
        state.sync_wled_watcher()
        state.sync_engine_scene()
        await state.broadcast_effect_state()
        await state.notify_state_changed("simulation")
    await state.broadcast_ui_settings()
    return {"settings": state.studio_settings.model_dump()}


# ── Projects, Multi-Round Scans & 3D Solver ─────────────────────────────────

@app.get("/api/projects")
async def list_projects():
    return {"projects": state.store.list_projects(), "active": state.project.name}


@app.post("/api/projects")
async def create_project(req: ProjectCreateRequest):
    state.require_not_busy()
    await state.stop_paint_hold()
    await state.engine.stop(blackout=False)
    clean_name = req.name.strip() or f"scene-{int(time.time())}"
    proj = ProjectData(name=clean_name, created_at=time.time())
    state.store.save(proj)
    state.project = proj
    state.restore_project_effect_settings()
    # Fresh scene starts with all discovered online WLEDs selected and bridge flags cleared
    for ctrl in state.wled.controllers.values():
        ctrl.selected = bool(ctrl.online)
        ctrl.bridge_only = False
    state.studio_settings.active_project = proj.name
    state.store.save_studio_settings(state.studio_settings)
    state.sync_wled_watcher()
    state.sync_engine_scene()
    await state.notify_state_changed("project")
    await state.broadcast_ui_settings()
    await state.broadcast_effect_state()
    return {"project": proj.model_dump(), "active": proj.name}


@app.post("/api/projects/{name}/load")
async def load_project(name: str):
    state.require_not_busy()
    proj = state.store.load(name)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    await state.stop_paint_hold()
    await state.engine.stop(blackout=False)
    state.project = proj
    if proj.controllers:
        proj_by_id = {c.id: c for c in proj.controllers}
        for cid, ctrl in state.wled.controllers.items():
            ctrl.selected = cid in proj_by_id
            ctrl.bridge_only = proj_by_id[cid].bridge_only if cid in proj_by_id else False
    else:
        for ctrl in state.wled.controllers.values():
            ctrl.selected = bool(ctrl.online)
            ctrl.bridge_only = False
    state.restore_project_effect_settings()
    state.studio_settings.active_project = proj.name
    state.store.save_studio_settings(state.studio_settings)
    state.sync_wled_watcher()
    state.sync_engine_scene()
    await state.notify_state_changed("project")
    await state.broadcast_ui_settings()
    await state.broadcast_effect_state()
    return {"project": proj.model_dump(), "active": proj.name}


@app.post("/api/projects/{name}/rename")
async def rename_project(name: str, req: ProjectRenameRequest):
    state.require_not_busy()
    new_name = req.new_name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="New scene name cannot be empty")
    try:
        renamed = state.store.rename_project(name, new_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if not renamed:
        raise HTTPException(status_code=404, detail="Project not found")
    if state.project.name == name:
        state.project = renamed
        state.studio_settings.active_project = renamed.name
        state.store.save_studio_settings(state.studio_settings)
        state.bump_project_rev()
    await state.notify_state_changed("project")
    await state.broadcast_ui_settings()
    return {"project": renamed.model_dump(), "active": state.project.name}


@app.post("/api/projects/{name}/lock")
async def set_project_lock(name: str, req: ProjectLockRequest):
    state.require_not_busy()
    if state.project.name == name:
        state.project.locked = bool(req.locked)
        state.store.save(state.project)
        state.bump_project_rev()
        state.sync_wled_watcher()
        target = state.project
    else:
        proj = state.store.load(name)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        proj.locked = bool(req.locked)
        state.store.save(proj)
        target = proj
    await state.notify_state_changed("project")
    return {
        "ok": True,
        "name": target.name,
        "locked": target.locked,
        "wled_watching": bool(state.wled.is_watching),
    }


@app.post("/api/projects/{name}/duplicate")
async def duplicate_project_route(name: str, req: ProjectDuplicateRequest):
    state.require_not_busy()
    new_name = req.new_name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="New scene name cannot be empty")
    try:
        copied = state.store.duplicate_project(name, new_name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    if not copied:
        raise HTTPException(status_code=404, detail="Project not found")
    await state.notify_state_changed("project")
    return {"ok": True, "name": copied.name, "locked": copied.locked}


@app.get("/api/projects/{name}/export")
async def export_project_bundle_route(name: str, include_rounds: bool = False):
    try:
        filename, payload = export_scene_bundle(state.store, name, include_rounds=include_rounds)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/projects/import")
async def import_project_bundle_route(
    request: Request,
    filename: str = "",
    target_name: str = "",
    auto_sim: bool = True,
):
    state.require_not_busy()
    raw = await _read_limited_body(request, MAX_SCENE_ZIP_BYTES)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload body")
    try:
        res = import_scene_bundle(
            state.store,
            raw,
            target_name=target_name or None,
            filename=filename,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to import scene: {exc}")

    proj = state.store.load(res["name"])
    if proj is None:
        raise HTTPException(status_code=500, detail="Imported scene could not be loaded")

    await state.stop_paint_hold()
    await state.engine.stop(blackout=False)
    state.project = proj
    state.restore_project_effect_settings()
    state.studio_settings.active_project = proj.name
    # Auto-enable Simulation Mode when importing onto a machine with zero online WLEDs
    has_online_wled = any(c.online for c in state.wled.list_controllers())
    if auto_sim and not has_online_wled:
        state.studio_settings.simulation_mode = True
    state.store.save_studio_settings(state.studio_settings)
    state.sync_wled_watcher()
    state.sync_engine_scene()
    if state.is_simulation_mode() and state.project.map_3d is not None:
        await state.engine.start(
            on_frame_bytes=state.broadcast_bytes,
            has_ws_clients=lambda: bool(state.ws_clients),
        )
    await state.notify_state_changed("project")
    await state.broadcast_ui_settings()
    await state.broadcast_effect_state()
    return {
        "ok": True,
        **res,
        "active": proj.name,
        "simulation_mode": state.is_simulation_mode(),
    }


@app.get("/api/projects/{name}/export-modes")
async def export_project_modes_route(name: str, include_global: bool = False):
    try:
        filename, payload = export_modes_pack(
            state.store,
            name,
            custom_dir=CUSTOM_EFFECTS_DIR,
            include_global=include_global,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/controllers/sync-scene")
async def sync_controllers_to_scene():
    """Sync live WLED hardware lengths & newly selected boxes into the active scene (shrinking,
    growing, and appending automatically, with backup before any shrink).
    """
    state.require_live_hardware("sync live WLED hardware into the scene")
    state.require_not_busy()
    state.require_unlocked("sync controller lengths")
    await state.wled.poll_nodes_gossip_once()
    await state.wled.refresh_all()
    selected_ctrls = [c for c in state.wled.list_controllers() if c.selected and c.online]
    if not state.project.led_table:
        if not selected_ctrls:
            raise HTTPException(status_code=400, detail="No online WLED controllers selected")
        state.project.controllers = [c.model_copy(deep=True) for c in selected_ctrls]
        state.project.led_table = state.wled.build_led_table(selected_only=True)
        stats = {
            "changed": True,
            "shrunk": [],
            "grown": [],
            "added": [{"controller_id": c.id, "name": c.name, "led_count": c.led_count} for c in selected_ctrls],
            "dropped_leds": 0,
            "appended_leds": len(state.project.led_table),
        }
    else:
        # Pre-backup if any online controller shrank
        live_by_id = state.wled.controllers
        will_shrink = any(
            (live := live_by_id.get(pc.id)) is not None
            and live.online
            and 0 < live.led_count < (max((d.led_index for d in state.project.led_table if d.controller_id == pc.id), default=-1) + 1)
            for pc in state.project.controllers
        )
        if will_shrink:
            state.backup_project_json()
        stats = sync_project_controllers_with_live(state.project, live_by_id, selected_ctrls)

    if stats["changed"]:
        if state.project.patch_start_round == 0 and state.project.map_3d is not None:
            state.project.patch_start_round = len(state.project.rounds) + 1
        state.store.save(state.project)
        state.bump_project_rev()
        state.sync_engine_scene()
        await state.notify_state_changed("controllers")

    parts = []
    if stats["shrunk"]:
        parts.append(f"{len(stats['shrunk'])} shrunk (-{stats['dropped_leds']} LEDs)")
    if stats["grown"]:
        parts.append(f"{len(stats['grown'])} grown")
    if stats["added"]:
        parts.append(f"+{len(stats['added'])} new box(es)")
    summary = "Synced WLEDs: " + ", ".join(parts) if parts else "All WLED controller lengths already match this scene."
    return {"ok": True, **stats, "summary_text": summary}


@app.delete("/api/projects/controllers/{controller_id}")
async def remove_controller_from_scene(controller_id: str):
    """Remove a retired / taken-down WLED controller from the active scene cleanly (0 scans)."""
    state.require_not_busy()
    state.require_unlocked("remove controllers from this scene")
    if not any(c.id == controller_id for c in state.project.controllers):
        raise HTTPException(status_code=404, detail="Controller not in active scene")
    await state.stop_paint_hold()
    state.backup_project_json()
    res = remove_controller_from_project(state.project, controller_id)
    live = state.wled.controllers.get(controller_id)
    if live:
        live.selected = False
    state.store.save(state.project)
    state.bump_project_rev()
    state.sync_engine_scene()
    await state.notify_state_changed("controllers")
    summary = f"Removed {res['name']} (-{res['removed_leds']} LEDs) from scene."
    return {"ok": True, **res, "summary_text": summary}


@app.post("/api/map/reset-controller")
async def reset_controller_for_remap(req: ResetControllerRequest):
    """Mark one controller's LEDs as stale (valid_from_round = next round) and unmapped so
    Paint Unmapped highlights it in RED and the next Patch/Update scan cleanly re-maps it.
    """
    state.require_not_busy()
    state.require_unlocked("reset a controller for re-mapping")
    ctrl = next((c for c in state.project.controllers if c.id == req.controller_id), None)
    if ctrl is None:
        raise HTTPException(status_code=404, detail="Controller not in active scene")
    await state.stop_paint_hold()
    state.backup_project_json()
    next_round = len(state.project.rounds) + 1
    target_gids = {d.global_id for d in state.project.led_table if d.controller_id == req.controller_id}
    for g in target_gids:
        state.project.valid_from_round[g] = next_round
    if state.project.patch_start_round == 0:
        state.project.patch_start_round = next_round
    if state.project.map_3d is not None:
        for l in state.project.map_3d.leds:
            if l.global_id in target_gids:
                l.source = "unmapped"
                l.x = 0.0
                l.y = 0.0
                l.z = 0.0
                l.views_count = 0
                l.reproj_error_px = 0.0
                l.confidence = 0.0
                l.uncertainty = 0.0
        _recompute_map3d_counts(state.project.map_3d)
    state.store.save(state.project)
    state.bump_project_rev()
    state.sync_engine_scene()
    await state.notify_state_changed("map")
    summary = f"Marked {ctrl.name} ({len(target_gids)} LEDs) for re-mapping — run 1–2 Update/Patch scans."
    return {"ok": True, "controller_id": ctrl.id, "invalidated_count": len(target_gids), "summary_text": summary}


@app.delete("/api/projects/{name}")
async def delete_project(name: str):
    state.require_not_busy()
    existing = state.store.list_projects()
    if len(existing) <= 1:
        raise HTTPException(status_code=400, detail="Cannot delete the only remaining scene")
    target = state.project if state.project.name == name else state.store.load(name)
    if target is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if target.locked:
        raise HTTPException(
            status_code=423,
            detail=f"Scene '{target.name}' is locked — unlock it in the Scene Picker before deleting.",
        )
    was_active = state.project.name == name
    if was_active:
        await state.stop_paint_hold()
        await state.engine.stop(blackout=False)
    ok = state.store.delete_project(name)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    if was_active:
        remaining = state.store.list_projects()
        next_name = str(remaining[0]["name"]) if remaining else "default"
        state.project = state.store.load(next_name) or state.store.get_or_create_default()
        state.restore_project_effect_settings()
        state.studio_settings.active_project = state.project.name
        state.store.save_studio_settings(state.studio_settings)
        state.sync_wled_watcher()
        state.sync_engine_scene()
    await state.notify_state_changed("project")
    await state.broadcast_ui_settings()
    await state.broadcast_effect_state()
    return {"ok": True, "active": state.project.name}


@app.get("/api/project")
async def get_active_project(full: bool = False):
    idle = not full and not state.scanning and state.scan_progress is None
    if idle and state.idle_project_json is not None:
        return Response(state.idle_project_json, media_type="application/json")
    payload = {
        "project": state.project.model_dump() if full else state.get_project_ui_summary(),
        "project_rev": state.project_rev,
        "scanning": state.scanning,
        "scan_progress": state.scan_progress,
    }
    if not idle:
        return payload
    state.idle_project_json = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    return Response(state.idle_project_json, media_type="application/json")


@app.post("/api/scan/start")
async def start_scan_round(req: ScanStartRequest):
    # The scan runs as its own task so /api/scan/cancel can stop it without cancelling this request.
    job = asyncio.create_task(_scan_round_job(req))
    try:
        return await job
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():  # this request itself is being torn down
            raise
        raise HTTPException(status_code=409, detail="Scan cancelled")


@app.post("/api/scan/cancel")
async def cancel_scan():
    task = state.scan_task
    if task is None:
        raise HTTPException(status_code=409, detail="No scan is running")
    task.cancel()
    return {"ok": True, "summary_text": "Scan cancelled"}


async def _complete_scan(
    req: ScanStartRequest, rnd: ScanRound, summary_text: str, patch_info: dict | None = None
):
    state.store.save(state.project)
    state.sync_engine_scene()
    # The round is committed. Keep the busy guard through the handoff to Paint.
    state.scan_task = None
    state.scanning = False
    state.scan_progress = None
    if req.paint_after_scan:
        try:
            await _hold_coverage()
        except Exception:
            logging.exception("Could not start Paint after saving %s", rnd.round_id)
            summary_text += " · Round saved, but Paint could not start."
    result = {"summary_text": summary_text, "paint_holding": state.paint_holding}
    await state.broadcast({"type": "scan_complete", "round_id": rnd.round_id, **result})
    state.finish_work("ok", summary_text)
    if patch_info is not None:
        result["patch_info"] = patch_info
    return {"round": rnd.model_dump(), "map_3d": state.project.map_3d.model_dump(), **result}


async def _scan_round_job(req: ScanStartRequest):
    state.require_live_hardware("run camera/WLED scans")
    state.require_not_busy()
    state.require_unlocked("run new scans")

    async with state.scan_lock:
        state.scanning = True
        state.scan_task = asyncio.current_task()
        state.begin_work("scan", "Starting scan round...", stage="starting", pct=2)
        rnd = None
        try:
            round_num = len(state.project.rounds) + 1
            round_id = f"round_{round_num:03d}"
            await state.emit_scan_progress(
                {
                    "round_id": round_id,
                    "stage": "starting",
                    "step": 1,
                    "total": 100,
                    "message": f"Starting Round {round_num} — preparing cameras & LEDs...",
                }
            )
            await state.stop_paint_hold()
            await state.engine.stop(blackout=False)
            await state.broadcast_effect_state()

            # Automatically discover any newly joined peers & refresh live WLED hardware lengths
            # so splitting/shortening/adding boxes works automatically on scan without manual Sync Lengths!
            await state.wled.poll_nodes_gossip_once()
            await state.wled.refresh_all()

            # Automatically sync live WLED controllers (shrink vanished tails with backup, grow expanded
            # pins, and append newly selected boxes at max(global_id)+1 without renumbering existing LEDs!)
            selected_ctrls = [c for c in state.wled.list_controllers() if c.selected and c.online]
            if not state.project.led_table:
                if not selected_ctrls:
                    raise HTTPException(status_code=400, detail="No online WLED controllers selected")
                state.project.controllers = [c.model_copy(deep=True) for c in selected_ctrls]
                state.project.led_table = state.wled.build_led_table(selected_only=True)
            else:
                live_by_id = state.wled.controllers
                will_shrink = any(
                    (live := live_by_id.get(pc.id)) is not None
                    and live.online
                    and 0 < live.led_count < (max((d.led_index for d in state.project.led_table if d.controller_id == pc.id), default=-1) + 1)
                    for pc in state.project.controllers
                )
                if will_shrink:
                    state.backup_project_json()
                sync_project_controllers_with_live(state.project, live_by_id, selected_ctrls)

            scan_mode = req.mode
            if (
                scan_mode == "ternary_ecc"
                and state.studio_settings.scan_mode == "patch_update"
                and state.project.map_3d is not None
                and state.project.map_3d.measured_count >= 20
            ):
                scan_mode = "patch_update"

            active_ids: list[int] | None = None
            if scan_mode == "delta_ternary" and state.project.map_3d:
                measured_ids = [l.global_id for l in state.project.map_3d.leds if l.source == "measured"]
                measured_set = set(measured_ids)
                # Scan led_table (not just map_3d.leds) so newly added & newly grown boxes are ALWAYS flashed!
                unmapped = [d.global_id for d in state.project.led_table if d.global_id not in measured_set]
                # Keep ~15% evenly spaced anchor LEDs for PnP lock-on + all unmapped LEDs
                stride = max(1, len(measured_ids) // max(24, len(measured_ids) // 7))
                anchors = measured_ids[::stride]
                active_ids = sorted(set(anchors + unmapped))
                if not active_ids:
                    active_ids = None

            # Auto-lock manual/low exposure on enabled cameras before scanning so phones never
            # blow out R/G/B LEDs to clipped white after a reconnect or Studio restart!
            try:
                await state.fleet.lock_all_for_leds()
            except Exception:
                pass

            use_diffused = (
                bool(req.diffused_recovery)
                if req.diffused_recovery is not None
                else bool(state.studio_settings.diffused_recovery)
            )

            rnd = await run_scan_round(
                round_id=round_id,
                label=req.label or f"Round {round_num}",
                mode=scan_mode,
                controllers=state.project.controllers,
                led_table=state.project.led_table,
                fleet=state.fleet,
                ddp=state.ddp,
                active_global_ids=active_ids,
                brightness=req.brightness,
                settle_ms=req.settle_ms,
                diffused_recovery=use_diffused,
                on_progress=state.emit_scan_progress,
            )
            state.project.rounds.append(rnd)

            want_patch = (
                scan_mode in ("patch_update", "delta_ternary")
                and state.project.map_3d is not None
                and state.project.map_3d.measured_count >= 20
            )
            patch_res = None
            if want_patch:
                if state.project.patch_start_round <= 0 or state.project.patch_start_round > round_num:
                    state.project.patch_start_round = round_num
                patch_rounds = [
                    (idx, r)
                    for idx, r in enumerate(state.project.rounds, start=1)
                    if idx >= state.project.patch_start_round and r.enabled
                ]
                await state.emit_scan_progress(
                    {
                        "round_id": round_id,
                        "stage": "solving",
                        "step": 95,
                        "total": 100,
                        "message": f"Fast Patch Solve across {len(patch_rounds)} recent round(s) (untouched lights frozen)...",
                    }
                )
                has_prior_gravity = any(
                    bool(v.gravity_cam) for r in state.project.rounds[: max(0, state.project.patch_start_round - 1)] for v in r.views
                )
                patch_res = await asyncio.to_thread(
                    solve_anchored_patch_3d,
                    state.project.map_3d,
                    patch_rounds,
                    state.project.led_table,
                    state.project.valid_from_round,
                    state.bridge_controller_ids(),
                    state.controller_bus_lengths(),
                    True,
                    8,
                    has_prior_gravity,
                )

            if patch_res is not None:
                patched_map, patch_info = patch_res
                state.project.map_3d = patched_map
                for g_m, r_m in patch_info.get("valid_from_round_updates", {}).items():
                    state.project.valid_from_round[int(g_m)] = int(r_m)
                m = state.project.map_3d
                moved_n = int(patch_info.get("moved", 0))
                new_n = int(patch_info.get("newly_mapped", 0))
                moved_str = f" · {moved_n} moved" if moved_n else ""
                summary_text = (
                    f"Patch R{round_num} ({rnd.duration_sec}s): +{new_n} new{moved_str} · "
                    f"{m.measured_count}+{m.interpolated_count}/{m.total_leds} LEDs · {m.median_reproj_px}px ({m.solve_time_sec}s)"
                )
                return await _complete_scan(req, rnd, summary_text, patch_info)

            await state.emit_scan_progress(
                {
                    "round_id": round_id,
                    "stage": "solving",
                    "step": 95,
                    "total": 100,
                    "message": f"Solving 3D geometry & Bundle Adjustment across {len(state.project.rounds)} rounds...",
                }
            )

            # Full global 3D solve across all rounds (or automatic fallback when patch couldn't anchor >=2 views)
            prev_scale = state.project.map_3d.scale_meters_per_unit if state.project.map_3d else 1.0
            prev_rot = state.project.map_3d.rotation_euler_deg if state.project.map_3d else [0.0, 0.0, 0.0]
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                prev_scale,
                prev_rot,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            m = state.project.map_3d
            summary_text = (
                f"R{round_num} ({rnd.duration_sec}s): {m.measured_count}+{m.interpolated_count}/{m.total_leds} LEDs · "
                f"{m.median_reproj_px}px · {len(m.components)} zone(s)"
            )
            return await _complete_scan(req, rnd, summary_text)
        except HTTPException as he:
            state.scanning = False
            state.scan_progress = None
            state.finish_work("error", str(he.detail))
            await state.broadcast({"type": "scan_failed", "message": str(he.detail)})
            raise
        except asyncio.CancelledError:
            # Cancelled mid-solve: this job's round is already appended, so take it back out.
            # Match by identity, because round ids repeat after a round is deleted.
            if state.scanning and rnd is not None and state.project.rounds and state.project.rounds[-1] is rnd:
                state.project.rounds.pop()
            state.scanning = False
            state.scan_progress = None
            state.finish_work("error", "Scan cancelled")
            await state.broadcast({"type": "scan_failed", "message": "Scan cancelled"})
            raise
        except Exception as e:
            state.scanning = False
            state.scan_progress = None
            state.finish_work("error", str(e))
            await state.broadcast({"type": "scan_failed", "message": str(e)})
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            state.scan_task = None
            state.scanning = False
            state.scan_progress = None
            if state.busy:
                state.finish_work("error", "Scan interrupted")


@app.post("/api/rounds/{round_id}/toggle")
async def toggle_round(round_id: str, req: EnableRequest):
    state.require_not_busy()
    state.require_unlocked("modify rounds")
    for r in state.project.rounds:
        if r.round_id == round_id:
            r.enabled = req.enabled
            state.store.save(state.project)
            state.bump_project_rev()
            await state.notify_state_changed("rounds")
            return {"round": r.model_dump()}
    raise HTTPException(status_code=404, detail="Round not found")


@app.post("/api/rounds/undo-last")
async def undo_last_round():
    state.require_not_busy()
    state.require_unlocked("undo rounds")
    if not state.project.rounds:
        raise HTTPException(status_code=400, detail="No rounds to undo")
    async with state.scan_lock:
        removed = state.project.rounds.pop()
        state.begin_work("undo", f"Undoing {removed.label} & re-solving 3D map...", stage="solving", pct=50)
        try:
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                1.0,
                None,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            state.store.save(state.project)
            state.sync_engine_scene()
            m = state.project.map_3d
            summary_text = f"Undid {removed.label} · {m.measured_count}+{m.interpolated_count}/{m.total_leds} mapped"
            state.finish_work("ok", summary_text)
            await state.notify_state_changed("rounds")
            return {
                "removed_round_id": removed.round_id,
                "summary_text": summary_text,
                "map_3d": m.model_dump(),
            }
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/effects/toggle")
async def toggle_effect():
    state.require_not_busy()
    await state.stop_paint_hold()
    if state.engine.running:
        await state.engine.stop(blackout=False)
        state.schedule_save_effect_settings()
        await state.broadcast_effect_state()
        return {"running": False, "summary_text": "3D DDP stopped"}
    state.sync_engine_scene()
    await state.engine.start(
        on_frame_bytes=state.broadcast_bytes,
        has_ws_clients=lambda: bool(state.ws_clients),
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    st = state.engine.state_dict()
    return {"running": True, "summary_text": f"Playing {state.engine.effect_id} @ {int(st['effective_fps'])} FPS"}


@app.delete("/api/rounds/{round_id}/views/{camera_id:path}")
async def delete_round_view(round_id: str, camera_id: str):
    """Delete a single camera shot (ViewObservations) from a round and re-solve the 3D map."""
    state.require_not_busy()
    state.require_unlocked("delete camera views")
    target_round = next((r for r in state.project.rounds if r.round_id == round_id), None)
    if target_round is None:
        raise HTTPException(status_code=404, detail="Round not found")
    before = len(target_round.views)
    if not any(v.camera_id == camera_id or v.view_id == camera_id for v in target_round.views):
        raise HTTPException(status_code=404, detail="Camera view not found in round")
    async with state.scan_lock:
        target_round.views = [
            v for v in target_round.views if v.camera_id != camera_id and v.view_id != camera_id
        ]
        if len(target_round.views) == before:
            raise HTTPException(status_code=404, detail="Camera view not found in round")
        if not target_round.views:
            state.project.rounds = [r for r in state.project.rounds if r.round_id != round_id]
        state.begin_work("delete_view", f"Removing {camera_id} from {round_id} & re-solving 3D map...", stage="solving", pct=50)
        try:
            prev_scale = state.project.map_3d.scale_meters_per_unit if state.project.map_3d else 1.0
            prev_rot = state.project.map_3d.rotation_euler_deg if state.project.map_3d else [0.0, 0.0, 0.0]
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                prev_scale,
                prev_rot,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            state.store.save(state.project)
            state.sync_engine_scene()
            m = state.project.map_3d
            summary_text = f"Removed {camera_id} from {round_id} · {m.measured_count}+{m.interpolated_count}/{m.total_leds} LEDs · {m.median_reproj_px}px"
            state.finish_work("ok", summary_text)
            await state.notify_state_changed("rounds")
            return {"removed_view_id": f"{round_id}:{camera_id}", "summary_text": summary_text, "map_3d": m.model_dump()}
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/rounds/{round_id}")
async def delete_round(round_id: str):
    state.require_not_busy()
    state.require_unlocked("delete rounds")
    before = len(state.project.rounds)
    if not any(r.round_id == round_id for r in state.project.rounds):
        raise HTTPException(status_code=404, detail="Round not found")
    async with state.scan_lock:
        removed_round = next((r for r in state.project.rounds if r.round_id == round_id), None)
        state.project.rounds = [r for r in state.project.rounds if r.round_id != round_id]
        if len(state.project.rounds) == before:
            raise HTTPException(status_code=404, detail="Round not found")
        # Never run a destructive full global re-solve when deleting a patch_update / delta_ternary
        # round on an already-calibrated map — keep the existing map_3d intact so zones never split!
        is_patch_round = removed_round is not None and removed_round.mode in ("patch_update", "delta_ternary")
        if is_patch_round and state.project.map_3d is not None:
            state.store.save(state.project)
            state.bump_project_rev()
            state.sync_engine_scene()
            m = state.project.map_3d
            state.finish_work("ok", f"Deleted patch round {round_id} (kept calibrated 3D map intact)")
            await state.notify_state_changed("rounds")
            return {"map_3d": m.model_dump()}

        state.begin_work("delete_round", f"Deleting {round_id} & re-solving 3D map...", stage="solving", pct=50)
        try:
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                1.0,
                None,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            state.store.save(state.project)
            state.sync_engine_scene()
            m = state.project.map_3d
            state.finish_work("ok", f"Deleted {round_id} · {m.measured_count}+{m.interpolated_count}/{m.total_leds} mapped")
            await state.notify_state_changed("rounds")
            return {"map_3d": m.model_dump()}
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/map/solve")
async def solve_map(req: SolveRequest):
    state.require_not_busy()
    if not state.project.led_table:
        raise HTTPException(status_code=400, detail="No LEDs in active project yet")
    async with state.scan_lock:
        state.begin_work("solve", f"Solving 3D map across {len(state.project.rounds)} rounds...", stage="solving", pct=50)
        try:
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                req.interpolate_occluded,
                req.max_interp_gap,
                req.scale_meters_per_unit,
                req.rotation_euler_deg,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            state.store.save(state.project)
            state.sync_engine_scene()
            m = state.project.map_3d
            summary_text = f"Solved: {m.measured_count}+{m.interpolated_count}/{m.total_leds} LEDs · {m.median_reproj_px}px"
            state.finish_work("ok", summary_text)
            await state.notify_state_changed("map")
            return {"map_3d": m.model_dump(), "summary_text": summary_text}
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/map/auto-level")
async def auto_level_map():
    """Auto-level the 3D scene so the dominant planar surface stands plumb vertical and faces +Z."""
    state.require_not_busy()
    if not state.project.map_3d:
        raise HTTPException(status_code=400, detail="No solved 3D map yet")
    import math
    async with state.scan_lock:
        state.begin_work("auto_level", "Auto-leveling 3D map...", stage="solving", pct=40)
        try:
            # Re-solve with [0,0,0] first so angles are measured from canonical base frame
            base_map = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                state.project.map_3d.scale_meters_per_unit,
                [0.0, 0.0, 0.0],
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            pts = np.array(
                [[l.x, l.y, l.z] for l in base_map.leds if l.source == "measured" and l.component_id == 0],
                dtype=np.float64,
            )
            if len(pts) < 10:
                state.finish_work("error", "Need at least 10 measured LEDs to auto-level")
                raise HTTPException(status_code=400, detail="Need at least 10 measured LEDs to auto-level")

            # Fit dominant plane using RANSAC (so a dominant vertical wall like a wall tree wins cleanly
            # even when perpendicular stairs or branches are also present!)
            rng = np.random.default_rng(42)
            best_inliers = np.zeros(len(pts), dtype=bool)
            span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1e-4)
            dist_thresh = 0.04 * span
            for _ in range(250):
                idx = rng.choice(len(pts), size=3, replace=False)
                v1 = pts[idx[1]] - pts[idx[0]]
                v2 = pts[idx[2]] - pts[idx[0]]
                n = np.cross(v1, v2)
                nn = float(np.linalg.norm(n))
                if nn < 1e-6:
                    continue
                n /= nn
                # Only consider mostly-vertical planes (|ny| < 0.5)
                if abs(n[1]) > 0.5:
                    continue
                d = np.abs((pts - pts[idx[0]]) @ n)
                inl = d < dist_thresh
                if int(np.sum(inl)) > int(np.sum(best_inliers)):
                    best_inliers = inl

            sub = pts[best_inliers] if int(np.sum(best_inliers)) >= 10 else pts
            _, _, Vt = np.linalg.svd(sub - sub.mean(axis=0))
            normal = Vt[-1]
            if normal[2] < 0:
                normal = -normal
            # Exact solution for Ry(yaw) @ Rx(pitch) @ normal == [0, 0, 1]:
            # Step 1: Rx(pitch) zeroes y -> pitch = atan2(ny, nz), leaving [nx, 0, hypot(ny, nz)]
            # Step 2: Ry(yaw) zeroes x (preserving y=0) -> yaw = -atan2(nx, hypot(ny, nz))
            pitch_deg = math.degrees(math.atan2(normal[1], normal[2]))
            z_after_rx = math.hypot(normal[1], normal[2])
            yaw_deg = -math.degrees(math.atan2(normal[0], z_after_rx))
            rot_deg = [round(pitch_deg, 2), round(yaw_deg, 2), 0.0]

            state.busy_pct = 75
            state.project.map_3d = await asyncio.to_thread(
                solve_multi_round_3d,
                state.project.rounds,
                state.project.led_table,
                True,
                8,
                state.project.map_3d.scale_meters_per_unit,
                rot_deg,
                state.bridge_controller_ids(),
                state.controller_bus_lengths(),
                state.project.valid_from_round,
            )
            state.project.patch_start_round = 0
            state.store.save(state.project)
            state.sync_engine_scene()
            state.finish_work("ok", f"Auto-leveled ({rot_deg[0]}°, {rot_deg[1]}°)")
            await state.notify_state_changed("map")
            return {"rotation_euler_deg": rot_deg, "map_3d": state.project.map_3d.model_dump()}
        except HTTPException:
            if state.busy:
                state.finish_work("error", "Auto-level failed")
            raise
        except Exception as e:
            state.finish_work("error", str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/map/paint-coverage")
async def paint_coverage():
    state.require_not_busy()
    return await _hold_coverage()


async def _hold_coverage():
    """Paint physical LEDs by 3D coverage status and hold via DDP keepalive:
    - BLACK (0,0,0): measured LEDs + temporary bridges (OFF)
    - BLUE (0,0,255): interpolated LEDs (filled between neighbors)
    - RED (255,0,0): unmapped LEDs (needs camera coverage)
    Holds continuously via 0.8s DDP refresh so WLED's live timeout never switches back off!
    """
    state.require_live_hardware("paint physical WLEDs")
    if not state.project.led_table:
        raise HTTPException(status_code=400, detail="No active project LEDs")
    if state.engine.running:
        await state.engine.stop(blackout=False)
        await state.broadcast_effect_state()
    n = led_table_capacity(state.project.led_table)
    rgb = np.zeros((n, 3), dtype=np.uint8)
    controllers = [c for c in state.project.controllers if c.selected]
    active_ids = {c.id for c in controllers if not c.bridge_only}
    sources = {led.global_id: led.source for led in state.project.map_3d.leds} if state.project.map_3d else {}
    # Leave gaps in sparse tables and temporary bridges black.
    for d in state.project.led_table:
        if d.controller_id not in active_ids:
            continue
        source = sources.get(d.global_id, "unmapped")
        if source != "measured":
            rgb[d.global_id] = (0, 0, 255) if source == "interpolated" else (255, 0, 0)
    await state.start_paint_hold(controllers, state.project.led_table, rgb)
    unmapped_red = int(np.sum(rgb[:, 0] > 0))
    interpolated_blue = int(np.sum(rgb[:, 2] > 0))
    return {
        "ok": True,
        "holding": True,
        "unmapped_red": unmapped_red,
        "interpolated_blue": interpolated_blue,
        "summary_text": f"Holding: {unmapped_red} RED unmapped · {interpolated_blue} BLUE interpolated · measured OFF",
    }


@app.post("/api/map/paint-coverage/stop")
async def stop_paint_coverage():
    """Release the Paint Unmapped hold. Sends no blackout: WLED returns to its own preset after its live timeout."""
    await state.stop_paint_hold()
    return {"ok": True, "holding": False, "summary_text": "Paint Unmapped off"}


@app.post("/api/map/blink-led")
async def blink_single_led(req: BlinkLedRequest):
    state.require_not_busy()
    if not state.project.led_table:
        raise HTTPException(status_code=400, detail="No active project LEDs")
    cap = led_table_capacity(state.project.led_table)
    if not (0 <= req.global_id < cap):
        raise HTTPException(status_code=400, detail="Invalid global_id")
    if state.is_simulation_mode():
        return {"ok": True, "simulated": True}
    await state.stop_paint_hold()
    was_running = state.engine.running
    if was_running:
        await state.engine.stop(blackout=False)
    rgb = np.zeros((cap, 3), dtype=np.uint8)
    rgb[req.global_id] = (255, 255, 255)
    state.ddp.send_global_frame(state.project.controllers, state.project.led_table, rgb)
    await asyncio.sleep(min(3.0, req.duration_ms / 1000.0))
    if was_running:
        await state.engine.start(
            on_frame_bytes=state.broadcast_bytes,
            has_ws_clients=lambda: bool(state.ws_clients),
        )
    else:
        state.ddp.blackout(state.project.controllers)
    return {"ok": True}


@app.get("/api/map/export")
async def export_map():
    if not state.project.map_3d:
        raise HTTPException(status_code=404, detail="No solved 3D map yet")
    return state.project.map_3d.model_dump()


# ── 3D Spatial Effect Engine ────────────────────────────────────────────────

class AcousticPatch(BaseModel, extra="forbid"):
    project: str
    settings: dict[str, Any] = Field(default_factory=dict)
    controller: str | None = None
    microphone: dict[str, Any] = Field(default_factory=dict)


class AcousticAction(BaseModel, extra="forbid", allow_inf_nan=False):
    project: str
    action: Literal["reset", "solo", "mark", "clear", "simulate"]
    controller: str | None = None
    point: AcousticPoint | None = None
    kind: Literal["walk", "voice", "clap", "music"] = "walk"


def _current_field(project: str, controller: str | None):
    field = state.acoustic
    if state.project.name != project or field.project is not state.project:
        raise HTTPException(409, "Scene changed. Refresh the field.")
    if controller is not None and controller not in field.pins and not any(c["id"] == controller for c in field.excluded):
        raise HTTPException(404, "Unknown microphone")
    return field


@app.get("/api/acoustic")
async def get_acoustic():
    return state.acoustic.status()


@app.patch("/api/acoustic")
async def update_acoustic(req: AcousticPatch):
    field = _current_field(req.project, req.controller)
    if "microphones" in req.settings or "frame" in req.microphone or (req.microphone and not req.controller):
        raise HTTPException(422, "Edit one registered microphone at a time.")
    current = state.project.acoustic
    try:
        updated = AcousticSettings.model_validate({**current.model_dump(), **req.settings})
        if req.controller:
            mic = updated.microphones.get(req.controller, Microphone())
            values = {**mic.model_dump(), **req.microphone}
            if "point" in req.microphone:
                if values["point"] is not None and not field.ids.size:
                    raise HTTPException(409, "Solve a map before placing microphones.")
                values["frame"] = field.frame
            updated.microphones[req.controller] = Microphone.model_validate(values)
            updated = AcousticSettings.model_validate(updated.model_dump())
    except ValidationError as exc:
        raise HTTPException(422, exc.errors()[0]["msg"]) from exc
    state.store.save(state.project.model_copy(update={"acoustic": updated}))
    state.project.acoustic = updated
    field.configure(state.project, state.is_simulation_mode())
    state.bump_project_rev()
    return field.status()


@app.post("/api/acoustic/calibrate")
async def acoustic_action(req: AcousticAction):
    field = _current_field(req.project, req.controller)
    if not state.project.acoustic.enabled:
        raise HTTPException(409, "Enable Acoustic Field first.")
    if req.action == "reset":
        field.signal.reset(req.controller)
        field.recent.clear()
    elif req.action == "solo":
        if req.controller is not None and (req.controller not in field.pins or field.pins[req.controller]["muted"]):
            raise HTTPException(409, "Select an installed, unmuted microphone.")
        field.solo = req.controller
        field.recent.clear()
    elif req.action == "clear":
        field.marks.clear()
    else:
        if req.point is None:
            raise HTTPException(422, "Select a point on the map.")
        try:
            if req.action == "simulate":
                field.simulate(*req.point)
            else:
                field.mark(time.monotonic(), *req.point, req.kind)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    return {"ok": True}


@app.get("/api/audio-reactive")
async def get_audio_reactive():
    return state.audio.state()


@app.post("/api/audio-reactive")
async def update_audio_reactive(req: AudioSyncRequest, request: Request):
    # The LAN camera listener shares this app. Use the socket, never forwarded headers.
    listener = request.scope.get("server")
    if req.calibrate and (not listener or listener[0] not in ("127.0.0.1", "::1")):
        raise HTTPException(status_code=403, detail="Start microphone sync from local Studio or Tailscale Serve.")
    try:
        state.audio.update(req.uid, req.trim_ms, req.calibrate)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return state.audio.state()


@app.get("/api/effects")
async def get_effects():
    return {"effects": state.engine.list_effects(), "state": {**state.engine.state_dict(), "audio": state.audio.state()}}


@app.post("/api/effects/start")
async def start_effect(req: EffectStartRequest):
    state.require_not_busy()
    await state.stop_paint_hold()
    state.sync_engine_scene()
    await state.engine.start(
        effect_id=req.effect_id,
        fps=req.fps,
        brightness=req.brightness,
        master_speed=req.master_speed,
        params=req.params,
        on_frame_bytes=state.broadcast_bytes,
        has_ws_clients=lambda: bool(state.ws_clients),
        sync_fps=req.sync_fps,
        sync_latch=req.sync_latch,
        mode_fade=req.mode_fade,
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    return {"state": state.engine.state_dict()}


@app.post("/api/effects/update")
async def update_effect(req: EffectStartRequest):
    state.engine.update_live(
        effect_id=req.effect_id,
        fps=req.fps,
        brightness=req.brightness,
        master_speed=req.master_speed,
        params=req.params,
        sync_fps=req.sync_fps,
        sync_latch=req.sync_latch,
        mode_fade=req.mode_fade,
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    return {"state": state.engine.state_dict()}


@app.post("/api/effects/stop")
async def stop_effect(blackout: bool = False):
    await state.stop_paint_hold()
    await state.engine.stop(blackout=blackout)
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    return {"state": state.engine.state_dict()}


class SimControlRequest(BaseModel):
    action: str  # pause | resume | step | reset
    step_dt: float = 1.0 / 30.0


@app.post("/api/effects/sim-control")
async def effect_sim_control(req: SimControlRequest):
    try:
        st = state.engine.sim_control(req.action, step_dt=req.step_dt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    await state.broadcast_effect_state()
    return {"state": st}


class CustomEffectNewRequest(BaseModel):
    name: str
    scope: str = "scene"  # scene | custom


class CustomEffectSourceUpdateRequest(BaseModel):
    code: str


def _resolve_custom_effect_path(effect_id: str) -> tuple[str, Path]:
    if effect_id.startswith("scene:"):
        stem = effect_id[len("scene:") :]
        scope = "scene"
        base_dir = state.store.project_path(state.project.name).parent / "effects"
    elif effect_id.startswith("custom:"):
        stem = effect_id[len("custom:") :]
        scope = "custom"
        base_dir = CUSTOM_EFFECTS_DIR
    else:
        raise HTTPException(status_code=400, detail="Only scene: and custom: Python modes have editable source")
    try:
        safe_fn = validate_effect_filename(f"{stem}.py")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return scope, base_dir / safe_fn


@app.post("/api/effects/custom/new")
async def create_custom_effect_route(req: CustomEffectNewRequest):
    state.require_not_busy()
    scope = "custom" if req.scope == "custom" else "scene"
    target_dir = (
        CUSTOM_EFFECTS_DIR
        if scope == "custom"
        else state.store.project_path(state.project.name).parent / "effects"
    )
    eid, path, code = scaffold_custom_effect(target_dir, req.name, scope=scope)
    effects = state.engine.list_effects()
    meta = next((e for e in effects if e["id"] == eid), None)
    await state.stop_paint_hold()
    await state.engine.start(
        effect_id=eid,
        params=dict(meta["defaults"]) if meta else {},
        on_frame_bytes=state.broadcast_bytes,
        has_ws_clients=lambda: bool(state.ws_clients),
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    await state.notify_state_changed("effects")
    return {
        "ok": True,
        "effect_id": eid,
        "filename": path.name,
        "scope": scope,
        "path": str(path),
        "code": code,
        "effects": effects,
        "state": state.engine.state_dict(),
    }


@app.get("/api/effects/custom/{effect_id:path}/source")
async def get_custom_effect_source(effect_id: str, download: bool = False):
    scope, path = _resolve_custom_effect_path(effect_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Effect source not found for '{effect_id}'")
    code = path.read_text(encoding="utf-8")
    if download:
        return Response(
            content=code.encode("utf-8"),
            media_type="text/x-python; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
        )
    errs = state.engine.effect_errors()
    return {
        "effect_id": effect_id,
        "filename": path.name,
        "scope": scope,
        "path": str(path),
        "code": code,
        "error": errs.get(effect_id),
    }


@app.put("/api/effects/custom/{effect_id:path}/source")
async def update_custom_effect_source(effect_id: str, req: CustomEffectSourceUpdateRequest):
    scope, path = _resolve_custom_effect_path(effect_id)
    raw = req.code.encode("utf-8")
    if len(raw) > MAX_MODE_PY_BYTES:
        raise HTTPException(status_code=413, detail="Effect source exceeds 512 KiB limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".py.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    effects = state.engine.list_effects()
    errs = state.engine.effect_errors()
    err = errs.get(effect_id)
    await state.broadcast_effect_state()
    await state.notify_state_changed("effects")
    return {
        "ok": err is None,
        "effect_id": effect_id,
        "filename": path.name,
        "scope": scope,
        "path": str(path),
        "error": err,
        "effects": effects,
        "state": state.engine.state_dict(),
    }


@app.post("/api/effects/custom/import")
async def import_custom_effect_route(
    request: Request,
    filename: str = "",
    scope: str = "scene",
    merge_presets: bool = True,
    activate: bool = True,
):
    raw = await _read_limited_body(request, 10 * 1024 * 1024)
    state.require_not_busy()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload body")
    try:
        res = import_mode_or_pack(
            state.store,
            state.project.name,
            CUSTOM_EFFECTS_DIR,
            raw,
            filename=filename,
            scope="custom" if scope == "custom" else "scene",
            merge_presets=merge_presets,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    if res.get("project_modified"):
        reloaded = state.store.load(state.project.name)
        if reloaded is not None:
            state.project = reloaded
            state.sync_engine_scene()

    effects = state.engine.list_effects()
    first_eid = (res.get("imported_effect_ids") or [None])[0]
    if activate and first_eid:
        meta = next((e for e in effects if e["id"] == first_eid), None)
        if meta is not None:
            await state.stop_paint_hold()
            await state.engine.start(
                effect_id=first_eid,
                params=dict(meta["defaults"]),
                on_frame_bytes=state.broadcast_bytes,
                has_ws_clients=lambda: bool(state.ws_clients),
            )
            state.schedule_save_effect_settings()

    await state.broadcast_effect_state()
    await state.notify_state_changed("effects")
    return {
        "ok": True,
        **res,
        "effects": effects,
        "state": state.engine.state_dict(),
    }


# ── Parallel Planes Presets (Per-Scene Saved 3D Corridors) ──────────────────

class PlanePresetSaveRequest(BaseModel):
    id: str | None = None
    name: str
    corridor: PlaneCorridor
    animation: str = "icy_shooting_stars"
    params: dict[str, Any] = {}


@app.get("/api/plane-presets")
async def list_plane_presets():
    return {"presets": [pp.model_dump() for pp in state.project.plane_presets]}


@app.post("/api/plane-presets")
async def save_plane_preset(req: PlanePresetSaveRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Preset name cannot be empty")
    pid = (req.id or "").strip()
    if not pid:
        slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-") or "preset"
        pid = f"{slug}-{int(time.time() * 1000) % 100000}"

    # Normalize corridor normal vector cleanly
    norm_arr = np.asarray(req.corridor.normal, dtype=np.float64).reshape(3)
    norm_len = float(np.linalg.norm(norm_arr))
    unit_n = (norm_arr / norm_len).tolist() if norm_len > 1e-6 else [0.0, -1.0, 0.0]
    d_start = float(req.corridor.d_start)
    d_end = float(req.corridor.d_end)
    if d_end <= d_start + 0.02:
        d_end = d_start + 0.02

    clean_corridor = PlaneCorridor(
        normal=[round(float(x), 5) for x in unit_n],
        d_start=round(d_start, 4),
        d_end=round(d_end, 4),
        clip_outside=bool(req.corridor.clip_outside),
        feather=float(np.clip(req.corridor.feather, 0.0, 0.30)),
        controller_ids=list(req.corridor.controller_ids or []),
    )
    preset = PlanePreset(
        id=pid,
        name=name,
        corridor=clean_corridor,
        animation=req.animation,  # type: ignore[arg-type]
        params=dict(req.params or {}),
    )
    existing_idx = next((i for i, pp in enumerate(state.project.plane_presets) if pp.id == pid), None)
    if existing_idx is not None:
        state.project.plane_presets[existing_idx] = preset
    else:
        state.project.plane_presets.append(preset)
    state.store.save(state.project)
    state.bump_project_rev()
    await state.notify_state_changed("plane_presets")
    return {"ok": True, "preset": preset.model_dump(), "presets": [pp.model_dump() for pp in state.project.plane_presets]}


@app.post("/api/plane-presets/{preset_id}/activate")
async def activate_plane_preset(preset_id: str):
    state.require_not_busy()
    preset = next((pp for pp in state.project.plane_presets if pp.id == preset_id), None)
    if preset is None:
        raise HTTPException(status_code=404, detail="Plane preset not found")
    await state.stop_paint_hold()
    merged_params = {
        **preset.params,
        "normal": list(preset.corridor.normal),
        "d_start": preset.corridor.d_start,
        "d_end": preset.corridor.d_end,
        "clip_outside": preset.corridor.clip_outside,
        "feather": preset.corridor.feather,
        "controller_ids": list(preset.corridor.controller_ids),
        "animation": preset.animation,
        "preview_planes": False,
    }
    await state.engine.start(
        effect_id="plane_corridor",
        params=merged_params,
        on_frame_bytes=state.broadcast_bytes,
        has_ws_clients=lambda: bool(state.ws_clients),
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    return {"ok": True, "preset": preset.model_dump(), "state": state.engine.state_dict()}


@app.delete("/api/plane-presets/{preset_id}")
async def delete_plane_preset(preset_id: str):
    before = len(state.project.plane_presets)
    state.project.plane_presets = [pp for pp in state.project.plane_presets if pp.id != preset_id]
    if len(state.project.plane_presets) == before:
        raise HTTPException(status_code=404, detail="Plane preset not found")
    state.store.save(state.project)
    state.bump_project_rev()
    await state.notify_state_changed("plane_presets")
    return {"ok": True, "presets": [pp.model_dump() for pp in state.project.plane_presets]}


# ── Painted LED Groups (Per-Zone Isolated Planes & Multi-Group Show) ────────

GROUP_PALETTE = [
    "#38bdf8",  # ice cyan
    "#34d399",  # emerald
    "#f59e0b",  # amber gold
    "#a78bfa",  # violet
    "#fb7185",  # coral rose
    "#2dd4bf",  # teal
    "#f97316",  # orange
]


class GroupCreateRequest(BaseModel):
    name: str
    color: str | None = None
    led_ids: list[int] = []
    controller_ids: list[str] = []
    shape: GroupShape | None = None
    capture_from_shape: bool = False
    animation: str = "icy_shooting_stars"
    corridor: PlaneCorridor | None = None


class GroupPatchRequest(BaseModel):
    name: str | None = None
    color: str | None = None
    enabled: bool | None = None
    led_ids: list[int] | None = None
    shape: GroupShape | None = None
    clear_shape: bool = False
    capture_from_shape: bool = False
    corridor: PlaneCorridor | None = None
    animation: str | None = None
    brightness: float | None = None
    params: dict[str, Any] | None = None


def _normalize_group_shape(shape: GroupShape) -> GroupShape:
    kind = shape.kind if shape.kind in ("box", "prism", "sphere") else "box"
    center = [round(float(v), 4) for v in (list(shape.center) + [0.0, 0.0, 0.0])[:3]]
    size = [round(max(0.03, float(v)), 4) for v in (list(shape.size) + [0.5, 0.5, 0.5])[:3]]
    yaw_deg = round(float(shape.yaw_deg), 2)
    radius = round(max(0.03, float(shape.radius)), 4)
    poly = [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in (shape.polygon_xz or []) if len(pt) >= 2]
    y_min = round(float(min(shape.y_min, shape.y_max)), 4)
    y_max = round(float(max(shape.y_min, shape.y_max)), 4)
    if y_max <= y_min + 0.02:
        y_max = round(y_min + 0.05, 4)
    return GroupShape(
        kind=kind,
        center=center,
        size=size,
        yaw_deg=yaw_deg,
        radius=radius,
        polygon_xz=poly,
        y_min=y_min,
        y_max=y_max,
    )


def _auto_fit_corridor_for_leds(led_ids: list[int], normal: list[float] | None = None) -> PlaneCorridor:
    n_arr = np.asarray(normal or [0.0, -1.0, 0.0], dtype=np.float64).reshape(3)
    n_len = float(np.linalg.norm(n_arr))
    unit_n = (n_arr / n_len) if n_len > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    dots: list[float] = []
    if state.project.map_3d:
        id_set = set(led_ids) if led_ids else None
        for l in state.project.map_3d.leds:
            if l.source == "unmapped":
                continue
            if id_set is not None and l.global_id not in id_set:
                continue
            dots.append(float(l.x * unit_n[0] + l.y * unit_n[1] + l.z * unit_n[2]))
    if len(dots) >= 2:
        arr = np.sort(np.asarray(dots, dtype=np.float64))
        d_start = float(arr[int(len(arr) * 0.04)])
        d_end = float(max(d_start + 0.08, arr[min(len(arr) - 1, int(len(arr) * 0.86))]))
    else:
        d_start, d_end = -0.35, 0.25
    return PlaneCorridor(
        normal=[round(float(x), 5) for x in unit_n.tolist()],
        d_start=round(d_start, 4),
        d_end=round(d_end, 4),
        clip_outside=True,
        feather=0.06,
        controller_ids=[],
    )


def _normalize_corridor(corridor: PlaneCorridor) -> PlaneCorridor:
    n_arr = np.asarray(corridor.normal, dtype=np.float64).reshape(3)
    n_len = float(np.linalg.norm(n_arr))
    unit_n = (n_arr / n_len).tolist() if n_len > 1e-6 else [0.0, -1.0, 0.0]
    d_start = float(corridor.d_start)
    d_end = float(corridor.d_end)
    if d_end <= d_start + 0.02:
        d_end = d_start + 0.02
    return PlaneCorridor(
        normal=[round(float(x), 5) for x in unit_n],
        d_start=round(d_start, 4),
        d_end=round(d_end, 4),
        clip_outside=bool(corridor.clip_outside),
        feather=float(np.clip(corridor.feather, 0.0, 0.30)),
        controller_ids=list(corridor.controller_ids or []),
    )


@app.get("/api/groups")
async def list_groups():
    return {"groups": [g.model_dump() for g in state.project.led_groups]}


@app.post("/api/groups")
async def create_group(req: GroupCreateRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Group name cannot be empty")
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-") or "group"
    gid = f"{slug}-{int(time.time() * 1000) % 100000}"

    shape = _normalize_group_shape(req.shape) if req.shape is not None else None
    led_ids = sorted({int(x) for x in req.led_ids})
    if shape is not None and (req.capture_from_shape or not led_ids) and state.project.map_3d:
        led_ids = capture_led_ids_in_shape(state.project.map_3d.leds, shape)
    elif not led_ids and req.controller_ids:
        cid_set = set(req.controller_ids)
        led_ids = sorted(d.global_id for d in state.project.led_table if d.controller_id in cid_set)

    color = req.color or GROUP_PALETTE[len(state.project.led_groups) % len(GROUP_PALETTE)]
    corridor = (
        _normalize_corridor(req.corridor)
        if req.corridor is not None
        else _auto_fit_corridor_for_leds(led_ids)
    )
    grp = LEDGroup(
        id=gid,
        name=name,
        color=color,
        enabled=True,
        led_ids=led_ids,
        shape=shape,
        corridor=corridor,
        animation=req.animation or "icy_shooting_stars",
    )
    state.project.led_groups.append(grp)
    state.store.save(state.project)
    state.engine.set_groups([g.model_dump() for g in state.project.led_groups])
    state.bump_project_rev()
    await state.notify_state_changed("groups")
    return {"ok": True, "group": grp.model_dump(), "groups": [g.model_dump() for g in state.project.led_groups]}


@app.patch("/api/groups/{group_id}")
async def update_group(group_id: str, req: GroupPatchRequest):
    grp = next((g for g in state.project.led_groups if g.id == group_id), None)
    if grp is None:
        raise HTTPException(status_code=404, detail="Group not found")
    if req.name is not None and req.name.strip():
        grp.name = req.name.strip()
    if req.color is not None and req.color.strip():
        grp.color = req.color.strip()
    if req.enabled is not None:
        grp.enabled = bool(req.enabled)
    if req.clear_shape:
        grp.shape = None
    elif req.shape is not None:
        grp.shape = _normalize_group_shape(req.shape)
    if req.capture_from_shape and grp.shape is not None and state.project.map_3d:
        grp.led_ids = capture_led_ids_in_shape(state.project.map_3d.leds, grp.shape)
    elif req.led_ids is not None:
        grp.led_ids = sorted({int(x) for x in req.led_ids})
    if req.corridor is not None:
        grp.corridor = _normalize_corridor(req.corridor)
    if req.animation is not None and req.animation.strip():
        grp.animation = req.animation.strip()
    if req.brightness is not None:
        grp.brightness = float(np.clip(req.brightness, 0.05, 1.0))
    if req.params is not None:
        grp.params = {**grp.params, **req.params}

    state.store.save(state.project)
    state.engine.set_groups([g.model_dump() for g in state.project.led_groups])
    state.bump_project_rev()
    await state.notify_state_changed("groups")
    return {"ok": True, "group": grp.model_dump(), "groups": [g.model_dump() for g in state.project.led_groups]}


@app.delete("/api/groups/{group_id}")
async def delete_group(group_id: str):
    before = len(state.project.led_groups)
    state.project.led_groups = [g for g in state.project.led_groups if g.id != group_id]
    if len(state.project.led_groups) == before:
        raise HTTPException(status_code=404, detail="Group not found")
    state.store.save(state.project)
    state.engine.set_groups([g.model_dump() for g in state.project.led_groups])
    state.bump_project_rev()
    await state.notify_state_changed("groups")
    return {"ok": True, "groups": [g.model_dump() for g in state.project.led_groups]}


@app.post("/api/groups/play")
async def play_groups_show():
    state.require_not_busy()
    await state.stop_paint_hold()
    state.engine.set_groups([g.model_dump() for g in state.project.led_groups])
    await state.engine.start(
        effect_id="group_show",
        on_frame_bytes=state.broadcast_bytes,
        has_ws_clients=lambda: bool(state.ws_clients),
    )
    state.schedule_save_effect_settings()
    await state.broadcast_effect_state()
    return {"ok": True, "state": state.engine.state_dict()}


# ── Wi-Fi / Tailnet Android APK Distribution & QR Codes ────────────────────


def _is_loopback_host(host: str | None) -> bool:
    h = (host or "").strip().lower().strip("[]")
    return h in {"", "localhost", "::1"} or h.startswith("127.")


def _is_loopback_bind(bind_host: str | None = None) -> bool:
    raw = bind_host if bind_host is not None else os.environ.get("LEDMAP_BIND_HOST", "")
    return _is_loopback_host(raw)


def _validate_origin(proto: str, host: str) -> str | None:
    proto = proto.strip().lower()
    host = host.strip()
    if not host or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-:[]" for c in host):
        return None
    try:
        parsed = urlsplit(f"//{host}")
    except ValueError:
        return None
    if (
        proto not in {"http", "https"}
        or not parsed.hostname
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
    ):
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if (proto == "https" and port == 443) or (proto == "http" and port == 80):
        raw_host = parsed.hostname
        host = f"[{raw_host}]" if ":" in raw_host else raw_host
    return f"{proto}://{host}"


def _discover_host_urls(port: int = 8780, include_https_cam: bool = True) -> list[dict[str, str]]:
    ips: list[str] = []
    route_ip: str | None = None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("1.1.1.1", 80))
            cand = s.getsockname()[0]
            if cand and not cand.startswith(("127.", "169.254.", "100.")):
                route_ip = cand
        finally:
            s.close()
    except Exception:
        pass
    try:
        out = subprocess.check_output(["ifconfig"], text=True, timeout=2)
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("inet "):
                ip = line.split()[1]
                if not ip.startswith("127.") and not ip.startswith("169.254."):
                    ips.append(ip)
    except Exception:
        pass
    if not ips and route_ip:
        ips.append(route_ip)
    if not ips:
        try:
            ips.append(socket.gethostbyname(socket.gethostname()))
        except Exception:
            ips.append("127.0.0.1")

    def _is_rfc1918(ip: str) -> bool:
        if ip.startswith(("192.168.", "10.")):
            return True
        if ip.startswith("172."):
            parts = ip.split(".")
            return len(parts) >= 2 and parts[1].isdigit() and 16 <= int(parts[1]) <= 31
        return False

    urls: list[dict[str, str]] = []
    # Prefer OS default-route LAN IP, then any RFC1918 private LAN IP, plus Tailnet (100.64..127.x)
    lan_ip = route_ip or next((ip for ip in ips if _is_rfc1918(ip)), None)
    ts_ip = next((ip for ip in ips if ip.startswith("100.")), None)
    if lan_ip:
        if include_https_cam:
            urls.append({"label": "iPhone / Any Phone — Instant Web Cam (HTTPS)", "ip": lan_ip, "url": f"https://{lan_ip}:{state.https_port}/cam"})
        urls.append({"label": "Android APK & Auto-Detect Install (Wi-Fi)", "ip": lan_ip, "url": f"http://{lan_ip}:{port}/install"})
    if ts_ip:
        urls.append({"label": "Tailnet (Any Subnet)", "ip": ts_ip, "url": f"http://{ts_ip}:{port}/install"})
    if not urls and ips:
        if include_https_cam:
            urls.append({"label": "Instant Web Cam (HTTPS)", "ip": ips[0], "url": f"https://{ips[0]}:{state.https_port}/cam"})
        urls.append({"label": "Host LAN Install", "ip": ips[0], "url": f"http://{ips[0]}:{port}/install"})
    return urls


@app.get("/api/install-urls")
async def get_install_urls(request: Request):
    req_origin, req_is_https = _request_origin(request)
    try:
        port = int(os.environ.get("LEDMAP_PORT", "8780") or "8780")
    except ValueError:
        port = 8780
    https_sidecar = state.https_sidecar
    https_active = bool(https_sidecar and https_sidecar.active)
    https_bind = (getattr(https_sidecar, "bind_host", "") or "").strip() if https_active else ""
    https_lan_active = bool(https_active and https_bind and not _is_loopback_host(https_bind))

    urls: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _add(label: str, ip: str, url: str) -> None:
        if url not in seen_urls:
            seen_urls.add(url)
            urls.append({"label": label, "ip": ip, "url": url})

    def _add_https_origin(origin: str) -> None:
        host = (urlsplit(origin).hostname or "").lower()
        is_ts = host.endswith(".ts.net")
        cam_label = (
            "iPhone / Any Phone — Instant Web Cam (Tailnet HTTPS)"
            if is_ts
            else "iPhone / Any Phone — Instant Web Cam (HTTPS)"
        )
        install_label = "Mobile Install (Tailnet HTTPS)" if is_ts else "Mobile Install (HTTPS)"
        _add(cam_label, host, f"{origin}/cam")
        _add(install_label, host, f"{origin}/install")

    req_host = (urlsplit(req_origin).hostname or "").lower()
    if req_is_https and req_host and not _is_loopback_host(req_host):
        _add_https_origin(req_origin)
    else:
        pub_origin = _configured_public_origin()
        if pub_origin:
            _add_https_origin(pub_origin)

    if not _is_loopback_bind():
        for item in await asyncio.to_thread(_discover_host_urls, port, https_active):
            _add(item["label"], item["ip"], item["url"])
    elif https_lan_active:
        if https_bind not in {"0.0.0.0", "::"}:
            lan_host = f"[{https_bind}]" if ":" in https_bind else https_bind
            _add(
                "iPhone / Any Phone — Instant Web Cam (Wi-Fi LAN HTTPS)",
                https_bind,
                f"https://{lan_host}:{state.https_port}/cam",
            )
        else:
            for item in await asyncio.to_thread(_discover_host_urls, port, True):
                if item["url"].endswith("/cam"):
                    _add("iPhone / Any Phone — Instant Web Cam (Wi-Fi LAN HTTPS)", item["ip"], item["url"])

    return {
        "apk_available": APK_PATH.exists(),
        "size_mb": round(APK_PATH.stat().st_size / (1024 * 1024), 2) if APK_PATH.exists() else 0,
        "ipa_available": IPA_PATH.exists(),
        "ipa_size_mb": round(IPA_PATH.stat().st_size / (1024 * 1024), 2) if IPA_PATH.exists() else 0,
        "studio_android_available": STUDIO_ANDROID_APK_PATH.exists(),
        "studio_android_size_mb": round(STUDIO_ANDROID_APK_PATH.stat().st_size / (1024 * 1024), 2)
        if STUDIO_ANDROID_APK_PATH.exists() else 0,
        "studio_ios_available": STUDIO_IOS_IPA_PATH.exists(),
        "studio_ios_size_mb": round(STUDIO_IOS_IPA_PATH.stat().st_size / (1024 * 1024), 2)
        if STUDIO_IOS_IPA_PATH.exists() else 0,
        "https_port": state.https_port,
        "https_active": https_active,
        "urls": urls,
    }


@app.get("/api/install-qr.png")
async def get_install_qr(url: str):
    if not url or len(url) > 2048:
        raise HTTPException(status_code=400, detail="Invalid QR URL")
    qr = qrcode.QRCode(version=1, box_size=8, border=3)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/apk-version")
async def get_apk_version():
    if not APK_PATH.exists():
        return {"available": False}
    st = APK_PATH.stat()
    sha = hashlib.sha256(APK_PATH.read_bytes()).hexdigest()[:12]
    return {
        "available": True,
        "build_id": sha,
        "mtime": int(st.st_mtime),
        "size_bytes": st.st_size,
        "download_path": "/download/ledmap-cam.apk",
    }


@app.get("/download/ledmap-cam.apk")
async def download_android_apk():
    if not APK_PATH.exists():
        raise HTTPException(status_code=404, detail="APK not built yet — run ./gradlew assembleDebug in android-cam/")
    return FileResponse(
        path=str(APK_PATH),
        media_type="application/vnd.android.package-archive",
        filename="ledmap-cam.apk",
    )


@app.get("/download/ledmap-studio-client.apk")
async def download_studio_android_apk():
    if not STUDIO_ANDROID_APK_PATH.exists():
        raise HTTPException(status_code=404, detail="Studio client APK not built yet — run ./gradlew assembleDebug in android-studio-client/")
    return FileResponse(
        path=str(STUDIO_ANDROID_APK_PATH),
        media_type="application/vnd.android.package-archive",
        filename="ledmap-studio-client.apk",
    )


@app.get("/download/ledmap-cam.ipa")
async def download_ios_ipa():
    if not IPA_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="iOS IPA not exported yet — run scripts/install-ios.sh --team <TEAM_ID> --export-ipa",
        )
    return FileResponse(
        path=str(IPA_PATH),
        media_type="application/octet-stream",
        filename="ledmap-cam.ipa",
    )


@app.get("/download/ledmap-studio-client.ipa")
async def download_studio_ios_ipa():
    if not STUDIO_IOS_IPA_PATH.exists():
        raise HTTPException(status_code=404, detail="Studio client IPA is not signed/exported on this server yet")
    return FileResponse(
        path=str(STUDIO_IOS_IPA_PATH),
        media_type="application/octet-stream",
        filename="ledmap-studio-client.ipa",
    )


def _request_origin(request: Request) -> tuple[str, bool]:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip().lower()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
    validated = _validate_origin(proto, host)
    if not validated:
        raise HTTPException(status_code=400, detail="Invalid forwarded origin")
    return validated, (proto == "https")


@app.get("/download/ios-manifest.plist")
async def download_ios_manifest(request: Request):
    origin, _ = _request_origin(request)
    ipa_url = f"{origin}/download/ledmap-cam.ipa"
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>items</key>
  <array>
    <dict>
      <key>assets</key>
      <array>
        <dict>
          <key>kind</key>
          <string>software-package</string>
          <key>url</key>
          <string>{ipa_url}</string>
        </dict>
      </array>
      <key>metadata</key>
      <dict>
        <key>bundle-identifier</key>
        <string>com.ledmapping.cam</string>
        <key>bundle-version</key>
        <string>1.0</string>
        <key>kind</key>
        <string>software</string>
        <key>title</key>
        <string>LEDMap Cam</string>
      </dict>
    </dict>
  </array>
</dict>
</plist>
"""
    return Response(content=plist, media_type="application/xml")


@app.get("/download/studio-ios-manifest.plist")
async def download_studio_ios_manifest(request: Request):
    if not STUDIO_IOS_IPA_PATH.exists():
        raise HTTPException(status_code=404, detail="Studio client IPA is not signed/exported on this server yet")
    origin, _ = _request_origin(request)
    ipa_url = f"{origin}/download/ledmap-studio-client.ipa"
    plist = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>items</key><array><dict>
<key>assets</key><array><dict><key>kind</key><string>software-package</string><key>url</key><string>{ipa_url}</string></dict></array>
<key>metadata</key><dict><key>bundle-identifier</key><string>com.ledmapping.studio-client</string><key>bundle-version</key><string>1.0</string><key>kind</key><string>software</string><key>title</key><string>LED Mapping Studio</string></dict>
</dict></array></dict></plist>'''
    return Response(content=plist, media_type="application/xml")


@app.get("/install", response_class=HTMLResponse)
async def install_landing_page(request: Request, platform: str | None = None):
    ua = (request.headers.get("user-agent") or "").lower()
    detected_ios = any(tok in ua for tok in ("iphone", "ipad", "ipod"))
    is_ios = (platform == "ios") or (platform != "android" and detected_ios)
    studio_app = request.query_params.get("app") == "studio"

    apk_avail = APK_PATH.exists()
    apk_mb = round(APK_PATH.stat().st_size / (1024 * 1024), 2) if apk_avail else 0
    ipa_avail = IPA_PATH.exists()
    ipa_mb = round(IPA_PATH.stat().st_size / (1024 * 1024), 2) if ipa_avail else 0
    studio_apk_avail = STUDIO_ANDROID_APK_PATH.exists()
    studio_apk_mb = round(STUDIO_ANDROID_APK_PATH.stat().st_size / (1024 * 1024), 2) if studio_apk_avail else 0
    studio_ipa_avail = STUDIO_IOS_IPA_PATH.exists()
    studio_ipa_mb = round(STUDIO_IOS_IPA_PATH.stat().st_size / (1024 * 1024), 2) if studio_ipa_avail else 0
    origin, is_https = _request_origin(request)

    if studio_app and is_ios:
        pill = "iPhone · Studio client"
        switch_href = "/install?app=studio&platform=android"
        switch_label = "Android Studio client →"
        touch_url = f"{origin}/?touch=1"
        if studio_ipa_avail and is_https:
            manifest_url = quote(f"{origin}/download/studio-ios-manifest.plist", safe="")
            cta_html = (
                f'<a class="btn" href="{touch_url}">Open Studio in Safari</a>'
                f'<a class="subbtn" href="itms-services://?action=download-manifest&url={manifest_url}">Install Studio client ({studio_ipa_mb} MB)</a>'
            )
            steps_html = "1. Open Studio in Safari for an immediate controller.<br/>2. Or tap <b>Install Studio client</b> to install the native app.<br/>3. Choose a discovered Studio server and connect."
        else:
            cta_html = f'<a class="btn" href="{touch_url}">Open Studio in Safari</a>'
            steps_html = "1. Open Studio in Safari for an immediate controller.<br/>2. The native iPhone client needs a signed IPA from the Studio server.<br/>3. Choose a discovered Studio server and connect."
        subtitle = "Control an existing Studio server. This app does not use the camera or render effects on the phone."
    elif studio_app:
        pill = "Android 7.0+ · Studio client"
        switch_href = "/install?app=studio&platform=ios"
        switch_label = "iPhone Studio client →"
        touch_url = f"{origin}/?touch=1"
        cta_html = (
            f'<a class="btn" href="/download/ledmap-studio-client.apk">Download &amp; Install Studio APK ({studio_apk_mb} MB)</a>'
            if studio_apk_avail
            else f'<a class="btn" href="{touch_url}">Open Studio in browser</a>'
        )
        steps_html = (
            "1. Tap <b>Download &amp; Install Studio APK</b> above, then allow Chrome to install unknown apps once.<br/>"
            "2. Launch <b>LED Mapping Studio</b> and choose a discovered server.<br/>"
            "3. The phone controls the server and does not run mapping or rendering work."
            if studio_apk_avail
            else "1. Open Studio in your browser for an immediate controller.<br/>2. Build the Studio client APK on the Studio host to enable native installation.<br/>3. The phone controls the server and does not run mapping or rendering work."
        )
        subtitle = "Control an existing Studio server. No camera permission, camera beacon or local render engine."
    elif is_ios:
        pill = "iOS 15.0+ · Safari Web Cam"
        switch_href = "/install?platform=android"
        switch_label = "Android APK →"
        parsed_origin = urlsplit(origin)
        raw_host = parsed_origin.hostname or "localhost"
        host_only = f"[{raw_host}]" if ":" in raw_host else raw_host
        webcam_url = f"{origin}/cam" if is_https else f"https://{host_only}:{state.https_port}/cam"
        if ipa_avail and is_https:
            manifest_url = quote(f"{origin}/download/ios-manifest.plist", safe="")
            cta_html = (
                f'<a class="btn" href="{webcam_url}">📷 Launch Instant iPhone Web Cam</a>'
                f'<a class="subbtn" href="itms-services://?action=download-manifest&url={manifest_url}">'
                f"Or Install Native App ({ipa_mb} MB)</a>"
            )
            steps_html = (
                "1. Tap <b>Launch Instant iPhone Web Cam</b> above (zero install, works on any iPhone!).<br/>"
                "2. Tap <b>Start Back Camera</b> and allow Camera access—it joins the Studio fleet automatically.<br/>"
                "3. <i>Optional:</i> Tap <b>Install Native App</b> for full manual 1/250s shutter lock."
            )
        elif ipa_avail:
            cta_html = (
                f'<a class="btn" href="{webcam_url}">📷 Launch Instant iPhone Web Cam</a>'
                f'<a class="subbtn" href="/download/ledmap-cam.ipa">Or download native .ipa ({ipa_mb} MB)</a>'
            )
            steps_html = (
                "1. Tap <b>Launch Instant iPhone Web Cam</b> above (zero install!).<br/>"
                "2. First time on Wi-Fi, Safari shows a local-cert prompt: tap <b>Show Details → visit this website</b>.<br/>"
                "3. Tap <b>Start Back Camera</b>—your iPhone joins the Studio fleet immediately."
            )
        else:
            cta_html = f'<a class="btn" href="{webcam_url}">📷 Launch Instant iPhone Web Cam</a>'
            steps_html = (
                "1. Tap <b>Launch Instant iPhone Web Cam</b> above (no app install, no Xcode, no USB needed).<br/>"
                "2. First time on Wi-Fi, Safari shows a local-cert prompt: tap <b>Show Details → visit this website</b>.<br/>"
                "3. Tap <b>Start Back Camera</b> and allow Camera access—your iPhone joins the Studio fleet immediately."
            )
        subtitle = "Turn this iPhone into a wireless 3D LED camera and field remote right in Safari."
    else:
        pill = "Android 7.0+"
        switch_href = "/install?platform=ios"
        switch_label = "iPhone iOS →"
        subtitle = f"Turn this phone into a wireless 3D LED camera and field remote ({apk_mb} MB)."
        cta_html = (
            '<a class="btn" href="/download/ledmap-cam.apk">Download &amp; Install APK</a>'
            if apk_avail
            else '<div class="notice">APK not built yet — run <code>cd android-cam &amp;&amp; ./gradlew assembleDebug</code>.</div>'
        )
        steps_html = (
            "1. Tap <b>Download &amp; Install APK</b> above.<br/>"
            '2. Open the download (allow Chrome "Install unknown apps" once).<br/>'
            "3. Launch <b>LEDMap Cam</b> and allow Camera access—it joins the Studio fleet automatically."
        )

    # Also auto-redirect iPadOS desktop-mode Safari (reports Macintosh UA with touch points)
    ipad_redirect_js = (
        ""
        if platform in ("ios", "android") or is_ios
        else "<script>if(/macintosh/i.test(navigator.userAgent)&&navigator.maxTouchPoints>1){location.replace('/install?platform=ios');}</script>"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <meta name="theme-color" content="#100f0f"/>
  <title>dotfun — Install LEDMap Cam</title>
  {ipad_redirect_js}
  <style>
    *{{box-sizing:border-box}}
    body{{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#100f0f;color:#fffbed;font-family:-apple-system,BlinkMacSystemFont,'Plus Jakarta Sans',system-ui,sans-serif;padding:22px}}
    .card{{max-width:420px;width:100%;background:#181514;border:1px solid rgba(255,251,237,0.14);border-radius:18px;padding:26px;text-align:left;box-shadow:0 24px 60px rgba(0,0,0,0.6)}}
    .brand{{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}}
    .pill{{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#e9cf77;background:rgba(233,207,119,0.12);border:1px solid rgba(233,207,119,0.28);padding:4px 9px;border-radius:99px}}
    h1{{margin:0 0 8px;font-size:22px;letter-spacing:-.02em}}
    p{{color:#a69c95;font-size:14px;line-height:1.55;margin:0}}
    a.btn{{display:block;margin:20px 0 12px;padding:15px 18px;border-radius:12px;background:#ff3c00;color:#fffbed;font-weight:700;font-size:16px;text-align:center;text-decoration:none;box-shadow:0 8px 24px rgba(255,60,0,0.35)}}
    a.subbtn{{display:block;margin:0 0 14px;padding:11px 14px;border-radius:10px;background:#26211e;color:#e9cf77;font-weight:600;font-size:13px;text-align:center;text-decoration:none;border:1px solid rgba(233,207,119,0.25)}}
    .notice{{margin:18px 0 14px;padding:13px 14px;border-radius:12px;background:rgba(233,207,119,0.08);border:1px solid rgba(233,207,119,0.3);color:#e9cf77;font-size:13px;line-height:1.5}}
    .steps{{font-size:13px;color:#dfd6cc;background:#100f0f;border:1px solid rgba(255,251,237,0.1);padding:14px 16px;border-radius:12px;line-height:1.65}}
    .steps b{{color:#fffbed}}
    code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:#e9cf77}}
    .foot{{margin-top:16px;font-size:11px;color:#7e746e;display:flex;justify-content:space-between;align-items:center}}
    .foot a{{color:#e9cf77;text-decoration:none;font-weight:600}}
  </style>
</head>
<body>
  <div class="card">
    <div class="brand">
      <svg height="24" viewBox="0 0 106 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="dotfun">
        <path d="M87.7432 27.781V9.33851H92.4977V10.8243C93.2035 10.2424 93.9835 9.78425 94.8378 9.44994C95.7046 9.11564 96.658 8.94849 97.698 8.94849C98.9857 8.94849 100.181 9.21469 101.282 9.7471C102.397 10.2795 103.332 11.0038 104.087 11.9201C104.694 12.6506 105.164 13.5111 105.498 14.5017C105.833 15.4922 106 16.7861 106 18.3833V27.781H101.041V18.0119C101.041 17.0956 100.948 16.3775 100.762 15.8574C100.577 15.3374 100.304 14.8979 99.9453 14.5388C99.2643 13.8578 98.3419 13.5173 97.178 13.5173C96.6456 13.5173 96.1441 13.5978 95.6736 13.7588C95.2031 13.9073 94.7759 14.0931 94.3921 14.3159C94.0083 14.5388 93.6678 14.7864 93.3706 15.0588C93.0858 15.3188 92.8568 15.5665 92.6834 15.8017V27.781H87.7432Z" fill="#FF3C00"/>
        <path d="M67.561 19.1075V9.33838H72.5013V19.2932C72.5013 20.1352 72.5818 20.7914 72.7428 21.2619C72.9161 21.7324 73.1452 22.1286 73.4299 22.4505C73.8138 22.8839 74.2471 23.1873 74.73 23.3606C75.2253 23.5216 75.7144 23.602 76.1972 23.602C76.7296 23.602 77.2187 23.5278 77.6645 23.3792C78.1102 23.2182 78.5126 23.0263 78.8717 22.8034C79.2431 22.5682 79.5589 22.3205 79.8189 22.0605C80.0913 21.7881 80.3141 21.5405 80.4875 21.3176V9.33838H85.4463V27.7808H80.6918V26.295C79.9613 26.9513 79.1688 27.428 78.3145 27.7251C77.4602 28.0099 76.5873 28.1523 75.6958 28.1523C74.4081 28.1523 73.2256 27.8799 72.1484 27.3351C71.0712 26.7903 70.1612 26.0784 69.4183 25.1993C68.8363 24.4688 68.3782 23.6144 68.0439 22.6363C67.722 21.6581 67.561 20.4819 67.561 19.1075Z" fill="#FF3C00"/>
        <path d="M55.7651 13.5172V9.33841V8.57694C55.7651 7.07876 55.9261 5.85916 56.248 4.91816C56.5823 3.97715 57.0776 3.19092 57.7338 2.55945C58.39 1.92799 59.1949 1.40796 60.1482 0.999366C61.1016 0.590772 62.216 0.386475 63.4913 0.386475C63.9989 0.386475 64.4818 0.417429 64.9399 0.479337C65.4104 0.528864 65.8995 0.615535 66.4072 0.739352L65.6457 4.9553C65.4476 4.90578 65.2061 4.86244 64.9214 4.8253C64.649 4.78815 64.4013 4.76958 64.1785 4.76958C62.9403 4.76958 62.0117 5.12246 61.3926 5.82821C61.1945 6.11299 61.0273 6.45967 60.8911 6.86827C60.7673 7.26448 60.7054 7.89595 60.7054 8.76266V9.33841H66.4072V13.5172H60.7054V27.7809H55.7651V13.5172Z" fill="#FF3C00"/>
        <path d="M41.9185 13.5172V9.33842V4.19385H46.8773V9.33842H52.9505V13.5172H46.8773V20.5562C46.8773 21.1381 46.9268 21.6086 47.0259 21.9677C47.1249 22.3144 47.2735 22.6177 47.4716 22.8778C47.7193 23.1625 48.0474 23.3854 48.456 23.5464C48.8646 23.7073 49.3784 23.7878 49.9975 23.7878C50.3566 23.7878 50.7342 23.7692 51.1304 23.7321C51.539 23.6949 51.83 23.6516 52.0033 23.6021L52.7648 27.7809C52.4305 27.9047 51.9538 27.9976 51.3347 28.0595C50.7156 28.1214 50.1646 28.1523 49.6818 28.1523C48.1836 28.1523 46.9021 27.9233 45.8372 27.4652C44.7724 26.9947 43.9243 26.3384 43.2928 25.4965C42.8099 24.865 42.4571 24.1221 42.2342 23.2678C42.0237 22.4011 41.9185 21.3053 41.9185 19.9805V13.5172Z" fill="#FFFBED"/>
        <path d="M0 18.569C0 17.1947 0.229061 15.9256 0.687182 14.7617C1.15768 13.5978 1.80772 12.5887 2.63729 11.7344C3.46686 10.8677 4.42644 10.1867 5.51603 9.6914C6.60561 9.19613 7.78187 8.9485 9.0448 8.9485C11.0754 8.9485 12.815 9.51806 14.2637 10.6572V0.776611H19.2039V27.781H14.4494V26.2952C13.6941 26.9514 12.8831 27.4281 12.0164 27.7253C11.1497 28.0101 10.2458 28.1524 9.30481 28.1524C7.93045 28.1524 6.63037 27.8739 5.40459 27.3167C4.17881 26.7595 3.16351 26.0042 2.3587 25.0508C1.62819 24.2089 1.05244 23.2369 0.631464 22.135C0.210488 21.033 0 19.8444 0 18.569ZM4.94028 18.569C4.94028 19.2996 5.0579 19.9744 5.29316 20.5934C5.54079 21.2001 5.88747 21.7264 6.33321 22.1721C6.77895 22.6178 7.29898 22.9707 7.8933 23.2307C8.48762 23.4784 9.12528 23.6022 9.80627 23.6022C10.7473 23.6022 11.6016 23.3917 12.3693 22.9707C13.1493 22.5497 13.7808 21.9988 14.2637 21.3178V15.8017C13.756 15.1208 13.106 14.5698 12.3136 14.1488C11.5335 13.7278 10.6606 13.5173 9.69483 13.5173C8.96431 13.5173 8.3019 13.6597 7.70758 13.9445C7.12564 14.2169 6.63037 14.5883 6.22178 15.0588C5.82557 15.5293 5.50983 16.0679 5.27458 16.6747C5.05171 17.2814 4.94028 17.9128 4.94028 18.569Z" fill="#FFFBED"/>
        <path d="M22.7344 33.6138H38.4736" stroke="#FF3C00" stroke-width="4.372"/>
        <path d="M20.5156 18.3927C20.5156 17.0778 20.7637 15.8312 21.2599 14.6527C21.7561 13.4619 22.4383 12.4385 23.3066 11.5826C24.1874 10.7143 25.2293 10.0259 26.4326 9.51727C27.6358 9.00869 28.9383 8.75439 30.34 8.75439C31.7417 8.75439 33.0442 9.00869 34.2474 9.51727C35.4506 10.0259 36.4926 10.7143 37.3733 11.5826C38.254 12.4385 38.9363 13.4619 39.4201 14.6527C39.9162 15.8312 40.1643 17.0778 40.1643 18.3927C40.1643 19.7448 39.9162 20.9976 39.4201 22.1512C38.9363 23.3049 38.254 24.322 37.3733 25.2027C36.4926 26.0835 35.4506 26.7719 34.2474 27.2681C33.0442 27.7519 31.7417 27.9937 30.34 27.9937C28.9383 27.9937 27.6358 27.7519 26.4326 27.2681C25.2293 26.7719 24.1874 26.0835 23.3066 25.2027C22.4383 24.322 21.7561 23.3049 21.2599 22.1512C20.7637 20.9976 20.5156 19.7448 20.5156 18.3927ZM25.465 18.3927C25.465 19.0749 25.5829 19.7262 25.8185 20.3464C26.0666 20.9542 26.3954 21.4876 26.8047 21.9466C27.2265 22.4055 27.735 22.7715 28.3305 23.0444C28.9383 23.3049 29.6081 23.4351 30.34 23.4351C31.047 23.4351 31.7045 23.3049 32.3123 23.0444C32.9325 22.7715 33.4473 22.4055 33.8566 21.9466C34.2784 21.4876 34.6071 20.9542 34.8428 20.3464C35.0909 19.7386 35.2149 19.0873 35.2149 18.3927C35.2149 17.7104 35.0909 17.0592 34.8428 16.439C34.6071 15.8187 34.2784 15.2792 33.8566 14.8202C33.4473 14.3612 32.9325 14.0015 32.3123 13.741C31.7045 13.4681 31.047 13.3316 30.34 13.3316C29.6081 13.3316 28.9383 13.4681 28.3305 13.741C27.735 14.0015 27.2265 14.3612 26.8047 14.8202C26.3954 15.2792 26.0666 15.8187 25.8185 16.439C25.5829 17.0592 25.465 17.7104 25.465 18.3927Z" fill="#FFFBED"/>
      </svg>
      <span class="pill">{pill}</span>
    </div>
    <h1>LEDMap Cam</h1>
    <p>{subtitle}</p>
    {cta_html}
    <div class="steps">
      {steps_html}
    </div>
    <div class="foot">
      <span>Run Good · Look Good · Feel Good</span>
      <a href="{switch_href}">{switch_label}</a>
    </div>
  </div>
</body>
</html>"""


# ── Live WebSocket ──────────────────────────────────────────────────────────

async def _accept_studio_socket(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    if origin:
        ws_scheme = (
            ws.headers.get("x-forwarded-proto")
            or ("https" if ws.url.scheme == "wss" else "http")
        ).split(",")[0].strip().lower()
        if not _same_origin(origin, ws.headers.get("host", ""), expected_scheme=ws_scheme):
            await ws.close(code=1008)
            return False
    await ws.accept()
    return True


@app.websocket("/ws/acoustic")
async def acoustic_visualization(ws: WebSocket, compact: bool = False):
    if not await _accept_studio_socket(ws):
        return
    try:
        while True:
            status = state.acoustic.status()
            if compact:
                status["marks"] = []
                status["mics"] = [{k: mic[k] for k in ("online", "activity")} for mic in status["mics"]]
            await ws.send_json(status)
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=.1 if state.project.acoustic.enabled and not compact else 1.)
            except TimeoutError:
                continue
            await ws.close(code=1008)
            return
    except (WebSocketDisconnect, OSError):
        pass


@app.websocket("/ws/audio")
async def audio_visualization(ws: WebSocket):
    """Only source levels and onset markers, never microphone or PCM data."""
    if not await _accept_studio_socket(ws):
        return
    audio = state.audio
    last, uid = -1., ""
    try:
        while True:
            if uid != audio.uid:
                last, uid = -1., audio.uid
            samples = [row for row in audio.trace if row[0] > last]
            if samples:
                last = samples[-1][0]
            now = time.monotonic()
            await ws.send_text(json.dumps(dict(uid=uid, now=now, delay_ms=audio.delay_ms,
                                               trim_ms=audio.profile.trim_ms, bpm=audio.envelope.bpm(now),
                                               samples=[row[:4] for row in samples],
                                               motion=[row[4:] for row in samples])))
            # Keep visualization traffic independent of effect_state and RGB mirroring.
            try:
                message = await asyncio.wait_for(ws.receive_text(), timeout=0.04)
            except TimeoutError:
                continue
            if message == "ping":
                await ws.send_text(json.dumps(dict(pong=True, now=time.monotonic())))
            else:
                await ws.close(code=1008)
                return
    except (WebSocketDisconnect, OSError):
        pass


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    if not await _accept_studio_socket(ws):
        return
    state.ws_clients.add(ws)
    try:
        # Immediately hydrate new or reconnecting tabs with live scan, effect, and shared UI settings
        await ws.send_text(
            json.dumps(
                {
                    "type": "sync_status",
                    "scanning": state.scanning,
                    "scan_progress": state.scan_progress,
                    "paint_holding": state.paint_holding,
                    "server_boot_id": state.server_boot_id,
                }
            )
        )
        await ws.send_text(
            json.dumps({"type": "effect_state", "state": state.engine.state_dict()})
        )
        await ws.send_text(
            json.dumps({"type": "ui_settings", "settings": state.studio_settings.model_dump()})
        )
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.ws_clients.discard(ws)
    except Exception:
        state.ws_clients.discard(ws)


# ── Serve Built Studio UI on :8780 (single-port LAN / Tailnet access) ──────

WEB_DIST_DIR = REPO_ROOT / "web" / "dist"
if WEB_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIST_DIR), html=True), name="web_studio")
