"""Dedicated real-time 60-120 FPS 3D effect render thread feeding DDPStreamer + decoupled WS mirror."""
from __future__ import annotations

import asyncio
import base64
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np

from ledmap.engine.effects import BUILTIN_EFFECTS, EffectContext, load_custom_effects
from ledmap.models import LEDDescriptor, Map3DResult, WLEDController, led_table_capacity
from ledmap.wled.ddp import (
    DDPStreamer,
    estimate_controller_bus_latch_s,
    estimate_controller_sync_fps,
)

MODE_FADE_S = 2.0  # length of the dissolve into a newly started or hot-reloaded mode
SILENCE = (0.0, 0.0, 0.0)


def _editing(eid: str, params: dict[str, Any]) -> bool:
    return bool(
        (eid == "plane_corridor" and params.get("preview_planes"))
        or (eid == "group_show" and params.get("preview_group_id") and params.get("preview_mode") in ("planes", "paint"))
    )


def _motion_scale(audio: tuple[float, ...]) -> float:
    # All modes, including imported shaders using only t or ctx.dt, ride the beat.
    beat = audio[3] if len(audio) >= 6 else 0.
    # Reserve the extra travel for the crest of strong hits.
    accent = 3.5 * max(0., min(beat, 1.) - 0.5) ** 1.5 + 1.6 * max(0., beat - 1.)
    return 1.0 + 0.12 * audio[0] + 0.06 * audio[1] + 0.65 * beat + accent


class EffectEngine:
    def __init__(self, ddp: DDPStreamer, custom_dir: Path | None = None, scene_effects_dir: Path | None = None) -> None:
        self.ddp = ddp
        self.audio_source: Callable[[float, float], tuple[float, ...]] | None = None
        self.acoustic_source: Callable[[], tuple[np.ndarray, float] | None] | None = None
        self.custom_dir = custom_dir
        self.scene_effects_dir = scene_effects_dir
        self.scene_name: str = ""
        self.running = False
        self.effect_id = "sweep_plane"
        self.fps = 60.0
        self.sync_fps = True  # Auto-cap stream FPS to slowest active controller's safe bus/Wi-Fi ceiling
        self.sync_latch = True  # Phase-align DDP_PUSH so short & long WS2812B strips visually latch together
        self.mode_fade = True  # Dissolve from the last frame sent into a new mode over MODE_FADE_S
        self.brightness = 0.75
        self.master_speed = 1.0
        self.params: dict[str, Any] = dict(BUILTIN_EFFECTS["sweep_plane"]["defaults"])
        self._last_rgb: np.ndarray | None = None  # last frame sent, kept across stop and start

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._ws_task: asyncio.Task[None] | None = None

        self._controllers: list[WLEDController] = []
        self._led_table: list[LEDDescriptor] = []
        self._xyz = np.zeros((0, 3), dtype=np.float32)
        self._mapped_mask = np.zeros(0, dtype=bool)
        self._rgb_capacity: int = 0
        self._ctx_template: EffectContext = EffectContext()
        self._effect_states: dict[str, dict[str, Any]] = {}
        self._on_frame: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self._on_frame_bytes: Callable[[bytes], Awaitable[None]] | None = None
        self._has_ws_clients: Callable[[], bool] | None = None
        self._recommended_fps: float = 60.0
        self._bottleneck_controller: str = ""
        self._max_bus_latch_ms: float = 0.0

        # Cached custom & per-scene effects (reloaded only when file mtimes change)
        self._custom_cache: dict[str, dict[str, Any]] = {}
        self._custom_sig: tuple[tuple[str, int], ...] = ()
        self._custom_errors: dict[str, str] = {}
        self._scene_cache: dict[str, dict[str, Any]] = {}
        self._scene_sig: tuple[tuple[str, int], ...] | None = None
        self._scene_errors: dict[str, str] = {}
        self._runtime_errors: dict[str, str] = {}
        self._last_custom_check = 0.0

        # Simulation mode & deterministic playback clock controls
        self.simulation_mode: bool = False
        self._paused: bool = False
        self._pending_step_dt: float = 0.0
        self._reset_phase_req: bool = False
        self._phase_t: float = 0.0

        # Lock-free latest-frame slot for browser WebSocket mirroring
        self._latest_rgb: bytes | None = None
        self._latest_count: int = 0
        self._latest_seq: int = 0

        # Live performance telemetry
        self._actual_fps: float = 0.0
        self._render_ms: float = 0.0
        self._jitter_ms: float = 0.0
        self._frames_sent: int = 0

    @staticmethod
    def _dir_sig(d: Path | None) -> tuple[tuple[str, int], ...]:
        if not d or not d.exists():
            return ()
        try:
            return tuple(
                (f"{d}:{p.name}", p.stat().st_mtime_ns)
                for p in sorted(d.glob("*.py"))
                if not p.name.startswith("_")
            )
        except OSError:
            return ()

    def _get_custom_effects(self, force: bool = False) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        now = time.monotonic()
        if not force and (now - self._last_custom_check) < 0.5:
            return self._scene_cache, self._custom_cache
        self._last_custom_check = now

        c_sig = self._dir_sig(self.custom_dir)
        # UI refreshes force an immediate file check. Recompiling unchanged modes
        # would reset their animation state and stall the audio reader.
        if c_sig != self._custom_sig:
            c_errs: dict[str, str] = {}
            self._custom_cache = (
                load_custom_effects(self.custom_dir, scope="custom", errors_out=c_errs)
                if self.custom_dir
                else {}
            )
            self._custom_sig = c_sig
            self._custom_errors = c_errs
            for eid in list(self._effect_states.keys()):
                if eid.startswith("custom:"):
                    self._effect_states.pop(eid, None)
            for eid in list(self._runtime_errors.keys()):
                if eid.startswith("custom:"):
                    self._runtime_errors.pop(eid, None)

        s_sig = self._dir_sig(self.scene_effects_dir)
        if s_sig != self._scene_sig:
            s_errs: dict[str, str] = {}
            self._scene_cache = (
                load_custom_effects(self.scene_effects_dir, scope="scene", errors_out=s_errs)
                if self.scene_effects_dir
                else {}
            )
            self._scene_sig = s_sig
            self._scene_errors = s_errs
            for eid in list(self._effect_states.keys()):
                if eid.startswith("scene:"):
                    self._effect_states.pop(eid, None)
            for eid in list(self._runtime_errors.keys()):
                if eid.startswith("scene:"):
                    self._runtime_errors.pop(eid, None)

        return self._scene_cache, self._custom_cache

    def _all_effects(self, force_custom: bool = False) -> dict[str, dict[str, Any]]:
        scene_effs, custom_effs = self._get_custom_effects(force=force_custom)
        # Order: per-scene custom modes first, then global custom modes, then built-ins
        effs: dict[str, dict[str, Any]] = {}
        effs.update(scene_effs)
        effs.update(custom_effs)
        effs.update(BUILTIN_EFFECTS)
        return effs

    def list_effects(self) -> list[dict[str, Any]]:
        all_eff = self._all_effects(force_custom=True)
        out: list[dict[str, Any]] = []
        for e in all_eff.values():
            item: dict[str, Any] = {
                "id": e["id"],
                "name": e["name"],
                "description": e["description"],
                "defaults": e["defaults"],
                "scope": e.get("scope", "builtin"),
            }
            if e.get("source_filename"):
                item["source_filename"] = e["source_filename"]
            if e.get("source_path"):
                item["source_path"] = e["source_path"]
            out.append(item)
        return out

    def effect_errors(self) -> dict[str, str]:
        with self._lock:
            errs = dict(self._custom_errors)
            errs.update(self._scene_errors)
            errs.update(self._runtime_errors)
            return errs

    def sim_control(self, action: str, step_dt: float = 1.0 / 30.0) -> dict[str, Any]:
        """Control simulation playback clock: pause, resume, step, or reset t=0."""
        act = action.strip().lower()
        with self._lock:
            if act == "pause":
                self._paused = True
            elif act == "resume":
                self._paused = False
            elif act == "step":
                self._paused = True
                self._pending_step_dt += max(0.001, min(1.0, float(step_dt)))
            elif act == "reset":
                self._reset_phase_req = True
                self._pending_step_dt = 0.0
                self._phase_t = 0.0
                self._effect_states.pop(self.effect_id, None)
            else:
                raise ValueError(f"Unsupported sim_control action: {action}")
        return self.state_dict()

    def set_groups(self, groups: list[dict[str, Any]]) -> None:
        """Hot-update active scene LED groups without resetting running animation states."""
        with self._lock:
            self._ctx_template.groups = [dict(g) for g in groups]

    def set_scene(
        self,
        controllers: list[WLEDController],
        led_table: list[LEDDescriptor],
        map_3d: Map3DResult | None,
        *,
        scene_name: str | None = None,
        scene_effects_dir: Path | None = None,
        groups: list[dict[str, Any]] | None = None,
        simulation_mode: bool | None = None,
    ) -> None:
        ctrls = list(controllers)
        table = list(led_table)
        n = led_table_capacity(table)
        desc_by_gid = {int(d.global_id): d for d in table if int(d.global_id) >= 0}
        active_ctrl_ids = {c.id for c in ctrls}
        xyz = np.zeros((n, 3), dtype=np.float32)
        mask = np.zeros(n, dtype=bool)
        if map_3d:
            for led in map_3d.leds:
                if (
                    0 <= led.global_id < n
                    and led.source in ("measured", "interpolated")
                    and (not active_ctrl_ids or led.controller_id in active_ctrl_ids)
                ):
                    xyz[led.global_id] = (led.x, led.y, led.z)
                    mask[led.global_id] = True

        # Build aligned EffectContext arrays for mapped LEDs (or present table global_ids when unmapped)
        if np.any(mask):
            use_idx = np.flatnonzero(mask)
            ctx_xyz = xyz[use_idx]
        else:
            use_idx = np.array(sorted(desc_by_gid.keys()), dtype=np.int32)
            ctx_xyz = np.zeros((len(use_idx), 3), dtype=np.float32)
            if len(use_idx) > 0:
                ctx_xyz[:, 0] = np.linspace(-1.0, 1.0, len(use_idx))
        ctx_cids = [desc_by_gid[int(g)].controller_id if int(g) in desc_by_gid else "" for g in use_idx]
        ctx_cnames = [desc_by_gid[int(g)].controller_name if int(g) in desc_by_gid else "" for g in use_idx]
        ctx_lidx = np.array([desc_by_gid[int(g)].led_index if int(g) in desc_by_gid else 0 for g in use_idx], dtype=np.int32)
        ctx_gids = np.array([int(g) for g in use_idx], dtype=np.int32)
        masks_by_name: dict[str, np.ndarray] = {}
        masks_by_id: dict[str, np.ndarray] = {}
        for cname in set(ctx_cnames):
            masks_by_name[cname] = np.array([x == cname for x in ctx_cnames], dtype=bool)
        for cid in set(ctx_cids):
            masks_by_id[cid] = np.array([x == cid for x in ctx_cids], dtype=bool)
        bus_lengths = {c.id: list(c.bus_lengths or ([c.led_count] if c.led_count > 0 else [])) for c in ctrls}
        ctx_template = EffectContext(
            scene_name=scene_name if scene_name is not None else self.scene_name,
            xyz=ctx_xyz,
            controller_ids=ctx_cids,
            controller_names=ctx_cnames,
            led_indices=ctx_lidx,
            global_ids=ctx_gids,
            bus_lengths=bus_lengths,
            masks_by_name=masks_by_name,
            masks_by_id=masks_by_id,
            groups=[dict(g) for g in groups] if groups is not None else list(self._ctx_template.groups),
        )
        if len(ctx_xyz):
            # Overlapping low, middle and high regions, along the widest axis for flat strips.
            span = np.ptp(ctx_xyz, axis=0)
            axis = 1 if span[1] > 0.05 * span.max() else int(span.argmax())
            coord = ctx_xyz[:, axis]
            h = (coord - coord.min()) / span[axis] if span[axis] else np.full_like(coord, 0.5)
            ctx_template.audio_weights = 0.1 + 0.7 * np.column_stack(
                ((1 - h) ** 2, 2 * h * (1 - h), h ** 2)
            )

        sim_active = self.simulation_mode if simulation_mode is None else bool(simulation_mode)
        # Compute safe fleet-wide sync FPS ceiling & longest WS2812B bus latch time
        active_cids = {d.controller_id for d in table}
        active_ctrls = [
            c for c in ctrls
            if (sim_active or c.online) and c.led_count > 0 and (not active_cids or c.id in active_cids)
        ]
        rec_fps = 60.0
        bottleneck_name = ""
        max_latch_ms = 0.0
        for c in active_ctrls:
            c_fps = estimate_controller_sync_fps(c)
            latch_ms = estimate_controller_bus_latch_s(c) * 1000.0
            if latch_ms > max_latch_ms:
                max_latch_ms = latch_ms
            if c_fps < rec_fps or (c_fps == rec_fps and not bottleneck_name):
                rec_fps = c_fps
                bottleneck_name = c.name

        with self._lock:
            if scene_name is not None:
                self.scene_name = scene_name
            if scene_effects_dir is not None and scene_effects_dir != self.scene_effects_dir:
                self.scene_effects_dir = scene_effects_dir
                self._scene_sig = None
                self._scene_cache = {}
            self.simulation_mode = sim_active
            self._controllers = ctrls
            self._led_table = table
            self._rgb_capacity = n
            self._xyz = xyz
            self._mapped_mask = mask
            self._ctx_template = ctx_template
            self._effect_states.clear()
            self._recommended_fps = rec_fps
            self._bottleneck_controller = bottleneck_name
            self._max_bus_latch_ms = round(max_latch_ms, 1)
            if not sim_active and ctrls and table:
                self.ddp.prepare_layout(ctrls, table)

    def _effective_fps_locked(self) -> float:
        if self.sync_fps:
            return min(self.fps, self._recommended_fps)
        return self.fps

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            eff_fps = self._effective_fps_locked()
            errs = dict(self._custom_errors)
            errs.update(self._scene_errors)
            errs.update(self._runtime_errors)
            return {
                "running": self.running,
                "effect_id": self.effect_id,
                "fps": self.fps,
                "effective_fps": round(eff_fps, 1),
                "recommended_fps": round(self._recommended_fps, 1),
                "sync_fps": self.sync_fps,
                "sync_latch": self.sync_latch,
                "mode_fade": self.mode_fade,
                "bottleneck_controller": self._bottleneck_controller,
                "max_bus_latch_ms": self._max_bus_latch_ms,
                "brightness": self.brightness,
                "master_speed": self.master_speed,
                "params": dict(self.params),
                "actual_fps": round(self._actual_fps, 1) if self.running else 0.0,
                "render_ms": round(self._render_ms, 2) if self.running else 0.0,
                "jitter_ms": round(self._jitter_ms, 2) if self.running else 0.0,
                "frames_sent": self._frames_sent,
                "simulation_mode": bool(self.simulation_mode),
                "paused": bool(self._paused),
                "phase_t": round(self._phase_t, 3),
                "effect_errors": errs,
            }

    def update_live(
        self,
        effect_id: str | None = None,
        fps: float | None = None,
        brightness: float | None = None,
        params: dict[str, Any] | None = None,
        sync_fps: bool | None = None,
        sync_latch: bool | None = None,
        mode_fade: bool | None = None,
        master_speed: float | None = None,
    ) -> None:
        with self._lock:
            if effect_id is not None:
                self.effect_id = effect_id
            if fps is not None:
                self.fps = max(5.0, min(120.0, float(fps)))
            if brightness is not None:
                self.brightness = max(0.05, min(1.0, float(brightness)))
            if master_speed is not None:
                self.master_speed = master_speed
            if params is not None:
                self.params.update(params)
            if sync_fps is not None:
                self.sync_fps = bool(sync_fps)
            if sync_latch is not None:
                self.sync_latch = bool(sync_latch)
            if mode_fade is not None:
                self.mode_fade = bool(mode_fade)

    async def start(
        self,
        effect_id: str | None = None,
        fps: float | None = None,
        brightness: float | None = None,
        params: dict[str, Any] | None = None,
        on_frame: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_frame_bytes: Callable[[bytes], Awaitable[None]] | None = None,
        has_ws_clients: Callable[[], bool] | None = None,
        sync_fps: bool | None = None,
        sync_latch: bool | None = None,
        mode_fade: bool | None = None,
        master_speed: float | None = None,
    ) -> None:
        effs = self._all_effects(force_custom=True) if effect_id is not None else None
        with self._lock:
            if effect_id is not None:
                self.effect_id = effect_id
                if effs and effect_id in effs and params is None:
                    self.params = dict(effs[effect_id]["defaults"])
            if fps is not None:
                self.fps = max(5.0, min(120.0, float(fps)))
            if brightness is not None:
                self.brightness = max(0.05, min(1.0, float(brightness)))
            if master_speed is not None:
                self.master_speed = master_speed
            if params is not None:
                self.params.update(params)
            if sync_fps is not None:
                self.sync_fps = bool(sync_fps)
            if sync_latch is not None:
                self.sync_latch = bool(sync_latch)
            if mode_fade is not None:
                self.mode_fade = bool(mode_fade)
            if on_frame is not None:
                self._on_frame = on_frame
            if on_frame_bytes is not None:
                self._on_frame_bytes = on_frame_bytes
            if has_ws_clients is not None:
                self._has_ws_clients = has_ws_clients

        if self.running and self._thread and self._thread.is_alive():
            return

        self._stop_evt.clear()
        self.running = True
        self._thread = threading.Thread(target=self._rt_thread_loop, name="ddp-rt", daemon=True)
        self._thread.start()
        if self._ws_task is None or self._ws_task.done():
            self._ws_task = asyncio.create_task(self._ws_mirror_loop())

    async def stop(self, blackout: bool = False) -> None:
        self.running = False
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            await asyncio.to_thread(self._thread.join, 1.5)
        self._thread = None
        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
        self._ws_task = None
        with self._lock:
            self._actual_fps = 0.0
            self._render_ms = 0.0
            self._jitter_ms = 0.0
            ctrls = list(self._controllers)
        if blackout:
            self._last_rgb = None  # the next start fades in from black
        if blackout and ctrls and not self.simulation_mode:
            self.ddp.blackout(ctrls)

    def _sample_audio(
        self, eid: str, params: dict[str, Any], latency_ms: float,
        frozen: tuple[float, ...] | None = None,
    ) -> tuple[float, ...]:
        params.pop("_audio", None)
        params.pop("_music", None)
        params.pop("_music_tail", None)
        source = self.audio_source
        if source is None or _editing(eid, params):
            return SILENCE
        try:
            audio = frozen if frozen is not None else source(time.monotonic(), latency_ms)
            if len(audio) not in (3, 6, 9) or not all(0.0 <= band <= 1.0 for band in audio[:3]):
                return SILENCE
            if not all(0.0 <= band <= 1.5 for band in audio[3:]):
                return SILENCE
        except Exception:
            # An unavailable capture service must never interrupt DDP.
            return SILENCE
        if any(audio):
            params["_audio"] = audio[:3]
            if len(audio) >= 6:
                params["_music"] = audio[3:6]
            if len(audio) == 9:
                params["_music_tail"] = audio[6:]
        return audio

    def _sample_activity(
        self, eid: str, params: dict[str, Any], capacity: int, gids: np.ndarray,
        *, dt: float = 0., paused: bool = False, previous: np.ndarray | None = None,
    ) -> np.ndarray | None:
        params.pop("_activity", None)
        source = self.acoustic_source
        if source is None or _editing(eid, params):
            return None
        if paused:
            if previous is not None:
                params["_activity"] = previous
            return previous
        try:
            sample = source()
            if sample is None:
                return None
            field, strength = sample
            if field.shape != (capacity,) or not 0.0 < strength <= 1.0:
                return None
            activity = field[gids] * np.float32(strength)
            if not np.isfinite(activity).all():
                return None
            activity = np.clip(activity, 0.0, 1.0)
            if previous is not None:
                # Bridge the 25 Hz sensor clock to the faster LED refresh.
                activity += (previous - activity) * np.float32(np.exp(-dt / 0.025))
            params["_activity"] = activity
            return activity
        except Exception:
            # Receiver restarts and stale scene snapshots must never interrupt DDP.
            return None

    def _invoke_effect(
        self,
        eff: dict[str, Any],
        pts: np.ndarray,
        t: float,
        params: dict[str, Any],
        ctx_template: EffectContext,
        dt: float,
        all_effects: dict[str, dict[str, Any]] | None = None,
    ) -> np.ndarray:
        audio = params.get("_audio")
        activity = params.get("_activity")
        if eff.get("wants_ctx"):
            eid = str(eff["id"])
            st = self._effect_states.setdefault(eid, {})
            ctx = EffectContext(
                scene_name=ctx_template.scene_name,
                xyz=pts,
                controller_ids=ctx_template.controller_ids,
                controller_names=ctx_template.controller_names,
                led_indices=ctx_template.led_indices,
                global_ids=ctx_template.global_ids,
                bus_lengths=ctx_template.bus_lengths,
                masks_by_name=ctx_template.masks_by_name,
                masks_by_id=ctx_template.masks_by_id,
                groups=ctx_template.groups,
                available_effects=all_effects or {},
                state=st,
                dt=dt,
            )
            rgb = eff["fn"](pts, t, params, ctx)
        else:
            rgb = eff["fn"](pts, t, params)
        if audio is not None and ctx_template.audio_weights is not None:
            # Lift midtones while rolling off highlights, preserving hue and exact black.
            amount = ctx_template.audio_weights @ np.asarray(audio, dtype=np.float32)
            peak = np.max(rgb, axis=1).astype(np.float32)
            rgb = rgb * (1.0 + amount * (0.24 - (0.28 / 255.0) * peak))[:, None]
        if activity is not None and np.any(activity):
            # Apply once after group compositing. A shared channel gain keeps black off and hue intact.
            peak = np.maximum(np.maximum(rgb[:, 0], rgb[:, 1]), rgb[:, 2])
            rgb = rgb * (1.0 + activity * (1.0 - peak * np.float32(1 / 255.0)))[:, None]
        if (audio is not None or activity is not None) and not params.get("_float32"):
            rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        return rgb

    def render_once(self, t: float, dt: float = 0.033) -> np.ndarray:
        with self._lock:
            n = self._rgb_capacity
            xyz = self._xyz
            mask = self._mapped_mask
            ctx_template = self._ctx_template
            eid = self.effect_id
            params = dict(self.params)
            master_speed = self.master_speed
        if n == 0:
            return np.zeros((0, 3), dtype=np.uint8)
        t *= master_speed
        dt *= master_speed * _motion_scale(self._sample_audio(eid, params, 0.0))
        self._sample_activity(eid, params, n, ctx_template.global_ids)
        effs = self._all_effects(force_custom=False)
        eff = effs.get(eid, BUILTIN_EFFECTS["sweep_plane"])
        rgb = np.zeros((n, 3), dtype=np.uint8)
        if np.any(mask):
            rgb[mask] = self._invoke_effect(eff, xyz[mask], t, params, ctx_template, dt, effs)
        elif len(ctx_template.global_ids) > 0:
            gids = ctx_template.global_ids
            synth = np.zeros((len(gids), 3), dtype=np.float32)
            synth[:, 0] = np.linspace(-1.0, 1.0, len(gids))
            rgb[gids] = self._invoke_effect(eff, synth, t, params, ctx_template, dt, effs)
        return rgb

    def _rt_thread_loop(self) -> None:
        """Dedicated OS thread: monotonic deadline pacing + continuous integrated phase clock + UDP DDP."""
        t0 = time.perf_counter()
        next_t = t0
        last_frame_t = t0
        phase_t = 0.0
        intervals: deque[float] = deque(maxlen=60)
        render_times: deque[float] = deque(maxlen=60)
        last_stat_t = t0
        rgb_buf: np.ndarray | None = None
        prev_fn: Any = None
        fade_from: np.ndarray | None = None
        fade_t0: float | None = None
        audio = SILENCE
        activity = None
        activity_context = None
        pre_push_ms = 0.0

        while not self._stop_evt.is_set():
            frame_start = time.perf_counter()
            dt_phase = max(0.0, min(0.25, frame_start - last_frame_t))

            with self._lock:
                ctrls = self._controllers
                table = self._led_table
                n = self._rgb_capacity
                xyz = self._xyz
                mask = self._mapped_mask
                ctx_template = self._ctx_template
                eid = self.effect_id
                params = dict(self.params)
                brightness = self.brightness
                master_speed = self.master_speed
                target_fps = self._effective_fps_locked()
                sync_fps = self.sync_fps
                sync_latch = self.sync_latch
                mode_fade = self.mode_fade
                sim_mode = self.simulation_mode
                latch_ms = self._max_bus_latch_ms
                paused = self._paused
                step_dt = self._pending_step_dt
                self._pending_step_dt = 0.0
                reset_req = self._reset_phase_req
                self._reset_phase_req = False

            if reset_req:
                phase_t = 0.0
                audio = SILENCE
                activity = None

            # Integrate continuous phase so dragging the Speed slider smoothly accelerates/decelerates
            # without phase-teleporting t * speed by dozens of seconds!
            try:
                speed_mult = float(params.get("speed", 1.0))
            except (TypeError, ValueError):
                speed_mult = 1.0
            audio = self._sample_audio(
                eid, params, 0.0 if sim_mode else pre_push_ms + latch_ms, audio if paused else None
            )
            activity = self._sample_activity(
                eid, params, n, ctx_template.global_ids, dt=dt_phase, paused=paused,
                previous=activity if activity_context is ctx_template else None,
            )
            activity_context = ctx_template
            dt_scaled = (step_dt if paused else dt_phase) * master_speed * speed_mult * _motion_scale(audio)
            phase_t += dt_scaled
            render_params = dict(params)
            render_params["speed"] = 1.0
            render_params["_float32"] = True

            period = 1.0 / max(target_fps, 5.0)
            work_ms = 0.0
            if n > 0:
                effs = self._all_effects(force_custom=False)
                eff = effs.get(eid, BUILTIN_EFFECTS["sweep_plane"])
                if eff["fn"] is not prev_fn:  # a new mode, or a hot reload of this one
                    prev_fn = eff["fn"]
                    last = self._last_rgb
                    if mode_fade:
                        from_last = last is not None and last.shape == (n, 3)
                        fade_from = last.copy() if from_last else np.zeros((n, 3), dtype=np.float32)
                        fade_t0 = None
                if rgb_buf is None or rgb_buf.shape[0] != n:
                    rgb_buf = np.zeros((n, 3), dtype=np.float32)
                else:
                    rgb_buf.fill(0.0)
                rgb = rgb_buf
                try:
                    if np.any(mask):
                        rgb[mask] = self._invoke_effect(eff, xyz[mask], phase_t, render_params, ctx_template, dt_scaled, effs)
                    elif len(ctx_template.global_ids) > 0:
                        gids = ctx_template.global_ids
                        synth = np.zeros((len(gids), 3), dtype=np.float32)
                        synth[:, 0] = np.linspace(-1.0, 1.0, len(gids))
                        rgb[gids] = self._invoke_effect(eff, synth, phase_t, render_params, ctx_template, dt_scaled, effs).astype(np.float32, copy=False)
                    if eid in self._runtime_errors:
                        with self._lock:
                            self._runtime_errors.pop(eid, None)
                except Exception:
                    rgb.fill(0.0)
                    tb = traceback.format_exc(limit=4).strip()[-1200:]
                    with self._lock:
                        self._runtime_errors[eid] = tb

                if fade_from is not None:
                    # shortcut: the old mode is held as a still frame, so a fade costs one blend and no second
                    # render. Render both modes during the fade if the still start ever shows.
                    if fade_t0 is None:
                        fade_t0 = time.perf_counter()  # after the new mode's first frame, which may be slow
                    a = max(0.0, (frame_start - fade_t0) / MODE_FADE_S)
                    if a >= 1.0 or not mode_fade or fade_from.shape != rgb.shape:
                        fade_from = None
                    else:
                        rgb += (fade_from - rgb) * np.float32(1.0 - a * a * (3.0 - 2.0 * a))
                self._last_rgb = rgb

                render_s = time.perf_counter() - frame_start
                work_ms = render_s * 1000.0
                if not sim_mode:
                    # Use idle inter-frame budget for paced pre-load + WS2812B bus-latch alignment
                    send_budget_s = max(0.0, period - render_s - 0.0025)
                    self.ddp.send_global_frame(
                        ctrls,
                        table,
                        rgb,
                        brightness=brightness,
                        sync_latch=sync_latch,
                        frame_budget_s=send_budget_s,
                        stop_evt=self._stop_evt,
                        dither=True,
                        bus_guard=not sync_fps,
                    )
                    # First PUSH already includes shader, dither and packet preload time.
                    push_start = getattr(self.ddp, "last_push_start", 0.0)
                    if push_start >= frame_start:
                        pre_push_ms += 0.1 * (min(period, push_start - frame_start) * 1000.0 - pre_push_ms)

                # Only copy RGB bytes for the browser mirror when a WebSocket client is actually connected
                has_ws = self._has_ws_clients
                if has_ws is None or has_ws():
                    preview_rgb = rgb * np.float32(brightness) if brightness < 1.0 else rgb
                    raw_bytes = np.clip(np.rint(preview_rgb), 0.0, 255.0).astype(np.uint8).tobytes()
                else:
                    raw_bytes = None
                with self._lock:
                    self._phase_t = phase_t
                    if raw_bytes is not None:
                        self._latest_rgb = raw_bytes
                        self._latest_count = n
                        self._latest_seq += 1
                    self._frames_sent += 1

            render_times.append(work_ms)
            dt = frame_start - last_frame_t
            last_frame_t = frame_start
            if 0.0005 < dt < 1.0:
                intervals.append(dt)

            if (frame_start - last_stat_t) >= 0.35 and len(intervals) >= 3:
                last_stat_t = frame_start
                arr_dt = np.fromiter(intervals, dtype=np.float64)
                mean_dt = float(np.mean(arr_dt))
                std_ms = float(np.std(arr_dt) * 1000.0)
                med_work = float(np.median(render_times))
                with self._lock:
                    self._actual_fps = (1.0 / mean_dt) if mean_dt > 0 else 0.0
                    self._jitter_ms = std_ms
                    self._render_ms = med_work

            next_t += period
            now = time.perf_counter()
            if next_t < now - period:
                next_t = now + period

            remaining = next_t - now
            if remaining > 0.0018:
                # Wake ~1.2 ms early then spin-finish for sub-millisecond frame pacing
                self._stop_evt.wait(remaining - 0.0012)
            while not self._stop_evt.is_set() and time.perf_counter() < next_t:
                pass

    async def _ws_mirror_loop(self) -> None:
        """Mirror the latest RGB frame to browser Three.js clients at ~15 FPS via raw binary WS frames."""
        last_sent_seq = -1
        while self.running:
            await asyncio.sleep(0.033 if self.simulation_mode else 0.066)
            has_ws = self._has_ws_clients
            if has_ws is not None and not has_ws():
                continue
            with self._lock:
                seq = self._latest_seq
                raw = self._latest_rgb
                count = self._latest_count
                cb_bytes = self._on_frame_bytes
                cb = self._on_frame
            if raw is None or seq == last_sent_seq:
                continue
            last_sent_seq = seq
            if cb_bytes is not None:
                try:
                    await asyncio.wait_for(cb_bytes(raw), timeout=0.05)
                except Exception:
                    pass
            elif cb is not None:
                b64 = base64.b64encode(raw).decode("ascii")
                try:
                    await asyncio.wait_for(
                        cb({"type": "live_rgb", "rgb_b64": b64, "count": count}),
                        timeout=0.05,
                    )
                except Exception:
                    pass
