"""High-speed multi-controller DDP (Distributed Display Protocol, UDP :4048) streamer.

Optimized for synchronized, low-jitter multi-ESP32 Wi-Fi streaming:
- Precomputes per-controller NumPy scatter indices & reusable packet bytearrays once per scene.
- Uses default Best-Effort IP_TOS (0x00) instead of WMM AC_VI/AC_VO (0xA0), which disables or
  throttles 802.11n/ax A-MPDU aggregation on 2.4 GHz APs and causes severe latency spikes on
  multi-controller ESP32 fleets (especially single-core ESP32-C3 nodes).
- Two-phase transmission: pre-loads all non-PUSH data chunks with micro-pacing to avoid 2.4 GHz
  AP / LwIP RX queue bursts, then fires final DDP_PUSH latch packets with optional WS2812B
  bus-latch lead compensation so short and long strips visually latch at the same instant.
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ledmap.models import LEDDescriptor, WLEDController

logger = logging.getLogger("ledmap.wled.ddp")

DDP_PORT = 4048
DDP_MAX_LEDS_PER_PACKET = 480  # 480 * 3 = 1440 bytes (fits cleanly in 1500 MTU)
DDP_VER1 = 0x40
DDP_PUSH = 0x01
DDP_TYPE_RGB = 0x01
DDP_IP_TOS = 0x00  # Best-Effort (AC_BE): preserves 802.11 A-MPDU aggregation & fair 2.4 GHz airtime
DDP_DEFAULT_PACE_US = 300.0  # Inter-packet micro-pacing for multi-packet pre-load chunks
DDP_PUSH_SPACING_US = 200.0  # Tiny spacing between concurrent PUSH packets to prevent AP queue drops


def estimate_controller_bus_latch_s(ctrl: WLEDController) -> float:
    """Physical 800 kHz WS2812B wire shift + reset latch time in seconds."""
    pin_leds = ctrl.max_pin_leds if ctrl.max_pin_leds > 0 else ctrl.led_count
    pin_leds = max(1, int(pin_leds))
    return (pin_leds * 30.0 + 300.0) * 1e-6


def estimate_controller_sync_fps(ctrl: WLEDController) -> float:
    """Safe sustained DDP FPS ceiling for one WLED controller without RX queue backlog."""
    bus_s = estimate_controller_bus_latch_s(ctrl)
    hw_max_fps = 1.0 / max(bus_s, 1e-4)
    # Leave ~12% headroom above physical WS2812B shift time for Wi-Fi RX + WLED main loop
    safe = min(60.0, hw_max_fps * 0.88)
    arch = (ctrl.arch or "").lower()
    # Single-core ESP32-C3 / ESP8266 servicing multi-packet strips needs extra CPU headroom
    # alongside RMT interrupts to avoid Wi-Fi bufferbloat
    if "c3" in arch or "8266" in arch:
        if ctrl.led_count >= 1000:
            safe = min(safe, 25.0)
        elif ctrl.led_count >= 500:
            safe = min(safe, 38.0)
    elif ctrl.led_count >= 1800:
        safe = min(safe, 28.0)
    return max(15.0, float(int(round(safe))))


def _busy_or_event_wait(duration_s: float, stop_evt: threading.Event | None = None) -> bool:
    """Wait accurately for duration_s; returns True if interrupted by stop_evt."""
    if duration_s <= 0.0:
        return bool(stop_evt and stop_evt.is_set())
    deadline = time.perf_counter() + duration_s
    if duration_s > 0.002:
        if stop_evt is not None:
            if stop_evt.wait(duration_s - 0.0012):
                return True
        else:
            time.sleep(duration_s - 0.0012)
    while time.perf_counter() < deadline:
        if stop_evt is not None and stop_evt.is_set():
            return True
    return False


def build_ddp_packets(rgb: np.ndarray, sequence: int = 1) -> list[bytes]:
    """Encode an (N, 3) uint8 RGB array into 1 or more DDP v1 UDP packets.

    Only the final packet carries the PUSH flag so WLED latches the whole frame atomically.
    """
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) RGB array, got shape {arr.shape}")
    total_leds = arr.shape[0]
    if total_leds == 0:
        return []

    raw = arr.tobytes()
    max_bytes = DDP_MAX_LEDS_PER_PACKET * 3
    seq = ((sequence - 1) % 15) + 1  # DDP sequence numbers are 1..15
    packets: list[bytes] = []

    for offset in range(0, len(raw), max_bytes):
        chunk = raw[offset : offset + max_bytes]
        is_last = (offset + len(chunk)) >= len(raw)
        flags = DDP_VER1 | (DDP_PUSH if is_last else 0)
        header = struct.pack(
            "!BBBB I H",
            flags,
            seq,
            DDP_TYPE_RGB,
            1,  # output ID 1 (default display)
            offset,
            len(chunk),
        )
        packets.append(header + chunk)
    return packets


@dataclass
class _PreparedController:
    controller_id: str
    name: str
    addr: tuple[str, int]
    src_idx: np.ndarray  # global_id indices into global_rgb
    dst_idx: np.ndarray  # local led_index into buf
    buf: np.ndarray  # reusable (led_count, 3) uint8
    packets: list[tuple[int, int, bytearray]]  # (byte_offset, byte_len, preallocated packet)
    bus_latch_s: float = 0.0  # physical WS2812B shift + reset latch time
    min_interval_s: float = 0.0  # bus_latch_s * 1.12 safe physical refresh interval
    last_send_t: float = 0.0
    is_full_dst: bool = False
    src_slice: slice | None = None
    buf_mv: memoryview | None = None


class DDPStreamer:
    """Streams synchronized RGB frames to any number of WLED controllers over UDP :4048."""

    def __init__(self, port: int = DDP_PORT) -> None:
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)
        except OSError:
            pass
        if DDP_IP_TOS:
            try:
                self._sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, DDP_IP_TOS)
            except OSError:
                pass
        self._seq = 1
        self.last_push_start = 0.0
        self._layout_sig: tuple | None = None
        self._prepared: list[_PreparedController] = []
        self._dither_err: np.ndarray | None = None
        self._dither_target: np.ndarray | None = None
        self._dither_acc: np.ndarray | None = None
        self._dither_out: np.ndarray | None = None
        self._dither_scaled: np.ndarray | None = None
        self._warned_oob_sig: tuple | None = None

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def _next_seq(self) -> int:
        s = self._seq
        self._seq = (self._seq % 15) + 1
        return s

    def prepare_layout(
        self,
        controllers: list[WLEDController],
        led_table: list[LEDDescriptor],
    ) -> list[_PreparedController]:
        """Precompute vectorized scatter tables and reusable DDP packet buffers for a scene."""
        sig = (
            tuple((c.id, c.ip, c.led_count, c.online, c.max_pin_leds) for c in controllers),
            len(led_table),
            led_table[0].global_id if led_table else -1,
            led_table[-1].global_id if led_table else -1,
            led_table[-1].controller_id if led_table else "",
        )
        if sig == self._layout_sig:
            return self._prepared

        ctrl_by_id = {c.id: c for c in controllers if c.online and c.led_count > 0}
        src_lists: dict[str, list[int]] = {cid: [] for cid in ctrl_by_id}
        dst_lists: dict[str, list[int]] = {cid: [] for cid in ctrl_by_id}

        for desc in led_table:
            c = ctrl_by_id.get(desc.controller_id)
            if c is not None and 0 <= desc.led_index < c.led_count:
                src_lists[desc.controller_id].append(desc.global_id)
                dst_lists[desc.controller_id].append(desc.led_index)

        max_bytes = DDP_MAX_LEDS_PER_PACKET * 3
        prepared: list[_PreparedController] = []
        for cid, c in ctrl_by_id.items():
            # Skip controllers that have zero LEDs in this led_table so we never waste Wi-Fi airtime
            if not src_lists[cid]:
                continue
            total_bytes = c.led_count * 3
            pkts: list[tuple[int, int, bytearray]] = []
            for offset in range(0, total_bytes, max_bytes):
                chunk_len = min(max_bytes, total_bytes - offset)
                is_last = (offset + chunk_len) >= total_bytes
                flags = DDP_VER1 | (DDP_PUSH if is_last else 0)
                pkt = bytearray(10 + chunk_len)
                struct.pack_into(
                    "!BBBB I H",
                    pkt,
                    0,
                    flags,
                    1,
                    DDP_TYPE_RGB,
                    1,
                    offset,
                    chunk_len,
                )
                pkts.append((offset, chunk_len, pkt))
            src_arr = np.asarray(src_lists[cid], dtype=np.intp)
            dst_arr = np.asarray(dst_lists[cid], dtype=np.intp)
            buf = np.zeros((c.led_count, 3), dtype=np.uint8)
            is_identity_dst = (
                dst_arr.size == c.led_count
                and np.array_equal(dst_arr, np.arange(c.led_count, dtype=np.intp))
            )
            is_full_dst = is_identity_dst or (
                dst_arr.size == c.led_count and int(np.unique(dst_arr).size) == c.led_count
            )
            src_slice: slice | None = None
            if (
                is_identity_dst
                and src_arr.size > 0
                and int(src_arr[0]) >= 0
                and np.array_equal(
                    src_arr,
                    np.arange(int(src_arr[0]), int(src_arr[0]) + c.led_count, dtype=np.intp),
                )
            ):
                src_slice = slice(int(src_arr[0]), int(src_arr[0]) + c.led_count)
            latch_s = estimate_controller_bus_latch_s(c)
            prepared.append(
                _PreparedController(
                    controller_id=cid,
                    name=c.name,
                    addr=(c.ip, self.port),
                    src_idx=src_arr,
                    dst_idx=dst_arr,
                    buf=buf,
                    packets=pkts,
                    bus_latch_s=latch_s,
                    min_interval_s=latch_s * 1.12,
                    last_send_t=0.0,
                    is_full_dst=is_full_dst,
                    src_slice=src_slice,
                    buf_mv=memoryview(buf).cast("B"),
                )
            )

        # Sort slowest WS2812B bus first so Phase-2 DDP_PUSH releases long strips before short ones
        prepared.sort(key=lambda p: (-p.bus_latch_s, p.controller_id))

        self._layout_sig = sig
        self._prepared = prepared
        return prepared

    def send_controller_rgb(self, ip: str, rgb: np.ndarray) -> None:
        packets = build_ddp_packets(rgb, sequence=self._next_seq())
        for pkt in packets:
            try:
                self._sock.sendto(pkt, (ip, self.port))
            except OSError:
                pass

    def _ensure_dither_buffers(self, shape: tuple[int, ...]) -> None:
        if self._dither_err is None or self._dither_err.shape != shape:
            idx = np.arange(shape[0], dtype=np.float32)[:, None]
            ch = np.array([[0.0, 0.33333334, 0.6666667]], dtype=np.float32)
            self._dither_err = np.mod(idx * np.float32(0.61803398875) + ch, 1.0) - np.float32(0.5)
        if self._dither_target is None or self._dither_target.shape != shape:
            self._dither_target = np.empty(shape, dtype=np.float32)
            self._dither_acc = np.empty(shape, dtype=np.float32)
            self._dither_out = np.empty(shape, dtype=np.float32)
            self._dither_scaled = np.empty(shape, dtype=np.uint8)

    def send_global_frame(
        self,
        controllers: list[WLEDController],
        led_table: list[LEDDescriptor],
        global_rgb: np.ndarray,
        brightness: float = 1.0,
        pace_us: float = DDP_DEFAULT_PACE_US,
        sync_latch: bool = False,
        frame_budget_s: float = 0.0,
        stop_evt: threading.Event | None = None,
        dither: bool = False,
        bus_guard: bool = False,
    ) -> None:
        """Split a unified (M, 3) RGB array by controller and transmit with synchronized DDP_PUSH.

        Phase 1 pre-loads all non-PUSH chunks round-robin with light inter-packet pacing so 2.4 GHz
        AP and ESP32 RX queues never burst-overflow. Phase 2 fires every controller's final DDP_PUSH
        packet—optionally delaying shorter-bus controllers by (max_bus_latch - ctrl_bus_latch) within
        frame_budget_s so all strips visually latch their WS2812B LEDs at the same instant.

        When ``dither=True``, applies 1st-order delta-sigma temporal error-diffusion dithering across
        frames (with per-LED golden-ratio phase spread and exact zero-black preservation) so slow
        animations and low-brightness fades never exhibit 8-bit integer stair-stepping.

        When ``bus_guard=True``, controllers whose physical WS2812B bus latch interval has not yet
        elapsed since their last frame are skipped for this tick (preserving their dither state) so
        unlocked high-FPS playback never overflows slower strips or wastes 2.4 GHz airtime.
        """
        if not controllers or not led_table:
            return
        prepared = self.prepare_layout(controllers, led_table)
        if not prepared:
            return

        if bus_guard:
            now = time.perf_counter()
            active = [
                pc
                for pc in prepared
                if pc.last_send_t == 0.0 or (now - pc.last_send_t) >= pc.min_interval_s
            ]
            if not active:
                return
        else:
            active = prepared

        n_global = global_rgb.shape[0]
        if dither:
            self._ensure_dither_buffers(global_rgb.shape)
            assert self._dither_err is not None
            assert self._dither_target is not None
            assert self._dither_acc is not None
            assert self._dither_out is not None
            assert self._dither_scaled is not None

            if bus_guard and len(active) < len(prepared):
                active_chunks = [pc.src_idx[pc.src_idx < n_global] for pc in active if pc.src_idx.size > 0]
                if active_chunks:
                    active_idx = np.concatenate(active_chunks)
                    sub_t = global_rgb[active_idx].astype(np.float32, copy=True)
                    if brightness < 0.999:
                        sub_t *= np.float32(brightness)
                    np.clip(sub_t, 0.0, 255.0, out=sub_t)
                    sub_acc = sub_t + self._dither_err[active_idx]
                    sub_out = np.clip(np.floor(sub_acc + np.float32(0.5)), 0.0, 255.0)
                    z_sub = sub_t <= np.float32(1e-4)
                    sub_out[z_sub] = 0.0
                    sub_err = np.clip(sub_acc - sub_out, -0.5, 0.5)
                    sub_err[z_sub] = 0.0
                    self._dither_err[active_idx] = sub_err
                    self._dither_scaled[active_idx] = sub_out.astype(np.uint8)
                scaled = self._dither_scaled
            else:
                target = self._dither_target
                acc = self._dither_acc
                out = self._dither_out
                scaled = self._dither_scaled
                if brightness < 0.999:
                    np.multiply(global_rgb, np.float32(brightness), out=target, casting="unsafe")
                else:
                    np.copyto(target, global_rgb, casting="unsafe")
                np.clip(target, 0.0, 255.0, out=target)
                np.add(target, self._dither_err, out=acc)
                np.add(acc, np.float32(0.5), out=out)
                np.floor(out, out=out)
                np.clip(out, 0.0, 255.0, out=out)
                zero_mask = target <= np.float32(1e-4)
                out[zero_mask] = 0.0
                np.subtract(acc, out, out=self._dither_err)
                np.clip(self._dither_err, -0.5, 0.5, out=self._dither_err)
                self._dither_err[zero_mask] = 0.0
                np.copyto(scaled, out, casting="unsafe")
        elif brightness < 0.999 or global_rgb.dtype != np.uint8:
            scaled = np.clip(
                np.rint(global_rgb.astype(np.float32, copy=False) * np.float32(brightness)),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            scaled = np.ascontiguousarray(global_rgb, dtype=np.uint8)

        seq = self._next_seq()
        max_data_chunks = 0
        total_data_pkts = 0

        for pc in active:
            if pc.src_slice is not None and pc.src_slice.stop <= n_global:
                np.copyto(pc.buf, scaled[pc.src_slice])
            else:
                if not pc.is_full_dst or (pc.src_idx.size > 0 and int(pc.src_idx.max()) >= n_global):
                    pc.buf.fill(0)
                if pc.src_idx.size > 0:
                    if int(pc.src_idx.max()) < n_global:
                        pc.buf[pc.dst_idx] = scaled[pc.src_idx]
                    else:
                        valid = pc.src_idx < n_global
                        dropped = int((~valid).sum())
                        if self._warned_oob_sig != self._layout_sig:
                            logger.warning(
                                "DDP global_rgb too small (%d) for controller %s (%d LEDs truncated; max global_id=%d)",
                                n_global,
                                pc.name,
                                dropped,
                                int(pc.src_idx.max()),
                            )
                            self._warned_oob_sig = self._layout_sig
                        pc.buf[pc.dst_idx[valid]] = scaled[pc.src_idx[valid]]
            raw = pc.buf_mv if pc.buf_mv is not None else memoryview(pc.buf).cast("B")
            for offset, chunk_len, pkt in pc.packets:
                pkt[1] = seq
                pkt[10:] = raw[offset : offset + chunk_len]
            n_data = max(0, len(pc.packets) - 1)
            total_data_pkts += n_data
            if n_data > max_data_chunks:
                max_data_chunks = n_data

        t_send_start = time.perf_counter()

        # Phase 1: Pre-load all non-final data chunks interleaved across multi-packet controllers
        if max_data_chunks > 0:
            data_pace_s = max(0.0, float(pace_us)) * 1e-6
            if frame_budget_s > 0.0 and total_data_pkts > 0 and data_pace_s > 0.0:
                max_phase1_s = min(0.006, frame_budget_s * 0.22)
                data_pace_s = min(data_pace_s, max_phase1_s / total_data_pkts)
            sent_data = 0
            for chunk_i in range(max_data_chunks):
                for pc in active:
                    if chunk_i < len(pc.packets) - 1:
                        try:
                            self._sock.sendto(pc.packets[chunk_i][2], pc.addr)
                        except OSError:
                            pass
                        sent_data += 1
                        if data_pace_s > 0.0 and sent_data < total_data_pkts:
                            if _busy_or_event_wait(data_pace_s, stop_evt):
                                return

        # Phase 2: Synchronized DDP_PUSH latch barrier (slowest WS2812B bus first)
        self.last_push_start = time.perf_counter()
        push_spacing_s = (DDP_PUSH_SPACING_US * 1e-6) if pace_us > 0.0 else 0.0
        if sync_latch and frame_budget_s > 0.0 and len(active) > 1:
            elapsed_phase1 = time.perf_counter() - t_send_start
            # Reserve 3.5 ms of slack before frame deadline so UDP send jitter never overruns target FPS
            push_budget_s = max(0.0, frame_budget_s - elapsed_phase1 - 0.0035)
            max_latch_s = active[0].bus_latch_s
            t_push_0 = time.perf_counter()
            last_target_s = -1.0
            for pc in active:
                ideal_offset_s = max(0.0, max_latch_s - pc.bus_latch_s)
                if last_target_s >= 0.0 and ideal_offset_s < last_target_s + push_spacing_s:
                    ideal_offset_s = last_target_s + push_spacing_s
                target_s = min(ideal_offset_s, push_budget_s)
                wait_s = (t_push_0 + target_s) - time.perf_counter()
                if wait_s > 0.0:
                    if _busy_or_event_wait(wait_s, stop_evt):
                        return
                try:
                    self._sock.sendto(pc.packets[-1][2], pc.addr)
                except OSError:
                    pass
                pc.last_send_t = time.perf_counter()
                last_target_s = target_s
        else:
            for idx, pc in enumerate(active):
                try:
                    self._sock.sendto(pc.packets[-1][2], pc.addr)
                except OSError:
                    pass
                pc.last_send_t = time.perf_counter()
                if push_spacing_s > 0.0 and idx + 1 < len(active):
                    if _busy_or_event_wait(push_spacing_s, stop_evt):
                        return

    def blackout(self, controllers: Iterable[WLEDController]) -> None:
        seq = self._next_seq()
        for c in controllers:
            if not c.online or c.led_count <= 0:
                continue
            zeros = np.zeros((c.led_count, 3), dtype=np.uint8)
            for pkt in build_ddp_packets(zeros, sequence=seq):
                try:
                    self._sock.sendto(pkt, (c.ip, self.port))
                except OSError:
                    pass

    def fill_solid(self, controllers: Iterable[WLEDController], r: int, g: int, b: int) -> None:
        seq = self._next_seq()
        for c in controllers:
            if not c.online or c.led_count <= 0:
                continue
            arr = np.empty((c.led_count, 3), dtype=np.uint8)
            arr[:, 0] = r
            arr[:, 1] = g
            arr[:, 2] = b
            for pkt in build_ddp_packets(arr, sequence=seq):
                try:
                    self._sock.sendto(pkt, (c.ip, self.port))
                except OSError:
                    pass
