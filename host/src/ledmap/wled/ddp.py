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
        self._layout_sig: tuple | None = None
        self._prepared: list[_PreparedController] = []
        self._dither_err: np.ndarray | None = None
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
            prepared.append(
                _PreparedController(
                    controller_id=cid,
                    name=c.name,
                    addr=(c.ip, self.port),
                    src_idx=np.asarray(src_lists[cid], dtype=np.intp),
                    dst_idx=np.asarray(dst_lists[cid], dtype=np.intp),
                    buf=np.zeros((c.led_count, 3), dtype=np.uint8),
                    packets=pkts,
                    bus_latch_s=estimate_controller_bus_latch_s(c),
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
    ) -> None:
        """Split a unified (M, 3) RGB array by controller and transmit with synchronized DDP_PUSH.

        Phase 1 pre-loads all non-PUSH chunks round-robin with light inter-packet pacing so 2.4 GHz
        AP and ESP32 RX queues never burst-overflow. Phase 2 fires every controller's final DDP_PUSH
        packet—optionally delaying shorter-bus controllers by (max_bus_latch - ctrl_bus_latch) within
        frame_budget_s so all strips visually latch their WS2812B LEDs at the same instant.

        When ``dither=True``, applies 1st-order delta-sigma temporal error-diffusion dithering across
        frames (with per-LED golden-ratio phase spread and exact zero-black preservation) so slow
        animations and low-brightness fades never exhibit 8-bit integer stair-stepping.
        """
        if not controllers or not led_table:
            return
        if dither:
            target = global_rgb.astype(np.float32, copy=False)
            if brightness < 0.999:
                target = target * np.float32(brightness)
            target = np.clip(target, 0.0, 255.0)
            if self._dither_err is None or self._dither_err.shape != target.shape:
                idx = np.arange(target.shape[0], dtype=np.float32)[:, None]
                ch = np.array([[0.0, 0.33333334, 0.6666667]], dtype=np.float32)
                self._dither_err = np.mod(idx * np.float32(0.61803398875) + ch, 1.0) - np.float32(0.5)
            acc = target + self._dither_err
            out = np.floor(acc + np.float32(0.5))
            np.clip(out, 0.0, 255.0, out=out)
            zero_mask = target <= np.float32(1e-4)
            out[zero_mask] = 0.0
            err = np.clip(acc - out, -0.5, 0.5)
            err[zero_mask] = 0.0
            self._dither_err = err
            scaled = out.astype(np.uint8)
        elif brightness < 0.999 or global_rgb.dtype != np.uint8:
            scaled = np.clip(
                np.rint(global_rgb.astype(np.float32, copy=False) * np.float32(brightness)),
                0.0,
                255.0,
            ).astype(np.uint8)
        else:
            scaled = np.ascontiguousarray(global_rgb, dtype=np.uint8)

        prepared = self.prepare_layout(controllers, led_table)
        if not prepared:
            return

        seq = self._next_seq()
        n_global = scaled.shape[0]
        max_data_chunks = 0
        total_data_pkts = 0

        for pc in prepared:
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
            raw = memoryview(pc.buf).cast("B")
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
                for pc in prepared:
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
        push_spacing_s = (DDP_PUSH_SPACING_US * 1e-6) if pace_us > 0.0 else 0.0
        if sync_latch and frame_budget_s > 0.0 and len(prepared) > 1:
            elapsed_phase1 = time.perf_counter() - t_send_start
            # Reserve 3.5 ms of slack before frame deadline so UDP send jitter never overruns target FPS
            push_budget_s = max(0.0, frame_budget_s - elapsed_phase1 - 0.0035)
            max_latch_s = prepared[0].bus_latch_s
            t_push_0 = time.perf_counter()
            last_target_s = -1.0
            for pc in prepared:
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
                last_target_s = target_s
        else:
            for idx, pc in enumerate(prepared):
                try:
                    self._sock.sendto(pc.packets[-1][2], pc.addr)
                except OSError:
                    pass
                if push_spacing_s > 0.0 and idx + 1 < len(prepared):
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
