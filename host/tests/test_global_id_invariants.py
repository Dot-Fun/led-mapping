"""Broad, venue-agnostic invariants for sparse-safe global_id addressing.

Ensures that unselecting, marking bridge_only, trimming, removing, or having sparse gaps
in led_table can never truncate or misalign trailing controllers in EffectEngine,
DDPStreamer, or project integrity validation.
"""

from __future__ import annotations

import logging
import struct
from collections import defaultdict

import numpy as np
import pytest

from ledmap.engine.runner import EffectEngine
from ledmap.models import (
    LEDDescriptor,
    Map3DResult,
    MappedLED3D,
    ProjectData,
    WLEDController,
    led_table_capacity,
    validate_project_integrity,
)
from ledmap.wled.ddp import DDPStreamer


class _FakeUDPSocket:
    """In-memory UDP capture socket that records DDP payloads per destination IP."""

    def __init__(self) -> None:
        self.packets_by_ip: dict[str, list[bytes]] = defaultdict(list)

    def sendto(self, data: bytes | memoryview, addr: tuple[str, int]) -> int:
        ip = addr[0]
        raw = bytes(data)
        self.packets_by_ip[ip].append(raw)
        return len(raw)

    def close(self) -> None:
        pass

    def reassemble_rgb(self, ip: str, led_count: int) -> np.ndarray:
        """Reassemble all DDP packets sent to `ip` into a (led_count, 3) uint8 array."""
        buf = bytearray(led_count * 3)
        for pkt in self.packets_by_ip.get(ip, []):
            assert len(pkt) >= 10
            _, _, _, _, byte_offset, payload_len = struct.unpack("!BBBBIH", pkt[:10])
            payload = pkt[10 : 10 + payload_len]
            buf[byte_offset : byte_offset + len(payload)] = payload
        return np.frombuffer(bytes(buf), dtype=np.uint8).reshape((led_count, 3))


def _make_topology(
    *,
    inactive_position: str,
    inactive_mode: str,
    counts: tuple[int, int, int] = (24, 18, 30),
    inactive_far_coords: bool = False,
) -> tuple[ProjectData, list[WLEDController], str]:
    """Build a 3-controller synthetic venue with one inactive controller at start/middle/end."""
    idx_map = {"start": 0, "middle": 1, "end": 2}
    inactive_idx = idx_map[inactive_position]

    controllers: list[WLEDController] = []
    led_table: list[LEDDescriptor] = []
    mapped_leds: list[MappedLED3D] = []

    gid = 0
    for i, count in enumerate(counts):
        is_inactive = i == inactive_idx
        cid = f"ctrl_{i}"
        cname = f"Box-{i}"
        ip = f"10.0.0.{10 + i}"
        ctrl = WLEDController(
            id=cid,
            name=cname,
            ip=ip,
            led_count=count,
            online=True,
            selected=not (is_inactive and inactive_mode == "unselected"),
            bridge_only=(is_inactive and inactive_mode == "bridge_only"),
        )
        controllers.append(ctrl)
        for local_i in range(count):
            led_table.append(
                LEDDescriptor(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=local_i,
                )
            )
            if is_inactive and inactive_far_coords:
                x, y, z = 500.0 + local_i, -400.0, 300.0
            else:
                x = float(i) * 2.0 + float(local_i) * 0.05
                y = float(local_i % 5) * 0.2
                z = float(i) * 0.5
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=local_i,
                    x=x,
                    y=y,
                    z=z,
                    source="measured",
                )
            )
            gid += 1

    project = ProjectData(
        name="synthetic-venue",
        created_at=1.0,
        controllers=controllers,
        led_table=led_table,
        map_3d=Map3DResult(leds=mapped_leds, measured_count=len(mapped_leds)),
    )
    active_controllers = [c for c in controllers if c.online and c.selected and not c.bridge_only]
    inactive_ip = controllers[inactive_idx].ip
    return project, active_controllers, inactive_ip


def test_led_table_capacity_handles_empty_contiguous_and_sparse() -> None:
    assert led_table_capacity([]) == 0
    contiguous = [
        LEDDescriptor(global_id=i, controller_id="c0", controller_name="C0", led_index=i)
        for i in range(5)
    ]
    assert led_table_capacity(contiguous) == 5

    sparse = [
        LEDDescriptor(global_id=200, controller_id="c2", controller_name="C2", led_index=0),
        LEDDescriptor(global_id=0, controller_id="c0", controller_name="C0", led_index=0),
        LEDDescriptor(global_id=54, controller_id="c1", controller_name="C1", led_index=4),
    ]
    assert led_table_capacity(sparse) == 201


@pytest.mark.parametrize("inactive_position", ["start", "middle", "end"])
@pytest.mark.parametrize("inactive_mode", ["unselected", "bridge_only"])
def test_inactive_controller_never_truncates_or_misaligns_active_controllers(
    inactive_position: str,
    inactive_mode: str,
) -> None:
    project, active_controllers, inactive_ip = _make_topology(
        inactive_position=inactive_position,
        inactive_mode=inactive_mode,
    )
    fake_sock = _FakeUDPSocket()
    ddp = DDPStreamer()
    ddp._sock.close()
    ddp._sock = fake_sock  # type: ignore[assignment]

    engine = EffectEngine(ddp)
    engine.effect_id = "axis_test"
    engine.set_scene(active_controllers, project.led_table, project.map_3d, scene_name=project.name)

    rgb = engine.render_once(t=1.25)
    assert rgb.shape == (led_table_capacity(project.led_table), 3)

    warnings = validate_project_integrity(
        project,
        active_controllers=active_controllers,
        engine_rgb_len=rgb.shape[0],
    )
    assert warnings == []

    ddp.send_global_frame(active_controllers, project.led_table, rgb, brightness=1.0, pace_us=0.0)

    # Inactive controller receives zero UDP packets
    assert len(fake_sock.packets_by_ip[inactive_ip]) == 0

    # Every active controller receives exact, non-truncated RGB for 100% of its LEDs
    desc_by_ctrl: dict[str, list[LEDDescriptor]] = defaultdict(list)
    for d in project.led_table:
        desc_by_ctrl[d.controller_id].append(d)

    for ctrl in active_controllers:
        assert len(fake_sock.packets_by_ip[ctrl.ip]) > 0
        received = fake_sock.reassemble_rgb(ctrl.ip, ctrl.led_count)
        for d in desc_by_ctrl[ctrl.id]:
            expected = rgb[d.global_id]
            np.testing.assert_array_equal(received[d.led_index], expected)
        # axis_test lights the 3D scene; trailing LEDs must not be silently zeroed out
        assert int(received.sum()) > 0
        assert int(received[-1].sum()) > 0


def test_bridge_controller_far_coordinates_do_not_skew_active_bbox() -> None:
    proj_near, active_near, _ = _make_topology(
        inactive_position="middle",
        inactive_mode="bridge_only",
        inactive_far_coords=False,
    )
    proj_far, active_far, _ = _make_topology(
        inactive_position="middle",
        inactive_mode="bridge_only",
        inactive_far_coords=True,
    )

    eng_near = EffectEngine(DDPStreamer())
    eng_near.effect_id = "axis_test"
    eng_near.set_scene(active_near, proj_near.led_table, proj_near.map_3d)
    rgb_near = eng_near.render_once(t=0.5)

    eng_far = EffectEngine(DDPStreamer())
    eng_far.effect_id = "axis_test"
    eng_far.set_scene(active_far, proj_far.led_table, proj_far.map_3d)
    rgb_far = eng_far.render_once(t=0.5)

    active_ids = {c.id for c in active_near}
    for d in proj_near.led_table:
        if d.controller_id in active_ids:
            np.testing.assert_array_equal(rgb_near[d.global_id], rgb_far[d.global_id])


def test_sparse_global_id_gaps_render_and_stream_without_truncation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    controllers = [
        WLEDController(id="c0", name="Alpha", ip="10.1.0.1", led_count=4, online=True, selected=True),
        WLEDController(id="c1", name="Beta", ip="10.1.0.2", led_count=5, online=True, selected=True),
        WLEDController(id="c2", name="Gamma", ip="10.1.0.3", led_count=4, online=True, selected=True),
    ]
    spans = [("c0", "Alpha", 0, 4), ("c1", "Beta", 50, 5), ("c2", "Gamma", 200, 4)]
    led_table: list[LEDDescriptor] = []
    mapped_leds: list[MappedLED3D] = []
    for ctrl_i, (cid, cname, start_gid, count) in enumerate(spans):
        for local_i in range(count):
            gid = start_gid + local_i
            led_table.append(
                LEDDescriptor(global_id=gid, controller_id=cid, controller_name=cname, led_index=local_i)
            )
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=cid,
                    controller_name=cname,
                    led_index=local_i,
                    x=float(ctrl_i) + local_i * 0.2,
                    y=0.5 + local_i * 0.1,
                    z=1.0,
                    source="measured",
                )
            )

    project = ProjectData(
        name="sparse-venue",
        created_at=1.0,
        controllers=controllers,
        led_table=led_table,
        map_3d=Map3DResult(leds=mapped_leds, measured_count=len(mapped_leds)),
    )

    fake_sock = _FakeUDPSocket()
    ddp = DDPStreamer()
    ddp._sock.close()
    ddp._sock = fake_sock  # type: ignore[assignment]

    engine = EffectEngine(ddp)
    engine.effect_id = "axis_test"
    engine.set_scene(controllers, led_table, project.map_3d, scene_name=project.name)
    rgb = engine.render_once(t=2.0)

    assert rgb.shape == (204, 3)
    assert validate_project_integrity(project, active_controllers=controllers, engine_rgb_len=rgb.shape[0]) == []

    with caplog.at_level(logging.WARNING, logger="ledmap.wled.ddp"):
        ddp.send_global_frame(controllers, led_table, rgb, brightness=1.0, pace_us=0.0)
    assert not any("truncated" in rec.message for rec in caplog.records)

    for ctrl in controllers:
        received = fake_sock.reassemble_rgb(ctrl.ip, ctrl.led_count)
        for d in [x for x in led_table if x.controller_id == ctrl.id]:
            np.testing.assert_array_equal(received[d.led_index], rgb[d.global_id])


def test_ddp_warns_on_undersized_global_rgb(caplog: pytest.LogCaptureFixture) -> None:
    ctrl = WLEDController(id="c0", name="TrailingBox", ip="10.2.0.1", led_count=10, online=True, selected=True)
    led_table = [
        LEDDescriptor(global_id=100 + i, controller_id="c0", controller_name="TrailingBox", led_index=i)
        for i in range(10)
    ]

    fake_sock = _FakeUDPSocket()
    ddp = DDPStreamer()
    ddp._sock.close()
    ddp._sock = fake_sock  # type: ignore[assignment]

    undersized_rgb = np.full((105, 3), 200, dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="ledmap.wled.ddp"):
        ddp.send_global_frame([ctrl], led_table, undersized_rgb, brightness=1.0, pace_us=0.0)

    assert any("TrailingBox" in rec.message and "truncated" in rec.message for rec in caplog.records)


def test_validate_project_integrity_detects_all_corruption_modes() -> None:
    c0 = WLEDController(id="c0", name="BoxA", ip="10.3.0.1", led_count=4, online=True, selected=True)
    led_table = [
        LEDDescriptor(global_id=0, controller_id="c0", controller_name="BoxA", led_index=0),
        LEDDescriptor(global_id=0, controller_id="c0", controller_name="BoxA", led_index=1),  # duplicate gid
        LEDDescriptor(global_id=10, controller_id="c0", controller_name="BoxA", led_index=9),  # oob led_index
    ]
    map_3d = Map3DResult(
        leds=[
            MappedLED3D(global_id=10, controller_id="c0", controller_name="BoxA", led_index=9, x=0, y=0, z=0, source="measured"),
            MappedLED3D(global_id=99, controller_id="c0", controller_name="BoxA", led_index=0, x=1, y=0, z=0, source="measured"),  # orphan
        ],
        measured_count=2,
    )
    project = ProjectData(name="corrupt", created_at=1.0, controllers=[c0], led_table=led_table, map_3d=map_3d)

    warnings = validate_project_integrity(project, active_controllers=[c0], engine_rgb_len=5)
    joined = "\n".join(warnings)
    assert "duplicate or negative global_id" in joined
    assert "outside its led_count" in joined
    assert "absent from led_table" in joined
    assert "beyond engine RGB length" in joined
