import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

from ledmap.engine.effects import BUILTIN_EFFECTS
from ledmap.engine.runner import EffectEngine
from ledmap.bundles import scaffold_custom_effect
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D, WLEDController
from ledmap.wled.ddp import DDPStreamer


@pytest.fixture
def engine():
    ddp = DDPStreamer()
    fx = EffectEngine(ddp)
    table = [LEDDescriptor(global_id=2 * i, controller_id="a", controller_name="A", led_index=i) for i in range(41)]
    leds = [MappedLED3D(**led.model_dump(), x=0, y=i / 80 - 0.25, z=0) for i, led in enumerate(table)]
    fx.set_scene([], table, Map3DResult(leds=leds), simulation_mode=True)
    yield fx
    ddp.close()


@pytest.mark.parametrize("eid", BUILTIN_EFFECTS)
def test_audio_builtins_and_sparse_black(engine, eid):
    engine.effect_id = eid
    engine.params = dict(BUILTIN_EFFECTS[eid]["defaults"])
    if eid == "plane_corridor":
        engine.params["animation"] = "aurora_curtain"
    if eid == "group_show":
        engine.set_groups([{"id": "g", "led_ids": [0, 10, 32, 72], "animation": "axis_test"}])
    plain = engine.render_once(0.1)
    engine.audio_source = lambda *_: (0.0, 0.0, 0.0)
    np.testing.assert_array_equal(engine.render_once(0.1), plain)
    engine.audio_source = lambda *_: (0.35, 0.22, 0.1)
    active = engine.render_once(0.1)
    assert not active[1::2].any()
    assert 0 < np.abs(active.astype(int) - plain).max() < 32
    assert "_audio" not in engine.params


def test_custom_modes_render_full_mix_and_release_on_sparse_map(engine, monkeypatch):
    monkeypatch.setenv("LEDMAP_T0", "0")
    engine.custom_dir = Path(__file__).resolve().parents[1] / "effects_custom"
    effects = engine._all_effects()
    assert "custom:chromatic_plane" in effects
    for eid, effect in effects.items():
        if not eid.startswith("custom:"):
            continue
        engine.effect_id = eid
        engine.params = dict(effect["defaults"])
        for pulse, echo in [(1.5, 0.), (0., 1.5), (0., 0.)]:
            engine.audio_source = lambda *_: (0.8, 0.5, 0.3, pulse, 1.5, 1.5, echo, 0.6, 0.3)
            rgb = engine.render_once(120.)
            assert not rgb[1::2].any(), eid


def test_future_modes_inherit_clock_and_starter_bends_the_wave(engine, tmp_path):
    eid, _, _ = scaffold_custom_effect(tmp_path, "Test Wave", scope="custom")
    engine.custom_dir = tmp_path
    engine.effect_id = eid
    engine.params = {"_music": (1., 1., 1.)}
    original = engine.render_once(0.5)
    engine.params.clear()
    np.testing.assert_array_equal(original, engine.render_once(0.5))
    engine.audio_source = lambda *_: (0., 0., 0., 0.5, 0.3, 0.1)
    moved = engine.render_once(0.5)
    assert np.abs(moved.astype(int) - original).max() > 25
    assert not moved[1::2].any()


def test_same_sample_reaches_groups_once_and_preserves_preview(engine, monkeypatch):
    samples = []
    children = []

    def source(now, latency):
        samples.append((now, latency))
        return (0.35, 0.2, 0.1, 0.4, 0.3, 0.2, 1.5, 0.2, 0.1)

    def custom(xyz, t, params, ctx):
        assert params["_music_tail"] == (1.5, 0.2, 0.1)
        children.append((params["_audio"], params["_music"], ctx.dt))
        return np.full((len(xyz), 3), 100, dtype=np.uint8)

    monkeypatch.setitem(BUILTIN_EFFECTS, "stub", {"fn": custom, "defaults": {}, "wants_ctx": True})
    engine.set_groups([{"id": str(i), "led_ids": [i], "animation": "stub"} for i in (0, 80)])
    engine.effect_id = "group_show"
    engine.params = {}
    engine.audio_source = source
    rgb = engine.render_once(1.0, dt=0.1)
    assert len(samples) == 1
    assert children == [((0.35, 0.2, 0.1), (0.4, 0.3, 0.2), pytest.approx(0.1314))] * 2
    assert rgb[0, 0] > rgb[80, 0] > 100
    engine.params = {"preview_group_id": "0", "preview_mode": "paint"}
    engine.render_once(1.0)
    assert len(samples) == 1


async def test_layer_clocks_and_live_preview_follow_master_controls(engine, monkeypatch):
    phases = {}

    def shader(xyz, t, params, ctx):
        phases[ctx.global_ids[0]] = t
        return np.full((len(xyz), 3), 200, dtype=np.uint8)

    monkeypatch.setitem(BUILTIN_EFFECTS, "probe", {"fn": shader, "wants_ctx": True})
    monkeypatch.setattr(engine.ddp, "send_global_frame", lambda *a, **kw: None)
    engine.simulation_mode = False
    engine.set_groups([
        {"id": "a", "led_ids": [0], "animation": "probe", "params": {"speed": 0.5}},
        {"id": "b", "led_ids": [80], "animation": "probe", "params": {"speed": 2}, "brightness": 0.5},
    ])
    engine.sim_control("step", step_dt=0.1)
    await engine.start(effect_id="group_show", params={"speed": 1.5}, master_speed=2, brightness=0.5, mode_fade=False)
    try:
        await asyncio.sleep(0.08)
        assert phases == pytest.approx({0: 0.15, 80: 0.6})
        assert engine._latest_rgb[:3] == bytes([100] * 3)
        assert engine._latest_rgb[-3:] == bytes([50] * 3)
        engine.update_live(master_speed=0.5)
        engine.sim_control("step", step_dt=0.1)
        await asyncio.sleep(0.08)
        assert phases == pytest.approx({0: 0.1875, 80: 0.75})
        await engine.start(effect_id="plasma_3d")
        assert engine.state_dict()["master_speed"] == 0.5
    finally:
        await engine.stop()


def test_capture_failure_leaves_original_render(engine):
    def broken(*_):
        raise OSError("disconnected")

    original = engine.render_once(0.1)
    for source in (broken, lambda *_: (float("nan"), 0, 0)):
        engine.audio_source = source
        np.testing.assert_array_equal(engine.render_once(0.1), original)


async def test_live_latency_and_pause(engine, monkeypatch):
    class Sink:
        def sendto(self, data, addr):
            return len(data)

        def close(self):
            pass

    engine.ddp.close()
    monkeypatch.setattr(engine.ddp, "_sock", Sink())
    ctrl = WLEDController(id="a", name="A", ip="127.0.0.1", led_count=41, online=True)
    engine.set_scene([ctrl], engine._led_table, None, simulation_mode=False)
    estimates = []

    def source(now, latency):
        estimates.append((now, latency))
        return (0.3, 0.2, 0.1)

    engine.audio_source = source
    start = time.monotonic()
    await engine.start(effect_id="axis_test", mode_fade=False)
    try:
        await asyncio.sleep(0.15)
        engine.sim_control("pause")
        await asyncio.sleep(0.05)
        frame, count = engine._latest_rgb, len(estimates)
        await asyncio.sleep(0.06)
        assert len(estimates) == count >= 2
        assert engine._latest_rgb == frame
        assert start <= estimates[0][0] < estimates[-1][0]
        assert estimates[-1][1] > estimates[0][1] == engine.state_dict()["max_bus_latch_ms"]
    finally:
        await engine.stop()
