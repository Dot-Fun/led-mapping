import asyncio

import numpy as np
import pytest

from ledmap.engine.effects import BUILTIN_EFFECTS
from ledmap.engine.runner import EffectEngine
from ledmap.models import LEDDescriptor, Map3DResult, MappedLED3D
from ledmap.wled.ddp import DDPStreamer


@pytest.fixture
def engine():
    sink = DDPStreamer()
    fx = EffectEngine(sink)
    table = [LEDDescriptor(global_id=g, controller_id="a", controller_name="A", led_index=i)
             for i, g in enumerate((1, 3, 5, 7, 10))]
    leds = [MappedLED3D(**d.model_dump(), x=i, y=0, z=0) for i, d in enumerate(table)]
    leds[-1].source = "unmapped"
    fx.set_scene([], table, Map3DResult(leds=leds), simulation_mode=True)
    yield fx
    sink.close()


def test_group_reorders_local_activity_and_modulates_once(engine, monkeypatch):
    seen = []
    samples = []

    def sample():
        samples.append(True)
        return np.linspace(0, 1, 11, dtype=np.float32), 0.5

    def shader(xyz, t, params):
        seen.append(params["_activity"])
        return np.array([[100, 50, 0], [0, 0, 0]], dtype=np.uint8)

    monkeypatch.setitem(BUILTIN_EFFECTS, "probe", {"fn": shader})
    engine.effect_id = "group_show"
    engine.acoustic_source = sample
    engine.set_groups([{"id": "a", "led_ids": [7, 1, 10], "animation": "probe", "params": {"_activity": 1}}])
    rgb = engine.render_once(0.)
    np.testing.assert_allclose(seen, [[0.35, 0.05]])
    np.testing.assert_array_equal(rgb[7], [121, 61, 0])
    assert not rgb[np.arange(11) != 7].any()
    assert "_activity" not in engine.params
    for mode in ("paint", "planes"):
        engine.params = {"preview_group_id": "a", "preview_mode": mode}
        engine.render_once(0.)
    engine.effect_id = "plane_corridor"
    engine.params = {"preview_planes": True}
    engine.render_once(0.)
    assert len(samples) == 1


@pytest.mark.parametrize("mode", ["living_forest", "echoes", "fireflies"])
def test_acoustic_modes_are_local_and_fail_quietly(engine, mode):
    engine.effect_id = mode
    engine.params = {"_activity": "untrusted"}
    quiet = engine.render_once(0.)
    levels = np.ones(11, dtype=np.float32)
    levels[[3, 5]] = 0
    engine.acoustic_source = lambda: (levels, 1.0)
    lit = engine.render_once(0.)
    assert (lit[[1, 7]].max(axis=1) > quiet[[1, 7]].max(axis=1)).all()
    np.testing.assert_array_equal(lit[[3, 5]], quiet[[3, 5]])
    assert not lit[::2].any()
    engine.audio_source = lambda *_: (0.4, 0.3, 0.1, 0.4, 0.2, 0.1)
    assert not np.array_equal(engine.render_once(0.), lit)
    engine.audio_source = None

    def broken():
        raise OSError("receiver unavailable")

    for source in (broken, lambda: None, lambda: (levels, 0.), lambda: (levels[:5], 1.),
                   lambda: (levels * np.nan, 1.)):
        engine.acoustic_source = source
        np.testing.assert_array_equal(engine.render_once(0.), quiet)


def test_echo_front_moves_from_strong_to_weak_contours(engine):
    engine.effect_id = "echoes"
    levels = np.zeros(11, dtype=np.float32)
    levels[[1, 3]] = [1., 0.3]
    engine.acoustic_source = lambda: (levels, 1.)
    start = engine.render_once(3.)
    later = engine.render_once(3.6)
    assert later[1, 1] < start[1, 1]
    assert later[3, 1] > start[3, 1]
    np.testing.assert_array_equal(later[5], later[7])


async def test_live_field_freezes_with_simulation_clock(engine):
    samples = []

    def sample():
        samples.append(True)
        return np.ones(11, dtype=np.float32), 1.

    engine.acoustic_source = sample
    await engine.start(effect_id="living_forest", mode_fade=False)
    try:
        await asyncio.sleep(0.15)
        engine.sim_control("pause")
        await asyncio.sleep(0.05)
        frame, count = engine._latest_rgb, len(samples)
        await asyncio.sleep(0.08)
        assert len(samples) == count >= 2
        assert frame == engine._latest_rgb and frame and any(frame)
    finally:
        await engine.stop()
