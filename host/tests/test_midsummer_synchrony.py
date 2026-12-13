"""Tests for the Midsummer Synchrony firefly-swarm 3D shader."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from test_seraphim_cathedral import _build_synthetic_sanctuary

from ledmap.engine.effects import EffectContext, load_custom_effects
from ledmap.engine.runner import EffectEngine
from ledmap.wled.ddp import DDPStreamer

CUSTOM_DIR = Path(__file__).resolve().parents[1] / "effects_custom"
EFFECT_ID = "custom:midsummer_synchrony"


def _sanctuary_ctx() -> tuple[np.ndarray, EffectContext]:
    ctrls, table, map3d = _build_synthetic_sanctuary()
    ddp = DDPStreamer()
    ddp._sock.close()
    engine = EffectEngine(ddp, custom_dir=CUSTOM_DIR)
    engine.simulation_mode = True
    engine.set_scene(ctrls, table, map3d, scene_name="tree-evening", simulation_mode=True)
    tpl = engine._ctx_template
    xyz = engine._xyz[engine._mapped_mask]
    ctx = EffectContext(
        scene_name="tree-evening",
        xyz=xyz,
        controller_ids=tpl.controller_ids,
        controller_names=tpl.controller_names,
        led_indices=tpl.led_indices,
        global_ids=tpl.global_ids,
        bus_lengths=tpl.bus_lengths,
        masks_by_name=tpl.masks_by_name,
        masks_by_id=tpl.masks_by_id,
        state={},
        dt=1.0 / 38.0,
    )
    return xyz, ctx


def test_discovery_metadata_and_empty_scene():
    errs: dict[str, str] = {}
    effs = load_custom_effects(CUSTOM_DIR, scope="custom", errors_out=errs)
    assert errs == {}
    meta = effs[EFFECT_ID]
    assert meta["name"] == "Midsummer Synchrony"
    assert meta["wants_ctx"] is True
    assert set(meta["defaults"]) == {"speed", "swarm", "sync", "moonlight", "dew", "cycle_offset"}

    ctx = EffectContext(scene_name="empty", dt=0.033)
    empty = meta["fn"](np.zeros((0, 3), dtype=np.float32), 0.0, {"_float32": True}, ctx)
    assert empty.shape == (0, 3) and empty.dtype == np.float32


def test_sanctuary_frames_are_valid_and_fast():
    fn = load_custom_effects(CUSTOM_DIR, scope="custom")[EFFECT_ID]["fn"]
    xyz, ctx = _sanctuary_ctx()
    params = {**load_custom_effects(CUSTOM_DIR)[EFFECT_ID]["defaults"], "_float32": True}
    fn(xyz, 0.0, params, ctx)  # first call builds topology

    assert ctx.state["num_drops"] > 10  # synthetic draped U-strands are segmented into drapes
    assert ctx.state["ring"].any()  # Bell Tent halo ring is found

    samples, start = [], time.perf_counter()
    for i in range(1, 120):
        out = fn(xyz, i / 38.0, params, ctx)
        assert out.shape == (len(xyz), 3) and out.dtype == np.float32
        assert np.all(np.isfinite(out)) and out.min() >= 0.0 and out.max() <= 255.0
        samples.append(out.max())
    assert max(samples) > 100.0  # fireflies actually flash
    assert (time.perf_counter() - start) / 119 < 0.020  # well inside a 38 FPS frame budget

    u8 = fn(xyz, 120 / 38.0, {k: v for k, v in params.items() if k != "_float32"}, ctx)
    assert u8.dtype == np.uint8


def test_swarm_is_random_at_dusk_and_locks_in_synchrony():
    fn = load_custom_effects(CUSTOM_DIR, scope="custom")[EFFECT_ID]["fn"]
    xyz, ctx = _sanctuary_ctx()
    params = {"_float32": True}
    dt = 1.0 / 38.0
    r_by_time: dict[int, float] = {}
    t = 0.0
    while t < 110.0:
        fn(xyz, t, params, ctx)
        r_by_time.setdefault(int(t), ctx.state["r"])
        t += dt
    assert max(r_by_time[s] for s in range(5, 30)) < 0.5  # dusk: no coupling, random blinking
    assert min(r_by_time[s] for s in range(95, 110)) > 0.8  # synchrony window: swarm in unison
