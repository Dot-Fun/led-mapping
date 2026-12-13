"""Tests for DC-Balanced Ternary ECC Codebook and Decode-First multi-PSF optical decoding."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ledmap.mapping.codebook import TernaryECCCodebook
from ledmap.mapping.scanner import (
    STEADY_MAX_SHIFT_FRAC,
    camera_shift_fraction,
    decode_camera_stack,
    detect_unexplained_diffused_pixels,
    wait_for_steady_cameras,
)
from ledmap.models import Candidate2D


def test_ternary_ecc_minimum_hamming_distance_and_balance():
    cb = TernaryECCCodebook(300)
    assert cb.n_frames == 9  # 6 data + 3 parity for up to 729 LEDs

    # Check exact pairwise Hamming distance >= 3 across all pairs
    codes = cb.codes
    min_d = cb.n_frames
    for i in range(len(codes)):
        dists = np.sum(codes[i + 1 :] != codes[i], axis=1)
        if len(dists):
            min_d = min(min_d, int(np.min(dists)))
    assert min_d >= 3, f"Expected d_min >= 3, got {min_d}"

    # Check DC balance across every frame (~33% R, ~33% G, ~33% B)
    for f in range(cb.n_frames):
        counts = np.bincount(codes[:, f], minlength=3)
        ratios = counts / float(cb.n_leds)
        assert np.all(ratios > 0.25) and np.all(ratios < 0.42), f"Unbalanced frame {f}: {ratios}"


def test_decode_first_with_crosstalk_noise_single_error_and_dense_cluster():
    rng = np.random.default_rng(42)
    H, W = 240, 320
    n_leds = 40
    cb = TernaryECCCodebook(n_leds)

    # Place 36 well-separated LEDs + 2 pairs of very close touching LEDs (4 px apart!)
    true_pts: list[tuple[float, float]] = []
    for i in range(36):
        r, c = divmod(i, 6)
        true_pts.append((35.0 + c * 48.0 + rng.uniform(-3, 3), 25.0 + r * 35.0 + rng.uniform(-3, 3)))
    # Touching dense pairs
    true_pts.append((150.0, 120.0))
    true_pts.append((154.0, 120.5))
    true_pts.append((210.0, 160.0))
    true_pts.append((210.5, 164.0))

    # Realistic non-ideal camera color crosstalk matrix (R bleeds into G, G into B, etc.)
    M_true = np.array(
        [
            [0.82, 0.12, 0.04],
            [0.14, 0.78, 0.12],
            [0.04, 0.10, 0.84],
        ],
        dtype=np.float32,
    )

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dark = rng.normal(8.0, 1.5, size=(H, W, 3)).clip(0, 255).astype(np.uint8)

    def render_frame(led_rgb_true: np.ndarray, corrupt_frame: bool = False) -> np.ndarray:
        canvas = np.zeros((H, W, 3), dtype=np.float32)
        for idx, (ux, uy) in enumerate(true_pts):
            col = M_true @ led_rgb_true[idx].astype(np.float32)
            # Gaussian PSF with sigma=1.6px
            g = np.exp(-((xx - ux) ** 2 + (yy - uy) ** 2) / (2.0 * 1.6**2))
            canvas += g[:, :, None] * col[None, None, :]
        if corrupt_frame:
            # Corrupt LED #5 in this single frame to test single-error ECC recovery!
            ux, uy = true_pts[5]
            g = np.exp(-((xx - ux) ** 2 + (yy - uy) ** 2) / (2.0 * 1.6**2))
            canvas += g[:, :, None] * np.array([0.0, 0.0, 220.0])[None, None, :]
        noisy = dark[:, :, ::-1].astype(np.float32) + canvas + rng.normal(0, 1.8, size=(H, W, 3))
        rgb_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
        return rgb_u8[:, :, ::-1]  # BGR

    cal_r = render_frame(np.tile([180, 0, 0], (n_leds, 1)))
    cal_g = render_frame(np.tile([0, 180, 0], (n_leds, 1)))
    cal_b = render_frame(np.tile([0, 0, 180], (n_leds, 1)))

    code_frames = [
        render_frame(cb.frame_rgb_pattern(t, brightness=180), corrupt_frame=(t == 2))
        for t in range(cb.n_frames)
    ]

    dets, _ = decode_camera_stack(
        dark,
        (cal_r, cal_g, cal_b),
        code_frames,
        cb,
        list(range(n_leds)),
    )

    assert len(dets) >= 39, f"Expected >=39/40 LEDs recovered, got {len(dets)}"
    assert 5 in dets, "Single-frame corrupted LED #5 must be recovered by ECC!"

    errs = []
    for gid, (tx, ty) in enumerate(true_pts):
        if gid in dets:
            c = dets[gid][0]
            errs.append(float(np.hypot(c.u - tx, c.v - ty)))
    assert float(np.median(errs)) < 0.6, f"Median sub-pixel error too high: {np.median(errs)}"


def test_detect_unexplained_diffused_pixels_triggers_only_when_uncovered():
    H, W = 120, 160
    dark = np.full((H, W, 3), 8, dtype=np.uint8)
    cal_r = dark.copy()
    cal_g = dark.copy()
    cal_b = dark.copy()
    # Simulated milky-diffused strip lighting a 60x10 ribbon cleanly in R, G, and B
    cal_r[30:90, 75:85, 2] = 200  # BGR: R is channel 2
    cal_g[30:90, 75:85, 1] = 200  # G is channel 1
    cal_b[30:90, 75:85, 0] = 200  # B is channel 0

    # With 0 detections (diffuser blended adjacent colors to white in Pass 1) -> triggers!
    unexp, total = detect_unexplained_diffused_pixels(dark, (cal_r, cal_g, cal_b), {})
    assert total == 600
    assert unexp == 600

    # With detections covering the ribbon -> unexplained drops to 0 (no wasted extra pass!)
    dets = {i: [Candidate2D(u=80.0, v=float(y), score=0.9, snr=20.0)] for i, y in enumerate(range(35, 90, 15))}
    unexp2, total2 = detect_unexplained_diffused_pixels(dark, (cal_r, cal_g, cal_b), dets)
    assert total2 == 600
    assert unexp2 == 0


def test_large_scene_codebook_avoids_hamming1_saturation_and_balances_parity():
    n_leds = 6461
    cb = TernaryECCCodebook(n_leds)
    assert cb.k_data == 8
    assert cb.r_parity == 5
    assert cb.n_frames == 13
    fill_ratio = (n_leds * (1 + 2 * cb.n_frames)) / float(3**cb.n_frames)
    assert fill_ratio <= 0.20, f"Expected fill_ratio <= 0.20, got {fill_ratio:.3f}"

    # Every frame (including every parity frame) must stay DC-balanced (~33% R/G/B)
    for f in range(cb.n_frames):
        counts = np.bincount(cb.codes[:, f], minlength=3)
        ratios = counts / float(n_leds)
        assert np.all(ratios > 0.25) and np.all(ratios < 0.42), f"Unbalanced frame {f}: {ratios}"

    # Spot-check pairwise Hamming distance >= 3
    sample = cb.codes[:250]
    for i in range(len(sample)):
        dists = np.sum(cb.codes[i + 1 :] != sample[i], axis=1)
        assert int(np.min(dists)) >= 3


def _textured_frame() -> np.ndarray:
    rng = np.random.default_rng(0)
    return cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)


def test_camera_shift_fraction_separates_steady_from_moved():
    frame = _textured_frame()
    noisy = np.clip(frame + np.random.default_rng(1).normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
    assert camera_shift_fraction(frame, noisy) < STEADY_MAX_SHIFT_FRAC
    assert camera_shift_fraction(frame, np.roll(frame, 12, axis=1)) == pytest.approx(12 / 640, abs=0.002)
    assert camera_shift_fraction(frame, np.rot90(frame)) == float("inf")  # phone rotated between frames
    assert camera_shift_fraction(np.zeros_like(frame), np.zeros_like(frame)) == 0.0  # nothing to measure


async def test_wait_for_steady_cameras_waits_for_still_frames_then_times_out():
    frame = _textured_frame()

    class Fleet:
        def __init__(self, shifts, tilts_deg=None, image=frame):
            self.shifts = iter(shifts)
            self.tilts = iter(tilts_deg or [0] * 1000)
            self.image = image
            self.gravity = None

        def get_enabled_cameras(self):
            return [SimpleNamespace(id="cam", name="Pixel 6a", gravity_cam=self.gravity)]

        async def capture_all_enabled(self):
            return {"cam": (np.roll(self.image, next(self.shifts), axis=1), 0)}

        async def refresh_enabled_info(self):
            t = np.radians(next(self.tilts))
            self.gravity = [float(np.sin(t)), 0.0, float(np.cos(t))]

    waiting: list[str] = []
    holds: list[int] = []

    async def on_waiting(message: str) -> None:
        waiting.append(message)

    # Moving for two frame pairs, then still: the gate opens only after two still pairs in a row.
    await wait_for_steady_cameras(Fleet([0, 20, 40, 40, 40]), lambda: holds.append(1), on_waiting)
    assert waiting == ["Waiting for Pixel 6a to hold steady..."] * 2
    assert len(holds) == 5  # LEDs re-lit before every capture

    # Night: black frames show no motion, so the gravity sensor must hold the gate.
    waiting.clear()
    night = Fleet([0] * 9, tilts_deg=[0, 5, 10, 10.2, 10.3], image=np.zeros_like(frame))
    await wait_for_steady_cameras(night, lambda: None, on_waiting)
    assert waiting == ["Waiting for Pixel 6a to hold steady..."] * 2

    with pytest.raises(RuntimeError, match="Pixel 6a still moving"):
        await wait_for_steady_cameras(Fleet(range(0, 2000, 20)), lambda: None, on_waiting, timeout_sec=0.0)
