"""Tests for multi-round 3D forest stitching, reflection rejection (Strip Viterbi DP), and Sparse BA."""
from __future__ import annotations

import cv2
import numpy as np

from ledmap.mapping.reconstruct import solve_multi_round_3d
from ledmap.models import CameraIntrinsics, Candidate2D, LEDDescriptor, ScanRound, ViewObservations


def _procrustes_rmse(est: np.ndarray, gt: np.ndarray) -> float:
    """Compute similarity-invariant normalized Procrustes RMSE between two (N, 3) point clouds."""
    e_c = est - est.mean(axis=0)
    g_c = gt - gt.mean(axis=0)
    e_n = e_c / np.linalg.norm(e_c)
    g_n = g_c / np.linalg.norm(g_c)
    U, _, Vt = np.linalg.svd(e_n.T @ g_n)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    aligned = e_n @ R.T
    return float(np.sqrt(np.mean(np.sum((aligned - g_n) ** 2, axis=1))))


def _make_camera_view(
    view_id: str,
    round_id: str,
    cam_id: str,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    true_xyz: np.ndarray,
    visible_ids: list[int],
    rng: np.random.Generator,
    noise_px: float = 0.4,
    reflection_ids: set[int] | None = None,
) -> ViewObservations:
    W, H = 1920, 1080
    fx = fy = 1400.0
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)

    # Build camera look-at rotation (world -> cam, OpenCV +Z forward, -Y up)
    fwd = look_at - cam_pos
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t = -R @ cam_pos
    rvec, _ = cv2.Rodrigues(R)

    dets: dict[int, list[Candidate2D]] = {}
    for gid in visible_ids:
        X = true_xyz[gid]
        Xc = R @ X + t
        if Xc[2] <= 0.2:
            continue
        proj, _ = cv2.projectPoints(X.reshape(1, 3), rvec, t.reshape(3, 1), K, dist)
        u, v = proj[0, 0] + rng.normal(0.0, noise_px, size=2)
        if not (0 <= u < W and 0 <= v < H):
            continue
        cands = [Candidate2D(u=float(u), v=float(v), score=0.92, snr=25.0)]

        # Inject a glossy mirror/wall reflection across plane z = -2.2 with HIGHER brightness
        # to prove Strip Viterbi DP + multi-view geometry reject reflections cleanly!
        if reflection_ids and gid in reflection_ids:
            X_ref = np.array([X[0], X[1], -4.4 - X[2]])
            proj_r, _ = cv2.projectPoints(X_ref.reshape(1, 3), rvec, t.reshape(3, 1), K, dist)
            ur, vr = proj_r[0, 0] + rng.normal(0.0, noise_px, size=2)
            if 0 <= ur < W and 0 <= vr < H:
                cands.insert(0, Candidate2D(u=float(ur), v=float(vr), score=0.96, snr=28.0))
        dets[gid] = cands

    return ViewObservations(
        view_id=view_id,
        round_id=round_id,
        camera_id=cam_id,
        camera_name=cam_id,
        width=W,
        height=H,
        intrinsics=CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, source="camera2_intrinsic"),
        detections=dets,
    )


def test_multi_round_forest_stitching_and_reflection_rejection():
    rng = np.random.default_rng(123)
    # 2 WLED strips draped in 3D space (total 80 LEDs spanning a 4m grove)
    n_leds = 80
    led_table = [
        LEDDescriptor(
            global_id=i,
            controller_id="wled-tree1" if i < 40 else "wled-tree2",
            controller_name="Tree 1" if i < 40 else "Tree 2",
            led_index=i if i < 40 else i - 40,
        )
        for i in range(n_leds)
    ]

    true_xyz = np.zeros((n_leds, 3), dtype=np.float64)
    for i in range(40):
        t = i / 39.0
        true_xyz[i] = [-1.0 + 0.5 * np.cos(t * 9.0), -0.8 + 1.8 * t, 0.5 * np.sin(t * 9.0)]
    for i in range(40, 80):
        t = (i - 40) / 39.0
        true_xyz[i] = [1.0 + 0.5 * np.cos(t * 8.0), -0.7 + 1.7 * t, 0.4 * np.sin(t * 8.0)]

    # Deliberately occlude LEDs 15 & 16 in ALL views to verify tagged strip interpolation
    occluded = {15, 16}
    # Inject glossy reflections on LEDs 22 and 23 across multiple cameras!
    reflections = {22, 23}

    # Round 1: 2 cameras viewing Tree 1 + overlap of Tree 2 (0..54)
    r1_vis = [i for i in range(55) if i not in occluded]
    r1_v1 = _make_camera_view("r1:cam1", "r1", "cam1", np.array([-2.2, 0.3, 3.8]), np.array([-0.5, 0.1, 0.0]), true_xyz, r1_vis, rng, reflection_ids=reflections)
    r1_v2 = _make_camera_view("r1:cam2", "r1", "cam2", np.array([0.8, 0.5, 4.0]), np.array([-0.3, 0.1, 0.0]), true_xyz, r1_vis, rng, reflection_ids=reflections)
    round1 = ScanRound(round_id="r1", created_at=1.0, views=[r1_v1, r1_v2])

    # Round 2: moved cameras viewing Tree 2 + overlap of Tree 1 (25..79)
    r2_vis = [i for i in range(25, 80) if i not in occluded]
    r2_v1 = _make_camera_view("r2:cam1", "r2", "cam1", np.array([2.5, 0.2, 3.6]), np.array([0.6, 0.1, 0.0]), true_xyz, r2_vis, rng, reflection_ids=reflections)
    r2_v2 = _make_camera_view("r2:cam2", "r2", "cam2", np.array([1.2, 1.4, 3.8]), np.array([0.5, 0.1, 0.0]), true_xyz, r2_vis, rng)
    round2 = ScanRound(round_id="r2", created_at=2.0, views=[r2_v1, r2_v2])

    result = solve_multi_round_3d([round1, round2], led_table, interpolate_occluded=True)

    assert len(result.components) == 1, f"Rounds should stitch into 1 unified component, got {len(result.components)}"
    assert len(result.cameras) == 4
    assert result.measured_count >= 75, f"Expected >=75 measured LEDs, got {result.measured_count}"
    assert result.interpolated_count == 2, f"Expected 2 occluded LEDs interpolated, got {result.interpolated_count}"
    assert result.median_reproj_px < 1.2, f"Reprojection error too high: {result.median_reproj_px}"

    # Verify Procrustes 3D accuracy including the reflection-attacked LEDs #22 and #23!
    measured_leds = [l for l in result.leds if l.source == "measured"]
    est_pts = np.array([[l.x, l.y, l.z] for l in measured_leds])
    gt_pts = np.array([true_xyz[l.global_id] for l in measured_leds])
    rmse = _procrustes_rmse(est_pts, gt_pts)
    assert rmse < 0.015, f"3D reconstruction RMSE too high (reflection leak?): {rmse}"

    # Check occluded LEDs are explicitly tagged interpolated with nonzero uncertainty
    by_id = {l.global_id: l for l in result.leds}
    assert by_id[15].source == "interpolated" and by_id[15].uncertainty > 0.0
    assert by_id[16].source == "interpolated" and by_id[16].uncertainty > 0.0


def test_disjoint_forest_zones_report_separate_components():
    rng = np.random.default_rng(7)
    n_leds = 40
    led_table = [
        LEDDescriptor(global_id=i, controller_id="c1", controller_name="Forest", led_index=i)
        for i in range(n_leds)
    ]
    true_xyz = np.zeros((n_leds, 3), dtype=np.float64)
    for i in range(20):
        true_xyz[i] = [-3.0 + 0.2 * np.cos(i), -0.5 + 0.08 * i, 0.2 * np.sin(i)]
    for i in range(20, 40):
        true_xyz[i] = [3.0 + 0.2 * np.cos(i), -0.5 + 0.08 * (i - 20), 0.2 * np.sin(i)]

    # Zone A sees only 0..19; Zone B sees only 20..39 (zero overlap!)
    ra = ScanRound(
        round_id="za",
        created_at=1.0,
        views=[
            _make_camera_view("za:c1", "za", "c1", np.array([-4.0, 0.2, 2.5]), np.array([-3.0, 0.2, 0.0]), true_xyz, list(range(20)), rng),
            _make_camera_view("za:c2", "za", "c2", np.array([-2.0, 0.3, 2.5]), np.array([-3.0, 0.2, 0.0]), true_xyz, list(range(20)), rng),
        ],
    )
    rb = ScanRound(
        round_id="zb",
        created_at=2.0,
        views=[
            _make_camera_view("zb:c1", "zb", "c1", np.array([2.0, 0.2, 2.5]), np.array([3.0, 0.2, 0.0]), true_xyz, list(range(20, 40)), rng),
            _make_camera_view("zb:c2", "zb", "c2", np.array([4.0, 0.3, 2.5]), np.array([3.0, 0.2, 0.0]), true_xyz, list(range(20, 40)), rng),
        ],
    )
    res = solve_multi_round_3d([ra, rb], led_table)
    assert len(res.components) == 2
    assert res.measured_count == 40
    # Unbridged secondary zone must be spaced cleanly along +X rather than stacked on Zone 0
    z0_xs = [l.x for l in res.leds if l.source == "measured" and l.component_id == 0]
    z1_xs = [l.x for l in res.leds if l.source == "measured" and l.component_id == 1]
    assert min(z1_xs) > max(z0_xs) + 0.5, f"Unbridged zones overlap: z0_max={max(z0_xs)}, z1_min={min(z1_xs)}"


def test_temporary_movable_bridge_per_round_isolation_and_exclusion():
    """A bridge_only controller moved to a totally different 3D spot between rounds must:
    1) Assist alignment within each round without colliding across rounds,
    2) Be completely excluded from the fused Map3DResult.leds and total_leds count."""
    rng = np.random.default_rng(42)
    # 30 permanent LEDs (0..29) + 12 temporary bridge LEDs (30..41)
    led_table = [
        LEDDescriptor(global_id=i, controller_id="wled-perm", controller_name="Permanent", led_index=i)
        for i in range(30)
    ] + [
        LEDDescriptor(global_id=30 + i, controller_id="wled-ammo4", controller_name="AMMO4", led_index=i)
        for i in range(12)
    ]

    perm_xyz = np.array(
        [[-1.2 + 0.08 * i, -0.6 + 0.5 * np.sin(i * 0.4), 0.3 * np.cos(i * 0.3)] for i in range(30)],
        dtype=np.float64,
    )
    # Round 1: AMMO4 sits on the LEFT side of the room (x ~ -1.5)
    bridge_spot1 = np.array(
        [[-1.5 + 0.04 * i, -0.4 + 0.05 * i, 0.5] for i in range(12)],
        dtype=np.float64,
    )
    # Round 2: AMMO4 is physically picked up and moved 3.5m away to the RIGHT side (x ~ +2.0)!
    bridge_spot2 = np.array(
        [[2.0 + 0.04 * i, -0.4 + 0.05 * i, -0.3] for i in range(12)],
        dtype=np.float64,
    )

    xyz_r1 = np.vstack([perm_xyz, bridge_spot1])
    xyz_r2 = np.vstack([perm_xyz, bridge_spot2])

    # Round 1 sees left half of permanent LEDs (0..19) + AMMO4 at spot 1
    r1_vis = list(range(20)) + list(range(30, 42))
    r1 = ScanRound(
        round_id="r1",
        created_at=1.0,
        views=[
            _make_camera_view("r1:c1", "r1", "c1", np.array([-2.2, 0.4, 3.4]), np.array([-0.6, -0.3, 0.0]), xyz_r1, r1_vis, rng),
            _make_camera_view("r1:c2", "r1", "c2", np.array([0.4, 0.5, 3.6]), np.array([-0.5, -0.3, 0.0]), xyz_r1, r1_vis, rng),
        ],
    )
    # Round 2 sees right half of permanent LEDs (10..29) + AMMO4 moved to spot 2!
    r2_vis = list(range(10, 30)) + list(range(30, 42))
    r2 = ScanRound(
        round_id="r2",
        created_at=2.0,
        views=[
            _make_camera_view("r2:c1", "r2", "c1", np.array([0.2, 0.4, 3.5]), np.array([0.8, -0.3, 0.0]), xyz_r2, r2_vis, rng),
            _make_camera_view("r2:c2", "r2", "c2", np.array([2.6, 0.5, 3.4]), np.array([0.9, -0.3, 0.0]), xyz_r2, r2_vis, rng),
        ],
    )

    res = solve_multi_round_3d([r1, r2], led_table, bridge_controller_ids={"wled-ammo4"})
    assert len(res.components) == 1
    assert res.total_leds == 30
    assert res.measured_count == 30
    assert res.bridge_led_count >= 20  # both placements solved cleanly as temporary tie-points
    assert all(l.controller_id != "wled-ammo4" for l in res.leds)

    est_pts = np.array([[l.x, l.y, l.z] for l in sorted(res.leds, key=lambda x: x.global_id)])
    rmse = _procrustes_rmse(est_pts, perm_xyz)
    assert rmse < 0.015, f"Movable bridge corrupted permanent LED map! RMSE={rmse}"


def test_asymmetric_fov_clustering_admits_narrow_cam_and_isolates_doorway_peek():
    """A portrait/narrow-FOV camera sharing >=50 LEDs (>=40% of its view, Jaccard >=0.10) with a
    wide-angle camera clusters into the same zone, while a thin cross-room doorway peek stays separate.
    """
    from ledmap.mapping.reconstruct import _find_connected_components

    def _stub_view(vid: str, gids: list[int]) -> ViewObservations:
        return ViewObservations(
            view_id=vid,
            round_id="r1",
            camera_id=vid,
            camera_name=vid,
            width=1920,
            height=1080,
            intrinsics=CameraIntrinsics(fx=1200, fy=1200, cx=960, cy=540, dist=[0.0] * 5, source="estimated_fov"),
            detections={g: [Candidate2D(u=100.0, v=100.0, score=0.9)] for g in gids},
        )

    # Wide outdoor phone sees LEDs 0..999; narrow iPhone Web Cam sees 0..149 (shared=150, jac=0.15, ov=1.0)
    wide_out = _stub_view("wide_out", list(range(0, 1000)))
    narrow_iphone = _stub_view("narrow_iphone", list(range(0, 150)) + list(range(1000, 1100)))  # sh=150, jac=0.136, ov=0.60
    # Indoor room camera sees indoor LEDs 2000..2199 plus a 20-LED window peek into outdoor 0..19 (jac=0.017)
    indoor_a = _stub_view("indoor_a", list(range(2000, 2200)) + list(range(0, 20)))
    indoor_b = _stub_view("indoor_b", list(range(2000, 2200)))

    comps = _find_connected_components([wide_out, narrow_iphone, indoor_a, indoor_b], min_shared=10, min_jaccard=0.18)
    comp_sets = [set(v.view_id for v in c) for c in comps]
    assert {"wide_out", "narrow_iphone"} in comp_sets
    assert {"indoor_a", "indoor_b"} in comp_sets
    assert len(comp_sets) == 2


def test_delete_single_camera_view_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from ledmap.api import server
    from ledmap.models import ProjectData

    orig_proj = server.state.project
    monkeypatch.setattr(server.state.store, "save", lambda _p: None)
    try:
        v1 = ViewObservations(
            view_id="r1:cam_good", round_id="r1", camera_id="cam_good", camera_name="Good Cam",
            width=640, height=480,
            intrinsics=CameraIntrinsics(fx=600, fy=600, cx=320, cy=240, dist=[0.0]*5, source="estimated_fov"),
            detections={0: [Candidate2D(u=100, v=100, score=0.9)]},
        )
        v2 = ViewObservations(
            view_id="r1:cam_bad", round_id="r1", camera_id="cam_bad", camera_name="Bad Cam",
            width=640, height=480,
            intrinsics=CameraIntrinsics(fx=600, fy=600, cx=320, cy=240, dist=[0.0]*5, source="estimated_fov"),
            detections={0: [Candidate2D(u=200, v=200, score=0.9)]},
        )
        server.state.project = ProjectData(
            name="del_view_test",
            created_at=1.0,
            led_table=[LEDDescriptor(global_id=0, controller_id="c1", controller_name="C1", led_index=0)],
            rounds=[ScanRound(round_id="r1", created_at=1.0, views=[v1, v2])],
        )
        server.state.busy = False
        server.state.scanning = False

        client = TestClient(server.app)
        resp = client.delete("/api/rounds/r1/views/cam_bad")
        assert resp.status_code == 200
        assert resp.json()["removed_view_id"] == "r1:cam_bad"
        assert len(server.state.project.rounds) == 1
        assert [v.camera_id for v in server.state.project.rounds[0].views] == ["cam_good"]
    finally:
        server.state.project = orig_proj


def test_strip_jump_spike_filter_bus_aware_endpoints_and_isolated_singletons():
    """Verify bus-aware interior & endpoint spike removal, pin-jump preservation, and
    multi-round isolated 2-view singleton rejection without scene-specific hacks.
    """
    from ledmap.mapping.reconstruct import _build_bus_bounds, _filter_strip_jump_spikes

    # Controller 1 has two physical pins: Bus 0 (0..9) along X at z=0, Bus 1 (10..19) along X at z=1.5
    # (legitimate 1.5m jump between led 9 and led 10!)
    # Plus an off-camera controller 2 (20..39) with 2 stray 2-view false-decode singletons floating in space.
    table = (
        [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Stairs", led_index=i) for i in range(20)]
        + [LEDDescriptor(global_id=20 + i, controller_id="c2", controller_name="OffCam", led_index=i) for i in range(20)]
    )
    pts_3d: dict[int, np.ndarray] = {}
    obs_by_gid: dict[int, dict[int, int]] = {}

    for i in range(10):
        pts_3d[i] = np.array([i * 0.03, 0.0, 0.0], dtype=np.float64)
        obs_by_gid[i] = {0: 0, 1: 0, 2: 0, 3: 0}
    for i in range(10, 20):
        pts_3d[i] = np.array([(i - 10) * 0.03, 0.0, 1.5], dtype=np.float64)
        obs_by_gid[i] = {0: 0, 1: 0, 2: 0, 3: 0}

    # Inject interior spike on Bus 0 (led 4 jumps 0.8m off the line)
    pts_3d[4] = np.array([0.12, 0.80, 0.0], dtype=np.float64)
    obs_by_gid[4] = {0: 0, 1: 0}

    # Inject endpoint spike on Bus 1 (last LED 19 jumps 1.2m back toward Bus 0)
    pts_3d[19] = np.array([0.05, 0.0, 0.2], dtype=np.float64)
    obs_by_gid[19] = {0: 0, 1: 0}

    # Inject 2 uncorroborated 2-view false-decode singletons on off-camera controller c2
    pts_3d[22] = np.array([0.5, 0.4, 0.7], dtype=np.float64)
    obs_by_gid[22] = {0: 0, 1: 0}
    pts_3d[27] = np.array([-0.4, -0.3, 1.1], dtype=np.float64)
    obs_by_gid[27] = {2: 0, 3: 0}

    bounds = _build_bus_bounds({"c1": [10, 10]})
    dropped = _filter_strip_jump_spikes(table, pts_3d, obs_by_gid, bounds, registered_count=12)

    assert dropped == 4
    # Interior spike, endpoint spike, and both off-camera 2-view singletons are removed
    assert 4 not in pts_3d
    assert 19 not in pts_3d
    assert 22 not in pts_3d
    assert 27 not in pts_3d
    # Legitimate pin-boundary endpoints (led 9 on Bus 0, led 10 on Bus 1) are preserved!
    assert 9 in pts_3d and 10 in pts_3d
    assert 0 in pts_3d and 18 in pts_3d


def test_anchored_patch_auto_detects_moved_strand_and_new_controller():
    """Verify Fast Anchored Patch Solve automatically detects a physically moved strand
    (without manual flagging), maps a newly added controller, keeps untouched LEDs bit-for-bit
    frozen, and emits valid_from_round epochs so a subsequent full re-solve agrees.
    """
    from ledmap.mapping.reconstruct import solve_anchored_patch_3d

    rng = np.random.default_rng(77)

    # Strip 1 (c1, 24 LEDs): untouched 3D helix/arch anchor
    t1 = np.linspace(0.0, 1.0, 24)
    s1 = np.column_stack([-0.8 + 1.6 * t1, -0.5 + 1.1 * t1 + 0.15 * np.sin(4 * t1), 0.12 * np.cos(3 * t1)])
    # Strip 2 (c2, 14 LEDs): initially on the right side
    t2 = np.linspace(0.0, 1.0, 14)
    s2_old = np.column_stack([0.6 + 0.12 * np.sin(3 * t2), -0.4 + 0.9 * t2, 0.25 + 0.1 * t2])

    xyz_initial = np.vstack([s1, s2_old])
    table_initial = (
        [LEDDescriptor(global_id=i, controller_id="c1", controller_name="Tree", led_index=i) for i in range(24)]
        + [LEDDescriptor(global_id=24 + i, controller_id="c2", controller_name="Fallen", led_index=i) for i in range(14)]
    )
    all_init_ids = list(range(38))
    center = np.array([0.0, 0.0, 0.1])
    v1 = _make_camera_view("r1:cA", "round_001", "cA", np.array([-1.4, 0.2, 2.8]), center, xyz_initial, all_init_ids, rng, noise_px=0.25)
    v2 = _make_camera_view("r1:cB", "round_001", "cB", np.array([1.4, 0.3, 2.7]), center, xyz_initial, all_init_ids, rng, noise_px=0.25)
    r1 = ScanRound(round_id="round_001", label="R1", mode="ternary_ecc", created_at=1.0, views=[v1, v2])
    base_map = solve_multi_round_3d([r1], table_initial, interpolate_occluded=True)
    assert base_map.measured_count >= 35

    # Read solved base coordinates in the output leveled frame so we construct a physical move in the exact world frame
    solved_base = {l.global_id: np.array([l.x, l.y, l.z]) for l in base_map.leds if l.source == "measured"}
    s1_base = np.array([solved_base[i] for i in range(24)])
    s2_base = np.array([solved_base[24 + i] for i in range(14)])

    # Physically move Strip 2 by a clear offset (+0.45, +0.25, +0.20) AND add brand-new Strip 3 (12 LEDs)
    move_vec = np.array([0.45, 0.25, 0.20])
    s2_moved = s2_base + move_vec
    t3 = np.linspace(0.0, 1.0, 12)
    s3_new = np.column_stack([-0.6 + 0.4 * t3, 0.1 + 0.5 * t3, -0.25 + 0.15 * np.sin(3 * t3)])

    xyz_after = np.vstack([s1_base, s2_moved, s3_new])
    table_after = table_initial + [
        LEDDescriptor(global_id=38 + i, controller_id="c3", controller_name="NewBox", led_index=i) for i in range(12)
    ]
    all_after_ids = list(range(50))
    # Capture 1 Patch/Update round (2 cameras) seeing untouched Strip 1 + moved Strip 2 + new Strip 3
    vp1 = _make_camera_view("r2:cA", "round_002", "cA", np.array([-1.3, 0.1, 2.9]), center, xyz_after, all_after_ids, rng, noise_px=0.25)
    vp2 = _make_camera_view("r2:cB", "round_002", "cB", np.array([1.5, 0.2, 2.6]), center, xyz_after, all_after_ids, rng, noise_px=0.25)
    r2 = ScanRound(round_id="round_002", label="R2 Patch", mode="patch_update", created_at=2.0, views=[vp1, vp2])

    res = solve_anchored_patch_3d(
        base_map,
        [(2, r2)],
        table_after,
        valid_from_round={},
        enforce_world_gravity=False,
    )
    assert res is not None, "Anchored patch solve should succeed with 2 anchored views"
    patched_map, info = res
    assert info["anchored_views"] == 2
    assert info["newly_mapped"] >= 10, f"Expected >=10 newly mapped LEDs on c3, got {info}"
    assert info["moved"] >= 10, f"Expected >=10 auto-detected moved LEDs on c2, got {info}"

    by_gid = {l.global_id: l for l in patched_map.leds}
    # 1. Untouched Strip 1 stayed bit-for-bit frozen (zero drift!)
    for i in range(24):
        p_after = np.array([by_gid[i].x, by_gid[i].y, by_gid[i].z])
        assert np.linalg.norm(p_after - s1_base[i]) < 1e-9

    # 2. Moved Strip 2 snapped to its new 3D position
    moved_errs = [
        float(np.linalg.norm(np.array([by_gid[24 + i].x, by_gid[24 + i].y, by_gid[24 + i].z]) - s2_moved[i]))
        for i in range(14)
        if by_gid[24 + i].source == "measured" and (24 + i) in info["valid_from_round_updates"]
    ]
    assert len(moved_errs) >= 10 and max(moved_errs) < 0.03

    # 3. Newly added Strip 3 snapped into the exact world frame
    new_errs = [
        float(np.linalg.norm(np.array([by_gid[38 + i].x, by_gid[38 + i].y, by_gid[38 + i].z]) - s3_new[i]))
        for i in range(12)
        if by_gid[38 + i].source == "measured"
    ]
    assert len(new_errs) >= 10 and max(new_errs) < 0.03

    # 4. Subsequent full re-solve honoring valid_from_round keeps Strip 2 at its NEW moved spot
    full_map = solve_multi_round_3d([r1, r2], table_after, valid_from_round=info["valid_from_round_updates"])
    full_by_gid = {l.global_id: l for l in full_map.leds if l.source == "measured"}
    common = [g for g in range(50) if g in full_by_gid]
    est_full = np.array([[full_by_gid[g].x, full_by_gid[g].y, full_by_gid[g].z] for g in common])
    gt_full = np.array([xyz_after[g] for g in common])
    assert _procrustes_rmse(est_full, gt_full) < 0.025


def test_anchored_patch_survives_single_pixel_noise_flood():
    """Verify two-stage quality-first PnP in solve_anchored_patch_3d anchors cleanly even when
    true multi-pixel anchor LEDs (<10% of matches) are drowned in 1-pixel false-decode specks.
    """
    from ledmap.mapping.reconstruct import solve_anchored_patch_3d

    rng = np.random.default_rng(2026)
    n_base = 380
    t = np.linspace(0.0, 1.0, n_base)
    xyz_base = np.column_stack([
        -1.2 + 2.4 * t,
        -0.7 * np.sin(5.0 * t) + 0.25 * (t - 0.5),
        0.25 * np.cos(7.0 * t),
    ])
    table_base = [
        LEDDescriptor(global_id=i, controller_id="c1", controller_name="Tree", led_index=i)
        for i in range(n_base)
    ]
    center = np.array([0.0, 0.0, 0.0])
    v1 = _make_camera_view("r1:cA", "round_001", "cA", np.array([-1.4, 0.1, 3.8]), center, xyz_base, list(range(n_base)), rng, noise_px=0.25)
    v2 = _make_camera_view("r1:cB", "round_001", "cB", np.array([1.4, -0.1, 3.7]), center, xyz_base, list(range(n_base)), rng, noise_px=0.25)
    r1 = ScanRound(round_id="round_001", label="R1", mode="ternary_ecc", created_at=1.0, views=[v1, v2])
    base_map = solve_multi_round_3d([r1], table_base, interpolate_occluded=False)
    assert base_map.measured_count >= 350

    solved_base = {l.global_id: np.array([l.x, l.y, l.z]) for l in base_map.leds if l.source == "measured"}
    base_gids = sorted(solved_base.keys())
    true_anchor_gids = base_gids[::14][:25]  # 25 true anchors
    noise_gids = [g for g in base_gids if g not in set(true_anchor_gids)][:350]

    n_new = 12
    t_new = np.linspace(0.0, 1.0, n_new)
    s_new = np.column_stack([-0.5 + 1.0 * t_new, -0.3 + 0.7 * t_new, 0.25 + 0.12 * np.sin(3.0 * t_new)])
    xyz_full = np.vstack([np.array([solved_base.get(i, xyz_base[i]) for i in range(n_base)]), s_new])
    table_after = table_base + [
        LEDDescriptor(global_id=n_base + i, controller_id="c2", controller_name="NewBox", led_index=i)
        for i in range(n_new)
    ]
    new_gids = list(range(n_base, n_base + n_new))

    def _noisy_patch_view(vid: str, cid: str, pos: np.ndarray) -> ViewObservations:
        vo = _make_camera_view(vid, "round_002", cid, pos, center, xyz_full, true_anchor_gids + new_gids, rng, noise_px=0.25)
        for cands in vo.detections.values():
            cands[0].psf_sigma = 1.5
        for ng in noise_gids:
            vo.detections[ng] = [
                Candidate2D(
                    u=float(rng.uniform(0.0, 1920.0)),
                    v=float(rng.uniform(0.0, 1080.0)),
                    score=0.72,
                    snr=40.0,
                    hamming_dist=1,
                    margin=0.11,
                    psf_sigma=0.5,
                    peak_intensity=140.0,
                )
            ]
        return vo

    vp1 = _noisy_patch_view("r2:cA", "cA", np.array([-1.4, 0.15, 3.5]))
    vp2 = _noisy_patch_view("r2:cB", "cB", np.array([1.5, -0.05, 3.3]))
    r2 = ScanRound(round_id="round_002", label="R2 Noisy Patch", mode="patch_update", created_at=2.0, views=[vp1, vp2])

    res = solve_anchored_patch_3d(
        base_map,
        [(2, r2)],
        table_after,
        valid_from_round={},
        enforce_world_gravity=False,
    )
    assert res is not None, "Two-stage PnP should anchor even when <7% of matches are true multi-pixel LEDs"
    patched_map, info = res
    assert info["anchored_views"] == 2
    assert info["newly_mapped"] >= 10, f"Expected >=10 newly mapped LEDs, got {info}"
    by_gid = {l.global_id: l for l in patched_map.leds}
    new_errs = [
        float(np.linalg.norm(np.array([by_gid[g].x, by_gid[g].y, by_gid[g].z]) - xyz_full[g]))
        for g in new_gids
        if by_gid[g].source == "measured"
    ]
    assert len(new_errs) >= 10 and max(new_errs) < 0.03
