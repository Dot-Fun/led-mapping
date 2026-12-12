"""Multi-Round 3D Reconstruction, Reflection Rejection (Strip Viterbi DP), and Sparse Bundle Adjustment."""
from __future__ import annotations

import math
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ledmap.models import (
    CameraIntrinsics,
    Candidate2D,
    ComponentSummary,
    LEDDescriptor,
    Map3DResult,
    MappedLED3D,
    ScanRound,
    SolvedCameraPose,
    ViewObservations,
)


def _K_from_intrinsics(intr: CameraIntrinsics) -> np.ndarray:
    return np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _dist_from_intrinsics(intr: CameraIntrinsics) -> np.ndarray:
    # Only trust stored distortion vectors from true OpenCV ChArUco calibration;
    # Android Camera2 JPEGs are already ISP-undistorted (and Camera2 LENS_DISTORTION order differs from OpenCV!).
    if intr.source != "charuco_calibrated":
        return np.zeros(5, dtype=np.float64)
    d = list(intr.dist[:5])
    while len(d) < 5:
        d.append(0.0)
    return np.array(d, dtype=np.float64)


def _undistort_uv(uv: tuple[float, float], K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Return normalized camera ray coords (x_n, y_n) with K=I."""
    pt = np.array([[[uv[0], uv[1]]]], dtype=np.float64)
    und = cv2.undistortPoints(pt, K, dist)
    return und[0, 0]


def _project_point(X: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    pts, _ = cv2.projectPoints(X.reshape(1, 3), rvec.reshape(3, 1), tvec.reshape(3, 1), K, dist)
    return pts[0, 0]


def _triangulate_dlt(proj_mats: list[np.ndarray], norm_pts: list[np.ndarray]) -> np.ndarray | None:
    """Linear multi-view DLT triangulation using normalized coordinates (P = [R | t])."""
    if len(proj_mats) < 2:
        return None
    rows = []
    for P, (x, y) in zip(proj_mats, norm_pts):
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-10:
        return None
    return Xh[:3] / Xh[3]


def _triangulation_angle_deg(X: np.ndarray, cam_centers: list[np.ndarray]) -> float:
    max_ang = 0.0
    rays = []
    for c in cam_centers:
        v = X - c
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            rays.append(v / n)
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            cos_a = float(np.clip(np.dot(rays[i], rays[j]), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            if ang > max_ang:
                max_ang = ang
    return max_ang


def _cam_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (-R.T @ t.reshape(3, 1)).ravel()


def _rotation_align_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix R such that R @ src == dst (both unit 3-vectors)."""
    a = src / max(float(np.linalg.norm(src)), 1e-8)
    b = dst / max(float(np.linalg.norm(dst)), 1e-8)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-7:
        return np.eye(3, dtype=np.float64) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _euler_xyz_matrix(deg: list[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(a) for a in deg]
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float64)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _find_connected_components(
    views: list[ViewObservations], min_shared: int = 8, min_jaccard: float = 0.0
) -> list[list[ViewObservations]]:
    """Partition camera views across all rounds into connected co-visibility components.

    When `min_jaccard > 0`, thin doorway/window views peeking at a handful of LEDs across a
    much larger room (low |A∩B|/|A∪B|) do NOT prematurely fuse separate rooms into one brittle
    incremental tree; each room solves cleanly at close-up accuracy first, then merges via
    strict 7-DOF Sim(3) in Stage 4.5!

    At the same time, a tighter-FOV/portrait camera (e.g., iPhone Web Cam) looking directly at
    the same scene as a wide-angle phone shares many LEDs (`shared >= 50`), covering `>= 40%`
    of the narrower view (`overlap_coeff >= 0.40`) with `jaccard >= 0.10`, even when symmetric
    Jaccard falls below `0.18` due to the wide camera seeing 3x more area. Those nested same-room
    pairs are admitted cleanly while thin cross-room peeks stay separated.
    """
    n = len(views)
    if n == 0:
        return []
    led_sets = [set(v.detections.keys()) for v in views]
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i in range(n):
        si = led_sets[i]
        for j in range(i + 1, n):
            sj = led_sets[j]
            shared = len(si & sj)
            if shared < min_shared:
                continue
            if min_jaccard > 0.0:
                union = len(si | sj)
                jac = (shared / union) if union > 0 else 0.0
                min_sz = min(len(si), len(sj))
                overlap_coeff = (shared / min_sz) if min_sz > 0 else 0.0
                asymmetric_same_room = shared >= 50 and jac >= 0.10 and overlap_coeff >= 0.40
                if jac < min_jaccard and not asymmetric_same_room:
                    continue
            adj[i].add(j)
            adj[j].add(i)

    visited: set[int] = set()
    comps: list[list[ViewObservations]] = []
    for i in range(n):
        if i in visited:
            continue
        stack = [i]
        comp_idx: list[int] = []
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp_idx.append(u)
            stack.extend(adj[u] - visited)
        comps.append([views[k] for k in sorted(comp_idx)])
    comps.sort(key=lambda c: len(set().union(*(set(v.detections.keys()) for v in c))), reverse=True)
    return comps


def _robust_cam_span(centers_arr: np.ndarray) -> float:
    """Estimate spatial camera span while ignoring single escaped outlier poses."""
    n = len(centers_arr)
    if n < 2:
        return 0.0
    if n <= 4:
        return float(np.linalg.norm(centers_arr.max(axis=0) - centers_arr.min(axis=0)))
    p5 = np.percentile(centers_arr, 5, axis=0)
    p95 = np.percentile(centers_arr, 95, axis=0)
    span = float(np.linalg.norm(p95 - p5))
    if span <= 1e-6:
        span = float(np.linalg.norm(centers_arr.max(axis=0) - centers_arr.min(axis=0)))
    return span


def _enumerate_led_hypotheses(
    gid: int,
    registered_views: list[int],
    views: list[ViewObservations],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    Ks: dict[int, np.ndarray],
    dists: dict[int, np.ndarray],
    max_reproj_px: float = 12.0,
    min_parallax_deg: float = 5.0,
    min_baseline: float = 0.25,
    max_seed_views: int = 12,
    distinct_cam_min_baseline: float | None = None,
) -> list[tuple[np.ndarray, dict[int, int], float, float]]:
    """Generate multi-view 3D hypotheses for one LED from all candidate 2D blobs (including reflections).

    Enforces a scale-adaptive baseline for same-camera multi-round pairs while letting distinct
    physical cameras captured at close range triangulate cleanly whenever true parallax passes.
    """
    obs_views = [vi for vi in registered_views if gid in views[vi].detections and views[vi].detections[gid]]
    if len(obs_views) < 2:
        return []

    P_mats = {}
    centers = {}
    for vi in obs_views:
        rvec, tvec = poses[vi]
        R, _ = cv2.Rodrigues(rvec)
        P_mats[vi] = np.hstack([R, tvec.reshape(3, 1)])
        centers[vi] = _cam_center(R, tvec)

    # Seed hypotheses from well-separated pairs of views' candidate blobs (at most top 3 per view)
    hypotheses: list[tuple[np.ndarray, dict[int, int], float, float]] = []
    seen_sets: set[frozenset[tuple[int, int]]] = set()

    # Count distinct physical cameras per round so close-up stereo pairs rank ahead of stray views
    cams_in_round: dict[str, set[str]] = defaultdict(set)
    for vi in obs_views:
        cams_in_round[views[vi].round_id].add(views[vi].camera_id)

    # Prioritize calibrated cameras, exact codewords (hd == 0), multi-camera rounds, and blob scores
    obs_views_ranked = sorted(
        obs_views,
        key=lambda vi: (
            1 if views[vi].intrinsics.source != "estimated_fov" else 0,
            1 if views[vi].detections[gid][0].hamming_dist == 0 else 0,
            1 if len(cams_in_round[views[vi].round_id]) >= 2 else 0,
            views[vi].detections[gid][0].score,
        ),
        reverse=True,
    )
    all_c = np.array([centers[vi] for vi in obs_views_ranked], dtype=np.float64)
    cam_span = _robust_cam_span(all_c) if len(all_c) >= 2 else 1.0
    if cam_span <= 1e-6:
        cam_span = 1.0
    eff_min_base_same = min(min_baseline, max(0.03, 0.04 * cam_span))
    eff_min_base_diff = (
        min(eff_min_base_same, float(distinct_cam_min_baseline))
        if distinct_cam_min_baseline is not None
        else min(eff_min_base_same, 0.03)
    )
    dedup_same = min(0.05, eff_min_base_same)
    dedup_diff = min(0.05, eff_min_base_diff)
    seed_views: list[int] = []
    for vi in obs_views_ranked:
        ok_seed = True
        for sv in seed_views:
            if views[vi].round_id == views[sv].round_id and views[vi].camera_id != views[sv].camera_id:
                continue
            req_d = dedup_same if views[vi].camera_id == views[sv].camera_id else dedup_diff
            if float(np.linalg.norm(centers[vi] - centers[sv])) < req_d:
                ok_seed = False
                break
        if ok_seed:
            seed_views.append(vi)
        if len(seed_views) >= max_seed_views:
            break
    if len(seed_views) < 2:
        seed_views = obs_views_ranked[:max_seed_views]
    for a_idx in range(len(seed_views)):
        va = seed_views[a_idx]
        cands_a = views[va].detections[gid][:3]
        for b_idx in range(a_idx + 1, len(seed_views)):
            vb = seed_views[b_idx]
            same_cam = views[va].camera_id == views[vb].camera_id
            req_base = eff_min_base_same if same_cam else eff_min_base_diff
            pair_base = float(np.linalg.norm(centers[va] - centers[vb]))
            if pair_base < req_base:
                continue
            pair_min_ang = min_parallax_deg if same_cam else min(min_parallax_deg, 3.0)
            cands_b = views[vb].detections[gid][:3]
            for ca_i, ca in enumerate(cands_a):
                na = _undistort_uv((ca.u, ca.v), Ks[va], dists[va])
                for cb_i, cb in enumerate(cands_b):
                    nb = _undistort_uv((cb.u, cb.v), Ks[vb], dists[vb])
                    X0 = _triangulate_dlt([P_mats[va], P_mats[vb]], [na, nb])
                    if X0 is None or not np.all(np.isfinite(X0)):
                        continue
                    z_a = float((P_mats[va] @ np.append(X0, 1.0))[2])
                    z_b = float((P_mats[vb] @ np.append(X0, 1.0))[2])
                    if z_a <= 0.05 or z_b <= 0.05 or z_a > 200.0 or z_b > 200.0:
                        continue
                    if _triangulation_angle_deg(X0, [centers[va], centers[vb]]) < pair_min_ang:
                        continue
                    pa = _project_point(X0, poses[va][0], poses[va][1], Ks[va], dists[va])
                    pb = _project_point(X0, poses[vb][0], poses[vb][1], Ks[vb], dists[vb])
                    ea = float(np.hypot(pa[0] - ca.u, pa[1] - ca.v))
                    eb = float(np.hypot(pb[0] - cb.u, pb[1] - cb.v))
                    if ea > max_reproj_px or eb > max_reproj_px:
                        continue

                    # Collect consensus across ALL observing views
                    chosen: dict[int, int] = {va: ca_i, vb: cb_i}
                    for vc in obs_views:
                        if vc in chosen:
                            continue
                        z_c = float((P_mats[vc] @ np.append(X0, 1.0))[2])
                        if z_c <= 0.05 or z_c > 200.0:
                            continue
                        pc = _project_point(X0, poses[vc][0], poses[vc][1], Ks[vc], dists[vc])
                        best_ci = -1
                        best_err = max_reproj_px
                        for ci, cand in enumerate(views[vc].detections[gid][:3]):
                            err = float(np.hypot(pc[0] - cand.u, pc[1] - cand.v))
                            if err < best_err:
                                best_err = err
                                best_ci = ci
                        if best_ci >= 0:
                            chosen[vc] = best_ci

                    key = frozenset(chosen.items())
                    if key in seen_sets:
                        continue
                    seen_sets.add(key)

                    # Re-triangulate with all supporting views
                    ps = [P_mats[v] for v in chosen]
                    ns = [
                        _undistort_uv(
                            (views[v].detections[gid][ci].u, views[v].detections[gid][ci].v),
                            Ks[v],
                            dists[v],
                        )
                        for v, ci in chosen.items()
                    ]
                    X = _triangulate_dlt(ps, ns)
                    if X is None or not np.all(np.isfinite(X)):
                        continue
                    ang = _triangulation_angle_deg(X, [centers[v] for v in chosen])
                    chosen_min_ang = min(min_parallax_deg, 3.0) if len({views[v].camera_id for v in chosen}) >= 2 else min_parallax_deg
                    if ang < chosen_min_ang:
                        continue

                    errs = []
                    cand_scores = []
                    distinct_cams = len({views[v].camera_id for v in chosen})
                    for v, ci in chosen.items():
                        cand = views[v].detections[gid][ci]
                        proj = _project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v])
                        errs.append(float(np.hypot(proj[0] - cand.u, proj[1] - cand.v)))
                        cand_scores.append(cand.score)
                    mean_err = float(np.mean(errs))
                    if mean_err > max_reproj_px:
                        continue
                    # Favor more distinct physical viewpoints, stronger parallax, higher blob score, lower reproj error
                    quality = 4.0 * distinct_cams + 1.5 * len(chosen) + 0.1 * min(ang, 45.0) + 2.0 * float(np.mean(cand_scores)) - 0.5 * mean_err
                    hypotheses.append((X, chosen, mean_err, quality))

    hypotheses.sort(key=lambda h: h[3], reverse=True)
    return hypotheses[:8]


def _viterbi_select_strip_hypotheses(
    led_table: list[LEDDescriptor],
    hypotheses_by_gid: dict[int, list[tuple[np.ndarray, dict[int, int], float, float]]],
    bus_bounds_by_ctrl: dict[str, list[int]] | None = None,
    frozen_anchors: dict[int, np.ndarray] | None = None,
) -> dict[int, tuple[np.ndarray, dict[int, int], float]]:
    """Run Strip Viterbi Dynamic Programming per WLED controller (and per pin when bounds are
    known) to reject reflections/ghosts.

    Optionally pins untouched frozen anchors as single-hypothesis strip nodes so recovered gaps
    choose physically continuous on-strip hypotheses rather than spurious multi-view ghosts.
    """
    all_hyps = dict(hypotheses_by_gid)
    anchor_gids: set[int] = set()
    if frozen_anchors:
        for g, X in frozen_anchors.items():
            if g not in all_hyps:
                all_hyps[g] = [(X, {}, 0.0, 100.0)]
                anchor_gids.add(g)

    selected: dict[int, tuple[np.ndarray, dict[int, int], float]] = {}

    # Group LED descriptors by controller (and physical pin when bounds are known), sorted by led_index
    by_group: dict[Any, list[LEDDescriptor]] = defaultdict(list)
    for d in led_table:
        key: Any = (
            (d.controller_id, _bus_index(bus_bounds_by_ctrl, d.controller_id, d.led_index))
            if bus_bounds_by_ctrl
            else d.controller_id
        )
        by_group[key].append(d)

    for descs in by_group.values():
        descs.sort(key=lambda d: d.led_index)
        obs_descs = [d for d in descs if d.global_id in all_hyps and all_hyps[d.global_id]]
        if not obs_descs:
            continue

        # Estimate typical single-step distance from high-confidence unambiguous adjacent pairs
        step_dists = []
        for a, b in zip(obs_descs, obs_descs[1:]):
            gap = b.led_index - a.led_index
            if gap <= 0:
                continue
            ha = all_hyps[a.global_id]
            hb = all_hyps[b.global_id]
            if len(ha) == 1 and len(hb) == 1:
                step_dists.append(float(np.linalg.norm(hb[0][0] - ha[0][0])) / gap)
        if not step_dists:
            # Fallback using top-1 hypotheses
            for a, b in zip(obs_descs, obs_descs[1:]):
                gap = max(1, b.led_index - a.led_index)
                step_dists.append(
                    float(np.linalg.norm(all_hyps[b.global_id][0][0] - all_hyps[a.global_id][0][0])) / gap
                )
        typical_step = float(np.percentile(step_dists, 75)) if step_dists else 0.1
        max_step = max(typical_step * 2.8, 1e-3)

        # Dynamic Programming over obs_descs
        M = len(obs_descs)
        dp_cost: list[list[float]] = []
        dp_prev: list[list[int]] = []

        for idx, d in enumerate(obs_descs):
            hyps = all_hyps[d.global_id]
            unary = [-h[3] for h in hyps]  # minimize negative quality
            if idx == 0:
                dp_cost.append(unary)
                dp_prev.append([-1] * len(hyps))
                continue

            prev_d = obs_descs[idx - 1]
            prev_hyps = all_hyps[prev_d.global_id]
            gap = max(1, d.led_index - prev_d.led_index)
            limit = max_step * min(gap, 8)  # allow clean breaks over large occluded gaps

            cur_costs = []
            cur_prevs = []
            for hi, h in enumerate(hyps):
                best_c = float("inf")
                best_p = 0
                for pi, ph in enumerate(prev_hyps):
                    dist = float(np.linalg.norm(h[0] - ph[0]))
                    # Robust upper-bound penalty: zero penalty if within physical wire length,
                    # steep but capped penalty if jumping impossibly far (like to a mirror reflection)
                    excess = max(0.0, dist - limit) / max(typical_step, 1e-3)
                    trans_cost = min(excess * 3.0, 25.0)
                    total = dp_cost[idx - 1][pi] + trans_cost + unary[hi]
                    if total < best_c:
                        best_c = total
                        best_p = pi
                cur_costs.append(best_c)
                cur_prevs.append(best_p)
            dp_cost.append(cur_costs)
            dp_prev.append(cur_prevs)

        # Backtrack optimal chain
        best_last = int(np.argmin(dp_cost[-1]))
        chosen_indices = [0] * M
        cur = best_last
        for idx in range(M - 1, -1, -1):
            chosen_indices[idx] = cur
            cur = dp_prev[idx][cur]

        for d, hi in zip(obs_descs, chosen_indices):
            if d.global_id in anchor_gids:
                continue
            h = all_hyps[d.global_id][hi]
            selected[d.global_id] = (h[0], h[1], h[2])

    return selected


def _evaluate_seed_pose(
    R1: np.ndarray,
    t1: np.ndarray,
    pts0_n: np.ndarray,
    pts1_n: np.ndarray,
    uv0: np.ndarray,
    uv1: np.ndarray,
    K0: np.ndarray,
    dist0: np.ndarray,
    K1: np.ndarray,
    dist1: np.ndarray,
    max_reproj_px: float = 12.0,
) -> tuple[int, float, float, dict[int, np.ndarray]]:
    """Score a candidate relative pose (R1, t1) by inlier count, median reproj error, and parallax."""
    r0 = np.zeros(3, dtype=np.float64)
    t0 = np.zeros(3, dtype=np.float64)
    r1, _ = cv2.Rodrigues(R1)
    r1 = r1.ravel()
    t1 = t1.ravel()
    tnorm = float(np.linalg.norm(t1))
    if tnorm < 1e-6:
        return 0, 999.0, 0.0, {}
    t1 = t1 / tnorm

    P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = np.hstack([R1, t1.reshape(3, 1)])
    c0 = np.zeros(3, dtype=np.float64)
    c1 = _cam_center(R1, t1)

    pts_out: dict[int, np.ndarray] = {}
    errs: list[float] = []
    angs: list[float] = []
    for idx in range(len(pts0_n)):
        X = _triangulate_dlt([P0, P1], [pts0_n[idx], pts1_n[idx]])
        if X is None or not np.all(np.isfinite(X)):
            continue
        z0 = float(X[2])
        z1 = float((P1 @ np.append(X, 1.0))[2])
        if z0 <= 0.1 or z1 <= 0.1 or z0 > 200.0 or z1 > 200.0:
            continue
        ang = _triangulation_angle_deg(X, [c0, c1])
        if ang < 1.5:
            continue
        p0 = _project_point(X, r0, t0, K0, dist0)
        p1 = _project_point(X, r1, t1, K1, dist1)
        e0 = float(np.hypot(p0[0] - uv0[idx, 0], p0[1] - uv0[idx, 1]))
        e1 = float(np.hypot(p1[0] - uv1[idx, 0], p1[1] - uv1[idx, 1]))
        if e0 < max_reproj_px and e1 < max_reproj_px:
            pts_out[idx] = X
            errs.append(0.5 * (e0 + e1))
            angs.append(ang)

    if not errs:
        return 0, 999.0, 0.0, {}
    return len(pts_out), float(np.median(errs)), float(np.median(angs)), pts_out


def _solve_best_seed_pose(
    pts0_n: np.ndarray,
    pts1_n: np.ndarray,
    uv0: np.ndarray,
    uv1: np.ndarray,
    K0: np.ndarray,
    dist0: np.ndarray,
    K1: np.ndarray,
    dist1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]] | None:
    """Dual-model COLMAP/ORB-SLAM initialization: evaluates BOTH Essential Matrix AND Homography
    decomposition so mostly-planar walls (like indoor wall trees) never collapse into a degenerate cone!
    """
    mean_f = 0.5 * (K0[0, 0] + K1[0, 0])
    candidates: list[tuple[np.ndarray, np.ndarray]] = []

    # Model A: Essential Matrix (strong for full 3D scenes)
    E, emask = cv2.findEssentialMat(
        pts0_n, pts1_n, np.eye(3), method=cv2.RANSAC, prob=0.9995, threshold=4.5 / max(mean_f, 200.0)
    )
    if E is not None:
        for k in range(0, E.shape[0], 3):
            Ek = E[k : k + 3, :3]
            if Ek.shape != (3, 3):
                continue
            try:
                R_a, R_b, t_a = cv2.decomposeEssentialMat(Ek)
                for R_cand in (R_a, R_b):
                    for t_cand in (t_a, -t_a):
                        candidates.append((R_cand, t_cand.ravel()))
            except cv2.error:
                pass

    # Model B: Homography Decomposition (exact on planar / near-planar scenes like wall LED trees!)
    if len(pts0_n) >= 4:
        H, _ = cv2.findHomography(pts0_n, pts1_n, method=cv2.RANSAC, ransacReprojThreshold=6.0 / max(mean_f, 200.0))
        if H is not None and H.shape == (3, 3):
            try:
                n_sols, Rs, ts, _ = cv2.decomposeHomographyMat(H, np.eye(3))
                for s in range(n_sols):
                    candidates.append((Rs[s], ts[s].ravel()))
            except cv2.error:
                pass

    best_score = -1.0
    best_out: tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]] | None = None
    for R_c, t_c in candidates:
        n_in, med_err, med_ang, pts_map = _evaluate_seed_pose(
            R_c, t_c, pts0_n, pts1_n, uv0, uv1, K0, dist0, K1, dist1, max_reproj_px=14.0
        )
        if n_in < 6:
            continue
        # Strongly favor high inlier coverage (both wall AND off-plane stairs!), low reproj error,
        # and healthy triangulation parallax (rejecting near-0-baseline false solutions!)
        ang_bonus = min(med_ang, 30.0) / 15.0
        score = n_in * (1.0 + 0.5 * ang_bonus) - 2.0 * med_err
        if score > best_score:
            best_score = score
            tn = max(float(np.linalg.norm(t_c)), 1e-6)
            best_out = (R_c, t_c / tn, pts_map)

    return best_out


def _run_sparse_bundle_adjustment(
    registered_views: list[int],
    views: list[ViewObservations],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    Ks: dict[int, np.ndarray],
    dists: dict[int, np.ndarray],
    points_3d: dict[int, np.ndarray],
    obs_by_gid: dict[int, dict[int, int]],
    max_nfev: int = 50,
    loss: str = "cauchy",
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Global Robust Sparse Bundle Adjustment using SciPy TRF with explicit Jacobian sparsity.

    Jointly refines camera poses, 3D LED points, (fx, k1) for estimated_fov cameras, and
    enforces a hardware IMU gravity prior across all Android cameras carrying gravity_cam so
    narrow-angle room bridges can never twist or tilt a secondary fixture out of plumb!
    """
    if len(registered_views) < 2 or len(points_3d) < 4:
        return poses, points_3d, Ks, dists

    cam_order = list(registered_views)
    cam_to_idx = {vi: i for i, vi in enumerate(cam_order)}
    pt_order = sorted(points_3d.keys())
    pt_to_idx = {gid: i for i, gid in enumerate(pt_order)}

    obs_cam: list[int] = []
    obs_pt: list[int] = []
    obs_uv: list[tuple[float, float]] = []
    for gid in pt_order:
        for vi, ci in obs_by_gid[gid].items():
            if vi not in cam_to_idx:
                continue
            cand = views[vi].detections[gid][ci]
            obs_cam.append(cam_to_idx[vi])
            obs_pt.append(pt_to_idx[gid])
            obs_uv.append((cand.u, cand.v))

    n_obs = len(obs_cam)
    n_cams = len(cam_order)
    n_pts = len(pt_order)
    if n_obs < 8:
        return poses, points_3d, Ks, dists

    # Identify uncalibrated (estimated_fov) cameras whose focal length + radial distortion (fx, k1)
    # should be jointly refined in BA — fixes wide-angle edge bending (e.g. EMEET PIXY)!
    has_calibrated = any(views[vi].intrinsics.source != "estimated_fov" for vi in cam_order)
    opt_f_cams = [
        i for i, vi in enumerate(cam_order) if has_calibrated and views[vi].intrinsics.source == "estimated_fov"
    ]
    cam_to_fvar = {ci: fi for fi, ci in enumerate(opt_f_cams)}

    cam0_r, cam0_t = poses[cam_order[0]]
    cam1_t_norm = max(float(np.linalg.norm(poses[cam_order[1]][1])), 1e-4)

    n_cam_vars = (n_cams - 1) * 6
    n_f_vars = len(opt_f_cams) * 2  # (fx, k1) per uncalibrated camera
    pt_offset = n_cam_vars + n_f_vars
    x0 = np.empty(pt_offset + n_pts * 3, dtype=np.float64)
    for i in range(1, n_cams):
        r, t = poses[cam_order[i]]
        base = (i - 1) * 6
        x0[base : base + 3] = r.ravel()
        x0[base + 3 : base + 6] = t.ravel()
    for fi, ci in enumerate(opt_f_cams):
        x0[n_cam_vars + fi * 2] = float(Ks[cam_order[ci]][0, 0])
        x0[n_cam_vars + fi * 2 + 1] = float(dists[cam_order[ci]][0])
    for j, gid in enumerate(pt_order):
        base = pt_offset + j * 3
        x0[base : base + 3] = points_3d[gid].ravel()

    # Collect hardware IMU gravity vectors (unit down in OpenCV camera frame) for gravity prior
    grav_unit_by_ci: dict[int, np.ndarray] = {}
    for ci, vi in enumerate(cam_order):
        gv = views[vi].gravity_cam
        if gv and len(gv) == 3:
            g_arr = np.asarray(gv, dtype=np.float64)
            gn = float(np.linalg.norm(g_arr))
            if gn > 0.1:
                grav_unit_by_ci[ci] = g_arr / gn

    grav_priors: list[tuple[int, np.ndarray]] = []
    g_world_ref: np.ndarray | None = None
    if len(grav_unit_by_ci) >= 2:
        ref_ci = min(grav_unit_by_ci.keys())
        R_ref, _ = cv2.Rodrigues(poses[cam_order[ref_ci]][0])
        g_world_ref = (R_ref.T @ grav_unit_by_ci[ref_ci]).ravel()
        g_world_ref = g_world_ref / max(float(np.linalg.norm(g_world_ref)), 1e-6)
        for ci, g_u in grav_unit_by_ci.items():
            if ci > 0 and ci != ref_ci:
                grav_priors.append((ci, g_u))

    grav_res_offset = n_obs * 2 + 1
    n_res = grav_res_offset + len(grav_priors) * 3
    sparsity = lil_matrix((n_res, len(x0)), dtype=int)
    for k in range(n_obs):
        ci = obs_cam[k]
        pi = obs_pt[k]
        if ci > 0:
            c_base = (ci - 1) * 6
            sparsity[2 * k : 2 * k + 2, c_base : c_base + 6] = 1
        if ci in cam_to_fvar:
            fb = n_cam_vars + cam_to_fvar[ci] * 2
            sparsity[2 * k : 2 * k + 2, fb : fb + 2] = 1
        p_base = pt_offset + pi * 3
        sparsity[2 * k : 2 * k + 2, p_base : p_base + 3] = 1
    sparsity[2 * n_obs, 3:6] = 1
    for gk, (ci, _) in enumerate(grav_priors):
        c_base = (ci - 1) * 6
        sparsity[grav_res_offset + gk * 3 : grav_res_offset + (gk + 1) * 3, c_base : c_base + 3] = 1

    obs_cam_arr = np.asarray(obs_cam, dtype=np.int32)
    obs_pt_arr = np.asarray(obs_pt, dtype=np.int32)
    obs_uv_arr = np.asarray(obs_uv, dtype=np.float64)
    K_base_list = [Ks[vi].copy() for vi in cam_order]
    dist_base_list = [dists[vi].copy() for vi in cam_order]
    by_cam_indices = [np.nonzero(obs_cam_arr == i)[0] for i in range(n_cams)]

    def residuals(params: np.ndarray) -> np.ndarray:
        res = np.empty(n_res, dtype=np.float64)
        pts3 = params[pt_offset:].reshape(n_pts, 3)

        for i in range(n_cams):
            idxs = by_cam_indices[i]
            if len(idxs) == 0:
                continue
            if i == 0:
                r, t = cam0_r, cam0_t
            else:
                b = (i - 1) * 6
                r = params[b : b + 3]
                t = params[b + 3 : b + 6]
            Ki = K_base_list[i]
            di = dist_base_list[i]
            if i in cam_to_fvar:
                fb = n_cam_vars + cam_to_fvar[i] * 2
                fval = max(200.0, float(params[fb]))
                k1val = float(np.clip(params[fb + 1], -0.8, 0.8))
                Ki = Ki.copy()
                Ki[0, 0] = fval
                Ki[1, 1] = fval
                di = di.copy()
                di[0] = k1val
            proj, _ = cv2.projectPoints(
                pts3[obs_pt_arr[idxs]], r.reshape(3, 1), t.reshape(3, 1), Ki, di
            )
            diff = proj.reshape(-1, 2) - obs_uv_arr[idxs]
            res[2 * idxs] = diff[:, 0]
            res[2 * idxs + 1] = diff[:, 1]

        t1 = params[3:6]
        res[2 * n_obs] = 10.0 * (float(np.linalg.norm(t1)) - cam1_t_norm)
        if g_world_ref is not None:
            for gk, (ci, g_u) in enumerate(grav_priors):
                b = (ci - 1) * 6
                R_ci, _ = cv2.Rodrigues(params[b : b + 3])
                g_est = (R_ci.T @ g_u).ravel()
                # Soft hardware gravity constraint (~0.5 px per degree of tilt error)
                res[grav_res_offset + gk * 3 : grav_res_offset + (gk + 1) * 3] = 28.0 * (g_est - g_world_ref)
        return res

    result = least_squares(
        residuals,
        x0,
        jac_sparsity=sparsity,
        method="trf",
        loss=loss,
        f_scale=2.0,
        x_scale="jac",
        max_nfev=max_nfev,
    )

    opt = result.x
    new_poses = dict(poses)
    for i in range(1, n_cams):
        b = (i - 1) * 6
        new_poses[cam_order[i]] = (opt[b : b + 3].copy(), opt[b + 3 : b + 6].copy())
    new_Ks = {vi: K.copy() for vi, K in Ks.items()}
    new_dists = {vi: d.copy() for vi, d in dists.items()}
    for fi, ci in enumerate(opt_f_cams):
        fb = n_cam_vars + fi * 2
        fval = max(200.0, float(opt[fb]))
        k1val = float(np.clip(opt[fb + 1], -0.8, 0.8))
        new_Ks[cam_order[ci]][0, 0] = fval
        new_Ks[cam_order[ci]][1, 1] = fval
        new_dists[cam_order[ci]][0] = k1val
    new_pts = {}
    pts3 = opt[pt_offset:].reshape(n_pts, 3)
    for j, gid in enumerate(pt_order):
        new_pts[gid] = pts3[j].copy()
    return new_poses, new_pts, new_Ks, new_dists


def _build_bus_bounds(controller_bus_lengths: dict[str, list[int]] | None) -> dict[str, list[int]]:
    bus_bounds_by_ctrl: dict[str, list[int]] = {}
    for cid_b, blens in (controller_bus_lengths or {}).items():
        if len(blens) >= 2:
            cum = 0
            bounds: list[int] = []
            for bl in blens:
                cum += max(0, int(bl))
                bounds.append(cum)
            bus_bounds_by_ctrl[cid_b] = bounds
    return bus_bounds_by_ctrl


def _bus_index(bus_bounds_by_ctrl: dict[str, list[int]], cid_b: str, led_idx: int) -> int:
    bounds = bus_bounds_by_ctrl.get(cid_b)
    if not bounds:
        return 0
    for bi, hi in enumerate(bounds):
        if led_idx < hi:
            return bi
    return len(bounds)


def _prune_bad_observations(
    registered: list[int],
    comp_views: list[ViewObservations],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    Ks: dict[int, np.ndarray],
    dists: dict[int, np.ndarray],
    pts_3d: dict[int, np.ndarray],
    obs_by_gid: dict[int, dict[int, int]],
    max_err_px: float = 6.0,
    min_parallax_deg: float = 5.0,
    ba_max_nfev: int = 35,
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray]],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    bool,
]:
    """Drop single noisy/shaken view observations (> max_err_px) whenever >= 2 well-separated
    clean views remain (>= min_parallax_deg), then polish with a bounded Cauchy BA pass.
    """
    pruned_any = False
    cam_centers: dict[int, np.ndarray] = {}
    for v in registered:
        Rv, _ = cv2.Rodrigues(poses[v][0])
        cam_centers[v] = _cam_center(Rv, poses[v][1])
    for gid in list(pts_3d.keys()):
        X = pts_3d[gid]
        obs_map = obs_by_gid.get(gid, {})
        if len(obs_map) <= 2:
            continue
        scored: list[tuple[float, int, int]] = []
        for v, ci in obs_map.items():
            cands = comp_views[v].detections.get(gid)
            if not cands or ci >= len(cands):
                continue
            cand = cands[ci]
            proj = _project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v])
            scored.append((float(np.hypot(proj[0] - cand.u, proj[1] - cand.v)), v, ci))
        good = [(e, v, ci) for e, v, ci in scored if e <= max_err_px]
        if len(good) >= 2 and len(good) < len(scored):
            g_views = [v for _, v, _ in good]
            ang_g = _triangulation_angle_deg(X, [cam_centers[v] for v in g_views])
            if ang_g >= min_parallax_deg:
                obs_by_gid[gid] = {v: ci for _, v, ci in good}
                pruned_any = True
    if pruned_any:
        poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
            registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=ba_max_nfev, loss="cauchy"
        )
    return poses, pts_3d, Ks, dists, pruned_any


def _filter_strip_jump_spikes(
    solver_led_table: list[LEDDescriptor],
    pts_3d: dict[int, np.ndarray],
    obs_by_gid: dict[int, dict[int, int]],
    bus_bounds_by_ctrl: dict[str, list[int]],
    registered_count: int = 0,
) -> int:
    """Drop physically impossible strip-jump spikes (interior and per-bus endpoints) and
    uncorroborated isolated 2-view false-decode singletons in multi-round solves.

    Partitions every controller by its physical WLED pin boundaries (`bus_bounds_by_ctrl`) so
    legitimate jumps between separate pins are never mistaken for spikes.
    """
    by_bus: dict[tuple[str, int], list[LEDDescriptor]] = defaultdict(list)
    for d in solver_led_table:
        by_bus[(d.controller_id, _bus_index(bus_bounds_by_ctrl, d.controller_id, d.led_index))].append(d)

    dropped = 0
    global_steps: list[float] = []

    for descs in by_bus.values():
        descs.sort(key=lambda d: d.led_index)
        for _pass in range(2):
            meas_descs = [d for d in descs if d.global_id in pts_3d]
            if len(meas_descs) < 5:
                break
            close_steps = [
                float(np.linalg.norm(pts_3d[b.global_id] - pts_3d[a.global_id])) / max(1, b.led_index - a.led_index)
                for a, b in zip(meas_descs, meas_descs[1:])
                if 1 <= (b.led_index - a.led_index) <= 4
            ]
            steps = close_steps if len(close_steps) >= 3 else [
                float(np.linalg.norm(pts_3d[b.global_id] - pts_3d[a.global_id])) / max(1, b.led_index - a.led_index)
                for a, b in zip(meas_descs, meas_descs[1:])
            ]
            if not steps:
                break
            med_step = max(float(np.median(steps)), 1e-4)
            to_drop: set[int] = set()

            # Interior spikes: point leaps off the strip from BOTH measured neighbors while the
            # chord skipping it stays much shorter than the detour.
            for k in range(1, len(meas_descs) - 1):
                dp, dc, dn = meas_descs[k - 1], meas_descs[k], meas_descs[k + 1]
                g1 = max(1, dc.led_index - dp.led_index)
                g2 = max(1, dn.led_index - dc.led_index)
                d_prev = float(np.linalg.norm(pts_3d[dc.global_id] - pts_3d[dp.global_id]))
                d_next = float(np.linalg.norm(pts_3d[dn.global_id] - pts_3d[dc.global_id]))
                d_skip = float(np.linalg.norm(pts_3d[dn.global_id] - pts_3d[dp.global_id]))
                if (
                    d_prev > med_step * max(3.5, g1 * 2.0)
                    and d_next > med_step * max(3.5, g2 * 2.0)
                    and d_skip < 0.65 * (d_prev + d_next)
                ):
                    to_drop.add(dc.global_id)

            # Per-bus endpoint spikes: first or last LED of a bus leaping far away while the
            # adjacent interior segment is normal.
            n_m = len(meas_descs)
            if n_m >= 5:
                d0, d1, d2 = meas_descs[0], meas_descs[1], meas_descs[2]
                g01 = max(1, d1.led_index - d0.led_index)
                g12 = max(1, d2.led_index - d1.led_index)
                dist01 = float(np.linalg.norm(pts_3d[d1.global_id] - pts_3d[d0.global_id]))
                dist12 = float(np.linalg.norm(pts_3d[d2.global_id] - pts_3d[d1.global_id]))
                vc0 = len(obs_by_gid.get(d0.global_id, {}))
                if (
                    dist01 > med_step * max(5.0, g01 * 2.5)
                    and dist12 <= med_step * max(3.5, g12 * 2.2)
                    and (vc0 <= 3 or dist01 > med_step * 10.0)
                ):
                    to_drop.add(d0.global_id)

                dn2, dn1, dn0 = meas_descs[-3], meas_descs[-2], meas_descs[-1]
                gn10 = max(1, dn0.led_index - dn1.led_index)
                gn21 = max(1, dn1.led_index - dn2.led_index)
                dist_end = float(np.linalg.norm(pts_3d[dn0.global_id] - pts_3d[dn1.global_id]))
                dist_prev = float(np.linalg.norm(pts_3d[dn1.global_id] - pts_3d[dn2.global_id]))
                vcn = len(obs_by_gid.get(dn0.global_id, {}))
                if (
                    dist_end > med_step * max(5.0, gn10 * 2.5)
                    and dist_prev <= med_step * max(3.5, gn21 * 2.2)
                    and (vcn <= 3 or dist_end > med_step * 10.0)
                ):
                    to_drop.add(dn0.global_id)

            if not to_drop:
                break
            for gid_drop in to_drop:
                pts_3d.pop(gid_drop, None)
                obs_by_gid.pop(gid_drop, None)
                dropped += 1

        # Accumulate clean per-LED steps for scene-wide scale reference
        meas_clean = [d for d in descs if d.global_id in pts_3d]
        if len(meas_clean) >= 5:
            for a, b in zip(meas_clean, meas_clean[1:]):
                if 1 <= (b.led_index - a.led_index) <= 4:
                    global_steps.append(
                        float(np.linalg.norm(pts_3d[b.global_id] - pts_3d[a.global_id])) / (b.led_index - a.led_index)
                    )

    # Multi-round isolated 2-view singleton guard: across many camera views, C(N,2) pairs can
    # occasionally triangulate random 2-view false-decode collisions (e.g. off-camera controllers).
    # Drop any 2-view point on a >=10-LED bus that has zero measured neighbors within 8 LEDs and
    # max(6 * global_med_step, 0.04 * scene_span).
    if registered_count >= 6 and len(global_steps) >= 8 and len(pts_3d) >= 10:
        global_med_step = max(float(np.median(global_steps)), 1e-4)
        all_arr = np.array(list(pts_3d.values()), dtype=np.float64)
        scene_span = float(np.linalg.norm(all_arr.max(axis=0) - all_arr.min(axis=0)))
        iso_thresh = max(6.0 * global_med_step, 0.04 * scene_span)
        for descs in by_bus.values():
            if len(descs) < 10:
                continue
            meas_descs = [d for d in descs if d.global_id in pts_3d]
            if not meas_descs:
                continue
            iso_drop: list[int] = []
            for i, d in enumerate(meas_descs):
                if len(obs_by_gid.get(d.global_id, {})) > 2:
                    continue
                Xd = pts_3d[d.global_id]
                has_neighbor = False
                for j in range(i - 1, -1, -1):
                    if d.led_index - meas_descs[j].led_index > 8:
                        break
                    if float(np.linalg.norm(pts_3d[meas_descs[j].global_id] - Xd)) <= iso_thresh:
                        has_neighbor = True
                        break
                if not has_neighbor:
                    for j in range(i + 1, len(meas_descs)):
                        if meas_descs[j].led_index - d.led_index > 8:
                            break
                        if float(np.linalg.norm(pts_3d[meas_descs[j].global_id] - Xd)) <= iso_thresh:
                            has_neighbor = True
                            break
                if not has_neighbor:
                    iso_drop.append(d.global_id)
            for gid_drop in iso_drop:
                pts_3d.pop(gid_drop, None)
                obs_by_gid.pop(gid_drop, None)
                dropped += 1

    return dropped


_REACH_SLACK = 1.5  # wire cannot stretch: lights g positions apart are at most g steps apart, plus noise
_MIN_RUN = 3


def _fill_strip_gaps(
    real_led_table: list[LEDDescriptor],
    all_solved_points: dict[int, tuple[np.ndarray, int, float, int, float]],
    bus_bounds_by_ctrl: dict[str, list[int]],
    max_interp_gap: int,
) -> dict[int, tuple[np.ndarray, int, float]]:
    """Drop measured lights no strip could reach, then linearly fill occluded gaps.

    Two lights `g` positions apart on one pin sit at most `_REACH_SLACK * step * g` apart. Lights
    within that reach link into runs. A light with <= 2 views in a run shorter than `_MIN_RUN` is a
    false decode and is removed from `all_solved_points` (mutated in place). Gaps are filled only
    between lights that are within reach of each other.
    """
    by_bus: dict[tuple[str, int], list[LEDDescriptor]] = defaultdict(list)
    for d in real_led_table:
        by_bus[(d.controller_id, _bus_index(bus_bounds_by_ctrl, d.controller_id, d.led_index))].append(d)

    def dist(a: LEDDescriptor, b: LEDDescriptor) -> float:
        return float(np.linalg.norm(all_solved_points[b.global_id][0] - all_solved_points[a.global_id][0]))

    def same_comp(a: LEDDescriptor, b: LEDDescriptor) -> bool:
        return all_solved_points[a.global_id][3] == all_solved_points[b.global_id][3]

    def proven(steps: list[float], n_measured: int) -> bool:
        # A real strip has close steps between nearly all its measured lights, and they agree.
        # False decodes sit far apart along the pin, and the few close pairs can agree by luck.
        if len(steps) < 8 or len(steps) < 0.8 * (n_measured - 1):
            return False
        p25, p75 = np.percentile(steps, [25, 75])
        return bool(p75 <= 2.0 * p25)

    measured: dict[tuple[str, int], list[LEDDescriptor]] = {}
    steps_by_bus: dict[tuple[str, int], list[float]] = {}
    for key, descs in by_bus.items():
        descs.sort(key=lambda d: d.led_index)
        meas = [d for d in descs if d.global_id in all_solved_points]
        measured[key] = meas
        steps_by_bus[key] = [
            dist(a, b) / (b.led_index - a.led_index)
            for a, b in zip(meas, meas[1:])
            if 0 < b.led_index - a.led_index <= 4 and same_comp(a, b)
        ]
    # A pin's own median step cannot judge that pin when its points are false decodes, so pins
    # that cannot prove their own step are judged by the step of the pins that can.
    pooled = [s for key, steps in steps_by_bus.items() if proven(steps, len(measured[key])) for s in steps]
    scene_step = float(np.median(pooled)) if pooled else None

    interpolated: dict[int, tuple[np.ndarray, int, float]] = {}
    for key, descs in by_bus.items():
        meas, steps = measured[key], steps_by_bus[key]
        step = float(np.median(steps)) if steps else scene_step
        if step is not None and scene_step is not None and not proven(steps, len(meas)):
            # An unproven pin may claim a smaller step than the scene (a dense strip), never a larger one.
            # shortcut: an unproven pin with a larger pitch than the scene loses real lights, give it a per-pin pitch setting if that ever happens
            step = min(step, scene_step)
        reach = _REACH_SLACK * step if step is not None else float("inf")

        parent = list(range(len(meas)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, a in enumerate(meas):
            for j in range(i + 1, len(meas)):
                gap = meas[j].led_index - a.led_index
                if gap > max_interp_gap:
                    break
                if same_comp(a, meas[j]) and dist(a, meas[j]) <= reach * gap:
                    parent[find(i)] = find(j)

        kept = meas
        # Same floor as the singleton guard: a pin under 10 LEDs cannot be asked for a run
        if scene_step is not None and len(descs) >= 10:
            run_size: dict[int, int] = defaultdict(int)
            for i in range(len(meas)):
                run_size[find(i)] += 1
            kept = []
            for i, d in enumerate(meas):
                if run_size[find(i)] < _MIN_RUN and all_solved_points[d.global_id][1] <= 2:
                    del all_solved_points[d.global_id]
                else:
                    kept.append(d)

        at = {d.led_index: d for d in descs}
        for a, b in zip(kept, kept[1:]):
            gap = b.led_index - a.led_index
            if not (1 < gap <= max_interp_gap) or not same_comp(a, b):
                continue
            seg_len = dist(a, b)
            if seg_len > reach * gap:
                continue
            Xa, Xb = all_solved_points[a.global_id][0], all_solved_points[b.global_id][0]
            for k in range(1, gap):
                dk = at.get(a.led_index + k)
                if dk is None:
                    continue
                t = k / float(gap)
                # Uncertainty peaks in the middle of the gap
                interpolated[dk.global_id] = (
                    (1.0 - t) * Xa + t * Xb,
                    all_solved_points[a.global_id][3],
                    seg_len * min(t, 1.0 - t) * 0.5,
                )
    return interpolated


def solve_multi_round_3d(
    rounds: list[ScanRound],
    led_table: list[LEDDescriptor],
    interpolate_occluded: bool = True,
    max_interp_gap: int = 8,
    scale_meters_per_unit: float = 1.0,
    rotation_euler_deg: list[float] | None = None,
    bridge_controller_ids: set[str] | None = None,
    controller_bus_lengths: dict[str, list[int]] | None = None,
    valid_from_round: dict[int, int] | None = None,
) -> Map3DResult:
    """Solve unified 3D LED coordinates + camera poses across all enabled scan rounds.

    Controllers listed in `bridge_controller_ids` act as temporary movable tie-point bridges:
    their LEDs are automatically namespaced per scan round (so moving the bridge prop to a
    completely different location between rounds never creates false cross-round matches),
    participate fully in pose estimation and Bundle Adjustment within each round, and are
    excluded from the fused `Map3DResult.leds`, coverage stats, and 3D FX.

    `valid_from_round` optionally maps `global_id -> min_1based_round_idx`, ignoring stale
    pre-move detections of moved/re-hung LEDs while keeping all untouched LEDs in older
    rounds active as world tie-points.
    """
    t0 = time.monotonic()
    rot_deg = rotation_euler_deg or [0.0, 0.0, 0.0]
    bridge_cids = set(bridge_controller_ids or ())
    vfr = valid_from_round or {}
    bus_bounds_by_ctrl = _build_bus_bounds(controller_bus_lengths)
    desc_by_gid = {d.global_id: d for d in led_table}
    real_led_table = [d for d in led_table if d.controller_id not in bridge_cids]
    bridge_gids = {d.global_id for d in led_table if d.controller_id in bridge_cids}

    views: list[ViewObservations] = []
    virtual_bridge_gids: set[int] = set()
    virtual_descs: dict[int, LEDDescriptor] = {}
    virtual_base = max((d.global_id for d in led_table), default=0) + 1000

    for round_idx, rnd in enumerate(rounds, start=1):
        if not rnd.enabled:
            continue
        if not bridge_gids and not vfr:
            views.extend(rnd.views)
            continue
        for v in rnd.views:
            remapped: dict[int, list[Candidate2D]] = {}
            for gid, cands in v.detections.items():
                if gid in vfr and round_idx < vfr[gid]:
                    continue
                if gid in bridge_gids:
                    d = desc_by_gid[gid]
                    # Automatically scope every temporary bridge controller per scan round so
                    # physically moving the bridge box between rounds is always safe.
                    v_gid = virtual_base + round_idx * 1_000_000 + gid
                    remapped[v_gid] = cands
                    virtual_bridge_gids.add(v_gid)
                    if v_gid not in virtual_descs:
                        virtual_descs[v_gid] = LEDDescriptor(
                            global_id=v_gid,
                            controller_id=f"{d.controller_id}::bridge@{rnd.round_id}",
                            controller_name=d.controller_name,
                            led_index=d.led_index,
                        )
                else:
                    remapped[gid] = cands
            views.append(v.model_copy(update={"detections": remapped}))

    solver_led_table = list(real_led_table) + list(virtual_descs.values()) if bridge_gids else led_table

    if len(views) < 2:
        # Report single-view coverage cleanly without crashing
        seen_once: set[int] = set()
        if len(views) == 1:
            seen_once = {g for g in views[0].detections.keys() if g not in virtual_bridge_gids}
        leds = [
            MappedLED3D(
                global_id=d.global_id,
                controller_id=d.controller_id,
                controller_name=d.controller_name,
                led_index=d.led_index,
                x=0.0,
                y=0.0,
                z=0.0,
                source="unmapped",
                views_count=1 if d.global_id in seen_once else 0,
                confidence=0.0,
            )
            for d in real_led_table
        ]
        return Map3DResult(
            leds=leds,
            total_leds=len(real_led_table),
            single_view_count=len(seen_once),
            unmapped_count=len(real_led_table) - len(seen_once),
            solve_time_sec=round(time.monotonic() - t0, 3),
        )

    # Partition into strong co-visibility room clusters first (Jaccard >= 0.18 prevents a single
    # narrow doorway/window shot from gluing an indoor room onto a 10x larger outdoor yard before
    # each room solves cleanly at close-up precision; Stage 4.5 Sim(3) merges rooms safely afterward!).
    components = _find_connected_components(views, min_shared=10, min_jaccard=0.18)
    if all(len(c) == 1 for c in components):
        components = _find_connected_components(views, min_shared=8, min_jaccard=0.0)
    if all(len(c) == 1 for c in components):
        components = _find_connected_components(views, min_shared=5, min_jaccard=0.0)

    all_solved_points: dict[int, tuple[np.ndarray, int, float, int, float]] = {}
    # gid -> (xyz, views_count, reproj_err, component_id, confidence)
    all_solved_cameras: list[SolvedCameraPose] = []
    comp_summaries: list[ComponentSummary] = []
    solved_comps: list[dict[str, Any]] = []

    pending_components: list[list[ViewObservations]] = list(components)
    while pending_components:
        comp_views = pending_components.pop(0)
        if len(comp_views) < 2:
            continue

        Ks = {i: _K_from_intrinsics(v.intrinsics) for i, v in enumerate(comp_views)}
        dists = {i: _dist_from_intrinsics(v.intrinsics) for i, v in enumerate(comp_views)}

        # 1. Rank candidate seed camera pairs:
        #    - Strongly prefer distinct physical cameras (avoid zero-baseline stationary repeats across rounds!)
        #    - Prefer factory/ChArUco-calibrated pairs over uncalibrated webcams
        #    - Try ranked pairs in order until a geometrically well-conditioned seed succeeds!
        ranked_pairs: list[tuple[float, int, int, list[int]]] = []
        for i in range(len(comp_views)):
            si = set(comp_views[i].detections.keys())
            cal_i = 1.0 if comp_views[i].intrinsics.source != "estimated_fov" else 0.0
            for j in range(i + 1, len(comp_views)):
                shared = sorted(si & set(comp_views[j].detections.keys()))
                if len(shared) < 6:
                    continue
                cal_j = 1.0 if comp_views[j].intrinsics.source != "estimated_fov" else 0.0
                diff_cam = 1.0 if comp_views[i].camera_id != comp_views[j].camera_id else 0.15
                pair_score = len(shared) * diff_cam * (1.0 + 1.5 * (cal_i + cal_j))
                ranked_pairs.append((pair_score, i, j, shared))

        ranked_pairs.sort(key=lambda x: x[0], reverse=True)
        seed = None
        i0 = i1 = -1
        best_shared: list[int] = []
        for _, ci0, ci1, shared in ranked_pairs[:12]:
            uv0 = np.array([[comp_views[ci0].detections[g][0].u, comp_views[ci0].detections[g][0].v] for g in shared], dtype=np.float64)
            uv1 = np.array([[comp_views[ci1].detections[g][0].u, comp_views[ci1].detections[g][0].v] for g in shared], dtype=np.float64)
            pts0_n = np.array([_undistort_uv((u, v), Ks[ci0], dists[ci0]) for u, v in uv0], dtype=np.float64)
            pts1_n = np.array([_undistort_uv((u, v), Ks[ci1], dists[ci1]) for u, v in uv1], dtype=np.float64)
            cand_seed = _solve_best_seed_pose(pts0_n, pts1_n, uv0, uv1, Ks[ci0], dists[ci0], Ks[ci1], dists[ci1])
            if cand_seed is not None and len(cand_seed[2]) >= 8:
                seed = cand_seed
                i0, i1, best_shared = ci0, ci1, shared
                break

        if seed is None:
            continue
        R1, t1, seed_pts = seed

        r0 = np.zeros(3, dtype=np.float64)
        t0_vec = np.zeros(3, dtype=np.float64)
        r1, _ = cv2.Rodrigues(R1)
        poses: dict[int, tuple[np.ndarray, np.ndarray]] = {
            i0: (r0, t0_vec),
            i1: (r1.ravel(), t1.ravel()),
        }
        registered = [i0, i1]

        pts_3d: dict[int, np.ndarray] = {}
        obs_by_gid: dict[int, dict[int, int]] = {}
        for idx, X in seed_pts.items():
            gid = best_shared[idx]
            pts_3d[gid] = X
            obs_by_gid[gid] = {i0: 0, i1: 0}

        # Run initial 2-view BA right away so subsequent PnP cameras lock onto clean 3D structure!
        poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
            registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=30
        )

        # 2. Incremental Spanning-Tree Registration for all remaining views in this component.
        #    Defer failed PnP views instead of discarding them immediately so newly triangulated
        #    bridge LEDs from other views can unlock them; any views still unregistered at the end
        #    get queued as their own component(s) so new rooms never silently vanish!
        unregistered = [i for i in range(len(comp_views)) if i not in poses]
        failed_pnp: set[int] = set()
        while unregistered:
            best_v = None
            best_matches: list[int] = []
            for v in unregistered:
                if v in failed_pnp:
                    continue
                matches = [g for g in comp_views[v].detections.keys() if g in pts_3d]
                if len(matches) > len(best_matches):
                    best_matches = matches
                    best_v = v
            if best_v is None or len(best_matches) < 4:
                break

            obj_p = np.array([pts_3d[g] for g in best_matches], dtype=np.float64)
            img_p = np.array(
                [[comp_views[best_v].detections[g][0].u, comp_views[best_v].detections[g][0].v] for g in best_matches],
                dtype=np.float64,
            )
            # Use looser PnP threshold for uncalibrated (estimated_fov) webcams before BA refines their focal length!
            pnp_thresh = 25.0 if comp_views[best_v].intrinsics.source == "estimated_fov" else 10.0
            ok, rv, tv, inliers = cv2.solvePnPRansac(
                obj_p,
                img_p,
                Ks[best_v],
                dists[best_v],
                iterationsCount=400,
                reprojectionError=pnp_thresh,
                flags=cv2.SOLVEPNP_SQPNP,
            )
            min_inl = 4 if len(best_matches) < 12 else max(6, int(0.12 * len(best_matches)))
            if not ok or inliers is None or len(inliers) < min_inl:
                failed_pnp.add(best_v)
                continue
            inlier_idx = inliers.ravel()
            ok2, rv2, tv2 = cv2.solvePnP(
                obj_p[inlier_idx],
                img_p[inlier_idx],
                Ks[best_v],
                dists[best_v],
                rv,
                tv,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            rv_final = rv2.ravel() if ok2 else rv.ravel()
            tv_final = tv2.ravel() if ok2 else tv.ravel()

            # Reject sloppy PnP fits before adding a camera (prevents teleported poses!)
            proj_chk, _ = cv2.projectPoints(
                obj_p[inlier_idx], rv_final.reshape(3, 1), tv_final.reshape(3, 1), Ks[best_v], dists[best_v]
            )
            pnp_med_err = float(np.median(np.linalg.norm(proj_chk.reshape(-1, 2) - img_p[inlier_idx], axis=1)))
            max_med_err = 15.0 if comp_views[best_v].intrinsics.source == "estimated_fov" else 6.5
            if pnp_med_err > max_med_err:
                failed_pnp.add(best_v)
                continue

            # Hardware gravity sanity gate: reject grossly flipped planar-corner PnP poses (>25 deg off gravity)
            gv_cand = comp_views[best_v].gravity_cam
            if gv_cand and len(gv_cand) == 3:
                g_c_arr = np.asarray(gv_cand, dtype=np.float64)
                gn_c = float(np.linalg.norm(g_c_arr))
                if gn_c > 0.1:
                    ref_gw = None
                    for rv_i in registered:
                        gv_r = comp_views[rv_i].gravity_cam
                        if gv_r and len(gv_r) == 3:
                            gr_arr = np.asarray(gv_r, dtype=np.float64)
                            gn_r = float(np.linalg.norm(gr_arr))
                            if gn_r > 0.1:
                                R_ref_p, _ = cv2.Rodrigues(poses[rv_i][0])
                                ref_gw = (R_ref_p.T @ (gr_arr / gn_r)).ravel()
                                break
                    if ref_gw is not None:
                        R_cand_p, _ = cv2.Rodrigues(rv_final)
                        cand_gw = (R_cand_p.T @ (g_c_arr / gn_c)).ravel()
                        tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(cand_gw, ref_gw), -1.0, 1.0))))
                        if tilt_deg > 25.0:
                            failed_pnp.add(best_v)
                            continue

            unregistered.remove(best_v)
            poses[best_v] = (rv_final, tv_final)
            registered.append(best_v)

            # Add ONLY PnP-verified inliers to obs_by_gid so outlier detections never poison BA!
            for ii in inlier_idx:
                g = best_matches[int(ii)]
                obs_by_gid.setdefault(g, {})[best_v] = 0
            if (
                comp_views[best_v].intrinsics.source == "estimated_fov"
                and len(registered) <= 8
                and sum(1 for rv_i in registered if comp_views[rv_i].camera_id == comp_views[best_v].camera_id) == 1
            ):
                poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
                    registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=25
                )

            # Triangulate newly co-visible LEDs observed by best_v (only LEDs in best_v gained a new view!)
            added_new_pts = 0
            for gid in comp_views[best_v].detections.keys():
                if gid in pts_3d:
                    continue
                hyps = _enumerate_led_hypotheses(
                    gid,
                    registered,
                    comp_views,
                    poses,
                    Ks,
                    dists,
                    max_reproj_px=20.0,
                    min_parallax_deg=5.0,
                    min_baseline=0.25,
                    max_seed_views=8,
                )
                if hyps:
                    pts_3d[gid] = hyps[0][0]
                    obs_by_gid[gid] = hyps[0][1]
                    added_new_pts += 1
            if added_new_pts >= max(12, int(0.10 * len(pts_3d))):
                # Lock newly bridged room points & bridge camera pose with IMU-constrained BA before chaining further views!
                poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
                    registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=25, loss="soft_l1"
                )
            if added_new_pts > 0:
                failed_pnp.clear()

        # Re-queue any unregistered views (e.g., a second room loosely linked only by a few noisy LEDs)
        # so they solve cleanly as their own 3D zone instead of being silently dropped.
        leftover_views = [comp_views[i] for i in range(len(comp_views)) if i not in poses]
        if len(leftover_views) >= 2 and len(registered) > 0:
            sub_comps = _find_connected_components(leftover_views, min_shared=6)
            for sc in sub_comps:
                if len(sc) >= 2:
                    pending_components.append(sc)

        # 3. Multi-Hypothesis Enumeration + Strip Viterbi DP Reflection Rejection!
        #    Use a generous pre-distortion-BA threshold (24px) so wide-angle edge LEDs (like upper stairs)
        #    join properly across well-separated cameras, then tighten after BA refines (fx, k1)!
        all_seen = sorted(set().union(*(set(comp_views[v].detections.keys()) for v in registered)))
        hyps_by_gid: dict[int, list[tuple[np.ndarray, dict[int, int], float, float]]] = {}
        for gid in all_seen:
            hyps = _enumerate_led_hypotheses(
                gid, registered, comp_views, poses, Ks, dists, max_reproj_px=24.0, min_parallax_deg=5.0, min_baseline=0.25, max_seed_views=10
            )
            if hyps:
                hyps_by_gid[gid] = hyps

        viterbi_sel = _viterbi_select_strip_hypotheses(
            solver_led_table, hyps_by_gid, bus_bounds_by_ctrl=bus_bounds_by_ctrl
        )
        if viterbi_sel:
            pts_3d = {g: val[0] for g, val in viterbi_sel.items()}
            obs_by_gid = {g: val[1] for g, val in viterbi_sel.items()}

        # 4. Global Robust Sparse Bundle Adjustment (soft_l1 pulls bridged rooms out of local twists,
        #    then cauchy polishes fine sub-pixel reprojection!)
        poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
            registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=70, loss="soft_l1"
        )

        # 4.0 Post-BA camera re-localization & garbage-pose eviction:
        #     Any camera that registered early onto a small bridge and drifted/teleported gets
        #     re-localized via SQPNP against the full refined 3D map (or evicted if still garbage),
        #     preventing teleported poses from blowing up cam_span or poisoning triangulation!
        if len(registered) > 2 and len(pts_3d) >= 12:
            # Compute reference world gravity from well-fitting cameras
            ref_gw_reloc = None
            for rv_i in registered:
                gv_r = comp_views[rv_i].gravity_cam
                if gv_r and len(gv_r) == 3:
                    gr_arr = np.asarray(gv_r, dtype=np.float64)
                    gn_r = float(np.linalg.norm(gr_arr))
                    if gn_r > 0.1:
                        R_ref_p, _ = cv2.Rodrigues(poses[rv_i][0])
                        ref_gw_reloc = (R_ref_p.T @ (gr_arr / gn_r)).ravel()
                        break

            evict_views: set[int] = set()
            for v in list(registered[1:]):
                vo = comp_views[v]
                matches_v = [g for g in vo.detections if g in pts_3d and vo.detections[g]]
                if len(matches_v) < 6:
                    continue
                cur_errs = []
                for g in matches_v:
                    pr = _project_point(pts_3d[g], poses[v][0], poses[v][1], Ks[v], dists[v])
                    cur_errs.append(min(float(np.hypot(pr[0] - c.u, pr[1] - c.v)) for c in vo.detections[g][:3]))
                cur_inl = sum(1 for e in cur_errs if e <= 10.0)
                cur_med = float(np.median([e for e in cur_errs if e <= 10.0])) if cur_inl > 0 else 999.0
                needs_reloc = (
                    (len(matches_v) >= 16 and cur_inl < max(6, int(0.25 * len(matches_v))))
                    or cur_inl < 4
                    or cur_med > 5.0
                )
                if not needs_reloc:
                    continue
                obj_r = np.array([pts_3d[g] for g in matches_v], dtype=np.float64)
                img_r = np.array([[vo.detections[g][0].u, vo.detections[g][0].v] for g in matches_v], dtype=np.float64)
                thresh_r = 18.0 if vo.intrinsics.source == "estimated_fov" else 10.0
                ok_r, rv_r, tv_r, inl_r = cv2.solvePnPRansac(
                    obj_r, img_r, Ks[v], dists[v], iterationsCount=400, reprojectionError=thresh_r, flags=cv2.SOLVEPNP_SQPNP
                )
                relocalized = False
                if ok_r and inl_r is not None and len(inl_r) >= max(6, cur_inl + 2):
                    ii_r = inl_r.ravel()
                    ok_r2, rv_r2, tv_r2 = cv2.solvePnP(
                        obj_r[ii_r], img_r[ii_r], Ks[v], dists[v], rv_r, tv_r, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
                    )
                    rv_f = rv_r2.ravel() if ok_r2 else rv_r.ravel()
                    tv_f = tv_r2.ravel() if ok_r2 else tv_r.ravel()
                    pr_r, _ = cv2.projectPoints(obj_r[ii_r], rv_f.reshape(3, 1), tv_f.reshape(3, 1), Ks[v], dists[v])
                    med_r = float(np.median(np.linalg.norm(pr_r.reshape(-1, 2) - img_r[ii_r], axis=1)))
                    grav_ok = True
                    if ref_gw_reloc is not None and vo.gravity_cam and len(vo.gravity_cam) == 3:
                        gc = np.asarray(vo.gravity_cam, dtype=np.float64)
                        gcn = float(np.linalg.norm(gc))
                        if gcn > 0.1:
                            R_cand, _ = cv2.Rodrigues(rv_f)
                            cand_gw = (R_cand.T @ (gc / gcn)).ravel()
                            if float(np.degrees(np.arccos(np.clip(np.dot(cand_gw, ref_gw_reloc), -1.0, 1.0)))) > 25.0:
                                grav_ok = False
                    if grav_ok and med_r <= (10.0 if vo.intrinsics.source == "estimated_fov" else 6.5):
                        poses[v] = (rv_f, tv_f)
                        relocalized = True
                if not relocalized and (cur_inl < 4 or (len(matches_v) >= 20 and cur_inl < max(6, int(0.10 * len(matches_v))))):
                    evict_views.add(v)

            if evict_views:
                registered = [v for v in registered if v not in evict_views]
                for v in evict_views:
                    poses.pop(v, None)
                for g in list(obs_by_gid.keys()):
                    for v in evict_views:
                        obs_by_gid[g].pop(v, None)

        # 4a. Post-calibration re-triangulation pass: now that lens distortion k1 & fx are solved,
        #     re-enumerate hypotheses with tight 12px gate so every remaining valid edge LED snaps cleanly,
        #     while preserving any already-clean LEDs in pts_3d so lights never flicker out between scans!
        hyps_post: dict[int, list[tuple[np.ndarray, dict[int, int], float, float]]] = {}
        for gid in all_seen:
            hyps = _enumerate_led_hypotheses(
                gid, registered, comp_views, poses, Ks, dists, max_reproj_px=12.0, min_parallax_deg=5.0, min_baseline=0.25, max_seed_views=10
            )
            if hyps:
                hyps_post[gid] = hyps
        viterbi_post = _viterbi_select_strip_hypotheses(
            solver_led_table, hyps_post, bus_bounds_by_ctrl=bus_bounds_by_ctrl
        )
        if len(viterbi_post) >= max(4, int(0.75 * len(pts_3d))):
            prev_pts = pts_3d
            prev_obs = obs_by_gid
            pts_3d = {g: val[0] for g, val in viterbi_post.items()}
            obs_by_gid = {g: val[1] for g, val in viterbi_post.items()}
            # Preserve any previously solved LED that still has >=2 clean registered observations (<=12px, >=3deg)
            reg_set = set(registered)
            cam_centers_4a = {}
            for v in registered:
                Rv, _ = cv2.Rodrigues(poses[v][0])
                cam_centers_4a[v] = _cam_center(Rv, poses[v][1])
            for g, X_prev in prev_pts.items():
                if g in pts_3d:
                    continue
                valid_obs: dict[int, int] = {}
                for v, ci in prev_obs.get(g, {}).items():
                    if v not in reg_set or g not in comp_views[v].detections:
                        continue
                    cands = comp_views[v].detections[g]
                    if ci >= len(cands):
                        continue
                    pr = _project_point(X_prev, poses[v][0], poses[v][1], Ks[v], dists[v])
                    if float(np.hypot(pr[0] - cands[ci].u, pr[1] - cands[ci].v)) <= 12.0:
                        valid_obs[v] = ci
                if len(valid_obs) >= 2:
                    ang_p = _triangulation_angle_deg(X_prev, [cam_centers_4a[v] for v in valid_obs])
                    if ang_p >= 3.0:
                        pts_3d[g] = X_prev
                        obs_by_gid[g] = valid_obs
            poses, pts_3d, Ks, dists = _run_sparse_bundle_adjustment(
                registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid, max_nfev=60
            )

        # 4b. Post-BA per-observation outlier pruning: drop single noisy/shaken view observations (>6 px)
        #     whenever an LED still has >=2 well-separated clean views, then polish with a final BA pass!
        poses, pts_3d, Ks, dists, _ = _prune_bad_observations(
            registered, comp_views, poses, Ks, dists, pts_3d, obs_by_gid
        )

        # 4c. Bus-aware strip-jump spike filter (interior + endpoint spikes + multi-round 2-view singletons)
        _filter_strip_jump_spikes(
            solver_led_table, pts_3d, obs_by_gid, bus_bounds_by_ctrl, registered_count=len(registered)
        )

        if pts_3d and len(registered) >= 2:
            solved_comps.append(
                {
                    "views": comp_views,
                    "registered": list(registered),
                    "poses": poses,
                    "Ks": Ks,
                    "dists": dists,
                    "pts_3d": pts_3d,
                    "obs_by_gid": obs_by_gid,
                    "was_merged": False,
                }
            )

    # 4.5 Hierarchical 7-DOF Sim(3) Multi-Room Merger:
    #     When two rooms solved cleanly in separate components (e.g., wide-room Stairs vs close-up
    #     diffused Tuirya spiral), cameras registered in Room A that also observe >=6 3D LEDs of
    #     Room B localize precisely in BOTH frames. Two+ bridge cameras uniquely determine exact
    #     scale + rotation + translation Sim(3) mapping Room B -> Room A without leverage distortion,
    #     followed by one global IMU-constrained Sparse BA polish!
    solved_comps.sort(key=lambda sc: len(sc["pts_3d"]), reverse=True)
    pnp_bridge_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, list[int]] | None] = {}
    merged_any = True
    while merged_any and len(solved_comps) >= 2:
        merged_any = False
        for ia in range(len(solved_comps)):
            ca = solved_comps[ia]
            for ib in range(ia + 1, len(solved_comps)):
                cb = solved_comps[ib]
                # Find cameras registered in A that see >=6 LEDs of B (or vice versa)
                bridge_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, str, list[int]]] = []
                # Each entry: (R_A, C_A, R_B, C_B, view_idx_in_owner, owner 'A'|'B'|'EXT', inlier_gids)

                def _try_pnp_into(
                    vo: ViewObservations,
                    K: np.ndarray,
                    dist: np.ndarray,
                    target_comp: dict[str, Any],
                ) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
                    ckey = (id(target_comp), vo.view_id)
                    if ckey in pnp_bridge_cache:
                        return pnp_bridge_cache[ckey]
                    target_pts = target_comp["pts_3d"]
                    target_views = target_comp["views"]
                    target_reg = target_comp["registered"]
                    target_poses = target_comp["poses"]
                    matches = [g for g in vo.detections if g in target_pts]
                    if len(matches) < 8:
                        pnp_bridge_cache[ckey] = None
                        return None
                    obj_p = np.array([target_pts[g] for g in matches], dtype=np.float64)
                    img_p = np.array([[vo.detections[g][0].u, vo.detections[g][0].v] for g in matches], dtype=np.float64)
                    thresh = 20.0 if vo.intrinsics.source == "estimated_fov" else 10.0
                    ok, rv, tv, inl = cv2.solvePnPRansac(
                        obj_p, img_p, K, dist, iterationsCount=200, reprojectionError=thresh, flags=cv2.SOLVEPNP_SQPNP
                    )
                    if not ok or inl is None or len(inl) < 8:
                        pnp_bridge_cache[ckey] = None
                        return None
                    inl_idx = inl.ravel()
                    ok2, rv2, tv2 = cv2.solvePnP(
                        obj_p[inl_idx], img_p[inl_idx], K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
                    )
                    rv_f = rv2.ravel() if ok2 else rv.ravel()
                    tv_f = tv2.ravel() if ok2 else tv.ravel()
                    # Reject sloppy doorway PnP poses before they can distort a Sim(3) merge
                    proj_chk, _ = cv2.projectPoints(obj_p[inl_idx], rv_f.reshape(3, 1), tv_f.reshape(3, 1), K, dist)
                    pnp_errs = np.linalg.norm(proj_chk.reshape(-1, 2) - img_p[inl_idx], axis=1)
                    max_bridge_err = 8.0 if vo.intrinsics.source == "estimated_fov" else 6.5
                    if float(np.median(pnp_errs)) > max_bridge_err:
                        pnp_bridge_cache[ckey] = None
                        return None
                    R_f, _ = cv2.Rodrigues(rv_f)
                    # IMU gravity sanity check against target component's gravity
                    if vo.gravity_cam and len(vo.gravity_cam) == 3:
                        gc = np.asarray(vo.gravity_cam, dtype=np.float64)
                        gcn = float(np.linalg.norm(gc))
                        if gcn > 0.1:
                            for rvi in target_reg:
                                gvr = target_views[rvi].gravity_cam
                                if gvr and len(gvr) == 3:
                                    gr = np.asarray(gvr, dtype=np.float64)
                                    grn = float(np.linalg.norm(gr))
                                    if grn > 0.1:
                                        Rr, _ = cv2.Rodrigues(target_poses[rvi][0])
                                        ref_gw = (Rr.T @ (gr / grn)).ravel()
                                        cand_gw = (R_f.T @ (gc / gcn)).ravel()
                                        if float(np.degrees(np.arccos(np.clip(np.dot(cand_gw, ref_gw), -1.0, 1.0)))) > 25.0:
                                            pnp_bridge_cache[ckey] = None
                                            return None
                                        break
                    res_val = (R_f, _cam_center(R_f, tv_f), [matches[i] for i in inl_idx])
                    pnp_bridge_cache[ckey] = res_val
                    return res_val

                seen_bridge_vids: set[str] = set()
                for va in ca["registered"]:
                    vo = ca["views"][va]
                    res_b = _try_pnp_into(vo, ca["Ks"][va], ca["dists"][va], cb)
                    if res_b is not None:
                        Ra, _ = cv2.Rodrigues(ca["poses"][va][0])
                        Ca = _cam_center(Ra, ca["poses"][va][1])
                        bridge_pairs.append((Ra, Ca, res_b[0], res_b[1], va, "A", res_b[2]))
                        seen_bridge_vids.add(vo.view_id)

                for vb in cb["registered"]:
                    vo = cb["views"][vb]
                    if vo.view_id in seen_bridge_vids:
                        continue
                    res_a = _try_pnp_into(vo, cb["Ks"][vb], cb["dists"][vb], ca)
                    if res_a is not None:
                        Rb, _ = cv2.Rodrigues(cb["poses"][vb][0])
                        Cb = _cam_center(Rb, cb["poses"][vb][1])
                        bridge_pairs.append((res_a[0], res_a[1], Rb, Cb, vb, "B", res_a[2]))
                        seen_bridge_vids.add(vo.view_id)

                # Also check unregistered project views seeing >=12 LEDs in BOTH rooms when needed
                if len(bridge_pairs) < 4:
                    ca_pts = ca["pts_3d"]
                    cb_pts = cb["pts_3d"]
                    for vo in views:
                        if vo.view_id in seen_bridge_vids:
                            continue
                        if sum(1 for g in vo.detections if g in ca_pts) < 12:
                            continue
                        if sum(1 for g in vo.detections if g in cb_pts) < 12:
                            continue
                        Kv = _K_from_intrinsics(vo.intrinsics)
                        dv = _dist_from_intrinsics(vo.intrinsics)
                        res_a = _try_pnp_into(vo, Kv, dv, ca)
                        if res_a is None:
                            continue
                        res_b = _try_pnp_into(vo, Kv, dv, cb)
                        if res_b is None:
                            continue
                        bridge_pairs.append((res_a[0], res_a[1], res_b[0], res_b[1], -1, "EXT", []))
                        seen_bridge_vids.add(vo.view_id)

                if len(bridge_pairs) < 2:
                    continue

                # Robust Sim(3) consensus over bridge cameras: reject single-camera PnP outliers
                # (instead of letting 1 noisy bridge view kill a 20-camera consensus merge!).
                # Require pairwise baseline > 0.20 in both frames for well-conditioned scale ratios.
                pair_scales: list[tuple[float, int, int]] = []
                for p1 in range(len(bridge_pairs)):
                    for p2 in range(p1 + 1, len(bridge_pairs)):
                        d_a = float(np.linalg.norm(bridge_pairs[p1][1] - bridge_pairs[p2][1]))
                        d_b = float(np.linalg.norm(bridge_pairs[p1][3] - bridge_pairs[p2][3]))
                        if d_a > 0.20 and d_b > 0.20:
                            pair_scales.append((d_a / d_b, p1, p2))
                if not pair_scales:
                    continue

                # Find the largest scale-consistent consensus cluster (within 1.35x of candidate scale)
                best_inlier_bps: set[int] = set()
                best_s_vals: list[float] = []
                all_s = [ps[0] for ps in pair_scales]
                cand_scales = [float(np.median(all_s))] + all_s[::max(1, len(all_s) // 25)]
                for s_cand in cand_scales:
                    if not (0.05 < s_cand < 20.0):
                        continue
                    in_bps: set[int] = set()
                    in_s: list[float] = []
                    for sv, p1, p2 in pair_scales:
                        ratio = max(sv, s_cand) / max(min(sv, s_cand), 1e-6)
                        if ratio <= 1.35:
                            in_bps.add(p1)
                            in_bps.add(p2)
                            in_s.append(sv)
                    if len(in_s) > len(best_s_vals) or (len(in_s) == len(best_s_vals) and len(in_bps) > len(best_inlier_bps)):
                        best_inlier_bps = in_bps
                        best_s_vals = in_s

                if len(best_inlier_bps) < 2 or not best_s_vals:
                    continue
                # If only 2 bridge cameras exist, require strict single-pair agreement; with >=3,
                # require at least half of all valid pairs or >=3 consensus pairs to agree.
                if len(bridge_pairs) == 2 and len(best_s_vals) < 1:
                    continue
                if len(bridge_pairs) >= 3 and len(best_s_vals) < max(2, int(0.35 * len(pair_scales))) and len(best_inlier_bps) < 3:
                    continue

                s_sim = float(np.median(best_s_vals))
                if not (0.05 < s_sim < 20.0):
                    continue

                # Compute consensus SO(3) rotation and prune any bridge camera >15 deg off consensus
                cons_bps = [bridge_pairs[idx] for idx in sorted(best_inlier_bps)]
                R_cands = [bp[0].T @ bp[2] for bp in cons_bps]
                # Pick rotation medoid first so an outlier rotation cannot skew the SVD average
                best_med_idx = 0
                best_med_inliers = -1
                for ri, R_ref in enumerate(R_cands):
                    cnt_r = sum(
                        1
                        for R_o in R_cands
                        if float(np.degrees(np.arccos(np.clip((np.trace(R_ref @ R_o.T) - 1.0) * 0.5, -1.0, 1.0)))) <= 15.0
                    )
                    if cnt_r > best_med_inliers:
                        best_med_inliers = cnt_r
                        best_med_idx = ri
                R_ref = R_cands[best_med_idx]
                rot_inlier_bps = [
                    bp
                    for bp, R_o in zip(cons_bps, R_cands)
                    if float(np.degrees(np.arccos(np.clip((np.trace(R_ref @ R_o.T) - 1.0) * 0.5, -1.0, 1.0)))) <= 15.0
                ]
                if len(rot_inlier_bps) < 2:
                    continue

                M_rot = sum(bp[0].T @ bp[2] for bp in rot_inlier_bps)
                U_s, _, Vt_s = np.linalg.svd(M_rot)
                R_sim = U_s @ Vt_s
                if np.linalg.det(R_sim) < 0:
                    U_s[:, -1] *= -1
                    R_sim = U_s @ Vt_s
                t_cands = np.array([bp[1] - s_sim * (R_sim @ bp[3]) for bp in rot_inlier_bps], dtype=np.float64)
                t_sim = np.median(t_cands, axis=0)
                bridge_pairs = rot_inlier_bps

                # Snapshot component A before trial merge so a bad doorway bridge can NEVER corrupt it!
                def _comp_median_err(sc_dict: dict[str, Any]) -> tuple[float, int]:
                    errs_l = []
                    good_n = 0
                    for g_k, X_k in sc_dict["pts_3d"].items():
                        pe = []
                        for vi_k, ci_k in sc_dict["obs_by_gid"].get(g_k, {}).items():
                            c_k = sc_dict["views"][vi_k].detections[g_k][ci_k]
                            pr_k = _project_point(X_k, sc_dict["poses"][vi_k][0], sc_dict["poses"][vi_k][1], sc_dict["Ks"][vi_k], sc_dict["dists"][vi_k])
                            pe.append(float(np.hypot(pr_k[0] - c_k.u, pr_k[1] - c_k.v)))
                        if pe:
                            me_k = float(np.mean(pe))
                            errs_l.append(me_k)
                            if me_k <= 10.0:
                                good_n += 1
                    return (float(np.median(errs_l)) if errs_l else 0.0), good_n

                err_a_pre, good_a_pre = _comp_median_err(ca)
                err_b_pre, good_b_pre = _comp_median_err(cb)

                # Build trial merged component without mutating ca in-place until quality passes
                trial_views = list(ca["views"]) + list(cb["views"])
                trial_reg = list(ca["registered"])
                trial_poses = {k: (v[0].copy(), v[1].copy()) for k, v in ca["poses"].items()}
                trial_Ks = {k: v.copy() for k, v in ca["Ks"].items()}
                trial_dists = {k: v.copy() for k, v in ca["dists"].items()}
                trial_pts = {k: v.copy() for k, v in ca["pts_3d"].items()}
                trial_obs = {k: dict(v) for k, v in ca["obs_by_gid"].items()}

                v_offset = len(ca["views"])
                for vb in cb["registered"]:
                    new_v = v_offset + vb
                    Rb, _ = cv2.Rodrigues(cb["poses"][vb][0])
                    Cb = _cam_center(Rb, cb["poses"][vb][1])
                    R_new = Rb @ R_sim.T
                    C_new = s_sim * (R_sim @ Cb) + t_sim
                    t_new = -(R_new @ C_new).ravel()
                    rv_new, _ = cv2.Rodrigues(R_new)
                    trial_poses[new_v] = (rv_new.ravel(), t_new)
                    trial_Ks[new_v] = cb["Ks"][vb].copy()
                    trial_dists[new_v] = cb["dists"][vb].copy()
                    trial_reg.append(new_v)

                for gid, Xb in cb["pts_3d"].items():
                    Xa = s_sim * (R_sim @ Xb) + t_sim
                    b_obs = {v_offset + vb: ci for vb, ci in cb["obs_by_gid"].get(gid, {}).items()}
                    if gid not in trial_pts:
                        trial_pts[gid] = Xa
                        trial_obs[gid] = b_obs
                    else:
                        trial_obs[gid].update(b_obs)

                for _, _, _, _, v_idx, owner, inl_gids in bridge_pairs:
                    if owner == "EXT" or v_idx < 0:
                        continue
                    target_v = v_idx if owner == "A" else (v_offset + v_idx)
                    for g in inl_gids:
                        if g in trial_pts and g in trial_views[target_v].detections:
                            trial_obs.setdefault(g, {})[target_v] = 0

                trial_poses, trial_pts, trial_Ks, trial_dists = _run_sparse_bundle_adjustment(
                    trial_reg, trial_views, trial_poses, trial_Ks, trial_dists, trial_pts, trial_obs,
                    max_nfev=65, loss="cauchy",
                )

                trial_comp = {
                    "views": trial_views,
                    "registered": trial_reg,
                    "poses": trial_poses,
                    "Ks": trial_Ks,
                    "dists": trial_dists,
                    "pts_3d": trial_pts,
                    "obs_by_gid": trial_obs,
                    "was_merged": True,
                }
                err_post, good_post = _comp_median_err(trial_comp)
                expected_good = max(1, good_a_pre + good_b_pre - len(set(ca["pts_3d"]) & set(cb["pts_3d"])))
                if err_post > max(3.5, 2.2 * max(err_a_pre, err_b_pre, 0.5)) or good_post < int(0.85 * expected_good):
                    # Roll back bad doorway merge — preserve both rooms at full sub-pixel accuracy!
                    continue

                solved_comps[ia] = trial_comp
                solved_comps.pop(ib)
                merged_any = True
                break
            if merged_any:
                break

    # 4.55 Post-merge Stage 4b/4c cleanup: any component created by Sim(3) merging had bridged
    #      observations and cross-room LEDs combined after per-component pruning. Re-run outlier
    #      pruning (>6 px) + polish BA and bus-aware strip-jump / isolated-singleton filtering so
    #      merged multi-room maps get the exact same geometric cleanliness as single-room solves!
    for sc in solved_comps:
        if not sc.get("was_merged"):
            continue
        sc["poses"], sc["pts_3d"], sc["Ks"], sc["dists"], _ = _prune_bad_observations(
            sc["registered"], sc["views"], sc["poses"], sc["Ks"], sc["dists"], sc["pts_3d"], sc["obs_by_gid"]
        )
        _filter_strip_jump_spikes(
            solver_led_table, sc["pts_3d"], sc["obs_by_gid"], bus_bounds_by_ctrl, registered_count=len(sc["registered"])
        )

    # 4.6 Drop tiny redundant duplicate mini-zones (e.g. a stationary webcam seeing 15 LEDs that are
    #     already cleanly mapped inside the main zone) so they never float off in "+X nowheresville"!
    #     Genuine unbridged rooms have <50% LED overlap with the main zone and are always preserved.
    if len(solved_comps) >= 2:
        solved_comps.sort(key=lambda sc: len(sc["pts_3d"]), reverse=True)
        primary_gids = set(solved_comps[0]["pts_3d"].keys())
        kept_comps = [solved_comps[0]]
        for sc in solved_comps[1:]:
            sc_gids = set(sc["pts_3d"].keys())
            overlap_ratio = len(sc_gids & primary_gids) / max(len(sc_gids), 1)
            if len(sc_gids) <= 40 and overlap_ratio >= 0.50:
                continue
            kept_comps.append(sc)
        solved_comps = kept_comps

    # Emit final solved points, cameras, and summaries from merged components
    for comp_id, sc in enumerate(solved_comps):
        comp_views = sc["views"]
        registered = sc["registered"]
        poses = sc["poses"]
        Ks = sc["Ks"]
        dists = sc["dists"]
        pts_3d = sc["pts_3d"]
        obs_by_gid = sc["obs_by_gid"]

        comp_errs: list[float] = []
        cam_errs: dict[int, list[float]] = {v: [] for v in registered}
        for gid, X in pts_3d.items():
            errs = []
            for v, ci in obs_by_gid[gid].items():
                cand = comp_views[v].detections[gid][ci]
                proj = _project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v])
                e = float(np.hypot(proj[0] - cand.u, proj[1] - cand.v))
                errs.append(e)
                cam_errs[v].append(e)
            mean_e = float(np.mean(errs)) if errs else 0.0
            if mean_e > 15.0:
                continue
            comp_errs.append(mean_e)
            conf = float(np.clip(1.0 - mean_e / 12.0, 0.1, 1.0)) * min(1.0, len(obs_by_gid[gid]) / 3.0)
            if gid not in all_solved_points or conf > all_solved_points[gid][4]:
                all_solved_points[gid] = (X, len(obs_by_gid[gid]), mean_e, comp_id, conf)

        valid_reg = [
            v
            for v in registered
            if len(cam_errs[v]) >= 4 and (not cam_errs[v] or float(np.median(cam_errs[v])) <= 25.0)
        ]
        emitted_reg = valid_reg if len(valid_reg) >= 2 else registered

        for v in emitted_reg:
            rv, tv = poses[v]
            R, _ = cv2.Rodrigues(rv)
            pos = _cam_center(R, tv)
            look = (R.T @ np.array([0.0, 0.0, 1.0])).ravel()
            up = (R.T @ np.array([0.0, -1.0, 0.0])).ravel()
            cv_obj = comp_views[v]
            all_solved_cameras.append(
                SolvedCameraPose(
                    view_id=cv_obj.view_id,
                    round_id=cv_obj.round_id,
                    camera_id=cv_obj.camera_id,
                    camera_name=cv_obj.camera_name,
                    rvec=[float(x) for x in rv],
                    tvec=[float(x) for x in tv],
                    position=[float(x) for x in pos],
                    look_dir=[float(x) for x in look],
                    up_dir=[float(x) for x in up],
                    component_id=comp_id,
                    inlier_count=len(cam_errs[v]),
                    median_reproj_px=float(np.median(cam_errs[v])) if cam_errs[v] else 0.0,
                )
            )

        comp_summaries.append(
            ComponentSummary(
                component_id=comp_id,
                view_ids=[comp_views[v].view_id for v in emitted_reg],
                led_count=sum(1 for g, val in all_solved_points.items() if val[3] == comp_id and g not in virtual_bridge_gids),
                median_reproj_px=float(np.median(comp_errs)) if comp_errs else 0.0,
            )
        )

    # 5. Center & gravity-level EVERY solved component independently, and space unbridged
    #    secondary rooms neatly side-by-side along +X (floor-aligned) so multiple rooms never
    #    stack on top of each other before a bridge round merges them into component 0.
    if all_solved_points:
        view_by_id = {v.view_id: v for v in views}
        flip_y = np.diag([1.0, -1.0, -1.0])
        R_user_rot = _euler_xyz_matrix(rot_deg)

        gids_by_comp: dict[int, list[int]] = defaultdict(list)
        for gid, val in all_solved_points.items():
            gids_by_comp[val[3]].append(gid)

        solved_cids = sorted(gids_by_comp.keys())
        primary_cid = solved_cids[0]
        comp_xforms: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        cursor_x = 0.0
        floor_y = 0.0

        for cid in solved_cids:
            real_gids_c = [g for g in gids_by_comp[cid] if g not in virtual_bridge_gids]
            anchor_gids_c = real_gids_c if real_gids_c else gids_by_comp[cid]
            pts_c = np.array([all_solved_points[g][0] for g in anchor_gids_c], dtype=np.float64)
            centroid_c = np.mean(pts_c, axis=0)

            grav_vecs: list[np.ndarray] = []
            for cam in all_solved_cameras:
                if cam.component_id != cid:
                    continue
                vo = view_by_id.get(cam.view_id)
                if vo and vo.gravity_cam and len(vo.gravity_cam) == 3:
                    R_cam, _ = cv2.Rodrigues(np.array(cam.rvec, dtype=np.float64))
                    g_c = np.array(vo.gravity_cam, dtype=np.float64)
                    gn = float(np.linalg.norm(g_c))
                    if gn > 0.1:
                        grav_vecs.append((R_cam.T @ (g_c / gn)).ravel())

            if grav_vecs:
                g_mean = np.mean(grav_vecs, axis=0)
                g_three = flip_y @ g_mean
                R_level_c = _rotation_align_vectors(g_three, np.array([0.0, -1.0, 0.0], dtype=np.float64))
            else:
                R_level_c = np.eye(3, dtype=np.float64)

            R_c = (R_user_rot if cid == primary_cid else np.eye(3, dtype=np.float64)) @ R_level_c @ flip_y
            local_pts = ((pts_c - centroid_c) @ R_c.T) * scale_meters_per_unit

            if cid == primary_cid:
                offset_c = np.zeros(3, dtype=np.float64)
                cursor_x = float(np.max(local_pts[:, 0]))
                floor_y = float(np.min(local_pts[:, 1]))
            else:
                gap = 0.8 * scale_meters_per_unit
                dx = (cursor_x + gap) - float(np.min(local_pts[:, 0]))
                dy = floor_y - float(np.min(local_pts[:, 1]))
                offset_c = np.array([dx, dy, 0.0], dtype=np.float64)
                cursor_x = float(np.max(local_pts[:, 0])) + dx

            comp_xforms[cid] = (R_c, centroid_c, offset_c)

        for gid in list(all_solved_points.keys()):
            X, vc, me, cid, conf = all_solved_points[gid]
            R_c, centroid_c, offset_c = comp_xforms[cid]
            X_out = (R_c @ (X - centroid_c)) * scale_meters_per_unit + offset_c
            all_solved_points[gid] = (X_out, vc, me, cid, conf)

        for cam in all_solved_cameras:
            xform = comp_xforms.get(cam.component_id)
            if xform is None:
                continue
            R_c, centroid_c, offset_c = xform
            pos_out = (R_c @ (np.array(cam.position, dtype=np.float64) - centroid_c)) * scale_meters_per_unit + offset_c
            cam.position = [float(x) for x in pos_out]
            cam.look_dir = [float(x) for x in (R_c @ np.array(cam.look_dir, dtype=np.float64))]
            cam.up_dir = [float(x) for x in (R_c @ np.array(cam.up_dir, dtype=np.float64))]
            if cam.rvec and len(cam.rvec) == 3:
                R_old, _ = cv2.Rodrigues(np.array(cam.rvec, dtype=np.float64))
                R_out = R_old @ R_c.T
                t_out = -R_out @ pos_out
                rv_out, _ = cv2.Rodrigues(R_out)
                cam.rvec = [float(x) for x in rv_out.ravel()]
                cam.tvec = [float(x) for x in t_out.ravel()]

        # Drop empty 0-LED singleton summaries so dead views don't clutter multi-zone warnings
        non_empty_summaries = [cs for cs in comp_summaries if cs.led_count > 0]
        if non_empty_summaries:
            comp_summaries = non_empty_summaries

    # 6. Strip interpolation for occluded LEDs (explicitly tagged source="interpolated")
    seen_view_counts: dict[int, int] = defaultdict(int)
    for v in views:
        for gid in v.detections:
            seen_view_counts[gid] += 1

    interpolated = (
        _fill_strip_gaps(real_led_table, all_solved_points, bus_bounds_by_ctrl, max_interp_gap)
        if interpolate_occluded and all_solved_points
        else {}
    )
    for cs in comp_summaries:
        cs.led_count = sum(
            1 for g, val in all_solved_points.items() if val[3] == cs.component_id and g not in virtual_bridge_gids
        )

    # Assemble final MappedLED3D list (strictly excluding temporary bridge_only controllers!)
    mapped_leds: list[MappedLED3D] = []
    measured_count = 0
    interp_count = 0
    single_view_count = 0
    unmapped_count = 0
    all_reproj: list[float] = []
    bridge_led_count = sum(1 for g in all_solved_points if g in virtual_bridge_gids)

    for d in real_led_table:
        gid = d.global_id
        if gid in all_solved_points:
            X, vc, me, comp_id, conf = all_solved_points[gid]
            measured_count += 1
            all_reproj.append(me)
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=float(X[0]),
                    y=float(X[1]),
                    z=float(X[2]),
                    source="measured",
                    views_count=vc,
                    reproj_error_px=round(me, 3),
                    confidence=round(conf, 3),
                    component_id=comp_id,
                    uncertainty=0.0,
                )
            )
        elif gid in interpolated:
            X, comp_id, unc = interpolated[gid]
            interp_count += 1
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=float(X[0]),
                    y=float(X[1]),
                    z=float(X[2]),
                    source="interpolated",
                    views_count=seen_view_counts.get(gid, 0),
                    reproj_error_px=0.0,
                    confidence=0.35,
                    component_id=comp_id,
                    uncertainty=round(unc, 4),
                )
            )
        else:
            vc = seen_view_counts.get(gid, 0)
            if vc == 1:
                single_view_count += 1
            else:
                unmapped_count += 1
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    source="unmapped",
                    views_count=vc,
                    confidence=0.0,
                )
            )

    return Map3DResult(
        leds=mapped_leds,
        cameras=all_solved_cameras,
        components=comp_summaries,
        total_leds=len(real_led_table),
        measured_count=measured_count,
        interpolated_count=interp_count,
        single_view_count=single_view_count,
        unmapped_count=unmapped_count,
        bridge_led_count=bridge_led_count,
        median_reproj_px=round(float(np.median(all_reproj)), 3) if all_reproj else 0.0,
        solve_time_sec=round(time.monotonic() - t0, 3),
        scale_meters_per_unit=scale_meters_per_unit,
        rotation_euler_deg=rot_deg,
    )


def _run_anchored_patch_ba(
    anchored_views: list[int],
    views: list[ViewObservations],
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    Ks: dict[int, np.ndarray],
    dists: dict[int, np.ndarray],
    frozen_anchors: dict[int, np.ndarray],
    anchor_inliers_by_view: dict[int, list[tuple[int, int]]],
    target_pts: dict[int, np.ndarray],
    target_obs: dict[int, dict[int, int]],
    max_nfev: int = 45,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, np.ndarray]]:
    """Fast sparse Cauchy BA optimizing ONLY the newly anchored camera poses and target LED
    3D coordinates while keeping all untouched existing 3D anchor LEDs strictly frozen.
    """
    cam_list = list(anchored_views)
    cam_idx_map = {v: i for i, v in enumerate(cam_list)}
    pt_list = sorted(target_pts.keys())
    pt_idx_map = {g: i for i, g in enumerate(pt_list)}
    n_cams = len(cam_list)
    n_pts = len(pt_list)

    # Collect (cam_idx, fixed_X, u, v) for anchor observations
    anchor_res: list[tuple[int, np.ndarray, float, float]] = []
    for v in cam_list:
        ci_cam = cam_idx_map[v]
        for g, cand_i in anchor_inliers_by_view.get(v, []):
            cands = views[v].detections.get(g)
            if cands and cand_i < len(cands) and g in frozen_anchors:
                anchor_res.append((ci_cam, frozen_anchors[g], float(cands[cand_i].u), float(cands[cand_i].v)))

    # Collect (cam_idx, pt_idx, u, v) for target LED observations
    target_res: list[tuple[int, int, float, float]] = []
    for g in pt_list:
        pi = pt_idx_map[g]
        for v, cand_i in target_obs.get(g, {}).items():
            if v not in cam_idx_map:
                continue
            cands = views[v].detections.get(g)
            if cands and cand_i < len(cands):
                target_res.append((cam_idx_map[v], pi, float(cands[cand_i].u), float(cands[cand_i].v)))

    if not target_res or not anchor_res:
        return poses, target_pts

    x0 = np.zeros(n_cams * 6 + n_pts * 3, dtype=np.float64)
    for i, v in enumerate(cam_list):
        x0[i * 6 : i * 6 + 3] = poses[v][0]
        x0[i * 6 + 3 : i * 6 + 6] = poses[v][1]
    for i, g in enumerate(pt_list):
        x0[n_cams * 6 + i * 3 : n_cams * 6 + i * 3 + 3] = target_pts[g]

    n_a = len(anchor_res)
    n_t = len(target_res)
    n_res = 2 * (n_a + n_t)
    sparsity = lil_matrix((n_res, len(x0)), dtype=int)
    for k, (ci_cam, _, _, _) in enumerate(anchor_res):
        r0 = 2 * k
        sparsity[r0 : r0 + 2, ci_cam * 6 : ci_cam * 6 + 6] = 1
    for k, (ci_cam, pi, _, _) in enumerate(target_res):
        r0 = 2 * (n_a + k)
        sparsity[r0 : r0 + 2, ci_cam * 6 : ci_cam * 6 + 6] = 1
        p0 = n_cams * 6 + pi * 3
        sparsity[r0 : r0 + 2, p0 : p0 + 3] = 1

    anchor_by_cam: dict[int, tuple[np.ndarray, np.ndarray, list[int]]] = {}
    for k, (ci_cam, Xf, u, v_px) in enumerate(anchor_res):
        anchor_by_cam.setdefault(ci_cam, ([], [], []))[0].append(Xf)  # type: ignore[arg-type]
        anchor_by_cam[ci_cam][1].append((u, v_px))  # type: ignore[arg-type]
        anchor_by_cam[ci_cam][2].append(k)
    anchor_packed = {
        ci_cam: (np.asarray(xs, dtype=np.float64), np.asarray(uvs, dtype=np.float64), idxs)
        for ci_cam, (xs, uvs, idxs) in anchor_by_cam.items()
    }

    target_by_cam: dict[int, tuple[list[int], list[tuple[float, float]], list[int]]] = {}
    for k, (ci_cam, pi, u, v_px) in enumerate(target_res):
        target_by_cam.setdefault(ci_cam, ([], [], []))[0].append(pi)
        target_by_cam[ci_cam][1].append((u, v_px))
        target_by_cam[ci_cam][2].append(k)
    target_packed = {
        ci_cam: (np.asarray(pis, dtype=int), np.asarray(uvs, dtype=np.float64), idxs)
        for ci_cam, (pis, uvs, idxs) in target_by_cam.items()
    }

    def residuals(x: np.ndarray) -> np.ndarray:
        out = np.empty(n_res, dtype=np.float64)
        pts_arr = x[n_cams * 6 :].reshape(n_pts, 3) if n_pts > 0 else np.zeros((0, 3), dtype=np.float64)
        for ci_cam, v in enumerate(cam_list):
            rv = x[ci_cam * 6 : ci_cam * 6 + 3].reshape(3, 1)
            tv = x[ci_cam * 6 + 3 : ci_cam * 6 + 6].reshape(3, 1)
            Kv = Ks[v]
            dv = dists[v]
            if ci_cam in anchor_packed:
                xs, uvs, idxs = anchor_packed[ci_cam]
                proj, _ = cv2.projectPoints(xs, rv, tv, Kv, dv)
                diff = proj.reshape(-1, 2) - uvs
                for row_i, k in enumerate(idxs):
                    out[2 * k] = diff[row_i, 0]
                    out[2 * k + 1] = diff[row_i, 1]
            if ci_cam in target_packed:
                pis, uvs, idxs = target_packed[ci_cam]
                proj, _ = cv2.projectPoints(pts_arr[pis], rv, tv, Kv, dv)
                diff = proj.reshape(-1, 2) - uvs
                for row_i, k in enumerate(idxs):
                    r0 = 2 * (n_a + k)
                    out[r0] = diff[row_i, 0]
                    out[r0 + 1] = diff[row_i, 1]
        return out

    try:
        res = least_squares(
            residuals,
            x0,
            method="trf",
            loss="cauchy",
            f_scale=2.0,
            jac_sparsity=sparsity,
            x_scale="jac",
            max_nfev=max_nfev,
        )
        xf = res.x
    except Exception:
        return poses, target_pts

    new_poses = dict(poses)
    for i, v in enumerate(cam_list):
        new_poses[v] = (xf[i * 6 : i * 6 + 3].copy(), xf[i * 6 + 3 : i * 6 + 6].copy())
    new_pts = dict(target_pts)
    for i, g in enumerate(pt_list):
        new_pts[g] = xf[n_cams * 6 + i * 3 : n_cams * 6 + i * 3 + 3].copy()
    return new_poses, new_pts


def solve_anchored_patch_3d(
    existing_map: Map3DResult,
    patch_rounds: list[tuple[int, ScanRound]],
    led_table: list[LEDDescriptor],
    valid_from_round: dict[int, int] | None = None,
    bridge_controller_ids: set[str] | None = None,
    controller_bus_lengths: dict[str, list[int]] | None = None,
    interpolate_occluded: bool = True,
    max_interp_gap: int = 8,
    enforce_world_gravity: bool = True,
) -> tuple[Map3DResult, dict[str, Any]] | None:
    """Fast (~1-2s) incremental 3D patch solver anchored to an existing Map3DResult.

    - Freezes all untouched existing `measured` LEDs (component 0) as 3D PnP anchors.
    - Localizes new patch camera views directly in the existing leveled 3D frame.
    - Automatically identifies BOTH unmapped/new LEDs AND previously-mapped LEDs that
      physically moved (>= 2 anchored views disagreeing with old 3D projection by > 15 px).
    - Triangulates, Viterbi-filters, mini-BA polishes, and spike-filters ONLY the target
      LEDs without shifting untouched LEDs; returns None if < 2 views anchor cleanly so
      the caller can seamlessly fall back to full `solve_multi_round_3d`.
    """
    t0 = time.monotonic()
    bridge_cids = set(bridge_controller_ids or ())
    vfr = valid_from_round or {}
    bus_bounds_by_ctrl = _build_bus_bounds(controller_bus_lengths)
    real_led_table = [d for d in led_table if d.controller_id not in bridge_cids]
    real_gids = {d.global_id for d in real_led_table}

    # 1. Collect frozen anchor LEDs from primary component of existing_map
    comp_counts: dict[int, int] = defaultdict(int)
    for l in existing_map.leds:
        if l.source == "measured" and l.global_id in real_gids:
            comp_counts[l.component_id] += 1
    if not comp_counts:
        return None
    primary_cid = max(comp_counts, key=lambda c: comp_counts[c])

    existing_measured: dict[int, np.ndarray] = {}
    existing_led_meta: dict[int, MappedLED3D] = {}
    for l in existing_map.leds:
        if l.global_id not in real_gids:
            continue
        existing_led_meta[l.global_id] = l
        if l.source == "measured" and l.component_id == primary_cid:
            existing_measured[l.global_id] = np.array([l.x, l.y, l.z], dtype=np.float64)

    if len(existing_measured) < 12:
        return None

    # Compute scene span & median single-LED step for scale-invariant guards
    anchor_arr = np.array(list(existing_measured.values()), dtype=np.float64)
    scene_span = max(float(np.linalg.norm(anchor_arr.max(axis=0) - anchor_arr.min(axis=0))), 0.1)
    step_samples: list[float] = []
    by_bus_anc: dict[tuple[str, int], list[LEDDescriptor]] = defaultdict(list)
    for d in real_led_table:
        if d.global_id in existing_measured:
            by_bus_anc[(d.controller_id, _bus_index(bus_bounds_by_ctrl, d.controller_id, d.led_index))].append(d)
    for descs in by_bus_anc.values():
        descs.sort(key=lambda d: d.led_index)
        for a, b in zip(descs, descs[1:]):
            g = b.led_index - a.led_index
            if 1 <= g <= 4:
                step_samples.append(
                    float(np.linalg.norm(existing_measured[b.global_id] - existing_measured[a.global_id])) / g
                )
    global_med_step = max(float(np.median(step_samples)) if step_samples else 0.025, 1e-4)

    # 2. Flatten enabled patch rounds (honoring valid_from_round)
    patch_views: list[ViewObservations] = []
    view_round_idx: list[int] = []
    first_patch_round_idx = min((r_idx for r_idx, rnd in patch_rounds if rnd.enabled), default=1)
    for r_idx, rnd in patch_rounds:
        if not rnd.enabled:
            continue
        for v in rnd.views:
            filtered = {
                gid: cands
                for gid, cands in v.detections.items()
                if gid in real_gids and not (gid in vfr and r_idx < vfr[gid])
            }
            patch_views.append(v.model_copy(update={"detections": filtered}))
            view_round_idx.append(r_idx)

    if len(patch_views) < 2:
        return None

    # 3. Localize each patch view directly into the existing leveled 3D frame via RANSAC PnP
    expected_g = (_euler_xyz_matrix(existing_map.rotation_euler_deg or [0.0, 0.0, 0.0]) @ np.array([0.0, -1.0, 0.0])).ravel()
    anchored: list[int] = []
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    Ks: dict[int, np.ndarray] = {}
    dists: dict[int, np.ndarray] = {}
    cam_centers: dict[int, np.ndarray] = {}
    anchor_inliers_by_view: dict[int, list[tuple[int, int]]] = {}

    for vi, vo in enumerate(patch_views):
        matches = [g for g in vo.detections if g in existing_measured and vo.detections[g]]
        if len(matches) < 8:
            continue
        K = _K_from_intrinsics(vo.intrinsics)
        dist = _dist_from_intrinsics(vo.intrinsics)
        all_obj = np.array([existing_measured[g] for g in matches], dtype=np.float64)
        all_img = np.array([[vo.detections[g][0].u, vo.detections[g][0].v] for g in matches], dtype=np.float64)
        thresh = 20.0 if vo.intrinsics.source == "estimated_fov" else 10.0
        max_med = 10.0 if vo.intrinsics.source == "estimated_fov" else 6.5

        # Two-stage quality-first PnP: clean multi-pixel anchors first, then re-evaluate all matches
        raw_subsets = [
            [i for i, g in enumerate(matches) if vo.detections[g][0].psf_sigma > 0.55],
            [i for i, g in enumerate(matches) if vo.detections[g][0].psf_sigma > 0.55 and vo.detections[g][0].hamming_dist == 0],
            list(range(len(matches))),
        ]
        seen_subsets: set[tuple[int, ...]] = set()
        best: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
        for sub_pos, sub_idx in enumerate(raw_subsets):
            if len(sub_idx) < 8:
                continue
            key = tuple(sub_idx)
            if key in seen_subsets:
                continue
            seen_subsets.add(key)

            sub_obj = all_obj[sub_idx]
            sub_img = all_img[sub_idx]
            ok, rv, tv, inl = cv2.solvePnPRansac(
                sub_obj, sub_img, K, dist, iterationsCount=2000, reprojectionError=thresh, flags=cv2.SOLVEPNP_SQPNP
            )
            if not ok or inl is None or len(inl) < 8:
                continue
            inl_sub = inl.ravel()
            ok2, rv2, tv2 = cv2.solvePnP(
                sub_obj[inl_sub], sub_img[inl_sub], K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
            rv_f = rv2.ravel() if ok2 else rv.ravel()
            tv_f = tv2.ravel() if ok2 else tv.ravel()

            proj_all, _ = cv2.projectPoints(all_obj, rv_f.reshape(3, 1), tv_f.reshape(3, 1), K, dist)
            errs_all = np.linalg.norm(proj_all.reshape(-1, 2) - all_img, axis=1)
            full_inl = np.flatnonzero(errs_all <= thresh)
            if len(full_inl) < 8:
                continue

            ok3, rv3, tv3 = cv2.solvePnP(
                all_obj[full_inl],
                all_img[full_inl],
                K,
                dist,
                rv_f.reshape(3, 1),
                tv_f.reshape(3, 1),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok3:
                rv_f = rv3.ravel()
                tv_f = tv3.ravel()
            proj_chk, _ = cv2.projectPoints(all_obj[full_inl], rv_f.reshape(3, 1), tv_f.reshape(3, 1), K, dist)
            errs = np.linalg.norm(proj_chk.reshape(-1, 2) - all_img[full_inl], axis=1)
            med_err = float(np.median(errs))
            if med_err > max_med:
                continue

            R_f, _ = cv2.Rodrigues(rv_f)
            if enforce_world_gravity and vo.gravity_cam and len(vo.gravity_cam) == 3:
                gc = np.asarray(vo.gravity_cam, dtype=np.float64)
                gcn = float(np.linalg.norm(gc))
                if gcn > 0.1:
                    cand_gw = (R_f.T @ (gc / gcn)).ravel()
                    if float(np.degrees(np.arccos(np.clip(np.dot(cand_gw, expected_g), -1.0, 1.0)))) > 30.0:
                        continue

            if best is None or (len(full_inl), -med_err) > (len(best[2]), -best[4]):
                best = (rv_f, tv_f, full_inl, errs, med_err)
            if sub_pos == 0 and len(full_inl) >= 40:
                break

        if best is None:
            continue
        rv_f, tv_f, full_inl, errs, _ = best
        R_f, _ = cv2.Rodrigues(rv_f)
        anchored.append(vi)
        poses[vi] = (rv_f, tv_f)
        Ks[vi] = K
        dists[vi] = dist
        cam_centers[vi] = _cam_center(R_f, tv_f)
        # Keep only tight inliers (<= 6.5 px calibrated / <= 12 px estimated_fov) as frozen anchors
        inlier_cut = 12.0 if vo.intrinsics.source == "estimated_fov" else 6.5
        anchor_inliers_by_view[vi] = [
            (matches[int(idx_i)], 0) for idx_i, err_i in zip(full_inl, errs) if float(err_i) <= inlier_cut
        ]

    if len(anchored) < 2:
        return None

    # Require real physical stereo baseline among anchored patch views (Invariant #2):
    # keep strict scale-adaptive floor for same-camera multi-round pairs, and parallax-friendly
    # short floor for distinct physical cameras.
    cam_pos_arr = np.array([cam_centers[v] for v in anchored], dtype=np.float64)
    patch_cam_span = _robust_cam_span(cam_pos_arr)
    min_baseline_same = min(0.25, max(0.03, 0.04 * max(scene_span, patch_cam_span)))
    min_baseline_diff = min(min_baseline_same, max(0.015, 1.5 * global_med_step))
    has_stereo_pair = False
    for i in range(len(anchored)):
        va = anchored[i]
        for j in range(i + 1, len(anchored)):
            vb = anchored[j]
            req_b = min_baseline_same if patch_views[va].camera_id == patch_views[vb].camera_id else min_baseline_diff
            if float(np.linalg.norm(cam_centers[va] - cam_centers[vb])) >= req_b:
                has_stereo_pair = True
                break
        if has_stereo_pair:
            break
    if not has_stereo_pair:
        return None

    # 4. Identify target LEDs: (a) unmapped/new LEDs, and (b) auto-detected MOVED LEDs!
    obs_views_by_gid: dict[int, list[int]] = defaultdict(list)
    for vi in anchored:
        for gid, cands in patch_views[vi].detections.items():
            if cands:
                obs_views_by_gid[gid].append(vi)

    R_mats = {vi: cv2.Rodrigues(poses[vi][0])[0] for vi in anchored}
    unmapped_targets: set[int] = set()
    moved_candidates: set[int] = set()
    mov_min_round: dict[int, int] = {}
    for gid, vlist in obs_views_by_gid.items():
        if len(vlist) < 2:
            continue
        if gid not in existing_measured:
            unmapped_targets.add(gid)
            continue
        # Chronological move detection: find latest round agreeing with X_old (with z > 0.05),
        # and only flag a physical move if >= 2 strictly later views with exact codewords (hd == 0),
        # positive depth, and >= 5 deg parallax disagree significantly with X_old.
        X_old = existing_measured[gid]
        agree_max_r = 0
        per_v: list[tuple[int, int, float, int, float, float]] = []
        for vi in vlist:
            z_old = float((R_mats[vi] @ X_old + poses[vi][1])[2])
            pr = _project_point(X_old, poses[vi][0], poses[vi][1], Ks[vi], dists[vi])
            cands = patch_views[vi].detections[gid]
            min_e = min(float(np.hypot(pr[0] - c.u, pr[1] - c.v)) for c in cands)
            r_vi = view_round_idx[vi]
            is_est = patch_views[vi].intrinsics.source == "estimated_fov"
            agree_cut = 15.0 if is_est else 10.0
            dis_cut = 40.0 if is_est else 25.0
            per_v.append((vi, r_vi, min_e, cands[0].hamming_dist, dis_cut, z_old))
            if z_old > 0.05 and min_e <= agree_cut and r_vi > agree_max_r:
                agree_max_r = r_vi
        disagree_after = [
            vi
            for vi, r_vi, e, hd, dc, z_old in per_v
            if r_vi > agree_max_r and hd == 0 and z_old > 0.05 and e > dc
        ]
        if len(disagree_after) >= 2:
            ang_dis = _triangulation_angle_deg(X_old, [cam_centers[v] for v in disagree_after])
            if ang_dis >= 5.0:
                moved_candidates.add(gid)
                mov_min_round[gid] = min(view_round_idx[v] for v in disagree_after)

    target_gids = unmapped_targets | moved_candidates

    # Strip moved_candidates from anchor_inliers_by_view ONLY on or after their move round
    if mov_min_round:
        for vi in anchored:
            r_vi = view_round_idx[vi]
            anchor_inliers_by_view[vi] = [
                (g, ci)
                for g, ci in anchor_inliers_by_view[vi]
                if g not in mov_min_round or r_vi < mov_min_round[g]
            ]

    untouched_anchors = {g: X for g, X in existing_measured.items() if g not in moved_candidates}

    # 5. Two-pass stereo-pair polish: seed at 18px into Cauchy mini-BA so paired cameras lock
    #    together epipolarly, then re-enumerate at strict 12px, Anchor-Guided Viterbi-filter, and polish.
    target_pts: dict[int, np.ndarray] = {}
    target_obs: dict[int, dict[int, int]] = {}
    if target_gids:
        for pass_reproj, ba_nfev in ((18.0, 45), (12.0, 30)):
            hyps: dict[int, list[tuple[np.ndarray, dict[int, int], float, float]]] = {}
            for gid in sorted(target_gids):
                cand_views = (
                    [v for v in anchored if view_round_idx[v] >= mov_min_round[gid]]
                    if gid in mov_min_round
                    else anchored
                )
                hs = _enumerate_led_hypotheses(
                    gid,
                    cand_views,
                    patch_views,
                    poses,
                    Ks,
                    dists,
                    max_reproj_px=pass_reproj,
                    min_parallax_deg=5.0,
                    min_baseline=min_baseline_same,
                    distinct_cam_min_baseline=min_baseline_diff,
                )
                if hs:
                    hyps[gid] = hs
            viterbi_sel = _viterbi_select_strip_hypotheses(
                real_led_table,
                hyps,
                bus_bounds_by_ctrl=bus_bounds_by_ctrl,
                frozen_anchors=untouched_anchors,
            )
            target_pts = {g: val[0] for g, val in viterbi_sel.items()}
            target_obs = {g: val[1] for g, val in viterbi_sel.items()}
            if not target_pts:
                break
            poses, target_pts = _run_anchored_patch_ba(
                anchored,
                patch_views,
                poses,
                Ks,
                dists,
                existing_measured,
                anchor_inliers_by_view,
                target_pts,
                target_obs,
                max_nfev=ba_nfev,
            )
            for vi in anchored:
                Rv, _ = cv2.Rodrigues(poses[vi][0])
                cam_centers[vi] = _cam_center(Rv, poses[vi][1])

        if target_pts:
            # Per-observation outlier pruning (>6 px) on target LEDs
            pruned_any = False
            for gid in list(target_pts.keys()):
                obs_map = target_obs.get(gid, {})
                if len(obs_map) <= 2:
                    continue
                X = target_pts[gid]
                scored = []
                for v, ci in obs_map.items():
                    cand = patch_views[v].detections[gid][ci]
                    pr = _project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v])
                    scored.append((float(np.hypot(pr[0] - cand.u, pr[1] - cand.v)), v, ci))
                good = [(e, v, ci) for e, v, ci in scored if e <= 6.0]
                if len(good) >= 2 and len(good) < len(scored):
                    if _triangulation_angle_deg(X, [cam_centers[v] for _, v, _ in good]) >= 5.0:
                        target_obs[gid] = {v: ci for _, v, ci in good}
                        pruned_any = True
            if pruned_any:
                poses, target_pts = _run_anchored_patch_ba(
                    anchored,
                    patch_views,
                    poses,
                    Ks,
                    dists,
                    existing_measured,
                    anchor_inliers_by_view,
                    target_pts,
                    target_obs,
                    max_nfev=30,
                )

            # Confirm moved candidates strictly (clean reproj <= 5 px, parallax >= 5 deg, real physical move)
            move_thresh = max(4.0 * global_med_step, 0.08 * existing_map.scale_meters_per_unit)
            confirmed_moved: set[int] = set()
            for gid in list(target_pts.keys()):
                obs_map = target_obs.get(gid, {})
                if len(obs_map) < 2:
                    target_pts.pop(gid, None)
                    target_obs.pop(gid, None)
                    continue
                X = target_pts[gid]
                errs = [
                    float(np.hypot(*(_project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v]) - np.array([patch_views[v].detections[gid][ci].u, patch_views[v].detections[gid][ci].v]))))
                    for v, ci in obs_map.items()
                ]
                mean_e = float(np.mean(errs))
                ang = _triangulation_angle_deg(X, [cam_centers[v] for v in obs_map])
                if gid in moved_candidates:
                    disp = float(np.linalg.norm(X - existing_measured[gid]))
                    if mean_e <= 5.0 and ang >= 5.0 and disp >= move_thresh:
                        confirmed_moved.add(gid)
                    else:
                        target_pts.pop(gid, None)
                        target_obs.pop(gid, None)
                elif mean_e > 12.0 or ang < 3.0:
                    target_pts.pop(gid, None)
                    target_obs.pop(gid, None)

            # Run bus-aware spike filter against combined (untouched anchors + new target points)
            combined_pts = {g: X.copy() for g, X in existing_measured.items() if g not in confirmed_moved}
            combined_obs: dict[int, dict[int, int]] = {g: {0: 0, 1: 0, 2: 0, 3: 0} for g in combined_pts}
            for gid, X in target_pts.items():
                combined_pts[gid] = X
                combined_obs[gid] = target_obs[gid]
            _filter_strip_jump_spikes(
                real_led_table,
                combined_pts,
                combined_obs,
                bus_bounds_by_ctrl,
                registered_count=max(len(anchored), len(existing_map.cameras)),
            )
            for gid in list(target_pts.keys()):
                if gid not in combined_pts:
                    target_pts.pop(gid, None)
                    target_obs.pop(gid, None)
                    confirmed_moved.discard(gid)
        else:
            confirmed_moved = set()
    else:
        confirmed_moved = set()

    newly_mapped = set(target_pts.keys()) - confirmed_moved
    new_valid_from_round = {gid: mov_min_round.get(gid, first_patch_round_idx) for gid in confirmed_moved}

    # 6. Splice updated target LEDs into frozen existing_map and re-interpolate cleanly
    all_solved_points: dict[int, tuple[np.ndarray, int, float, int, float]] = {}
    for l in existing_map.leds:
        if l.global_id in real_gids and l.source == "measured" and l.global_id not in target_pts:
            all_solved_points[l.global_id] = (
                np.array([l.x, l.y, l.z], dtype=np.float64),
                l.views_count,
                l.reproj_error_px,
                l.component_id,
                l.confidence,
            )

    for gid, X in target_pts.items():
        obs_map = target_obs[gid]
        errs = [
            float(np.hypot(*(_project_point(X, poses[v][0], poses[v][1], Ks[v], dists[v]) - np.array([patch_views[v].detections[gid][ci].u, patch_views[v].detections[gid][ci].v]))))
            for v, ci in obs_map.items()
        ]
        me = float(np.mean(errs)) if errs else 0.0
        conf = float(np.clip(1.0 - me / 12.0, 0.1, 1.0)) * min(1.0, len(obs_map) / 3.0)
        all_solved_points[gid] = (X, len(obs_map), me, primary_cid, conf)

    # Re-check every light (frozen ones too) against strip reach, then re-fill occluded gaps
    interpolated = (
        _fill_strip_gaps(real_led_table, all_solved_points, bus_bounds_by_ctrl, max_interp_gap)
        if interpolate_occluded and all_solved_points
        else {}
    )

    # Assemble updated MappedLED3D list & camera poses
    seen_in_patch: dict[int, int] = defaultdict(int)
    for vo in patch_views:
        for gid in vo.detections:
            seen_in_patch[gid] += 1

    mapped_leds: list[MappedLED3D] = []
    measured_count = 0
    interp_count = 0
    single_view_count = 0
    unmapped_count = 0
    all_reproj: list[float] = []
    for d in real_led_table:
        gid = d.global_id
        if gid in all_solved_points:
            X, vc, me, comp_id, conf = all_solved_points[gid]
            measured_count += 1
            all_reproj.append(me)
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=float(X[0]),
                    y=float(X[1]),
                    z=float(X[2]),
                    source="measured",
                    views_count=vc,
                    reproj_error_px=round(me, 3),
                    confidence=round(conf, 3),
                    component_id=comp_id,
                    uncertainty=0.0,
                )
            )
        elif gid in interpolated:
            X, comp_id, unc = interpolated[gid]
            interp_count += 1
            prev_vc = existing_led_meta[gid].views_count if gid in existing_led_meta else 0
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=float(X[0]),
                    y=float(X[1]),
                    z=float(X[2]),
                    source="interpolated",
                    views_count=max(prev_vc, seen_in_patch.get(gid, 0)),
                    reproj_error_px=0.0,
                    confidence=0.35,
                    component_id=comp_id,
                    uncertainty=round(unc, 4),
                )
            )
        else:
            prev_vc = existing_led_meta[gid].views_count if gid in existing_led_meta else 0
            vc = max(prev_vc, seen_in_patch.get(gid, 0))
            if vc == 1:
                single_view_count += 1
            else:
                unmapped_count += 1
            mapped_leds.append(
                MappedLED3D(
                    global_id=gid,
                    controller_id=d.controller_id,
                    controller_name=d.controller_name,
                    led_index=d.led_index,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    source="unmapped",
                    views_count=vc,
                    confidence=0.0,
                )
            )

    # Merge existing solved cameras (filtering legacy ghost outliers) + newly anchored patch cameras
    max_cam_norm = max(50.0, 20.0 * scene_span)
    cam_by_vid = {
        c.view_id: c.model_copy(deep=True)
        for c in existing_map.cameras
        if c.inlier_count >= 4
        and c.median_reproj_px <= 25.0
        and float(np.linalg.norm(c.position)) <= max_cam_norm
    }
    for vi in anchored:
        rv, tv = poses[vi]
        R, _ = cv2.Rodrigues(rv)
        pos = _cam_center(R, tv)
        look = (R.T @ np.array([0.0, 0.0, 1.0])).ravel()
        up = (R.T @ np.array([0.0, -1.0, 0.0])).ravel()
        vo = patch_views[vi]
        Kv, dv = Ks[vi], dists[vi]
        cam_errs_vi: list[float] = []
        for g_a, ci_a in anchor_inliers_by_view.get(vi, []):
            if g_a in existing_measured:
                cands_a = vo.detections.get(g_a)
                if cands_a and ci_a < len(cands_a):
                    pr = _project_point(existing_measured[g_a], rv, tv, Kv, dv)
                    cam_errs_vi.append(float(np.hypot(pr[0] - cands_a[ci_a].u, pr[1] - cands_a[ci_a].v)))
        for g_t, obs_m in target_obs.items():
            if vi in obs_m and g_t in target_pts:
                cands_t = vo.detections.get(g_t)
                ci_t = obs_m[vi]
                if cands_t and ci_t < len(cands_t):
                    pr = _project_point(target_pts[g_t], rv, tv, Kv, dv)
                    cam_errs_vi.append(float(np.hypot(pr[0] - cands_t[ci_t].u, pr[1] - cands_t[ci_t].v)))
        inl_cnt = len(anchor_inliers_by_view.get(vi, [])) + sum(1 for obs_m in target_obs.values() if vi in obs_m)
        cam_by_vid[vo.view_id] = SolvedCameraPose(
            view_id=vo.view_id,
            round_id=vo.round_id,
            camera_id=vo.camera_id,
            camera_name=vo.camera_name,
            rvec=[float(x) for x in rv],
            tvec=[float(x) for x in tv],
            position=[float(x) for x in pos],
            look_dir=[float(x) for x in look],
            up_dir=[float(x) for x in up],
            component_id=primary_cid,
            inlier_count=inl_cnt,
            median_reproj_px=round(float(np.median(cam_errs_vi)), 3) if cam_errs_vi else 0.0,
        )

    out_cams = list(cam_by_vid.values())
    comp_summaries = [cs.model_copy(deep=True) for cs in existing_map.components]
    for cs in comp_summaries:
        if cs.component_id == primary_cid:
            cs.led_count = sum(1 for val in all_solved_points.values() if val[3] == primary_cid)
            cs.view_ids = [c.view_id for c in out_cams if c.component_id == primary_cid]
            cs.median_reproj_px = round(float(np.median(all_reproj)), 3) if all_reproj else cs.median_reproj_px

    updated_map = Map3DResult(
        leds=mapped_leds,
        cameras=out_cams,
        components=comp_summaries,
        total_leds=len(real_led_table),
        measured_count=measured_count,
        interpolated_count=interp_count,
        single_view_count=single_view_count,
        unmapped_count=unmapped_count,
        bridge_led_count=existing_map.bridge_led_count,
        median_reproj_px=round(float(np.median(all_reproj)), 3) if all_reproj else 0.0,
        solve_time_sec=round(time.monotonic() - t0, 3),
        scale_meters_per_unit=existing_map.scale_meters_per_unit,
        rotation_euler_deg=list(existing_map.rotation_euler_deg),
    )
    info = {
        "anchored_views": len(anchored),
        "newly_mapped": len(newly_mapped),
        "moved": len(confirmed_moved),
        "valid_from_round_updates": new_valid_from_round,
    }
    return updated_map, info
