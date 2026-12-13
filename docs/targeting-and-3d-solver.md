# Optical LED Targeting & Multi-Round 3D Solver

> **Maintenance:** Update this document whenever you change [`host/src/ledmap/mapping/`](../host/src/ledmap/mapping/) or the auto-level endpoint in [`host/src/ledmap/api/server.py`](../host/src/ledmap/api/server.py).

Technical reference for the optical decoding pipeline and multi-round 3D SfM/BA solver. Keep every invariant below intact when tuning thresholds or adding capture modes.

---

## 1. DC-Balanced Ternary ECC Codebook (`codebook.py`)

Source: [`host/src/ledmap/mapping/codebook.py`](../host/src/ledmap/mapping/codebook.py) (`TernaryECCCodebook`, `DecodeResult`)

Encodes LEDs using pure primary symbols `{0: R, 1: G, 2: B}` via a systematic linear code $[n_{\text{frames}}, k_{\text{data}}, d_{\min} \ge 3]$ over $\mathrm{GF}(3)$:

- **Frame count scaling (`n_frames = k_data + r_parity`):**
  - $k_{\text{data}} = \max(3, \lceil \log_3(\max(n_{\text{leds}} + 2, 4)) \rceil)$ (reserves codeword `0` and pilot headroom).
  - $r_{\text{parity}} \ge 3$ is the smallest integer with $(3^r - 1)/2 \ge k_{\text{data}} + r$ (number of projective points in $\mathrm{PG}(r-1, 3)$). For larger scenes ($k_{\text{data}} \ge 7$), a sphere-packing guard increments $r_{\text{parity}}$ (up to `6`) until the Hamming-1 ball fill ratio $n_{\text{leds}}(1 + 2 n_{\text{frames}}) / 3^{n_{\text{frames}}} \le 0.20$ (so e.g. $\sim 6\text{k}$ LEDs use $k=8, r=5 \implies 13$ frames at $\sim 10\%$ fill instead of $11$ frames at $\sim 84\%$ saturation).
  - Example budgets: $\le 727$ LEDs $\to k=6, r=3 \implies 9$ frames; $\sim 6\text{k}$ LEDs $\to k=8, r=5 \implies 13$ frames.
- **Guaranteed $d_{\min} \ge 3$:** Parity-check matrix $H = [A \mid I_r]$ uses pairwise linearly independent nonzero columns from $\mathrm{PG}(r-1, 3)$ (first nonzero entry normalized to `1`), sorted by **descending Hamming weight** so every parity row mixes multiple data trits (never all-zero). No two columns are scalar multiples, so $d_{\min} \ge 3$ (corrects 1 symbol error, detects 2-error collisions). Systematic parity trits are $p = (-A d) \bmod 3$.
- **Golden-ratio stride + coset balancing:**
  - LED index $i$ maps to `val = ((i + 1) * stride) % 3^k` (remapping `0 -> 3^k - 1`), where `stride = round(3^k * 0.381966011)` adjusted until $\gcd(\text{stride}, 3) = 1$.
  - A deterministic coset mask `arange(n_frames) % 3` is added mod 3 to `[digits | parity]`. Adding a constant coset preserves exact linear $d_{\min} \ge 3$.
  - **Why:** Maintains $\sim 33/33/33\%$ R/G/B illumination per frame and per contiguous strip segment (prevents auto-exposure pumping on unlocked tablets/webcams) and ensures physically adjacent LEDs shine different primary colors in most frames (separating overlapping PSFs).
- **Vectorized soft-correlation decoder (`decode_traces`):**
  - `corr_matrix` has shape `(n_leds, n_frames * 3)` with `+1.0` on the target channel and `-0.5` on the two off channels, scaled by `1 / n_frames`. A pure color match scores `+1.0`; balanced gray/white scores `0.0`.
  - Evaluates $P$ active pixel traces `(P, n_frames, 3)` in `32768`-pixel chunks via BLAS matmul (`flat @ corr_matrix.T`) and `np.argpartition(..., -2)` for top-2 scores.
  - A pixel accepts `best_idx` (else `-1`) only when **all three** gates pass:
    - Hard-decision Hamming distance: `h_dist <= max_hamming` (default `1`, scanner uses `1`)
    - Soft correlation: `best_score >= min_score` (default `0.45`, scanner uses `0.42`)
    - Margin (`best - second_best`): `margin >= min_margin` (default `0.12`, scanner uses `0.10`)

---

## 2. Decode-First, Localize-Afterward Scanner (`scanner.py`, `calibration.py`)

Sources: [`host/src/ledmap/mapping/scanner.py`](../host/src/ledmap/mapping/scanner.py), [`host/src/ledmap/mapping/calibration.py`](../host/src/ledmap/mapping/calibration.py)

### Capture & Preamble (`run_scan_round`)
- **Steady gate (`wait_for_steady_cameras`):** Before the dark baseline, every mode lights the target LEDs green at `brightness // 2` as a fixed reference and compares consecutive frames from each enabled camera `0.3 s` apart with phase correlation (`camera_shift_fraction`, frames downscaled to `320 px` wide). After each frame it also re-polls `/info` and measures the tilt of each phone's `gravity_cam` reading against the previous one (`tilt_change_deg`), because phones lock a short exposure for LEDs and night frames are black. The scan starts only after two checks in a row in which every camera shifts `<= STEADY_MAX_SHIFT_FRAC` (`0.003` of image width; a resting phone measures `< 0.0005`) and tilts `<= STEADY_MAX_TILT_DEG` (`0.75°`; a resting phone reads up to `0.3°` of sensor noise). Cameras with no gravity reading (Mac cameras) use the image check only. A frame-size change counts as moving, and featureless frame pairs (correlation response `< 0.1`) count as steady. While waiting it emits `starting` progress messages naming the moving cameras, and after `STEADY_TIMEOUT_SEC` (`20 s`) it fails the scan with a "still moving" error.
- **Ternary ECC modes (`ternary_ecc`, `delta_ternary`):** When `active_global_ids` is omitted, encodes only `online` & `selected` controllers (`led_count > 0`) so offline/unselected LEDs never waste codebook space. Captures `4 + n_frames` total — 1 dark blackout baseline (double-sent 40 ms apart, `settle_sec + 0.08s`), 3 full-strip calibration frames (R, G, B at `brightness`), then `n_frames` codebook frames, followed by blackout. When `settle_sec >= 0.08s`, each lit frame is sent twice (`first_wait = min(0.055, settle_sec * 0.35)`) within the existing settle budget for Wi-Fi UDP drop immunity. Stacks decode in parallel via `asyncio.to_thread(decode_camera_stack, ...)`.
- **Opt-in diffused/dense-strip recovery (`detect_unexplained_diffused_pixels`, `diffused_recovery=False` by default):** Enabled via the Scan drawer checkbox (`StudioSettings.diffused_recovery`) when scanning milky silicone neon tubes or dense COB strips. After Pass 1, compares bright saturated RGB-switching preamble cores (`r_diff, g_diff, b_diff >= 115` and per-channel dominance `>= 50` so ambient wall/tent/foliage bounce never false-triggers) against `22 px` circles around decoded centroids; when any camera has `>= 250` unexplained lit pixels and `unexplained / total_lit >= 0.35`, `run_scan_round` reuses the preamble and runs 3 spatially strided ternary passes (`stride = 6`, `led_index % 6 in (0, 2, 4)`, `0.8x` brightness). Also, `/api/scan/start` calls `fleet.lock_all_for_leds()` automatically before every scan so reconnected phones never clip LEDs to white under auto-exposure.
- **Sequential fallback (`sequential`):** Lights one white LED per frame and extracts up to 3 connected-component centroids per LED.
- **One-time ChArUco calibration (`calibration.py`):** `7x5` `DICT_5X5_100` board (`40 mm` square / `30 mm` marker), requires `>= 3` frames with `>= 6` corners each, emits `CameraIntrinsics(..., source="charuco_calibrated")` with 5-element OpenCV distortion vector. Uncalibrated cameras default to `fx = fy = 0.85 * width`, `source="estimated_fov"`.

### Decode-First Pipeline (`decode_camera_stack`)
1. **Camera-wide 3×3 crosstalk calibration (`estimate_color_matrix`):**
   - Subtracts dark baseline from R/G/B preamble frames in RGB order.
   - Selects unsaturated bright pixels (`22 <= peak <= 242`, fallback `>= 15`), taking the L1-normalized median chromaticity per primary as columns of $M$ (`RGB_measured = M @ RGB_true`). Guards near-singular scenes (`|det(M)| < 0.05` $\to I_3$) and inverts to $M^{-1}$.
2. **Temporal chromatic-swing mask:**
   - Estimates `noise_sigma` via MAD (`1.4826 * median(|sub - median(sub)|)`) on a `1/16` strided subsample (`[::4, ::4]`) of `median_peak` — fast even on 4K frames.
   - `thresh = max(min_activity=16.0, 5.5 * max(noise_sigma, 1.5))`.
   - Active pixels must satisfy **all three**:
     - `median_peak >= thresh`
     - `chroma_max = max_t(max_ch - min_ch) >= max(14.0, 0.65 * thresh)`
     - `ch_swing = sum_c(max_t - min_t) >= max(35.0, 1.8 * thresh)`
   - **Why:** Static ambient lamps, lit walls, and broadband AE brightness drift lack per-channel R/G/B temporal switching and are discarded before decoding.
   - Safety cap: if `> 120,000` pixels pass on a noisy unlocked 4K frame, keeps the top `120,000` by `ch_swing` (`np.argpartition`).
3. **Color unmixing, L1 normalization, and vectorized decode:**
   - Applies `cal_traces = clip(traces @ M_inv.T, 0, None)` and normalizes each pixel/frame by its RGB channel sum (`cal_traces / max(sum, 1e-3)`), making decoding invariant to exposure drift and AE pumping.
   - Runs one vectorized `codebook.decode_traces(..., max_hamming=1, min_score=0.42, min_margin=0.10)` pass over all active pixels and populates `id_map`.
4. **Bounded NNLS multi-PSF unmixing (`refine_overlapping_cluster_nnls`):**
   - Runs 8-connected components on `binary_valid` (all decoded pixels).
   - For clusters with `bw <= 28`, `bh <= 28`, and `2 <= len(unique_ids) <= 6` (capped at **25 clusters/view** to keep runtime `< 0.5 s`), crops a 2px-padded `M_inv`-calibrated ROI and solves per-pixel `scipy.optimize.nnls(A, y_vec)` against the `(3*T, K)` binary codeword design matrix `A` (skipping pixels with `max(y_vec) < 8.0`).
   - Computes un-merged sub-pixel centroids per LED over `amap >= 0.3 * peak` (when `peak >= 10.0`) and stores them in `nnls_overrides[(cc_id, cid)]`.
5. **$O(P \log P)$ sorted-slice grouping & multi-hypothesis retention:**
   - Sorts valid pixels once by decoded ID (`np.argsort(v_ids, kind="mergesort")`) and slices via `np.flatnonzero(np.diff(s_ids))` — avoids scanning full 4K images per LED.
   - Clusters each LED's pixels with local 8-connected components when the bounding box is $\le 256 \times 256$, or `16 px` grid cells (`cell_y * 100000 + cell_x`) when widely separated (e.g., direct LED + distant reflection).
   - Scores each blob by `mean_sc * (1 + 0.5 * mean_mrg) * compact_bonus * (1 - 0.15 * min_ham)` with `compact_bonus = 1 / (1 + 0.15 * max(0, psf_sigma - 2.5))`, applying `nnls_overrides` when present.
   - Retains the top `max_candidates_per_led = 3` `Candidate2D` hypotheses per LED so reflections survive for downstream 3D epipolar + Strip Viterbi DP rejection.

---

## 3. Multi-Round 3D Graph Solver (`reconstruct.py` & Auto-Level)

Sources: [`host/src/ledmap/mapping/reconstruct.py`](../host/src/ledmap/mapping/reconstruct.py) (`solve_multi_round_3d`), [`host/src/ledmap/api/server.py`](../host/src/ledmap/api/server.py) (`POST /api/map/auto-level`)

### Pipeline Stages (per Co-Visibility Component)

1. **Co-visibility connected components (`_find_connected_components`) & Temporary Movable Bridges:**
   - Controllers flagged `bridge_only = True` (`bridge_controller_ids`) have their detections automatically remapped to per-round virtual IDs (`virtual_base + round_idx * 1_000_000 + gid`) before component partitioning and solving. Within each scan round, bridge LEDs act as full tie-points across all cameras in that round (participating in PnP, triangulation, Viterbi DP, and Sparse BA); across different rounds they never collide when the bridge box is physically moved to a new doorway. At output assembly, virtual bridge LEDs are stripped from `Map3DResult.leds`, `total_leds`, coverage stats, and 3D FX (reported separately as `bridge_led_count`), and excluded from component centroid/floor bounds.
   - Builds an undirected view graph across all enabled rounds; connects two views into the same dense room cluster when they share `>= 10` detected LEDs **and** either Jaccard overlap `|A ∩ B| / |A ∪ B| >= 0.18` **or** the asymmetric-FOV same-room rule passes (`shared >= 50`, `Jaccard >= 0.10`, and `overlap_coeff = |A ∩ B| / min(|A|, |B|) >= 0.40`, allowing narrower portrait cameras like iPhone Web Cam to cluster with wider-angle views of the same scene without letting thin doorway/window peeks fuse separate rooms). Falls back to `min_shared=8` / `5` without Jaccard only if all clusters are singletons. Stage 4.5 `Sim(3)` merges separate rooms afterward with strict PnP (`<= 5.0 px`, `>= 8` inliers), scale-consistency (`<= 1.4x`), and post-BA rollback guards (`<= 2.2x` error, `>= 85%` surviving points).
2. **Seed pair ranking & fallback:**
   - Scores every pair sharing `>= 6` LEDs: `len(shared) * diff_cam * (1.0 + 1.5 * (cal_i + cal_j))`, where `diff_cam = 1.0` for distinct `camera_id` else `0.15`, and `cal = 1.0` for `source != "estimated_fov"` else `0.0`.
   - Tries the **top 12** ranked pairs in order until `_solve_best_seed_pose` yields `>= 8` triangulated inliers. Fallback prevents zero-baseline stationary repeats from stalling initialization.
3. **Dual-model initialization (`_solve_best_seed_pose`, `_evaluate_seed_pose`):**
   - Evaluates **both** Model A (Essential Matrix: `findEssentialMat` RANSAC `prob=0.9995`, threshold `4.5 / max(mean_f, 200)` $\to$ `decomposeEssentialMat`) and Model B (Homography: `findHomography` RANSAC threshold `6.0 / max(mean_f, 200)` $\to$ `decomposeHomographyMat`).
   - **Why:** Planar/near-planar wall installations make $E$ degenerate and collapse into a cone; homography decomposition solves flat walls cleanly while $E$ handles full 3D volumes.
   - Scores every `(R, t)` candidate via DLT triangulation (`0.1 < z < 200`, parallax `>= 1.5°`, `max_reproj_px = 14.0`, `n_in >= 6`): `n_in * (1 + 0.5 * min(med_ang, 30) / 15) - 2 * med_err`.
   - Runs an immediate 2-view BA (`max_nfev=30`) so subsequent PnP views lock onto clean 3D structure.
4. **Incremental spanning-tree registration:**
   - Greedily picks the unregistered view with the most matches to `pts_3d` (`>= 4` required), solves `SOLVEPNP_SQPNP` RANSAC (`400` iters; `25.0 px` for `estimated_fov` vs `10.0 px` for calibrated cameras), requires `>= max(6, 12% of matches)` inliers (for `>= 12` matches) and median inlier error `<= 6.5 px` (`15.0 px` for `estimated_fov`), refines inliers with `SOLVEPNP_ITERATIVE`, adds **only PnP-verified inliers** to `obs_by_gid`, and rejects views whose solved `R.T @ gravity_cam` disagrees with the component's reference gravity by `> 25°` (preventing planar corner-bridge flips and teleported poses).
   - **Deferred PnP retry & multi-room fallback:** Views failing PnP or the gravity sanity gate are deferred (`failed_pnp`) rather than discarded and retried whenever another view registers and triangulates new bridge LEDs. Newly co-visible LEDs are triangulated only over the newly registered view's detections (`max_seed_views=8`), with intermediate `soft_l1` gravity-constrained BA throttled to significant growth (`>= max(12, 10% of pts_3d)`). Any views still unregistered after the loop ends (`>= 2` views) are split into connected sub-components (`min_shared=6`) and queued to solve as separate 3D zones rather than silently vanishing.
5. **Multi-hypothesis enumeration (`_enumerate_led_hypotheses`):**
   - **Robust span & distinct-camera seed preservation:** Uses percentile-trimmed `_robust_cam_span()` (`5%–95%` when `n > 4`) so an outlier camera cannot inflate `cam_span`. Ranks observing views by `(calibrated, hamming_dist == 0, same-round multi-camera partner, blob score)` and greedily selects up to `12` (`8` during incremental growth) seed views while preserving same-round distinct-`camera_id` partners and deduplicating stationary viewpoints below `min(0.05, eff_min_base)` (so a close-up 2-phone stereo round is never crowded out of seeds).
   - **Physical baseline & parallax gates:** Enforces scale-adaptive baseline `min(min_baseline, max(0.03, 0.04 * cam_span))` and `>= 5.0°` parallax for same-`camera_id` multi-round pairs, while permitting distinct physical cameras down to `distinct_cam_min_baseline` (default `0.03`, or `min(min_baseline_same, max(0.015, 1.5 * global_med_step))` in `solve_anchored_patch_3d`) with `>= 3.0°` parallax (`>= 5.0°` in `solve_anchored_patch_3d`), enforces cheirality `0.05 < z < 200.0`, collects consensus across all observing views (top 3 blobs each), and re-triangulates with linear multi-view DLT.
   - Ranks up to `8` hypotheses per LED by `4.0 * distinct_cams + 1.5 * len(chosen) + 0.1 * min(ang, 45) + 2.0 * mean(cand_scores) - 0.5 * mean_err`.
   - Uses a generous `max_reproj_px = 24.0` before global distortion BA so wide-angle edge LEDs enter before `(fx, k1)` calibration.
6. **Strip Viterbi DP reflection rejection (`_viterbi_select_strip_hypotheses`):**
   - Runs per `controller_id` (and per physical pin when `bus_bounds_by_ctrl` is provided), sorted by `led_index`. Accepts optional `frozen_anchors` so incremental patch solves pin untouched anchors as single-hypothesis strip nodes, guiding gap LEDs toward on-strip hypotheses rather than spurious multi-view ghosts.
   - Estimates `typical_step` as the 75th percentile of per-index step distances across unambiguous (`len(hyps) == 1`) adjacent pairs (fallback: top-1 hypotheses) and sets `max_step = max(2.8 * typical_step, 1e-3)`.
   - Minimizes unary cost `-quality` plus transition cost `min(excess * 3.0, 25.0)` where `excess = max(0, dist - max_step * min(gap, 8)) / max(typical_step, 1e-3)`. Zero penalty within physical strip reach (allows tight 3D bends/draping), capped steep penalty on reflection jumps, and `min(gap, 8)` allows clean breaks across large occlusions.
7. **Sparse TRF Bundle Adjustment (`_run_sparse_bundle_adjustment`):**
   - `scipy.optimize.least_squares(..., method="trf", loss="soft_l1"|"cauchy", f_scale=2.0, x_scale="jac")` with explicit `lil_matrix` `jac_sparsity` (initial global pass uses `soft_l1` to pull bridged rooms out of local twists; post-calibration polish uses `cauchy`).
   - Holds camera 0 fixed and adds a scale-anchor residual `10.0 * (||t1|| - cam1_t_norm)` at index `2 * n_obs`.
   - **Hardware IMU gravity prior:** When `>= 2` registered cameras carry Android `gravity_cam`, adds 3 residuals per camera (`28.0 * (R_i.T @ g_cam_i - g_world_ref)`) locking every bridged room/camera to true vertical.
   - **Joint `(fx, k1)` self-calibration:** Optimizes isotropic focal length (`fx = fy >= 200.0`) and radial distortion (`k1 in [-0.8, 0.8]`) for `estimated_fov` cameras **only when** `has_calibrated` is true (at least one calibrated camera anchors scale/focal length in the component).
8. **Post-BA camera re-localization, non-destructive re-triangulation, pruning, spike filtering, and 7-DOF `Sim(3)` multi-room merging:**
   - **4.0. Camera re-localization & eviction:** After global `soft_l1` BA (`max_nfev=70`), any registered camera with poor inlier ratio (`< 25%` on `>= 16` matches) or high median error (`> 5.0 px`) is re-localized via `SOLVEPNP_SQPNP` + gravity gate against the full refined `pts_3d`; cameras that still fail (`< 4` inliers or `< 10%` on `>= 20` matches) are evicted before final triangulation so bad poses never inflate `cam_span` or poison LED rays.
   - **4a. Non-destructive re-triangulation:** Re-enumerates hypotheses at tight `max_reproj_px = 12.0` + Strip Viterbi DP, while preserving any already-clean LED from `pts_3d` that still has `>= 2` valid registered observations (`<= 12.0 px`, `>= 3.0°` parallax), followed by `cauchy` BA (`max_nfev=60`).
   - **4b. Per-observation outlier pruning (`_prune_bad_observations`):** For LEDs with `> 2` views, drops any single view with reprojection error `> 6.0 px` if `>= 2` clean views remain **and** their triangulation angle stays `>= 5.0°`. Runs polish `cauchy` BA (`max_nfev=35`) if anything was pruned.
   - **4c. Bus-aware strip-jump spike & isolated 2-view singleton filter (`_filter_strip_jump_spikes`):** Partitions each controller by its physical WLED pin boundaries (`controller_bus_lengths`) so legitimate jumps across pins are preserved. Per bus (up to 2 passes), drops interior LEDs jumping `> med_step * max(3.5, gap * 2.0)` from **both** neighbors while `d_skip < 0.65 * (d_prev + d_next)`, and drops per-bus endpoint spikes jumping `> med_step * max(5.0, gap * 2.5)` when the adjacent interior step is normal (`views <= 3` or `> 10x`). On multi-round solves (`>= 6` registered views), also drops uncorroborated `views == 2` singletons on `>= 10`-LED buses with no same-bus measured neighbor within `|Δled_index| <= 8` and `max(6 * global_med_step, 0.04 * scene_span)` (preventing combinatorial 2-ray false-decode collisions from off-camera controllers). Final gate drops any point with `mean_reproj_px > 15.0`.
   - **4.5 / 4.55. Hierarchical 7-DOF `Sim(3)` multi-room merger, post-merge Stage 4b/4c cleanup, & duplicate mini-zone pruning:** Scans registered cameras in both rooms **plus** any unregistered project views observing `>= 8` LEDs in both rooms (`<= 6.5 px` calibrated / `<= 8.0 px` `estimated_fov`, `<= 25°` IMU gravity agreement, scale consistency `<= 1.45x`), aligns secondary rooms via exact 7-DOF `Sim(3)` + IMU-constrained Sparse BA (`max_nfev=65`, `loss="cauchy"`) with rollback guard (`<= 2.2x` error, `>= 85%` surviving points). Every merged component then re-runs `_prune_bad_observations` + `_filter_strip_jump_spikes` (Stage 4.55) so bridged views and cross-room LEDs receive the same outlier pruning and spike rejection as single-room solves. Finally, Stage 4.6 drops tiny redundant duplicate fragments (`<= 40` LEDs with `>= 50%` LED overlap already inside the primary zone) while preserving genuine separate unbridged rooms.
9. **Per-component gravity auto-leveling, ghost-camera eviction, leveled `rvec`/`tvec`, side-by-side unbridged zone layout, RANSAC vertical plane leveling, and strip interpolation:**
   - **Hardware gravity, ghost-camera eviction & multi-room layout (`reconstruct.py` steps 4.6–5):** Skips ghost cameras (`< 4` inliers or `> 25 px` median reproj when `>= 2` valid cameras remain) when emitting poses. Centers and flips OpenCV coords to Three.js `+Y` up (`flip_y = diag(1, -1, -1)`) **per solved component**, aligning each component independently to its own registered Android IMU `gravity_cam` vectors (`R_c.T @ (g_c / ||g_c||) -> [0, -1, 0]`) and transforming `cam.position`, `look_dir`, `up_dir`, `rvec`, and `tvec` identically so historical solved poses project consistently in the leveled world frame. Unbridged secondary components (`cid != primary_cid`) are floor-aligned and spaced neatly along `+X` (`gap = 0.8 * scale_meters_per_unit`) so separate rooms never stack on top of Zone 0 before a bridge round merges them; empty 0-LED singleton summaries are pruned when solved components exist.
   - **RANSAC vertical plane auto-level (`POST /api/map/auto-level` in `server.py`):** Re-solves canonical `[0, 0, 0]`, requires `>= 10` measured component-0 LEDs, runs 250-iteration RANSAC (`dist_thresh = 0.04 * span`, mostly-vertical constraint `|n_y| <= 0.5`), fits SVD plane normal oriented `+Z`, solves exact `[pitch_deg, yaw_deg, 0.0]` so `Ry(yaw) @ Rx(pitch) @ normal == [0, 0, 1]`, and re-solves.
   - **Strip reach check & tagged interpolation (`_fill_strip_gaps`, step 6 of both solvers):** Runs per physical pin (`controller_bus_lengths`) on the final map in `solve_multi_round_3d` and in `solve_anchored_patch_3d`, where it also re-checks the frozen LEDs. A pin's step is the median per-LED distance between measured LEDs `<= 4` positions apart. A pin proves its own step when it has `>= 8` such steps, they cover `>= 80%` of its neighbouring measured pairs, and `p75 <= 2 * p25`. The scene step is the median over all proven pins. An unproven pin uses `min(own step, scene step)`: it may claim a denser pitch, never a wider one, because a pin of false decodes has a wrong, large median and its few close pairs can agree by luck. Two measured LEDs `gap <= max_interp_gap` (default `8`) positions apart in the same `component_id` link when their distance is `<= 1.5 * step * gap` (wire cannot stretch). Linked LEDs form runs. On pins of `>= 10` LEDs, a measured LED with `views_count <= 2` in a run of fewer than `3` LEDs is a false decode and becomes `source="unmapped"`. Gaps `1 < gap <= max_interp_gap` are filled linearly only between kept LEDs within `1.5 * step * gap`, tagged `source="interpolated"`, `confidence=0.35`, and `uncertainty = seg_len * min(t, 1 - t) * 0.5`. When no pin in the scene is proven, nothing is dropped and each pin uses its own median. Unresolved LEDs are `source="unmapped"` (tallied under `single_view_count` when `views_count == 1`).
10. **Incremental Anchored Patch Solver & Non-Destructive Per-LED Epochs (`solve_anchored_patch_3d`, `valid_from_round`):**
    - `ProjectData.valid_from_round` maps `global_id -> min_1based_round_idx`; both `solve_multi_round_3d` and `solve_anchored_patch_3d` ignore detections of `gid` in older rounds (`round_idx < valid_from_round[gid]`) while keeping all untouched LEDs in those rounds active as world tie-points.
    - When running `patch_update` or `delta_ternary` on an existing solved map (`>= 20` measured LEDs), `solve_anchored_patch_3d` freezes untouched primary-component measured LEDs in the existing leveled frame, localizes new patch views via two-stage quality-first RANSAC PnP (`psf_sigma > 0.55` and `hamming_dist == 0` subsets first with `2000` iterations, then re-evaluating all matches before `SOLVEPNP_ITERATIVE` polish) + IMU gravity gate, enforces `min_baseline_same` vs `min_baseline_diff` across anchored pairs, identifies unmapped/new LEDs and physically moved LEDs via chronological, cheirality-checked (`z_old > 0.05`), exact-codeword (`hamming_dist == 0`) move detection (`> 25 px` calibrated / `> 40 px` `estimated_fov` strictly after `agree_max_r`, `>= 2` views, `>= 5°` parallax), preserves anchor inliers in rounds `< mov_min_round[gid]`, restricts moved-LED triangulation to rounds `>= mov_min_round[gid]`, runs two-pass stereo-pair polish (`18 px` seed into `max_nfev=45` Cauchy mini-BA followed by strict `12 px` re-enumeration, bus-aware Anchor-Guided Strip Viterbi DP, and `max_nfev=30` mini-BA polish) + outlier pruning + Stage 4c cleanup, confirms genuine physical moves (`<= 5 px` reproj, `>= 5°` parallax, displacement `>= max(4 * global_med_step, 0.08 * scale)`), records exact `mov_min_round` in `valid_from_round_updates`, computes real per-camera `median_reproj_px` while pruning legacy ghost cameras (`inlier_count < 4`, `median_reproj_px > 25 px`, or norm `> max(50, 20 * scene_span)`), and splices updates into `map_3d` with zero drift to untouched lights. If `< 2` views anchor with real stereo baseline, callers fall back seamlessly to full `solve_multi_round_3d`.

---

## 4. Hard-Won Pitfalls & Verification

| Pitfall | Failure Mode | Required Invariant |
| --- | --- | --- |
| **Android `LENS_DISTORTION` bug** | Camera2 JPEGs are already ISP-undistorted and Camera2 distortion order differs from OpenCV `[k1, k2, p1, p2, k3]`; applying it warps rays and wrecks PnP/BA. | `_dist_from_intrinsics` loads `intr.dist` **only** when `source == "charuco_calibrated"`; returns zeros otherwise. |
| **Stationary-camera self-triangulation** | Fixed desk webcams across 10+ rounds form zero-baseline pairs that triangulate floating clumps and starve moved phones out of seed views. | Keep all 4 defenses: `0.15x` same-`camera_id` seed penalty + top-12 fallback; `>= 0.20` distinct-position seed deduplication; `min_baseline >= 0.25` & `min_parallax_deg >= 5.0°`; post-BA pruning `max_b >= 0.25` check. |
| **Planar wall cone collapse** | Essential-matrix-only initialization is degenerate on flat walls (e.g., wall LED trees), collapsing the map into a cone. | Always evaluate both Essential Matrix and Homography decomposition in `_solve_best_seed_pose`. |
| **Unanchored `(fx, k1)` drift** | Optimizing webcam focal length in BA with zero calibrated cameras lets scale and focal length drift together. | Gate `(fx, k1)` BA parameters on `has_calibrated` (`source != "estimated_fov"`). |
| **Intermediate BA slowdown** | Running BA on every registered phone camera makes 10+ round house/forest solves painfully slow. | Trigger intermediate BA during incremental registration **only** for `estimated_fov` cameras. |
| **Unlocked AE / ambient flood** | Dropping temporal chromatic-swing thresholds or per-frame L1 normalization lets static lamps and AE drift flood `decode_traces`. | Keep all three mask gates (`median_peak`, `chroma_max`, `ch_swing`), the `120,000`-pixel cap, and per-frame L1 normalization. |

### Verification Commands

Run from `host/` (uses `uv` virtualenv and `pyproject.toml` pytest config):

```bash
# Targeted optical codebook, Decode-First NNLS, multi-round stitching, Viterbi DP & Sparse BA tests
cd host && uv run pytest tests/test_codebook_and_decode.py tests/test_reconstruct_multiround.py

# Full host test suite
cd host && uv run pytest
```
