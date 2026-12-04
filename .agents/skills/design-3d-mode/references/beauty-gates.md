# Visual Beauty Gates, Critic Prompt & Diagnostic Playbook

Companion reference to [`SKILL.md`](../SKILL.md) for Phase 3. Numeric thresholds live **solely** in `KPI_GATES` inside [`scripts/render_effect_preview.py`](../../../../scripts/render_effect_preview.py); inspect live values via `"$PY" -c "import sys; sys.path.insert(0, 'scripts'); import render_effect_preview as r; print(r.KPI_GATES)"`.

---

## 1. Seven Quantitative Gates & Preset Policy (`KPI_GATES`)

| Gate Key | What It Enforces | Applicability / Exemption Policy |
|---|---|---|
| `render_ms` | Median and p99 shader compute latency across 200 GC-paused warmup+timed frames preserve real-time DDP headroom. | Always mandatory (non-exemptable). |
| `chiaroscuro` | Balances dark negative space, midtone volumetric body, and bright focal rim crests for viewer-distance legibility. | Aesthetic gate: exemptable only via `--exempt-gates chiaroscuro` for intentional high-key washes or minimalist wireframes. |
| `chroma_and_mud` | Requires saturated lit pigments (`mean_chroma`) and rejects desaturated midtone mud (`mud_pct`). | Aesthetic gate: exemptable only via `--exempt-gates chroma_and_mud` for intentional monochrome or pastel designs. |
| `seam_ratio` | Bounds color-step magnitude across hardware controller boundaries relative to intra-controller spacing. | Auto `[n/a]` pass when `seam_applicable == false` (single-controller or zero close inter-controller pairs); mandatory otherwise. |
| `temporal_fluidity` | Bounds 99th-percentile per-frame RGB slew scaled dynamically to `--target-fps` (`temporal_gate_255` in `metrics.json`). | Always mandatory (non-exemptable). |
| `art_space_density` | Caps average brightness and whiteout clipping on locally over-dense clusters or tagged art zones. | Auto `[n/a]` pass when `dense_applicable == false`; mandatory otherwise. |
| `timelessness` | Confirms finite, jitter-free continuity across multi-horizon timestamps and distinct spatial morphology across epochs. | Always mandatory (non-exemptable). |

- **Dither chatter telemetry (`low_dither_pct`):** Percentage of LEDs in the low-bit dither band; assert `< KPI_GATES["low_dither_pct_lt"]` in Phase 4 unit tests so shadow anchors stay rock-solid.

---

## 2. Parameterized Zsh/Bash-Safe Preview & Verification Template

Lock array variables once in Phase 1 inside `"$WORKTREE"` and reuse `"${CAM_ARGS[@]}"`, `TARGET_FPS`, and `"${BASELINES[@]}"` across Phases 2–3 (arrays prevent macOS `zsh` word-splitting bugs):

```bash
MAIN_CHECKOUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
cd "$MAIN_CHECKOUT/.worktrees/<slug>" || exit 1
PY="$MAIN_CHECKOUT/host/.venv/bin/python"

SCENE_JSON="<path_or_unwrapped_scratch_project_json>"
EFFECT_SPEC="custom:<slug>"                  # or explicit .py path when scene-local with scratch SCENE_JSON
CAM_ARGS=(--auto-cameras --street-dir "<vx,vy,vz>")   # omit only for calibrated static tree-evening preset
TARGET_FPS="<effective_fps_or_38.0>"
BASELINES=(<verified_baseline_a> <verified_baseline_b>) # fallback: (builtin:plasma_3d builtin:helix_vortex)

# During Phase 2/3 iterations: MODE_FLAGS=(--check-gates)
# For final verification:     MODE_FLAGS=(--compare "${BASELINES[@]}" --anonymize-compare --strict-gates --mp4 20)
#   (append `--exempt-gates chiaroscuro` / `chroma_and_mud` ONLY for documented artistic presets)
OUT_DIR="<scratch>/final"
MODE_FLAGS=(--compare "${BASELINES[@]}" --anonymize-compare --strict-gates --mp4 20)

"$PY" scripts/render_effect_preview.py \
  --project "$SCENE_JSON" \
  --effect "$EFFECT_SPEC" \
  "${CAM_ARGS[@]}" \
  --target-fps "$TARGET_FPS" \
  "${MODE_FLAGS[@]}" \
  --out-dir "$OUT_DIR"

# Verify final MP4 stream metadata and full decoded playback integrity
ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames,width,height -of default=nw=1 "$OUT_DIR/street_preview.mp4"
ffmpeg -v error -i "$OUT_DIR/street_preview.mp4" -f null -
```

### Copy-Pasteable Zsh Preflight Smoke Test

Run this inside any worktree before editing if you want to verify array expansion, `cv2`/`scipy`, and strict gates end-to-end:

```zsh
MAIN_CHECKOUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY="$MAIN_CHECKOUT/host/.venv/bin/python"
CAM_ARGS=(--auto-cameras --street-dir "0,0,-1")
"$PY" scripts/render_effect_preview.py \
  --project "$MAIN_CHECKOUT/projects/tree-evening/project.json" \
  --effect custom:nebula_aeterna \
  "${CAM_ARGS[@]}" --compare builtin:plasma_3d --anonymize-compare --strict-gates \
  --out-dir "<scratch>/design-3d-mode-smoke"
```

---

## 3. Blind Art-Director Critic Prompt & Fallback Checklist

Dispatch a read-only `research` subagent with **zero shader code access** after generating an `--anonymize-compare` suite:

```text
You are an uncompromising Spatial Lighting & Art Director evaluating a 3D LED installation at night.

Inspect ONLY these rendered PNGs and metrics.json (do NOT read any source code):
- <out_dir>/compare.png
- <out_dir>/multiview.png
- <out_dir>/evolution.png
- <out_dir>/motion.png
- <out_dir>/metrics.json

Evaluate cold and report:
1. Blind comparison (compare.png candidates A, B, C...): Which candidate wins on spatial legibility,
   silhouette contrast, color harmony, and depth without knowing which label is new?
2. Flaws across all 8 evolution frames, 5 camera views, and rapid motion strips (flat fill washes,
   muddy pigment mixes, dead/ugly color frames, controller seams, dense-cluster whiteout, or jerky motion).
3. Gate gaps against metrics.json (respecting applicable and exempt flags).
4. Top 4 concrete artistic or structural fixes to elevate the piece to 10/10.
```

### Self-Audit Fallback & Final Acceptance Criteria

Before advancing to Phase 4, inspect ALL 4 final PNGs directly via `read_file` and confirm every acceptance criterion:
- [ ] **Primary-viewer silhouette:** Unlit structural voids remain cleanly dark so active forms read clearly from far away (`multiview.png` top banner).
- [ ] **All 5 camera angles coherent:** No dead back-side, collapsed top-down projection, or awkward boundary clipping (`multiview.png` 2x2 grid).
- [ ] **Every evolution epoch distinct:** No two evolution panels look nearly identical, washed out, or brownish-gray (`evolution.png`).
- [ ] **Liquid frame-to-frame motion:** Short intervals advance noticeably without teleporting or strobing (`motion.png` + decoded `street_preview.mp4`).
- [ ] **Clear win over baselines & zero unresolved critic blockers:** New shader clearly outperforms anonymized baseline panels in contrast, depth, and polish (`compare.png`).

---

## 4. Venue-Neutral Failure-Diagnosis Playbook

- **Washed-out elevated zones or low dark void share:** Check vertical bias terms (`-k * y01`) that fill upper structures uniformly, or wide glow kernels flooding the volume. Carve full-span 3D negative-space rifts and tighten focal radii.
- **Muddy midtone transitions:** Complementary ambient layers and bright accent layers were added linearly. Switch to alpha occlusion (`base * (1 - alpha) + rim`), exclusive blend weights between hue families, and subtle midtone vibrance before final tone mapping.
- **Dim highlights on red/violet/blue epochs:** Rec.709 luminance weights green heavily, making saturated ruby/indigo crests score low in luma. Inject warm coral/gold or crisp mint/cyan specular ridge highlights along peak gradient crests.
- **Visible controller seams (`seam_ratio` fail when `seam_applicable == true`):** Uncorrelated per-controller/per-index phases or sharp double-warped boundaries straddling hardware borders. Drive shared spatial ribbons from smooth world-space 3D fields and soften ridge transitions.
- **Dark-shadow dither chatter (`low_dither_pct` high):** Residual micro-values lingering inside dark background zones. Zero inactive RGB channels before blending and apply a smooth C1 dark floor gate before output quantization.
- **Slow compute (`render_ms` fail):** Replace `(N, K, 3)` broadcasting with squared-norm GEMM (`p_sq + s_sq - 2 * (p @ s.T)`), fuse repeated density queries into one stacked `(2*N, 3)` GEMM, slice sparse sparkles via `np.flatnonzero`, and profile hot spots with `cProfile`.
