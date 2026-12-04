"""Unit, integration, hygiene, and E2E tests for the design-3d-mode skill and preview harness."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_effect_preview as preview  # noqa: E402

SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "design-3d-mode"
SKILL_MD = SKILL_DIR / "SKILL.md"
BEAUTY_REF_MD = SKILL_DIR / "references" / "beauty-gates.md"
PREVIEW_SCRIPT = SCRIPTS_DIR / "render_effect_preview.py"


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    """Extract simple scalar/folded YAML frontmatter fields without third-party YAML deps."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n", md_text, flags=re.DOTALL)
    assert match is not None, "SKILL.md missing YAML frontmatter block"
    fields: dict[str, str] = {}
    cur_key: str | None = None
    cur_lines: list[str] = []
    for line in match.group(1).splitlines():
        key_match = re.match(r"^([a-zA-Z0-9_-]+):\s*(.*)$", line)
        if key_match and not line.startswith(" "):
            if cur_key is not None:
                fields[cur_key] = " ".join(cur_lines).strip()
            cur_key = key_match.group(1)
            val = key_match.group(2).strip()
            cur_lines = [] if val in (">-", ">", "|", "|-") else [val]
        elif cur_key is not None:
            cur_lines.append(line.strip())
    if cur_key is not None:
        fields[cur_key] = " ".join(cur_lines).strip()
    return fields


def _valid_kpis(**overrides: object) -> dict[str, object]:
    """Construct a baseline passing KPI dict aligned with render_effect_preview.KPI_GATES."""
    void_lo, void_hi = preview.KPI_GATES["dark_void_pct_range"]
    mid_lo, mid_hi = preview.KPI_GATES["mid_nebula_pct_range"]
    rim_lo, rim_hi = preview.KPI_GATES["radiant_rim_pct_range"]
    kpis: dict[str, object] = {
        "target_fps": 38.0,
        "temporal_gate_255": float(preview.KPI_GATES["temporal_p99_255_le"]),
        "render_ms_median": float(preview.KPI_GATES["render_ms_median_lt"]) * 0.5,
        "render_ms_p99": float(preview.KPI_GATES["render_ms_p99_lt"]) * 0.5,
        "dark_void_pct": 0.5 * (void_lo + void_hi),
        "mid_nebula_pct": 0.5 * (mid_lo + mid_hi),
        "radiant_rim_pct": 0.5 * (rim_lo + rim_hi),
        "mean_chroma": float(preview.KPI_GATES["mean_chroma_ge"]) + 0.15,
        "mud_pct": float(preview.KPI_GATES["mud_pct_lt"]) * 0.25,
        "low_dither_pct": float(preview.KPI_GATES["low_dither_pct_lt"]) * 0.4,
        "seam_ratio": float(preview.KPI_GATES["seam_ratio_le"]) * 0.8,
        "seam_applicable": True,
        "temporal_p99_255": float(preview.KPI_GATES["temporal_p99_255_le"]) * 0.6,
        "art_space_mean_luma": float(preview.KPI_GATES["art_space_mean_luma_le"]) * 0.5,
        "art_space_clip_pct": float(preview.KPI_GATES["art_space_clip_pct_lt"]) * 0.2,
        "dense_applicable": True,
        "timeless_ok": True,
        "cross_epoch_cosine_sim": float(preview.KPI_GATES["cross_epoch_cosine_sim_lt"]) * 0.7,
    }
    kpis.update(overrides)
    return kpis


def test_skill_frontmatter_references_and_zsh_safety() -> None:
    """Skill files must satisfy frontmatter, cross-reference, KPI coverage, and zsh-array contracts."""
    assert SKILL_MD.is_file()
    assert BEAUTY_REF_MD.is_file()

    skill_text = SKILL_MD.read_text(encoding="utf-8")
    ref_text = BEAUTY_REF_MD.read_text(encoding="utf-8")
    fm = _parse_frontmatter(skill_text)

    assert fm["name"] == "design-3d-mode"
    assert fm.get("version")
    desc_low = fm["description"].lower()
    assert "mode" in desc_low and "shader" in desc_low
    assert "do not use for" in desc_low
    assert "references/beauty-gates.md" in skill_text

    # Every gate produced by evaluate_gates() plus dither telemetry must be documented
    sample_checks = preview.evaluate_gates(_valid_kpis())["checks"]
    for gate_name in sample_checks:
        assert gate_name in ref_text, f"Gate {gate_name!r} missing from references/beauty-gates.md"
    assert "low_dither_pct" in ref_text

    # Ensure preview runner templates use zsh/bash-safe array expansions instead of scalar word-splitting
    for arr_name in ("CAM_ARGS", "BASELINES", "MODE_FLAGS"):
        assert f'"${{{arr_name}[@]}}"' in ref_text
        assert re.search(rf"(?<![\"{{])\${arr_name}\b", ref_text) is None, (
            f"Unquoted scalar ${arr_name} found in references/beauty-gates.md"
        )


def test_no_personal_hosts_usernames_or_lan_ips() -> None:
    """Tracked skill, preview script, and tests must contain zero personal infrastructure identifiers."""
    banned_tokens = (
        "".join(["s", "b", "1"]),
        "".join(["shuttle", "bay"]),
        "".join(["alvin", "ycheung"]),
    )
    private_ip_re = re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    )
    for path in (SKILL_MD, BEAUTY_REF_MD, PREVIEW_SCRIPT, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for tok in banned_tokens:
            assert tok not in low, f"Personal identifier {tok!r} found in {path}"
        assert private_ip_re.search(text) is None, f"Private LAN IP found in {path}"


def test_build_auto_cameras_orientations_and_degenerates() -> None:
    """Auto-camera framing must handle empty, planar, rotated, and custom street_dir clouds."""
    rng = np.random.default_rng(7)
    cloud = rng.uniform(-1.5, 1.5, size=(120, 3)).astype(np.float32)

    cams_default = preview.build_auto_cameras(cloud)
    cams_x = preview.build_auto_cameras(cloud, street_dir=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    expected_keys = {"street_hero", "oblique_left", "oblique_right", "courtyard", "top_down"}
    assert set(cams_default.keys()) == expected_keys
    assert set(cams_x.keys()) == expected_keys

    for cam in list(cams_default.values()) + list(cams_x.values()):
        assert np.all(np.isfinite(cam["pos"]))
        assert np.all(np.isfinite(cam["target"]))
        assert cam["fov_deg"] > 0.0

    # Custom +X viewer must place street_hero positively along +X relative to target
    assert cams_x["street_hero"]["pos"][0] > cams_x["street_hero"]["target"][0]
    assert cams_default["street_hero"]["pos"][2] < cams_default["street_hero"]["target"][2]

    # Empty and zero-span clouds must not raise or return NaNs
    cams_empty = preview.build_auto_cameras(np.zeros((0, 3), dtype=np.float32))
    assert set(cams_empty.keys()) == expected_keys
    cams_point = preview.build_auto_cameras(np.ones((5, 3), dtype=np.float32) * 2.0)
    for cam in cams_point.values():
        assert np.all(np.isfinite(cam["pos"]))


@pytest.mark.parametrize(
    ("bad_overrides", "expected_failed_gate"),
    [
        ({"render_ms_median": 99.0}, "render_ms"),
        ({"dark_void_pct": 85.0}, "chiaroscuro"),
        ({"mud_pct": 12.0}, "chroma_and_mud"),
        ({"seam_ratio": 2.4, "seam_applicable": True}, "seam_ratio"),
        ({"temporal_p99_255": 40.0, "temporal_gate_255": 11.8}, "temporal_fluidity"),
        ({"art_space_clip_pct": 18.0, "dense_applicable": True}, "art_space_density"),
        ({"timeless_ok": False}, "timelessness"),
    ],
)
def test_evaluate_gates_individual_failures_applicability_and_exemptions(
    bad_overrides: dict[str, object],
    expected_failed_gate: str,
) -> None:
    """Each KPI gate must catch regressions independently, auto-skip [n/a], and lock engineering exemptions."""
    passing = preview.evaluate_gates(_valid_kpis())
    assert passing["all_passed"] is True
    assert passing["passed_count"] == 7

    failing = preview.evaluate_gates(_valid_kpis(**bad_overrides))
    assert failing["all_passed"] is False
    assert failing["checks"][expected_failed_gate]["passed"] is False

    # Single-controller / non-dense venues mark optional topology gates inapplicable and passing
    single_ctrl = preview.evaluate_gates(
        _valid_kpis(seam_applicable=False, seam_ratio=9.9, dense_applicable=False, art_space_mean_luma=1.0)
    )
    assert single_ctrl["all_passed"] is True
    assert single_ctrl["checks"]["seam_ratio"]["applicable"] is False
    assert single_ctrl["checks"]["art_space_density"]["applicable"] is False

    # Aesthetic gates may be exempted individually while engineering gates remain enforced
    aesthetic_only = preview.evaluate_gates(
        _valid_kpis(dark_void_pct=85.0, mud_pct=15.0),
        exempt_gates=["chiaroscuro", "chroma_and_mud"],
    )
    assert aesthetic_only["all_passed"] is True
    assert aesthetic_only["checks"]["chiaroscuro"]["exempt"] is True
    assert aesthetic_only["checks"]["chroma_and_mud"]["exempt"] is True

    aesthetic_plus_eng_fail = preview.evaluate_gates(
        _valid_kpis(dark_void_pct=85.0, render_ms_median=99.0),
        exempt_gates=["chiaroscuro"],
    )
    assert aesthetic_plus_eng_fail["all_passed"] is False
    assert aesthetic_plus_eng_fail["checks"]["render_ms"]["passed"] is False

    with pytest.raises(ValueError, match="Only aesthetic gates"):
        preview.evaluate_gates(_valid_kpis(), exempt_gates=["render_ms"])


def test_load_scene_unwraps_api_envelope_sparse_table_and_empty_error(tmp_path: Path) -> None:
    """load_scene() must unwrap API snapshots, merge sparse led_table fields, and reject 0 LEDs."""
    payload = {
        "project": {
            "name": "sparse-hall",
            "controllers": [
                {"id": "ctrl-a", "name": "Wall Left", "led_count": 2},
                {"id": "ctrl-bridge", "name": "Bridge Only", "bridge_only": True, "led_count": 1},
            ],
            "led_table": [
                {"global_id": 10, "controller_id": "ctrl-a", "controller_name": "Wall Left", "led_index": 0},
                {"global_id": 42, "controller_id": "ctrl-a", "controller_name": "Wall Left", "led_index": 5},
                {"global_id": 99, "controller_id": "ctrl-bridge", "controller_name": "Bridge Only", "led_index": 0},
            ],
            "map_3d": {
                "leds": [
                    {"global_id": 42, "x": 0.4, "y": 0.2, "z": 0.0, "source": "interpolated"},
                    {"global_id": 10, "x": -0.4, "y": 0.0, "z": 0.0, "source": "measured"},
                    {"global_id": 99, "x": 0.0, "y": 0.0, "z": 0.0, "source": "measured"},
                    {"global_id": 77, "controller_id": "ctrl-a", "x": 2.0, "y": 0.0, "z": 0.0, "source": "unmapped"},
                ]
            },
        },
        "project_rev": 12,
    }
    snap = tmp_path / "api_snapshot.json"
    snap.write_text(json.dumps(payload), encoding="utf-8")

    scene = preview.load_scene(snap)
    assert scene["scene_name"] == "sparse-hall"
    assert list(scene["global_ids"]) == [10, 42]
    assert list(scene["led_indices"]) == [0, 5]
    assert scene["controller_names"] == ["Wall Left", "Wall Left"]
    assert scene["xyz"].shape == (2, 3)

    # Render bloom smoke check on the resolved cloud
    frame = preview.render_bloom_frame(
        scene["xyz"],
        np.array([[240.0, 40.0, 120.0], [20.0, 220.0, 255.0]], dtype=np.float32),
        preview.build_auto_cameras(scene["xyz"])["street_hero"],
        160,
        90,
    )
    assert frame.shape == (90, 160, 3)
    assert frame.dtype == np.uint8
    assert int(frame.max()) > 20

    # Empty map_3d must fail loudly with ValueError instead of crashing deep in KPI evaluation
    empty_snap = tmp_path / "empty.json"
    empty_snap.write_text(json.dumps({"name": "empty-venue", "controllers": [], "map_3d": {"leds": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="0 mapped"):
        preview.load_scene(empty_snap)


def _write_synthetic_venue_and_shaders(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create a multi-controller wrapped project snapshot plus passing and muddy scene-local shaders."""
    leds: list[dict[str, object]] = []
    led_table: list[dict[str, object]] = []
    gid = 100

    # Two neighboring controllers meeting seamlessly across the vault ridge (each with nearby intra+inter pairs)
    for idx in range(180):
        cid = "ctrl-east" if idx < 90 else "ctrl-west"
        cname = "Vault East" if idx < 90 else "Vault West"
        local_idx = idx if idx < 90 else idx - 90
        u = local_idx / 89.0
        row = local_idx % 3
        # Both halves overlap near x=0 (`[-0.25, +0.25]`) so inter-controller neighbors sit at comparable spacing
        x = float(-1.35 + 1.55 * u) if idx < 90 else float(-0.20 + 1.55 * u)
        y = float(0.65 - 0.35 * (x * x) + 0.04 * (row - 1))
        z = float(0.18 * np.sin(x * 2.2))
        led_table.append({"global_id": gid, "controller_id": cid, "controller_name": cname, "led_index": local_idx})
        leds.append({"global_id": gid, "x": x, "y": y, "z": z, "source": "measured"})
        gid += 3  # Deliberately sparse global IDs

    # Third compact dense cluster (> 2.5x median neighbor density) to activate art_space_density gate
    for idx in range(36):
        u = idx / 35.0
        led_table.append(
            {"global_id": gid, "controller_id": "ctrl-core", "controller_name": "Art Core", "led_index": idx}
        )
        leds.append(
            {
                "global_id": gid,
                "x": float(0.06 * np.cos(u * 4.0 * np.pi)),
                "y": float(-0.25 + 0.08 * u),
                "z": float(0.06 * np.sin(u * 4.0 * np.pi)),
                "source": "interpolated",
            }
        )
        gid += 2

    proj_file = base_dir / "project.json"
    proj_file.write_text(
        json.dumps(
            {
                "project": {
                    "name": "synth-vault",
                    "controllers": [
                        {"id": "ctrl-east", "name": "Vault East", "led_count": 90, "bus_lengths": [90]},
                        {"id": "ctrl-west", "name": "Vault West", "led_count": 90, "bus_lengths": [90]},
                        {"id": "ctrl-core", "name": "Art Core", "led_count": 36, "bus_lengths": [36]},
                    ],
                    "led_table": led_table,
                    "map_3d": {"leds": leds},
                }
            }
        ),
        encoding="utf-8",
    )

    effects_dir = base_dir / "effects"
    effects_dir.mkdir(parents=True, exist_ok=True)

    passing_shader = effects_dir / "synth_sculpture.py"
    passing_shader.write_text(
        '''
from __future__ import annotations
import math
import numpy as np

NAME = "Synth Sculpture"
DESCRIPTION = "Deterministic sculptural RGB wave fixture for skill E2E verification."
DEFAULTS = {"speed": 1.0, "palette_mode": 0.0}


def render(xyz: np.ndarray, t: float, params: dict, ctx=None) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32 if params.get("_float32") else np.uint8)
    pts = np.asarray(xyz, dtype=np.float32)
    tau = math.fmod(float(t) * max(0.05, float(params.get("speed", 1.0))), 2000.0 * math.pi)
    epoch = math.fmod(float(t) * 0.015, 2.0 * math.pi)
    wave = 0.5 + 0.5 * np.sin(pts[:, 0] * 1.9 + pts[:, 1] * 1.2 - tau * 0.55)
    carrier = np.sin(pts[:, 2] * 3.1 + pts[:, 0] * 0.8 + epoch * 2.0)

    # Smooth C1 ramp from dark void into midtone (~34% void, ~50% mid, ~16% rim) with zero step discontinuities
    amp = np.clip((wave - 0.24) / 0.16, 0.0, 1.0) * 0.56 + np.clip((wave - 0.72) / 0.14, 0.0, 1.0) * 0.42

    # Exclusive saturated two-hue field so complementary blends never desaturate midtones
    c1 = np.array([0.0, 235.0, 255.0], dtype=np.float32)
    c2 = np.array([255.0, 105.0, 15.0], dtype=np.float32)
    mix = np.clip((carrier + 0.10) * 5.0, 0.0, 1.0)[:, None]
    col = c1 * (1.0 - mix) + c2 * mix
    rgb = col * amp[:, None]

    # Specular golden-white crest highlights on peaks while capping tiny dense cluster cores
    crest = np.clip((wave - 0.84) / 0.16, 0.0, 1.0)[:, None]
    rgb = rgb * (1.0 - 0.15 * crest) + np.array([255.0, 220.0, 160.0], dtype=np.float32) * (0.28 * crest)
    r2 = np.sum(pts * pts, axis=1)
    core_att = np.clip(r2 / 0.05, 0.40, 1.0)[:, None]
    rgb *= core_att

    # Smooth C1 anti-chatter gate suppressing low-bit dither values below dark floor
    mx = np.max(rgb, axis=1, keepdims=True)
    gate = np.clip((mx - 6.0) / 8.0, 0.0, 1.0)
    out = np.clip(rgb * gate, 0.0, 255.0)
    if params.get("_float32"):
        return out.astype(np.float32)
    return np.rint(out).astype(np.uint8)
'''.lstrip(),
        encoding="utf-8",
    )

    muddy_shader = effects_dir / "muddy_wash.py"
    muddy_shader.write_text(
        '''
from __future__ import annotations
import numpy as np

NAME = "Muddy Wash"
DESCRIPTION = "Low-contrast grey wash used to test --strict-gates and --exempt-gates."
DEFAULTS = {"speed": 1.0}


def render(xyz: np.ndarray, t: float, params: dict, ctx=None) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32 if params.get("_float32") else np.uint8)
    pts = np.asarray(xyz, dtype=np.float32)
    tau = float(t) % (200.0 * np.pi)
    # Evolving dull slate-mauve ambient wash: fails chiaroscuro (void < 20%, rim == 0%) & chroma_and_mud,
    # while satisfying seam_ratio, render_ms, temporal_fluidity, art_space_density, and timelessness.
    wave = 0.5 + 0.5 * np.sin(pts[:, 0] * 1.45 + pts[:, 1] * 0.95 - tau * 0.35)
    amp = 0.08 + 0.44 * (wave.astype(np.float32) ** 1.6)
    e = 0.5 + 0.5 * np.sin(tau * 0.025 + pts[:, 2] * 1.2)
    tint = np.stack([0.86 + 0.12 * e, 0.92 - 0.10 * e, 0.80 + 0.14 * e], axis=1).astype(np.float32)
    out = np.clip(tint * (amp[:, None] * np.float32(255.0)), 0.0, 255.0)
    if params.get("_float32"):
        return out.astype(np.float32)
    return np.rint(out).astype(np.uint8)
'''.lstrip(),
        encoding="utf-8",
    )
    return proj_file, passing_shader, muddy_shader


def test_preview_cli_e2e_synthetic_strict_and_exempt_gates(tmp_path: Path) -> None:
    """E2E subprocess test of scripts/render_effect_preview.py on a synthetic multi-controller venue."""
    proj_file, passing_shader, muddy_shader = _write_synthetic_venue_and_shaders(tmp_path)

    # Verify load_effect resolves both explicit .py and scene:<name> from copied/tmp snapshots
    loaded_scene = preview.load_effect("scene:synth_sculpture", project_path=proj_file, scene_name="synth-vault")
    assert loaded_scene["id"] == "scene:synth_sculpture"

    out_pass = tmp_path / "out_pass"
    res_pass = subprocess.run(
        [
            sys.executable,
            str(PREVIEW_SCRIPT),
            "--project",
            str(proj_file),
            "--effect",
            "scene:synth_sculpture",
            "--compare",
            "builtin:plasma_3d",
            "--auto-cameras",
            "--street-dir",
            "1.0,0.0,0.0",
            "--target-fps",
            "45",
            "--anonymize-compare",
            "--strict-gates",
            "--out-dir",
            str(out_pass),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pass.returncode == 0, f"stderr={res_pass.stderr}\nstdout={res_pass.stdout}"
    for fname in ("multiview.png", "evolution.png", "motion.png", "compare.png", "metrics.json"):
        fpath = out_pass / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty output {fname}"

    metrics = json.loads((out_pass / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["target_fps"] == 45.0
    assert metrics["temporal_gate_255"] == round(14.0 * 38.0 / 45.0, 2)
    assert metrics["seam_applicable"] is True
    assert metrics["dense_applicable"] is True
    assert metrics["low_dither_pct"] < preview.KPI_GATES["low_dither_pct_lt"]
    assert metrics["gates"]["all_passed"] is True

    # Flat grey wash must fail --strict-gates with exit code 2
    out_fail = tmp_path / "out_fail"
    res_fail = subprocess.run(
        [
            sys.executable,
            str(PREVIEW_SCRIPT),
            "--project",
            str(proj_file),
            "--effect",
            str(muddy_shader),
            "--auto-cameras",
            "--strict-gates",
            "--out-dir",
            str(out_fail),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 2
    fail_metrics = json.loads((out_fail / "metrics.json").read_text(encoding="utf-8"))
    assert fail_metrics["gates"]["checks"]["chiaroscuro"]["passed"] is False
    assert fail_metrics["gates"]["checks"]["chroma_and_mud"]["passed"] is False

    # Exempting both aesthetic gates allows preset pass while keeping engineering gates enforced
    out_exempt = tmp_path / "out_exempt"
    res_exempt = subprocess.run(
        [
            sys.executable,
            str(PREVIEW_SCRIPT),
            "--project",
            str(proj_file),
            "--effect",
            str(muddy_shader),
            "--auto-cameras",
            "--strict-gates",
            "--exempt-gates",
            "chiaroscuro",
            "chroma_and_mud",
            "--out-dir",
            str(out_exempt),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_exempt.returncode == 0, f"stderr={res_exempt.stderr}\nstdout={res_exempt.stdout}"
    ex_metrics = json.loads((out_exempt / "metrics.json").read_text(encoding="utf-8"))
    assert ex_metrics["gates"]["all_passed"] is True
    assert ex_metrics["gates"]["exempt_gates"] == ["chiaroscuro", "chroma_and_mud"]
    assert ex_metrics["gates"]["checks"]["render_ms"]["passed"] is True
