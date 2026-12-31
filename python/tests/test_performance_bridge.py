"""End-to-end tests for SynthV 2 (.svp) & OpenUtau (.ustx) Performance-Curve Bridge."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from lipsync_2d.cli import main as cli_main
from lipsync_2d.performance import (
    LIVE2D_PARAM_BOUNDS,
    PerformanceConfig,
    export_performance_aviutl2_object,
    export_performance_blender_py,
    export_performance_motion3_json,
    load_score_performance,
    parse_svp_performance,
    parse_ustx_performance,
)
from lipsync_2d.scores import SVP_BLICKS_PER_QUARTER

REPO_ROOT = Path(__file__).resolve().parents[2]
AOZORA_USTX = Path(
    "/Users/yjeon/Brain/.worktrees/external/siirtolapuutarha--uta-sync/uta-sync/web/public/demo/demo_vocaloid_ja.ustx"
)


def _validate_motion3_strict(raw_json: str) -> dict:
    """Strict Live2D/CubismSpecs motion3.json.md validator (segments, points, restricted-X, bounds)."""
    data = json.loads(raw_json)
    assert data["Version"] == 3
    meta = data["Meta"]
    curves = data["Curves"]
    assert meta["Duration"] > 0.0
    assert meta["Fps"] > 0.0
    assert meta["AreBeziersRestricted"] is True
    assert meta["CurveCount"] == len(curves)

    total_segs = 0
    total_pts = 0
    for c in curves:
        assert c["Target"] in ("Model", "Parameter", "PartOpacity")
        pid = c["Id"]
        lo, hi = LIVE2D_PARAM_BOUNDS.get(pid, (0.0, 1.0))
        segs = c["Segments"]
        assert len(segs) >= 2
        prev_t = float(segs[0])
        v0 = float(segs[1])
        assert lo - 1e-4 <= v0 <= hi + 1e-4, f"{pid} initial value {v0} out of [{lo}, {hi}]"
        total_pts += 1
        i = 2
        while i < len(segs):
            stype = segs[i]
            assert stype in (0, 1, 2, 3), f"Invalid Cubism segment type {stype}"
            total_segs += 1
            if stype == 1:
                assert i + 6 < len(segs)
                c1t, c1v, c2t, c2v, t1, v1 = [float(segs[i + k]) for k in range(1, 7)]
                assert t1 > prev_t - 1e-6, f"{pid} non-monotonic time {prev_t} -> {t1}"
                dt = t1 - prev_t
                assert abs(c1t - (prev_t + dt / 3.0)) <= 0.001, f"{pid} restricted-X P1.t mismatch"
                assert abs(c2t - (prev_t + 2.0 * dt / 3.0)) <= 0.001, f"{pid} restricted-X P2.t mismatch"
                for val in (c1v, c2v, v1):
                    assert lo - 1e-4 <= val <= hi + 1e-4, f"{pid} bezier value {val} out of [{lo}, {hi}]"
                prev_t = t1
                total_pts += 3
                i += 7
            else:
                assert i + 2 < len(segs)
                t1, v1 = float(segs[i + 1]), float(segs[i + 2])
                assert t1 > prev_t - 1e-6
                assert lo - 1e-4 <= v1 <= hi + 1e-4, f"{pid} linear value {v1} out of [{lo}, {hi}]"
                prev_t = t1
                total_pts += 1
                i += 3

    assert meta["TotalSegmentCount"] == total_segs
    assert meta["TotalPointCount"] == total_pts
    if "UserData" in data:
        ud = data["UserData"]
        assert meta["UserDataCount"] == len(ud)
        assert meta["TotalUserDataSize"] == sum(len(u["Value"].encode("utf-8")) for u in ud)
    return data


def _validate_aviutl2_object_strict(text: str) -> list[dict]:
    """Validate AviUtl2 UTF-8 .object INI structure, 0-based layers, non-overlapping frames, and exact keys."""
    assert not text.startswith("\ufeff"), "UTF-8 BOM must not be emitted"
    text.encode("utf-8")
    sections: dict[str, dict[str, str]] = {}
    cur: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1]
            assert cur not in sections, f"Duplicate section [{cur}]"
            sections[cur] = {}
        else:
            assert cur is not None and "=" in line
            k, v = line.split("=", 1)
            sections[cur][k] = v

    obj_ids = sorted(int(s) for s in sections if s.isdigit())
    assert obj_ids == list(range(len(obj_ids))) and len(obj_ids) >= 3
    per_layer_frames: dict[int, list[tuple[int, int]]] = {}
    parsed: list[dict] = []
    for oid in obj_ids:
        head = sections[str(oid)]
        layer = int(head["layer"])
        assert layer >= 0
        f0_s, f1_s = head["frame"].split(",")
        f0, f1 = int(f0_s), int(f1_s)
        assert 0 <= f0 < f1
        per_layer_frames.setdefault(layer, []).append((f0, f1))

        s0 = sections[f"{oid}.0"]
        s1 = sections[f"{oid}.1"]
        assert s0["effect.name"] == "テキスト"
        assert "テキスト" in s0 and "サイズ" in s0
        assert s1["effect.name"] == "標準描画"
        for req_k in ("X", "Y", "Z", "拡大率", "透明度", "回転"):
            assert req_k in s1, f"Missing AviUtl2 key {req_k}"
            assert math.isfinite(float(s1[req_k]))
        parsed.append({"id": oid, "layer": layer, "frame": (f0, f1), "text": s0["テキスト"], "draw": s1})

    for layer, spans in per_layer_frames.items():
        spans_sorted = sorted(spans)
        for (_, prev_end), (cur_start, _) in zip(spans_sorted, spans_sorted[1:]):
            assert cur_start > prev_end, f"Overlapping objects on AviUtl2 layer {layer}: {prev_end} vs {cur_start}"
    return parsed


def build_synthv2_fixture_json() -> str:
    """Schema-verified Synthesizer V Studio 2 Pro .svp fixture with mouthOpening + vibrato + library group."""
    q = int(SVP_BLICKS_PER_QUARTER)
    # 6 Hz +-80 cent vibrato across beats 4..8 (at 120 BPM = 2.0s..4.0s)
    vbr_pts: list[float] = []
    for step in range(41):
        t_s = 2.0 + step * 0.05
        b = int(round(t_s * 2.0 * q))
        vbr_pts.extend([b, round(80.0 * math.sin(2.0 * math.pi * 6.0 * (t_s - 2.0)), 2)])

    svp = {
        "version": 200,
        "time": {
            "meter": [{"index": 0, "numerator": 4, "denominator": 4}],
            "tempo": [
                {"position": 0, "bpm": 120.0},
                {"position": 10 * q, "bpm": 144.0},
            ],
        },
        "library": [
            {
                "name": "ChorusBelt",
                "uuid": "grp-chorus-01",
                "parameters": {
                    "mouthOpening": {"mode": "cubic", "points": [0, 0.85, 2 * q, 0.96, 4 * q, 0.90]},
                    "loudness": {"mode": "cubic", "points": [0, 6.0, 2 * q, 9.5, 4 * q, 4.0]},
                    "tension": {"mode": "cubic", "points": [0, 0.9, 2 * q, 1.4, 4 * q, 0.8]},
                    "breathiness": {"mode": "linear", "points": [0, 0.1, 4 * q, 0.2]},
                },
                "notes": [
                    {"onset": 0, "duration": 2 * q, "lyrics": "あ", "phonemes": "a", "pitch": 74},
                    {"onset": 2 * q, "duration": 2 * q, "lyrics": "お", "phonemes": "o", "pitch": 76},
                ],
            }
        ],
        "tracks": [
            {
                "name": "Lead SynthV2",
                "mainRef": {"blickOffset": 0, "pitchOffset": 0},
                "mainGroup": {
                    "name": "main",
                    "uuid": "grp-main",
                    "parameters": {
                        # Pinched mouthOpening (0.12) on beat 1..3 vs normal (0.50) -> wide chorus (0.96)
                        "mouthOpening": {
                            "mode": "cubic",
                            "points": [q, 0.12, 3 * q, 0.14, 4 * q, 0.50, 8 * q, 0.55],
                        },
                        "loudness": {
                            "mode": "cubic",
                            "points": [q, -7.0, 3 * q, -6.0, 4 * q, 0.0, 8 * q, 2.0],
                        },
                        "tension": {"mode": "linear", "points": [q, -0.6, 4 * q, 0.1, 8 * q, 0.3]},
                        "breathiness": {"mode": "linear", "points": [q, 1.2, 3 * q, 1.0, 4 * q, 0.0]},
                        "pitchDelta": {"mode": "cubic", "points": vbr_pts},
                        "voicing": {"mode": "linear", "points": [0, 1.0, 8 * q, 1.0]},
                    },
                    "notes": [
                        {"onset": q, "duration": 2 * q, "lyrics": "あ", "phonemes": "a", "pitch": 62},
                        {
                            "onset": 4 * q,
                            "duration": 4 * q,
                            "lyrics": "あ",
                            "phonemes": "a",
                            "pitch": 67,
                            "attributes": {"tF0VbrStart": 0.2, "dF0Vbr": 0.5, "fF0Vbr": 6.0},
                        },
                    ],
                },
                "groups": [
                    {"groupID": "grp-chorus-01", "blickOffset": 10 * q, "pitchOffset": 0},
                ],
            }
        ],
    }
    return json.dumps(svp, ensure_ascii=False)


def test_synthv2_mouth_opening_curves_library_and_exports() -> None:
    perf = parse_svp_performance(build_synthv2_fixture_json(), source_name="synthv2_test.svp")
    assert perf.authored.has_mouth_opening
    assert perf.authored.has_loudness
    assert perf.authored.has_tension
    assert perf.authored.has_breathiness
    assert perf.authored.has_pitch_delta
    assert len(perf.phrases) == 3

    # Compare identical 'a' vowel: soft pinched phrase (0.6-1.4s, mouthOpening=0.12, MIDI 62)
    # vs high wide belt chorus (5.1-5.8s, mouthOpening=0.95, loudness=+8dB, MIDI 74)
    m_pinched_full = (perf.times >= 0.45) & (perf.times <= 1.55)
    m_pinched = (perf.times >= 0.7) & (perf.times <= 1.3)
    m_belt = (perf.times >= 5.1) & (perf.times <= 5.75)
    assert float(np.mean(perf.mouth_open[m_belt])) - float(np.mean(perf.mouth_open[m_pinched])) >= 0.25
    # Verify zero note-edge horn overshoot when mouthOpening is pinched
    assert float(np.max(perf.mouth_open[m_pinched_full])) <= float(np.mean(perf.mouth_open[m_pinched])) + 0.05
    # Verify consecutive blinks strictly respect blink_min_interval_s (no rapid double-blinks)
    closed_idx = np.where(perf.eye_open < 0.15)[0]
    if closed_idx.size:
        blink_starts = [float(perf.times[closed_idx[0]])]
        for prev_i, cur_i in zip(closed_idx, closed_idx[1:]):
            if cur_i - prev_i > 5:
                blink_starts.append(float(perf.times[cur_i]))
        for b0, b1 in zip(blink_starts, blink_starts[1:]):
            assert b1 - b0 >= 2.0, f"Rapid double blink detected: {b0:.2f}s -> {b1:.2f}s"
    assert float(np.mean(perf.head_pitch_deg[m_belt])) > float(np.mean(perf.head_pitch_deg[m_pinched])) + 5.0
    assert float(np.mean(perf.brow_y[m_belt])) > float(np.mean(perf.brow_y[m_pinched])) + 0.35
    # Breathiness lifts ParamBreath on the airy soft phrase vs rest baseline
    assert float(np.max(perf.breath)) > 0.55

    # Strict Live2D CubismSpecs validation (both Bezier and Linear)
    m3_bez = _validate_motion3_strict(export_performance_motion3_json(perf, fps=30.0, use_bezier=True))
    curve_ids = {c["Id"] for c in m3_bez["Curves"]}
    assert {"LipSync", "ParamMouthOpenY", "ParamMouthForm", "ParamBreath", "ParamAngleY", "ParamAngleZ", "ParamBodyAngleZ", "ParamBrowLY", "ParamBrowRY", "ParamEyeLOpen", "ParamEyeROpen"} <= curve_ids
    _validate_motion3_strict(export_performance_motion3_json(perf, fps=30.0, use_bezier=False))

    # Strict AviUtl2 UTF-8 .object validation
    avi_txt = export_performance_aviutl2_object(perf, fps=30.0)
    objs = _validate_aviutl2_object_strict(avi_txt)
    assert {o["layer"] for o in objs} == {0, 1, 2}

    # Blender script syntax check
    bpy_src = export_performance_blender_py(perf, fps=24.0, apply_transform=True)
    compile(bpy_src, "perf_blender.py", "exec")


def test_anti_vibrato_damping_prevents_caffeinated_jitter() -> None:
    """Sustained 6 Hz +-80 cent pitchDelta vibrato + 6 Hz +-4 dB tremolo must not shake head or brows."""
    q = int(SVP_BLICKS_PER_QUARTER)
    pit_pts: list[float] = []
    loud_pts: list[float] = []
    for k in range(201):  # 0.00..4.00 s at 50 Hz
        t_s = k * 0.02
        b = int(round(t_s * 2.0 * q))
        pit_pts.extend([b, round(80.0 * math.sin(2.0 * math.pi * 6.0 * t_s), 3)])
        loud_pts.extend([b, round(4.0 * math.sin(2.0 * math.pi * 6.0 * t_s), 3)])
    svp = {
        "version": 200,
        "time": {"tempo": [{"position": 0, "bpm": 120.0}]},
        "tracks": [
            {
                "name": "VibratoTest",
                "mainGroup": {
                    "parameters": {
                        "pitchDelta": {"mode": "cubic", "points": pit_pts},
                        "loudness": {"mode": "cubic", "points": loud_pts},
                    },
                    "notes": [
                        {"onset": 0, "duration": 8 * q, "lyrics": "あ", "phonemes": "a", "pitch": 69},
                    ],
                },
            }
        ],
    }
    perf = parse_svp_performance(json.dumps(svp))
    steady = (perf.times >= 1.2) & (perf.times <= 2.8)
    head_p2p = float(np.max(perf.head_pitch_deg[steady]) - np.min(perf.head_pitch_deg[steady]))
    brow_p2p = float(np.max(perf.brow_y[steady]) - np.min(perf.brow_y[steady]))
    assert head_p2p < 0.40, f"Head vibrated {head_p2p:.3f} deg under 6 Hz vibrato!"
    assert brow_p2p < 0.03, f"Brow vibrated {brow_p2p:.4f} under 6 Hz vibrato!"


def test_ustx_part_relative_curves_and_vibrato() -> None:
    """OpenUtau .ustx curves use part-relative ticks xs shifted by voice_part.position."""
    ustx = """\
name: curve_test
resolution: 480
tempos:
- position: 0
  bpm: 120
tracks:
- track_name: Lead
voice_parts:
- name: Part1
  track_no: 0
  position: 960
  notes:
  - position: 0
    duration: 960
    tone: 64
    lyric: さ
    pitch:
      data:
      - {x: -40, y: -30, shape: io}
      - {x: 40, y: 0, shape: io}
    vibrato: {length: 65, period: 165, depth: 60, in: 15, out: 15}
  - position: 1440
    duration: 960
    tone: 74
    lyric: ら
  curves:
  - abbr: dyn
    xs: [0, 960, 1440, 2400]
    ys: [-120, -100, 90, 80]
  - abbr: brec
    xs:
    - 0
    - 960
    - 1440
    ys:
    - 80
    - 70
    - 10
  - abbr: tenc
    xs: [0, 1440, 2400]
    ys: [-50, 85, 80]
"""
    perf = parse_ustx_performance(ustx)
    assert perf.authored.has_loudness
    assert perf.authored.has_breathiness
    assert perf.authored.has_tension
    assert perf.authored.has_pitch_delta
    # Part starts at tick 960 = 1.0 s at 120 BPM; note 1 is [1.0, 2.0 s], note 2 is [2.5, 3.5 s]
    m1 = (perf.times >= 1.1) & (perf.times <= 1.9)
    m2 = (perf.times >= 2.6) & (perf.times <= 3.4)
    assert float(np.mean(perf.authored.loudness_db[m1])) < -8.0
    assert float(np.mean(perf.authored.loudness_db[m2])) > 6.0
    assert float(np.mean(perf.authored.breathiness[m1])) > 0.65
    assert float(np.mean(perf.brow_y[m2])) > float(np.mean(perf.brow_y[m1])) + 0.35
    assert float(np.mean(perf.head_pitch_deg[m2])) > float(np.mean(perf.head_pitch_deg[m1])) + 4.0
    # Pre-phrase inhale rises just before 1.0 s
    assert float(np.max(perf.breath[(perf.times >= 0.70) & (perf.times <= 1.02)])) > 0.50


def test_real_aozora_chorus_and_repo_samples_end_to_end(tmp_path: Path) -> None:
    samples = [
        REPO_ROOT / "web/public/samples/sakura_demo.ustx",
        REPO_ROOT / "web/public/samples/anime_hook_en.ustx",
    ]
    if AOZORA_USTX.exists():
        samples.append(AOZORA_USTX)

    for sample in samples:
        perf = load_score_performance(sample)
        assert perf.duration > 3.0
        assert len(perf.phrases) >= 1
        # Verify blinks occur cleanly and stay inside [0, 1]
        assert float(np.min(perf.eye_open)) <= 0.15
        assert float(np.max(perf.eye_open)) >= 0.95

        m3_path = tmp_path / f"{sample.stem}.motion3.json"
        bpy_path = tmp_path / f"{sample.stem}_perf.py"
        avi_path = tmp_path / f"{sample.stem}.object"
        assert cli_main(["perf", str(sample), "-f", "motion3", "-o", str(m3_path), "--fps", "30"]) == 0
        assert cli_main(["perf", str(sample), "-f", "blender", "-o", str(bpy_path), "--fps", "24", "--apply-transform"]) == 0
        assert cli_main(["perf", str(sample), "-f", "aviutl2", "-o", str(avi_path), "--fps", "30"]) == 0

        _validate_motion3_strict(m3_path.read_text(encoding="utf-8"))
        _validate_aviutl2_object_strict(avi_path.read_text(encoding="utf-8"))
        compile(bpy_path.read_text(encoding="utf-8"), str(bpy_path), "exec")
