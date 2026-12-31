"""Tests for Viterbi/hysteresis cue decoding and all 6 exporter formats."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np

from lipsync_2d.decode import MouthCue, compute_vocal_gate_closed, decode_cues
from lipsync_2d.exporters import (
    export_after_effects_jsx,
    export_blender_py,
    export_godot_tres,
    export_live2d_json,
    export_moho_dat,
    export_rhubarb_json,
    export_rhubarb_tsv,
    export_rhubarb_xml,
    export_spine_json,
    export_unity_anim,
)


def test_decode_cues_hysteresis_and_min_duration() -> None:
    # 20 frames (400 ms): silence [0..4], D [5..11] with 1-frame glitch C at 8, plosive A [12], E [13..15], silence [16..19]
    probs = np.full((20, 9), 0.01, dtype=np.float32)
    probs[0:5, 0] = 0.90  # X
    probs[5:12, 4] = 0.85  # D
    probs[8, 4] = 0.30
    probs[8, 3] = 0.60  # 1-frame spike -> merged out by min_duration_ms=40
    probs[12, 1] = 0.88  # 20 ms plosive A -> allowed via plosive_min_duration_ms=20
    probs[13:16, 5] = 0.86  # E
    probs[16:20, 0] = 0.90  # X

    cues = decode_cues(probs, switch_penalty=1.0, min_duration_ms=40.0, plosive_min_duration_ms=20.0)
    values = [c.value for c in cues]
    assert values == ["X", "D", "A", "E", "X"]
    assert cues[0].start == 0.0
    assert cues[-1].end == 0.4


def test_decode_cues_recovers_short_vowel_between_b_consonants() -> None:
    # 60 ms (3-frame) stressed C vowel (P(C)=0.55, P(B)=0.35) flanked by B consonants (P(B)=0.82)
    probs = np.full((18, 9), 0.01, dtype=np.float32)
    probs[0:3, 0] = 0.92
    probs[3:8, 2] = 0.82
    probs[8:11, 3] = 0.55
    probs[8:11, 2] = 0.35
    probs[11:15, 2] = 0.82
    probs[15:18, 0] = 0.92
    probs /= probs.sum(axis=-1, keepdims=True)

    cues = decode_cues(probs)
    assert [c.value for c in cues] == ["X", "B", "C", "B", "X"]

    # 1-frame (20 ms) C glitch inside B is still suppressed by min_duration_ms=40
    glitch = probs.copy()
    glitch[8:11] = probs[4]
    glitch[9, :] = 0.01
    glitch[9, 3] = 0.65
    glitch[9, 2] = 0.27
    glitch /= glitch.sum(axis=-1, keepdims=True)
    assert [c.value for c in decode_cues(glitch)] == ["X", "B", "X"]


def test_exporters_formats_validity() -> None:
    cues = [
        MouthCue(0.0, 0.1, "X"),
        MouthCue(0.1, 0.24, "D"),
        MouthCue(0.24, 0.4, "X"),
    ]
    v15_probs = np.full((20, 15), 1.0 / 15.0, dtype=np.float32)
    r9_probs = np.full((20, 9), 1.0 / 9.0, dtype=np.float32)
    curves = np.clip(np.linspace(0.0, 1.0, 60, dtype=np.float32).reshape(20, 3), 0.0, 1.0)

    # Rhubarb JSON
    j_str = export_rhubarb_json(cues, "sample.wav", 0.4)
    j_obj = json.loads(j_str)
    assert j_obj["metadata"]["soundFile"] == "sample.wav"
    assert j_obj["metadata"]["duration"] == 0.4
    assert len(j_obj["mouthCues"]) == 3
    assert j_obj["mouthCues"][1] == {"start": 0.1, "end": 0.24, "value": "D"}

    # Rhubarb TSV
    tsv_lines = export_rhubarb_tsv(cues).strip().splitlines()
    assert tsv_lines == ["0.00\tX", "0.10\tD", "0.24\tX"]

    # Rhubarb XML
    xml_str = export_rhubarb_xml(cues, "sample.wav", 0.4)
    root = ET.fromstring(xml_str)
    assert root.tag == "rhubarbResult"
    assert root.findtext("metadata/soundFile") == "sample.wav"
    xml_cues = root.findall("mouthCues/mouthCue")
    assert len(xml_cues) == 3
    assert xml_cues[1].attrib["start"] == "0.10"
    assert xml_cues[1].text == "D"

    # Live2D JSON (canonical schema matching lipsync-2d-web)
    l2d_obj = json.loads(export_live2d_json(v15_probs, r9_probs, curves))
    assert l2d_obj["version"] == 1
    assert l2d_obj["fps"] == 50.0
    assert l2d_obj["frameCount"] == 20
    assert len(l2d_obj["parameters"]["ParamMouthOpenY"]) == 20
    assert len(l2d_obj["parameters"]["ParamMouthForm"]) == 20
    assert len(l2d_obj["visemes"]) == 15

    # Godot 4 .tres
    tres = export_godot_tres(cues, mouth_curves=curves)
    assert '[gd_resource type="Animation" format=3]' in tres
    assert 'NodePath("Mouth:rhubarb_viseme")' in tres
    assert 'NodePath("Mouth:jaw_open")' in tres

    # Blender Python script
    bpy_src = export_blender_py(cues, viseme15_probs=v15_probs, mouth_curves=curves)
    compile(bpy_src, "blender_export.py", "exec")
    assert "import bpy" in bpy_src

    # Moho / OpenToonz .dat (Rhubarb + Preston Blair)
    dat = export_moho_dat(cues, fps=24.0)
    assert dat.splitlines()[0] == "MohoSwitch1"
    assert "1 X" in dat and "3 D" in dat
    dat_pb = export_moho_dat(cues, fps=24.0, use_preston_blair=True)
    assert "1 rest" in dat_pb and "3 AI" in dat_pb

    # After Effects ExtendScript .jsx (strict ES3)
    jsx = export_after_effects_jsx(cues, fps=24.0)
    assert "app.beginUndoGroup" in jsx and "KeyframeInterpolationType.HOLD" in jsx and "=>" not in jsx

    # Spine 2D 4.x JSON
    sp = json.loads(export_spine_json(cues))
    assert str(sp["skeleton"]["spine"]).startswith("4.")
    assert len(sp["animations"]["lipsync"]["slots"]["mouth"]["attachment"]) == 3

    # Unity .anim YAML (safely double-quoted scalars)
    anim = export_unity_anim(cues, mouth_curves=curves, fps=50.0)
    assert "%YAML 1.1" in anim and "inSlope: Infinity" in anim and 'attribute: "rhubarbViseme"' in anim
    assert 'attribute: "jawOpen"' in anim


def test_exporters_escape_hostile_names_and_reject_nonfinite_fps() -> None:
    import pytest
    import yaml

    cues = [MouthCue(0.0, 0.2, "A")]
    hostile = 'foo: [bar]\n  m_LoopTime: 1\t"quoted"'

    anim = export_unity_anim(cues, fps=24.0, clip_name=hostile, object_path=hostile)
    doc = yaml.safe_load(anim.split("--- !u!74 &7400000\n", 1)[1])
    clip = doc["AnimationClip"]
    assert clip["m_Name"] == hostile
    assert clip["m_FloatCurves"][0]["path"] == hostile
    assert clip["m_AnimationClipSettings"]["m_LoopTime"] == 0

    tres = export_godot_tres(cues, anim_name=hostile, node_path='Head/"Mouth"\nEvil')
    assert "\nEvil" not in tres
    assert 'resource_name = "foo: [bar]\\n  m_LoopTime: 1\\t\\"quoted\\""' in tres

    for bad_fps in (0.0, -24.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            export_moho_dat(cues, fps=bad_fps)
        with pytest.raises(ValueError):
            export_after_effects_jsx(cues, fps=bad_fps)
        with pytest.raises(ValueError):
            export_unity_anim(cues, fps=bad_fps)
        with pytest.raises(ValueError):
            export_blender_py(cues, fps=bad_fps)


def test_vocal_gate_hysteresis_blip_suppression_and_clean_speech_isolation() -> None:
    # 3-frame BGM blip (suppressed), then vocal onset ramp [0.35, 0.55] -> 0.85 with 2-frame dip (backtracked + bridged)
    pv = np.full(44, 0.05, dtype=np.float32)
    pv[2:5] = 0.82     # 3-frame blip < min_active_frames=7 -> suppressed
    pv[16] = 0.35      # onset ramp below exit_prob=0.75 -> recovered via confirmed-onset backtrack!
    pv[17] = 0.55
    pv[18:24] = 0.85
    pv[24:26] = 0.08   # 2-frame unvoiced consonant dip -> bridged by hangover=5
    pv[26:31] = 0.80

    closed = compute_vocal_gate_closed(pv)
    assert bool(np.all(closed[:14]))
    assert bool(np.all(~closed[14:31]))
    assert bool(closed[-1])

    # Confirm vocal_gate_closed masks non-vocal frames to X without altering active-region clean-speech decoding
    probs = np.full((44, 9), 0.01, dtype=np.float32)
    probs[:, 4] = 0.92
    probs /= probs.sum(axis=-1, keepdims=True)
    cues = decode_cues(probs, vocal_gate_closed=closed, denoise_strength=0.0)
    assert [c.value for c in cues] == ["X", "D", "X"]
    assert cues[1].start == 0.28


