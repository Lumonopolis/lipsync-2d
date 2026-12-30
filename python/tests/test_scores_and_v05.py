"""Behavioral tests for vocal-synth score parsers, Live2D .motion3.json, PSDToolKit .lab,
anime 5-vowel preset, OpenToonz/Tahoma2D drop-in CLI, and HF config.json export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lipsync_2d.cli import main
from lipsync_2d.decode import MouthCue
from lipsync_2d.export_onnx import export_offline_onnx, write_hf_model_config
from lipsync_2d.exporters import (
    cues_to_anime_vowels,
    export_after_effects_jsx,
    export_live2d_motion3_json,
    export_moho_dat,
    export_psdtoolkit_lab,
)
from lipsync_2d.model import LipSyncStudent
from lipsync_2d.scores import (
    is_score_file,
    load_score_file,
    parse_lab,
    parse_svp,
    parse_ust,
    parse_ustx,
    parse_vsqx,
)

SAMPLE_USTX = """\
name: MikuTest
resolution: 480
tempos:
  - position: 0
    bpm: 120
  - position: 960
    bpm: 180
tracks:
  - track_name: Lead Vocal
  - track_name: Harmony
voice_parts:
  - name: Chorus
    track_no: 0
    position: 480
    notes:
      - position: 0
        duration: 480
        tone: 64
        lyric: "ま"
      - position: 480
        duration: 480
        tone: 66
        lyric: "ー"
      - position: 960
        duration: 240
        tone: 67
        lyric: "a ふぁ"
      - position: 1200
        duration: 240
        tone: 67
        lyric: "R"
      - position: 1440
        duration: 480
        tone: 69
        lyric: "love"
        phoneme_overrides:
          - index: 0
            phoneme: "l"
          - index: 1
            phoneme: "aa"
          - index: 2
            phoneme: "v"
  - name: Harm
    track_no: 1
    position: 0
    notes:
      - position: 0
        duration: 480
        tone: 60
        lyric: "お"
"""

SAMPLE_SVP = json.dumps(
    {
        "version": 1,
        "time": {
            "tempo": [
                {"position": 0, "bpm": 120.0},
                {"position": 1411200000, "bpm": 240.0},
            ]
        },
        "library": [
            {
                "uuid": "grp-chorus",
                "notes": [
                    {"onset": 0, "duration": 705600000, "lyrics": "ふぉ", "phonemes": "f o", "pitch": 67},
                ],
            }
        ],
        "tracks": [
            {
                "name": "Kasane Teto",
                "mainRef": {"blickOffset": 0},
                "mainGroup": {
                    "notes": [
                        {"onset": 0, "duration": 705600000, "lyrics": "ぱ", "phonemes": "", "pitch": 62},
                        {"onset": 705600000, "duration": 705600000, "lyrics": "-", "phonemes": "", "pitch": 64},
                    ]
                },
                "groups": [{"groupID": "grp-chorus", "blickOffset": 1411200000}],
            }
        ],
    }
)

SAMPLE_UST = """\
[#SETTING]
Tempo=120.00
[#0000]
Length=480
Lyric=R
NoteNum=60
[#0001]
Length=480
Lyric=a ま
NoteNum=64
[#0002]
Length=480
Lyric=-
Tempo=240.00
NoteNum=64
[#0003]
Length=480
Lyric=ふ
NoteNum=67
"""

SAMPLE_VSQX = """\
<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<vsq4 xmlns="http://www.yamaha.co.jp/vocaloid/schema/vsq4/">
  <masterTrack>
    <resolution>480</resolution>
    <tempo><t>0</t><v>12000</v></tempo>
  </masterTrack>
  <vsTrack>
    <tNo>0</tNo>
    <name>Miku</name>
    <vsPart>
      <t>480</t>
      <note><t>0</t><dur>480</dur><n>64</n><y>み</y><p>m' i</p></note>
      <note><t>480</t><dur>480</dur><n>65</n><y>く</y><p>k M</p></note>
    </vsPart>
  </vsTrack>
</vsq4>
"""

SAMPLE_LAB = """\
0 2000000 pau
2000000 3000000 xx^pau-m+a=k/A:0
3000000 8000000 pau^m-a+k=u/A:0
8000000 10000000 m^a-f+u=pau/A:0
10000000 15000000 a^f-u+pau=xx/A:0
"""


def _validate_cubism_motion3_schema(doc: dict) -> None:
    """Strictly validate against Live2D/CubismSpecs FileFormats/motion3.json.md."""
    assert set(doc.keys()) <= {"Version", "Meta", "Curves", "UserData"}
    assert {"Version", "Meta", "Curves"} <= set(doc.keys())
    assert doc["Version"] == 3

    meta = doc["Meta"]
    allowed_meta = {
        "Duration",
        "Fps",
        "Loop",
        "AreBeziersRestricted",
        "FadeInTime",
        "FadeOutTime",
        "CurveCount",
        "TotalSegmentCount",
        "TotalPointCount",
        "UserDataCount",
        "TotalUserDataSize",
    }
    assert set(meta.keys()) <= allowed_meta
    assert {"Duration", "Fps", "CurveCount", "TotalSegmentCount", "TotalPointCount"} <= set(meta.keys())

    curves = doc["Curves"]
    assert len(curves) == meta["CurveCount"]
    total_segs = 0
    total_pts = 0
    for c in curves:
        assert set(c.keys()) <= {"Target", "Id", "FadeInTime", "FadeOutTime", "Segments"}
        assert c["Target"] in ("Model", "Parameter", "PartOpacity")
        segs = c["Segments"]
        assert len(segs) >= 2
        idx = 2
        total_pts += 1
        while idx < len(segs):
            seg_type = segs[idx]
            assert seg_type in (0, 1, 2, 3)
            total_segs += 1
            if seg_type == 1:
                idx += 7
                total_pts += 3
            else:
                idx += 3
                total_pts += 1
        assert idx == len(segs)
    assert total_segs == meta["TotalSegmentCount"]
    assert total_pts == meta["TotalPointCount"]

    if "UserData" in doc:
        ud = doc["UserData"]
        assert meta["UserDataCount"] == len(ud)
        byte_sz = sum(len(u["Value"].encode("utf-8")) for u in ud)
        assert meta["TotalUserDataSize"] == byte_sz
        for u in ud:
            assert set(u.keys()) == {"Time", "Value"}


def test_all_five_vocal_score_parsers_and_tempo_maps(tmp_path: Path) -> None:
    # 1. OpenUtau .ustx: tempo changes at tick 960 (120 -> 180 BPM), multi-track, VCV, ties, overrides
    tl_ustx = parse_ustx(SAMPLE_USTX, source_name="miku.ustx")
    assert tl_ustx.selected_track == 0
    assert len(tl_ustx.tracks) == 2
    # Part starts at tick 480 (0.5 s at 120 BPM). Leading silence [0.0, 0.5] -> X.
    assert tl_ustx.cues[0] == MouthCue(0.0, 0.5, "X")
    # Note 1 'ま' [0.5, 1.0]: brief bilabial A onset followed by sustained D ('a'), then tie 'ー' extends D to 1.3333 s!
    vals = [c.value for c in tl_ustx.cues]
    assert vals[:3] == ["X", "A", "D"]
    assert abs(tl_ustx.cues[2].end - (1.0 + 1.0 / 3.0)) < 0.005
    # 'a ふぁ' VCV -> f (G) + a (D), rest -> X, override 'l aa v' -> H, D, G
    assert "G" in vals and "H" in vals and vals[-1] == "G"
    assert tl_ustx.viseme15_probs.shape[1] == 15
    assert tl_ustx.mouth_curves.shape[1] == 3

    # Multi-track selection by name or index
    tl_harm = parse_ustx(SAMPLE_USTX, track="Harmony")
    assert tl_harm.selected_track == 1
    assert [c.value for c in tl_harm.cues] == ["E"]

    # 2. Synthesizer V .svp: blick conversion + library group + tempo map (120 -> 240 BPM)
    tl_svp = parse_svp(SAMPLE_SVP, source_name="teto.svp")
    # Beat 0-1 (0.0-0.5s): 'ぱ' (A + D); Beat 1-2 (0.5-1.0s): '-' extends D; Beat 2-3 at 240 BPM (1.0-1.25s): 'f o' (G + E)
    assert [c.value for c in tl_svp.cues] == ["A", "D", "G", "E"]
    assert abs(tl_svp.duration - 1.25) < 0.005

    # 3. UTAU .ust (including Shift-JIS cp932 decoding via load_score_file)
    ust_file = tmp_path / "song.ust"
    ust_file.write_bytes(SAMPLE_UST.encode("cp932"))
    assert is_score_file(ust_file)
    tl_ust = load_score_file(ust_file)
    assert [c.value for c in tl_ust.cues] == ["X", "A", "D", "G", "F"]
    # 0.5s rest + 0.5s 'ま' (120 BPM) + 0.25s tie (240 BPM) + 0.25s 'ふ' (240 BPM) = 1.5s
    assert abs(tl_ust.duration - 1.5) < 0.005

    # 4. VOCALOID .vsqx (XML namespaces + BPM*100 + X-SAMPA phnms)
    tl_vsqx = parse_vsqx(SAMPLE_VSQX, source_name="miku.vsqx")
    # Part starts at 0.5s; 'み' (m' i -> A, B), 'く' (k M -> B, F)
    assert [c.value for c in tl_vsqx.cues] == ["X", "A", "B", "F"]
    assert abs(tl_vsqx.duration - 1.5) < 0.005

    # 5. HTS / PSDToolKit .lab (100 ns + full-context center phoneme extraction)
    tl_lab = parse_lab(SAMPLE_LAB, source_name="take.lab")
    assert [c.value for c in tl_lab.cues] == ["X", "A", "D", "G", "F"]
    assert abs(tl_lab.duration - 1.5) < 0.005


def test_cubism_motion3_psdtoolkit_lab_and_anime_vowel_exporters() -> None:
    tl = parse_svp(SAMPLE_SVP)
    m3_str = export_live2d_motion3_json(tl.viseme15_probs, tl.mouth_curves, cues=tl.cues, fps=30.0)
    m3 = json.loads(m3_str)
    _validate_cubism_motion3_schema(m3)
    ids = {(c["Target"], c["Id"]) for c in m3["Curves"]}
    assert ids == {("Model", "LipSync"), ("Parameter", "ParamMouthOpenY"), ("Parameter", "ParamMouthForm")}
    assert abs(m3["Meta"]["Duration"] - tl.duration) < 0.03

    # PSDToolKit .lab (100 ns integer timestamps, pau + a/i/u/e/o)
    lab = export_psdtoolkit_lab(tl.cues)
    lab_lines = lab.strip().splitlines()
    assert lab_lines[0].endswith(" pau")
    assert any(line.endswith(" a") for line in lab_lines)
    assert any(line.endswith(" o") for line in lab_lines)
    for line in lab_lines:
        s0, s1, lbl = line.split()
        assert int(s1) > int(s0)
        assert lbl in {"pau", "a", "i", "u", "e", "o"}

    # Anime 5-vowel preset in Moho .dat and After Effects .jsx
    anime_cues = cues_to_anime_vowels(tl.cues)
    assert [c.value for c in anime_cues] == ["N", "a", "u", "o"]
    dat_anime = export_moho_dat(tl.cues, fps=24.0, mouth_set="anime")
    assert "1 N" in dat_anime and " a" in dat_anime and " o" in dat_anime

    # Optional 5-vowel Live2D ParamA..ParamO curves
    m3_v = json.loads(
        export_live2d_motion3_json(
            tl.viseme15_probs,
            tl.mouth_curves,
            cues=tl.cues,
            fps=30.0,
            include_vowel_params=True,
        )
    )
    _validate_cubism_motion3_schema(m3_v)
    v_ids = [c["Id"] for c in m3_v["Curves"]]
    assert v_ids == [
        "LipSync",
        "ParamMouthOpenY",
        "ParamMouthForm",
        "ParamA",
        "ParamI",
        "ParamU",
        "ParamE",
        "ParamO",
    ]

    # Direct 15-class Oculus -> 6-class anime vowel decoder (avoids Rhubarb B consonant collapse)
    from lipsync_2d.decode import decode_anime_cues
    from lipsync_2d.visemes import viseme15_probs_to_anime6

    p6 = viseme15_probs_to_anime6(tl.viseme15_probs)
    assert p6.shape == (tl.viseme15_probs.shape[0], 6)
    direct_anime = decode_anime_cues(tl.viseme15_probs, total_duration=tl.duration)
    assert any(c.value == "a" for c in direct_anime) and any(c.value == "o" for c in direct_anime)
    direct_kana = decode_anime_cues(tl.viseme15_probs, kana=True, total_duration=tl.duration)
    assert any(c.value == "あ" for c in direct_kana) and any(c.value == "お" for c in direct_kana)
    jsx_anime = export_after_effects_jsx(tl.cues, fps=24.0, mouth_set="anime")
    assert "6-frame anime mouth" in jsx_anime and '"a"' in jsx_anime and "=>" not in jsx_anime


def test_opentoonz_dropin_cli_and_score_cli_without_model(tmp_path: Path, capsys) -> None:
    # Score CLI works with ZERO model download / --model flag
    ustx_path = tmp_path / "vocal.ustx"
    ustx_path.write_text(SAMPLE_USTX, encoding="utf-8")
    out_m3 = tmp_path / "vocal.motion3.json"
    out_lab = tmp_path / "vocal.lab"
    out_dat = tmp_path / "vocal.dat"
    assert main([str(ustx_path), "-f", "motion3", "-o", str(out_m3), "--fps", "30"]) == 0
    assert main([str(ustx_path), "-f", "lab", "-o", str(out_lab)]) == 0
    assert main([str(ustx_path), "-f", "dat", "--mouth-set", "anime", "-o", str(out_dat)]) == 0
    _validate_cubism_motion3_schema(json.loads(out_m3.read_text(encoding="utf-8")))
    assert "pau" in out_lab.read_text(encoding="utf-8")
    assert out_dat.read_text(encoding="utf-8").startswith("MohoSwitch1\n")

    # OpenToonz / Tahoma2D exact autolipsyncpopup.cpp invocation + stderr JSON progress parser check
    onnx_path = export_offline_onnx(LipSyncStudent().eval(), tmp_path / "student.onnx")
    wav_path = tmp_path / "line.wav"
    from scipy.io import wavfile

    t = np.linspace(0.0, 0.4, 6400, endpoint=False)
    wavfile.write(str(wav_path), 16000, (0.2 * np.sin(2 * np.pi * 300.0 * t) * 32767).astype(np.int16))
    dialog_path = tmp_path / "script.txt"
    dialog_path.write_text("hello", encoding="utf-8")
    ot_dat = tmp_path / "temp.dat"

    capsys.readouterr()
    rc = main(
        [
            "-o",
            str(ot_dat),
            "-f",
            "dat",
            "--datUsePrestonBlair",
            "-d",
            str(dialog_path),
            "--datFrameRate",
            "24",
            "--machineReadable",
            "--model",
            str(onnx_path),
            str(wav_path),
        ]
    )
    assert rc == 0
    assert ot_dat.read_text(encoding="utf-8").startswith("MohoSwitch1\n")
    stderr_lines = [ln.strip() for ln in capsys.readouterr().err.splitlines() if ln.strip()]
    assert len(stderr_lines) >= 3
    # Mirror OpenToonz autolipsyncpopup.cpp lines 887-904 parser verbatim:
    saw_progress = False
    saw_success = False
    for raw in stderr_lines:
        parsed_json = json.loads(raw)
        if parsed_json["type"] == "progress":
            saw_progress = True
        if parsed_json["type"] == "success":
            saw_success = True
        cleaned = raw.replace('"', "")
        tokens = [tok for tok in cleaned[2:-2].split(", ") if tok]
        first_kv = tokens[0].split(": ")
        assert first_kv[0] == "type"
        if first_kv[1] == "progress":
            val_kv = tokens[1].split(": ")
            assert 0.0 <= float(val_kv[1]) <= 1.0
    assert saw_progress and saw_success


def test_hf_config_json_generation(tmp_path: Path) -> None:
    cfg_path = write_hf_model_config(LipSyncStudent().eval(), tmp_path / "config.json", version="0.5.0")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_type"] == "lipsync-2d"
    assert cfg["sample_rate"] == 16000
    assert cfg["frame_rate_hz"] == 50
    assert cfg["anime_vowels"] == ["N", "a", "i", "u", "e", "o"]
    assert "offline_fp16" in cfg["onnx_files"]

    repo_root = Path(__file__).resolve().parents[2]
    root_cfg = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
    assert root_cfg == cfg

    card_text = (repo_root / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "\nlibrary_name: onnx\n" in card_text


def test_hf_staging_and_download_helper_fetch_config_json(tmp_path: Path, monkeypatch) -> None:
    import importlib.util
    import sys
    import types

    from lipsync_2d.cli import resolve_model_path

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("stage_hf_model", repo_root / "scripts" / "stage_hf_model.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    art = tmp_path / "artifacts"
    for rel in mod.REQUIRED_WEIGHT_FILES:
        p = art / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")
    out = tmp_path / "hf_stage"
    staged = mod.stage_hf_model(art, out, repo_root=repo_root)
    assert "config.json" in staged
    assert "README.md" in staged
    assert (out / "config.json").is_file()
    assert "\nlibrary_name: onnx\n" in (out / "README.md").read_text(encoding="utf-8")

    calls: list[tuple[str, str, str]] = []

    def _fake_download(*, repo_id: str, filename: str, repo_type: str = "model", **_kwargs) -> str:
        calls.append((repo_id, filename, repo_type))
        fp = tmp_path / "cache" / filename
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"ok")
        return str(fp)

    monkeypatch.delenv("LIPSYNC_2D_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=_fake_download))
    resolved = resolve_model_path(None, "Lumonopolis/lipsync-2d", variant="fp16")
    assert resolved.is_file()
    assert calls == [
        ("Lumonopolis/lipsync-2d", "config.json", "model"),
        ("Lumonopolis/lipsync-2d", "onnx/lipsync_student_offline_fp16.onnx", "model"),
    ]


def test_real_openutau_yamldotnet_ustx_zero_indent_and_pitch_data(tmp_path: Path) -> None:
    """Real OpenUtau (YamlDotNet) writes 0-indent list dashes and nested pitch.data items."""
    from lipsync_2d.scores import load_score_file, parse_ustx

    ustx = """\
name: RealOpenUtau
ustx_version: "0.10"
bpm: 120
tempos:
- position: 0
  bpm: 146
tracks:
- id: abc
  singer: Chiaki
  track_name: Track1
voice_parts:
- duration: 1920
  name: Part
  track_no: 0
  position: 0
  notes:
  - position: 0
    duration: 480
    tone: 69
    lyric: さ
    pitch:
      data:
      - {x: -40, y: -80, shape: io}
      - {x: 40, y: 0, shape: io}
      snap_first: true
    vibrato: {length: 0, period: 175}
    phoneme_expressions: []
    phoneme_overrides: []
  - position: 480
    duration: 480
    tone: 71
    lyric: び
    pitch:
      data:
      - {x: -40, y: 0, shape: io}
"""
    tl = parse_ustx(ustx)
    assert len(tl.notes) == 2
    assert [n.lyric for n in tl.notes] == ["さ", "び"]
    p = tmp_path / "real.ustx"
    p.write_text(ustx, encoding="utf-8")
    res = load_score_file(p)
    assert len(res.cues) >= 3
    assert any(c.value == "A" for c in res.cues)  # bilabial 'b' in び
    assert any(c.value == "D" for c in res.cues)  # open 'a' in さ
