"""End-to-end integration tests for the lipsync-2d CLI."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from lipsync_2d.cli import main
from lipsync_2d.export_onnx import export_offline_onnx
from lipsync_2d.model import LipSyncStudent


def _write_test_wav(path: Path, sr: int = 22050, duration_s: float = 0.5) -> None:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    sig = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = (sig * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def test_cli_all_formats_and_error_paths(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_test_wav(wav_path)
    onnx_path = export_offline_onnx(LipSyncStudent().eval(), tmp_path / "student.onnx")

    outputs = {
        "json": tmp_path / "out.json",
        "tsv": tmp_path / "out.tsv",
        "xml": tmp_path / "out.xml",
        "dat": tmp_path / "out.dat",
        "ae": tmp_path / "out.jsx",
        "spine": tmp_path / "out_spine.json",
        "unity": tmp_path / "out.anim",
        "live2d": tmp_path / "out_live2d.json",
        "godot": tmp_path / "out.tres",
        "blender": tmp_path / "out.py",
    }
    for fmt, out_file in outputs.items():
        rc = main([str(wav_path), "-f", fmt, "-o", str(out_file), "--model", str(onnx_path)])
        assert rc == 0
        assert out_file.exists() and out_file.stat().st_size > 0

    assert "mouthCues" in json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert ET.fromstring(outputs["xml"].read_text(encoding="utf-8")).tag == "rhubarbResult"
    assert outputs["dat"].read_text(encoding="utf-8").startswith("MohoSwitch1")
    assert "KeyframeInterpolationType.HOLD" in outputs["ae"].read_text(encoding="utf-8")
    assert "animations" in json.loads(outputs["spine"].read_text(encoding="utf-8"))
    assert "AnimationClip:" in outputs["unity"].read_text(encoding="utf-8")
    l2d = json.loads(outputs["live2d"].read_text(encoding="utf-8"))
    assert "parameters" in l2d and "visemes" in l2d
    assert '[gd_resource type="Animation" format=3]' in outputs["godot"].read_text(encoding="utf-8")
    compile(outputs["blender"].read_text(encoding="utf-8"), "cli_blender.py", "exec")

    # Batch folder CLI test (multi-file + all formats + batch_report.json)
    batch_in = tmp_path / "bank"
    batch_in.mkdir()
    _write_test_wav(batch_in / "line_01.wav", sr=16000, duration_s=0.4)
    _write_test_wav(batch_in / "line_02.wav", sr=22050, duration_s=0.5)
    batch_out = tmp_path / "bank_out"
    rc_batch = main(["batch", str(batch_in), "-o", str(batch_out), "-f", "all", "--fps", "24", "--model", str(onnx_path)])
    assert rc_batch == 0
    rep = json.loads((batch_out / "batch_report.json").read_text(encoding="utf-8"))
    assert rep["total_files"] == 2 and rep["succeeded"] == 2 and rep["failed"] == 0
    assert (batch_out / "line_01.dat").exists() and (batch_out / "line_02.anim").exists()
    assert (batch_out / "line_01.jsx").exists() and (batch_out / "line_02_spine.json").exists()

    # Failure paths: missing audio, missing model, missing batch dir
    assert main([str(tmp_path / "missing.wav"), "--model", str(onnx_path)]) != 0
    assert main([str(wav_path), "--model", str(tmp_path / "missing.onnx")]) != 0
    assert main(["batch", str(tmp_path / "no_dir"), "-o", str(batch_out), "--model", str(onnx_path)]) != 0


def test_cli_uses_fixed_norm_and_suppresses_room_noise(tmp_path: Path) -> None:
    from lipsync_2d.cli import decode_cues, load_wav_mono_16k, run_inference
    from lipsync_2d.features import compute_frame_energy_db, extract_log_mel_np, normalize_speech_rms

    wav_path = tmp_path / "speech.wav"
    _write_test_wav(wav_path)
    onnx_path = export_offline_onnx(LipSyncStudent().eval(), tmp_path / "student.onnx")
    out_json = tmp_path / "cli_out.json"
    assert main([str(wav_path), "-f", "json", "--denoise", "off", "-o", str(out_json), "--model", str(onnx_path)]) == 0
    cli_cues = json.loads(out_json.read_text(encoding="utf-8"))["mouthCues"]

    # Pure 220 Hz steady sine tone should be gated as silence ['X'] under --denoise auto
    out_auto = tmp_path / "cli_auto.json"
    assert main([str(wav_path), "-f", "json", "--denoise", "auto", "-o", str(out_auto), "--model", str(onnx_path)]) == 0
    auto_cues = json.loads(out_auto.read_text(encoding="utf-8"))["mouthCues"]
    assert [c["value"] for c in auto_cues] == ["X"]

    wav, _ = load_wav_mono_16k(wav_path)
    wav_norm = normalize_speech_rms(wav)
    mel_fixed = extract_log_mel_np(wav_norm, norm="fixed", causal=True)
    rms_db = compute_frame_energy_db(wav_norm, frame_ms=20)
    _, r9_probs, _ = run_inference(onnx_path, mel_fixed)
    n_frames = min(r9_probs.shape[0], rms_db.shape[0])
    expected = decode_cues(r9_probs[:n_frames], audio_rms_db=rms_db[:n_frames])
    assert [c["value"] for c in cli_cues] == [c.value for c in expected]

    # If trained FP16 model is staged locally, verify -50.5 dBFS room noise yields X-only (no jaw-flap)
    staged_fp16 = Path(__file__).resolve().parents[2] / "web" / "public" / "models" / "lipsync2d.onnx"
    if staged_fp16.exists():
        rng = np.random.default_rng(1234)
        noise = (rng.standard_normal(16000) * 3e-3 * 32767.0).astype(np.int16)
        noise_wav = tmp_path / "room_noise.wav"
        wavfile.write(str(noise_wav), 16000, noise)
        noise_json = tmp_path / "noise_out.json"
        assert main([str(noise_wav), "-f", "json", "-o", str(noise_json), "--model", str(staged_fp16)]) == 0
        cues = json.loads(noise_json.read_text(encoding="utf-8"))["mouthCues"]
        assert [c["value"] for c in cues] == ["X"], f"Room noise jaw-flapped: {cues}"


def test_cli_uint8_empty_wav_and_batch_symlink_safety(tmp_path: Path) -> None:
    from lipsync_2d.cli import load_wav_mono_16k

    # Unsigned 8-bit PCM silence (mono & stereo, value 128) must decode to 0.0, not +0.5/128 DC
    u8_path = tmp_path / "u8_silence.wav"
    wavfile.write(str(u8_path), 16000, np.full(1600, 128, dtype=np.uint8))
    wav_u8, dur_u8 = load_wav_mono_16k(u8_path)
    assert abs(dur_u8 - 0.1) < 1e-4
    assert float(np.max(np.abs(wav_u8))) < 1e-6

    u8_st = tmp_path / "u8_stereo.wav"
    wavfile.write(str(u8_st), 16000, np.full((1600, 2), 128, dtype=np.uint8))
    wav_u8_st, _ = load_wav_mono_16k(u8_st)
    assert float(np.max(np.abs(wav_u8_st))) < 1e-6

    # Stereo int16 sine (amp 16384 -> +-0.5) must stay in [-1, 1], not float64 +-16384
    t = np.arange(1600, dtype=np.float32) / 16000.0
    s16 = (np.sin(2 * np.pi * 440.0 * t) * 16384.0).astype(np.int16)
    s16_st = tmp_path / "i16_stereo.wav"
    wavfile.write(str(s16_st), 16000, np.stack([s16, s16], axis=1))
    wav_s16_st, _ = load_wav_mono_16k(s16_st)
    assert abs(float(np.max(np.abs(wav_s16_st))) - 0.5) < 0.02

    # Ultra-short <20ms WAV must return cleanly with empty cues instead of crashing ONNX
    onnx_path = export_offline_onnx(LipSyncStudent().eval(), tmp_path / "student.onnx")
    tiny_path = tmp_path / "tiny.wav"
    wavfile.write(str(tiny_path), 16000, np.zeros(80, dtype=np.int16))
    tiny_out = tmp_path / "tiny.json"
    assert main([str(tiny_path), "-f", "json", "-o", str(tiny_out), "--model", str(onnx_path)]) == 0
    assert json.loads(tiny_out.read_text(encoding="utf-8"))["mouthCues"] == []

    # Batch CLI: case-insensitive .WAV discovery + symlink escape skipped
    in_dir = tmp_path / "bank"
    in_dir.mkdir()
    outside = tmp_path / "outside.wav"
    _write_test_wav(outside, duration_s=0.3)
    _write_test_wav(in_dir / "UPPER.WAV", duration_s=0.3)
    (in_dir / "escape.wav").symlink_to(outside)

    out_dir = tmp_path / "batch_out"
    assert main(["batch", str(in_dir), "-o", str(out_dir), "-f", "json", "--model", str(onnx_path)]) == 0
    report = json.loads((out_dir / "batch_report.json").read_text(encoding="utf-8"))
    assert report["total_files"] == 1
    assert (out_dir / "UPPER.json").exists()
    assert not (out_dir / "escape.json").exists()


def test_robust_mel_sanitizes_nonfinite_and_preserves_clean_low_f0_voice() -> None:
    from lipsync_2d.features import extract_robust_log_mel_np

    bad = np.array([0.0, float("nan"), float("inf"), float("-inf")] * 400, dtype=np.float32)
    res = extract_robust_log_mel_np(bad, denoise="auto")
    assert np.isfinite(res.mel).all()
    assert np.isfinite(res.denoise_strength)

    # Clean 110 Hz male harmonic vowel train with silence pauses (>30 dB SNR) stays untouched in auto
    t = np.arange(16000, dtype=np.float32) / 16000.0
    sig = 0.25 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 660 * t)
    wav = np.concatenate([np.zeros(4000, dtype=np.float32), sig, np.zeros(4000, dtype=np.float32)])
    res_male = extract_robust_log_mel_np(wav, denoise="auto")
    assert res_male.denoise_strength == 0.0

    sr = 16000
    t_v = np.arange(int(1.8 * sr), dtype=np.float32) / sr
    sung_i = (0.30 * np.sin(2 * np.pi * 520 * t_v) + 0.12 * np.sin(2 * np.pi * 2600 * t_v)).astype(np.float32)
    breath = np.zeros(int(0.15 * sr), dtype=np.float32)
    short_sing = np.concatenate([breath, sung_i, breath, sung_i])
    res_short_auto = extract_robust_log_mel_np(short_sing, denoise="auto")
    assert res_short_auto.denoise_strength == 0.0, f"Short vocal-dense excerpt falsely triggered denoise: {res_short_auto}"
    assert int(res_short_auto.hard_non_speech.sum()) == 0

    res_short_on = extract_robust_log_mel_np(short_sing, denoise="on")
    assert int(res_short_on.hard_non_speech[25:80].sum()) == 0

    t_bgm = np.arange(int(3.0 * sr), dtype=np.float32) / sr
    flute_bgm = (0.35 * np.sin(2 * np.pi * 784 * t_bgm) + 0.07 * np.sin(2 * np.pi * 1568 * t_bgm)).astype(np.float32)
    res_bgm = extract_robust_log_mel_np(flute_bgm, denoise="auto")
    assert res_bgm.denoise_strength == 1.0
    assert float(res_bgm.hard_non_speech.mean()) > 0.90

