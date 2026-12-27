"""Tests for zero-dependency pure-NumPy CausalConvNeXt inference, WAV loader, and resampler."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from lipsync_2d.cli import main as cli_main
from lipsync_2d.export_onnx import export_offline_onnx
from lipsync_2d.features import SAMPLE_RATE, extract_log_mel_np
from lipsync_2d.model import LipSyncStudent
from lipsync_2d.numpy_infer import (
    NumpyLipSyncModel,
    analyze_audio_np,
    analyze_wav_np,
    export_npz_weights,
    load_wav_mono_16k_np,
    load_wav_mono_np,
    resample_audio_np,
)


def _build_wav_bytes(
    fmt_tag: int,
    channels: int,
    sample_rate: int,
    bits_per_sample: int,
    payload: bytes,
    *,
    extensible: bool = False,
    subformat: bytes | None = None,
    extra_junk: bool = False,
) -> bytes:
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    if extensible:
        assert subformat is not None
        fmt_body = (
            struct.pack("<HHIIHHHHI", 0xFFFE, channels, sample_rate, byte_rate, block_align, bits_per_sample, 22, bits_per_sample, 0)
            + subformat
        )
    else:
        fmt_body = struct.pack("<HHIIHH", fmt_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample)

    chunks = bytearray()
    if extra_junk:
        # Odd-length JUNK chunk to test pad-byte alignment
        chunks += b"JUNK" + struct.pack("<I", 5) + b"abcde\x00"
    chunks += b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    if len(fmt_body) & 1:
        chunks += b"\x00"
    chunks += b"data" + struct.pack("<I", len(payload)) + payload
    if len(payload) & 1:
        chunks += b"\x00"
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + bytes(chunks)


def test_numpy_inference_matches_onnx_and_torch_within_1e5(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = LipSyncStudent().eval()
    onnx_path = export_offline_onnx(model, tmp_path / "student_fp32.onnx")
    npz_from_onnx = export_npz_weights(onnx_path, tmp_path / "from_onnx_fp32.npz", dtype="float32")
    pt_path = tmp_path / "student.pt"
    torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_path)
    npz_from_pt = export_npz_weights(pt_path, tmp_path / "from_pt_fp32.npz", dtype="float32")

    rng = np.random.default_rng(123)
    mel = (rng.standard_normal((120, 80)) * 0.6).astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_v15, ort_r9, ort_mc = [arr[0] for arr in sess.run(None, {"mel": mel[None, :, :]})]

    for npz_p in (npz_from_onnx, npz_from_pt):
        np_model = NumpyLipSyncModel.from_npz(npz_p)
        v15, r9, mc = np_model.forward(mel)
        assert v15.shape == ort_v15.shape
        assert r9.shape == ort_r9.shape
        assert mc.shape == ort_mc.shape
        assert float(np.max(np.abs(v15 - ort_v15))) < 1e-5
        assert float(np.max(np.abs(r9 - ort_r9))) < 1e-5
        assert float(np.max(np.abs(mc - ort_mc))) < 1e-5

    # Short input (<2 frames) returns clean empty outputs
    np_model = NumpyLipSyncModel.from_npz(npz_from_onnx)
    v15_e, r9_e, mc_e = np_model.forward(np.zeros((1, 80), dtype=np.float32))
    assert v15_e.shape == (0, 15) and r9_e.shape == (0, 9) and mc_e.shape == (0, 3)


def test_numpy_wav_loader_all_formats_and_resampler(tmp_path: Path) -> None:
    sr = 48000
    t = np.arange(4800, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    # 8-bit unsigned PCM silence + signal
    u8_sil = tmp_path / "u8_sil.wav"
    u8_sil.write_bytes(_build_wav_bytes(1, 2, 16000, 8, bytes([128] * 640), extra_junk=True))
    w_u8, sr_u8 = load_wav_mono_np(u8_sil)
    assert sr_u8 == 16000 and w_u8.shape == (320,) and float(np.max(np.abs(w_u8))) < 1e-6

    # 16-bit PCM stereo
    i16 = np.round(sig * 32767.0).astype("<i2")
    p16 = tmp_path / "i16.wav"
    p16.write_bytes(_build_wav_bytes(1, 2, sr, 16, np.stack([i16, i16], axis=1).tobytes(), extra_junk=True))
    w16, sr16 = load_wav_mono_np(p16)
    assert sr16 == sr and float(np.max(np.abs(w16 - sig))) < 2e-4

    # 24-bit signed PCM mono
    i24_vals = np.round(sig * 8388607.0).astype(np.int32)
    b0 = (i24_vals & 0xFF).astype(np.uint8)
    b1 = ((i24_vals >> 8) & 0xFF).astype(np.uint8)
    b2 = ((i24_vals >> 16) & 0xFF).astype(np.uint8)
    raw24 = np.stack([b0, b1, b2], axis=1).tobytes()
    p24 = tmp_path / "i24.wav"
    p24.write_bytes(_build_wav_bytes(1, 1, sr, 24, raw24))
    w24, sr24 = load_wav_mono_np(p24)
    assert sr24 == sr and float(np.max(np.abs(w24 - sig))) < 2e-6

    # 32-bit IEEE float WAVE_FORMAT_EXTENSIBLE
    guid_f32 = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    pf32 = tmp_path / "ext_f32.wav"
    pf32.write_bytes(_build_wav_bytes(3, 1, sr, 32, sig.astype("<f4").tobytes(), extensible=True, subformat=guid_f32))
    wf32, srf32 = load_wav_mono_np(pf32)
    assert srf32 == sr and float(np.max(np.abs(wf32 - sig))) < 1e-6

    # Resampler vs scipy.signal.resample_poly (48 kHz & 44.1 kHz -> 16 kHz)
    for in_sr in (48000, 44100, 22050):
        t_r = np.arange(in_sr // 2, dtype=np.float64) / in_sr
        x = (0.4 * np.sin(2.0 * np.pi * 300.0 * t_r) + 0.2 * np.sin(2.0 * np.pi * 1800.0 * t_r)).astype(np.float32)
        y_np = resample_audio_np(x, in_sr, SAMPLE_RATE)
        g = int(np.gcd(in_sr, SAMPLE_RATE))
        y_sp = resample_poly(x, SAMPLE_RATE // g, in_sr // g).astype(np.float32)
        n = min(y_np.size, y_sp.size)
        # Exclude 32-sample edge transients
        rms_err = float(np.sqrt(np.mean((y_np[32 : n - 32] - y_sp[32 : n - 32]) ** 2)))
        assert rms_err < 1e-3, f"Resampler RMS mismatch at {in_sr} Hz: {rms_err}"

    # Verify load_wav_mono_16k_np duration
    w16k, dur = load_wav_mono_16k_np(p24)
    assert abs(dur - 0.1) < 1e-4 and abs(w16k.size - 1600) <= 2


def test_cli_supports_npz_model_and_24bit_wav(tmp_path: Path) -> None:
    torch.manual_seed(3)
    model = LipSyncStudent().eval()
    onnx_path = export_offline_onnx(model, tmp_path / "student.onnx")
    npz_path = export_npz_weights(onnx_path, tmp_path / "student.npz", dtype="float32")

    t = np.arange(8000, dtype=np.float64) / 16000.0
    sig = 0.25 * np.sin(2.0 * np.pi * 300.0 * t)
    wav_path = tmp_path / "tone.wav"
    wavfile.write(str(wav_path), 16000, (sig * 32767.0).astype(np.int16))

    out_onnx = tmp_path / "onnx.json"
    out_npz = tmp_path / "npz.json"
    assert cli_main([str(wav_path), "-f", "json", "--denoise", "off", "-o", str(out_onnx), "--model", str(onnx_path)]) == 0
    assert cli_main([str(wav_path), "-f", "json", "--denoise", "off", "-o", str(out_npz), "--model", str(npz_path)]) == 0
    assert json.loads(out_onnx.read_text(encoding="utf-8")) == json.loads(out_npz.read_text(encoding="utf-8"))

    res = analyze_wav_np(NumpyLipSyncModel.from_npz(npz_path), wav_path, denoise="off")
    assert len(res.cues) >= 1 and res.rhubarb9_probs.shape[1] == 9


def test_numpy_10s_inference_speed(tmp_path: Path) -> None:
    model = LipSyncStudent().eval()
    pt_path = tmp_path / "s.pt"
    torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_path)
    npz_path = export_npz_weights(pt_path, tmp_path / "s_fp16.npz", dtype="float16")
    np_model = NumpyLipSyncModel.from_npz(npz_path)

    wav = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    mel = extract_log_mel_np(wav, norm="fixed", causal=True)
    # Warm-up
    np_model.forward(mel[:100])
    t0 = time.perf_counter()
    v15, r9, mc = np_model.forward(mel)
    elapsed = time.perf_counter() - t0
    assert v15.shape == (500, 15) and r9.shape == (500, 9) and mc.shape == (500, 3)
    # Generous CI ceiling (1.5 s); Apple Silicon runs ~0.08-0.15 s
    assert elapsed < 1.5, f"10s pure-NumPy inference too slow: {elapsed:.3f}s"
