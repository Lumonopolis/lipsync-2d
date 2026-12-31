"""CPU-trainable (~6 min) standalone causal ConvNeXt-TCN VocalGate (66.7K params, ~78 KiB Q8_g64+FP16).

Trains a raw 80-bin Log-Mel vocal-activity gate with EMA weights and Asymmetric Loss (ASL)
hard-negative emphasis on instrumental BGM + broadband noise vs speech/singing.
"""
from __future__ import annotations

import argparse
import copy
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lipsync_2d.features import (
    CAUSAL_LEFT_PAD,
    DEFAULT_MEL_MEAN,
    DEFAULT_MEL_STD,
    HOP_LENGTH,
    LOG_EPS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    WIN_LENGTH,
    build_hann_window,
    build_mel_filterbank,
    compute_frame_energy_db,
    extract_log_mel_np,
    normalize_speech_rms,
)
from lipsync_2d.model import VocalGate, VocalGateConfig

HANN_T = torch.from_numpy(build_hann_window(WIN_LENGTH))
MEL_FB_T = torch.from_numpy(build_mel_filterbank())

_VOCALSET_TEST_SINGERS = frozenset({"female8", "female9", "male10", "male11"})
_VOCALSET_VAL_SINGERS = frozenset({"female7", "male9"})
_VOCALSET_EXCLUDED_TECHS = ("spoken", "lip_trill", "inhaled", "excerpts")


def _rms_np(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x, dtype=np.float64)) + 1e-12)


def _active_rms_np(wav: np.ndarray, mask: np.ndarray) -> float:
    m = np.repeat(mask > 0.5, 320)[: len(wav)]
    if int(np.sum(m)) >= 320:
        return _rms_np(wav[m])
    return _rms_np(wav)


def load_vocalset_train_val(zip_path: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, str]]]:
    """Load CC-BY-4.0 VocalSet 1.1 with strict 14-singer train / 2-singer val split (4 test singers never touched)."""
    import io
    import re
    import zipfile
    import soundfile as sf
    from scipy.signal import resample_poly

    v_re = re.compile(r"_([aeiou])\.wav$", re.I)
    s_re = re.compile(r"(female\d+|male\d+)", re.I)
    train_clips: list[tuple[np.ndarray, np.ndarray]] = []
    val_clips: list[tuple[np.ndarray, np.ndarray, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            low = name.lower()
            if not low.endswith(".wav") or "__macosx" in low or any(ex in low for ex in _VOCALSET_EXCLUDED_TECHS):
                continue
            mv, ms = v_re.search(low), s_re.search(low)
            if not mv or not ms:
                continue
            singer = ms.group(1).lower()
            if singer in _VOCALSET_TEST_SINGERS:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float32")
            except Exception:
                continue
            if wav.ndim == 2:
                wav = wav.mean(axis=1, dtype=np.float32)
            if sr != SAMPLE_RATE:
                g = int(np.gcd(sr, SAMPLE_RATE))
                wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
            if len(wav) < SAMPLE_RATE // 4:
                continue
            if len(wav) > SAMPLE_RATE * 10:
                wav = wav[: SAMPLE_RATE * 10]
            wav_norm = normalize_speech_rms(wav)
            rms_db = compute_frame_energy_db(wav_norm, frame_ms=20)
            n50 = min(len(wav_norm) // 320, len(rms_db))
            if n50 < 8:
                continue
            wav_norm = wav_norm[: n50 * 320]
            rms_db = rms_db[:n50]
            sil_thresh = max(-48.0, float(np.percentile(rms_db, 95)) - 28.0)
            active = (rms_db >= sil_thresh).astype(np.uint8)
            if int(np.sum(active)) < 4:
                continue
            if singer in _VOCALSET_VAL_SINGERS:
                parts = name.split("/")
                tech = parts[3] if len(parts) > 3 else "other"
                val_clips.append((wav_norm.astype(np.float16), active, f"{singer}/{tech}"))
            else:
                train_clips.append((wav_norm.astype(np.float16), active))
    return train_clips, val_clips


def _crop_or_tile(wav: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    n = len(wav)
    if n >= target_len:
        s0 = int(rng.integers(0, n - target_len + 1))
        return wav[s0 : s0 + target_len].copy()
    tiled = np.tile(wav, (target_len + n - 1) // n)
    s0 = int(rng.integers(0, max(1, len(tiled) - target_len + 1)))
    return tiled[s0 : s0 + target_len].copy()


def _pitch_shift_wav_and_mask(wav: np.ndarray, y: np.ndarray, semitones: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(semitones) < 0.2 or len(wav) < 640:
        return wav, y
    ratio = 2.0 ** (semitones / 12.0)
    n_out = max(320, int(round(len(wav) / ratio)))
    idx = np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float64)
    w_new = np.interp(idx, np.arange(len(wav)), wav).astype(np.float32)
    n_f = max(1, n_out // 320)
    y_idx = np.clip(np.round(np.linspace(0.0, len(y) - 1, n_f)).astype(np.int64), 0, len(y) - 1)
    return w_new, y[y_idx]


def _make_colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    slope = float(rng.choice([0.0, 0.5, 0.75, 1.0]))
    scale = 1.0 / np.maximum(freqs, 20.0) ** slope
    scale[0] = 0.0
    y = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    return (y * (0.125 / _rms_np(y))).astype(np.float32)


def _make_hard_synth_bed(target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize non-vocal instrumental synth/piano/percussion beds (zero voice-mimicking vibrato leads)."""
    t = np.arange(target_len, dtype=np.float32) / SAMPLE_RATE
    kind = rng.random()
    y = np.zeros(target_len, dtype=np.float32)
    if kind < 0.45:
        # Static / slowly filtered polyphonic chord pad (no 5 Hz vocal vibrato)
        f0 = float(rng.uniform(95.0, 340.0))
        chord = [1.0, 1.25, 1.5, 2.0] if rng.random() < 0.5 else [1.0, 1.2, 1.5, 1.875]
        for mult in chord:
            ph = 2.0 * np.pi * (f0 * mult) * t
            for h in range(1, 7):
                y += (0.55 / h) * np.sin(h * ph + float(rng.uniform(0.0, 6.28)))
        y *= (0.85 + 0.15 * np.sin(2.0 * np.pi * float(rng.uniform(0.4, 1.8)) * t)).astype(np.float32)
    elif kind < 0.80:
        # Percussive piano / bell / marimba arpeggio (sharp attacks, fast exponential decay)
        notes = int(rng.integers(8, 24))
        seg_len = max(1, target_len // notes)
        root = float(rng.uniform(130.0, 520.0))
        ratios = [1.0, 1.125, 1.25, 1.5, 1.667, 2.0, 2.5, 3.0]
        for ni in range(notes):
            s0 = ni * seg_len
            s1 = min(target_len, s0 + int(seg_len * 1.9))
            tn = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
            f = root * ratios[int(rng.integers(0, len(ratios)))]
            sig = (
                np.sin(2.0 * np.pi * f * tn)
                + 0.45 * np.sin(4.0 * np.pi * f * tn)
                + 0.22 * np.sin(6.0 * np.pi * f * tn)
                + 0.10 * np.sin(8.0 * np.pi * f * tn)
            )
            y[s0:s1] += (sig * np.exp(-float(rng.uniform(3.0, 8.5)) * tn)).astype(np.float32)
    else:
        # Rhythmic synth-bass + percussive kick/hihat pulse bed (pop/anime backing texture)
        bpm = float(rng.uniform(100.0, 175.0))
        beat_samps = max(400, int(round(SAMPLE_RATE * 60.0 / bpm)))
        root = float(rng.uniform(55.0, 130.0))
        for b0 in range(0, target_len, beat_samps):
            # Kick thump + bass note
            k_len = min(target_len - b0, int(0.18 * SAMPLE_RATE))
            tk = np.arange(k_len, dtype=np.float32) / SAMPLE_RATE
            k_f = 135.0 * np.exp(-26.0 * tk) + 46.0
            y[b0 : b0 + k_len] += 0.9 * np.sin(np.cumsum(2.0 * np.pi * k_f / SAMPLE_RATE)) * np.exp(-11.0 * tk)
            b_len = min(target_len - b0, beat_samps)
            tb = np.arange(b_len, dtype=np.float32) / SAMPLE_RATE
            f_bass = root * float(rng.choice([1.0, 1.0, 1.25, 1.333, 1.5]))
            y[b0 : b0 + b_len] += 0.55 * np.tanh(2.2 * (np.sin(2.0 * np.pi * f_bass * tb) + 0.5 * np.sin(4.0 * np.pi * f_bass * tb))) * np.exp(-2.5 * tb)
            # Off-beat hi-hat noise burst
            h0 = b0 + beat_samps // 2
            if h0 < target_len:
                h_len = min(target_len - h0, int(0.05 * SAMPLE_RATE))
                th = np.arange(h_len, dtype=np.float32) / SAMPLE_RATE
                nz = rng.standard_normal(h_len).astype(np.float32)
                nz[1:] -= 0.85 * nz[:-1]
                y[h0 : h0 + h_len] += 0.25 * nz * np.exp(-45.0 * th)
    return (y * (0.125 / _rms_np(y))).astype(np.float32)


def _pitch_warp_mel_1(mel: torch.Tensor, semitones: float) -> torch.Tensor:
    if abs(semitones) < 1e-3:
        return mel
    n_mels = mel.shape[1]
    shift = (semitones / 12.0) * 0.16 * (n_mels - 1)
    idx = torch.arange(n_mels, device=mel.device, dtype=mel.dtype) - shift
    i0 = idx.floor().clamp(0, n_mels - 1).long()
    i1 = (i0 + 1).clamp(0, n_mels - 1)
    w = (idx - i0.to(mel.dtype)).clamp(0.0, 1.0).unsqueeze(0)
    return mel[:, i0] * (1.0 - w) + mel[:, i1] * w


def _augment_chain(wav: np.ndarray, rirs: list[np.ndarray], *, reverb_prob: float, tilt_prob: float, rng: np.random.Generator) -> np.ndarray:
    """Apply symmetric production chain (spectral tilt EQ, optional room RIR, soft saturation) to vocals AND BGM."""
    x = wav.astype(np.float32, copy=True)
    if rng.random() < tilt_prob and len(x) >= 256:
        # Fast time-domain 1-pole tilt filter (zero FFT overhead)
        alpha = float(rng.uniform(-0.35, 0.35))
        if alpha > 0.0:
            y = np.empty_like(x)
            y[0] = x[0]
            y[1:] = x[1:] - alpha * x[:-1]
            x = y
        else:
            a = -alpha
            # 2-tap warm low-shelf boost
            y = np.empty_like(x)
            y[0] = x[0]
            y[1:] = (1.0 - a) * x[1:] + a * x[:-1]
            x = y
        x *= _rms_np(wav) / _rms_np(x)
    if rirs and rng.random() < reverb_prob:
        rir = rirs[int(rng.integers(0, len(rirs)))].astype(np.float32)
        n_fft = 1 << int(math.ceil(math.log2(len(x) + len(rir))))
        wet = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: len(x)].astype(np.float32)
        wet *= _rms_np(x) / _rms_np(wet)
        mix = float(rng.uniform(0.15, 0.45))
        x = ((1.0 - mix) * x + mix * wet).astype(np.float32)
    if rng.random() < 0.25:
        drive = float(rng.uniform(1.2, 2.6))
        r0 = _rms_np(x)
        x = np.tanh(drive * (x / max(r0, 1e-4)) * 0.25).astype(np.float32)
        x *= r0 / _rms_np(x)
    return x


def _batch_log_mel_torch(wavs: torch.Tensor) -> torch.Tensor:
    dev = wavs.device
    hann = HANN_T.to(dev).view(1, 1, WIN_LENGTH)
    mfb = MEL_FB_T.to(dev).t()
    padded = F.pad(wavs, (CAUSAL_LEFT_PAD, 0))
    frames = padded.unfold(dimension=-1, size=WIN_LENGTH, step=HOP_LENGTH) * hann
    spec = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    power = spec.real.square() + spec.imag.square()
    mel = torch.matmul(power, mfb)
    return (torch.log(torch.clamp(mel, min=0.0) + LOG_EPS) - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD


def _make_bgm_bed(pool: dict, target_len: int, rng: np.random.Generator) -> np.ndarray:
    hard_fsd = pool.get("hard_bgm_fsd")
    hard_musan = pool.get("hard_bgm_musan")
    r = rng.random()
    if hard_fsd and r < 0.28:
        bed = _crop_or_tile(hard_fsd[int(rng.integers(0, len(hard_fsd)))].astype(np.float32), target_len, rng)
    elif hard_musan and r < 0.40:
        bed = _crop_or_tile(hard_musan[int(rng.integers(0, len(hard_musan)))].astype(np.float32), target_len, rng)
    elif r < 0.56:
        bed = _crop_or_tile(pool["bgm_musan"][int(rng.integers(0, len(pool["bgm_musan"])))].astype(np.float32), target_len, rng)
    elif r < 0.78:
        bed = _crop_or_tile(pool["bgm_fsd"][int(rng.integers(0, len(pool["bgm_fsd"])))].astype(np.float32), target_len, rng)
    elif r < 0.93:
        a = _crop_or_tile(pool["bgm_musan"][int(rng.integers(0, len(pool["bgm_musan"])))].astype(np.float32), target_len, rng)
        b_pool = hard_fsd if (hard_fsd and rng.random() < 0.45) else pool["bgm_fsd"]
        b = _crop_or_tile(b_pool[int(rng.integers(0, len(b_pool)))].astype(np.float32), target_len, rng)
        a *= 0.125 / _rms_np(a)
        b *= 0.125 / _rms_np(b)
        w = float(rng.uniform(0.3, 0.7))
        bed = w * a + (1.0 - w) * b
        if rng.random() < 0.30:
            c = _make_hard_synth_bed(target_len, rng)
            bed = 0.74 * bed + 0.26 * c
    else:
        bed = _make_hard_synth_bed(target_len, rng)
    return (bed * (0.125 / _rms_np(bed))).astype(np.float32)


def sample_batch(
    pool: dict, batch_size: int, t50: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], list[float]]:
    target_samples = t50 * 320
    wavs = np.zeros((batch_size, target_samples), dtype=np.float32)
    ys = np.zeros((batch_size, t50), dtype=np.float32)
    weights = np.ones((batch_size, t50), dtype=np.float32)
    mel_pitch: list[float] = [0.0] * batch_size
    time_stretch: list[float] = [1.0] * batch_size
    rirs = pool.get("rirs", [])
    vs_clips = pool.get("vocalset_train", [])

    def _pick_vocal(for_solo: bool) -> tuple[np.ndarray, np.ndarray, str]:
        if not vs_clips:
            is_sing = rng.random() < (0.58 if for_solo else 0.60)
            src = pool["singing_clips"] if is_sing else pool["speech_clips"]
            vw, vy = src[int(rng.integers(0, len(src)))]
            return vw.astype(np.float32), vy.astype(np.float32), ("lem" if is_sing else "speech")
        r = rng.random()
        if for_solo:
            if r < 0.28:
                vw, vy = pool["speech_clips"][int(rng.integers(0, len(pool["speech_clips"])))]
                return vw.astype(np.float32), vy.astype(np.float32), "speech"
            if r < 0.56:
                vw, vy = pool["singing_clips"][int(rng.integers(0, len(pool["singing_clips"])))]
                return vw.astype(np.float32), vy.astype(np.float32), "lem"
            vw, vy = vs_clips[int(rng.integers(0, len(vs_clips)))]
            return vw.astype(np.float32), vy.astype(np.float32), "vs"
        if r < 0.25:
            vw, vy = pool["speech_clips"][int(rng.integers(0, len(pool["speech_clips"])))]
            return vw.astype(np.float32), vy.astype(np.float32), "speech"
        if r < 0.62:
            vw, vy = pool["singing_clips"][int(rng.integers(0, len(pool["singing_clips"])))]
            return vw.astype(np.float32), vy.astype(np.float32), "lem"
        vw, vy = vs_clips[int(rng.integers(0, len(vs_clips)))]
        return vw.astype(np.float32), vy.astype(np.float32), "vs"

    for b in range(batch_size):
        mode = rng.random()
        if mode < 0.46:
            bed = _make_bgm_bed(pool, target_samples, rng)
            if rng.random() < 0.20:
                s0 = int(rng.integers(0, target_samples // 4))
                bed[:s0] = 0.0
                fade = min(3200, target_samples - s0)
                bed[s0 : s0 + fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if rng.random() < 0.25:
                bed, _ = _pitch_shift_wav_and_mask(bed, np.zeros(t50, dtype=np.float32), float(rng.uniform(-4.0, 4.0)))
                bed = _crop_or_tile(bed, target_samples, rng)
            bed = _augment_chain(bed, rirs, reverb_prob=0.18, tilt_prob=0.35, rng=rng)
            wavs[b] = np.clip(bed * (10.0 ** (float(rng.uniform(-16.0, 5.0)) / 20.0)), -1.0, 1.0)
            weights[b] = 2.15 if vs_clips else 1.75
            mel_pitch[b] = float(rng.uniform(-3.0, 3.0)) if rng.random() < 0.22 else 0.0
        elif mode < 0.50:
            bed = _crop_or_tile(pool["env_neg"][int(rng.integers(0, len(pool["env_neg"])))].astype(np.float32), target_samples, rng) if rng.random() < 0.55 else _make_colored_noise(target_samples, rng)
            wavs[b] = np.clip(bed * (10.0 ** (float(rng.uniform(-26.0, 3.0)) / 20.0)), -1.0, 1.0)
            weights[b] = 1.55
        elif mode < 0.64:
            vw, vy, kind = _pick_vocal(for_solo=True)
            is_sing = kind != "speech"
            if rng.random() < (0.45 if is_sing else 0.35):
                lo, hi = (-3.5, 6.0) if kind == "vs" else ((-3.0, 9.0) if kind == "lem" else (-3.0, 5.5))
                vw, vy = _pitch_shift_wav_and_mask(vw, vy, float(rng.uniform(lo, hi)))
            n_f = min(t50, len(vy), len(vw) // 320)
            off_f = int(rng.integers(0, max(1, t50 - n_f + 1))) if n_f < t50 else 0
            s0 = int(rng.integers(0, max(1, len(vy) - n_f + 1))) if n_f == t50 else 0
            seg = _augment_chain(vw[s0 * 320 : (s0 + n_f) * 320], rirs, reverb_prob=0.25 if is_sing else 0.18, tilt_prob=0.35, rng=rng)
            wavs[b, off_f * 320 : (off_f + n_f) * 320] = seg
            ys[b, off_f : off_f + n_f] = vy[s0 : s0 + n_f]
            gain_db = float(rng.uniform(-20.0, -7.0)) if rng.random() < 0.22 else float(rng.uniform(-6.0, 4.0))
            wavs[b] = np.clip(wavs[b] * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)
            weights[b] = np.where(ys[b] > 0.5, 1.65 if kind == "vs" else (1.55 if is_sing else 1.45), 1.30)
            mel_pitch[b] = float(rng.uniform(-2.5, 3.5)) if rng.random() < 0.20 else 0.0
            time_stretch[b] = float(rng.uniform(1.25, 1.9)) if (is_sing and rng.random() < 0.22) else 1.0
        else:
            bed = _make_bgm_bed(pool, target_samples, rng) if rng.random() < 0.80 else _make_colored_noise(target_samples, rng)
            bed = _augment_chain(bed, rirs, reverb_prob=0.12, tilt_prob=0.30, rng=rng)
            voc_buf = np.zeros(target_samples, dtype=np.float32)

            pat = rng.random()
            if pat < 0.20 and t50 >= 300:
                p_off = int(rng.integers(140, max(145, t50 - 95)))
                placements = [(p_off, t50 - p_off)]
            elif pat < 0.58:
                gap_f = int(rng.integers(25, 90))
                p1_max = max(45, (t50 - gap_f) // 2)
                p1_off = int(rng.integers(0, 25))
                placements = [(p1_off, p1_max)]
                p2_start = p1_off + p1_max + gap_f
                if p2_start + 35 < t50:
                    placements.append((p2_start, t50 - p2_start))
            else:
                placements = [(None, None)]

            voc_active_rms_list = []
            kinds_used = []
            for p_off, p_len in placements:
                vw, vy, kind = _pick_vocal(for_solo=False)
                kinds_used.append(kind)
                is_sing = kind != "speech"
                if rng.random() < (0.48 if is_sing else 0.35):
                    lo, hi = (-3.5, 6.0) if kind == "vs" else ((-3.0, 9.5) if kind == "lem" else (-3.0, 5.0))
                    vw, vy = _pitch_shift_wav_and_mask(vw, vy, float(rng.uniform(lo, hi)))
                nz = np.where(vy > 0.5)[0]
                if len(nz) >= 15 and p_off is not None and p_off >= 120:
                    s_trim = int(nz[0])
                    vw = vw[s_trim * 320 :]
                    vy = vy[s_trim:]
                max_f = min(len(vy), len(vw) // 320)
                if max_f < 15:
                    continue
                if p_off is None:
                    use_f = min(max_f, int(rng.integers(min(max_f, 90), min(max_f, t50 - 15) + 1))) if max_f > 90 else max_f
                    off_f = int(rng.integers(0, max(1, t50 - use_f + 1)))
                    s0 = int(rng.integers(0, max(1, max_f - use_f + 1)))
                else:
                    use_f = min(max_f, p_len, t50 - p_off)
                    off_f = p_off
                    s0 = 0 if p_off >= 120 else int(rng.integers(0, max(1, max_f - use_f + 1)))
                seg_w = vw[s0 * 320 : (s0 + use_f) * 320]
                seg_y = vy[s0 : s0 + use_f]
                seg_w = _augment_chain(seg_w, rirs, reverb_prob=0.28 if is_sing else 0.18, tilt_prob=0.38, rng=rng)
                voc_buf[off_f * 320 : (off_f + use_f) * 320] = seg_w
                ys[b, off_f : off_f + use_f] = seg_y
                voc_active_rms_list.append(_active_rms_np(seg_w, seg_y))

            voc_rms = float(np.mean(voc_active_rms_list)) if voc_active_rms_list else 0.1
            has_vs = "vs" in kinds_used
            snr_db = float(rng.uniform(-4.0, 8.0)) if has_vs else float(rng.uniform(-4.0, 14.0))
            bed_scaled = bed * (voc_rms * (10.0 ** (-snr_db / 20.0)) / _rms_np(bed))
            wavs[b] = np.clip(normalize_speech_rms(voc_buf + bed_scaled) * (10.0 ** (float(rng.uniform(-6.0, 4.0)) / 20.0)), -1.0, 1.0)
            weights[b] = np.where(ys[b] > 0.5, 1.75 if has_vs else 1.65, 1.95 if vs_clips else 1.65)
        for t in range(1, t50):
            if ys[b, t] > 0.5 and ys[b, t - 1] < 0.5:
                weights[b, t : min(t50, t + 8)] = np.maximum(weights[b, t : min(t50, t + 8)], 2.00)

    return wavs, ys, weights, mel_pitch, time_stretch


def _mine_hard_train_negatives(gate: VocalGate, clips: list[np.ndarray], dev: torch.device, *, thresh: float = 0.28, top_k: int = 320) -> list[np.ndarray]:
    """Mine hardest public-TRAIN instrumental clips (zero test/val touch) for targeted hard-negative oversampling."""
    gate.eval()
    scored: list[tuple[float, int]] = []
    with torch.no_grad():
        for i, w in enumerate(clips):
            wf = w.astype(np.float32)[: SAMPLE_RATE * 10]
            if len(wf) < 1600:
                continue
            mel = extract_log_mel_np(normalize_speech_rms(wf), norm="fixed", causal=True)
            if mel.shape[0] < 8:
                continue
            p = torch.sigmoid(gate(torch.from_numpy(mel[None]).to(dev))[0]).cpu().numpy()
            s = float(np.percentile(p, 95))
            if s >= thresh:
                scored.append((s, i))
    scored.sort(reverse=True)
    return [clips[i] for _, i in scored[:top_k]]


def main() -> int:
    ap = argparse.ArgumentParser(description="Train standalone causal ConvNeXt-TCN VocalGate on CPU/MPS.")
    ap.add_argument("--train-pool", type=Path, required=True, help="Pickle containing disjoint speech/singing/BGM/env pools")
    ap.add_argument("--vocalset-zip", type=Path, default=None, help="Optional VocalSet11.zip (14 train singers / 2 val singers; 4 test singers excluded)")
    ap.add_argument("--out", type=Path, required=True, help="Output .pt checkpoint path")
    ap.add_argument("--dev-bundle", type=Path, default=None, help="Optional strictly-public DEV bundle for EMA checkpoint selection")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--t50", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--neg-focal", type=float, default=4.8)
    ap.add_argument("--pos-focal", type=float, default=0.9)
    ap.add_argument("--mine-hard-negatives", action="store_true", help="Oversample hardest public-TRAIN instrumental clips")
    ap.add_argument("--seed", type=int, default=4041)
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "mps"))
    ap.add_argument("--init-from", type=Path, default=None, help="Optional checkpoint for warm-start fine-tuning")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == "auto":
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    print(f"Training VocalGate on device={dev}, steps={args.steps}, batch={args.batch_size}", flush=True)

    pool = pickle.load(args.train_pool.open("rb"))
    vs_val_clips: list[tuple[np.ndarray, np.ndarray, str]] = []
    if args.vocalset_zip is not None:
        vs_train, vs_val_clips = load_vocalset_train_val(args.vocalset_zip)
        pool["vocalset_train"] = vs_train
        print(f"Loaded VocalSet 14-singer train={len(vs_train)}, 2-singer val={len(vs_val_clips)} (4 test singers excluded)", flush=True)
    dev_data = None
    if args.dev_bundle is not None:
        raw_dev = pickle.load(args.dev_bundle.open("rb"))
        dev_data = {
            "bgm": [torch.from_numpy(extract_log_mel_np(normalize_speech_rms(w), norm="fixed", causal=True)[None]).to(dev) for w in raw_dev["bgm"]],
            "sp": [(torch.from_numpy(extract_log_mel_np(normalize_speech_rms(w), norm="fixed", causal=True)[None]).to(dev), y) for w, y in raw_dev["sp"]],
            "sing": [(torch.from_numpy(extract_log_mel_np(normalize_speech_rms(w), norm="fixed", causal=True)[None]).to(dev), y) for w, y in raw_dev["sing"]],
            "sing_poly": [(torch.from_numpy(extract_log_mel_np(normalize_speech_rms(w), norm="fixed", causal=True)[None]).to(dev), y) for w, y in raw_dev["sing_poly"]],
        }
        if vs_val_clips:
            by_tag: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            for w, y, tag in vs_val_clips:
                by_tag.setdefault(tag, []).append((w, y))
            sel = [item for tag in sorted(by_tag) for item in by_tag[tag][:3]]
            dev_data["vs_clean"] = [
                (torch.from_numpy(extract_log_mel_np(normalize_speech_rms(w.astype(np.float32)), norm="fixed", causal=True)[None]).to(dev), y)
                for w, y in sel
            ]
            vs_0db = []
            for i, (w, y) in enumerate(sel):
                wf = w.astype(np.float32)
                bgm = raw_dev["bgm"][(i * 3) % len(raw_dev["bgm"])].astype(np.float32)
                bed = np.tile(bgm, (len(wf) + len(bgm) - 1) // len(bgm))[: len(wf)]
                mix = wf + bed * (_active_rms_np(wf, y) / _rms_np(bed))
                pk = float(np.max(np.abs(mix)))
                if pk > 0.98:
                    mix *= 0.98 / pk
                vs_0db.append((torch.from_numpy(extract_log_mel_np(normalize_speech_rms(mix), norm="fixed", causal=True)[None]).to(dev), y))
            dev_data["vs_0db"] = vs_0db
        print(f"Loaded public DEV bundle: { {k: len(v) for k, v in dev_data.items()} }", flush=True)

    cfg = VocalGateConfig()
    gate = VocalGate(cfg).to(dev)
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        gate.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
    if args.mine_hard_negatives and args.init_from is not None:
        t_m = time.time()
        pool["hard_bgm_fsd"] = _mine_hard_train_negatives(gate, pool["bgm_fsd"], dev, thresh=0.25, top_k=360)
        pool["hard_bgm_musan"] = _mine_hard_train_negatives(gate, pool["bgm_musan"], dev, thresh=0.25, top_k=180)
        print(f"Mined public-TRAIN hard negatives in {time.time()-t_m:.1f}s: fsd={len(pool['hard_bgm_fsd'])}, musan={len(pool['hard_bgm_musan'])}", flush=True)
    ema_gate = copy.deepcopy(gate).eval()

    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=3e-5)
    t0 = time.time()
    best_score = -1e9
    best_sd = None
    t50 = args.t50
    for step in range(1, args.steps + 1):
        gate.train()
        w_np, y_np, wt_np, mp_list, ts_list = sample_batch(pool, args.batch_size, t50, rng)
        mels = _batch_log_mel_torch(torch.from_numpy(w_np).to(dev))
        ys = torch.from_numpy(y_np).to(dev)
        ws = torch.from_numpy(wt_np).to(dev)
        for b in range(args.batch_size):
            if abs(mp_list[b]) > 1e-3:
                mels[b] = _pitch_warp_mel_1(mels[b], mp_list[b])
            if ts_list[b] > 1.05:
                new_t50 = int(round(t50 * ts_list[b]))
                m_st = F.interpolate(mels[b].T.unsqueeze(0), size=new_t50 * 2, mode="linear", align_corners=False).squeeze(0).T
                y_st = F.interpolate(ys[b].view(1, 1, -1), size=new_t50, mode="nearest").view(-1)
                w_st = F.interpolate(ws[b].view(1, 1, -1), size=new_t50, mode="nearest").view(-1)
                off = int(rng.integers(0, max(1, new_t50 - t50 + 1)))
                mels[b] = m_st[off * 2 : (off + t50) * 2]
                ys[b] = y_st[off : off + t50]
                ws[b] = w_st[off : off + t50]
            if rng.random() < 0.20:
                fw = int(rng.integers(1, 8))
                f0 = int(rng.integers(0, N_MELS - fw + 1))
                mels[b, :, f0 : f0 + fw] = 0.0

        opt.zero_grad()
        logits = gate(mels)
        bce = F.binary_cross_entropy_with_logits(logits, ys, reduction="none")
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            focal = torch.where(ys < 0.5, 1.0 + args.neg_focal * probs.square(), 1.0 + args.pos_focal * (1.0 - probs).square())
        loss = (bce * ws * focal).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
        opt.step()
        sched.step()
        d_eff = min(0.990, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema_gate.parameters(), gate.parameters()):
                pe.mul_(d_eff).add_(p, alpha=1.0 - d_eff)
        if step % 200 == 0:
            msg = f"step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | loss={float(loss.item()):.4f}"
            if dev_data is not None:
                ema_gate.eval()
                with torch.no_grad():
                    bgm_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy() for m in dev_data["bgm"]])
                    sp_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy()[: len(y)][y > 0] for m, y in dev_data["sp"]])
                    sg_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy()[: len(y)][y > 0] for m, y in dev_data["sing"]])
                    spoly_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy()[: len(y)][y > 0] for m, y in dev_data["sing_poly"]])
                fp50 = 100.0 * float(np.mean(bgm_ps >= 0.50))
                fp75 = 100.0 * float(np.mean(bgm_ps >= 0.75))
                sp_r = 100.0 * float(np.mean(sp_ps >= 0.35))
                sg_r = 100.0 * float(np.mean(sg_ps >= 0.35))
                spoly_r = 100.0 * float(np.mean(spoly_ps >= 0.35))
                if "vs_clean" in dev_data and "vs_0db" in dev_data:
                    with torch.no_grad():
                        vsc_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy()[: len(y)][y > 0] for m, y in dev_data["vs_clean"]])
                        vs0_ps = np.concatenate([torch.sigmoid(ema_gate(m)[0]).cpu().numpy()[: len(y)][y > 0] for m, y in dev_data["vs_0db"]])
                    vsc_r = 100.0 * float(np.mean(vsc_ps >= 0.35))
                    vs0_r = 100.0 * float(np.mean(vs0_ps >= 0.35))
                    score = 0.15 * sp_r + 0.15 * sg_r + 0.25 * spoly_r + 0.25 * vsc_r + 0.20 * vs0_r - 4.0 * fp50 - 4.0 * fp75
                    msg += f" | DEV BGM@50={fp50:4.2f}% @75={fp75:4.2f}% | Sp={sp_r:5.2f}% Sg={sg_r:5.2f}% Poly={spoly_r:5.2f}% VSc={vsc_r:5.2f}% VS0={vs0_r:5.2f}% | sc={score:.2f}"
                else:
                    score = 0.25 * sp_r + 0.25 * sg_r + 0.50 * spoly_r - 3.2 * fp50 - 3.5 * fp75
                    msg += f" | DEV BGM@50={fp50:4.2f}% @75={fp75:4.2f}% | Sp={sp_r:5.2f}% Sg={sg_r:5.2f}% PolySg={spoly_r:5.2f}% | sc={score:.2f}"
                if score > best_score:
                    best_score = score
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema_gate.state_dict().items()}
            print(msg, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    final_sd = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in ema_gate.state_dict().items()}
    torch.save({"config": cfg.__dict__, "model_state_dict": final_sd}, args.out)
    print(f"Saved VocalGate EMA checkpoint to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
