"""Shared 16 kHz mono -> 80-bin Log-Mel Spectrogram frontend (NumPy & PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

SAMPLE_RATE: int = 16000
N_FFT: int = 512
WIN_LENGTH: int = 400
HOP_LENGTH: int = 160
N_MELS: int = 80
F_MIN: float = 64.0
F_MAX: float = 7800.0
LOG_EPS: float = 1e-6
CAUSAL_LEFT_PAD: int = WIN_LENGTH - HOP_LENGTH  # 240 samples

DEFAULT_MEL_MEAN: float = -6.0
DEFAULT_MEL_STD: float = 4.0
DEFAULT_MEL_VAR: float = 4.0
DEFAULT_EMA_DECAY: float = 0.02
AGC_TARGET_RMS: float = 0.125
AGC_MIN_SPEECH_RMS: float = 0.005
AGC_MAX_GAIN: float = 10.0

NormMode = Literal["fixed", "causal", "utterance", "none"]
DenoiseMode = Literal["auto", "on", "off"]


@dataclass(frozen=True)
class RobustMelResult:
    mel: np.ndarray
    hard_non_speech: np.ndarray
    soft_non_speech: np.ndarray
    denoise_strength: float
    clip_snr_db: float
    raw_mel: np.ndarray | None = None


def normalize_speech_rms(wav: np.ndarray) -> np.ndarray:
    """Apply gentle speech-gated RMS normalization (-18 dBFS target, -46 dBFS gate)."""
    x = np.nan_to_num(np.asarray(wav, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    if rms <= AGC_MIN_SPEECH_RMS:
        return x
    gain = min(AGC_MAX_GAIN, AGC_TARGET_RMS / rms)
    if abs(gain - 1.0) < 1e-3:
        return x
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    hz_arr = np.asarray(hz, dtype=np.float64)
    mels = hz_arr / f_sp
    log_mask = hz_arr >= min_log_hz
    mels = np.where(log_mask, min_log_mel + np.log(np.maximum(hz_arr, min_log_hz) / min_log_hz) / logstep, mels)
    return float(mels) if np.ndim(hz) == 0 else mels


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mel_arr = np.asarray(mels, dtype=np.float64)
    hz = mel_arr * f_sp
    log_mask = mel_arr >= min_log_mel
    hz = np.where(log_mask, min_log_hz * np.exp(logstep * (mel_arr - min_log_mel)), hz)
    return float(hz) if np.ndim(mels) == 0 else hz


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Return Slaney-normalized Mel filterbank matrix of shape [n_mels, n_fft // 2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_min = _hz_to_mel_slaney(f_min)
    mel_max = _hz_to_mel_slaney(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    f_diff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        enorm = 2.0 / (hz_points[i + 2] - hz_points[i])
        fb[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return fb.astype(np.float32)


def build_hann_window(win_length: int = WIN_LENGTH) -> np.ndarray:
    """Return periodic Hann window of shape [win_length] matching torch.hann_window(..., periodic=True)."""
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)


def export_mel_filterbank(dtype: str = "float32") -> dict[str, object]:
    """Export precomputed Mel filterbank and Hann window for WebAudio/TS parity."""
    fb = build_mel_filterbank().astype(dtype)
    win = build_hann_window().astype(dtype)
    return {
        "sample_rate": SAMPLE_RATE,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "log_eps": LOG_EPS,
        "causal_left_pad": CAUSAL_LEFT_PAD,
        "mel_filterbank": fb.tolist(),
        "hann_window": win.tolist(),
    }


def _causal_ema_normalize_np(
    log_mel: np.ndarray,
    alpha: float = DEFAULT_EMA_DECAY,
    init_mean: float = DEFAULT_MEL_MEAN,
    init_var: float = DEFAULT_MEL_VAR,
) -> np.ndarray:
    """Apply strictly causal per-bin EMA normalization along time [T, M]."""
    t_len, n_mels = log_mel.shape
    out = np.empty_like(log_mel, dtype=np.float32)
    mean = np.full(n_mels, init_mean, dtype=np.float32)
    var = np.full(n_mels, init_var, dtype=np.float32)
    one_minus = np.float32(1.0 - alpha)
    alpha_f = np.float32(alpha)
    for t in range(t_len):
        x = log_mel[t]
        delta = x - mean
        mean = one_minus * mean + alpha_f * x
        var = one_minus * var + alpha_f * (delta * (x - mean))
        out[t] = (x - mean) / np.sqrt(np.maximum(var, 1e-4))
    return out


def extract_log_mel_np(
    audio: np.ndarray,
    norm: NormMode = "fixed",
    causal: bool = True,
) -> np.ndarray:
    """Compute [T_10ms, 80] Log-Mel spectrogram from 16 kHz mono float waveform in NumPy."""
    wav = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if wav.size == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)

    if causal:
        padded = np.pad(wav, (CAUSAL_LEFT_PAD, 0), mode="constant")
    else:
        padded = np.pad(wav, (N_FFT // 2, N_FFT // 2), mode="constant")

    if padded.shape[0] < WIN_LENGTH:
        return np.zeros((0, N_MELS), dtype=np.float32)

    n_frames = 1 + (padded.shape[0] - WIN_LENGTH) // HOP_LENGTH
    if n_frames <= 0:
        return np.zeros((0, N_MELS), dtype=np.float32)

    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, WIN_LENGTH),
        strides=(HOP_LENGTH * stride, stride),
    ).copy()

    window = build_hann_window(WIN_LENGTH)
    frames *= window[None, :]

    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel_fb = build_mel_filterbank()
    mel = power @ mel_fb.T
    log_mel = np.log(np.maximum(mel, 0.0) + LOG_EPS).astype(np.float32)

    if norm == "none":
        return log_mel
    if norm == "fixed":
        return ((log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD).astype(np.float32)
    if norm == "utterance":
        mean = log_mel.mean(axis=0, keepdims=True)
        std = np.maximum(log_mel.std(axis=0, keepdims=True), 1e-4)
        return ((log_mel - mean) / std).astype(np.float32)
    if norm == "causal":
        return _causal_ema_normalize_np(log_mel)
    raise ValueError(f"Unsupported norm mode: {norm!r}")


def extract_log_mel_torch(
    audio: "torch.Tensor",
    norm: NormMode = "fixed",
    causal: bool = True,
):
    """Compute [B, T_10ms, 80] or [T_10ms, 80] Log-Mel spectrogram in PyTorch matching NumPy."""
    import torch
    import torch.nn.functional as F

    squeeze_batch = audio.ndim == 1
    wav = audio.unsqueeze(0) if squeeze_batch else audio
    wav = wav.to(dtype=torch.float32)
    device = wav.device

    if causal:
        padded = F.pad(wav, (CAUSAL_LEFT_PAD, 0))
    else:
        padded = F.pad(wav, (N_FFT // 2, N_FFT // 2))

    if padded.shape[-1] < WIN_LENGTH:
        empty = torch.zeros((wav.shape[0], 0, N_MELS), dtype=torch.float32, device=device)
        return empty.squeeze(0) if squeeze_batch else empty

    frames = padded.unfold(dimension=-1, size=WIN_LENGTH, step=HOP_LENGTH)  # [B, T, WIN_LENGTH]
    window = torch.from_numpy(build_hann_window(WIN_LENGTH)).to(device=device, dtype=torch.float32)
    frames = frames * window.view(1, 1, WIN_LENGTH)

    spec = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    power = spec.real.square() + spec.imag.square()
    mel_fb = torch.from_numpy(build_mel_filterbank()).to(device=device, dtype=torch.float32)
    mel = torch.matmul(power, mel_fb.t())
    log_mel = torch.log(torch.clamp(mel, min=0.0) + LOG_EPS)

    if norm == "fixed":
        out = (log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD
    elif norm == "utterance":
        mean = log_mel.mean(dim=1, keepdim=True)
        std = torch.clamp(log_mel.std(dim=1, unbiased=False, keepdim=True), min=1e-4)
        out = (log_mel - mean) / std
    elif norm == "causal":
        bsz, t_len, n_mels = log_mel.shape
        out = torch.empty_like(log_mel)
        mean = torch.full((bsz, n_mels), DEFAULT_MEL_MEAN, dtype=torch.float32, device=device)
        var = torch.full((bsz, n_mels), DEFAULT_MEL_VAR, dtype=torch.float32, device=device)
        alpha = DEFAULT_EMA_DECAY
        one_minus = 1.0 - alpha
        for t in range(t_len):
            x = log_mel[:, t, :]
            delta = x - mean
            mean = one_minus * mean + alpha * x
            var = one_minus * var + alpha * (delta * (x - mean))
            out[:, t, :] = (x - mean) / torch.sqrt(torch.clamp(var, min=1e-4))
    elif norm == "none":
        out = log_mel
    else:
        raise ValueError(f"Unsupported norm mode: {norm!r}")

    return out.squeeze(0) if squeeze_batch else out


def compute_frame_energy_db(audio: np.ndarray, frame_ms: int = 20) -> np.ndarray:
    """Compute RMS energy in dB aligned to 50 Hz (20 ms) frames."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = (SAMPLE_RATE * frame_ms) // 1000
    n_frames = wav.shape[0] // hop
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32)
    trimmed = wav[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)


def _linear_quantile(vals: np.ndarray, q: float) -> float:
    n = vals.size
    if n == 0:
        return 0.0
    s = np.sort(vals.astype(np.float64))
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _smooth_11_edge(arr: np.ndarray) -> np.ndarray:
    n = arr.size
    if n == 0:
        return arr.astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    for t in range(n):
        acc = 0.0
        for d in range(-5, 6):
            idx = 0 if t + d < 0 else (n - 1 if t + d >= n else t + d)
            acc += float(arr[idx])
        out[t] = acc / 11.0
    return out


def extract_robust_log_mel_np(
    audio: np.ndarray,
    denoise: DenoiseMode = "auto",
    norm: NormMode = "fixed",
    causal: bool = True,
) -> RobustMelResult:
    """Extract Log-Mel spectrogram with adaptive speech-band HPF + dual-floor Mel-Wiener suppressor.

    Calibrated strictly on dev splits: leaves clean studio dialogue untouched (strength == 0 in
    'auto' mode) while suppressing stationary noise and musical BGM jaw-flapping.
    """
    wav = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if wav.size == 0:
        return RobustMelResult(
            mel=np.zeros((0, N_MELS), dtype=np.float32),
            hard_non_speech=np.zeros((0,), dtype=bool),
            soft_non_speech=np.zeros((0,), dtype=bool),
            denoise_strength=0.0,
            clip_snr_db=60.0,
        )

    if denoise == "off":
        mel = extract_log_mel_np(wav, norm=norm, causal=causal)
        n50 = mel.shape[0] // 2
        return RobustMelResult(
            mel=mel,
            hard_non_speech=np.zeros((n50,), dtype=bool),
            soft_non_speech=np.zeros((n50,), dtype=bool),
            denoise_strength=0.0,
            clip_snr_db=60.0,
            raw_mel=mel if norm == "fixed" else None,
        )

    if causal:
        padded = np.pad(wav, (CAUSAL_LEFT_PAD, 0), mode="constant")
    else:
        padded = np.pad(wav, (N_FFT // 2, N_FFT // 2), mode="constant")
    if padded.shape[0] < WIN_LENGTH:
        return RobustMelResult(
            mel=np.zeros((0, N_MELS), dtype=np.float32),
            hard_non_speech=np.zeros((0,), dtype=bool),
            soft_non_speech=np.zeros((0,), dtype=bool),
            denoise_strength=0.0,
            clip_snr_db=60.0,
        )

    n_t = 1 + (padded.shape[0] - WIN_LENGTH) // HOP_LENGTH
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_t, WIN_LENGTH), strides=(HOP_LENGTH * stride, stride)
    ).copy()
    frames *= build_hann_window(WIN_LENGTH)[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    mel_fb = build_mel_filterbank()
    n_freqs = N_FFT // 2 + 1
    freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, n_freqs, dtype=np.float64)
    speech_bins = (freqs >= 250.0) & (freqs <= 3800.0)
    sub_bins = (freqs >= 40.0) & (freqs < 220.0)
    hp_mask = (np.clip((freqs - 95.0) / 75.0, 0.0, 1.0) ** 2).astype(np.float32)

    mel_min = float(_hz_to_mel_slaney(F_MIN))
    mel_max = float(_hz_to_mel_slaney(F_MAX))
    mel_centers = np.array(
        [_mel_to_hz_slaney(mel_min + (mel_max - mel_min) * (m + 1) / (N_MELS + 1)) for m in range(N_MELS)],
        dtype=np.float64,
    )
    formant_mels = (mel_centers >= 250.0) & (mel_centers <= 3600.0)
    n_formant = int(np.sum(formant_mels))
    log_n_formant = math.log(float(n_formant))

    raw_mel = (power @ mel_fb.T).astype(np.float32)
    sb_pow = np.mean(power[:, speech_bins], axis=1, dtype=np.float64)
    sub_pow = np.mean(power[:, sub_bins], axis=1, dtype=np.float64)
    p_low = _linear_quantile(sb_pow, 0.03)
    p_hi = _linear_quantile(sb_pow, 0.90)
    clip_snr_db = 10.0 * math.log10((p_hi + 1e-12) / (p_low + 1e-12))

    mel_sb = raw_mel[:, formant_mels].astype(np.float64) + 1e-12
    mel_sb_sum = np.sum(mel_sb, axis=1, keepdims=True)
    mel_p = mel_sb / mel_sb_sum
    spec_ent = (-np.sum(mel_p * np.log(mel_p), axis=1) / log_n_formant).astype(np.float32)
    sb_sub_db = (10.0 * np.log10((sb_pow + 1e-12) / (sub_pow + 1e-12))).astype(np.float32)
    sb_log = np.log(np.mean(mel_sb, axis=1) + 1e-9)
    flux_raw = np.abs(np.diff(sb_log, prepend=sb_log[0])).astype(np.float32)

    flux_sm = _smooth_11_edge(flux_raw)
    ent_sm = _smooth_11_edge(spec_ent)
    sbs_sm = _smooth_11_edge(sb_sub_db)

    sub_hard_db = -14.0
    sub_extreme_db = -24.0
    sub_bgm_10ms = (sbs_sm < sub_extreme_db) | ((sbs_sm < sub_hard_db + 1.0) & (flux_sm < 0.22))
    if denoise == "on":
        strength = 1.0
    else:
        snr_s = min(1.0, max(0.0, (25.0 - clip_snr_db) / 10.0))
        act_indices = np.where(sb_pow > (p_hi * 0.10))[0]
        if act_indices.size > 0:
            bgm_hits = sub_bgm_10ms[act_indices] | (
                (ent_sm[act_indices] < 0.36) & (flux_sm[act_indices] < 0.20)
            )
            bgm_frac = float(np.mean(bgm_hits))
        else:
            bgm_frac = 0.0
        bgm_s = 0.0 if clip_snr_db >= 28.0 else min(1.0, max(0.0, (bgm_frac - 0.35) / 0.30))
        strength = max(snr_s, bgm_s)

    if strength > 0.01:
        eff_hp = ((1.0 - strength) + strength * hp_mask).astype(np.float32)
        mel_e = ((power * eff_hp[None, :]) @ mel_fb.T).astype(np.float32)

        k_q = max(3, int(round(n_t * 0.18)))
        k_q = min(k_q, n_t)
        order = sorted(range(n_t), key=lambda t: (float(sb_pow[t]), t))[:k_q]
        n_glob = np.array([_linear_quantile(mel_e[order, b], 0.5) for b in range(N_MELS)], dtype=np.float32)

        if n_t >= 20:
            step = 10
            half_w = 40
            n_loc = np.empty_like(mel_e)
            for t0 in range(0, n_t, step):
                lo = max(0, t0 - half_w)
                hi = min(n_t, t0 + step + half_w)
                t_end = min(n_t, t0 + step)
                q_row = np.array([_linear_quantile(mel_e[lo:hi, b], 0.18) for b in range(N_MELS)], dtype=np.float32)
                n_loc[t0:t_end] = q_row[None, :]
            noise_mel = np.maximum(n_glob[None, :], 0.35 * n_loc)
        else:
            noise_mel = n_glob[None, :]

        m_sm = mel_e.copy()
        if n_t >= 3:
            m_sm[1:-1] = 0.25 * mel_e[:-2] + 0.50 * mel_e[1:-1] + 0.25 * mel_e[2:]
        gain = np.clip(1.0 - 0.90 * (noise_mel / (m_sm + 1e-12)), 0.16, 1.0).astype(np.float32)
        eff_g = ((1.0 - strength) + strength * gain).astype(np.float32)
        clean_mel = (mel_e * eff_g).astype(np.float32)

        speech_like = (~sub_bgm_10ms) & (ent_sm >= 0.36) & (ent_sm <= 0.87)
        if int(np.sum(speech_like)) >= max(5, int(0.08 * n_t)) and clip_snr_db > 3.5:
            raw_hi = _linear_quantile(np.mean(raw_mel[speech_like][:, formant_mels], axis=1), 0.90)
            cln_hi = _linear_quantile(np.mean(clean_mel[speech_like][:, formant_mels], axis=1), 0.90)
            if cln_hi > 1e-10:
                scale = min(2.8, max(1.0, max(raw_hi, 0.030) / cln_hi))
                clean_mel = (clean_mel * (1.0 + strength * (scale - 1.0))).astype(np.float32)
    else:
        clean_mel = raw_mel

    log_mel = np.log(np.maximum(clean_mel, 0.0) + LOG_EPS).astype(np.float32)
    if norm == "none":
        out_mel = log_mel
    elif norm == "fixed":
        out_mel = ((log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD).astype(np.float32)
    elif norm == "utterance":
        mean = log_mel.mean(axis=0, keepdims=True)
        std = np.maximum(log_mel.std(axis=0, keepdims=True), 1e-4)
        out_mel = ((log_mel - mean) / std).astype(np.float32)
    elif norm == "causal":
        out_mel = _causal_ema_normalize_np(log_mel)
    else:
        raise ValueError(f"Unsupported norm mode: {norm!r}")

    n50 = n_t // 2
    hard_ns = np.zeros((n50,), dtype=bool)
    soft_ns = np.zeros((n50,), dtype=bool)
    if strength > 0.1 and n50 > 0:
        sb50 = 0.5 * (sb_pow[: 2 * n50 : 2] + sb_pow[1 : 2 * n50 : 2])
        rel_db = (10.0 * np.log10((sb50 + 1e-12) / (p_low + 1e-12))).astype(np.float32)
        syl_prom = np.empty(n50, dtype=np.float32)
        for t in range(n50):
            mx = -1e9
            for d in range(-2, 3):
                idx = 0 if t + d < 0 else (n50 - 1 if t + d >= n50 else t + d)
                if rel_db[idx] > mx:
                    mx = float(rel_db[idx])
            syl_prom[t] = mx
        ent50 = 0.5 * (ent_sm[: 2 * n50 : 2] + ent_sm[1 : 2 * n50 : 2])
        flx50 = 0.5 * (flux_sm[: 2 * n50 : 2] + flux_sm[1 : 2 * n50 : 2])
        sbs50 = 0.5 * (sbs_sm[: 2 * n50 : 2] + sbs_sm[1 : 2 * n50 : 2])
        hard_ns = (
            (sbs50 < sub_extreme_db)
            | ((sbs50 < sub_hard_db) & (flx50 < 0.22))
            | ((ent50 < 0.36) & (flx50 < 0.20) & (syl_prom < 6.0))
            | ((ent50 > 0.87) & (flx50 < 0.20))
        )
        soft_ns = (
            (syl_prom < 4.0 * strength)
            | (sbs50 < sub_extreme_db + 2.0)
            | ((sbs50 < sub_hard_db + 3.0) & (flx50 < 0.22))
        )

    if strength <= 0.01 and norm == "fixed":
        raw_fixed_mel = out_mel
    else:
        raw_log_mel = np.log(np.maximum(raw_mel, 0.0) + LOG_EPS).astype(np.float32)
        raw_fixed_mel = ((raw_log_mel - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD).astype(np.float32)

    return RobustMelResult(
        mel=out_mel,
        hard_non_speech=hard_ns,
        soft_non_speech=soft_ns,
        denoise_strength=float(strength),
        clip_snr_db=float(clip_snr_db),
        raw_mel=raw_fixed_mel,
    )
