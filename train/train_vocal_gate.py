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
    extract_log_mel_np,
    normalize_speech_rms,
)
from lipsync_2d.model import VocalGate, VocalGateConfig

HANN_T = torch.from_numpy(build_hann_window(WIN_LENGTH))
MEL_FB_T = torch.from_numpy(build_mel_filterbank())


def _rms_np(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x, dtype=np.float64)) + 1e-12)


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
    t = np.arange(target_len, dtype=np.float32) / SAMPLE_RATE
    kind = rng.random()
    y = np.zeros(target_len, dtype=np.float32)
    if kind < 0.45:
        f0 = float(rng.uniform(110.0, 390.0))
        chord = [1.0, 1.25, 1.5, 2.0] if rng.random() < 0.5 else [1.0, 1.2, 1.5, 1.875]
        for mult in chord:
            ph = 2.0 * np.pi * (f0 * mult) * t
            for h in range(1, 7):
                y += (0.55 / h) * np.sin(h * ph + float(rng.uniform(0.0, 6.28)))
        y *= (0.75 + 0.25 * np.sin(2.0 * np.pi * float(rng.uniform(1.0, 6.0)) * t)).astype(np.float32)
    elif kind < 0.80:
        notes = int(rng.integers(4, 12))
        seg_len = max(1, target_len // notes)
        phase = 0.0
        for ni in range(notes):
            s0 = ni * seg_len
            s1 = target_len if ni == notes - 1 else min(target_len, (ni + 1) * seg_len)
            tn = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
            f0 = float(rng.uniform(160.0, 680.0))
            bend = float(rng.uniform(-0.18, 0.25)) if rng.random() < 0.6 else 0.0
            f_inst = f0 * (1.0 + bend * (tn / max(0.05, len(tn) / SAMPLE_RATE)))
            vib = 1.0 + 0.015 * np.sin(2.0 * np.pi * float(rng.uniform(4.5, 6.5)) * tn)
            ph = phase + np.cumsum(2.0 * np.pi * (f_inst * vib) / SAMPLE_RATE)
            phase = float(ph[-1]) if len(ph) else phase
            sig = sum((1.0 / h) * np.sin(h * ph) for h in range(1, 8))
            y[s0:s1] = (np.tanh(float(rng.uniform(1.5, 4.5)) * sig) * np.exp(-float(rng.uniform(0.5, 3.0)) * tn)).astype(np.float32)
    else:
        notes = int(rng.integers(8, 22))
        seg_len = max(1, target_len // notes)
        root = float(rng.uniform(130.0, 440.0))
        ratios = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
        for ni in range(notes):
            s0 = ni * seg_len
            s1 = min(target_len, s0 + int(seg_len * 1.8))
            tn = np.arange(s1 - s0, dtype=np.float32) / SAMPLE_RATE
            f = root * ratios[int(rng.integers(0, len(ratios)))]
            sig = np.sin(2.0 * np.pi * f * tn) + 0.45 * np.sin(4.0 * np.pi * f * tn) + 0.20 * np.sin(6.0 * np.pi * f * tn)
            y[s0:s1] += (sig * np.exp(-float(rng.uniform(2.5, 7.5)) * tn)).astype(np.float32)
    return (y * (0.125 / _rms_np(y))).astype(np.float32)


def _batch_log_mel_torch(wavs: torch.Tensor) -> torch.Tensor:
    padded = F.pad(wavs, (CAUSAL_LEFT_PAD, 0))
    frames = padded.unfold(dimension=-1, size=WIN_LENGTH, step=HOP_LENGTH) * HANN_T.view(1, 1, WIN_LENGTH)
    spec = torch.fft.rfft(frames, n=N_FFT, dim=-1)
    power = spec.real.square() + spec.imag.square()
    mel = torch.matmul(power, MEL_FB_T.t())
    return (torch.log(torch.clamp(mel, min=0.0) + LOG_EPS) - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD


def _make_bgm_bed(pool: dict, target_len: int, rng: np.random.Generator) -> np.ndarray:
    r = rng.random()
    if r < 0.35:
        bed = _crop_or_tile(pool["bgm_musan"][int(rng.integers(0, len(pool["bgm_musan"])))].astype(np.float32), target_len, rng)
    elif r < 0.72:
        bed = _crop_or_tile(pool["bgm_fsd"][int(rng.integers(0, len(pool["bgm_fsd"])))].astype(np.float32), target_len, rng)
    elif r < 0.90:
        a = _crop_or_tile(pool["bgm_musan"][int(rng.integers(0, len(pool["bgm_musan"])))].astype(np.float32), target_len, rng)
        b = _crop_or_tile(pool["bgm_fsd"][int(rng.integers(0, len(pool["bgm_fsd"])))].astype(np.float32), target_len, rng)
        w = float(rng.uniform(0.3, 0.7))
        bed = w * a + (1.0 - w) * b
    else:
        bed = _make_hard_synth_bed(target_len, rng)
    return (bed * (0.125 / _rms_np(bed))).astype(np.float32)


def sample_batch(pool: dict, batch_size: int, t50: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_samples = t50 * 320
    wavs = np.zeros((batch_size, target_samples), dtype=np.float32)
    ys = np.zeros((batch_size, t50), dtype=np.float32)
    weights = np.ones((batch_size, t50), dtype=np.float32)

    for b in range(batch_size):
        mode = rng.random()
        if mode < 0.34:
            bed = _make_bgm_bed(pool, target_samples, rng)
            if rng.random() < 0.25:
                bed, _ = _pitch_shift_wav_and_mask(bed, np.zeros(t50, dtype=np.float32), float(rng.uniform(-4.0, 4.0)))
                bed = _crop_or_tile(bed, target_samples, rng)
            wavs[b] = np.clip(bed * (10.0 ** (float(rng.uniform(-16.0, 5.0)) / 20.0)), -1.0, 1.0)
            weights[b] = 1.45
        elif mode < 0.40:
            bed = _crop_or_tile(pool["env_neg"][int(rng.integers(0, len(pool["env_neg"])))].astype(np.float32), target_samples, rng) if rng.random() < 0.55 else _make_colored_noise(target_samples, rng)
            wavs[b] = np.clip(bed * (10.0 ** (float(rng.uniform(-26.0, 3.0)) / 20.0)), -1.0, 1.0)
            weights[b] = 1.30
        elif mode < 0.58:
            is_sing = rng.random() < 0.55
            src = pool["singing_clips"] if is_sing else pool["speech_clips"]
            vw, vy = src[int(rng.integers(0, len(src)))]
            vw, vy = vw.astype(np.float32), vy.astype(np.float32)
            if rng.random() < 0.35:
                vw, vy = _pitch_shift_wav_and_mask(vw, vy, float(rng.uniform(-3.0, 6.5 if is_sing else 5.5)))
            n_f = min(t50, len(vy), len(vw) // 320)
            off_f = int(rng.integers(0, max(1, t50 - n_f + 1))) if n_f < t50 else 0
            s0 = int(rng.integers(0, max(1, len(vy) - n_f + 1))) if n_f == t50 else 0
            wavs[b, off_f * 320 : (off_f + n_f) * 320] = vw[s0 * 320 : (s0 + n_f) * 320]
            ys[b, off_f : off_f + n_f] = vy[s0 : s0 + n_f]
            wavs[b] = np.clip(wavs[b] * (10.0 ** (float(rng.uniform(-16.0, 4.0)) / 20.0)), -1.0, 1.0)
            weights[b] = np.where(ys[b] > 0.5, 1.65 if is_sing else 1.45, 1.0)
        else:
            bed = _make_bgm_bed(pool, target_samples, rng) if rng.random() < 0.70 else _make_colored_noise(target_samples, rng)
            is_sing = rng.random() < 0.52
            src = pool["singing_clips"] if is_sing else pool["speech_clips"]
            vw, vy = src[int(rng.integers(0, len(src)))]
            vw, vy = vw.astype(np.float32), vy.astype(np.float32)
            if rng.random() < 0.35:
                vw, vy = _pitch_shift_wav_and_mask(vw, vy, float(rng.uniform(-2.0, 6.5 if is_sing else 5.0)))
            max_f = min(len(vy), len(vw) // 320)
            use_f = min(max_f, int(rng.integers(min(max_f, 70), min(max_f, t50 - 30) + 1))) if max_f > 70 else max_f
            s0 = int(rng.integers(0, max(1, max_f - use_f + 1)))
            off_f = int(rng.integers(0, max(1, t50 - use_f + 1)))
            voc_buf = np.zeros(target_samples, dtype=np.float32)
            voc_seg = vw[s0 * 320 : (s0 + use_f) * 320]
            voc_buf[off_f * 320 : (off_f + use_f) * 320] = voc_seg
            ys[b, off_f : off_f + use_f] = vy[s0 : s0 + use_f]
            snr_db = float(rng.uniform(-3.0, 14.0))
            bed_scaled = bed * (_rms_np(voc_seg) * (10.0 ** (-snr_db / 20.0)) / _rms_np(bed))
            wavs[b] = np.clip(normalize_speech_rms(voc_buf + bed_scaled) * (10.0 ** (float(rng.uniform(-6.0, 4.0)) / 20.0)), -1.0, 1.0)
            weights[b] = np.where(ys[b] > 0.5, 1.75 if is_sing else 1.55, 1.35)
        for t in range(1, t50):
            if ys[b, t] > 0.5 and ys[b, t - 1] < 0.5:
                weights[b, t : min(t50, t + 4)] = np.maximum(weights[b, t : min(t50, t + 4)], 1.90)

    return _batch_log_mel_torch(torch.from_numpy(wavs)), torch.from_numpy(ys), torch.from_numpy(weights)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train standalone causal ConvNeXt-TCN VocalGate on CPU.")
    ap.add_argument("--train-pool", type=Path, required=True, help="Pickle containing disjoint speech/singing/BGM/env pools")
    ap.add_argument("--out", type=Path, required=True, help="Output .pt checkpoint path")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3.2e-3)
    ap.add_argument("--seed", type=int, default=3031)
    ap.add_argument("--init-from", type=Path, default=None, help="Optional checkpoint for warm-start fine-tuning")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pool = pickle.load(args.train_pool.open("rb"))
    cfg = VocalGateConfig()
    gate = VocalGate(cfg)
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        gate.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
    ema_gate = copy.deepcopy(gate).eval()

    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        gate.train()
        mels, ys, ws = sample_batch(pool, args.batch_size, 256, rng)
        opt.zero_grad()
        logits = gate(mels)
        bce = F.binary_cross_entropy_with_logits(logits, ys, reduction="none")
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            asl = torch.where(ys < 0.5, 1.0 + 2.2 * probs.square(), torch.ones_like(probs))
        loss = (bce * ws * asl).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 2.0)
        opt.step()
        sched.step()
        d_eff = min(0.992, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for pe, p in zip(ema_gate.parameters(), gate.parameters()):
                pe.mul_(d_eff).add_(p, alpha=1.0 - d_eff)
        if step % 200 == 0:
            print(f"step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | loss={float(loss.item()):.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "model_state_dict": {k: v.detach().cpu().clone() for k, v in ema_gate.state_dict().items()}}, args.out)
    print(f"Saved VocalGate EMA checkpoint to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
