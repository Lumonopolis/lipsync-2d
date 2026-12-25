"""Benchmark lipsync-2d adaptive BGM/noise suppression on strictly disjoint dev & held-out test splits.

Evaluates:
- Full 90-speaker clean TIMIT test split (zero regression check vs v0.1.0)
- Strictly disjoint 30-speaker dev split + dev BGM (pink HVAC, flute, tuba)
- Strictly disjoint 60-speaker held-out test split + disjoint test BGM (drums, trumpet, viola, cafe ambient)
  across +10 dB, +5 dB, 0 dB SNR and pure BGM / noise-only jaw-flap FP.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

from eval.bench_timit_rhubarb import RHUBARB_TO_IDX, phonetic_detail_to_50hz_labels
from eval.metrics import evaluate_predictions
from lipsync_2d.decode import apply_noise_aware_silence_prior, decode_cues
from lipsync_2d.features import (
    SAMPLE_RATE,
    DenoiseMode,
    compute_frame_energy_db,
    extract_robust_log_mel_np,
    normalize_speech_rms,
)


def _load_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if sr != SAMPLE_RATE:
        g = int(np.gcd(sr, SAMPLE_RATE))
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x


def _make_colored_bed(n: int, slope: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n).astype(np.float64)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    H = 1.0 / np.maximum(f, 40.0) ** slope
    H[0] = 0.0
    y = np.fft.irfft(W * H, n=n).astype(np.float32)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def _mix_snr(speech: np.ndarray, noise_src: np.ndarray, snr_db: float, offset: int) -> np.ndarray:
    n = len(speech)
    sp_rms = float(np.sqrt(np.mean(speech ** 2))) + 1e-12
    buf = np.resize(np.roll(noise_src, -offset), n).astype(np.float32)
    ns_rms = float(np.sqrt(np.mean(buf ** 2))) + 1e-12
    target_ns = sp_rms * (10.0 ** (-snr_db / 20.0))
    y = speech + buf * (target_ns / ns_rms)
    pk = float(np.max(np.abs(y)))
    if pk > 0.98:
        y = y * (0.98 / pk)
    return y.astype(np.float32)


def _run_model(sess: ort.InferenceSession, wav: np.ndarray, n_frames: int, denoise: DenoiseMode) -> np.ndarray:
    w = normalize_speech_rms(wav)
    robust = extract_robust_log_mel_np(w, denoise=denoise, norm="fixed", causal=True)
    _, r9_logits, _ = sess.run(None, {"mel": robust.mel[None, :, :].astype(np.float32)})
    logits = r9_logits[0][:n_frames]
    adj = apply_noise_aware_silence_prior(
        logits,
        denoise_strength=robust.denoise_strength,
        soft_non_speech=robust.soft_non_speech[: len(logits)],
    )
    ex = np.exp(adj - np.max(adj, axis=-1, keepdims=True))
    probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-8)
    rms_db = compute_frame_energy_db(w, frame_ms=20)[: len(probs)]
    cues = decode_cues(
        probs,
        audio_rms_db=rms_db,
        hard_non_speech=robust.hard_non_speech[: len(probs)],
        denoise_strength=robust.denoise_strength,
    )
    pred = np.zeros(n_frames, dtype=np.int64)
    for c in cues:
        f0 = max(0, int(round(c.start * 50.0)))
        f1 = min(n_frames, int(round(c.end * 50.0)))
        pred[f0:f1] = RHUBARB_TO_IDX[c.value]
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate noisy/BGM dialogue robustness on disjoint TIMIT + OpenAIR splits.")
    parser.add_argument("--onnx", type=Path, default=None)
    parser.add_argument(
        "--openair-dir",
        type=Path,
        default=Path(os.environ["LIPSYNC_OPENAIR_DIR"]) if os.environ.get("LIPSYNC_OPENAIR_DIR") else None,
        help="Directory containing OpenAIR anechoic instrument WAVs (flute_music, tuba_music, drums, trumpet, viola).",
    )
    parser.add_argument("--out", type=Path, default=Path("eval/results_noisy_bgm.json"))
    args = parser.parse_args()
    if args.openair_dir is None or not args.openair_dir.is_dir():
        parser.error("Provide --openair-dir (or set LIPSYNC_OPENAIR_DIR) pointing to OpenAIR anechoic WAVs.")

    onnx_path = args.onnx or Path(
        hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_offline_fp16.onnx", repo_type="model")
    )
    timit_path = hf_hub_download("kylelovesllms/timit_asr", "data/test-00000-of-00001.parquet", repo_type="dataset")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tbl = pq.read_table(timit_path, columns=["audio", "phonetic_detail", "speaker_sex", "speaker_id"])

    sexes = tbl["speaker_sex"].to_pylist()
    spk_ids = tbl["speaker_id"].to_pylist()
    m_idx, f_idx, seen = [], [], set()
    for i, (sex, spk) in enumerate(zip(sexes, spk_ids)):
        if spk in seen:
            continue
        if sex == "M" and len(m_idx) < 45:
            m_idx.append(i)
            seen.add(spk)
        elif sex == "F" and len(f_idx) < 45:
            f_idx.append(i)
            seen.add(spk)

    dev_indices = m_idx[:15] + f_idx[:15]
    test_indices = m_idx[15:45] + f_idx[15:45]
    all_indices = m_idx + f_idx

    def load_utts(indices: list[int]):
        out = []
        pad_s = int(0.4 * SAMPLE_RATE)
        for idx in indices:
            au = tbl["audio"][idx].as_py()
            pd = tbl["phonetic_detail"][idx].as_py()
            wav, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if sr != SAMPLE_RATE:
                g = int(np.gcd(sr, SAMPLE_RATE))
                wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
            yt = phonetic_detail_to_50hz_labels(pd, len(wav), SAMPLE_RATE)
            wav_pad = np.concatenate([np.zeros(pad_s, dtype=np.float32), wav, np.zeros(pad_s, dtype=np.float32)])
            y_pad = np.concatenate([np.zeros(20, dtype=np.int64), yt, np.zeros(20, dtype=np.int64)])
            out.append((wav_pad, y_pad, wav, yt))
        return out

    dev_utts = load_utts(dev_indices)
    test_utts = load_utts(test_indices)
    all_utts = load_utts(all_indices)

    dev_bgm = {
        "pink_hvac": _make_colored_bed(SAMPLE_RATE * 15, 0.55, 101),
        "flute_music": _load_16k(args.openair_dir / "flute_music.wav"),
        "tuba_music": _load_16k(args.openair_dir / "tuba_music.wav"),
    }
    test_bgm = {
        "cafe_ambient": _make_colored_bed(SAMPLE_RATE * 15, 0.35, 202),
        "drums": _load_16k(args.openair_dir / "drums.wav"),
        "trumpet": _load_16k(args.openair_dir / "trumpet.wav"),
        "viola": _load_16k(args.openair_dir / "viola.wav"),
    }

    def eval_split(utts, bgm: dict[str, np.ndarray], mode: DenoiseMode) -> dict[str, Any]:
        tc, pc = [], []
        for _, _, wav, yt in utts:
            tc.append(yt)
            pc.append(_run_model(sess, wav, len(yt), mode))
        clean_res = evaluate_predictions(np.concatenate(tc), np.concatenate(pc), r9_true_seqs=tc, r9_pred_seqs=pc)

        snr_reports: dict[str, Any] = {}
        keys = list(bgm.keys())
        for snr_db in (10.0, 5.0, 0.0):
            tn, pn = [], []
            for i, (wav_pad, y_pad, _, _) in enumerate(utts):
                nk = keys[i % len(keys)]
                mixed = _mix_snr(wav_pad, bgm[nk], snr_db, i * 4000 + int(snr_db * 300))
                tn.append(y_pad)
                pn.append(_run_model(sess, mixed, len(y_pad), mode))
            snr_reports[f"snr_{int(snr_db)}db"] = evaluate_predictions(
                np.concatenate(tn), np.concatenate(pn), r9_true_seqs=tn, r9_pred_seqs=pn
            )

        pure_bgm_fp: dict[str, float] = {}
        for nk, src in bgm.items():
            seg = src[: SAMPLE_RATE * 3].copy()
            seg = seg * (0.125 / (float(np.sqrt(np.mean(seg ** 2))) + 1e-12))
            pr = _run_model(sess, seg, 150, mode)
            pure_bgm_fp[nk] = round(100.0 * float(np.mean(pr != 0)), 2)

        return {
            "clean": clean_res,
            **snr_reports,
            "pure_bgm_jaw_flap_fp_pct": pure_bgm_fp,
            "pure_bgm_mean_fp_pct": round(float(np.mean(list(pure_bgm_fp.values()))), 2),
        }

    # Full 90-speaker clean regression check
    clean90: dict[str, Any] = {}
    for mode in ("off", "auto"):
        tc, pc = [], []
        for _, _, wav, yt in all_utts:
            tc.append(yt)
            pc.append(_run_model(sess, wav, len(yt), mode))
        clean90[mode] = evaluate_predictions(np.concatenate(tc), np.concatenate(pc), r9_true_seqs=tc, r9_pred_seqs=pc)

    report = {
        "model": onnx_path.name,
        "clean_timit_90spk": clean90,
        "dev_30spk": {
            "off": eval_split(dev_utts, dev_bgm, "off"),
            "auto": eval_split(dev_utts, dev_bgm, "auto"),
            "on": eval_split(dev_utts, dev_bgm, "on"),
        },
        "test_60spk_heldout": {
            "off": eval_split(test_utts, test_bgm, "off"),
            "auto": eval_split(test_utts, test_bgm, "auto"),
            "on": eval_split(test_utts, test_bgm, "on"),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact summary printout
    def summ(d):
        return {
            "clean_f1": round(d["clean"]["rhubarb9_macro_f1"], 4),
            "clean_sil": d["clean"]["silence_fp_jaw_flap_pct"],
            "10dB_f1": round(d["snr_10db"]["rhubarb9_macro_f1"], 4),
            "10dB_sil": d["snr_10db"]["silence_fp_jaw_flap_pct"],
            "5dB_f1": round(d["snr_5db"]["rhubarb9_macro_f1"], 4),
            "5dB_sil": d["snr_5db"]["silence_fp_jaw_flap_pct"],
            "5dB_mae": d["snr_5db"]["boundary_onset_mae_ms"],
            "0dB_f1": round(d["snr_0db"]["rhubarb9_macro_f1"], 4),
            "0dB_sil": d["snr_0db"]["silence_fp_jaw_flap_pct"],
            "pure_bgm": d["pure_bgm_jaw_flap_fp_pct"],
            "pure_bgm_mean": d["pure_bgm_mean_fp_pct"],
        }

    print(
        json.dumps(
            {
                "clean90_off_f1": round(clean90["off"]["rhubarb9_macro_f1"], 4),
                "clean90_auto_f1": round(clean90["auto"]["rhubarb9_macro_f1"], 4),
                "dev_off": summ(report["dev_30spk"]["off"]),
                "dev_auto": summ(report["dev_30spk"]["auto"]),
                "dev_on": summ(report["dev_30spk"]["on"]),
                "test_off": summ(report["test_60spk_heldout"]["off"]),
                "test_auto": summ(report["test_60spk_heldout"]["auto"]),
                "test_on": summ(report["test_60spk_heldout"]["on"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
