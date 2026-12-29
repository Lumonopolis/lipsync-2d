"""Phase 2: Fine-tune lipsync-2d v0.5 on 7-lang speech + CC-BY-4.0 singing (lem-singing-corpus + VocalSet).

Strictly zero NC-tainted data:
  - Speech backbone: existing CC0/CC-BY shards in Lumonopolis/lipsync-2d-staging (excluding jsut)
  - Singing 1: wik-wav/lem-singing-corpus (utau config, CC-BY-4.0, hand-reviewed EN+JA phone boundaries)
  - Singing 2: VocalSet 1.1 (Zenodo 1442513, CC-BY-4.0, 20 real singers, singer-disjoint 14/2/4 split)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from eval.metrics import benchmark_onnx_model, evaluate_predictions
from lipsync_2d.export_onnx import export_all_variants, write_hf_model_config
from lipsync_2d.features import SAMPLE_RATE, compute_frame_energy_db, extract_log_mel_np, normalize_speech_rms
from lipsync_2d.model import LipSyncStudent, ModelConfig, count_parameters
from lipsync_2d.numpy_infer import export_npz_weights
from lipsync_2d.visemes import (
    ANIME6_TO_ID,
    ANIME_VOWELS,
    OCULUS_VISEMES,
    RHUBARB_SHAPES,
    RHUBARB_TO_ANIME_VOWEL,
    VISEME15_MOUTH_CURVES,
)
from train.train_student import (
    _compute_class_weights,
    _focal_ce_loss,
    _kl_distill_loss,
    _predict_dataset,
    apply_spec_augment,
    collate_utterances,
    load_shards,
    pitch_warp_mel,
)

# Deterministic phoneme -> (viseme15_idx, rhubarb9_idx) matching visemes.py
# Covers all 63 EN and 52 JA tokens audited in wik-wav/lem-singing-corpus (utau train+val).
_LEM_PH_MAP: dict[str, tuple[int, int]] = {
    "SP": (0, 0), "AP": (0, 0), "sil": (0, 0), "pau": (0, 0), "br": (0, 0), "cl": (0, 0),
    "q": (0, 0), "R": (0, 0), "asp": (0, 0), "exh": (0, 0), "cr": (0, 0), "vf": (0, 0),
    "p": (1, 1), "b": (1, 1), "m": (1, 1), "bp": (1, 1), "mm": (1, 1),
    "py": (1, 1), "by": (1, 1), "my": (1, 1),
    "f": (2, 7), "v": (2, 7), "fy": (2, 7), "vy": (2, 7),
    "th": (3, 2), "dh": (3, 2),
    "t": (4, 2), "d": (4, 2), "dx": (4, 2), "ty": (4, 2), "dy": (4, 2),
    "k": (5, 2), "g": (5, 2), "ng": (5, 2), "nng": (5, 2), "hh": (5, 2), "h": (5, 2),
    "N": (5, 2), "xn": (5, 2), "ky": (5, 2), "gy": (5, 2), "hy": (5, 2),
    "ch": (6, 2), "jh": (6, 2), "sh": (6, 2), "zh": (6, 2), "sy": (6, 2), "zy": (6, 2), "cy": (6, 2), "j": (6, 2),
    "s": (7, 2), "z": (7, 2), "ts": (7, 2), "dz": (7, 2),
    "n": (8, 2), "nn": (8, 2), "ny": (8, 2),
    "l": (8, 8), "ld": (8, 8), "lo": (8, 8), "vle": (8, 8), "ry": (8, 2),
    "r": (9, 5), "rr": (9, 5),
    "a": (10, 4), "aa": (10, 4), "ae": (10, 4), "ay": (10, 4), "aw": (10, 4),
    "e": (11, 3), "eh": (11, 3), "ah": (11, 3), "ax": (11, 3), "er": (11, 3), "ey": (11, 3),
    "i": (12, 2), "ih": (12, 2), "iy": (12, 2), "y": (12, 2),
    "o": (13, 5), "ao": (13, 5), "ow": (13, 5), "oy": (13, 5),
    "u": (14, 6), "uw": (14, 6), "uh": (14, 6), "w": (14, 6),
}

_VOCALSET_VOWEL_MAP: dict[str, tuple[int, int]] = {
    "a": (10, 4),
    "e": (11, 3),
    "i": (12, 2),
    "o": (13, 5),
    "u": (14, 6),
}

_VOCALSET_TEST_SINGERS = frozenset({"female8", "female9", "male10", "male11"})
_VOCALSET_VAL_SINGERS = frozenset({"female7", "male9"})
_VOCALSET_EXCLUDED_TECHS = ("spoken", "lip_trill", "inhaled", "excerpts")


def _resample_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        g = int(np.gcd(sr, SAMPLE_RATE))
        arr = resample_poly(arr, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return arr


def _onehot_smooth(indices: np.ndarray, n_classes: int, eps: float = 0.03) -> np.ndarray:
    t_len = len(indices)
    out = np.full((t_len, n_classes), eps / max(1, n_classes - 1), dtype=np.float32)
    out[np.arange(t_len), indices] = 1.0 - eps
    return out


def build_lem_singing_utterances(cache_dir: Path, max_train_takes: int = 4500) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load wik-wav/lem-singing-corpus (CC-BY-4.0) with official val + recording_key-disjoint test."""
    val_pq = hf_hub_download("wik-wav/lem-singing-corpus", "utau/validation-00000-of-00001.parquet", repo_type="dataset")
    train_pq = hf_hub_download("wik-wav/lem-singing-corpus", "utau/train-00000-of-00001.parquet", repo_type="dataset")

    def _convert_row(row: dict[str, Any], split_name: str) -> dict[str, Any] | None:
        raw_bytes = row["audio"]["bytes"] if isinstance(row["audio"], dict) else None
        if not raw_bytes:
            return None
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        wav = normalize_speech_rms(_resample_16k(wav, sr))
        mel = extract_log_mel_np(wav, norm="fixed", causal=True)
        t50 = mel.shape[0] // 2
        if t50 < 4:
            return None
        mel = mel[: t50 * 2]
        v15_idx = np.zeros(t50, dtype=np.int64)
        r9_idx = np.zeros(t50, dtype=np.int64)
        t_cur = 0.0
        row_lang = str(row["language"])
        for ph, dur_s in zip(row["ph_seq"].split(), (float(x) for x in row["ph_dur"].split())):
            parts = ph.split("/")
            ph_lang = parts[0] if len(parts) > 1 else row_lang
            key = parts[-1].rstrip("012")
            if key == "r" and ph_lang == "ja":
                vi, ri = (8, 2)  # Japanese alveolar tap /ɾ/ -> nn/B (matches visemes.py)
            else:
                vi, ri = _LEM_PH_MAP.get(key, _LEM_PH_MAP.get(key.lower(), (4, 2)))
            i0 = max(0, min(t50, int(round(t_cur * 50.0))))
            i1 = max(0, min(t50, int(round((t_cur + dur_s) * 50.0))))
            if i1 > i0:
                v15_idx[i0:i1] = vi
                r9_idx[i0:i1] = ri
            t_cur += dur_s
        v15_probs = _onehot_smooth(v15_idx, len(OCULUS_VISEMES), eps=0.02)
        r9_probs = _onehot_smooth(r9_idx, len(RHUBARB_SHAPES), eps=0.02)
        curves = (v15_probs @ VISEME15_MOUTH_CURVES).astype(np.float32)
        lang_tag = f"sing_{row['language']}"
        return {
            "mel": mel.astype(np.float16),
            "v15_probs": v15_probs.astype(np.float16),
            "r9_probs": r9_probs.astype(np.float16),
            "curves": curves.astype(np.float16),
            "lang": lang_tag,
            "speaker_id": f"lem_{row['speaker']}",
            "recording_key": str(row.get("recording_key", "")),
            "split": split_name,
        }

    official_val_utts: list[dict[str, Any]] = []
    for row in pq.read_table(val_pq).to_pylist():
        rec = _convert_row(row, "val")
        if rec is not None:
            official_val_utts.append(rec)

    # Read train parquet in batches and partition strictly by recording_key hash (zero phrase leakage!)
    pf = pq.ParquetFile(train_pq)
    train_en, train_ja, test_key_utts = [], [], []
    per_lang_cap = max_train_takes // 2
    test_en_cap, test_ja_cap = 100, 100
    n_test_en = n_test_ja = 0

    for batch in pf.iter_batches(batch_size=256, columns=["audio", "language", "speaker", "recording_key", "ph_seq", "ph_dur"]):
        for row in batch.to_pylist():
            lang = str(row["language"])
            rkey = f"{lang}:{row['recording_key']}"
            bucket = int(hashlib.sha1(rkey.encode()).hexdigest()[:8], 16) % 20
            if bucket == 0:
                if lang == "en" and n_test_en < test_en_cap:
                    rec = _convert_row(row, "test")
                    if rec is not None:
                        test_key_utts.append(rec)
                        n_test_en += 1
                elif lang == "ja" and n_test_ja < test_ja_cap:
                    rec = _convert_row(row, "test")
                    if rec is not None:
                        test_key_utts.append(rec)
                        n_test_ja += 1
            else:
                if lang == "en" and len(train_en) < per_lang_cap:
                    rec = _convert_row(row, "train")
                    if rec is not None:
                        train_en.append(rec)
                elif lang == "ja" and len(train_ja) < per_lang_cap:
                    rec = _convert_row(row, "train")
                    if rec is not None:
                        train_ja.append(rec)
        if len(train_en) >= per_lang_cap and len(train_ja) >= per_lang_cap and n_test_en >= test_en_cap and n_test_ja >= test_ja_cap:
            break

    print(
        f"[lem] train_en={len(train_en)} train_ja={len(train_ja)} official_val={len(official_val_utts)} key_disjoint_test={len(test_key_utts)}",
        flush=True,
    )
    return train_en + train_ja, official_val_utts, test_key_utts, official_val_utts


def build_vocalset_utterances(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Download Zenodo 1442513 VocalSet11.zip (CC-BY-4.0, 20 real singers) with strict 14/2/4 singer split."""
    zip_path = cache_dir / "VocalSet11.zip"
    if not zip_path.exists():
        print("[vocalset] Downloading VocalSet11.zip from Zenodo 1442513 (CC-BY-4.0)...", flush=True)
        url = "https://zenodo.org/records/1442513/files/VocalSet11.zip?download=1"
        req = urllib.request.Request(url, headers={"User-Agent": "lipsync-2d-v05-train/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r, zip_path.open("wb") as fout:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        print(f"[vocalset] Downloaded {zip_path.stat().st_size / 1e6:.1f} MB", flush=True)

    train_u, val_u, test_u = [], [], []
    vowel_re = re.compile(r"_([aeiou])\.wav$", re.IGNORECASE)
    singer_re = re.compile(r"(female\d+|male\d+)", re.IGNORECASE)

    with zipfile.ZipFile(zip_path, "r") as zf:
        wav_names = [n for n in zf.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n]
        for name in wav_names:
            low = name.lower()
            if any(ex in low for ex in _VOCALSET_EXCLUDED_TECHS):
                continue
            m_v = vowel_re.search(low)
            m_s = singer_re.search(low)
            if not m_v or not m_s:
                continue
            vowel = m_v.group(1).lower()
            singer = m_s.group(1).lower()
            vi, ri = _VOCALSET_VOWEL_MAP[vowel]
            try:
                wav, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float32")
            except Exception:
                continue
            wav = normalize_speech_rms(_resample_16k(wav, sr))
            if len(wav) < SAMPLE_RATE // 4:
                continue
            # Cap extremely long 25s scales into <=10s chunks to keep batch padding lean
            max_samples = SAMPLE_RATE * 10
            if len(wav) > max_samples:
                wav = wav[:max_samples]
            mel = extract_log_mel_np(wav, norm="fixed", causal=True)
            rms_db = compute_frame_energy_db(wav, frame_ms=20)
            t50 = min(mel.shape[0] // 2, len(rms_db))
            if t50 < 8:
                continue
            mel = mel[: t50 * 2]
            rms_db = rms_db[:t50]
            # Adaptive energy gate relative to peak sung energy (-28 dB below peak or < -46 dBFS -> silence X)
            peak_db = float(np.percentile(rms_db, 95)) if len(rms_db) else -60.0
            sil_thresh = max(-48.0, peak_db - 28.0)
            active = rms_db >= sil_thresh
            if int(np.sum(active)) < 4:
                continue
            v15_idx = np.where(active, vi, 0)
            r9_idx = np.where(active, ri, 0)
            v15_probs = _onehot_smooth(v15_idx, len(OCULUS_VISEMES), eps=0.02)
            r9_probs = _onehot_smooth(r9_idx, len(RHUBARB_SHAPES), eps=0.02)
            curves = (v15_probs @ VISEME15_MOUTH_CURVES).astype(np.float32)

            split_name = "test" if singer in _VOCALSET_TEST_SINGERS else ("val" if singer in _VOCALSET_VAL_SINGERS else "train")
            rec = {
                "mel": mel.astype(np.float16),
                "v15_probs": v15_probs.astype(np.float16),
                "r9_probs": r9_probs.astype(np.float16),
                "curves": curves.astype(np.float16),
                "lang": "sing_vocalset",
                "speaker_id": f"vs_{singer}",
                "member_name": name,
                "split": split_name,
            }
            if split_name == "test":
                test_u.append(rec)
            elif split_name == "val":
                val_u.append(rec)
            else:
                train_u.append(rec)

    print(f"[vocalset] train={len(train_u)} val={len(val_u)} unseen_singer_test={len(test_u)}", flush=True)
    return train_u, val_u, test_u


class SingingAwareDataset(Dataset):
    """Dataset with singing-range pitch warp, vibrato shimmer, gentle BGM noise, and silence negatives."""

    def __init__(
        self,
        utterances: list[dict[str, Any]],
        augment: bool = True,
        seed: int = 42,
        silence_neg_prob: float = 0.12,
        max_frames_50hz: int = 256,
    ) -> None:
        self.utterances = utterances
        self.augment = augment
        self.silence_neg_prob = silence_neg_prob
        self.max_frames_50hz = max_frames_50hz
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.utterances)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.utterances[idx]
        mel_np = item["mel"].astype(np.float32)
        v15_np = item["v15_probs"].astype(np.float32)
        r9_np = item["r9_probs"].astype(np.float32)
        curves_np = item["curves"].astype(np.float32)

        t50 = r9_np.shape[0]
        if self.augment and self.max_frames_50hz > 0 and t50 > self.max_frames_50hz:
            start = int(self.rng.integers(0, t50 - self.max_frames_50hz + 1))
            end = start + self.max_frames_50hz
            mel_np = mel_np[start * 2 : end * 2]
            v15_np = v15_np[start:end]
            r9_np = r9_np[start:end]
            curves_np = curves_np[start:end]

        mel = torch.from_numpy(mel_np)
        v15 = torch.from_numpy(v15_np)
        r9 = torch.from_numpy(r9_np)
        curves = torch.from_numpy(curves_np)

        if self.augment:
            if self.rng.random() < self.silence_neg_prob:
                floor_val = float(self.rng.uniform(-1.98, -1.30))
                mel = torch.randn_like(mel) * float(self.rng.uniform(0.01, 0.12)) + floor_val
                v15 = torch.zeros_like(v15); v15[:, 0] = 1.0
                r9 = torch.zeros_like(r9); r9[:, 0] = 1.0
                curves = torch.zeros_like(curves); curves[:, 2] = 1.0
            else:
                is_sing = str(item["lang"]).startswith("sing_")
                if self.rng.random() < (0.60 if is_sing else 0.45):
                    lo, hi = (-5.5, 6.5) if is_sing else (-4.5, 4.5)
                    mel = pitch_warp_mel(mel, float(self.rng.uniform(lo, hi)))
                # Sustained-note / vowel-hold time stretch (1.25x-2.1x) so held notes never decay to silence X
                if self.rng.random() < 0.18 and r9.shape[0] >= 12:
                    factor = float(self.rng.uniform(1.25, 2.10))
                    new_t50 = min(self.max_frames_50hz, max(8, int(round(r9.shape[0] * factor))))
                    new_t10 = new_t50 * 2
                    mel = F.interpolate(mel.T.unsqueeze(0), size=new_t10, mode="linear", align_corners=False).squeeze(0).T
                    v15 = F.interpolate(v15.T.unsqueeze(0), size=new_t50, mode="nearest").squeeze(0).T
                    r9 = F.interpolate(r9.T.unsqueeze(0), size=new_t50, mode="nearest").squeeze(0).T
                    curves = F.interpolate(curves.T.unsqueeze(0), size=new_t50, mode="linear", align_corners=False).squeeze(0).T
                if self.rng.random() < 0.60:
                    mel = mel + float(self.rng.uniform(-0.35, 0.35))
                if self.rng.random() < 0.35:
                    mel = mel + torch.randn_like(mel) * float(self.rng.uniform(0.015, 0.14))
                # Gentle harmonic BGM-like spectral shelf on 20% of clips (music resilience without breaking silence)
                if self.rng.random() < 0.20:
                    bgm_level = float(self.rng.uniform(-1.95, -1.15))
                    t_steps = mel.shape[0]
                    bgm = torch.full((t_steps, 80), bgm_level, dtype=torch.float32)
                    # Add slow chord energy peaks in 3 random low-mid mel bands
                    for _ in range(3):
                        band = int(self.rng.integers(2, 48))
                        bgm[:, max(0, band - 1) : min(80, band + 2)] += float(self.rng.uniform(0.20, 0.65))
                    # Log-sum-exp approximation in normalized log-mel space
                    mel = torch.maximum(mel, bgm)
                if self.rng.random() < 0.45:
                    mel = apply_spec_augment(mel, self.rng, max_freq_mask=8, max_time_mask=10)

        return {"mel": mel, "v15_probs": v15, "r9_probs": r9, "curves": curves, "lang": item["lang"]}


def _eval_subset(model: LipSyncStudent, utts: list[dict[str, Any]], dev: torch.device, label: str) -> dict[str, Any]:
    out = _predict_dataset(model, utts, dev, pitch_semitones=0.0)
    yt, yp = out["r9_true"], out["r9_pred"]
    present = [c for c in range(len(RHUBARB_SHAPES)) if int(np.sum(yt == c)) > 0]
    per_cls = {}
    for c in present:
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        per_cls[RHUBARB_SHAPES[c]] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
    macro_present = float(np.mean(list(per_cls.values()))) if per_cls else 0.0
    acc = float(np.mean(yt == yp)) if len(yt) else 0.0
    pr_x_pct = float(100.0 * np.mean(yp == 0)) if len(yp) else 0.0
    gt_x_pct = float(100.0 * np.mean(yt == 0)) if len(yt) else 0.0
    # Matched 6-class Japanese/anime vowel metrics (apples-to-apples with pyoko / TonePrism)
    r9_to_a6 = np.array([ANIME6_TO_ID[RHUBARB_TO_ANIME_VOWEL[s]] for s in RHUBARB_SHAPES], dtype=np.int64)
    yt6 = r9_to_a6[yt]
    yp6 = r9_to_a6[yp]
    v_mask = yt6 > 0
    v_f1s = {}
    for c in range(1, 6):
        if int(np.sum(yt6[v_mask] == c)) == 0:
            continue
        tp = int(np.sum((yt6[v_mask] == c) & (yp6[v_mask] == c)))
        fp = int(np.sum((yt6[v_mask] != c) & (yp6[v_mask] == c)))
        fn = int(np.sum((yt6[v_mask] == c) & (yp6[v_mask] != c)))
        v_f1s[ANIME_VOWELS[c]] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
    a6_f1s = {}
    for c in range(6):
        if int(np.sum(yt6 == c)) == 0:
            continue
        tp = int(np.sum((yt6 == c) & (yp6 == c)))
        fp = int(np.sum((yt6 != c) & (yp6 == c)))
        fn = int(np.sum((yt6 == c) & (yp6 != c)))
        a6_f1s[ANIME_VOWELS[c]] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
    vowel_open_pct = float(100.0 * np.mean(yp6[v_mask] > 0)) if np.any(v_mask) else 0.0
    res = {
        "n_utts": len(utts),
        "n_frames": int(len(yt)),
        "macro_f1_present": round(macro_present, 4),
        "frame_acc": round(acc, 4),
        "pred_silence_X_pct": round(pr_x_pct, 2),
        "gt_silence_X_pct": round(gt_x_pct, 2),
        "per_class_f1": per_cls,
        "anime_vowel5_macro_f1": round(float(np.mean(list(v_f1s.values()))), 4) if v_f1s else 0.0,
        "anime_all6_macro_f1": round(float(np.mean(list(a6_f1s.values()))), 4) if a6_f1s else 0.0,
        "vowel_open_recall_pct": round(vowel_open_pct, 1),
    }
    print(
        f"[eval:{label}] r9_f1={res['macro_f1_present']:.4f} a6_f1={res['anime_all6_macro_f1']:.4f} "
        f"v5_f1={res['anime_vowel5_macro_f1']:.4f} open={res['vowel_open_recall_pct']:.1f}% "
        f"PR_X={res['pred_silence_X_pct']:.1f}% (GT_X={res['gt_silence_X_pct']:.1f}%)",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune lipsync-2d v0.5 for speech + singing/Vocaloid/anime.")
    parser.add_argument("--work-dir", type=Path, default=Path("work_v05"))
    parser.add_argument("--hf-repo", type=str, default="Lumonopolis/lipsync-2d-staging")
    parser.add_argument("--hf-artifact-prefix", type=str, default="artifacts_v5")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-lem-train", type=int, default=4500)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    work = args.work_dir
    cache = work / "cache"
    out_dir = work / "artifacts_v5"
    cache.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[v05] device={dev}", flush=True)

    # 1. Fetch existing clean speech shards + v3_clean checkpoint from private HF repo
    staging_dir = work / "staging"
    snapshot_download(
        repo_id=args.hf_repo,
        repo_type="dataset",
        allow_patterns=["shards/*", "shards_v3_extra/*", "artifacts_v3_clean/best_student.pt"],
        local_dir=str(staging_dir),
    )
    sp_train, sp_val, sp_test = load_shards(
        [staging_dir / "shards", staging_dir / "shards_v3_extra"],
        exclude_speaker_prefixes=("jsut",),
    )
    print(f"[speech] train={len(sp_train)} val={len(sp_val)} test={len(sp_test)}", flush=True)

    # 2. Build CC-BY-4.0 singing corpora (lem-singing-corpus + VocalSet 1.1)
    lem_train, lem_val, lem_test, _ = build_lem_singing_utterances(cache, max_train_takes=args.max_lem_train)
    vs_train, vs_val, vs_test = build_vocalset_utterances(cache)

    # 3. Load v0.4.0 (v3_clean) checkpoint and run exact matched BEFORE baselines
    ckpt_v4 = torch.load(staging_dir / "artifacts_v3_clean" / "best_student.pt", map_location=dev, weights_only=False)
    cfg = ModelConfig(**ckpt_v4["config"]) if isinstance(ckpt_v4, dict) and "config" in ckpt_v4 else ModelConfig()
    model = LipSyncStudent(cfg).to(dev)
    model.load_state_dict(ckpt_v4["model_state_dict"])

    print("=== BEFORE (v0.4.0 / v3_clean) BASELINES ===", flush=True)
    sp_before_out = _predict_dataset(model, sp_test, dev)
    sp_before_m = evaluate_predictions(
        r9_true=sp_before_out["r9_true"],
        r9_pred=sp_before_out["r9_pred"],
        v15_true=sp_before_out["v15_true"],
        v15_pred=sp_before_out["v15_pred"],
    )
    sp_before_per_lang = {
        lg: round(evaluate_predictions(np.concatenate(ts), np.concatenate(ps))["rhubarb9_macro_f1"], 4)
        for lg, (ts, ps) in sp_before_out["per_lang"].items()
    }
    print(f"[before:speech] r9_macro_f1={sp_before_m['rhubarb9_macro_f1']:.4f} per_lang={sp_before_per_lang}", flush=True)
    lem_val_before = _eval_subset(model, lem_val, dev, "before:lem_official_val")
    lem_test_before = _eval_subset(model, lem_test, dev, "before:lem_key_disjoint_test")
    vs_test_before = _eval_subset(model, vs_test, dev, "before:vocalset_unseen_4singers")

    # 4. Combined training with explicit singing & Japanese balancing
    all_train = sp_train + lem_train + vs_train
    lang_counts: dict[str, int] = {}
    for u in all_train:
        lang_counts[u["lang"]] = lang_counts.get(u["lang"], 0) + 1
    print(f"[train] combined={len(all_train)} langs={lang_counts}", flush=True)

    # Target ~72% speech (balanced across 7 langs, with extra weight on ja) + ~28% singing (lem_en, lem_ja, vocalset)
    n_speech = len(sp_train)
    n_sing = len(lem_train) + len(vs_train)
    speech_langs = [lg for lg in lang_counts if not lg.startswith("sing_")]
    sing_langs = [lg for lg in lang_counts if lg.startswith("sing_")]
    max_sp = max(lang_counts[lg] for lg in speech_langs)
    raw_sp_w = {lg: (max_sp / max(1, lang_counts[lg])) ** 0.55 * (1.45 if lg == "ja" else 1.0) for lg in speech_langs}
    sp_total_w = sum(raw_sp_w[lg] * lang_counts[lg] for lg in speech_langs)

    # Give each singing domain balanced share summing to 0.38 * sp_total_w (~27.5% of total samples)
    target_sing_total = 0.38 * sp_total_w
    per_sing_bucket = target_sing_total / max(1, len(sing_langs))
    sing_w = {lg: per_sing_bucket / max(1, lang_counts[lg]) for lg in sing_langs}
    domain_w = {**raw_sp_w, **sing_w}

    sample_weights = torch.tensor([domain_w[u["lang"]] for u in all_train], dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sp_train) + int(0.35 * len(sp_train)), replacement=True)

    w15 = _compute_class_weights(all_train, "v15_probs", len(OCULUS_VISEMES), boost_indices=(1, 2)).to(dev)
    w9 = _compute_class_weights(all_train, "r9_probs", len(RHUBARB_SHAPES), boost_indices=(1, 7, 8)).to(dev)

    train_ds = SingingAwareDataset(all_train, augment=True, silence_neg_prob=0.12)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate_utterances,
        num_workers=4 if dev.type == "cuda" else 0,
        pin_memory=(dev.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)
    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported()) or dev.type == "mps"
    use_fp16 = dev.type == "cuda" and not use_bf16
    use_amp = use_bf16 or use_fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_device = dev.type if dev.type in ("cuda", "mps") else "cpu"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1.0
    best_ckpt = out_dir / "best_student.pt"
    sing_val_all = lem_val + vs_val

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            mel = batch["mel"].to(dev, non_blocking=True)
            v15_t = batch["v15_probs"].to(dev, non_blocking=True)
            r9_t = batch["r9_probs"].to(dev, non_blocking=True)
            curves_t = batch["curves"].to(dev, non_blocking=True)
            mask = batch["mask"].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(amp_device, dtype=amp_dtype, enabled=use_amp):
                v15_logits, r9_logits, curves_pred = model(mel)
                loss_kl = _kl_distill_loss(v15_logits.float(), v15_t, mask) + _kl_distill_loss(r9_logits.float(), r9_t, mask)
                loss_ce = _focal_ce_loss(v15_logits.float(), torch.argmax(v15_t, dim=-1), mask, w15) + _focal_ce_loss(
                    r9_logits.float(), torch.argmax(r9_t, dim=-1), mask, w9
                )
                mf = mask.float()
                loss_curves = (
                    F.smooth_l1_loss(curves_pred.float(), curves_t, reduction="none").mean(dim=-1) * mf
                ).sum() / mf.sum().clamp_min(1.0)
                loss = loss_kl + 0.55 * loss_ce + 0.5 * loss_curves

            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        sp_v = _predict_dataset(model, sp_val, dev)
        sp_vf1 = float(evaluate_predictions(sp_v["r9_true"], sp_v["r9_pred"])["rhubarb9_macro_f1"])
        lem_v_res = _eval_subset(model, lem_val, dev, f"ep{epoch:02d}:lem_val")
        vs_v_res = _eval_subset(model, vs_val, dev, f"ep{epoch:02d}:vs_val")
        sing_vf1 = 0.5 * lem_v_res["macro_f1_present"] + 0.5 * vs_v_res["macro_f1_present"]
        # Penalize if speech val dips below 0.720
        penalty = max(0.0, 0.720 - sp_vf1) * 3.0
        combined = 0.55 * sp_vf1 + 0.45 * sing_vf1 - penalty
        dt = time.monotonic() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) loss={total_loss/max(1,len(train_loader)):.4f} "
            f"sp_val={sp_vf1:.4f} lem_val={lem_v_res['macro_f1_present']:.4f} vs_val={vs_v_res['macro_f1_present']:.4f} score={combined:.4f}",
            flush=True,
        )
        if combined >= best_score:
            best_score = combined
            torch.save({"config": vars(cfg), "model_state_dict": model.state_dict()}, best_ckpt)

    # 5. Final matched evaluation on ALL benchmarks
    ckpt = torch.load(best_ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    print("=== AFTER (v0.5) FINAL EVALUATION ===", flush=True)
    sp_after_out = _predict_dataset(model, sp_test, dev, pitch_semitones=0.0)
    hp_after_out = _predict_dataset(model, sp_test, dev, pitch_semitones=4.0)

    sil_rng = np.random.default_rng(1234)
    sil_mels = []
    for amp in (0.0, 1e-5, 5e-5, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3):
        wav_sil = (sil_rng.standard_normal(16000) * amp).astype(np.float32)
        sil_mels.append(extract_log_mel_np(wav_sil, norm="fixed", causal=True)[:100])
    sil_mel = torch.from_numpy(np.stack(sil_mels, axis=0)).to(dev)
    with torch.no_grad():
        _, sil_r9_logits, _ = model(sil_mel)
    sil_r9_pred = torch.argmax(sil_r9_logits, dim=-1).cpu().numpy().reshape(-1)

    speech_after = evaluate_predictions(
        r9_true=sp_after_out["r9_true"],
        r9_pred=sp_after_out["r9_pred"],
        v15_true=sp_after_out["v15_true"],
        v15_pred=sp_after_out["v15_pred"],
        r9_true_seqs=sp_after_out["r9_true_seqs"],
        r9_pred_seqs=sp_after_out["r9_pred_seqs"],
        r9_high_pitch_true=hp_after_out["r9_true"],
        r9_high_pitch_pred=hp_after_out["r9_pred"],
    )
    speech_after["dedicated_silence_fp_pct"] = evaluate_predictions(np.zeros_like(sil_r9_pred), sil_r9_pred)[
        "silence_fp_jaw_flap_pct"
    ]
    speech_after["per_language_r9_macro_f1"] = {
        lg: evaluate_predictions(np.concatenate(ts), np.concatenate(ps))["rhubarb9_macro_f1"]
        for lg, (ts, ps) in sp_after_out["per_lang"].items()
    }
    print(f"[after:speech] r9_macro_f1={speech_after['rhubarb9_macro_f1']:.4f} sil_fp={speech_after['dedicated_silence_fp_pct']:.2f}% per_lang={speech_after['per_language_r9_macro_f1']}", flush=True)

    lem_val_after = _eval_subset(model, lem_val, dev, "after:lem_official_val")
    lem_test_after = _eval_subset(model, lem_test, dev, "after:lem_key_disjoint_test")
    vs_test_after = _eval_subset(model, vs_test, dev, "after:vocalset_unseen_4singers")

    # 6. Export ONNX + FP16 NPZ + HF config.json
    model_cpu = model.cpu().eval()
    onnx_paths = export_all_variants(model_cpu, out_dir / "onnx")
    export_npz_weights(best_ckpt, out_dir / "lipsync_student_fp16.npz", dtype="float16", compressed=False)
    write_hf_model_config(model_cpu, out_dir / "config.json", version="0.5.0")
    benchmarks = {
        key: benchmark_onnx_model(path, streaming=("streaming" in key))
        for key, path in onnx_paths.items()
    }

    report = {
        "version": "0.5.0",
        "params": count_parameters(model_cpu),
        "test_manifests": {
            "lem_test_keys": [f"{u['lang']}:{u.get('recording_key', '')}" for u in lem_test],
            "vocalset_test_members": [u.get("member_name", "") for u in vs_test],
        },
        "before_v04": {
            "speech_r9_macro_f1": round(float(sp_before_m["rhubarb9_macro_f1"]), 4),
            "speech_per_lang": sp_before_per_lang,
            "lem_official_val": lem_val_before,
            "lem_key_disjoint_test": lem_test_before,
            "vocalset_unseen_4singers": vs_test_before,
        },
        "after_v05": {
            "speech": speech_after,
            "lem_official_val": lem_val_after,
            "lem_key_disjoint_test": lem_test_after,
            "vocalset_unseen_4singers": vs_test_after,
        },
        "onnx_benchmarks": benchmarks,
    }
    (out_dir / "eval_report_v05.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps({
        "speech_r9_f1": f"{report['before_v04']['speech_r9_macro_f1']:.4f} -> {speech_after['rhubarb9_macro_f1']:.4f}",
        "speech_ja_f1": f"{sp_before_per_lang.get('ja', 0):.4f} -> {speech_after['per_language_r9_macro_f1'].get('ja', 0):.4f}",
        "lem_val_f1": f"{lem_val_before['macro_f1_present']:.4f} -> {lem_val_after['macro_f1_present']:.4f}",
        "lem_test_f1": f"{lem_test_before['macro_f1_present']:.4f} -> {lem_test_after['macro_f1_present']:.4f}",
        "vs_unseen_f1": f"{vs_test_before['macro_f1_present']:.4f} -> {vs_test_after['macro_f1_present']:.4f}",
        "ded_sil_fp_pct": speech_after["dedicated_silence_fp_pct"],
    }, indent=2), flush=True)

    if not args.no_upload and args.hf_repo:
        api = HfApi()
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_repo,
            repo_type="dataset",
            path_in_repo=args.hf_artifact_prefix,
        )
        print(f"[v05] Uploaded artifacts to private {args.hf_repo}/{args.hf_artifact_prefix}", flush=True)


if __name__ == "__main__":
    main()
