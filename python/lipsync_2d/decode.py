"""Viterbi + min-duration + silence-gate hysteresis post-filter for 50 Hz visemes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .visemes import (
    ANIME_VOWEL_KANA,
    ANIME_VOWELS,
    OPENNESS3_KANA,
    OPENNESS3_LEVELS,
    OPENNESS4_KANA,
    OPENNESS4_LEVELS,
    RHUBARB_SHAPES,
    viseme15_probs_to_anime6,
    viseme15_probs_to_openness3,
    viseme15_probs_to_openness4,
)

DEFAULT_SWITCH_PENALTY: float = 0.8
_RHUBARB_B_IDX: int = 2
_RHUBARB_OPEN_VOWEL_INDICES: tuple[int, ...] = (3, 4, 5, 6, 8)
_B_TO_OPEN_SCALE: float = 0.25
_OPEN_TO_B_SCALE: float = 0.50

VOCAL_GATE_ENTER: float = 0.18
VOCAL_GATE_EXIT: float = 0.75
VOCAL_GATE_SMOOTH_FRAMES: int = 5
VOCAL_GATE_HANGOVER_FRAMES: int = 5
VOCAL_GATE_MIN_ACTIVE_FRAMES: int = 7
VOCAL_GATE_MAX_BACKTRACK_FRAMES: int = 8
VOCAL_GATE_PRE_OPEN_FRAMES: int = 2


def compute_vocal_gate_closed(
    vocal_probs: np.ndarray,
    *,
    enter: float = VOCAL_GATE_ENTER,
    exit_prob: float = VOCAL_GATE_EXIT,
    smooth_frames: int = VOCAL_GATE_SMOOTH_FRAMES,
    hangover_frames: int = VOCAL_GATE_HANGOVER_FRAMES,
    min_active_frames: int = VOCAL_GATE_MIN_ACTIVE_FRAMES,
    max_backtrack_frames: int = VOCAL_GATE_MAX_BACKTRACK_FRAMES,
    pre_open_frames: int = VOCAL_GATE_PRE_OPEN_FRAMES,
) -> np.ndarray:
    """Causal hysteresis + hangover + brief-blip vocal-activity gate (True = non-vocal / BGM closed)."""
    pv = np.asarray(vocal_probs, dtype=np.float32).reshape(-1)
    t_len = int(pv.shape[0])
    if t_len == 0:
        return np.zeros((0,), dtype=bool)

    if smooth_frames > 1:
        pv_s = np.empty(t_len, dtype=np.float32)
        inv_w = 1.0 / float(smooth_frames)
        for i in range(t_len):
            acc = 0.0
            for k in range(smooth_frames):
                idx = i - k if i >= k else 0
                acc += float(pv[idx])
            pv_s[i] = acc * inv_w
    else:
        pv_s = pv

    closed = np.zeros(t_len, dtype=bool)
    in_bgm = True
    hang = 0
    for i in range(t_len):
        p_raw = float(pv[i])
        p_sm = float(pv_s[i])
        if in_bgm:
            if p_raw >= exit_prob or p_sm >= exit_prob:
                in_bgm = False
                hang = hangover_frames
        else:
            if p_raw >= enter or p_sm >= enter:
                hang = hangover_frames
            elif hang > 0:
                hang -= 1
            else:
                in_bgm = True
        closed[i] = in_bgm

    if min_active_frames > 1:
        i = 0
        while i < t_len:
            if not closed[i]:
                j = i
                raw_hits = 0
                while j < t_len and not closed[j]:
                    if float(pv[j]) >= enter:
                        raw_hits += 1
                    j += 1
                if raw_hits < min_active_frames:
                    closed[i:j] = True
                i = j
            else:
                i += 1

    if max_backtrack_frames > 0 or pre_open_frames > 0:
        i = 0
        while i < t_len:
            if not closed[i]:
                k = i - 1
                steps = 0
                while (
                    k >= 0
                    and closed[k]
                    and steps < max_backtrack_frames
                    and (float(pv[k]) >= enter or float(pv_s[k]) >= enter)
                ):
                    closed[k] = False
                    k -= 1
                    steps += 1
                for _ in range(pre_open_frames):
                    if k >= 0 and closed[k]:
                        closed[k] = False
                        k -= 1
                while i < t_len and not closed[i]:
                    i += 1
            else:
                i += 1
    return closed


@dataclass(frozen=True)
class MouthCue:
    start: float
    end: float
    value: str


def _apply_silence_hysteresis(
    probs: np.ndarray,
    silence_idx: int,
    sil_enter_prob: float,
    sil_exit_prob: float,
    audio_rms_db: np.ndarray | None,
    rms_silence_db: float,
) -> np.ndarray:
    """Return hysteresis-gated boolean mask [T] where True forces silence."""
    t_len = probs.shape[0]
    sil_mask = np.zeros(t_len, dtype=bool)
    in_silence = True
    for t in range(t_len):
        p_sil = float(probs[t, silence_idx])
        p_speech = 1.0 - p_sil
        rms_quiet = audio_rms_db is not None and float(audio_rms_db[t]) < rms_silence_db
        if in_silence:
            if not rms_quiet and p_speech >= sil_exit_prob:
                in_silence = False
        else:
            if rms_quiet or p_sil >= sil_enter_prob:
                in_silence = True
        sil_mask[t] = in_silence
    return sil_mask


def _rhubarb_transition_penalties(labels: tuple[str, ...], switch_penalty: float) -> np.ndarray | None:
    """Asymmetric B <-> open-vowel transition penalties for Rhubarb-9 so short vowels aren't swallowed."""
    if len(labels) != 9 or labels[_RHUBARB_B_IDX] != "B":
        return None
    pen = np.full((9, 9), float(switch_penalty), dtype=np.float64)
    np.fill_diagonal(pen, 0.0)
    for v_idx in _RHUBARB_OPEN_VOWEL_INDICES:
        pen[_RHUBARB_B_IDX, v_idx] = float(switch_penalty) * _B_TO_OPEN_SCALE
        pen[v_idx, _RHUBARB_B_IDX] = float(switch_penalty) * _OPEN_TO_B_SCALE
    return pen


def _viterbi_smooth(
    log_probs: np.ndarray,
    switch_penalty: float,
    transition_penalties: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Viterbi decoding with optional asymmetric transition penalty matrix."""
    t_len, n_classes = log_probs.shape
    if t_len == 0:
        return np.zeros((0,), dtype=np.int64)

    dp = np.empty((t_len, n_classes), dtype=np.float64)
    backptr = np.empty((t_len, n_classes), dtype=np.int64)
    dp[0] = log_probs[0]
    backptr[0] = 0

    if transition_penalties is not None:
        cols = np.arange(n_classes)
        for t in range(1, t_len):
            scores = dp[t - 1][:, None] - transition_penalties
            bp = np.argmax(scores, axis=0)
            backptr[t] = bp
            dp[t] = scores[bp, cols] + log_probs[t]
    else:
        for t in range(1, t_len):
            prev = dp[t - 1]
            best_prev_idx = int(np.argmax(prev))
            best_prev_val = prev[best_prev_idx]
            switch_val = best_prev_val - switch_penalty
            stay_better = prev >= switch_val
            dp[t] = np.where(stay_better, prev, switch_val) + log_probs[t]
            backptr[t] = np.where(stay_better, np.arange(n_classes), best_prev_idx)

    path = np.empty(t_len, dtype=np.int64)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]
    return path


def _merge_short_segments(
    path: np.ndarray,
    probs: np.ndarray,
    min_frames: int,
    protected_classes: set[int] | None = None,
    protected_min_frames: int = 1,
) -> np.ndarray:
    """Merge runs shorter than min_frames into the higher-confidence adjacent neighbor."""
    if path.size == 0 or min_frames <= 1:
        return path.copy()

    protected = protected_classes or set()
    segments: list[list[int]] = []
    start = 0
    for i in range(1, len(path)):
        if path[i] != path[start]:
            segments.append([start, i, int(path[start])])
            start = i
    segments.append([start, len(path), int(path[start])])

    while len(segments) > 1:
        shortest_idx = -1
        shortest_len = 10**9
        for idx, (s, e, cls) in enumerate(segments):
            req = protected_min_frames if cls in protected else min_frames
            seg_len = e - s
            if seg_len < req and seg_len < shortest_len:
                shortest_len = seg_len
                shortest_idx = idx

        if shortest_idx == -1:
            break

        s, e, _ = segments[shortest_idx]
        if shortest_idx == 0:
            segments[1][0] = s
        elif shortest_idx == len(segments) - 1:
            segments[-2][1] = e
        else:
            left_cls = segments[shortest_idx - 1][2]
            right_cls = segments[shortest_idx + 1][2]
            left_score = float(probs[s:e, left_cls].mean())
            right_score = float(probs[s:e, right_cls].mean())
            if left_score >= right_score:
                segments[shortest_idx - 1][1] = e
            else:
                segments[shortest_idx + 1][0] = s
        segments.pop(shortest_idx)

        # Coalesce adjacent identical segments created by merge.
        merged: list[list[int]] = []
        for seg in segments:
            if merged and merged[-1][2] == seg[2]:
                merged[-1][1] = seg[1]
            else:
                merged.append(seg)
        segments = merged

    out = np.empty_like(path)
    for s, e, cls in segments:
        out[s:e] = cls
    return out


def apply_noise_aware_silence_prior(
    logits: np.ndarray,
    denoise_strength: float,
    soft_non_speech: np.ndarray | None = None,
    silence_idx: int = 0,
    sil_bias: float = 0.35,
    soft_penalty: float = 1.6,
) -> np.ndarray:
    """Apply dev-calibrated silence prior bias to class logits when noise/BGM suppression is active."""
    out = np.asarray(logits, dtype=np.float64).copy()
    if denoise_strength <= 0.01 or out.ndim != 2 or out.shape[0] == 0:
        return out
    out[:, silence_idx] += sil_bias * denoise_strength
    if soft_non_speech is not None:
        n = min(out.shape[0], int(len(soft_non_speech)))
        mask = np.asarray(soft_non_speech[:n], dtype=bool)
        out[:n][mask, silence_idx] += soft_penalty * denoise_strength
    return out


def decode_cues(
    probs: np.ndarray,
    labels: tuple[str, ...] = RHUBARB_SHAPES,
    frame_dt: float = 0.02,
    silence_idx: int = 0,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
    plosive_min_duration_ms: float = 20.0,
    plosive_indices: tuple[int, ...] = (1,),
    sil_enter_prob: float = 0.65,
    sil_exit_prob: float = 0.45,
    audio_rms_db: np.ndarray | None = None,
    rms_silence_db: float = -52.0,
    hard_non_speech: np.ndarray | None = None,
    vocal_gate_closed: np.ndarray | None = None,
    denoise_strength: float = 0.0,
    total_duration: float | None = None,
) -> list[MouthCue]:
    """Decode 50 Hz class probabilities into jitter-free MouthCue intervals."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0:
        return []
    if p.shape[1] != len(labels):
        raise ValueError(f"Expected {len(labels)} classes, got {p.shape[1]}")

    eff_rms = audio_rms_db
    has_hns = hard_non_speech is not None and denoise_strength > 0.1
    has_vg = vocal_gate_closed is not None
    if has_hns or has_vg:
        n = p.shape[0]
        base_rms = np.zeros(n, dtype=np.float32)
        if eff_rms is not None:
            r_arr = np.asarray(eff_rms, dtype=np.float32).reshape(-1)
            k = min(n, r_arr.shape[0])
            base_rms[:k] = r_arr[:k]
        if has_hns:
            m = min(n, int(len(hard_non_speech)))  # type: ignore[arg-type]
            mask = np.asarray(hard_non_speech[:m], dtype=bool)  # type: ignore[index]
            base_rms[:m][mask] = -80.0
        if has_vg:
            mv = min(n, int(len(vocal_gate_closed)))  # type: ignore[arg-type]
            vg_mask = np.asarray(vocal_gate_closed[:mv], dtype=bool)  # type: ignore[index]
            base_rms[:mv][vg_mask] = -80.0
        eff_rms = base_rms

    eff_switch = switch_penalty
    eff_enter = sil_enter_prob
    eff_exit = sil_exit_prob
    if denoise_strength > 0.01:
        eff_switch = switch_penalty + denoise_strength * 0.4
        eff_enter = sil_enter_prob + denoise_strength * (0.52 - 0.65)
        eff_exit = sil_exit_prob + denoise_strength * (0.58 - 0.45)

    sil_mask = _apply_silence_hysteresis(
        p,
        silence_idx=silence_idx,
        sil_enter_prob=eff_enter,
        sil_exit_prob=eff_exit,
        audio_rms_db=eff_rms,
        rms_silence_db=rms_silence_db,
    )

    adjusted = np.clip(p, 1e-6, 1.0)
    log_probs = np.log(adjusted)
    for t in range(p.shape[0]):
        if sil_mask[t]:
            log_probs[t, :] = -12.0
            log_probs[t, silence_idx] = 0.0
        else:
            log_probs[t, silence_idx] = min(log_probs[t, silence_idx], -4.0)

    path = _viterbi_smooth(
        log_probs,
        switch_penalty=eff_switch,
        transition_penalties=_rhubarb_transition_penalties(labels, eff_switch),
    )
    min_frames = max(1, int(round((min_duration_ms / 1000.0) / frame_dt)))
    prot_frames = max(1, int(round((plosive_min_duration_ms / 1000.0) / frame_dt)))
    path = _merge_short_segments(
        path,
        adjusted,
        min_frames=min_frames,
        protected_classes=set(plosive_indices),
        protected_min_frames=prot_frames,
    )

    cues: list[MouthCue] = []
    start = 0
    for i in range(1, len(path)):
        if path[i] != path[start]:
            cues.append(
                MouthCue(
                    start=round(start * frame_dt, 4),
                    end=round(i * frame_dt, 4),
                    value=labels[int(path[start])],
                )
            )
            start = i
    last_end = round(len(path) * frame_dt, 4)
    if total_duration is not None and total_duration > start * frame_dt:
        last_end = round(float(total_duration), 4)
    cues.append(
        MouthCue(
            start=round(start * frame_dt, 4),
            end=last_end,
            value=labels[int(path[start])],
        )
    )
    return cues


def decode_anime_cues(
    viseme15_probs: np.ndarray,
    *,
    kana: bool = False,
    frame_dt: float = 0.02,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
    sil_enter_prob: float = 0.65,
    sil_exit_prob: float = 0.45,
    audio_rms_db: np.ndarray | None = None,
    rms_silence_db: float = -52.0,
    hard_non_speech: np.ndarray | None = None,
    vocal_gate_closed: np.ndarray | None = None,
    denoise_strength: float = 0.0,
    total_duration: float | None = None,
) -> list[MouthCue]:
    """Decode 6-state Japanese/anime vowels (N, a, i, u, e, o) directly from 15-class Oculus probabilities."""
    p6 = viseme15_probs_to_anime6(viseme15_probs)
    labels = tuple(ANIME_VOWEL_KANA[v] for v in ANIME_VOWELS) if kana else ANIME_VOWELS
    return decode_cues(
        p6,
        labels=labels,
        frame_dt=frame_dt,
        silence_idx=0,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        plosive_min_duration_ms=20.0,
        plosive_indices=(0,),
        sil_enter_prob=sil_enter_prob,
        sil_exit_prob=sil_exit_prob,
        audio_rms_db=audio_rms_db,
        rms_silence_db=rms_silence_db,
        hard_non_speech=hard_non_speech,
        vocal_gate_closed=vocal_gate_closed,
        denoise_strength=denoise_strength,
        total_duration=total_duration,
    )


def decode_openness_cues(
    viseme15_probs: np.ndarray,
    *,
    mouth_curves: np.ndarray | None = None,
    levels: int = 4,
    kana: bool = False,
    frame_dt: float = 0.02,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
    sil_enter_prob: float = 0.65,
    sil_exit_prob: float = 0.45,
    audio_rms_db: np.ndarray | None = None,
    rms_silence_db: float = -52.0,
    hard_non_speech: np.ndarray | None = None,
    vocal_gate_closed: np.ndarray | None = None,
    denoise_strength: float = 0.0,
    total_duration: float | None = None,
) -> list[MouthCue]:
    """Decode Japanese 口パク openness cues (4-level 閉/小/中/大 or 3-level 閉/半開/開)."""
    if levels == 4:
        probs = viseme15_probs_to_openness4(viseme15_probs, mouth_curves=mouth_curves)
        labels = tuple(OPENNESS4_KANA[v] for v in OPENNESS4_LEVELS) if kana else OPENNESS4_LEVELS
    elif levels == 3:
        probs = viseme15_probs_to_openness3(viseme15_probs, mouth_curves=mouth_curves)
        labels = tuple(OPENNESS3_KANA[v] for v in OPENNESS3_LEVELS) if kana else OPENNESS3_LEVELS
    else:
        raise ValueError(f"Unsupported openness levels={levels}; expected 3 or 4")
    return decode_cues(
        probs,
        labels=labels,
        frame_dt=frame_dt,
        silence_idx=0,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        plosive_min_duration_ms=20.0,
        plosive_indices=(0,),
        sil_enter_prob=sil_enter_prob,
        sil_exit_prob=sil_exit_prob,
        audio_rms_db=audio_rms_db,
        rms_silence_db=rms_silence_db,
        hard_non_speech=hard_non_speech,
        vocal_gate_closed=vocal_gate_closed,
        denoise_strength=denoise_strength,
        total_duration=total_duration,
    )
