"""SynthV Studio 1/2 (.svp) & OpenUtau (.ustx) Performance-Curve Bridge.

Extracts authored singing performance lanes (SynthV 2 mouthOpening, loudness, tension,
breathiness, pitchDelta, voicing; OpenUtau curves pitd/dyn/bre/brec/tenc/voic/ene plus
note pitch bends & vibrato), applies zero-phase anti-vibrato damping, and exports:
  - Live2D Cubism 3/4/5 .motion3.json (CubismSpecs compliant, AreBeziersRestricted Bezier)
  - Blender 4.4+/5.2 LTS F-Curve keyframe script (Slotted Actions compatible)
  - AviUtl2 (ExEdit2) UTF-8 .object timeline snippet
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from lipsync_2d.decode import MouthCue
from lipsync_2d.visemes import RHUBARB_SHAPES
from lipsync_2d.scores import (
    DEFAULT_TICKS_PER_QUARTER,
    SVP_BLICKS_PER_QUARTER,
    ScoreNote,
    ScoreTimeline,
    _build_tempo_map,
    _notes_to_timeline,
    _select_track_index,
    _unit_to_sec,
    load_score_file,
)


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s

# Official Live2D Cubism Standard Parameter Bounds (docs.live2d.com)
LIVE2D_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "ParamMouthOpenY": (0.0, 1.0),
    "ParamMouthForm": (-1.0, 1.0),
    "ParamBreath": (0.0, 1.0),
    "ParamAngleX": (-30.0, 30.0),
    "ParamAngleY": (-30.0, 30.0),
    "ParamAngleZ": (-30.0, 30.0),
    "ParamBodyAngleX": (-10.0, 10.0),
    "ParamBodyAngleZ": (-10.0, 10.0),
    "ParamBrowLY": (-1.0, 1.0),
    "ParamBrowRY": (-1.0, 1.0),
    "ParamEyeLOpen": (0.0, 1.0),
    "ParamEyeROpen": (0.0, 1.0),
}

_INLINE_MAP_RE = re.compile(r"\{([^}]*)\}")
_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_REST_LYRICS = frozenset({"", "r", "R", "br", "BR", "ap", "AP", "sp", "SP", "sil", "pau", "cl", "q", "rest", "息"})
_TIE_LYRICS = frozenset({"-", "+", "ー", "−", "—", "~"})


@dataclass(frozen=True)
class PerformanceConfig:
    """Damping and scaling knobs that keep vibrato smooth and characters expressive."""

    frame_dt: float = 0.02
    mouth_sigma_s: float = 0.045
    energy_sigma_s: float = 0.110
    brow_sigma_s: float = 0.150
    head_pitch_sigma_s: float = 0.180
    head_tilt_sigma_s: float = 0.280
    body_lag_s: float = 0.120
    breath_sigma_s: float = 0.160
    phrase_gap_s: float = 0.22
    inhale_lead_s: float = 0.42
    head_pitch_max_deg: float = 10.0
    head_tilt_max_deg: float = 7.5
    body_tilt_ratio: float = 0.38
    blink_min_interval_s: float = 2.2
    blink_max_interval_s: float = 3.8
    intensity: float = 1.0


@dataclass(frozen=True)
class PhraseSpan:
    start: float
    end: float
    text: str
    peak_energy: float
    mean_pitch_midi: float


@dataclass
class AuthoredCurves:
    """Raw authored vocal-synth automation lanes sampled on the uniform performance grid."""

    mouth_opening: np.ndarray  # SynthV 2 [0, 1], neutral 0.5
    loudness_db: np.ndarray  # dB [-48, 24], neutral 0.0
    tension: np.ndarray  # [-2, 2], neutral 0.0
    breathiness: np.ndarray  # [-2, 2], neutral 0.0
    pitch_delta_cents: np.ndarray  # cents, neutral 0.0
    voicing: np.ndarray  # [0, 1], neutral 1.0
    has_mouth_opening: bool = False
    has_loudness: bool = False
    has_tension: bool = False
    has_breathiness: bool = False
    has_pitch_delta: bool = False


@dataclass
class ScorePerformance:
    """Complete note, authored-curve, and damped character-performance timeline."""

    timeline: ScoreTimeline
    frame_dt: float
    times: np.ndarray
    authored: AuthoredCurves
    note_pitch_midi: np.ndarray
    note_active: np.ndarray
    mouth_open: np.ndarray
    mouth_form: np.ndarray
    breath: np.ndarray
    head_pitch_deg: np.ndarray
    head_tilt_deg: np.ndarray
    body_tilt_deg: np.ndarray
    brow_y: np.ndarray
    eye_open: np.ndarray
    phrases: list[PhraseSpan] = field(default_factory=list)
    bpm: float = 120.0

    @property
    def duration(self) -> float:
        return self.timeline.duration


def _gaussian_smooth_1d(arr: np.ndarray, sigma_s: float, dt: float) -> np.ndarray:
    """Zero-phase reflection-padded Gaussian low-pass filter (pure NumPy)."""
    x = np.asarray(arr, dtype=np.float64)
    if x.size <= 1 or sigma_s <= 0.0 or dt <= 0.0:
        return x.copy()
    sigma = sigma_s / dt
    if sigma < 0.25:
        return x.copy()
    radius = max(1, int(math.ceil(3.5 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    if x.size <= radius:
        padded = np.pad(x, radius, mode="edge")
    else:
        padded = np.pad(x, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def _monotone_slopes(ts: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone cubic Hermite slopes (zero overshoot)."""
    n = len(ts)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    dt = np.diff(ts)
    dv = np.diff(vs)
    sec = np.where(dt > 1e-9, dv / np.maximum(dt, 1e-9), 0.0)
    m = np.zeros(n, dtype=np.float64)
    m[0] = sec[0]
    m[-1] = sec[-1]
    for i in range(1, n - 1):
        if sec[i - 1] * sec[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * dt[i] + dt[i - 1]
            w2 = dt[i] + 2.0 * dt[i - 1]
            m[i] = (w1 + w2) / (w1 / sec[i - 1] + w2 / sec[i])
    return m


def _eval_sparse_curve(
    pts_sec: list[tuple[float, float]],
    grid: np.ndarray,
    *,
    mode: str = "linear",
    default: float = 0.0,
) -> np.ndarray:
    """Evaluate sparse (time_s, value) automation points onto a uniform grid."""
    out = np.full(grid.shape, float(default), dtype=np.float64)
    if not pts_sec:
        return out
    pts_sorted = sorted(pts_sec, key=lambda kv: kv[0])
    # Deduplicate identical timestamps keeping the last authored value
    dedup_t: list[float] = []
    dedup_v: list[float] = []
    for t_val, v_val in pts_sorted:
        if dedup_t and abs(t_val - dedup_t[-1]) < 1e-6:
            dedup_v[-1] = float(v_val)
        else:
            dedup_t.append(float(t_val))
            dedup_v.append(float(v_val))
    ts = np.asarray(dedup_t, dtype=np.float64)
    vs = np.asarray(dedup_v, dtype=np.float64)
    if ts.size == 1:
        out[:] = vs[0]
        return out

    mode_l = mode.strip().lower()
    if mode_l == "linear":
        return np.interp(grid, ts, vs)

    if mode_l == "cosine":
        idx = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, ts.size - 2)
        t0, t1 = ts[idx], ts[idx + 1]
        v0, v1 = vs[idx], vs[idx + 1]
        u = np.clip((grid - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
        w = 0.5 * (1.0 - np.cos(math.pi * u))
        res = v0 + (v1 - v0) * w
        res[grid <= ts[0]] = vs[0]
        res[grid >= ts[-1]] = vs[-1]
        return res

    # Cubic / spline: Fritsch-Carlson monotone Hermite (smooth, bounded, zero ringing)
    slopes = _monotone_slopes(ts, vs)
    idx = np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, ts.size - 2)
    t0, t1 = ts[idx], ts[idx + 1]
    h = np.maximum(t1 - t0, 1e-9)
    u = np.clip((grid - t0) / h, 0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    res = h00 * vs[idx] + h10 * h * slopes[idx] + h01 * vs[idx + 1] + h11 * h * slopes[idx + 1]
    res[grid <= ts[0]] = vs[0]
    res[grid >= ts[-1]] = vs[-1]
    return res


def _parse_svp_points(raw_points: Any) -> list[tuple[float, float]]:
    """Parse SynthV .svp points: flat [b0, v0, b1, v1, ...] or [[b0, v0], ...]."""
    if not isinstance(raw_points, list) or not raw_points:
        return []
    out: list[tuple[float, float]] = []
    if isinstance(raw_points[0], (list, tuple)):
        for pair in raw_points:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                out.append((float(pair[0]), float(pair[1])))
    else:
        for i in range(0, (len(raw_points) // 2) * 2, 2):
            out.append((float(raw_points[i]), float(raw_points[i + 1])))
    return out


def _extract_phrases(
    notes: list[ScoreNote],
    times: np.ndarray,
    energy: np.ndarray,
    gap_s: float,
) -> list[PhraseSpan]:
    """Group non-rest vocal notes into musical phrases separated by breath gaps."""
    sung = [n for n in notes if n.lyric.strip() not in _REST_LYRICS and n.end_s > n.start_s]
    if not sung:
        return []
    groups: list[list[ScoreNote]] = [[sung[0]]]
    for n in sung[1:]:
        if n.start_s - groups[-1][-1].end_s >= gap_s:
            groups.append([n])
        else:
            groups[-1].append(n)
    phrases: list[PhraseSpan] = []
    for grp in groups:
        s_t = grp[0].start_s
        e_t = grp[-1].end_s
        tokens = [n.lyric.strip() for n in grp if n.lyric.strip() not in _TIE_LYRICS]
        # Join Japanese kana without spaces, Latin words with spaces
        is_cjk = any("\u3040" <= ch <= "\u9fff" for tok in tokens for ch in tok)
        text = "".join(tokens) if is_cjk else " ".join(tokens)
        mask = (times >= s_t) & (times <= e_t)
        pk = float(np.max(energy[mask])) if np.any(mask) else 0.0
        mean_p = float(np.mean([n.pitch for n in grp]))
        phrases.append(PhraseSpan(start=s_t, end=e_t, text=text or "...", peak_energy=pk, mean_pitch_midi=mean_p))
    return phrases


def _build_note_tracks(
    notes: list[ScoreNote],
    times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rasterize MIDI pitch & active singing mask onto uniform time grid."""
    n_frames = times.size
    active = np.zeros(n_frames, dtype=np.float64)
    sung = [n for n in notes if n.lyric.strip() not in _REST_LYRICS and n.end_s > n.start_s]
    if not sung:
        return np.full(n_frames, 60.0, dtype=np.float64), active, 60.0
    median_pitch = float(np.median([n.pitch for n in sung]))
    pitch = np.full(n_frames, median_pitch, dtype=np.float64)
    for n in sung:
        mask = (times >= n.start_s) & (times <= n.end_s)
        if np.any(mask):
            pitch[mask] = float(n.pitch)
            active[mask] = 1.0
    # Hold pitch smoothly across short intra-phrase gaps (< 0.25 s) so head doesn't snap mid-phrase
    last_p = median_pitch
    gap_start = -1.0
    for i in range(n_frames):
        if active[i] > 0.5:
            last_p = pitch[i]
            gap_start = -1.0
        else:
            if gap_start < 0.0:
                gap_start = float(times[i])
            elapsed = float(times[i]) - gap_start
            # Exponentially relax toward median pitch during sustained rests
            alpha = math.exp(-max(0.0, elapsed - 0.15) / 0.45) if elapsed > 0.15 else 1.0
            pitch[i] = median_pitch + (last_p - median_pitch) * alpha
    return pitch, active, median_pitch


def _schedule_musical_blinks(
    times: np.ndarray,
    notes: list[ScoreNote],
    phrases: list[PhraseSpan],
    tension_smooth: np.ndarray,
    cfg: PerformanceConfig,
) -> np.ndarray:
    """Generate natural eye-open curve with blinks placed in phrase rests/musical pauses."""
    n_frames = times.size
    if n_frames == 0:
        return np.zeros(0, dtype=np.float64)
    duration = float(times[-1])
    eye = np.ones(n_frames, dtype=np.float64)

    # Subtle emotional focus squint during intense belts (max -0.10, heavily damped)
    squint = 0.10 * np.clip(np.tanh(np.maximum(0.0, tension_smooth) * 0.8), 0.0, 1.0)
    eye -= squint

    # Candidate musical rest windows: phrase gaps (>=0.22s) + subtle note-boundary micro-breaths (>=0.04s)
    rest_spots: list[float] = []
    if phrases and phrases[0].start >= 0.45:
        rest_spots.append(max(0.25, phrases[0].start - 0.25))
    sung = [n for n in notes if n.lyric.strip() not in _REST_LYRICS and n.end_s > n.start_s]
    for a, b in zip(sung, sung[1:]):
        gap = b.start_s - a.end_s
        if gap >= 0.04:
            rest_spots.append(a.end_s + min(0.22, gap * 0.45))
    if phrases and duration - phrases[-1].end >= 0.45:
        rest_spots.append(phrases[-1].end + 0.28)
    rest_spots.sort()

    blink_centers: list[float] = []
    last_b = 0.0
    for spot in rest_spots:
        if spot - last_b >= cfg.blink_min_interval_s:
            while spot - last_b > cfg.blink_max_interval_s + 0.3:
                cand = last_b + cfg.blink_max_interval_s * 0.82
                if spot - cand < cfg.blink_min_interval_s * 0.75:
                    break
                last_b = cand
                if last_b < duration - 0.22:
                    blink_centers.append(last_b)
            if spot - last_b >= cfg.blink_min_interval_s and spot < duration - 0.18:
                blink_centers.append(spot)
                last_b = spot
    while duration - last_b > cfg.blink_max_interval_s:
        last_b += cfg.blink_max_interval_s * 0.82
        if last_b < duration - 0.20:
            blink_centers.append(last_b)

    # Asymmetric physiological blink profile: 60 ms close, 20 ms hold, 100 ms soft open
    for bc in blink_centers:
        for i in range(n_frames):
            dt = float(times[i]) - bc
            if -0.07 <= dt < -0.01:
                u = (dt + 0.07) / 0.06
                dip = 0.5 * (1.0 - math.cos(math.pi * u))
                eye[i] = min(eye[i], 1.0 - dip)
            elif -0.01 <= dt <= 0.01:
                eye[i] = 0.0
            elif 0.01 < dt <= 0.11:
                u = (dt - 0.01) / 0.10
                recover = 0.5 * (1.0 - math.cos(math.pi * u))
                eye[i] = min(eye[i], recover)

    return np.clip(eye, 0.0, 1.0)


def synthesize_performance_curves(
    timeline: ScoreTimeline,
    authored: AuthoredCurves,
    *,
    bpm: float = 120.0,
    config: PerformanceConfig | None = None,
) -> ScorePerformance:
    """Synthesize zero-jitter Live2D/Blender/AviUtl2 character curves from notes + authored lanes."""
    cfg = config or PerformanceConfig()
    dt = float(cfg.frame_dt)
    n_frames = max(1, int(timeline.mouth_curves.shape[0]))
    times = np.arange(n_frames, dtype=np.float64) * dt

    note_pitch, note_active, median_pitch = _build_note_tracks(timeline.notes, times)
    active_env = _gaussian_smooth_1d(note_active, 0.08, dt)

    # Zero-phase low-pass filtering of authored lanes (crushes 5-7 Hz vibrato on head/brows)
    mouth_open_lane = _gaussian_smooth_1d(authored.mouth_opening, cfg.mouth_sigma_s, dt)
    loud_for_mouth = _gaussian_smooth_1d(authored.loudness_db, cfg.energy_sigma_s, dt)
    loud_for_expr = _gaussian_smooth_1d(authored.loudness_db, cfg.brow_sigma_s, dt)
    tension_smooth = _gaussian_smooth_1d(authored.tension, cfg.brow_sigma_s, dt)
    breath_lane_smooth = _gaussian_smooth_1d(authored.breathiness, cfg.breath_sigma_s, dt)
    voicing_smooth = np.clip(_gaussian_smooth_1d(authored.voicing, 0.06, dt), 0.0, 1.0)

    # Continuous pitch contour: note MIDI + authored pitchDelta/pitd/vibrato -> heavy low-pass!
    raw_pitch_midi = note_pitch + (authored.pitch_delta_cents / 100.0)
    pitch_head_smooth = _gaussian_smooth_1d(raw_pitch_midi, cfg.head_pitch_sigma_s, dt)
    pitch_brow_smooth = _gaussian_smooth_1d(raw_pitch_midi, cfg.brow_sigma_s, dt)
    delta_semi_head = (pitch_head_smooth - median_pitch) * active_env
    delta_semi_brow = (pitch_brow_smooth - median_pitch) * active_env

    # Vocal energy envelope [0, 1] combining active singing + loudness + tension
    loud_norm = np.tanh(loud_for_expr / 10.0)  # [-1, 1], 0 dB -> 0
    energy = np.clip(active_env * (0.55 + 0.30 * loud_norm + 0.15 * np.tanh(tension_smooth)), 0.0, 1.0)
    phrases = _extract_phrases(timeline.notes, times, energy, cfg.phrase_gap_s)

    # 1. ParamMouthOpenY [0, 1]: phonetic base modulated by SynthV 2 mouthOpening + damped loudness/tension
    base_jaw = np.asarray(timeline.mouth_curves[:n_frames, 0], dtype=np.float64)
    lip_round = np.asarray(timeline.mouth_curves[:n_frames, 1], dtype=np.float64)
    lip_close = np.asarray(timeline.mouth_curves[:n_frames, 2], dtype=np.float64)
    v15 = np.asarray(timeline.viseme15_probs[:n_frames], dtype=np.float64)

    sounding = (base_jaw >= 0.02).astype(np.float64)
    open_gate = sounding * (1.0 - np.clip((lip_close - 0.55) / 0.35, 0.0, 1.0))
    mo_bias = (mouth_open_lane - 0.5) * 0.72 if authored.has_mouth_opening else np.zeros(n_frames)
    loud_bias = np.tanh(loud_for_mouth / 10.0) * 0.18 if authored.has_loudness else np.zeros(n_frames)
    tens_bias = np.tanh(tension_smooth) * 0.07 if authored.has_tension else np.zeros(n_frames)
    voicing_scale = 0.75 + 0.25 * voicing_smooth
    mouth_open_raw = np.clip(
        (base_jaw + open_gate * (mo_bias + loud_bias + tens_bias)) * voicing_scale,
        0.0,
        1.0,
    )
    mouth_open_raw[base_jaw < 0.02] = 0.0
    mouth_open = np.clip(_gaussian_smooth_1d(mouth_open_raw, 0.018, dt), 0.0, 1.0)
    mouth_open[mouth_open < 0.015] = 0.0

    # 2. ParamMouthForm [-1, 1]: vowel spread (E/ih positive, round negative) + gentle tension/mouthOpening
    base_form = (v15[:, 11] + v15[:, 12]) - 0.90 * np.clip(lip_round, 0.0, 1.0)
    form_mod = 0.14 * np.tanh(tension_smooth) - 0.10 * (mouth_open_lane - 0.5)
    mouth_form = np.clip(
        _gaussian_smooth_1d(base_form + open_gate * form_mod, 0.030, dt),
        -1.0,
        1.0,
    )

    # 3. ParamBreath [0, 1]: slow physiological cycle + anticipatory pre-phrase inhale + breathiness
    breath = 0.26 + 0.11 * np.sin(2.0 * math.pi * 0.22 * times)
    prev_end = -10.0
    for ph in phrases:
        gap = ph.start - prev_end
        if gap >= 0.22:
            lead = min(cfg.inhale_lead_s, max(0.18, gap * 0.75))
            t_in0 = max(0.0, ph.start - lead)
            t_peak = max(t_in0 + 0.04, ph.start - 0.05)
            ph_dur = max(0.25, ph.end - ph.start)
            amp = min(0.94, 0.62 + 0.24 * ph.peak_energy + 0.05 * min(ph_dur, 3.0))
            in_mask = (times >= t_in0) & (times <= t_peak)
            if np.any(in_mask):
                u = (times[in_mask] - t_in0) / max(1e-6, t_peak - t_in0)
                ramp = 0.5 * (1.0 - np.cos(math.pi * u))
                breath[in_mask] = np.maximum(breath[in_mask], 0.25 + (amp - 0.25) * ramp)
            ex_mask = (times > t_peak) & (times <= ph.end)
            if np.any(ex_mask):
                u = (times[ex_mask] - t_peak) / max(1e-6, ph.end - t_peak)
                breath[ex_mask] = amp * (1.0 - 0.68 * u) + 0.16 * u
        prev_end = ph.end
    if authored.has_breathiness:
        breath += 0.18 * np.clip(breath_lane_smooth, 0.0, 1.5) * active_env
    breath = np.clip(_gaussian_smooth_1d(breath, cfg.breath_sigma_s, dt), 0.0, 1.0)

    # 4. ParamAngleY [-30, 30] (head pitch deg): melodic lift + chorus energy swell, vibrato-free
    inten = float(cfg.intensity)
    head_pitch = inten * (
        (cfg.head_pitch_max_deg * 0.85) * np.tanh(delta_semi_head / 6.5)
        + (cfg.head_pitch_max_deg * 0.22) * np.tanh(loud_for_expr / 10.0) * active_env
    )
    head_pitch = np.clip(head_pitch, -30.0, 30.0)

    # 5. ParamAngleZ [-30, 30] (head sway deg): slow musical bar-coupled sway modulated by vocal presence
    bar_hz = max(0.20, min(0.65, (float(bpm) / 60.0) / 4.0))
    sway_raw = np.sin(2.0 * math.pi * bar_hz * times) * (0.28 + 0.72 * energy)
    head_tilt = inten * cfg.head_tilt_max_deg * _gaussian_smooth_1d(sway_raw, cfg.head_tilt_sigma_s, dt)
    head_tilt = np.clip(head_tilt, -30.0, 30.0)

    # 6. ParamBodyAngleZ [-10, 10]: lagged follow-through of head sway
    lag_steps = max(1, int(round(cfg.body_lag_s / dt)))
    tilted_lag = np.concatenate([np.zeros(lag_steps, dtype=np.float64), head_tilt[:-lag_steps]]) if lag_steps < n_frames else np.zeros(n_frames)
    body_tilt = np.clip(
        cfg.body_tilt_ratio * _gaussian_smooth_1d(tilted_lag, cfg.head_tilt_sigma_s * 1.15, dt),
        -10.0,
        10.0,
    )

    # 7. ParamBrowLY / ParamBrowRY [-1, 1]: damped pitch lift + tension + dynamic swell
    brow_raw = inten * (
        0.42 * np.tanh(delta_semi_brow / 7.0)
        + 0.34 * np.tanh(tension_smooth * 0.9) * active_env
        + 0.22 * np.tanh(loud_for_expr / 10.0) * active_env
    )
    brow_y = np.clip(_gaussian_smooth_1d(brow_raw, cfg.brow_sigma_s * 0.75, dt), -1.0, 1.0)

    # 8. ParamEyeLOpen / ParamEyeROpen [0, 1]: musical rest blinks + subtle belt focus
    eye_open = _schedule_musical_blinks(times, timeline.notes, phrases, tension_smooth, cfg)

    return ScorePerformance(
        timeline=timeline,
        frame_dt=dt,
        times=times,
        authored=authored,
        note_pitch_midi=note_pitch,
        note_active=note_active,
        mouth_open=mouth_open,
        mouth_form=mouth_form,
        breath=breath,
        head_pitch_deg=head_pitch,
        head_tilt_deg=head_tilt,
        body_tilt_deg=body_tilt,
        brow_y=brow_y,
        eye_open=eye_open,
        phrases=phrases,
        bpm=float(bpm),
    )


def parse_svp_performance(
    text: str,
    *,
    source_name: str = "score.svp",
    track: int | str | None = None,
    config: PerformanceConfig | None = None,
) -> ScorePerformance:
    """Parse Synthesizer V Studio 1 & 2 .svp notes AND authored performance curves."""
    cfg = config or PerformanceConfig()
    doc = json.loads(text)
    raw_tempos = doc.get("time", {}).get("tempo", []) or []
    tempos = [
        (float(t.get("position", 0.0)), float(t.get("bpm", 120.0)))
        for t in raw_tempos
        if isinstance(t, dict)
    ]
    bpm0 = tempos[0][1] if tempos else 120.0
    anchors = _build_tempo_map(tempos, SVP_BLICKS_PER_QUARTER)

    library_map: dict[str, dict[str, Any]] = {}
    for grp in doc.get("library", []) or []:
        if isinstance(grp, dict) and grp.get("uuid"):
            library_map[str(grp["uuid"])] = grp

    track_notes: dict[int, list[ScoreNote]] = {}
    track_names: dict[int, str] = {}
    track_param_lanes: dict[int, dict[str, tuple[str, list[tuple[float, float]]]]] = {}
    track_note_vbr: dict[int, list[tuple[float, float, float, float, float]]] = {}

    for idx, tr in enumerate(doc.get("tracks", []) or []):
        if not isinstance(tr, dict):
            continue
        track_names[idx] = str(tr.get("name") or f"Track {idx + 1}")
        bucket = track_notes.setdefault(idx, [])
        lanes = track_param_lanes.setdefault(idx, {})
        vbrs = track_note_vbr.setdefault(idx, [])

        def _ingest_group(grp: dict[str, Any], blick_off: float, pitch_off: int) -> None:
            for n in grp.get("notes", []) or []:
                if not isinstance(n, dict):
                    continue
                dur_b = float(n.get("duration", 0.0))
                if dur_b <= 0.0:
                    continue
                onset_b = blick_off + float(n.get("onset", 0.0))
                s_sec = _unit_to_sec(onset_b, anchors, SVP_BLICKS_PER_QUARTER)
                e_sec = _unit_to_sec(onset_b + dur_b, anchors, SVP_BLICKS_PER_QUARTER)
                bucket.append(
                    ScoreNote(
                        start_s=s_sec,
                        end_s=e_sec,
                        lyric=str(n.get("lyrics", "")),
                        phonemes=str(n.get("phonemes", "")),
                        pitch=int(n.get("pitch", 60)) + int(pitch_off),
                    )
                )
                attrs = n.get("attributes")
                if isinstance(attrs, dict):
                    depth_semi = float(attrs.get("dF0Vbr", 0.0) or 0.0)
                    freq_hz = float(attrs.get("fF0Vbr", 5.5) or 5.5)
                    v_start = float(attrs.get("tF0VbrStart", 0.25) or 0.25)
                    if depth_semi > 0.0 and e_sec - s_sec > v_start + 0.05:
                        vbrs.append((s_sec + v_start, e_sec, depth_semi * 100.0, freq_hz, 0.15))

            params = grp.get("parameters")
            if isinstance(params, dict):
                for key in ("mouthOpening", "loudness", "tension", "breathiness", "pitchDelta", "voicing", "vibratoEnv"):
                    lane_obj = params.get(key)
                    if not isinstance(lane_obj, dict):
                        continue
                    pts_b = _parse_svp_points(lane_obj.get("points"))
                    if not pts_b:
                        continue
                    mode = str(lane_obj.get("mode", "cubic"))
                    pts_sec = [
                        (_unit_to_sec(blick_off + b, anchors, SVP_BLICKS_PER_QUARTER), v)
                        for b, v in pts_b
                    ]
                    if key in lanes:
                        lanes[key] = (lanes[key][0], lanes[key][1] + pts_sec)
                    else:
                        lanes[key] = (mode, pts_sec)

        mg = tr.get("mainGroup")
        m_ref = tr.get("mainRef") or {}
        m_off = float(m_ref.get("blickOffset", 0.0)) if isinstance(m_ref, dict) else 0.0
        m_poff = int(m_ref.get("pitchOffset", 0)) if isinstance(m_ref, dict) else 0
        if isinstance(mg, dict):
            _ingest_group(mg, m_off, m_poff)
        for ref in tr.get("groups", []) or []:
            if not isinstance(ref, dict):
                continue
            gid = str(ref.get("groupID", ""))
            if gid in library_map:
                _ingest_group(
                    library_map[gid],
                    float(ref.get("blickOffset", 0.0)),
                    int(ref.get("pitchOffset", 0)),
                )

    sel_idx, infos = _select_track_index(track_notes, track_names, track)
    tl = _notes_to_timeline(
        track_notes.get(sel_idx, []),
        format_name="svp",
        source_name=source_name,
        tracks=infos,
        selected_track=sel_idx,
        frame_dt=cfg.frame_dt,
    )
    n_frames = max(1, int(tl.mouth_curves.shape[0]))
    grid = np.arange(n_frames, dtype=np.float64) * cfg.frame_dt
    lanes = track_param_lanes.get(sel_idx, {})

    def _lane(name: str, default: float, lo: float, hi: float) -> tuple[np.ndarray, bool]:
        if name not in lanes:
            return np.full(n_frames, default, dtype=np.float64), False
        mode, pts = lanes[name]
        arr = _eval_sparse_curve(pts, grid, mode=mode, default=default)
        return np.clip(arr, lo, hi), True

    mouth_opening, has_mo = _lane("mouthOpening", 0.5, 0.0, 1.0)
    loudness_db, has_loud = _lane("loudness", 0.0, -48.0, 24.0)
    tension, has_tens = _lane("tension", 0.0, -2.0, 2.0)
    breathiness, has_bre = _lane("breathiness", 0.0, -2.0, 2.0)
    pitch_delta, has_pit = _lane("pitchDelta", 0.0, -2400.0, 2400.0)
    voicing, _ = _lane("voicing", 1.0, 0.0, 1.0)
    vbr_env, _ = _lane("vibratoEnv", 1.0, 0.0, 2.0)

    for s_v, e_v, depth_cents, freq_hz, fade_s in track_note_vbr.get(sel_idx, []):
        m = (grid >= s_v) & (grid <= e_v)
        if np.any(m):
            t_rel = grid[m] - s_v
            env = np.minimum(1.0, t_rel / max(0.02, fade_s)) * vbr_env[m]
            pitch_delta[m] += depth_cents * 0.5 * env * np.sin(2.0 * math.pi * freq_hz * t_rel)
            has_pit = True

    authored = AuthoredCurves(
        mouth_opening=mouth_opening,
        loudness_db=loudness_db,
        tension=tension,
        breathiness=breathiness,
        pitch_delta_cents=pitch_delta,
        voicing=voicing,
        has_mouth_opening=has_mo,
        has_loudness=has_loud,
        has_tension=has_tens,
        has_breathiness=has_bre,
        has_pitch_delta=has_pit,
    )
    return synthesize_performance_curves(tl, authored, bpm=bpm0, config=cfg)


def _parse_inline_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in text.split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = _unquote(v.strip())
    return out


def _parse_inline_num_list(val: str) -> list[float]:
    s = val.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return [float(m) for m in _NUM_RE.findall(s)]


def parse_ustx_performance(
    text: str,
    *,
    source_name: str = "score.ustx",
    track: int | str | None = None,
    config: PerformanceConfig | None = None,
) -> ScorePerformance:
    """Parse OpenUtau .ustx notes, part-relative curves (pitd/dyn/bre/tenc/voic), pitch.data & vibrato."""
    cfg = config or PerformanceConfig()
    resolution = DEFAULT_TICKS_PER_QUARTER
    legacy_bpm = 120.0
    tempos: list[tuple[float, float]] = []
    track_names: dict[int, str] = {}
    raw_parts: list[dict[str, Any]] = []

    section: str | None = None
    cur_tempo: dict[str, float] | None = None
    cur_track_idx = -1
    cur_part: dict[str, Any] | None = None
    part_item_indent: int | None = None
    sub_section: str | None = None  # "notes" | "curves" | None
    note_item_indent: int | None = None
    cur_note: dict[str, Any] | None = None
    note_sub: str | None = None  # "pitch" | "pitch_data" | "vibrato" | "overrides" | "expr" | None
    cur_curve: dict[str, Any] | None = None
    curve_item_indent: int | None = None
    curve_list_key: str | None = None  # "xs" | "ys" | None

    def _flush_note() -> None:
        nonlocal cur_note, note_sub
        if cur_note is not None and cur_part is not None:
            cur_part["notes"].append(cur_note)
        cur_note = None
        note_sub = None

    def _flush_curve() -> None:
        nonlocal cur_curve, curve_list_key
        if cur_curve is not None and cur_part is not None:
            cur_part["curves"].append(cur_curve)
        cur_curve = None
        curve_list_key = None

    def _flush_part() -> None:
        nonlocal cur_part, sub_section, note_item_indent, curve_item_indent
        _flush_note()
        _flush_curve()
        if cur_part is not None:
            raw_parts.append(cur_part)
        cur_part = None
        sub_section = None
        note_item_indent = None
        curve_item_indent = None

    def _flush_tempo() -> None:
        nonlocal cur_tempo
        if cur_tempo is not None and "bpm" in cur_tempo:
            tempos.append((cur_tempo.get("position", 0.0), cur_tempo["bpm"]))
        cur_tempo = None

    for raw in text.splitlines():
        st = raw.strip()
        if not st or st.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent == 0 and not st.startswith("-"):
            _flush_tempo()
            _flush_part()
            part_item_indent = None
            if ":" not in st:
                continue
            k, v = st.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "bpm" and v:
                legacy_bpm = float(v)
                section = None
            elif k == "resolution" and v:
                resolution = float(v)
                section = None
            elif k in ("tempos", "tracks", "voice_parts", "voiceParts"):
                section = "voice_parts" if k in ("voice_parts", "voiceParts") else k
            else:
                section = None
            continue

        if section == "tempos":
            if st.startswith("- "):
                _flush_tempo()
                cur_tempo = {}
                st = st[2:].strip()
            if cur_tempo is not None and ":" in st:
                k, v = st.split(":", 1)
                if k.strip() in ("position", "bpm"):
                    cur_tempo[k.strip()] = float(_unquote(v))
            continue

        if section == "tracks":
            if indent <= 2 and st.startswith("- "):
                cur_track_idx += 1
                track_names.setdefault(cur_track_idx, f"Track {cur_track_idx + 1}")
                st = st[2:].strip()
            if cur_track_idx >= 0 and indent <= 4 and ":" in st:
                k, v = st.split(":", 1)
                if k.strip() in ("track_name", "trackName", "singer") and v.strip():
                    val = _unquote(v)
                    if val and (k.strip() != "singer" or track_names[cur_track_idx].startswith("Track ")):
                        track_names[cur_track_idx] = val
            continue

        if section != "voice_parts":
            continue

        if st.startswith("- ") and (part_item_indent is None or indent <= part_item_indent):
            part_item_indent = indent
            _flush_part()
            cur_part = {"track_no": 0, "position": 0.0, "notes": [], "curves": []}
            st = st[2:].strip()
            if ":" in st:
                k, v = st.split(":", 1)
                if k.strip() in ("track_no", "trackNo") and v.strip():
                    cur_part["track_no"] = int(float(v.strip()))
                elif k.strip() == "position" and v.strip():
                    cur_part["position"] = float(v.strip())
            continue

        if cur_part is None:
            continue

        # Detect top-level part keys (notes:, curves:, masked_curves:, position:, track_no:)
        part_key_max_indent = (part_item_indent or 0) + 2
        if not st.startswith("-") and indent <= part_key_max_indent and ":" in st:
            k, v = st.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "notes":
                _flush_curve()
                sub_section = "notes" if v != "[]" else None
                note_item_indent = None
                continue
            if k == "curves":
                _flush_note()
                sub_section = "curves" if v != "[]" else None
                curve_item_indent = None
                continue
            if k in ("masked_curves", "merge_gap_phonemes", "wave_parts"):
                _flush_note()
                _flush_curve()
                sub_section = None
                continue
            if k in ("track_no", "trackNo") and v:
                cur_part["track_no"] = int(float(v))
                continue
            if k == "position" and v:
                cur_part["position"] = float(v)
                continue

        if sub_section == "notes":
            if st.startswith("- ") and (note_item_indent is None or indent <= note_item_indent):
                note_item_indent = indent
                _flush_note()
                cur_note = {
                    "position": 0.0,
                    "duration": 0.0,
                    "tone": 60,
                    "lyric": "",
                    "overrides": [],
                    "pitch_data": [],
                    "vibrato": {},
                    "exprs": [],
                }
                st = st[2:].strip()
                if ":" in st:
                    k, v = st.split(":", 1)
                    k, v = k.strip(), _unquote(v)
                    if k in ("position", "duration"):
                        cur_note[k] = float(v or 0.0)
                    elif k == "tone":
                        cur_note["tone"] = int(float(v or 60))
                    elif k == "lyric":
                        cur_note["lyric"] = v
                continue
            if cur_note is None:
                continue
            note_field_indent = (note_item_indent or 0) + 2
            if not st.startswith("-") and indent <= note_field_indent and ":" in st:
                k, v = st.split(":", 1)
                k, v_raw = k.strip(), v.strip()
                v_unq = _unquote(v_raw)
                if k in ("position", "duration") and v_unq:
                    cur_note[k] = float(v_unq)
                    note_sub = None
                elif k == "tone" and v_unq:
                    cur_note["tone"] = int(float(v_unq))
                    note_sub = None
                elif k == "lyric":
                    cur_note["lyric"] = v_unq
                    note_sub = None
                elif k == "pitch":
                    note_sub = "pitch"
                elif k == "vibrato":
                    m = _INLINE_MAP_RE.search(v_raw)
                    if m:
                        for vk, vv in _parse_inline_kv(m.group(1)).items():
                            try:
                                cur_note["vibrato"][vk] = float(vv)
                            except ValueError:
                                pass
                        note_sub = None
                    else:
                        note_sub = "vibrato"
                elif k == "phoneme_overrides":
                    note_sub = "overrides" if v_raw != "[]" else None
                elif k == "phoneme_expressions":
                    note_sub = "expr" if v_raw != "[]" else None
                else:
                    note_sub = None
                continue
            if note_sub == "pitch":
                if st.startswith("data:"):
                    note_sub = "pitch_data" if st.split(":", 1)[1].strip() != "[]" else "pitch"
            elif note_sub == "pitch_data":
                if st.startswith("- "):
                    m = _INLINE_MAP_RE.search(st)
                    if m:
                        kv = _parse_inline_kv(m.group(1))
                        cur_note["pitch_data"].append(
                            (float(kv.get("x", 0.0)), float(kv.get("y", 0.0)), kv.get("shape", "io"))
                        )
                    else:
                        cur_note["pitch_data"].append([0.0, 0.0, "io"])
                        rest = st[2:].strip()
                        if ":" in rest:
                            rk, rv = rest.split(":", 1)
                            rk = rk.strip()
                            if rk == "x":
                                cur_note["pitch_data"][-1][0] = float(_unquote(rv))
                            elif rk == "y":
                                cur_note["pitch_data"][-1][1] = float(_unquote(rv))
                            elif rk == "shape":
                                cur_note["pitch_data"][-1][2] = _unquote(rv)
                elif ":" in st and cur_note["pitch_data"] and isinstance(cur_note["pitch_data"][-1], list):
                    rk, rv = st.split(":", 1)
                    rk = rk.strip()
                    if rk == "x":
                        cur_note["pitch_data"][-1][0] = float(_unquote(rv))
                    elif rk == "y":
                        cur_note["pitch_data"][-1][1] = float(_unquote(rv))
                    elif rk == "shape":
                        cur_note["pitch_data"][-1][2] = _unquote(rv)
            elif note_sub == "vibrato" and ":" in st:
                vk, vv = st.split(":", 1)
                try:
                    cur_note["vibrato"][vk.strip()] = float(_unquote(vv))
                except ValueError:
                    pass
            elif note_sub == "overrides" and "phoneme:" in st:
                ph = _unquote(st.split("phoneme:", 1)[1].split(",")[0].rstrip("}"))
                if ph:
                    cur_note["overrides"].append(ph)
            elif note_sub == "expr":
                if st.startswith("- "):
                    m = _INLINE_MAP_RE.search(st)
                    if m:
                        kv = _parse_inline_kv(m.group(1))
                        if "abbr" in kv and "value" in kv:
                            cur_note["exprs"].append((kv["abbr"].lower(), float(kv["value"])))
                    else:
                        cur_note["exprs"].append({"abbr": "", "value": 0.0})
                        rest = st[2:].strip()
                        if ":" in rest:
                            ek, ev = rest.split(":", 1)
                            if ek.strip() == "abbr":
                                cur_note["exprs"][-1]["abbr"] = _unquote(ev).lower()
                            elif ek.strip() == "value":
                                cur_note["exprs"][-1]["value"] = float(_unquote(ev))
                elif ":" in st and cur_note["exprs"] and isinstance(cur_note["exprs"][-1], dict):
                    ek, ev = st.split(":", 1)
                    if ek.strip() == "abbr":
                        cur_note["exprs"][-1]["abbr"] = _unquote(ev).lower()
                    elif ek.strip() == "value":
                        cur_note["exprs"][-1]["value"] = float(_unquote(ev))

        elif sub_section == "curves":
            if st.startswith("- ") and (curve_item_indent is None or indent <= curve_item_indent):
                curve_item_indent = indent
                _flush_curve()
                cur_curve = {"abbr": "", "xs": [], "ys": []}
                st = st[2:].strip()
                if ":" in st:
                    k, v = st.split(":", 1)
                    k, v = k.strip(), v.strip()
                    if k == "abbr":
                        cur_curve["abbr"] = _unquote(v).lower()
                    elif k in ("xs", "ys"):
                        cur_curve[k] = _parse_inline_num_list(v)
                        curve_list_key = None if "[" in v else k
                continue
            if cur_curve is None:
                continue
            if st.startswith("- ") and curve_list_key in ("xs", "ys"):
                val_s = st[2:].strip()
                if val_s:
                    cur_curve[curve_list_key].append(float(val_s))
            elif ":" in st:
                k, v = st.split(":", 1)
                k, v = k.strip(), v.strip()
                if k == "abbr":
                    cur_curve["abbr"] = _unquote(v).lower()
                    curve_list_key = None
                elif k in ("xs", "ys"):
                    if "[" in v:
                        cur_curve[k] = _parse_inline_num_list(v)
                        curve_list_key = None
                    else:
                        curve_list_key = k

    _flush_tempo()
    _flush_part()
    if not tempos:
        tempos = [(0.0, legacy_bpm)]
    bpm0 = tempos[0][1]
    anchors = _build_tempo_map(tempos, resolution)

    track_notes: dict[int, list[ScoreNote]] = {}
    track_curves: dict[int, dict[str, list[tuple[float, float]]]] = {}
    track_note_meta: dict[int, list[tuple[float, float, list[Any], dict[str, float], list[Any]]]] = {}

    for part in raw_parts:
        t_idx = int(part["track_no"])
        p_off = float(part["position"])
        bucket = track_notes.setdefault(t_idx, [])
        cmap = track_curves.setdefault(t_idx, {})
        nmeta = track_note_meta.setdefault(t_idx, [])
        for n in part["notes"]:
            dur_t = float(n.get("duration", 0.0))
            if dur_t <= 0.0:
                continue
            s_tick = p_off + float(n.get("position", 0.0))
            e_tick = s_tick + dur_t
            s_sec = _unit_to_sec(s_tick, anchors, resolution)
            e_sec = _unit_to_sec(e_tick, anchors, resolution)
            ph_str = " ".join(n.get("overrides", []))
            bucket.append(
                ScoreNote(
                    start_s=s_sec,
                    end_s=e_sec,
                    lyric=str(n.get("lyric", "")),
                    phonemes=ph_str,
                    pitch=int(n.get("tone", 60)),
                )
            )
            nmeta.append((s_sec, e_sec, n.get("pitch_data", []), n.get("vibrato", {}), n.get("exprs", [])))

        for cv in part["curves"]:
            abbr = str(cv.get("abbr", "")).lower()
            xs = cv.get("xs", [])
            ys = cv.get("ys", [])
            if not abbr or not xs or len(xs) != len(ys):
                continue
            pts = [(_unit_to_sec(p_off + float(x), anchors, resolution), float(y)) for x, y in zip(xs, ys)]
            cmap.setdefault(abbr, []).extend(pts)

    sel_idx, infos = _select_track_index(track_notes, track_names, track)
    tl = _notes_to_timeline(
        track_notes.get(sel_idx, []),
        format_name="ustx",
        source_name=source_name,
        tracks=infos,
        selected_track=sel_idx,
        frame_dt=cfg.frame_dt,
    )
    n_frames = max(1, int(tl.mouth_curves.shape[0]))
    grid = np.arange(n_frames, dtype=np.float64) * cfg.frame_dt
    cmap = track_curves.get(sel_idx, {})

    pitch_delta = np.zeros(n_frames, dtype=np.float64)
    loudness_db = np.zeros(n_frames, dtype=np.float64)
    breathiness = np.zeros(n_frames, dtype=np.float64)
    tension = np.zeros(n_frames, dtype=np.float64)
    voicing = np.ones(n_frames, dtype=np.float64)
    has_pit = has_loud = has_bre = has_tens = False

    if "pitd" in cmap:
        pitch_delta = np.clip(_eval_sparse_curve(cmap["pitd"], grid, mode="linear", default=0.0), -2400.0, 2400.0)
        has_pit = True
    if "dyn" in cmap:
        loudness_db = np.clip(_eval_sparse_curve(cmap["dyn"], grid, mode="linear", default=0.0) * 0.1, -24.0, 12.0)
        has_loud = True
    elif "ene" in cmap:
        loudness_db = np.clip(_eval_sparse_curve(cmap["ene"], grid, mode="linear", default=0.0) * 0.08, -12.0, 12.0)
        has_loud = True
    for bre_key in ("brec", "bre"):
        if bre_key in cmap:
            breathiness = np.clip(_eval_sparse_curve(cmap[bre_key], grid, mode="linear", default=0.0) / 100.0, 0.0, 1.5)
            has_bre = True
            break
    for tens_key in ("tenc", "tens"):
        if tens_key in cmap:
            tension = np.clip(_eval_sparse_curve(cmap[tens_key], grid, mode="linear", default=0.0) / 100.0, -1.5, 1.5)
            has_tens = True
            break
    if "voic" in cmap:
        voicing = np.clip(_eval_sparse_curve(cmap["voic"], grid, mode="linear", default=100.0) / 100.0, 0.0, 1.0)

    # Fold note-level pitch.data glides, vibrato, and per-note phoneme_expressions
    for s_sec, e_sec, pdata, vbr, exprs in track_note_meta.get(sel_idx, []):
        dur = e_sec - s_sec
        if pdata and len(pdata) >= 2:
            pts_p = [(s_sec + float(pt[0]) * 0.001, float(pt[1]) * 10.0) for pt in pdata]
            t0_p, t1_p = pts_p[0][0], pts_p[-1][0]
            m = (grid >= max(0.0, t0_p)) & (grid <= min(float(grid[-1]), t1_p))
            if np.any(m):
                pitch_delta[m] += _eval_sparse_curve(pts_p, grid[m], mode="cosine", default=0.0)
                has_pit = True
        v_len_pct = float(vbr.get("length", 0.0) or 0.0)
        v_depth = float(vbr.get("depth", 0.0) or 0.0)
        v_period_ms = float(vbr.get("period", 175.0) or 175.0)
        if v_len_pct > 1.0 and v_depth > 0.0 and v_period_ms > 20.0:
            v_start = e_sec - dur * (v_len_pct / 100.0)
            v_in = max(0.02, (e_sec - v_start) * (float(vbr.get("in", 10.0)) / 100.0))
            v_out = max(0.02, (e_sec - v_start) * (float(vbr.get("out", 10.0)) / 100.0))
            m = (grid >= v_start) & (grid <= e_sec)
            if np.any(m):
                t_rel = grid[m] - v_start
                env = np.minimum(1.0, t_rel / v_in) * np.minimum(1.0, (e_sec - grid[m]) / v_out)
                freq = 1000.0 / v_period_ms
                pitch_delta[m] += v_depth * 0.5 * env * np.sin(2.0 * math.pi * freq * t_rel)
                has_pit = True
        for ex in exprs:
            ab, val = (ex["abbr"], float(ex["value"])) if isinstance(ex, dict) else (ex[0], float(ex[1]))
            m = (grid >= s_sec) & (grid <= e_sec)
            if not np.any(m):
                continue
            if ab == "dyn":
                loudness_db[m] += val * 0.1
                has_loud = True
            elif ab in ("bre", "brec"):
                breathiness[m] = np.clip(breathiness[m] + val / 100.0, 0.0, 1.5)
                has_bre = True
            elif ab in ("tenc", "tens"):
                tension[m] = np.clip(tension[m] + val / 100.0, -1.5, 1.5)
                has_tens = True

    authored = AuthoredCurves(
        mouth_opening=np.full(n_frames, 0.5, dtype=np.float64),
        loudness_db=np.clip(loudness_db, -24.0, 12.0),
        tension=np.clip(tension, -1.5, 1.5),
        breathiness=np.clip(breathiness, 0.0, 1.5),
        pitch_delta_cents=np.clip(pitch_delta, -2400.0, 2400.0),
        voicing=voicing,
        has_mouth_opening=False,
        has_loudness=has_loud,
        has_tension=has_tens,
        has_breathiness=has_bre,
        has_pitch_delta=has_pit,
    )
    return synthesize_performance_curves(tl, authored, bpm=bpm0, config=cfg)


def load_score_performance(
    path: str | Path,
    *,
    track: int | str | None = None,
    config: PerformanceConfig | None = None,
) -> ScorePerformance:
    """Load any supported vocal score (.svp, .ustx, .ust, .vsqx, .lab) into a ScorePerformance."""
    p = Path(path)
    ext = p.suffix.lower()
    raw_bytes = p.read_bytes()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("cp932", errors="replace")
    if ext == ".svp":
        return parse_svp_performance(text, source_name=p.name, track=track, config=config)
    if ext == ".ustx":
        return parse_ustx_performance(text, source_name=p.name, track=track, config=config)
    cfg = config or PerformanceConfig()
    tl = load_score_file(p, track=track)
    n_frames = max(1, int(tl.mouth_curves.shape[0]))
    authored = AuthoredCurves(
        mouth_opening=np.full(n_frames, 0.5, dtype=np.float64),
        loudness_db=np.zeros(n_frames, dtype=np.float64),
        tension=np.zeros(n_frames, dtype=np.float64),
        breathiness=np.zeros(n_frames, dtype=np.float64),
        pitch_delta_cents=np.zeros(n_frames, dtype=np.float64),
        voicing=np.ones(n_frames, dtype=np.float64),
    )
    return synthesize_performance_curves(tl, authored, config=cfg)


# ---------------------------------------------------------------------------
# Exporters: Live2D Cubism .motion3.json, Blender 5.2 F-Curves, AviUtl2 .object
# ---------------------------------------------------------------------------

def _decimate_curve(times: np.ndarray, values: np.ndarray, eps: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker curve decimation preserving exact endpoints and extrema."""
    n = len(times)
    if n <= 2:
        return [(float(times[i]), float(values[i])) for i in range(n)]
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        ta, va = float(times[a]), float(values[a])
        tb, vb = float(times[b]), float(values[b])
        dt = max(1e-9, tb - ta)
        idx = np.arange(a + 1, b)
        interp = va + (vb - va) * ((times[idx] - ta) / dt)
        errs = np.abs(values[idx] - interp)
        rel_max = int(np.argmax(errs))
        if float(errs[rel_max]) > eps:
            split = a + 1 + rel_max
            keep[split] = True
            stack.append((a, split))
            stack.append((split, b))
    return [(float(times[i]), float(values[i])) for i in range(n) if keep[i]]


def _pack_cubism_segments(
    points: list[tuple[float, float]],
    *,
    lo: float,
    hi: float,
    use_bezier: bool = True,
) -> tuple[list[float], int, int]:
    """Encode points as CubismSpecs restricted-X Bezier (type 1) or Linear (type 0) segments."""
    if not points:
        return [0.0, round(float(np.clip(0.0, lo, hi)), 4)], 0, 1
    if len(points) == 1:
        t0, v0 = points[0]
        return [round(t0, 4), round(float(np.clip(v0, lo, hi)), 4)], 0, 1

    ts = np.asarray([p[0] for p in points], dtype=np.float64)
    vs = np.clip(np.asarray([p[1] for p in points], dtype=np.float64), lo, hi)
    slopes = _monotone_slopes(ts, vs) if use_bezier else np.zeros_like(ts)

    segs: list[float] = [round(float(ts[0]), 4), round(float(vs[0]), 4)]
    seg_count = 0
    pt_count = 1
    for i in range(len(points) - 1):
        t0, t1 = float(ts[i]), float(ts[i + 1])
        v0, v1 = float(vs[i]), float(vs[i + 1])
        dt = t1 - t0
        if dt <= 1e-6:
            continue
        if use_bezier:
            # CubismSpecs AreBeziersRestricted=true: P1.t = P0.t + dt/3, P2.t = P0.t + 2*dt/3
            c1t = t0 + dt / 3.0
            c2t = t0 + 2.0 * dt / 3.0
            c1v = float(np.clip(v0 + slopes[i] * dt / 3.0, lo, hi))
            c2v = float(np.clip(v1 - slopes[i + 1] * dt / 3.0, lo, hi))
            segs.extend([1, round(c1t, 4), round(c1v, 4), round(c2t, 4), round(c2v, 4), round(t1, 4), round(v1, 4)])
            seg_count += 1
            pt_count += 3
        else:
            segs.extend([0, round(t1, 4), round(v1, 4)])
            seg_count += 1
            pt_count += 1
    return segs, seg_count, pt_count


def export_performance_motion3_json(
    perf: ScorePerformance,
    *,
    fps: float = 30.0,
    use_bezier: bool = True,
    include_user_data: bool = True,
) -> str:
    """Export CubismSpecs-compliant Live2D .motion3.json with full expressive performance curves."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    times = perf.times
    duration = round(float(perf.duration if perf.duration > 0.0 else (times[-1] if times.size else 0.02)), 4)

    def _extend_end(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if times.size == 0:
            return np.asarray([0.0, 0.02]), np.asarray([0.0, 0.0])
        if duration > float(times[-1]) + 1e-4:
            return np.append(times, duration), np.append(arr, arr[-1])
        return times, arr

    specs: list[tuple[str, str, np.ndarray, float, tuple[float, float]]] = [
        ("Model", "LipSync", perf.mouth_open, 0.012, (0.0, 1.0)),
        ("Parameter", "ParamMouthOpenY", perf.mouth_open, 0.012, LIVE2D_PARAM_BOUNDS["ParamMouthOpenY"]),
        ("Parameter", "ParamMouthForm", perf.mouth_form, 0.018, LIVE2D_PARAM_BOUNDS["ParamMouthForm"]),
        ("Parameter", "ParamBreath", perf.breath, 0.015, LIVE2D_PARAM_BOUNDS["ParamBreath"]),
        ("Parameter", "ParamAngleY", perf.head_pitch_deg, 0.14, LIVE2D_PARAM_BOUNDS["ParamAngleY"]),
        ("Parameter", "ParamAngleZ", perf.head_tilt_deg, 0.14, LIVE2D_PARAM_BOUNDS["ParamAngleZ"]),
        ("Parameter", "ParamBodyAngleZ", perf.body_tilt_deg, 0.08, LIVE2D_PARAM_BOUNDS["ParamBodyAngleZ"]),
        ("Parameter", "ParamBrowLY", perf.brow_y, 0.015, LIVE2D_PARAM_BOUNDS["ParamBrowLY"]),
        ("Parameter", "ParamBrowRY", perf.brow_y, 0.015, LIVE2D_PARAM_BOUNDS["ParamBrowRY"]),
        ("Parameter", "ParamEyeLOpen", perf.eye_open, 0.012, LIVE2D_PARAM_BOUNDS["ParamEyeLOpen"]),
        ("Parameter", "ParamEyeROpen", perf.eye_open, 0.012, LIVE2D_PARAM_BOUNDS["ParamEyeROpen"]),
    ]

    curve_entries: list[dict[str, Any]] = []
    total_segs = 0
    total_pts = 0
    for target, param_id, series, eps, (lo, hi) in specs:
        t_arr, v_arr = _extend_end(series)
        pts = _decimate_curve(t_arr, np.clip(v_arr, lo, hi), eps)
        segs, n_seg, n_pt = _pack_cubism_segments(pts, lo=lo, hi=hi, use_bezier=use_bezier)
        curve_entries.append({"Target": target, "Id": param_id, "Segments": segs})
        total_segs += n_seg
        total_pts += n_pt

    meta: dict[str, Any] = {
        "Duration": duration,
        "Fps": round(float(fps), 3),
        "Loop": False,
        "AreBeziersRestricted": True,
        "FadeInTime": 0.0,
        "FadeOutTime": 0.0,
        "CurveCount": len(curve_entries),
        "TotalSegmentCount": total_segs,
        "TotalPointCount": total_pts,
    }
    payload: dict[str, Any] = {"Version": 3, "Meta": meta, "Curves": curve_entries}

    if include_user_data and perf.phrases:
        user_data = [
            {"Time": round(float(ph.start), 4), "Value": f"phrase:{ph.text}"}
            for ph in perf.phrases
        ]
        meta["UserDataCount"] = len(user_data)
        meta["TotalUserDataSize"] = sum(len(u["Value"].encode("utf-8")) for u in user_data)
        payload["UserData"] = user_data

    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def export_performance_blender_py(
    perf: ScorePerformance,
    *,
    fps: float = 24.0,
    object_name: str = "CharacterHead",
    apply_transform: bool = False,
) -> str:
    """Export a self-contained Blender 4.4+/5.2 LTS F-Curve script (Slotted Actions compatible)."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    channels: dict[str, tuple[np.ndarray, float]] = {
        "mouth_open": (perf.mouth_open, 0.012),
        "mouth_form": (perf.mouth_form, 0.018),
        "breath": (perf.breath, 0.015),
        "head_pitch_deg": (perf.head_pitch_deg, 0.14),
        "head_tilt_deg": (perf.head_tilt_deg, 0.14),
        "body_tilt_deg": (perf.body_tilt_deg, 0.08),
        "brow_y": (perf.brow_y, 0.015),
        "eye_open": (perf.eye_open, 0.012),
    }
    decimated: dict[str, list[tuple[float, float]]] = {}
    for name, (arr, eps) in channels.items():
        pts = _decimate_curve(perf.times, arr, eps)
        decimated[name] = [(round(t * fps + 1.0, 3), round(v, 4)) for t, v in pts]
    cues_data = [(round(c.start * fps + 1.0, 3), c.value) for c in perf.timeline.cues]

    lines = [
        "import math",
        "import bpy",
        "",
        f"OBJ_NAME = {object_name!r}",
        f"FPS = {float(fps)}",
        f"APPLY_TRANSFORM = {bool(apply_transform)!r}",
        f"SHAPES = {list(RHUBARB_SHAPES)!r}",
        "SHAPE_TO_IDX = {s: i for i, s in enumerate(SHAPES)}",
        f"MOUTH_CUES = {cues_data!r}",
        f"PERF_CHANNELS = {decimated!r}",
        "",
        "def _iter_action_fcurves(action):",
        "    if hasattr(action, 'fcurves'):",
        "        return list(action.fcurves)",
        "    out = []",
        "    for layer in getattr(action, 'layers', ()):",
        "        for strip in getattr(layer, 'strips', ()):",
        "            for bag in getattr(strip, 'channelbags', ()):",
        "                out.extend(getattr(bag, 'fcurves', ()))",
        "    return out",
        "",
        "obj = bpy.data.objects.get(OBJ_NAME)",
        "if obj is None:",
        "    raise RuntimeError(f'Blender object {OBJ_NAME!r} not found')",
        "",
        "bpy.context.scene.render.fps = int(round(FPS))",
        "if 'rhubarb_viseme' not in obj:",
        "    obj['rhubarb_viseme'] = 0",
        "for frame, shape in MOUTH_CUES:",
        "    obj['rhubarb_viseme'] = SHAPE_TO_IDX.get(shape, 0)",
        "    obj.keyframe_insert(data_path='[\"rhubarb_viseme\"]', frame=frame)",
        "",
        "for prop_name, pts in PERF_CHANNELS.items():",
        "    if prop_name not in obj:",
        "        obj[prop_name] = 0.0",
        "    dp = f'[\"{prop_name}\"]'",
        "    for frame, val in pts:",
        "        obj[prop_name] = float(val)",
        "        obj.keyframe_insert(data_path=dp, frame=frame)",
        "",
        "if APPLY_TRANSFORM:",
        "    for frame, deg in PERF_CHANNELS['head_pitch_deg']:",
        "        obj.rotation_euler[0] = math.radians(deg)",
        "        obj.keyframe_insert(data_path='rotation_euler', index=0, frame=frame)",
        "    for frame, deg in PERF_CHANNELS['head_tilt_deg']:",
        "        obj.rotation_euler[1] = math.radians(deg)",
        "        obj.keyframe_insert(data_path='rotation_euler', index=1, frame=frame)",
        "",
        "if obj.animation_data and obj.animation_data.action:",
        "    for fc in _iter_action_fcurves(obj.animation_data.action):",
        "        if fc.data_path == '[\"rhubarb_viseme\"]':",
        "            for kp in fc.keyframe_points:",
        "                kp.interpolation = 'CONSTANT'",
        "        else:",
        "            for kp in fc.keyframe_points:",
        "                kp.interpolation = 'BEZIER'",
        "                kp.handle_left_type = 'AUTO_CLAMPED'",
        "                kp.handle_right_type = 'AUTO_CLAMPED'",
        "",
    ]
    return "\n".join(lines)


def export_performance_aviutl2_object(
    perf: ScorePerformance,
    *,
    fps: float = 30.0,
    include_viseme_layer: bool = True,
) -> str:
    """Export UTF-8 AviUtl2 (ExEdit2) multi-object .object snippet (0-based layers, exact Japanese keys)."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    out: list[str] = []
    idx = 0

    # Layer 0: Timed musical phrase lyrics with energy-coupled scale & pitch-coupled lift
    last_l0_end = -1
    for ph in perf.phrases:
        f0 = max(last_l0_end + 1, int(round(ph.start * fps)))
        f1 = max(f0 + 1, int(round(ph.end * fps)) - 1)
        last_l0_end = f1
        mask = (perf.times >= ph.start) & (perf.times <= ph.end)
        mean_pitch_deg = float(np.mean(perf.head_pitch_deg[mask])) if np.any(mask) else 0.0
        scale = 100.0 + 10.0 * float(np.clip(ph.peak_energy, 0.0, 1.0))
        y_pos = 320.0 - mean_pitch_deg * 2.5
        out.extend([
            f"[{idx}]",
            "layer=0",
            f"frame={f0},{f1}",
            f"[{idx}.0]",
            "effect.name=テキスト",
            "サイズ=64.00",
            "字間=0.00",
            "行間=0.00",
            "表示速度=0.00",
            "フォント=Yu Gothic UI",
            "文字色=ffffff",
            "影・縁色=000000",
            "文字装飾=標準文字",
            "文字揃え=中央揃え[中]",
            "B=0",
            "I=0",
            f"テキスト={ph.text}",
            f"[{idx}.1]",
            "effect.name=標準描画",
            "X=0.00",
            f"Y={y_pos:.2f}",
            "Z=0.00",
            f"拡大率={scale:.2f}",
            "透明度=0.0",
            "回転=0.00",
        ])
        idx += 1

    # Layer 1: Damped singing performance motion blocks (breath Y bob, head sway rotation, energy zoom)
    step_s = max(0.25, 60.0 / max(40.0, perf.bpm))  # one musical beat per motion block
    total_f = max(2, int(round(perf.duration * fps)))
    n_blocks = max(1, int(math.ceil(perf.duration / step_s)))
    last_l1_end = -1
    for b in range(n_blocks):
        t0 = b * step_s
        t1 = min(perf.duration, (b + 1) * step_s)
        f0 = max(last_l1_end + 1, int(round(t0 * fps)))
        f1 = min(total_f, max(f0 + 1, int(round(t1 * fps)) - 1))
        if f0 >= total_f:
            break
        last_l1_end = f1
        mask = (perf.times >= t0) & (perf.times <= t1)
        if not np.any(mask):
            continue
        y_bob = -float(np.mean(perf.breath[mask]) - 0.3) * 18.0 - float(np.mean(perf.head_pitch_deg[mask])) * 0.8
        rot_z = float(np.mean(perf.head_tilt_deg[mask]))
        zoom = 100.0 + float(np.mean(perf.mouth_open[mask])) * 4.5 + float(np.mean(perf.brow_y[mask])) * 2.0
        tag = f"breath={float(np.mean(perf.breath[mask])):.2f} brow={float(np.mean(perf.brow_y[mask])):+.2f}"
        out.extend([
            f"[{idx}]",
            "layer=1",
            f"frame={f0},{f1}",
            f"[{idx}.0]",
            "effect.name=テキスト",
            "サイズ=24.00",
            "字間=0.00",
            "行間=0.00",
            "表示速度=0.00",
            "フォント=Yu Gothic UI",
            "文字色=cccccc",
            "影・縁色=000000",
            "文字装飾=標準文字",
            "文字揃え=左寄せ[上]",
            "B=0",
            "I=0",
            f"テキスト={tag}",
            f"[{idx}.1]",
            "effect.name=標準描画",
            "X=0.00",
            f"Y={y_bob:.2f}",
            "Z=0.00",
            f"拡大率={zoom:.2f}",
            "透明度=0.0",
            f"回転={rot_z:.2f}",
        ])
        idx += 1

    # Layer 2: Viseme mouth cues aligned to exact score timing
    if include_viseme_layer:
        last_l2_end = -1
        for cue in perf.timeline.cues:
            f0 = max(last_l2_end + 1, int(round(cue.start * fps)))
            f1 = max(f0 + 1, int(round(cue.end * fps)) - 1)
            last_l2_end = f1
            out.extend([
                f"[{idx}]",
                "layer=2",
                f"frame={f0},{f1}",
                f"[{idx}.0]",
                "effect.name=テキスト",
                "サイズ=32.00",
                "字間=0.00",
                "行間=0.00",
                "表示速度=0.00",
                "フォント=Yu Gothic UI",
                "文字色=ffe08a",
                "影・縁色=000000",
                "文字装飾=標準文字",
                "文字揃え=左寄せ[上]",
                "B=0",
                "I=0",
                f"テキスト={cue.value}",
                f"[{idx}.1]",
                "effect.name=標準描画",
                "X=-480.00",
                "Y=-260.00",
                "Z=0.00",
                "拡大率=100.00",
                "透明度=0.0",
                "回転=0.00",
            ])
            idx += 1

    return "\n".join(out) + "\n"
