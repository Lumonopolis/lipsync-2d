"""Bridge to bundled pure-NumPy core (or repo lipsync_2d during local dev) + model cache."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from .core.decode import MouthCue, decode_anime_cues, decode_openness_cues
    from .core.numpy_infer import (
        AnalysisResult,
        NumpyLipSyncModel,
        analyze_audio_np,
        analyze_wav_np,
        load_wav_mono_16k_np,
        resample_audio_np,
    )
    from .core.scores import is_score_file, load_score_file
    from .core.visemes import (
        ANIME_VOWELS,
        OCULUS_VISEMES,
        OPENNESS3_LEVELS,
        OPENNESS4_LEVELS,
        RHUBARB_SHAPES,
        RHUBARB_TO_ANIME_VOWEL,
        RHUBARB_TO_OPENNESS3,
        RHUBARB_TO_OPENNESS4,
    )
except ImportError:
    from lipsync_2d.decode import MouthCue, decode_anime_cues, decode_openness_cues
    from lipsync_2d.numpy_infer import (
        AnalysisResult,
        NumpyLipSyncModel,
        analyze_audio_np,
        analyze_wav_np,
        load_wav_mono_16k_np,
        resample_audio_np,
    )
    from lipsync_2d.scores import is_score_file, load_score_file
    from lipsync_2d.visemes import (
        ANIME_VOWELS,
        OCULUS_VISEMES,
        OPENNESS3_LEVELS,
        OPENNESS4_LEVELS,
        RHUBARB_SHAPES,
        RHUBARB_TO_ANIME_VOWEL,
        RHUBARB_TO_OPENNESS3,
        RHUBARB_TO_OPENNESS4,
    )

_MODEL_CACHE: dict[str, NumpyLipSyncModel] = {}


def resolve_weights_path(explicit: str | Path | None = None) -> Path:
    """Locate bundled .npz weights (q4/q8/fp16) or LIPSYNC_2D_NPZ env override."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    env_p = os.environ.get("LIPSYNC_2D_NPZ")
    if env_p:
        p = Path(env_p)
        if p.exists():
            return p
    here = Path(__file__).resolve().parent
    for fname in ("lipsync_student_q4.npz", "lipsync_student_q8.npz", "lipsync_student_fp16.npz"):
        for rel in (here / "weights" / fname, here / fname):
            if rel.exists():
                return rel
    raise FileNotFoundError(
        "Bundled weights ('weights/lipsync_student_*.npz') not found. "
        "Install the official release ZIP or set LIPSYNC_2D_NPZ."
    )


def get_model(weights_path: str | Path | None = None) -> NumpyLipSyncModel:
    path = resolve_weights_path(weights_path)
    key = str(path.resolve())
    model = _MODEL_CACHE.get(key)
    if model is None:
        model = NumpyLipSyncModel.from_npz(path)
        _MODEL_CACHE[key] = model
    return model


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()


__all__ = [
    "ANIME_VOWELS",
    "AnalysisResult",
    "MouthCue",
    "NumpyLipSyncModel",
    "OCULUS_VISEMES",
    "OPENNESS3_LEVELS",
    "OPENNESS4_LEVELS",
    "RHUBARB_SHAPES",
    "RHUBARB_TO_ANIME_VOWEL",
    "RHUBARB_TO_OPENNESS3",
    "RHUBARB_TO_OPENNESS4",
    "analyze_audio_np",
    "analyze_wav_np",
    "clear_model_cache",
    "decode_anime_cues",
    "decode_openness_cues",
    "get_model",
    "is_score_file",
    "load_score_file",
    "load_wav_mono_16k_np",
    "resample_audio_np",
    "resolve_weights_path",
]
