"""Real-time multilingual 2D lip-sync and viseme prediction."""

__version__ = "0.5.0"

from lipsync_2d.ctc_align import ctc_posteriors_to_spans, detect_speech_activity
from lipsync_2d.decode import MouthCue, decode_anime_cues, decode_cues
from lipsync_2d.numpy_infer import (
    AnalysisResult,
    NumpyLipSyncModel,
    analyze_audio_np,
    analyze_wav_np,
    export_ls2d_weights,
    export_npz_weights,
)
from lipsync_2d.scores import (
    SCORE_EXTENSIONS,
    ScoreNote,
    ScoreTimeline,
    ScoreTrackInfo,
    is_score_file,
    load_score_file,
    parse_lab,
    parse_svp,
    parse_ust,
    parse_ustx,
    parse_vsqx,
)
from lipsync_2d.visemes import (
    ANIME_VOWEL_KANA,
    ANIME_VOWELS,
    OCULUS_VISEMES,
    RHUBARB_SHAPES,
    RHUBARB_TO_ANIME_VOWEL,
    VISEME15_TO_RHUBARB9_IDX,
    build_vocab_projection_matrices,
    ipa_to_rhubarb9,
    ipa_to_viseme15,
    load_xlsr_espeak_vocab,
    viseme15_probs_to_anime6,
    viseme15_to_rhubarb9,
)

__all__ = [
    "ANIME_VOWELS",
    "ANIME_VOWEL_KANA",
    "AnalysisResult",
    "NumpyLipSyncModel",
    "OCULUS_VISEMES",
    "RHUBARB_SHAPES",
    "RHUBARB_TO_ANIME_VOWEL",
    "SCORE_EXTENSIONS",
    "ScoreNote",
    "ScoreTimeline",
    "ScoreTrackInfo",
    "VISEME15_TO_RHUBARB9_IDX",
    "analyze_audio_np",
    "analyze_wav_np",
    "build_vocab_projection_matrices",
    "ctc_posteriors_to_spans",
    "decode_anime_cues",
    "decode_cues",
    "detect_speech_activity",
    "export_ls2d_weights",
    "export_npz_weights",
    "ipa_to_rhubarb9",
    "ipa_to_viseme15",
    "is_score_file",
    "load_score_file",
    "load_xlsr_espeak_vocab",
    "MouthCue",
    "parse_lab",
    "parse_svp",
    "parse_ust",
    "parse_ustx",
    "parse_vsqx",
    "viseme15_probs_to_anime6",
    "viseme15_to_rhubarb9",
]
