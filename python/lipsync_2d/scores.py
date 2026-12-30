"""Zero-dependency Vocaloid / OpenUtau / SynthV / UTAU / HTS score-to-viseme parser.

Supports .ustx (OpenUtau), .svp (Synthesizer V), .ust (UTAU), .vsqx (VOCALOID 3/4),
and .lab (HTS / UTAU / SynthV / PSDToolKit) with exact tempo-map timing and pure
Python stdlib + NumPy so it bundles cleanly into Blender and Krita offline plugins.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata
import xml.etree.ElementTree as ET
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from .decode import MouthCue
    from .visemes import OCULUS_VISEMES, RHUBARB_SHAPES, VISEME15_MOUTH_CURVES
except ImportError:
    @dataclass(frozen=True)
    class MouthCue:  # type: ignore[no-redef]
        start: float
        end: float
        value: str

    OCULUS_VISEMES = (
        "sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou",
    )
    RHUBARB_SHAPES = ("X", "A", "B", "C", "D", "E", "F", "G", "H")
    VISEME15_MOUTH_CURVES = None  # type: ignore[assignment]

SCORE_EXTENSIONS: frozenset[str] = frozenset({".ustx", ".svp", ".ust", ".vsqx", ".lab"})
SVP_BLICKS_PER_QUARTER = 705_600_000.0
DEFAULT_TICKS_PER_QUARTER = 480.0
_REST_TOKENS: frozenset[str] = frozenset(
    {"", "r", "R", "br", "BR", "ap", "AP", "sp", "SP", "sil", "pau", "cl", "q", "rest", "息"}
)
_TIE_TOKENS: frozenset[str] = frozenset({"-", "+", "ー", "−", "—", "~"})

# Kana (hiragana normalized) -> list of canonical phoneme tokens (consonant(s) + vowel)
_KANA_DIGRAPHS: dict[str, tuple[str, ...]] = {
    "きゃ": ("k", "y", "a"), "きゅ": ("k", "y", "u"), "きょ": ("k", "y", "o"), "きぇ": ("k", "y", "e"),
    "ぎゃ": ("g", "y", "a"), "ぎゅ": ("g", "y", "u"), "ぎょ": ("g", "y", "o"), "ぎぇ": ("g", "y", "e"),
    "しゃ": ("sh", "a"), "しゅ": ("sh", "u"), "しょ": ("sh", "o"), "しぇ": ("sh", "e"),
    "じゃ": ("jh", "a"), "じゅ": ("jh", "u"), "じょ": ("jh", "o"), "じぇ": ("jh", "e"),
    "ちゃ": ("ch", "a"), "ちゅ": ("ch", "u"), "ちょ": ("ch", "o"), "ちぇ": ("ch", "e"),
    "にゃ": ("n", "y", "a"), "にゅ": ("n", "y", "u"), "にょ": ("n", "y", "o"), "にぇ": ("n", "y", "e"),
    "ひゃ": ("h", "y", "a"), "ひゅ": ("h", "y", "u"), "ひょ": ("h", "y", "o"), "ひぇ": ("h", "y", "e"),
    "びゃ": ("b", "y", "a"), "びゅ": ("b", "y", "u"), "びょ": ("b", "y", "o"), "びぇ": ("b", "y", "e"),
    "ぴゃ": ("p", "y", "a"), "ぴゅ": ("p", "y", "u"), "ぴょ": ("p", "y", "o"), "ぴぇ": ("p", "y", "e"),
    "みゃ": ("m", "y", "a"), "みゅ": ("m", "y", "u"), "みょ": ("m", "y", "o"), "みぇ": ("m", "y", "e"),
    "りゃ": ("r", "y", "a"), "りゅ": ("r", "y", "u"), "りょ": ("r", "y", "o"), "りぇ": ("r", "y", "e"),
    "ふぁ": ("f", "a"), "ふぃ": ("f", "i"), "ふぇ": ("f", "e"), "ふぉ": ("f", "o"), "ふゅ": ("f", "y", "u"),
    "ゔぁ": ("v", "a"), "ゔぃ": ("v", "i"), "ゔぇ": ("v", "e"), "ゔぉ": ("v", "o"), "ゔゅ": ("v", "y", "u"),
    "てぃ": ("t", "i"), "でぃ": ("d", "i"), "とぅ": ("t", "u"), "どぅ": ("d", "u"),
    "うぃ": ("w", "i"), "うぇ": ("w", "e"), "うぉ": ("w", "o"),
    "つぁ": ("ts", "a"), "つぃ": ("ts", "i"), "つぇ": ("ts", "e"), "つぉ": ("ts", "o"),
    "ちぃ": ("ch", "i"), "すぃ": ("s", "i"), "ずぃ": ("z", "i"),
}

_KANA_SINGLE: dict[str, tuple[str, ...]] = {
    "あ": ("a",), "い": ("i",), "う": ("u",), "え": ("e",), "お": ("o",),
    "ぁ": ("a",), "ぃ": ("i",), "ぅ": ("u",), "ぇ": ("e",), "ぉ": ("o",),
    "か": ("k", "a"), "き": ("k", "i"), "く": ("k", "u"), "け": ("k", "e"), "こ": ("k", "o"),
    "が": ("g", "a"), "ぎ": ("g", "i"), "ぐ": ("g", "u"), "げ": ("g", "e"), "ご": ("g", "o"),
    "さ": ("s", "a"), "し": ("sh", "i"), "す": ("s", "u"), "せ": ("s", "e"), "そ": ("s", "o"),
    "ざ": ("z", "a"), "じ": ("jh", "i"), "ず": ("z", "u"), "ぜ": ("z", "e"), "ぞ": ("z", "o"),
    "た": ("t", "a"), "ち": ("ch", "i"), "つ": ("ts", "u"), "て": ("t", "e"), "と": ("t", "o"),
    "だ": ("d", "a"), "ぢ": ("jh", "i"), "づ": ("z", "u"), "で": ("d", "e"), "ど": ("d", "o"),
    "な": ("n", "a"), "に": ("n", "i"), "ぬ": ("n", "u"), "ね": ("n", "e"), "の": ("n", "o"),
    "は": ("h", "a"), "ひ": ("h", "i"), "ふ": ("f", "u"), "へ": ("h", "e"), "ほ": ("h", "o"),
    "ば": ("b", "a"), "び": ("b", "i"), "ぶ": ("b", "u"), "べ": ("b", "e"), "ぼ": ("b", "o"),
    "ぱ": ("p", "a"), "ぴ": ("p", "i"), "ぷ": ("p", "u"), "ぺ": ("p", "e"), "ぽ": ("p", "o"),
    "ま": ("m", "a"), "み": ("m", "i"), "む": ("m", "u"), "め": ("m", "e"), "も": ("m", "o"),
    "や": ("y", "a"), "ゆ": ("y", "u"), "よ": ("y", "o"),
    "ゃ": ("y", "a"), "ゅ": ("y", "u"), "ょ": ("y", "o"),
    "ら": ("r", "a"), "り": ("r", "i"), "る": ("r", "u"), "れ": ("r", "e"), "ろ": ("r", "o"),
    "わ": ("w", "a"), "ゐ": ("w", "i"), "ゑ": ("w", "e"), "を": ("o",),
    "ん": ("m",),
    "ゔ": ("v", "u"),
    "っ": ("X",),
}

# Phoneme token -> (viseme15_idx, rhubarb9_idx, is_vowel)
# Covers ARPAbet, X-SAMPA (Vocaloid/SynthV), Japanese romaji/UTAU, and Pinyin nuclei.
_PHONEME_TABLE: dict[str, tuple[int, int, bool]] = {
    # Silence / breath
    "X": (0, 0, False), "sil": (0, 0, False), "pau": (0, 0, False), "sp": (0, 0, False),
    "ap": (0, 0, False), "br": (0, 0, False), "cl": (0, 0, False), "q": (0, 0, False),
    # Bilabials -> PP / A
    "p": (1, 1, False), "b": (1, 1, False), "m": (1, 1, False), "p\\": (1, 1, False),
    "B": (1, 1, False), "ph": (1, 1, False), "bh": (1, 1, False),
    "py": (1, 1, False), "by": (1, 1, False), "my": (1, 1, False), "pj": (1, 1, False), "bj": (1, 1, False), "mj": (1, 1, False),
    # Labiodentals -> FF / G
    "f": (2, 7, False), "v": (2, 7, False), "F": (2, 7, False), "fy": (2, 7, False), "vy": (2, 7, False),
    # Interdentals / alveolars / velars / sibilants / nasals -> B
    "th": (3, 2, False), "dh": (3, 2, False), "T": (3, 2, False), "D": (3, 2, False),
    "t": (4, 2, False), "d": (4, 2, False), "dx": (4, 2, False), "ty": (4, 2, False), "dy": (4, 2, False),
    "k": (5, 2, False), "g": (5, 2, False), "ng": (5, 2, False), "hh": (5, 2, False), "h": (5, 2, False),
    "x": (5, 2, False), "C": (5, 2, False), "N": (5, 2, False), "N\\": (5, 2, False),
    "ky": (5, 2, False), "gy": (5, 2, False), "hy": (5, 2, False), "kh": (5, 2, False), "gh": (5, 2, False),
    "ch": (6, 2, False), "jh": (6, 2, False), "sh": (6, 2, False), "zh": (6, 2, False),
    "S": (6, 2, False), "Z": (6, 2, False), "tS": (6, 2, False), "dZ": (6, 2, False), "dz": (7, 2, False),
    "s": (7, 2, False), "z": (7, 2, False), "ts": (7, 2, False), "sy": (6, 2, False), "zy": (6, 2, False),
    "cy": (6, 2, False), "j": (6, 2, False), "c": (7, 2, False),
    "n": (8, 2, False), "ny": (8, 2, False), "J": (8, 2, False), "nj": (8, 2, False),
    "y": (12, 2, False), "Y": (12, 2, False),
    # Laterals -> nn / H
    "l": (8, 8, False), "L": (8, 8, False), "ly": (8, 8, False), "ll": (8, 8, False),
    # Rhotics / taps -> RR / E (Japanese tap '4'/'r' -> H/B/E: keep 'r'/'4' consistent with visemes.py -> E, 'ry' -> H)
    "r": (9, 5, False), "4": (8, 8, False), "4'": (8, 8, False), "ry": (8, 8, False), "R": (9, 5, False),
    # Open vowels -> aa / D
    "a": (10, 4, True), "aa": (10, 4, True), "ae": (10, 4, True), "ay": (10, 4, True), "aw": (10, 4, True),
    "A": (10, 4, True), "{": (10, 4, True), "aI": (10, 4, True), "aU": (10, 4, True),
    # Mid vowels -> E / C
    "e": (11, 3, True), "eh": (11, 3, True), "ah": (11, 3, True), "ax": (11, 3, True),
    "er": (11, 3, True), "ey": (11, 3, True), "E": (11, 3, True), "@": (11, 3, True),
    "V": (11, 3, True), "3": (11, 3, True), "eI": (11, 3, True), "6": (11, 3, True),
    # Close front vowels -> ih / B
    "i": (12, 2, True), "ih": (12, 2, True), "iy": (12, 2, True), "I": (12, 2, True), "1": (12, 2, True),
    # Rounded mid/back vowels -> oh / E
    "o": (13, 5, True), "ao": (13, 5, True), "ow": (13, 5, True), "oy": (13, 5, True),
    "O": (13, 5, True), "Q": (13, 5, True), "OI": (13, 5, True), "oU": (13, 5, True),
    # Close rounded vowels & labiovelar -> ou / F
    "u": (14, 6, True), "uw": (14, 6, True), "uh": (14, 6, True), "M": (14, 6, True),
    "U": (14, 6, True), "w": (14, 6, False), "W": (14, 6, False),
}

_ROMAJI_ONSETS: tuple[str, ...] = (
    "tsu", "sha", "shi", "shu", "she", "sho", "cha", "chi", "chu", "che", "cho",
    "kya", "kyu", "kyo", "gya", "gyu", "gyo", "nya", "nyu", "nyo", "hya", "hyu", "hyo",
    "bya", "byu", "byo", "pya", "pyu", "pyo", "mya", "myu", "myo", "rya", "ryu", "ryo",
    "fya", "fyu", "fyo", "vya", "vyu", "vyo", "dya", "dyu", "dyo", "tya", "tyu", "tyo",
    "sh", "ch", "th", "dh", "ph", "wh", "ts", "dz", "ng", "zh", "jh",
    "ky", "gy", "ny", "hy", "by", "py", "my", "ry", "sy", "zy", "fy", "vy",
    "p", "b", "m", "f", "v", "t", "d", "k", "g", "s", "z", "n", "h", "y", "r", "l", "w", "j", "c", "q", "x",
)


@dataclass(frozen=True)
class ScoreNote:
    start_s: float
    end_s: float
    lyric: str
    phonemes: str = ""
    pitch: int = 60


@dataclass(frozen=True)
class ScoreTrackInfo:
    index: int
    name: str
    note_count: int


@dataclass
class ScoreTimeline:
    format_name: str
    source_name: str
    duration: float
    cues: list[MouthCue]
    viseme15_probs: Any
    rhubarb9_probs: Any
    mouth_curves: Any
    notes: list[ScoreNote]
    tracks: list[ScoreTrackInfo]
    selected_track: int


def is_score_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SCORE_EXTENSIONS


def _katakana_to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        elif ch == "ヴ":
            out.append("ゔ")
        else:
            out.append(ch)
    return "".join(out)


def _strip_vcv_prefix(lyric: str) -> str:
    """Strip UTAU VCV prefixes like 'a か', '- か', 'u shi' -> 'か', 'shi'."""
    s = lyric.strip()
    if not s:
        return ""
    # Strip trailing pitch/alias suffixes like 'か_C4' or 'か↑'
    s = re.sub(r"[↑↓]+$", "", s)
    parts = s.split()
    if len(parts) >= 2 and re.fullmatch(r"[-a-zA-Z0-9*]+", parts[0]):
        return parts[-1]
    return s


def _lookup_phoneme(tok: str) -> tuple[int, int, bool] | None:
    if not tok:
        return None
    clean = tok.strip().strip("'")
    if clean in _PHONEME_TABLE:
        return _PHONEME_TABLE[clean]
    # Strip numeric stress/tone markers (ARPAbet AA1, Pinyin ma1)
    stripped = re.sub(r"[0-5]+$", "", clean)
    if stripped in _PHONEME_TABLE:
        return _PHONEME_TABLE[stripped]
    low = stripped.lower()
    if low in _PHONEME_TABLE:
        return _PHONEME_TABLE[low]
    return None


def _orthographic_to_phonemes(word: str) -> list[str]:
    """Rule-based fallback for Latin/Romaji/English/Pinyin vocal syllables."""
    s = unicodedata.normalize("NFKC", word).strip().lower()
    s = re.sub(r"[^a-z]", "", s)
    if not s:
        return []
    if s in ("r", "br", "sp", "ap", "sil", "pau", "rest"):
        return ["X"]
    if s in ("n", "nn", "m", "mm", "hm", "hmm"):
        return ["m"]
    # Exact phoneme token match (e.g. 'aa', 'sh', 'ch', 'iy')
    if s in _PHONEME_TABLE:
        return [s]

    # Simple digraph & vowel tokenization
    tokens: list[str] = []
    i = 0
    n = len(s)
    # Trim silent trailing 'e' in English CVCe words (e.g. "love", "time", "make")
    if n >= 3 and s.endswith("e") and s[-2] not in "aeiouy" and any(c in "aeiouy" for c in s[:-2]):
        s = s[:-1]
        n = len(s)

    while i < n:
        rem = s[i:]
        if rem.startswith(("ph",)):
            tokens.append("f"); i += 2; continue
        if rem.startswith(("sh", "ch", "th", "ts", "ng", "zh", "wh")):
            tok = "w" if rem.startswith("wh") else rem[:2]
            tokens.append(tok); i += 2; continue
        if rem.startswith(("oo", "ou", "ow")):
            tokens.append("u" if rem.startswith("oo") else "o"); i += 2; continue
        if rem.startswith(("ee", "ea", "ie")):
            tokens.append("i"); i += 2; continue
        if rem.startswith(("ai", "ay", "au", "aw", "aa")):
            tokens.append("a"); i += 2; continue
        if rem.startswith(("ei", "ey", "eh", "ae", "er")):
            tokens.append("e"); i += 2; continue
        if rem.startswith(("oa", "oi", "oy", "ao")):
            tokens.append("o"); i += 2; continue
        if rem.startswith(("qu",)):
            tokens.extend(["k", "w"]); i += 2; continue
        ch = s[i]
        if ch == "c":
            tokens.append("s" if i + 1 < n and s[i + 1] in "eiy" else "k")
        elif ch == "x":
            tokens.extend(["k", "s"])
        elif ch == "q":
            tokens.append("k")
        else:
            tokens.append(ch)
        i += 1
    return tokens


def lyric_to_phonemes(lyric: str, phonemes: str = "") -> list[str]:
    """Convert a score note's explicit phoneme string or lyric into canonical phoneme tokens."""
    if phonemes and phonemes.strip():
        out: list[str] = []
        for raw in re.split(r"[\s,]+", phonemes.strip()):
            tok = raw.strip(".")
            if not tok:
                continue
            if _lookup_phoneme(tok) is not None:
                out.append(tok)
            else:
                out.extend(_orthographic_to_phonemes(tok))
        if out:
            return out

    cleaned = _strip_vcv_prefix(lyric)
    if not cleaned or cleaned in _REST_TOKENS:
        return ["X"]
    if cleaned in _TIE_TOKENS:
        return ["__TIE__"]

    hira = _katakana_to_hiragana(cleaned)
    tokens: list[str] = []
    i = 0
    latin_buf: list[str] = []

    def _flush_latin() -> None:
        if latin_buf:
            tokens.extend(_orthographic_to_phonemes("".join(latin_buf)))
            latin_buf.clear()

    while i < len(hira):
        if i + 2 <= len(hira) and hira[i : i + 2] in _KANA_DIGRAPHS:
            _flush_latin()
            tokens.extend(_KANA_DIGRAPHS[hira[i : i + 2]])
            i += 2
            continue
        ch = hira[i]
        if ch in _KANA_SINGLE:
            _flush_latin()
            tokens.extend(_KANA_SINGLE[ch])
            i += 1
            continue
        if ch == "ー":
            _flush_latin()
            if not tokens:
                tokens.append("__TIE__")
            i += 1
            continue
        if ch.isascii() and ch.isalpha():
            latin_buf.append(ch)
            i += 1
            continue
        _flush_latin()
        i += 1
    _flush_latin()
    return tokens or ["a"]


def _build_tempo_map(tempos: list[tuple[float, float]], units_per_quarter: float) -> list[tuple[float, float, float]]:
    """Return sorted [(unit_pos, sec_pos, bpm)] anchors for piecewise-linear tick->sec conversion."""
    cleaned = sorted(
        ((max(0.0, float(pos)), float(bpm)) for pos, bpm in tempos if float(bpm) > 0.0),
        key=lambda x: x[0],
    )
    if not cleaned:
        cleaned = [(0.0, 120.0)]
    if cleaned[0][0] > 0.0:
        cleaned.insert(0, (0.0, cleaned[0][1]))
    # Deduplicate same position keeping last BPM
    dedup: list[tuple[float, float]] = []
    for pos, bpm in cleaned:
        if dedup and abs(dedup[-1][0] - pos) < 1e-9:
            dedup[-1] = (pos, bpm)
        else:
            dedup.append((pos, bpm))

    anchors: list[tuple[float, float, float]] = [(dedup[0][0], 0.0, dedup[0][1])]
    for pos, bpm in dedup[1:]:
        prev_pos, prev_sec, prev_bpm = anchors[-1]
        dt = ((pos - prev_pos) / units_per_quarter) * (60.0 / prev_bpm)
        anchors.append((pos, prev_sec + dt, bpm))
    return anchors


def _unit_to_sec(unit_pos: float, anchors: list[tuple[float, float, float]], units_per_quarter: float) -> float:
    pos = max(0.0, float(unit_pos))
    chosen = anchors[0]
    for a in anchors:
        if a[0] <= pos:
            chosen = a
        else:
            break
    return chosen[1] + ((pos - chosen[0]) / units_per_quarter) * (60.0 / chosen[2])


def _notes_to_timeline(
    notes: list[ScoreNote],
    *,
    format_name: str,
    source_name: str,
    tracks: list[ScoreTrackInfo],
    selected_track: int,
    frame_dt: float = 0.02,
    max_onset_s: float = 0.065,
    max_coda_s: float = 0.045,
) -> ScoreTimeline:
    """Convert timed singing notes into crisp Rhubarb cues + smooth 50 Hz probs/curves."""
    ordered = sorted((n for n in notes if n.end_s > n.start_s), key=lambda n: (n.start_s, n.end_s))
    if not ordered:
        empty_v15 = np.zeros((0, len(OCULUS_VISEMES)), dtype=np.float32) if np is not None else []
        empty_r9 = np.zeros((0, len(RHUBARB_SHAPES)), dtype=np.float32) if np is not None else []
        empty_mc = np.zeros((0, 3), dtype=np.float32) if np is not None else []
        return ScoreTimeline(
            format_name=format_name,
            source_name=source_name,
            duration=0.0,
            cues=[],
            viseme15_probs=empty_v15,
            rhubarb9_probs=empty_r9,
            mouth_curves=empty_mc,
            notes=[],
            tracks=tracks,
            selected_track=selected_track,
        )

    # Resolve overlaps cleanly (earlier note ends at next note onset)
    clamped: list[ScoreNote] = []
    for i, note in enumerate(ordered):
        end_s = note.end_s
        if i + 1 < len(ordered) and ordered[i + 1].start_s < end_s:
            end_s = max(note.start_s, ordered[i + 1].start_s)
        if end_s > note.start_s + 1e-4:
            clamped.append(ScoreNote(note.start_s, end_s, note.lyric, note.phonemes, note.pitch))

    raw_segments: list[tuple[float, float, int, int]] = []  # (start, end, v15_idx, r9_idx)
    last_vowel: tuple[int, int] = (10, 4)  # default 'aa' / 'D'

    for note in clamped:
        phs = lyric_to_phonemes(note.lyric, note.phonemes)
        if phs == ["__TIE__"]:
            v15_i, r9_i = last_vowel
            raw_segments.append((note.start_s, note.end_s, v15_i, r9_i))
            continue
        if phs == ["X"]:
            raw_segments.append((note.start_s, note.end_s, 0, 0))
            continue

        mapped = [_lookup_phoneme(p) or (10, 4, True) for p in phs]
        vowel_indices = [idx for idx, (_, _, is_v) in enumerate(mapped) if is_v]
        dur = note.end_s - note.start_s

        if not vowel_indices:
            # Pure consonant / syllabic nasal (e.g. 'ん')
            v15_i, r9_i, _ = mapped[0]
            raw_segments.append((note.start_s, note.end_s, v15_i, r9_i))
            continue

        first_v = vowel_indices[0]
        last_v = vowel_indices[-1]
        onset_phs = mapped[:first_v]
        nucleus_phs = mapped[first_v : last_v + 1]
        coda_phs = mapped[last_v + 1 :]

        onset_dur = min(max_onset_s, dur * 0.28) if onset_phs else 0.0
        coda_dur = min(max_coda_s, dur * 0.20) if coda_phs else 0.0
        if onset_dur + coda_dur > dur * 0.45:
            scale = (dur * 0.45) / (onset_dur + coda_dur)
            onset_dur *= scale
            coda_dur *= scale
        nuc_start = note.start_s + onset_dur
        nuc_end = note.end_s - coda_dur

        if onset_phs and onset_dur >= 0.012:
            # Use strongest visual consonant (prefer bilabial/labiodental/lateral if cluster)
            chosen_on = onset_phs[0]
            for cand in onset_phs:
                if cand[1] in (1, 7, 8):
                    chosen_on = cand
                    break
            raw_segments.append((note.start_s, nuc_start, chosen_on[0], chosen_on[1]))

        nuc_vowels = [m for m in nucleus_phs if m[2]] or [nucleus_phs[0]]
        step_nuc = (nuc_end - nuc_start) / float(len(nuc_vowels))
        for k, (v15_i, r9_i, _) in enumerate(nuc_vowels):
            s0 = nuc_start + k * step_nuc
            s1 = nuc_end if k == len(nuc_vowels) - 1 else nuc_start + (k + 1) * step_nuc
            raw_segments.append((s0, s1, v15_i, r9_i))
            last_vowel = (v15_i, r9_i)

        if coda_phs and coda_dur >= 0.012:
            chosen_co = coda_phs[-1]
            for cand in coda_phs:
                if cand[1] in (1, 7, 8):
                    chosen_co = cand
                    break
            raw_segments.append((nuc_end, note.end_s, chosen_co[0], chosen_co[1]))

    duration = round(max(s[1] for s in raw_segments), 4)
    # Fill silence gaps and coalesce adjacent identical Rhubarb cues
    filled: list[tuple[float, float, int, int]] = []
    cursor = 0.0
    for s0, s1, v15_i, r9_i in raw_segments:
        if s0 > cursor + 0.015:
            filled.append((cursor, s0, 0, 0))
        elif filled and s0 > cursor:
            prev = filled[-1]
            filled[-1] = (prev[0], s0, prev[2], prev[3])
        if s1 > s0 + 1e-4:
            filled.append((s0, s1, v15_i, r9_i))
            cursor = s1

    cues: list[MouthCue] = []
    for s0, s1, _v15_i, r9_i in filled:
        val = RHUBARB_SHAPES[r9_i]
        rs0 = round(s0, 4)
        rs1 = round(s1, 4)
        if rs1 <= rs0:
            continue
        if cues and cues[-1].value == val and abs(cues[-1].end - rs0) <= 0.005:
            cues[-1] = MouthCue(start=cues[-1].start, end=rs1, value=val)
        else:
            cues.append(MouthCue(start=rs0, end=rs1, value=val))

    # Build 50 Hz frame predictions & smooth mouth curves when NumPy is available (optional in Krita stdlib mode)
    if np is not None and VISEME15_MOUTH_CURVES is not None:
        n_frames = max(1, int(math.floor(duration / frame_dt + 0.5)))
        v15_probs = np.zeros((n_frames, len(OCULUS_VISEMES)), dtype=np.float32)
        r9_probs = np.zeros((n_frames, len(RHUBARB_SHAPES)), dtype=np.float32)
        v15_probs[:, 0] = 1.0
        r9_probs[:, 0] = 1.0

        for s0, s1, v15_i, r9_i in filled:
            i0 = max(0, min(n_frames, int(math.floor(s0 / frame_dt + 0.5))))
            i1 = max(0, min(n_frames, int(math.floor(s1 / frame_dt + 0.5))))
            if i1 > i0:
                v15_probs[i0:i1] = 0.0
                v15_probs[i0:i1, v15_i] = 1.0
                r9_probs[i0:i1] = 0.0
                r9_probs[i0:i1, r9_i] = 1.0

        raw_curves = v15_probs @ VISEME15_MOUTH_CURVES
        if n_frames >= 3:
            curves = raw_curves.copy()
            curves[1:-1] = 0.25 * raw_curves[:-2] + 0.5 * raw_curves[1:-1] + 0.25 * raw_curves[2:]
        else:
            curves = raw_curves
        curves = np.clip(curves, 0.0, 1.0).astype(np.float32)
    else:
        v15_probs, r9_probs, curves = [], [], []

    return ScoreTimeline(
        format_name=format_name,
        source_name=source_name,
        duration=duration,
        cues=cues,
        viseme15_probs=v15_probs,
        rhubarb9_probs=r9_probs,
        mouth_curves=curves,
        notes=clamped,
        tracks=tracks,
        selected_track=selected_track,
    )


def _select_track_index(
    track_notes: dict[int, list[ScoreNote]],
    track_names: dict[int, str],
    track: int | str | None,
) -> tuple[int, list[ScoreTrackInfo]]:
    all_ids = sorted(set(track_notes.keys()) | set(track_names.keys()))
    infos = [
        ScoreTrackInfo(index=idx, name=track_names.get(idx, f"Track {idx + 1}"), note_count=len(track_notes.get(idx, [])))
        for idx in all_ids
    ]
    if not infos:
        return 0, []
    if isinstance(track, int):
        if track in track_notes or track in track_names:
            return track, infos
        raise ValueError(f"Track index {track} not found (available: {[t.index for t in infos]})")
    if isinstance(track, str) and track.strip():
        q = track.strip()
        if q.isdigit():
            idx = int(q)
            if idx in track_notes or idx in track_names:
                return idx, infos
        for info in infos:
            if info.name.lower() == q.lower():
                return info.index, infos
        raise ValueError(f"Track {track!r} not found (available: {[t.name for t in infos]})")
    # Default: first track with notes
    for info in infos:
        if info.note_count > 0:
            return info.index, infos
    return infos[0].index, infos


def _unquote_yaml_scalar(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        if s[0] == '"':
            try:
                return str(json.loads(s))
            except Exception:
                return s[1:-1]
        return s[1:-1].replace("''", "'")
    return s


def parse_ustx(text: str, *, source_name: str = "score.ustx", track: int | str | None = None) -> ScoreTimeline:
    """Parse an OpenUtau .ustx YAML project with zero third-party dependencies."""
    lines = text.splitlines()
    resolution = DEFAULT_TICKS_PER_QUARTER
    legacy_bpm = 120.0
    tempos: list[tuple[float, float]] = []
    track_names: dict[int, str] = {}
    raw_parts: list[dict[str, Any]] = []

    section: str | None = None
    cur_tempo: dict[str, float] | None = None
    cur_track_idx = -1
    cur_part: dict[str, Any] | None = None
    part_indent: int | None = None
    notes_indent: int | None = None
    note_indent: int | None = None
    subblock_indent: int | None = None
    overrides_indent: int | None = None
    in_notes = False
    cur_note: dict[str, Any] | None = None
    in_overrides = False
    cur_override: dict[str, Any] | None = None

    def _flush_override() -> None:
        nonlocal cur_override
        if cur_override is not None and cur_note is not None:
            ph = str(cur_override.get("phoneme", "")).strip()
            if ph:
                cur_note.setdefault("overrides", []).append(ph)
        cur_override = None

    def _flush_note() -> None:
        nonlocal cur_note, subblock_indent, overrides_indent, in_overrides
        _flush_override()
        if cur_note is not None and cur_part is not None:
            cur_part["notes"].append(cur_note)
        cur_note = None
        subblock_indent = None
        overrides_indent = None
        in_overrides = False

    def _flush_part() -> None:
        nonlocal cur_part, in_notes, in_overrides, notes_indent, note_indent
        _flush_note()
        if cur_part is not None:
            raw_parts.append(cur_part)
        cur_part = None
        in_notes = False
        in_overrides = False
        notes_indent = None
        note_indent = None

    def _flush_tempo() -> None:
        nonlocal cur_tempo
        if cur_tempo is not None and "bpm" in cur_tempo:
            tempos.append((cur_tempo.get("position", 0.0), cur_tempo["bpm"]))
        cur_tempo = None

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0 and not stripped.startswith("-"):
            _flush_tempo()
            _flush_part()
            if ":" not in stripped:
                continue
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip()
            if key == "bpm" and val:
                try:
                    legacy_bpm = float(val)
                except ValueError:
                    pass
                section = None
            elif key == "resolution" and val:
                try:
                    resolution = float(val)
                except ValueError:
                    pass
                section = None
            elif key in ("tempos", "tracks", "voice_parts", "voiceParts"):
                section = "voice_parts" if key in ("voice_parts", "voiceParts") else key
            else:
                section = None
            continue

        if section == "tempos":
            if stripped.startswith("- "):
                _flush_tempo()
                cur_tempo = {}
                stripped = stripped[2:].strip()
            if cur_tempo is not None and ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                if k in ("position", "bpm"):
                    try:
                        cur_tempo[k] = float(_unquote_yaml_scalar(v))
                    except ValueError:
                        pass
            continue

        if section == "tracks":
            if stripped.startswith("- "):
                cur_track_idx += 1
                track_names.setdefault(cur_track_idx, f"Track {cur_track_idx + 1}")
                stripped = stripped[2:].strip()
            if cur_track_idx >= 0 and ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                if k in ("track_name", "trackName", "singer") and v.strip():
                    val = _unquote_yaml_scalar(v)
                    if val and (k != "singer" or track_names[cur_track_idx].startswith("Track ")):
                        track_names[cur_track_idx] = val
            continue

        if section == "voice_parts":
            # Support both YamlDotNet 0-indent dashes (`- duration:` at 0, `- position:` at 2) and 2-space YAML!
            if stripped.startswith("- ") and (part_indent is None or indent == part_indent):
                part_indent = indent
                _flush_part()
                cur_part = {"track_no": 0, "position": 0.0, "name": "", "notes": []}
                stripped = stripped[2:].strip()
            if cur_part is None:
                continue

            p_field_max = (part_indent or 0) + 2
            if indent <= p_field_max and not stripped.startswith("- ") and ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v_s = v.strip()
                if k == "notes":
                    in_notes = True
                    notes_indent = indent
                    note_indent = None
                    in_overrides = False
                    subblock_indent = None
                    continue
                if k in ("curves", "masked_curves", "maskedCurves"):
                    _flush_note()
                    in_notes = False
                    in_overrides = False
                    continue
                if not in_notes:
                    if k in ("track_no", "trackNo"):
                        try:
                            cur_part["track_no"] = int(float(_unquote_yaml_scalar(v_s)))
                        except ValueError:
                            pass
                    elif k == "position":
                        try:
                            cur_part["position"] = float(_unquote_yaml_scalar(v_s))
                        except ValueError:
                            pass
                    elif k == "name":
                        cur_part["name"] = _unquote_yaml_scalar(v_s)
                    continue

            if in_notes:
                if subblock_indent is not None and indent <= subblock_indent:
                    subblock_indent = None
                if in_overrides and overrides_indent is not None and indent <= overrides_indent and not (indent == overrides_indent and stripped.startswith("- ")):
                    _flush_override()
                    in_overrides = False
                    overrides_indent = None

                is_new_note = stripped.startswith("- ") and (
                    (note_indent is None and indent >= (notes_indent or 0))
                    or (note_indent is not None and indent == note_indent)
                )
                if is_new_note:
                    note_indent = indent
                    _flush_note()
                    cur_note = {"position": 0.0, "duration": 0.0, "lyric": "", "tone": 60, "overrides": []}
                    stripped = stripped[2:].strip()
                if cur_note is None:
                    continue
                if subblock_indent is not None:
                    continue
                n_field_indent = (note_indent or 0) + 2
                if indent >= n_field_indent and stripped.startswith(("phoneme_overrides:", "phonemeOverrides:")):
                    in_overrides = True
                    overrides_indent = indent
                    continue
                if indent >= n_field_indent and stripped.startswith(("pitch:", "vibrato:", "phoneme_expressions:", "phonemeExpressions:")):
                    _flush_override()
                    in_overrides = False
                    overrides_indent = None
                    if stripped.endswith(":"):
                        subblock_indent = indent
                    continue
                if in_overrides:
                    if stripped.startswith("- "):
                        _flush_override()
                        cur_override = {}
                        stripped = stripped[2:].strip()
                    if cur_override is not None and ":" in stripped:
                        k, v = stripped.split(":", 1)
                        if k.strip() == "phoneme":
                            cur_override["phoneme"] = _unquote_yaml_scalar(v)
                    continue
                if indent <= n_field_indent and ":" in stripped:
                    k, v = stripped.split(":", 1)
                    k = k.strip()
                    v_s = _unquote_yaml_scalar(v)
                    if k == "position":
                        try:
                            cur_note["position"] = float(v_s)
                        except ValueError:
                            pass
                    elif k == "duration":
                        try:
                            cur_note["duration"] = float(v_s)
                        except ValueError:
                            pass
                    elif k == "lyric":
                        cur_note["lyric"] = v_s
                    elif k == "tone":
                        try:
                            cur_note["tone"] = int(float(v_s))
                        except ValueError:
                            pass

    _flush_tempo()
    _flush_part()

    if not tempos:
        tempos = [(0.0, legacy_bpm)]
    anchors = _build_tempo_map(tempos, resolution)

    track_notes: dict[int, list[ScoreNote]] = {}
    for part in raw_parts:
        t_idx = int(part["track_no"])
        p_off = float(part["position"])
        if part.get("name") and t_idx not in track_names:
            track_names[t_idx] = str(part["name"])
        bucket = track_notes.setdefault(t_idx, [])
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

    sel_idx, infos = _select_track_index(track_notes, track_names, track)
    return _notes_to_timeline(
        track_notes.get(sel_idx, []),
        format_name="ustx",
        source_name=source_name,
        tracks=infos,
        selected_track=sel_idx,
    )


def parse_svp(text: str, *, source_name: str = "score.svp", track: int | str | None = None) -> ScoreTimeline:
    """Parse a Synthesizer V .svp JSON project (supports blicks, tempo maps, mainGroup & library groups)."""
    doc = json.loads(text)
    raw_tempos = doc.get("time", {}).get("tempo", []) or []
    tempos = [
        (float(t.get("position", 0.0)), float(t.get("bpm", 120.0)))
        for t in raw_tempos
        if isinstance(t, dict)
    ]
    anchors = _build_tempo_map(tempos, SVP_BLICKS_PER_QUARTER)

    library_groups: dict[str, list[dict[str, Any]]] = {}
    for grp in doc.get("library", []) or []:
        if isinstance(grp, dict) and grp.get("uuid"):
            library_groups[str(grp["uuid"])] = list(grp.get("notes", []) or [])

    track_notes: dict[int, list[ScoreNote]] = {}
    track_names: dict[int, str] = {}
    for idx, tr in enumerate(doc.get("tracks", []) or []):
        if not isinstance(tr, dict):
            continue
        track_names[idx] = str(tr.get("name") or f"Track {idx + 1}")
        bucket = track_notes.setdefault(idx, [])

        def _ingest_notes(notes_list: list[dict[str, Any]], blick_offset: float) -> None:
            for n in notes_list:
                if not isinstance(n, dict):
                    continue
                dur_b = float(n.get("duration", 0.0))
                if dur_b <= 0.0:
                    continue
                onset_b = blick_offset + float(n.get("onset", 0.0))
                s_sec = _unit_to_sec(onset_b, anchors, SVP_BLICKS_PER_QUARTER)
                e_sec = _unit_to_sec(onset_b + dur_b, anchors, SVP_BLICKS_PER_QUARTER)
                bucket.append(
                    ScoreNote(
                        start_s=s_sec,
                        end_s=e_sec,
                        lyric=str(n.get("lyrics", "")),
                        phonemes=str(n.get("phonemes", "")),
                        pitch=int(n.get("pitch", 60)),
                    )
                )

        main_group = tr.get("mainGroup")
        main_ref = tr.get("mainRef") or {}
        main_offset = float(main_ref.get("blickOffset", 0.0)) if isinstance(main_ref, dict) else 0.0
        if isinstance(main_group, dict) and isinstance(main_group.get("notes"), list):
            _ingest_notes(main_group["notes"], main_offset)
        for ref in tr.get("groups", []) or []:
            if not isinstance(ref, dict):
                continue
            gid = str(ref.get("groupID", ""))
            if gid in library_groups:
                _ingest_notes(library_groups[gid], float(ref.get("blickOffset", 0.0)))

    sel_idx, infos = _select_track_index(track_notes, track_names, track)
    return _notes_to_timeline(
        track_notes.get(sel_idx, []),
        format_name="svp",
        source_name=source_name,
        tracks=infos,
        selected_track=sel_idx,
    )


def parse_ust(text: str, *, source_name: str = "score.ust") -> ScoreTimeline:
    """Parse an UTAU .ust INI project (single-track, inline Tempo changes, VCV/rests)."""
    bpm = 120.0
    cur_section = ""
    sections: list[tuple[str, dict[str, str]]] = []
    cur_kv: dict[str, str] = {}

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            if cur_section:
                sections.append((cur_section, cur_kv))
            cur_section = line[1:-1].strip()
            cur_kv = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            cur_kv[k.strip()] = v.strip()
    if cur_section:
        sections.append((cur_section, cur_kv))

    notes: list[ScoreNote] = []
    cur_sec = 0.0
    for sec_name, kv in sections:
        if sec_name.upper() == "#SETTING":
            if "Tempo" in kv:
                try:
                    bpm = float(kv["Tempo"].replace(",", "."))
                except ValueError:
                    pass
            continue
        if not re.fullmatch(r"#\d+", sec_name):
            continue
        if "Tempo" in kv and kv["Tempo"]:
            try:
                val = float(kv["Tempo"].replace(",", "."))
                if val > 0.0:
                    bpm = val
            except ValueError:
                pass
        length = float(kv.get("Length", "0") or 0.0)
        if length <= 0.0:
            continue
        dur_s = (length / DEFAULT_TICKS_PER_QUARTER) * (60.0 / bpm)
        lyric = kv.get("Lyric", "")
        pitch = int(float(kv.get("NoteNum", "60") or 60))
        notes.append(ScoreNote(start_s=cur_sec, end_s=cur_sec + dur_s, lyric=lyric, pitch=pitch))
        cur_sec += dur_s

    info = [ScoreTrackInfo(index=0, name="Track 1", note_count=len(notes))]
    return _notes_to_timeline(notes, format_name="ust", source_name=source_name, tracks=info, selected_track=0)


def _xml_local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _xml_child_text(elem: ET.Element, *names: str) -> str:
    for child in elem:
        if _xml_local(child.tag) in names:
            return (child.text or "").strip()
    return ""


def parse_vsqx(text: str, *, source_name: str = "score.vsqx", track: int | str | None = None) -> ScoreTimeline:
    """Parse a VOCALOID 3 / 4 .vsqx XML project."""
    root = ET.fromstring(text)
    resolution = DEFAULT_TICKS_PER_QUARTER
    tempos: list[tuple[float, float]] = []
    track_notes: dict[int, list[ScoreNote]] = {}
    track_names: dict[int, str] = {}

    for elem in root:
        ltag = _xml_local(elem.tag)
        if ltag == "masterTrack":
            res_s = _xml_child_text(elem, "resolution")
            if res_s:
                try:
                    resolution = float(res_s)
                except ValueError:
                    pass
            for sub in elem:
                if _xml_local(sub.tag) == "tempo":
                    pos_s = _xml_child_text(sub, "posTick", "t")
                    bpm_s = _xml_child_text(sub, "bpm", "v")
                    if bpm_s:
                        try:
                            raw_bpm = float(bpm_s)
                            bpm_val = raw_bpm / 100.0 if raw_bpm > 1000.0 else raw_bpm
                            tempos.append((float(pos_s or 0.0), bpm_val))
                        except ValueError:
                            pass

    anchors = _build_tempo_map(tempos, resolution)

    vs_idx = 0
    for elem in root:
        if _xml_local(elem.tag) != "vsTrack":
            continue
        t_no_s = _xml_child_text(elem, "vsTrackNo", "tNo")
        t_idx = int(t_no_s) if t_no_s.isdigit() else vs_idx
        vs_idx += 1
        t_name = _xml_child_text(elem, "trackName", "name") or f"Track {t_idx + 1}"
        track_names[t_idx] = t_name
        bucket = track_notes.setdefault(t_idx, [])

        for part in elem:
            if _xml_local(part.tag) not in ("musicalPart", "vsPart"):
                continue
            p_pos = float(_xml_child_text(part, "posTick", "t") or 0.0)
            for note_el in part:
                if _xml_local(note_el.tag) != "note":
                    continue
                n_pos = p_pos + float(_xml_child_text(note_el, "posTick", "t") or 0.0)
                n_dur = float(_xml_child_text(note_el, "durTick", "dur") or 0.0)
                if n_dur <= 0.0:
                    continue
                lyric = _xml_child_text(note_el, "lyric", "y")
                phnms = _xml_child_text(note_el, "phnms", "p")
                pitch_s = _xml_child_text(note_el, "noteNum", "n")
                pitch = int(pitch_s) if pitch_s.isdigit() else 60
                bucket.append(
                    ScoreNote(
                        start_s=_unit_to_sec(n_pos, anchors, resolution),
                        end_s=_unit_to_sec(n_pos + n_dur, anchors, resolution),
                        lyric=lyric,
                        phonemes=phnms,
                        pitch=pitch,
                    )
                )

    sel_idx, infos = _select_track_index(track_notes, track_names, track)
    return _notes_to_timeline(
        track_notes.get(sel_idx, []),
        format_name="vsqx",
        source_name=source_name,
        tracks=infos,
        selected_track=sel_idx,
    )


def _extract_hts_center_phoneme(label: str) -> str:
    """Extract center phoneme 'b' from HTS full-context label 'xx^a-b+c=d/A:...'."""
    s = label.strip()
    m = re.search(r"-([^+/\s]+)\+", s)
    if m:
        return m.group(1)
    return s.split("/", 1)[0]


def parse_lab(text: str, *, source_name: str = "score.lab") -> ScoreTimeline:
    """Parse an HTS / UTAU / SynthV / PSDToolKit .lab label file (100 ns integers or seconds)."""
    notes: list[ScoreNote] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        s_raw, e_raw = parts[0], parts[1]
        ph = _extract_hts_center_phoneme(parts[2])
        try:
            is_float = ("." in s_raw) or ("." in e_raw)
            s_val = float(s_raw)
            e_val = float(e_raw)
        except ValueError:
            continue
        if not is_float and (e_val >= 10_000.0 or s_val >= 10_000.0):
            s_sec = s_val / 10_000_000.0
            e_sec = e_val / 10_000_000.0
        else:
            s_sec = s_val
            e_sec = e_val
        if e_sec > s_sec:
            notes.append(ScoreNote(start_s=s_sec, end_s=e_sec, lyric=ph, phonemes=ph))

    info = [ScoreTrackInfo(index=0, name="Labels", note_count=len(notes))]
    return _notes_to_timeline(
        notes,
        format_name="lab",
        source_name=source_name,
        tracks=info,
        selected_track=0,
        max_onset_s=0.0,
        max_coda_s=0.0,
    )


def load_score_file(path: str | Path, *, track: int | str | None = None) -> ScoreTimeline:
    """Load and parse any supported vocal-synth score (.ustx, .svp, .ust, .vsqx, .lab)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Score file not found: {p}")
    ext = p.suffix.lower()
    raw_bytes = p.read_bytes()
    # Handle UTF-8 (with optional BOM) and Shift-JIS (common in legacy Japanese .ust/.lab files)
    text: str | None = None
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    assert text is not None

    if ext == ".ustx":
        return parse_ustx(text, source_name=p.name, track=track)
    if ext == ".svp":
        return parse_svp(text, source_name=p.name, track=track)
    if ext == ".ust":
        return parse_ust(text, source_name=p.name)
    if ext == ".vsqx":
        return parse_vsqx(text, source_name=p.name, track=track)
    if ext == ".lab":
        return parse_lab(text, source_name=p.name)
    raise ValueError(f"Unsupported vocal score extension {ext!r}; expected one of {sorted(SCORE_EXTENSIONS)}")
