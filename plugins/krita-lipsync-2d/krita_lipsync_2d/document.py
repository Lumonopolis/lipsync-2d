"""Krita 5.x document inspection, mouth library extraction, and timeline keyframe writer.

CRITICAL Krita 5.3.3 API invariant:
Krita returns fresh Python wrapper objects from activeNode()/childNodes(), so NEVER compare
Krita Node instances with `is` or `is not`; ALWAYS use `_same_node()` (uniqueId / ==).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Callable

from .engine import MouthCue, RHUBARB_SHAPES

_SHAPE_ALIASES: dict[str, str] = {
    "x": "X",
    "rest": "X",
    "sil": "X",
    "closed": "X",
    "idle": "X",
    "a": "A",
    "mbp": "A",
    "pbm": "A",
    "b": "B",
    "etc": "B",
    "c": "C",
    "e_mid": "C",
    "d": "D",
    "ai": "D",
    "aa": "D",
    "e": "E",
    "o": "E",
    "oh": "E",
    "f": "F",
    "u": "F",
    "wq": "F",
    "ou": "F",
    "g": "G",
    "fv": "G",
    "h": "H",
    "l": "H",
}

_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "X": ("X", "A", "B"),
    "A": ("A", "X", "B"),
    "B": ("B", "C", "X"),
    "C": ("C", "B", "D", "X"),
    "D": ("D", "C", "E", "X"),
    "E": ("E", "F", "C", "X"),
    "F": ("F", "E", "B", "X"),
    "G": ("G", "F", "B", "X"),
    "H": ("H", "C", "B", "X"),
}


@dataclass(frozen=True)
class MouthSource:
    label: str
    kind: str  # "group" or "animated"
    node: Any
    matched_shapes: tuple[str, ...]
    mode: str = "rhubarb"  # "rhubarb" | "anime" | "openness4" | "openness3"


def release_node(node: Any) -> None:
    """Release a Krita libkis Node QObject wrapper so childNodes() never leaks KisNodeSP tiles at shutdown."""
    if node is not None and hasattr(node, "deleteLater"):
        try:
            node.deleteLater()
        except Exception:
            pass


def release_mouth_sources(sources: list[MouthSource], *, keep: MouthSource | None = None) -> None:
    """Release Krita libkis Node wrappers held by MouthSource entries (except optional kept source)."""
    keep_id = id(keep.node) if (keep is not None and keep.node is not None) else None
    seen: set[int] = set()
    for src in sources:
        if src.node is not None and id(src.node) != keep_id and id(src.node) not in seen:
            seen.add(id(src.node))
            release_node(src.node)


def same_node(a: Any, b: Any) -> bool:
    """Safely compare two Krita Node wrappers without relying on Python `is` identity."""
    if a is None or b is None:
        return a is None and b is None
    if hasattr(a, "uniqueId") and hasattr(b, "uniqueId"):
        try:
            uid_a = str(a.uniqueId())
            uid_b = str(b.uniqueId())
            if uid_a and uid_b:
                return uid_a == uid_b
        except Exception:
            pass
    return bool(a == b)


_MOUTH_PREFIXES: tuple[str, ...] = (
    "mouth_",
    "mouth-",
    "mouth ",
    "viseme_",
    "viseme-",
    "viseme ",
    "lip_",
    "lips_",
    "口パク_",
    "口パク-",
    "口パク ",
    "口_",
    "口-",
    "口 ",
    "くち_",
    "くち-",
    "くち ",
)

_MOUTH_GROUP_HINTS: tuple[str, ...] = ("口", "くち", "クチ", "mouth", "lip", "viseme", "kuchipaku")

_OPENNESS_ALIASES: dict[str, str] = {
    "閉": "closed",
    "閉じ": "closed",
    "閉じ口": "closed",
    "閉口": "closed",
    "口閉": "closed",
    "とじ": "closed",
    "とじ口": "closed",
    "無": "closed",
    "closed": "closed",
    "close": "closed",
    "rest": "closed",
    "sil": "closed",
    "idle": "closed",
    "ん": "closed",
    "小": "small",
    "小口": "small",
    "微開": "small",
    "少し開": "small",
    "少し開き": "small",
    "少し開く": "small",
    "ほぼ閉": "small",
    "ほぼ閉じ": "small",
    "ちいさい": "small",
    "small": "small",
    "tiny": "small",
    "narrow": "small",
    "中": "mid",
    "中口": "mid",
    "半開": "mid",
    "半開き": "mid",
    "はんかい": "mid",
    "普通": "mid",
    "ほぼ開": "mid",
    "ほぼ開き": "mid",
    "mid": "mid",
    "medium": "mid",
    "half": "mid",
    "half_open": "mid",
    "half-open": "mid",
    "大": "open",
    "大口": "open",
    "開": "open",
    "開き": "open",
    "開き口": "open",
    "全開": "open",
    "おおきい": "open",
    "open": "open",
    "wide": "open",
    "large": "open",
    "big": "open",
}
_OPENNESS_GENERIC_ONLY: frozenset[str] = frozenset({"closed", "close", "rest", "sil", "idle", "ん"})


def _clean_layer_stem(raw_name: str) -> str:
    s = unicodedata.normalize("NFKC", str(raw_name)).strip()
    s = re.sub(r"\.(png|psd|kra|webp|svg)$", "", s, flags=re.IGNORECASE).strip()
    s = s.lstrip("*!#_-・").strip()
    return s


def _strip_mouth_prefix(raw_name: str) -> str:
    s = _clean_layer_stem(raw_name).lower()
    for prefix in _MOUTH_PREFIXES:
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    m = re.match(r"^\d+[_\-\s\.]+(.+)$", s)
    if m and not m.group(1).isdigit():
        s = m.group(1).strip()
    return s


def _looks_like_mouth_group(group_name: str) -> bool:
    low = unicodedata.normalize("NFKC", str(group_name)).lower()
    return any(h in low for h in _MOUTH_GROUP_HINTS)


def _match_openness_children(group_node: Any, children: list[Any]) -> tuple[str | None, dict[str, Any]]:
    """Detect Japanese 口パク 4-level (閉/小/中/大) or 3-level (閉/半開/開) layers (PSDTool / YMM4 / Tsukuyomi-chan)."""
    non_groups = [c for c in children if not (hasattr(c, "type") and str(c.type()) == "grouplayer")]
    if len(non_groups) < 2:
        return None, {}

    by_level: dict[str, Any] = {}
    has_non_generic = False
    for child in non_groups:
        cleaned = _strip_mouth_prefix(child.name())
        lvl = _OPENNESS_ALIASES.get(cleaned)
        matched_tok = cleaned
        if lvl is None:
            m_par = re.search(r"\(([^()]+)\)$", cleaned)
            if m_par:
                inner = m_par.group(1).strip()
                lvl = _OPENNESS_ALIASES.get(inner)
                matched_tok = inner
        if lvl and lvl not in by_level:
            by_level[lvl] = child
            if matched_tok not in _OPENNESS_GENERIC_ONLY:
                has_non_generic = True

    if len(by_level) >= 2 and has_non_generic:
        if "small" in by_level:
            rb_map = {
                "X": "closed", "A": "closed",
                "B": "small", "F": "small", "G": "small", "H": "small",
                "C": "mid", "E": "mid",
                "D": "open",
            }
            return "openness4", {r: by_level[v] for r, v in rb_map.items() if v in by_level}
        rb_map3 = {
            "X": "closed", "A": "closed",
            "C": "mid", "B": "mid", "F": "mid", "G": "mid", "H": "mid",
            "D": "open", "E": "open",
        }
        return "openness3", {r: by_level[v] for r, v in rb_map3.items() if v in by_level}

    # YMM4 / PSD numbered openness fallback (00..03, 0..3, 1..3, or stem.0/stem.1/stem.2[/stem.3 | stem])
    # Restricted to mouth-like groups so unrelated numbered groups (e.g. 'Background/01, 02, 03') never false-trigger.
    gname = str(group_node.name()) if hasattr(group_node, "name") else ""
    if not _looks_like_mouth_group(gname):
        return None, {}

    # 1. YMM4 dot-indexed convention: <stem>.0, <stem>.1, <stem>.2, [<stem>.3 or bare <stem>]
    dot_groups: dict[str, dict[int, Any]] = {}
    bare_by_stem: dict[str, Any] = {}
    for child in non_groups:
        stem = _clean_layer_stem(child.name()).lower()
        m_dot = re.match(r"^(.+)\.(\d+)$", stem)
        if m_dot:
            base, idx = m_dot.group(1), int(m_dot.group(2))
            if 0 <= idx <= 4:
                dot_groups.setdefault(base, {}).setdefault(idx, child)
        elif stem:
            bare_by_stem.setdefault(stem, child)

    best_seq: list[Any] = []
    for base, idx_map in dot_groups.items():
        if len(idx_map) >= 2:
            ordered = [idx_map[k] for k in sorted(idx_map.keys())]
            if base in bare_by_stem and len(ordered) in (2, 3):
                ordered.append(bare_by_stem[base])
            if len(ordered) > len(best_seq):
                best_seq = ordered

    # 2. Pure numeric layer names (00..03, 0..3, 1..4, 1..3)
    if len(best_seq) < 2:
        num_map: dict[int, Any] = {}
        for child in non_groups:
            stem = _strip_mouth_prefix(child.name())
            if re.fullmatch(r"\d{1,2}", stem):
                idx = int(stem)
                if 0 <= idx <= 4 and idx not in num_map:
                    num_map[idx] = child
        if 2 <= len(num_map) <= 4:
            best_seq = [num_map[k] for k in sorted(num_map.keys())]

    if len(best_seq) >= 4:
        lvl_map = {"closed": best_seq[0], "small": best_seq[1], "mid": best_seq[2], "open": best_seq[3]}
        rb_map = {
            "X": "closed", "A": "closed",
            "B": "small", "F": "small", "G": "small", "H": "small",
            "C": "mid", "E": "mid",
            "D": "open",
        }
        return "openness4", {r: lvl_map[v] for r, v in rb_map.items()}
    if len(best_seq) == 3:
        lvl_map = {"closed": best_seq[0], "mid": best_seq[1], "open": best_seq[2]}
        rb_map3 = {
            "X": "closed", "A": "closed",
            "C": "mid", "B": "mid", "F": "mid", "G": "mid", "H": "mid",
            "D": "open", "E": "open",
        }
        return "openness3", {r: lvl_map[v] for r, v in rb_map3.items()}
    if len(best_seq) == 2:
        lvl_map = {"closed": best_seq[0], "open": best_seq[1]}
        return "openness3", {"X": lvl_map["closed"], "A": lvl_map["closed"], "D": lvl_map["open"], "E": lvl_map["open"]}
    return None, {}


def normalize_mouth_name(raw_name: str) -> str | None:
    """Map a Krita layer name ('A', 'mouth_A', 'viseme_G', 'MBP', 'rest', 'FV', 'AI') to Rhubarb X, A-H."""
    s = _strip_mouth_prefix(raw_name)
    if not s:
        return None
    if s in _SHAPE_ALIASES:
        return _SHAPE_ALIASES[s]
    return None


def _is_preston_blair_group(names: list[str]) -> bool:
    lowered = {_strip_mouth_prefix(n) for n in names}
    pb_markers = {"rest", "mbp", "etc", "ai", "fv", "wq"}
    return len(lowered & pb_markers) >= 2


def _is_anime_vowel_group(names: list[str]) -> bool:
    lowered = {_strip_mouth_prefix(n) for n in names}
    kana_set = {"あ", "い", "う", "え", "お", "ん"}
    if len(lowered & kana_set) >= 2:
        return True
    rhubarb_only = {"b", "c", "d", "f", "g", "h", "x"}
    return len(lowered & {"a", "i", "u", "e", "o"}) >= 3 and len(lowered & rhubarb_only) == 0


def is_anime_source(source: MouthSource) -> bool:
    """Return True when source is an anime 5-vowel mouth group (あ..お/ん or a..o/N)."""
    if source.mode == "anime":
        return True
    if source.kind != "group" or source.node is None or not hasattr(source.node, "childNodes"):
        return False
    children = list(source.node.childNodes())
    names = [str(c.name()) for c in children]
    for c in children:
        release_node(c)
    return (not _is_preston_blair_group(names)) and _is_anime_vowel_group(names)


def detect_group_mode(group_node: Any) -> str:
    """Return detected mouth mode ('rhubarb', 'anime', 'openness4', or 'openness3') for a Krita Group Layer."""
    mode, matched = _match_group_children_with_mode(group_node)
    seen: set[int] = set()
    for n in matched.values():
        if id(n) not in seen:
            seen.add(id(n))
            release_node(n)
    return mode


def _match_group_children_with_mode(group_node: Any) -> tuple[str, dict[str, Any]]:
    children = list(group_node.childNodes())
    names = [str(c.name()) for c in children]
    use_pb = _is_preston_blair_group(names)
    use_anime = (not use_pb) and _is_anime_vowel_group(names)

    if use_anime:
        anime_by_key: dict[str, Any] = {}
        anime_aliases = {
            "あ": "a", "a": "a",
            "い": "i", "i": "i",
            "う": "u", "u": "u",
            "え": "e", "e": "e",
            "お": "o", "o": "o",
            "ん": "N", "n": "N", "x": "N", "rest": "N", "closed": "N", "sil": "N", "pau": "N",
        }
        for child in children:
            if hasattr(child, "type") and str(child.type()) == "grouplayer":
                continue
            key = anime_aliases.get(_strip_mouth_prefix(child.name()))
            if key and key not in anime_by_key:
                anime_by_key[key] = child
        rhubarb_to_v = {"X": "N", "A": "N", "B": "i", "C": "e", "D": "a", "E": "o", "F": "u", "G": "u", "H": "i"}
        res = {r_shape: anime_by_key[v] for r_shape, v in rhubarb_to_v.items() if v in anime_by_key}
        kept = {id(v) for v in res.values()}
        for c in children:
            if id(c) not in kept:
                release_node(c)
        return "anime", res

    pb_map = {
        "rest": "X",
        "mbp": "A",
        "etc": "B",
        "e": "C",
        "ai": "D",
        "o": "E",
        "u": "F",
        "wq": "F",
        "fv": "G",
        "l": "H",
    }

    matched: dict[str, Any] = {}
    for child in children:
        if hasattr(child, "type") and str(child.type()) == "grouplayer":
            continue
        raw = _strip_mouth_prefix(child.name())
        shape = pb_map.get(raw) if use_pb else normalize_mouth_name(child.name())
        if shape and shape not in matched:
            matched[shape] = child
    if len(matched) >= 2:
        kept = {id(v) for v in matched.values()}
        for c in children:
            if id(c) not in kept:
                release_node(c)
        return "rhubarb", matched

    open_mode, open_matched = _match_openness_children(group_node, children)
    if open_mode and open_matched:
        kept = {id(v) for v in open_matched.values()}
        for c in children:
            if id(c) not in kept:
                release_node(c)
        return open_mode, open_matched

    kept = {id(v) for v in matched.values()}
    for c in children:
        if id(c) not in kept:
            release_node(c)
    return "rhubarb", matched


def match_group_children(group_node: Any) -> dict[str, Any]:
    """Map Rhubarb shapes ('X','A'..'H') -> child nodes inside a Krita Group Layer.

    Supports Rhubarb (X, A-H), Preston Blair (rest, MBP, etc, E, AI, O, U, FV, L),
    Japanese/anime 5-vowel groups (あ/い/う/え/お/ん), and Japanese 口パク openness rigs
    (4-level 閉/小/中/大, 3-level 閉/半開/開, PSDTool *閉..*大, and YMM4 00..03 / .0..3).
    """
    _, matched = _match_group_children_with_mode(group_node)
    return matched


def _iter_nodes_preorder(node: Any):
    for child in node.childNodes():
        yield child
        yield from _iter_nodes_preorder(child)


def find_mouth_sources(doc: Any) -> list[MouthSource]:
    """Discover mouth library groups (layers X, A-H) and 9-frame animated mouth layers in doc."""
    if doc is None:
        return []
    root = doc.rootNode()
    sources: list[MouthSource] = []

    for node in _iter_nodes_preorder(root):
        kept = False
        ntype = str(node.type()) if hasattr(node, "type") else ""
        if ntype == "grouplayer":
            mode, mapping = _match_group_children_with_mode(node)
            if len(mapping) >= 2:
                ordered = tuple(s for s in RHUBARB_SHAPES if s in mapping)
                sources.append(MouthSource(label=str(node.name()), kind="group", node=node, matched_shapes=ordered, mode=mode))
                kept = True
            seen_m: set[int] = set()
            for child_node in mapping.values():
                if id(child_node) not in seen_m:
                    seen_m.add(id(child_node))
                    release_node(child_node)
        elif ntype == "paintlayer" and hasattr(node, "animated") and node.animated():
            if str(node.name()) != "Mouth (LipSync)":
                frames_present = tuple(
                    RHUBARB_SHAPES[i]
                    for i in range(len(RHUBARB_SHAPES))
                    if hasattr(node, "hasKeyframeAtTime") and node.hasKeyframeAtTime(i)
                )
                if len(frames_present) >= 2:
                    sources.append(
                        MouthSource(
                            label=f"{node.name()} (frames 0–8)",
                            kind="animated",
                            node=node,
                            matched_shapes=frames_present,
                        )
                    )
                    kept = True
        if not kept:
            release_node(node)
    return sources


def detect_document_audio(doc: Any) -> str:
    """Detect timeline audio path from Krita 5.3+ doc.audioTracks() or saved .kra maindoc.xml."""
    if doc is None:
        return ""
    if hasattr(doc, "audioTracks"):
        try:
            tracks = list(doc.audioTracks() or [])
            for tr in tracks:
                p = Path(str(tr))
                if p.exists():
                    return str(p)
        except Exception:
            pass

    fname = str(doc.fileName() or "").strip() if hasattr(doc, "fileName") else ""
    if not fname:
        return ""
    kra_path = Path(fname)
    if not kra_path.exists() or kra_path.suffix.lower() != ".kra":
        return ""
    try:
        with zipfile.ZipFile(kra_path, "r") as zf:
            if "maindoc.xml" not in zf.namelist():
                return ""
            xml_root = ET.fromstring(zf.read("maindoc.xml"))
            for elem in xml_root.iter():
                tag = elem.tag.split("}")[-1].lower()
                if tag == "audio":
                    for attr in ("masterChannelPath", "file", "path", "src"):
                        val = elem.attrib.get(attr, "").strip()
                        if val:
                            cand = Path(val)
                            if not cand.is_absolute():
                                cand = kra_path.parent / cand
                            if cand.exists():
                                return str(cand)
    except Exception:
        return ""
    return ""


def _read_node_pixels(node: Any, w: int, h: int) -> bytes:
    if hasattr(node, "projectionPixelData"):
        data = bytes(node.projectionPixelData(0, 0, w, h))
        if any(data):
            return data
    return bytes(node.pixelData(0, 0, w, h))


def _extract_mouth_buffers(doc: Any, source: MouthSource) -> dict[str, bytes]:
    """Read raw Krita pixel buffers for each shape (works on Paint and Vector layers at any bit depth)."""
    W, H = int(doc.width()), int(doc.height())
    raw_map: dict[str, bytes] = {}
    if source.kind == "group":
        children = match_group_children(source.node)
        try:
            for shape, node in children.items():
                raw_map[shape] = _read_node_pixels(node, W, H)
        finally:
            seen_c: set[int] = set()
            for node in children.values():
                if id(node) not in seen_c:
                    seen_c.add(id(node))
                    release_node(node)
    elif source.kind == "animated":
        node = source.node
        for idx, shape in enumerate(RHUBARB_SHAPES):
            if hasattr(node, "hasKeyframeAtTime") and not node.hasKeyframeAtTime(idx):
                continue
            if hasattr(node, "pixelDataAtTime"):
                raw_map[shape] = bytes(node.pixelDataAtTime(0, 0, W, H, idx))
            else:
                doc.setCurrentTime(idx)
                doc.waitForDone()
                raw_map[shape] = bytes(node.pixelData(0, 0, W, H))
    else:
        raise ValueError(f"Unknown mouth source kind: {source.kind!r}")

    if not raw_map:
        raise RuntimeError(f"Mouth source {source.label!r} contains no readable mouth shapes.")

    # Resolve fallbacks for any omitted mouth shapes (e.g. 6-shape rigs without G/H)
    full_map: dict[str, bytes] = {}
    first_buf = next(iter(raw_map.values()))
    for shape in RHUBARB_SHAPES:
        chosen = first_buf
        for cand in _FALLBACK_ORDER[shape]:
            if cand in raw_map:
                chosen = raw_map[cand]
                break
        full_map[shape] = chosen
    return full_map


def dedupe_cues_to_frames(cues: list[MouthCue], fps: float, start_frame: int = 0) -> list[tuple[int, str]]:
    """Map cues onto integer Krita timeline frames, emitting only frames where the shape changes."""
    frame_map: dict[int, str] = {}
    for cue in cues:
        fr = int(start_frame) + int(round(float(cue.start) * float(fps)))
        if fr < 0:
            fr = 0
        frame_map[fr] = cue.value

    ordered: list[tuple[int, str]] = []
    prev: str | None = None
    for fr in sorted(frame_map.keys()):
        val = frame_map[fr]
        if val == prev:
            continue
        ordered.append((fr, val))
        prev = val
    return ordered


def _find_child_by_name(parent: Any, name: str) -> Any | None:
    found = None
    for child in parent.childNodes():
        if found is None and str(child.name()) == name:
            found = child
        else:
            release_node(child)
    return found


def apply_cues_to_document(
    doc: Any,
    cues: list[MouthCue],
    source: MouthSource,
    *,
    start_frame: int = 0,
    duration_s: float = 0.0,
    output_layer_name: str = "Mouth (LipSync)",
    mute_source: bool = True,
    add_blank_frame_fn: Callable[[], None] | None = None,
    process_events_fn: Callable[[], None] | None = None,
) -> int:
    """Write stepped mouth keyframes directly onto an animated Krita paint layer."""
    if doc is None:
        raise RuntimeError("Open a Krita document first.")

    fps = float(doc.framesPerSecond() or 24.0) if hasattr(doc, "framesPerSecond") else 24.0
    W, H = int(doc.width()), int(doc.height())
    keys = dedupe_cues_to_frames(cues, fps=fps, start_frame=start_frame)
    if not keys:
        return 0

    orig_time = int(doc.currentTime()) if hasattr(doc, "currentTime") else 0
    orig_active = doc.activeNode() if hasattr(doc, "activeNode") else None
    out_node: Any = None
    out_node_from_children = False

    try:
        buffers = _extract_mouth_buffers(doc, source)

        # Extend clip & playback range BEFORE creating keyframes so Krita 5.3.3 KisAnimUtils
        # never hits SAFE ASSERT or truncates keyframes past the default 0–100 frame clip range.
        end_frame = max(keys[-1][0], int(start_frame) + int(round(duration_s * fps)))
        first_frame = min(keys[0][0], int(start_frame))
        if hasattr(doc, "fullClipRangeStartTime") and hasattr(doc, "setFullClipRangeStartTime"):
            if int(doc.fullClipRangeStartTime()) > first_frame:
                doc.setFullClipRangeStartTime(int(first_frame))
        if hasattr(doc, "fullClipRangeEndTime") and hasattr(doc, "setFullClipRangeEndTime"):
            if int(doc.fullClipRangeEndTime()) < end_frame:
                doc.setFullClipRangeEndTime(int(end_frame))
        if hasattr(doc, "setPlayBackRange") and hasattr(doc, "playBackEndTime"):
            if int(doc.playBackEndTime()) < end_frame:
                pb_start = int(doc.playBackStartTime()) if hasattr(doc, "playBackStartTime") else int(first_frame)
                doc.setPlayBackRange(min(pb_start, int(first_frame)), int(end_frame))
        doc.waitForDone()
        if process_events_fn is not None:
            process_events_fn()

        root = doc.rootNode()
        parent_node = source.node.parentNode() if hasattr(source.node, "parentNode") else None
        parent = parent_node if parent_node is not None else root

        out_node = _find_child_by_name(parent, output_layer_name)
        if out_node is not None and int(start_frame) == 0 and not same_node(out_node, source.node):
            if hasattr(parent, "removeChildNode"):
                parent.removeChildNode(out_node)
                release_node(out_node)
                out_node = None
        if out_node is not None:
            out_node_from_children = True

        if out_node is None:
            out_node = doc.createNode(output_layer_name, "paintlayer")
            out_node.enableAnimation()
            parent.addChildNode(out_node, source.node)
        elif hasattr(out_node, "animated") and not out_node.animated():
            out_node.enableAnimation()

        if mute_source and hasattr(source.node, "setVisible") and not same_node(source.node, out_node):
            source.node.setVisible(False)

        if hasattr(doc, "setActiveNode"):
            doc.setActiveNode(out_node)
            doc.waitForDone()
            if process_events_fn is not None:
                process_events_fn()

        def _write_key(frame_t: int, shape: str) -> None:
            doc.setCurrentTime(int(frame_t))
            doc.waitForDone()
            if process_events_fn is not None:
                process_events_fn()
            has_kf = hasattr(out_node, "hasKeyframeAtTime") and out_node.hasKeyframeAtTime(int(frame_t))
            if add_blank_frame_fn is not None and not has_kf:
                add_blank_frame_fn()
                doc.waitForDone()
                if process_events_fn is not None:
                    process_events_fn()
            out_node.setPixelData(buffers[shape], 0, 0, W, H)
            doc.waitForDone()

        for frame_t, shape in keys:
            _write_key(frame_t, shape)

        # Readback verification: retry any missed frame once and fail explicitly if Krita dropped keyframes.
        if hasattr(out_node, "hasKeyframeAtTime"):
            missing = [(ft, sh) for ft, sh in keys if not out_node.hasKeyframeAtTime(int(ft))]
            if missing:
                if hasattr(doc, "setFullClipRangeEndTime"):
                    doc.setFullClipRangeEndTime(int(end_frame))
                doc.waitForDone()
                if process_events_fn is not None:
                    process_events_fn()
                for frame_t, shape in missing:
                    _write_key(frame_t, shape)
                still_missing = [ft for ft, _ in keys if not out_node.hasKeyframeAtTime(int(ft))]
                if still_missing:
                    raise RuntimeError(
                        f"Krita keyframe readback mismatch: wrote {len(keys) - len(still_missing)}/{len(keys)} "
                        f"keyframes (missing frames: {still_missing[:8]})."
                    )
    finally:
        if orig_active is not None and hasattr(doc, "setActiveNode"):
            try:
                if not same_node(doc.activeNode(), orig_active):
                    doc.setActiveNode(orig_active)
            except Exception:
                pass
        if hasattr(doc, "setCurrentTime"):
            doc.setCurrentTime(orig_time)
        if out_node_from_children and out_node is not None:
            release_node(out_node)
        if hasattr(doc, "refreshProjection"):
            doc.refreshProjection()

    return len(keys)
