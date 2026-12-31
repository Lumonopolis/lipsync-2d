"""Krita 5.x document inspection, mouth library extraction, and timeline keyframe writer.

CRITICAL Krita 5.3.3 API invariant:
Krita returns fresh Python wrapper objects from activeNode()/childNodes(), so NEVER compare
Krita Node instances with `is` or `is not`; ALWAYS use `_same_node()` (uniqueId / ==).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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
)


def _strip_mouth_prefix(raw_name: str) -> str:
    s = str(raw_name).strip().lower()
    for prefix in _MOUTH_PREFIXES:
        if s.startswith(prefix):
            return s[len(prefix) :].strip()
    return s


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
    if source.kind != "group" or source.node is None or not hasattr(source.node, "childNodes"):
        return False
    names = [str(c.name()) for c in source.node.childNodes()]
    return (not _is_preston_blair_group(names)) and _is_anime_vowel_group(names)


def match_group_children(group_node: Any) -> dict[str, Any]:
    """Map Rhubarb shapes ('X','A'..'H') -> child nodes inside a Krita Group Layer.

    Supports Rhubarb (X, A-H), Preston Blair (rest, MBP, etc, E, AI, O, U, FV, L),
    and Japanese/anime 5-vowel mouth groups (あ/い/う/え/お/ん or a/i/u/e/o/N).
    """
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
        return {r_shape: anime_by_key[v] for r_shape, v in rhubarb_to_v.items() if v in anime_by_key}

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
        ntype = str(node.type()) if hasattr(node, "type") else ""
        if ntype == "grouplayer":
            mapping = match_group_children(node)
            if len(mapping) >= 2:
                ordered = tuple(s for s in RHUBARB_SHAPES if s in mapping)
                sources.append(MouthSource(label=str(node.name()), kind="group", node=node, matched_shapes=ordered))
        elif ntype == "paintlayer" and hasattr(node, "animated") and node.animated():
            if str(node.name()) == "Mouth (LipSync)":
                continue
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
        for shape, node in children.items():
            raw_map[shape] = _read_node_pixels(node, W, H)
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
    for child in parent.childNodes():
        if str(child.name()) == name:
            return child
    return None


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

    try:
        buffers = _extract_mouth_buffers(doc, source)

        root = doc.rootNode()
        parent = (
            source.node.parentNode()
            if hasattr(source.node, "parentNode") and source.node.parentNode() is not None
            else root
        )

        out_node = _find_child_by_name(parent, output_layer_name)
        if out_node is not None and int(start_frame) == 0 and not same_node(out_node, source.node):
            if hasattr(parent, "removeChildNode"):
                parent.removeChildNode(out_node)
                out_node = None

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

        for frame_t, shape in keys:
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

        end_frame = max(keys[-1][0], int(start_frame) + int(round(duration_s * fps)))
        if hasattr(doc, "fullClipRangeEndTime") and hasattr(doc, "setFullClipRangeEndTime"):
            if int(doc.fullClipRangeEndTime()) < end_frame:
                doc.setFullClipRangeEndTime(int(end_frame))
    finally:
        if orig_active is not None and hasattr(doc, "setActiveNode"):
            try:
                if not same_node(doc.activeNode(), orig_active):
                    doc.setActiveNode(orig_active)
            except Exception:
                pass
        if hasattr(doc, "setCurrentTime"):
            doc.setCurrentTime(orig_time)
        if hasattr(doc, "refreshProjection"):
            doc.refreshProjection()

    return len(keys)
