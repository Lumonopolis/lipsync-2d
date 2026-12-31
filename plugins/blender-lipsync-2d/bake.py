"""Blender 4.3-5.2+ audio loading and keyframe baking (GPv3/GPv2, Shape Keys, Property/Bone)."""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from .core_bridge import (
    ANIME_VOWELS,
    AnalysisResult,
    MouthCue,
    OCULUS_VISEMES,
    OPENNESS3_LEVELS,
    OPENNESS4_LEVELS,
    RHUBARB_SHAPES,
    RHUBARB_TO_ANIME_VOWEL,
    RHUBARB_TO_OPENNESS3,
    RHUBARB_TO_OPENNESS4,
    analyze_audio_np,
    decode_anime_cues,
    decode_openness_cues,
    get_model,
    is_score_file,
    load_score_file,
    load_wav_mono_16k_np,
)

SAMPLE_RATE = 16000
SHAPE_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(RHUBARB_SHAPES)}
ANIME_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(ANIME_VOWELS)}
OPENNESS4_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(OPENNESS4_LEVELS)}
OPENNESS3_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(OPENNESS3_LEVELS)}
DEFAULT_SHAPE_FRAMES: dict[str, int] = {s: i + 1 for i, s in enumerate(RHUBARB_SHAPES)}
DEFAULT_ANIME_FRAMES: dict[str, int] = {s: i + 1 for i, s in enumerate(ANIME_VOWELS)}
DEFAULT_OPENNESS4_FRAMES: dict[str, int] = {s: i + 1 for i, s in enumerate(OPENNESS4_LEVELS)}
DEFAULT_OPENNESS3_FRAMES: dict[str, int] = {s: i + 1 for i, s in enumerate(OPENNESS3_LEVELS)}

_OPENNESS_PREFIXES: tuple[str, ...] = (
    "viseme_", "viseme-", "viseme ",
    "mouth_", "mouth-", "mouth ",
    "lip_", "lips_",
    "口パク_", "口パク-", "口パク ",
    "口_", "口-", "口 ",
    "くち_", "くち-", "くち ",
)
_OPENNESS_ALIASES: dict[str, str] = {
    "閉": "closed", "閉じ": "closed", "閉じ口": "closed", "閉口": "closed", "口閉": "closed",
    "とじ": "closed", "とじ口": "closed", "無": "closed", "closed": "closed", "close": "closed",
    "rest": "closed", "sil": "closed", "idle": "closed", "ん": "closed",
    "小": "small", "小口": "small", "微開": "small", "少し開": "small", "少し開き": "small",
    "ほぼ閉": "small", "ほぼ閉じ": "small", "small": "small", "tiny": "small", "narrow": "small",
    "中": "mid", "中口": "mid", "半開": "mid", "半開き": "mid", "はんかい": "mid",
    "普通": "mid", "ほぼ開": "mid", "ほぼ開き": "mid", "mid": "mid", "medium": "mid",
    "half": "mid", "half_open": "mid", "half-open": "mid",
    "大": "open", "大口": "open", "開": "open", "開き": "open", "開き口": "open",
    "全開": "open", "open": "open", "wide": "open", "large": "open", "big": "open",
}


def _clean_shape_key_name(raw_name: str) -> str:
    s = unicodedata.normalize("NFKC", str(raw_name)).strip()
    s = s.lstrip("*!#_-・").strip().lower()
    for prefix in _OPENNESS_PREFIXES:
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    m = re.match(r"^\d+[_\-\s\.]+(.+)$", s)
    if m and not m.group(1).isdigit():
        s = m.group(1).strip()
    return s


def _match_openness_shape_keys(blocks: Any) -> tuple[str | None, dict[str, Any]]:
    """Detect 4-level (閉/小/中/大) or 3-level (閉/半開/開) Japanese 口パク shape keys."""
    found: dict[str, Any] = {}
    has_non_generic = False
    generic_only = {"closed", "close", "rest", "sil", "idle", "ん"}
    for kb in blocks:
        cleaned = _clean_shape_key_name(kb.name)
        lvl = _OPENNESS_ALIASES.get(cleaned)
        matched_tok = cleaned
        if lvl is None:
            m_par = re.search(r"\(([^()]+)\)$", cleaned)
            if m_par:
                inner = m_par.group(1).strip()
                lvl = _OPENNESS_ALIASES.get(inner)
                matched_tok = inner
        if lvl and lvl not in found:
            found[lvl] = kb
            if matched_tok not in generic_only:
                has_non_generic = True
    if len(found) < 2 or not has_non_generic:
        return None, {}
    if "small" in found:
        return "openness4", found
    out3: dict[str, Any] = {}
    if "closed" in found:
        out3["closed"] = found["closed"]
    if "mid" in found:
        out3["half"] = found["mid"]
    if "open" in found:
        out3["open"] = found["open"]
    if len(out3) >= 2:
        return "openness3", out3
    return None, {}


def _resolve_cues_for_mouth_set(result: AnalysisResult, mouth_set: str) -> list[MouthCue]:
    mode = (mouth_set or "rhubarb").lower()
    if mode == "anime":
        if result.anime_cues is not None:
            return list(result.anime_cues)
        if result.viseme15_probs.shape[0] > 0:
            return decode_anime_cues(
                result.viseme15_probs,
                denoise_strength=result.denoise_strength,
                total_duration=result.duration,
            )
        return [MouthCue(c.start, c.end, RHUBARB_TO_ANIME_VOWEL.get(c.value, "N")) for c in result.cues]
    if mode == "openness4":
        if result.openness4_cues is not None:
            return list(result.openness4_cues)
        if result.viseme15_probs.shape[0] > 0:
            return decode_openness_cues(
                result.viseme15_probs,
                mouth_curves=result.mouth_curves if result.mouth_curves.shape[0] > 0 else None,
                levels=4,
                denoise_strength=result.denoise_strength,
                total_duration=result.duration,
            )
        return [MouthCue(c.start, c.end, RHUBARB_TO_OPENNESS4.get(c.value, "closed")) for c in result.cues]
    if mode == "openness3":
        if result.openness3_cues is not None:
            return list(result.openness3_cues)
        if result.viseme15_probs.shape[0] > 0:
            return decode_openness_cues(
                result.viseme15_probs,
                mouth_curves=result.mouth_curves if result.mouth_curves.shape[0] > 0 else None,
                levels=3,
                denoise_strength=result.denoise_strength,
                total_duration=result.duration,
            )
        return [MouthCue(c.start, c.end, RHUBARB_TO_OPENNESS3.get(c.value, "closed")) for c in result.cues]
    return list(result.cues)


def get_scene_fps(scene: Any) -> float:
    fps = float(scene.render.fps)
    base = float(getattr(scene.render, "fps_base", 1.0) or 1.0)
    return fps / base


def get_vse_strips(scene: Any) -> list[Any]:
    """Return all VSE strips across Blender 4.3-4.5 (sequences) and 5.0+ (strips)."""
    se = getattr(scene, "sequence_editor", None)
    if se is None:
        return []
    coll = se.strips if hasattr(se, "strips") else getattr(se, "sequences", None)
    if coll is None:
        return []
    return list(coll)


def get_vse_sound_strips(scene: Any) -> list[Any]:
    return [s for s in get_vse_strips(scene) if getattr(s, "type", None) == "SOUND"]


def _strip_timing(strip: Any, fps: float) -> tuple[int, float, float]:
    """Return (audio_start_frame, trim_start_s, trim_end_s) without Blender 5.2 deprecation warnings.

    Handles both positive trims and extended-left handles / negative sound_offset cleanly so
    lip-sync keys align to where audio actually begins on the timeline.
    """
    if hasattr(strip, "left_handle") and hasattr(strip, "right_handle"):
        left = float(strip.left_handle)
        right = float(strip.right_handle)
        trim_frames = float(getattr(strip, "left_handle_offset", 0.0)) + float(getattr(strip, "content_trim_start", 0.0))
    else:
        left = float(strip.frame_final_start)
        right = float(strip.frame_final_end)
        trim_frames = float(getattr(strip, "frame_offset_start", 0.0)) + float(getattr(strip, "animation_offset_start", 0.0))

    sound_offset_s = float(getattr(strip, "sound_offset", 0.0))
    raw_trim_s = trim_frames / fps + sound_offset_s
    dur_s = max(0.0, (right - left) / fps)
    if raw_trim_s < 0.0:
        eff_start_frame = int(round(left - raw_trim_s * fps))
        trim_start_s = 0.0
        trim_end_s = max(0.0, dur_s + raw_trim_s)
    else:
        eff_start_frame = int(round(left))
        trim_start_s = raw_trim_s
        trim_end_s = raw_trim_s + dur_s
    return eff_start_frame, trim_start_s, trim_end_s


def decode_audio_file_16k(
    filepath: str | Path,
    *,
    trim_start_s: float = 0.0,
    trim_end_s: float | None = None,
) -> tuple[np.ndarray, float]:
    """Decode any Blender-supported audio file (WAV/MP3/OGG/FLAC) to 16 kHz mono float32."""
    abs_path = Path(filepath)
    if not abs_path.exists():
        raise FileNotFoundError(f"Audio file not found: {abs_path}")

    if abs_path.suffix.lower() == ".wav":
        try:
            wav, full_dur = load_wav_mono_16k_np(abs_path)
            if trim_start_s > 0.0 or trim_end_s is not None:
                s0 = max(0, int(round(trim_start_s * SAMPLE_RATE)))
                s1 = wav.shape[0] if trim_end_s is None else min(wav.shape[0], int(round(trim_end_s * SAMPLE_RATE)))
                wav = wav[s0:s1].copy()
                full_dur = float(wav.shape[0]) / float(SAMPLE_RATE)
            return wav, full_dur
        except ValueError:
            pass

    try:
        import aud

        snd = aud.Sound(str(abs_path))
        if trim_start_s > 0.0 or trim_end_s is not None:
            end_val = float(trim_end_s) if trim_end_s is not None else -1.0
            snd = snd.limit(float(trim_start_s), end_val)
        data = np.asarray(snd.resample(SAMPLE_RATE, True).data(), dtype=np.float32)
        if data.ndim == 2:
            wav = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0].copy()
        else:
            wav = data.reshape(-1).copy()
        return np.ascontiguousarray(wav, dtype=np.float32), float(wav.shape[0]) / float(SAMPLE_RATE)
    except Exception:
        wav, full_dur = load_wav_mono_16k_np(abs_path)
        if trim_start_s > 0.0 or trim_end_s is not None:
            s0 = max(0, int(round(trim_start_s * SAMPLE_RATE)))
            s1 = wav.shape[0] if trim_end_s is None else min(wav.shape[0], int(round(trim_end_s * SAMPLE_RATE)))
            wav = wav[s0:s1].copy()
            full_dur = float(wav.shape[0]) / float(SAMPLE_RATE)
        return wav, full_dur


def load_audio_from_vse_strip(scene: Any, strip: Any) -> tuple[np.ndarray, float, int]:
    """Decode a VSE SoundStrip respecting timeline position, trims, and packed .blend audio."""
    import bpy

    sound = getattr(strip, "sound", None)
    if sound is None:
        raise ValueError(f"Sound strip {strip.name!r} has no linked audio datablock.")

    fps = get_scene_fps(scene)
    start_frame, trim_start_s, trim_end_s = _strip_timing(strip, fps)
    packed = getattr(sound, "packed_file", None)
    if packed is not None and getattr(packed, "data", None):
        suffix = Path(sound.filepath).suffix or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(packed.data)
                tmp_path = tf.name
            wav, dur = decode_audio_file_16k(tmp_path, trim_start_s=trim_start_s, trim_end_s=trim_end_s)
            return wav, dur, start_frame
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    resolved = bpy.path.abspath(sound.filepath, library=getattr(sound, "library", None))
    wav, dur = decode_audio_file_16k(resolved, trim_start_s=trim_start_s, trim_end_s=trim_end_s)
    return wav, dur, start_frame


def _rna_escape(name: str) -> str:
    return str(name).replace("\\", "\\\\").replace('"', '\\"')


def _iter_owner_fcurves(anim_owner: Any) -> list[Any]:
    """Iterate only the FCurves bound to anim_owner (respects Blender 5.0+ Action Slots)."""
    anim_data = getattr(anim_owner, "animation_data", None)
    action = getattr(anim_data, "action", None) if anim_data is not None else None
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    slot = getattr(anim_data, "action_slot", None)
    if slot is None:
        return []
    slot_handle = getattr(slot, "handle", None)
    out: list[Any] = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                bag_slot = getattr(bag, "slot", None)
                bag_handle = getattr(bag, "slot_handle", None)
                if bag_slot is not None and bag_slot != slot:
                    continue
                if bag_slot is None and slot_handle is not None and bag_handle is not None and bag_handle != slot_handle:
                    continue
                out.extend(getattr(bag, "fcurves", ()))
    return out


def _clear_fcurve_range(anim_owner: Any, data_paths: set[str], start_frame: int, end_frame: int) -> None:
    for fc in _iter_owner_fcurves(anim_owner):
        if fc.data_path not in data_paths:
            continue
        kps = fc.keyframe_points
        for idx in range(len(kps) - 1, -1, -1):
            x = float(kps[idx].co[0])
            if start_frame - 0.01 <= x <= end_frame + 0.01:
                kps.remove(kps[idx], fast=True)
        fc.update()


def _set_fcurve_interpolation(
    anim_owner: Any,
    data_paths: set[str],
    interp: str,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> None:
    for fc in _iter_owner_fcurves(anim_owner):
        if fc.data_path in data_paths:
            for kp in fc.keyframe_points:
                x = float(kp.co[0])
                if start_frame is not None and x < start_frame - 0.01:
                    continue
                if end_frame is not None and x > end_frame + 0.01:
                    continue
                kp.interpolation = interp


def _dedupe_cues(cues: list[MouthCue], fps: float, start_frame: int) -> list[tuple[int, str]]:
    """Map cues onto integer scene frames, keeping the last shape when two cues collapse to one frame."""
    frame_map: dict[int, str] = {}
    for cue in cues:
        frame = start_frame + int(round(cue.start * fps))
        frame_map[frame] = cue.value

    ordered: list[tuple[int, str]] = []
    prev: str | None = None
    for frame in sorted(frame_map.keys()):
        shape = frame_map[frame]
        if shape == prev:
            continue
        ordered.append((frame, shape))
        prev = shape
    return ordered


def _dedupe_frame_cues(result: AnalysisResult, fps: float, start_frame: int) -> list[tuple[int, str]]:
    return _dedupe_cues(result.cues, fps, start_frame)


def bake_grease_pencil(
    obj: Any,
    result: AnalysisResult,
    *,
    fps: float,
    start_frame: int,
    shape_frames: dict[str, int] | None = None,
    layer_filter: str = "",
    modifier_name: str = "LipSync",
    mouth_set: str = "rhubarb",
) -> int:
    """Bake stepped Time Offset (FIX mode) keyframes onto a GPv3 or GPv2 object."""
    if obj.type not in ("GREASEPENCIL", "GPENCIL"):
        raise ValueError(f"Object {obj.name!r} is {obj.type}, expected Grease Pencil.")

    mode = (mouth_set or "rhubarb").lower()
    if mode == "openness4":
        mapping = dict(DEFAULT_OPENNESS4_FRAMES)
    elif mode == "openness3":
        mapping = dict(DEFAULT_OPENNESS3_FRAMES)
    elif mode == "anime":
        mapping = dict(DEFAULT_ANIME_FRAMES)
    else:
        mapping = dict(DEFAULT_SHAPE_FRAMES)
    if shape_frames:
        mapping.update(shape_frames)

    is_gpv3 = obj.type == "GREASEPENCIL"
    mod_coll = obj.modifiers if is_gpv3 else obj.grease_pencil_modifiers
    mod_type = "GREASE_PENCIL_TIME" if is_gpv3 else "GP_TIME"

    mod = mod_coll.get(modifier_name)
    if mod is None or mod.type != mod_type:
        mod = mod_coll.new(name=modifier_name, type=mod_type)

    mod.mode = "FIX"
    clean_layer = layer_filter.strip()
    if hasattr(mod, "tree_node_filter"):
        mod.tree_node_filter = clean_layer
    elif hasattr(mod, "layer_filter"):
        mod.layer_filter = clean_layer

    keys = _dedupe_cues(_resolve_cues_for_mouth_set(result, mode), fps, start_frame)
    if not keys:
        return 0

    end_frame = max(start_frame + int(round(result.duration * fps)), keys[-1][0])
    prefix = "modifiers" if is_gpv3 else "grease_pencil_modifiers"
    data_path = f'{prefix}["{_rna_escape(mod.name)}"].offset'
    _clear_fcurve_range(obj, {data_path}, start_frame, end_frame)

    for frame, shape in keys:
        mod.offset = int(mapping.get(shape, 1))
        mod.keyframe_insert(data_path="offset", frame=frame)

    _set_fcurve_interpolation(obj, {data_path}, "CONSTANT", start_frame, end_frame)
    return len(keys)


def bake_property_or_bone(
    obj: Any,
    result: AnalysisResult,
    *,
    fps: float,
    start_frame: int,
    pose_bone: Any | None = None,
    include_curves: bool = False,
    mouth_set: str = "rhubarb",
) -> int:
    """Bake stepped viseme index and optional continuous mouth curves onto an object or pose bone."""
    target = pose_bone if pose_bone is not None else obj
    prefix = f'pose.bones["{_rna_escape(pose_bone.name)}"]' if pose_bone is not None else ""

    mode = (mouth_set or "rhubarb").lower()
    idx_map = (
        OPENNESS4_TO_IDX
        if mode == "openness4"
        else OPENNESS3_TO_IDX
        if mode == "openness3"
        else ANIME_TO_IDX
        if mode == "anime"
        else SHAPE_TO_IDX
    )
    keys = _dedupe_cues(_resolve_cues_for_mouth_set(result, mode), fps, start_frame)
    if not keys:
        return 0

    end_frame = max(start_frame + int(round(result.duration * fps)), keys[-1][0])
    vis_path = f'{prefix}["rhubarb_viseme"]'
    clear_paths = {vis_path}
    if include_curves:
        for prop in ("jaw_open", "lip_round", "lip_close"):
            clear_paths.add(f'{prefix}["{prop}"]')
    _clear_fcurve_range(obj, clear_paths, start_frame, end_frame)

    if "rhubarb_viseme" not in target:
        target["rhubarb_viseme"] = 0
    for frame, shape in keys:
        target["rhubarb_viseme"] = int(idx_map.get(shape, 0))
        target.keyframe_insert(data_path='["rhubarb_viseme"]', frame=frame)
    _set_fcurve_interpolation(obj, {vis_path}, "CONSTANT", start_frame, end_frame)

    if include_curves and result.mouth_curves.shape[0] > 0:
        curve_props = ("jaw_open", "lip_round", "lip_close")
        for p in curve_props:
            if p not in target:
                target[p] = 0.0
        n_steps = result.mouth_curves.shape[0]
        frame_curves: dict[int, np.ndarray] = {}
        for i in range(n_steps):
            fr = start_frame + int(round(i * 0.02 * fps))
            frame_curves[fr] = result.mouth_curves[i]
        for fr in sorted(frame_curves.keys()):
            row = frame_curves[fr]
            for c_idx, prop in enumerate(curve_props):
                target[prop] = float(np.clip(row[c_idx], 0.0, 1.0))
                target.keyframe_insert(data_path=f'["{prop}"]', frame=fr)

    return len(keys)


def bake_shape_keys(
    obj: Any,
    result: AnalysisResult,
    *,
    fps: float,
    start_frame: int,
    smooth: bool = False,
    include_curves: bool = True,
) -> int:
    """Bake discrete viseme_X..H (or mouth_X..H) and optional continuous/Oculus shape keys on a mesh."""
    shape_keys = getattr(getattr(obj, "data", None), "shape_keys", None)
    if shape_keys is None:
        raise ValueError(f"Object {obj.name!r} has no Shape Keys.")
    blocks = shape_keys.key_blocks

    # Match viseme_X..H / mouth_X..H, then anime 5-vowel (あ..お), then Japanese 口パク openness (閉/小/中/大 or 閉/半開/開)
    rhubarb_blocks: dict[str, Any] = {}
    anime_blocks: dict[str, Any] = {}
    openness_mode: str | None = None
    openness_blocks: dict[str, Any] = {}
    for prefix in ("viseme_", "mouth_"):
        found = {s: blocks[f"{prefix}{s}"] for s in RHUBARB_SHAPES if f"{prefix}{s}" in blocks}
        if found:
            rhubarb_blocks = found
            break
    if not rhubarb_blocks:
        kana_names = {"N": "ん", "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}
        for prefix in ("viseme_", "mouth_", ""):
            found_a = {}
            for v in ANIME_VOWELS:
                if f"{prefix}{v}" in blocks:
                    found_a[v] = blocks[f"{prefix}{v}"]
                elif prefix == "" and kana_names[v] in blocks:
                    found_a[v] = blocks[kana_names[v]]
            if len(found_a) >= 2:
                anime_blocks = found_a
                break
    if not rhubarb_blocks and not anime_blocks:
        openness_mode, openness_blocks = _match_openness_shape_keys(blocks.values())

    oculus_blocks = {name: blocks[name] for name in OCULUS_VISEMES if name in blocks} if include_curves else {}
    curve_blocks = (
        {name: blocks[name] for name in ("jaw_open", "lip_round", "lip_close") if name in blocks}
        if include_curves
        else {}
    )

    if not rhubarb_blocks and not anime_blocks and not openness_blocks and not oculus_blocks and not curve_blocks:
        raise ValueError(
            "No matching Shape Keys found. Name keys 'viseme_X'..'viseme_H', 'mouth_a'..'mouth_o' (or あ..お), '閉/小/中/大' (or '閉/半開/開'), or Oculus 'sil'..'ou'."
        )

    keys = _dedupe_frame_cues(result, fps, start_frame)
    anime_keys: list[tuple[int, str]] = []
    if anime_blocks:
        anime_keys = _dedupe_cues(_resolve_cues_for_mouth_set(result, "anime"), fps, start_frame)
    openness_keys: list[tuple[int, str]] = []
    if openness_blocks and openness_mode:
        openness_keys = _dedupe_cues(_resolve_cues_for_mouth_set(result, openness_mode), fps, start_frame)

    active_keys = keys if rhubarb_blocks else (anime_keys if anime_blocks else openness_keys)
    end_frame = start_frame + int(round(result.duration * fps))
    max_frame = max(end_frame, active_keys[-1][0] if active_keys else start_frame)

    clear_paths = {
        f'key_blocks["{_rna_escape(kb.name)}"].value'
        for kb in (*rhubarb_blocks.values(), *anime_blocks.values(), *openness_blocks.values(), *oculus_blocks.values(), *curve_blocks.values())
    }
    _clear_fcurve_range(shape_keys, clear_paths, start_frame, max_frame)

    count = 0
    if rhubarb_blocks and keys:
        for frame, active_shape in keys:
            for shape, kb in rhubarb_blocks.items():
                kb.value = 1.0 if shape == active_shape else 0.0
                kb.keyframe_insert(data_path="value", frame=frame)
        rhubarb_paths = {f'key_blocks["{_rna_escape(kb.name)}"].value' for kb in rhubarb_blocks.values()}
        _set_fcurve_interpolation(shape_keys, rhubarb_paths, "LINEAR" if smooth else "CONSTANT", start_frame, max_frame)
        count = len(keys)
    elif anime_blocks and anime_keys:
        for frame, active_vowel in anime_keys:
            for vowel, kb in anime_blocks.items():
                kb.value = 1.0 if vowel == active_vowel else 0.0
                kb.keyframe_insert(data_path="value", frame=frame)
        anime_paths = {f'key_blocks["{_rna_escape(kb.name)}"].value' for kb in anime_blocks.values()}
        _set_fcurve_interpolation(shape_keys, anime_paths, "LINEAR" if smooth else "CONSTANT", start_frame, max_frame)
        count = len(anime_keys)
    elif openness_blocks and openness_keys:
        for frame, active_level in openness_keys:
            for level, kb in openness_blocks.items():
                kb.value = 1.0 if level == active_level else 0.0
                kb.keyframe_insert(data_path="value", frame=frame)
        open_paths = {f'key_blocks["{_rna_escape(kb.name)}"].value' for kb in openness_blocks.values()}
        _set_fcurve_interpolation(shape_keys, open_paths, "LINEAR" if smooth else "CONSTANT", start_frame, max_frame)
        count = len(openness_keys)

    if (oculus_blocks or curve_blocks) and result.mouth_curves.shape[0] > 0:
        n_steps = result.mouth_curves.shape[0]
        sampled_frames: dict[int, int] = {}
        for i in range(n_steps):
            fr = start_frame + int(round(i * 0.02 * fps))
            sampled_frames[fr] = i
        curve_idx = {"jaw_open": 0, "lip_round": 1, "lip_close": 2}
        oculus_idx = {name: i for i, name in enumerate(OCULUS_VISEMES)}
        for fr in sorted(sampled_frames.keys()):
            idx = sampled_frames[fr]
            for name, kb in curve_blocks.items():
                kb.value = float(np.clip(result.mouth_curves[idx, curve_idx[name]], 0.0, 1.0))
                kb.keyframe_insert(data_path="value", frame=fr)
            for name, kb in oculus_blocks.items():
                kb.value = float(np.clip(result.viseme15_probs[idx, oculus_idx[name]], 0.0, 1.0))
                kb.keyframe_insert(data_path="value", frame=fr)
        count = max(count, len(sampled_frames))

    return count


def run_bake(
    context: Any,
    *,
    source_mode: str,
    strip_name: str = "",
    audio_path: str = "",
    score_path: str = "",
    score_track: str = "",
    start_frame: int = 1,
    target_mode: str = "AUTO",
    gp_layer: str = "",
    shape_frames: dict[str, int] | None = None,
    mouth_set: str = "rhubarb",
    denoise: str = "auto",
    smooth_shapes: bool = False,
    include_curves: bool = False,
    weights_path: str | Path | None = None,
) -> tuple[AnalysisResult, int, str]:
    """End-to-end Blender bake helper usable both from the UI operator and headless scripts."""
    import bpy

    scene = context.scene
    obj = context.active_object
    if obj is None:
        raise ValueError("Select a Grease Pencil, Mesh, or Armature object first.")

    fps = get_scene_fps(scene)
    if source_mode == "SCORE":
        raw_score = score_path.strip() or audio_path.strip()
        if not raw_score:
            raise ValueError("Choose a vocal score file (.ustx, .svp, .ust, .vsqx, .lab) first.")
        resolved = bpy.path.abspath(raw_score)
        tl = load_score_file(resolved, track=score_track.strip() or None)
        result = AnalysisResult(
            cues=tl.cues,
            viseme15_probs=tl.viseme15_probs,
            rhubarb9_probs=tl.rhubarb9_probs,
            mouth_curves=tl.mouth_curves,
            duration=tl.duration,
            denoise_strength=0.0,
            clip_snr_db=60.0,
        )
        eff_start = int(start_frame)
    elif source_mode == "VSE":
        strips = get_vse_sound_strips(scene)
        strip = next((s for s in strips if s.name == strip_name), None) if strip_name else (strips[0] if strips else None)
        if strip is None:
            raise ValueError("Add a sound strip in the Video Sequencer or switch Source to Audio File.")
        wav, dur, eff_start = load_audio_from_vse_strip(scene, strip)
        model = get_model(weights_path)
        result = analyze_audio_np(model, wav, dur, denoise=denoise)  # type: ignore[arg-type]
    else:
        if not audio_path.strip():
            raise ValueError("Choose an audio or vocal score file first.")
        resolved = bpy.path.abspath(audio_path)
        eff_start = int(start_frame)
        if is_score_file(resolved):
            tl = load_score_file(resolved, track=score_track.strip() or None)
            result = AnalysisResult(
                cues=tl.cues,
                viseme15_probs=tl.viseme15_probs,
                rhubarb9_probs=tl.rhubarb9_probs,
                mouth_curves=tl.mouth_curves,
                duration=tl.duration,
                denoise_strength=0.0,
                clip_snr_db=60.0,
            )
        else:
            wav, dur = decode_audio_file_16k(resolved)
            model = get_model(weights_path)
            result = analyze_audio_np(model, wav, dur, denoise=denoise)  # type: ignore[arg-type]

    resolved_target = target_mode
    if resolved_target == "AUTO":
        if obj.type in ("GREASEPENCIL", "GPENCIL"):
            resolved_target = "GREASE_PENCIL"
        elif obj.type == "MESH" and getattr(obj.data, "shape_keys", None) is not None:
            resolved_target = "SHAPE_KEYS"
        else:
            resolved_target = "PROPERTY"

    if resolved_target == "GREASE_PENCIL":
        n_keys = bake_grease_pencil(
            obj,
            result,
            fps=fps,
            start_frame=eff_start,
            shape_frames=shape_frames,
            layer_filter=gp_layer,
            mouth_set=mouth_set,
        )
    elif resolved_target == "SHAPE_KEYS":
        n_keys = bake_shape_keys(
            obj,
            result,
            fps=fps,
            start_frame=eff_start,
            smooth=smooth_shapes,
            include_curves=include_curves,
        )
    elif resolved_target == "PROPERTY":
        pose_bone = context.active_pose_bone if (obj.type == "ARMATURE" and context.mode == "POSE") else None
        n_keys = bake_property_or_bone(
            obj,
            result,
            fps=fps,
            start_frame=eff_start,
            pose_bone=pose_bone,
            include_curves=include_curves,
            mouth_set=mouth_set,
        )
    else:
        raise ValueError(f"Unsupported target mode: {resolved_target!r}")

    return result, n_keys, resolved_target
