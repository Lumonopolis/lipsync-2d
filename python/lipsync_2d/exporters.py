"""Exporters for Rhubarb, Moho/OpenToonz, After Effects, Spine 2D, Unity, Live2D, Godot 4, and Blender."""

from __future__ import annotations

import json
import math
from xml.sax.saxutils import escape

import numpy as np

from lipsync_2d.decode import MouthCue
from lipsync_2d.visemes import (
    ANIME6_TO_ID,
    ANIME_VOWEL_KANA,
    ANIME_VOWELS,
    OCULUS_VISEMES,
    OPENNESS3_KANA,
    OPENNESS3_TO_ID,
    OPENNESS4_KANA,
    OPENNESS4_TO_ID,
    RHUBARB_SHAPES,
    RHUBARB_TO_ANIME_VOWEL,
    RHUBARB_TO_OPENNESS3,
    RHUBARB_TO_OPENNESS4,
)

PRESTON_BLAIR_MAP: dict[str, str] = {
    "X": "rest",
    "A": "MBP",
    "B": "etc",
    "C": "E",
    "D": "AI",
    "E": "O",
    "F": "U",
    "G": "FV",
    "H": "L",
}


def cues_to_anime_vowels(cues: list[MouthCue], *, kana: bool = False) -> list[MouthCue]:
    """Project Rhubarb cues to 6-state Japanese/anime vowels (N, a, i, u, e, o) and merge consecutive runs."""
    out: list[MouthCue] = []
    for c in cues:
        base = RHUBARB_TO_ANIME_VOWEL.get(c.value, c.value if c.value in ANIME6_TO_ID else "N")
        val = ANIME_VOWEL_KANA[base] if kana else base
        if out and out[-1].value == val and abs(out[-1].end - c.start) <= 0.005:
            out[-1] = MouthCue(start=out[-1].start, end=c.end, value=val)
        else:
            out.append(MouthCue(start=c.start, end=c.end, value=val))
    return out


def cues_to_openness(cues: list[MouthCue], *, levels: int = 4, kana: bool = False) -> list[MouthCue]:
    """Project cues to Japanese 口パク openness levels (4: closed/small/mid/open; 3: closed/half/open)."""
    if levels == 4:
        rb_map, valid, kana_map = RHUBARB_TO_OPENNESS4, OPENNESS4_TO_ID, OPENNESS4_KANA
    elif levels == 3:
        rb_map, valid, kana_map = RHUBARB_TO_OPENNESS3, OPENNESS3_TO_ID, OPENNESS3_KANA
    else:
        raise ValueError(f"Unsupported openness levels={levels}; expected 3 or 4")
    out: list[MouthCue] = []
    for c in cues:
        base = rb_map.get(c.value, c.value if c.value in valid else "closed")
        val = kana_map[base] if kana else base
        if out and out[-1].value == val and abs(out[-1].end - c.start) <= 0.005:
            out[-1] = MouthCue(start=out[-1].start, end=c.end, value=val)
        else:
            out.append(MouthCue(start=c.start, end=c.end, value=val))
    return out


def _decimate_linear_points(times: list[float], values: list[float], eps: float = 0.015) -> list[tuple[float, float]]:
    """Drop redundant collinear interior samples while preserving exact endpoints and extrema."""
    n = len(times)
    if n <= 2:
        return list(zip(times, values))
    out: list[tuple[float, float]] = [(times[0], values[0])]
    last_i = 0
    for i in range(1, n - 1):
        t0, v0 = times[last_i], values[last_i]
        t2, v2 = times[i + 1], values[i + 1]
        if t2 > t0:
            interp = v0 + (v2 - v0) * ((times[i] - t0) / (t2 - t0))
        else:
            interp = v0
        if abs(values[i] - interp) > eps or abs(values[i] - values[last_i]) > 0.25:
            out.append((times[i], values[i]))
            last_i = i
    out.append((times[-1], values[-1]))
    return out


def _pack_cubism_linear_segments(points: list[tuple[float, float]]) -> tuple[list[float], int, int]:
    """Pack [(t, v), ...] into Cubism motion3.json Segments array (segment id 0 = linear)."""
    if not points:
        return [0.0, 0.0], 0, 1
    segs: list[float] = [round(points[0][0], 4), round(points[0][1], 4)]
    for t, v in points[1:]:
        segs.extend([0, round(t, 4), round(v, 4)])
    n_segments = max(0, len(points) - 1)
    n_points = len(points)
    return segs, n_segments, n_points


def export_live2d_motion3_json(
    viseme15_probs: np.ndarray,
    mouth_curves: np.ndarray,
    *,
    cues: list[MouthCue] | None = None,
    frame_dt: float = 0.02,
    fps: float = 30.0,
    include_user_data: bool = True,
    include_vowel_params: bool = False,
) -> str:
    """Export official Live2D Cubism 3/4/5 .motion3.json (Live2D/CubismSpecs compliant)."""
    fps = _validate_fps(fps)
    v15 = np.asarray(viseme15_probs, dtype=np.float32)
    curves = np.asarray(mouth_curves, dtype=np.float32)
    n_frames = int(min(v15.shape[0], curves.shape[0]))
    duration = round(n_frames * frame_dt, 4) if n_frames > 0 else 0.0

    vowel_series: dict[str, list[float]] = {k: [] for k in ("ParamA", "ParamI", "ParamU", "ParamE", "ParamO")}
    vowel_v15_cols = (("ParamA", 10), ("ParamI", 12), ("ParamU", 14), ("ParamE", 11), ("ParamO", 13))

    if n_frames > 0:
        times = [round(t * frame_dt, 4) for t in range(n_frames)]
        open_y = [float(np.clip(curves[t, 0], 0.0, 1.0)) for t in range(n_frames)]
        form = [
            float(np.clip((float(v15[t, 11]) + float(v15[t, 12])) - float(np.clip(curves[t, 1], 0.0, 1.0)) * 0.9, -1.0, 1.0))
            for t in range(n_frames)
        ]
        if include_vowel_params:
            for t in range(n_frames):
                seal = float(np.clip(curves[t, 2], 0.0, 1.0))
                active = max(0.0, 1.0 - seal)
                for pname, col in vowel_v15_cols:
                    vowel_series[pname].append(float(np.clip(float(v15[t, col]) * active, 0.0, 1.0)))
        if duration > times[-1]:
            times.append(duration)
            open_y.append(open_y[-1])
            form.append(form[-1])
            if include_vowel_params:
                for pname, _ in vowel_v15_cols:
                    vowel_series[pname].append(vowel_series[pname][-1])
    else:
        times = [0.0, 0.02]
        open_y = [0.0, 0.0]
        form = [0.0, 0.0]
        duration = 0.02
        if include_vowel_params:
            for pname, _ in vowel_v15_cols:
                vowel_series[pname] = [0.0, 0.0]

    open_pts = _decimate_linear_points(times, open_y, eps=0.015)
    form_pts = _decimate_linear_points(times, form, eps=0.02)

    seg_lipsync, cnt_ls, pts_ls = _pack_cubism_linear_segments(open_pts)
    seg_open, cnt_op, pts_op = _pack_cubism_linear_segments(open_pts)
    seg_form, cnt_fm, pts_fm = _pack_cubism_linear_segments(form_pts)

    curve_entries = [
        {"Target": "Model", "Id": "LipSync", "Segments": seg_lipsync},
        {"Target": "Parameter", "Id": "ParamMouthOpenY", "Segments": seg_open},
        {"Target": "Parameter", "Id": "ParamMouthForm", "Segments": seg_form},
    ]
    total_segs = cnt_ls + cnt_op + cnt_fm
    total_pts = pts_ls + pts_op + pts_fm

    if include_vowel_params:
        for pname, _ in vowel_v15_cols:
            v_pts = _decimate_linear_points(times, vowel_series[pname], eps=0.015)
            v_seg, v_cnt, v_p = _pack_cubism_linear_segments(v_pts)
            curve_entries.append({"Target": "Parameter", "Id": pname, "Segments": v_seg})
            total_segs += v_cnt
            total_pts += v_p

    meta: dict[str, object] = {
        "Duration": round(duration, 4),
        "Fps": round(float(fps), 3),
        "Loop": False,
        "AreBeziersRestricted": True,
        "FadeInTime": 0.0,
        "FadeOutTime": 0.0,
        "CurveCount": len(curve_entries),
        "TotalSegmentCount": total_segs,
        "TotalPointCount": total_pts,
    }

    payload: dict[str, object] = {
        "Version": 3,
        "Meta": meta,
        "Curves": curve_entries,
    }

    if include_user_data and cues:
        user_data = [
            {"Time": round(float(c.start), 4), "Value": str(c.value)}
            for c in cues
        ]
        meta["UserDataCount"] = len(user_data)
        meta["TotalUserDataSize"] = sum(len(str(u["Value"]).encode("utf-8")) for u in user_data)
        payload["UserData"] = user_data

    return json.dumps(payload, indent=2) + "\n"


def export_psdtoolkit_lab(cues: list[MouthCue], *, use_pau: bool = True) -> str:
    """Export AviUtl / AviUtl2 PSDToolKit .lab (100 ns HTS timestamps + a/i/u/e/o/N vowels)."""
    anime_cues = cues_to_anime_vowels(cues, kana=False)
    lines: list[str] = []
    for c in anime_cues:
        t0 = max(0, int(round(float(c.start) * 10_000_000.0)))
        t1 = max(t0 + 1, int(round(float(c.end) * 10_000_000.0)))
        lbl = "pau" if (use_pau and c.value == "N") else c.value
        lines.append(f"{t0} {t1} {lbl}")
    return "\n".join(lines) + ("\n" if lines else "")


def _yaml_quote(value: str) -> str:
    """Serialize a scalar as a safe double-quoted YAML 1.1 string (prevents injection/syntax errors)."""
    return json.dumps(str(value))


def _validate_fps(fps: float) -> float:
    val = float(fps)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps}")
    return val


def export_rhubarb_json(
    cues: list[MouthCue],
    sound_file: str,
    duration: float,
) -> str:
    """Format cues as Rhubarb-compatible JSON."""
    payload = {
        "metadata": {
            "soundFile": str(sound_file),
            "duration": round(float(duration), 4),
        },
        "mouthCues": [
            {
                "start": round(float(c.start), 2),
                "end": round(float(c.end), 2),
                "value": c.value,
            }
            for c in cues
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def export_rhubarb_tsv(cues: list[MouthCue]) -> str:
    """Format cues as Rhubarb-compatible TSV (start timestamp tab shape)."""
    lines = [f"{c.start:.2f}\t{c.value}" for c in cues]
    return "\n".join(lines) + ("\n" if lines else "")


def export_rhubarb_xml(
    cues: list[MouthCue],
    sound_file: str,
    duration: float,
) -> str:
    """Format cues as Rhubarb-compatible XML."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<rhubarbResult>",
        "  <metadata>",
        f"    <soundFile>{escape(str(sound_file))}</soundFile>",
        f"    <duration>{float(duration):.4f}</duration>",
        "  </metadata>",
        "  <mouthCues>",
    ]
    for c in cues:
        lines.append(
            f'    <mouthCue start="{c.start:.2f}" end="{c.end:.2f}">{escape(c.value)}</mouthCue>'
        )
    lines.extend(["  </mouthCues>", "</rhubarbResult>"])
    return "\n".join(lines) + "\n"


def export_live2d_json(
    viseme15_probs: np.ndarray,
    rhubarb9_probs: np.ndarray,
    mouth_curves: np.ndarray,
    frame_dt: float = 0.02,
) -> str:
    """Format 50 Hz predictions as canonical Live2D / VTube Studio JSON matching lipsync-2d-web."""
    v15 = np.asarray(viseme15_probs, dtype=np.float32)
    curves = np.asarray(mouth_curves, dtype=np.float32)
    n_frames = int(v15.shape[0])
    fps = round(1.0 / frame_dt, 3)
    duration = round(n_frames * frame_dt, 2)

    jaw_open: list[float] = []
    lip_round: list[float] = []
    lip_close: list[float] = []
    param_mouth_open_y: list[float] = []
    param_mouth_form: list[float] = []
    visemes: dict[str, list[float]] = {name: [] for name in OCULUS_VISEMES}

    for t in range(n_frames):
        jaw = float(np.clip(curves[t, 0], 0.0, 1.0))
        rnd = float(np.clip(curves[t, 1], 0.0, 1.0))
        cls = float(np.clip(curves[t, 2], 0.0, 1.0))
        spread = float(v15[t, 11]) + float(v15[t, 12])
        form = float(np.clip(spread - rnd * 0.9, -1.0, 1.0))

        param_mouth_open_y.append(round(jaw, 4))
        param_mouth_form.append(round(form, 4))
        jaw_open.append(round(jaw, 4))
        lip_round.append(round(rnd, 4))
        lip_close.append(round(cls, 4))
        for i, name in enumerate(OCULUS_VISEMES):
            visemes[name].append(round(float(v15[t, i]), 4))

    payload = {
        "version": 1,
        "fps": fps,
        "duration": duration,
        "frameCount": n_frames,
        "parameters": {
            "ParamMouthOpenY": param_mouth_open_y,
            "ParamMouthForm": param_mouth_form,
            "jawOpen": jaw_open,
            "lipRound": lip_round,
            "lipClose": lip_close,
        },
        "visemes": visemes,
    }
    return json.dumps(payload, indent=2) + "\n"


def export_godot_tres(
    cues: list[MouthCue],
    mouth_curves: np.ndarray | None = None,
    frame_dt: float = 0.02,
    anim_name: str = "lipsync",
    node_path: str = "Mouth",
) -> str:
    """Format cues and optional curves as a Godot 4 Animation .tres resource."""
    duration = cues[-1].end if cues else 0.0
    if mouth_curves is not None and len(mouth_curves) > 0:
        duration = max(duration, len(mouth_curves) * frame_dt)

    cue_times = ", ".join(f"{c.start:.4f}" for c in cues)
    cue_trans = ", ".join("1" for _ in cues)
    cue_vals = ", ".join(json.dumps(str(c.value)) for c in cues)

    tracks = [
        f'[gd_resource type="Animation" format=3]',
        "",
        "[resource]",
        f"resource_name = {json.dumps(str(anim_name))}",
        f"length = {duration:.4f}",
        "step = 0.02",
        "tracks/0/type = \"value\"",
        "tracks/0/imported = false",
        "tracks/0/enabled = true",
        f'tracks/0/path = NodePath({json.dumps(f"{node_path}:rhubarb_viseme")})',
        "tracks/0/interp = 0",
        "tracks/0/loop_wrap = true",
        "tracks/0/keys = {",
        f'"times": PackedFloat32Array({cue_times}),',
        f'"transitions": PackedFloat32Array({cue_trans}),',
        '"update": 1,',
        f'"values": [{cue_vals}]',
        "}",
    ]

    if mouth_curves is not None and len(mouth_curves) > 0:
        curve_names = ("jaw_open", "lip_round", "lip_close")
        times = ", ".join(f"{i * frame_dt:.4f}" for i in range(len(mouth_curves)))
        trans = ", ".join("1" for _ in range(len(mouth_curves)))
        for idx, prop in enumerate(curve_names):
            t_idx = idx + 1
            vals = ", ".join(f"{float(mouth_curves[i, idx]):.4f}" for i in range(len(mouth_curves)))
            tracks.extend(
                [
                    f'tracks/{t_idx}/type = "value"',
                    f"tracks/{t_idx}/imported = false",
                    f"tracks/{t_idx}/enabled = true",
                    f'tracks/{t_idx}/path = NodePath({json.dumps(f"{node_path}:{prop}")})',
                    f"tracks/{t_idx}/interp = 1",
                    f"tracks/{t_idx}/loop_wrap = true",
                    f"tracks/{t_idx}/keys = {{",
                    f'"times": PackedFloat32Array({times}),',
                    f'"transitions": PackedFloat32Array({trans}),',
                    '"update": 0,',
                    f'"values": [{vals}]',
                    "}",
                ]
            )

    return "\n".join(tracks) + "\n"


def export_blender_py(
    cues: list[MouthCue],
    viseme15_probs: np.ndarray | None = None,
    mouth_curves: np.ndarray | None = None,
    frame_dt: float = 0.02,
    fps: float = 24.0,
    object_name: str = "CharacterHead",
) -> str:
    """Generate a self-contained Blender Python keyframe script."""
    fps = _validate_fps(fps)
    cue_data = [(round(c.start, 4), c.value) for c in cues]
    lines = [
        "import bpy",
        "",
        f"OBJ_NAME = {object_name!r}",
        f"FPS = {float(fps)}",
        f"FRAME_DT = {float(frame_dt)}",
        f"MOUTH_CUES = {cue_data!r}",
    ]
    if mouth_curves is not None:
        curves_list = [[round(float(x), 4) for x in row] for row in mouth_curves]
        lines.append(f"MOUTH_CURVES = {curves_list!r}")
    else:
        lines.append("MOUTH_CURVES = []")

    if viseme15_probs is not None:
        v15_names = list(OCULUS_VISEMES)
        v15_rows = [[round(float(x), 4) for x in row] for row in viseme15_probs]
        lines.append(f"VISEME15_NAMES = {v15_names!r}")
        lines.append(f"VISEME15_PROBS = {v15_rows!r}")
    else:
        lines.append("VISEME15_NAMES = []")
        lines.append("VISEME15_PROBS = []")

    lines.extend(
        [
            f"SHAPES = {list(RHUBARB_SHAPES)!r}",
            "SHAPE_TO_IDX = {s: i for i, s in enumerate(SHAPES)}",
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
            "if 'rhubarb_viseme' not in obj:",
            "    obj['rhubarb_viseme'] = 0",
            "shape_keys = obj.data.shape_keys.key_blocks if obj.data and getattr(obj.data, 'shape_keys', None) else None",
            "for t_sec, shape in MOUTH_CUES:",
            "    frame = round(t_sec * FPS) + 1",
            "    obj['rhubarb_viseme'] = SHAPE_TO_IDX.get(shape, 0)",
            "    obj.keyframe_insert(data_path='[\"rhubarb_viseme\"]', frame=frame)",
            "    if shape_keys is not None:",
            "        for kb in shape_keys:",
            "            if kb.name.startswith('viseme_'):",
            "                kb.value = 1.0 if kb.name == f'viseme_{shape}' else 0.0",
            "                kb.keyframe_insert(data_path='value', frame=frame)",
            "",
            "if obj.animation_data and obj.animation_data.action:",
            "    for fc in _iter_action_fcurves(obj.animation_data.action):",
            "        if fc.data_path == '[\"rhubarb_viseme\"]':",
            "            for kp in fc.keyframe_points:",
            "                kp.interpolation = 'CONSTANT'",
            "",
            "for idx, (jaw_open, lip_round, lip_close) in enumerate(MOUTH_CURVES):",
            "    frame = round(idx * FRAME_DT * FPS) + 1",
            "    obj['jaw_open'] = jaw_open",
            "    obj['lip_round'] = lip_round",
            "    obj['lip_close'] = lip_close",
            "    obj.keyframe_insert(data_path='[\"jaw_open\"]', frame=frame)",
            "    obj.keyframe_insert(data_path='[\"lip_round\"]', frame=frame)",
            "    obj.keyframe_insert(data_path='[\"lip_close\"]', frame=frame)",
            "",
            "if shape_keys is not None and VISEME15_NAMES:",
            "    for idx, weights in enumerate(VISEME15_PROBS):",
            "        frame = round(idx * FRAME_DT * FPS) + 1",
            "        for name, w in zip(VISEME15_NAMES, weights):",
            "            if name in shape_keys:",
            "                shape_keys[name].value = w",
            "                shape_keys[name].keyframe_insert(data_path='value', frame=frame)",
        ]
    )
    return "\n".join(lines) + "\n"


def export_moho_dat(
    cues: list[MouthCue],
    fps: float = 24.0,
    use_preston_blair: bool = False,
    mouth_set: str = "rhubarb",
) -> str:
    """Format cues as a Moho / OpenToonz / Tahoma2D switch-layer .dat file."""
    fps = _validate_fps(fps)
    if mouth_set == "anime":
        effective_cues = cues_to_anime_vowels(cues, kana=False)
    elif mouth_set == "openness4":
        effective_cues = cues_to_openness(cues, levels=4, kana=False)
    elif mouth_set == "openness3":
        effective_cues = cues_to_openness(cues, levels=3, kana=False)
    else:
        effective_cues = cues
    frame_map: dict[int, str] = {}
    for c in effective_cues:
        frame = max(1, int(round(float(c.start) * float(fps))) + 1)
        if mouth_set in ("anime", "openness4", "openness3"):
            label = c.value
        else:
            label = PRESTON_BLAIR_MAP.get(c.value, c.value) if use_preston_blair else c.value
        frame_map[frame] = label

    lines = ["MohoSwitch1"]
    last_label: str | None = None
    for frame in sorted(frame_map.keys()):
        label = frame_map[frame]
        if label == last_label:
            continue
        lines.append(f"{frame} {label}")
        last_label = label
    return "\n".join(lines) + "\n"


def export_after_effects_jsx(
    cues: list[MouthCue],
    fps: float = 24.0,
    layer_name: str = "Mouth",
    add_markers: bool = True,
    mouth_set: str = "rhubarb",
) -> str:
    """Generate a strictly ES3 Adobe After Effects ExtendScript (.jsx) applying HOLD Time Remap + markers."""
    fps = _validate_fps(fps)
    if mouth_set == "anime":
        active_cues = cues_to_anime_vowels(cues, kana=False)
        shape_to_idx = dict(ANIME6_TO_ID)
        usage_hint = "// Usage: Select your 6-frame anime mouth precomp layer (frames 0..5 = N,a,i,u,e,o)"
    elif mouth_set == "openness4":
        active_cues = cues_to_openness(cues, levels=4, kana=False)
        shape_to_idx = dict(OPENNESS4_TO_ID)
        usage_hint = "// Usage: Select your 4-frame kuchipaku mouth precomp layer (frames 0..3 = closed,small,mid,open)"
    elif mouth_set == "openness3":
        active_cues = cues_to_openness(cues, levels=3, kana=False)
        shape_to_idx = dict(OPENNESS3_TO_ID)
        usage_hint = "// Usage: Select your 3-frame kuchipaku mouth precomp layer (frames 0..2 = closed,half,open)"
    else:
        active_cues = cues
        shape_to_idx = {s: i for i, s in enumerate(RHUBARB_SHAPES)}
        usage_hint = "// Usage: Select your 9-frame mouth precomp layer (frames 0..8 = X,A,B,C,D,E,F,G,H)"
    cue_rows = [
        f"    [{round(float(c.start), 4)}, {round(float(c.end), 4)}, {shape_to_idx.get(c.value, 0)}, {json.dumps(c.value)}]"
        for c in active_cues
    ]
    cues_js = ",\n".join(cue_rows)
    lines = [
        "// LipSync 2D - Adobe After Effects ExtendScript (ES3)",
        usage_hint,
        "// then run File -> Scripts -> Run Script File...",
        "(function () {",
        f"  var TARGET_LAYER_NAME = {json.dumps(str(layer_name))};",
        f"  var SOURCE_FPS = {round(float(fps), 4)};",
        f"  var ADD_MARKERS = {'true' if add_markers else 'false'};",
        "  var CUES = [",
        cues_js,
        "  ];",
        "",
        "  var comp = app.project ? app.project.activeItem : null;",
        "  if (!comp || !(comp instanceof CompItem)) {",
        '    alert("LipSync 2D: Open a composition before running this script.");',
        "    return;",
        "  }",
        "  var layer = comp.selectedLayers.length > 0 ? comp.selectedLayers[0] : comp.layer(TARGET_LAYER_NAME);",
        "  if (!layer) {",
        '    alert("LipSync 2D: Select a mouth layer or name a layer \\"" + TARGET_LAYER_NAME + "\\".");',
        "    return;",
        "  }",
        "",
        '  app.beginUndoGroup("LipSync 2D Keyframes");',
        "  try {",
        "    var startOffset = layer.startTime || 0;",
        "    var rate = (layer.source && layer.source.frameRate > 0) ? layer.source.frameRate : (comp.frameRate > 0 ? comp.frameRate : SOURCE_FPS);",
        "    if (layer.canSetTimeRemapEnabled) {",
        "      layer.timeRemapEnabled = true;",
        '      var tr = layer.property("ADBE Time Remapping");',
        "      if (tr) {",
        "        while (tr.numKeys > 0) {",
        "          tr.removeKey(tr.numKeys);",
        "        }",
        "        for (var i = 0; i < CUES.length; i++) {",
        "          var t = startOffset + CUES[i][0];",
        "          var frameSec = CUES[i][2] / rate;",
        "          var kIdx = tr.addKey(t);",
        "          tr.setValueAtKey(kIdx, frameSec);",
        "          tr.setInterpolationTypeAtKey(kIdx, KeyframeInterpolationType.HOLD, KeyframeInterpolationType.HOLD);",
        "        }",
        "      }",
        "    }",
        "    if (ADD_MARKERS) {",
        '      var markerProp = layer.property("ADBE Marker");',
        "      if (markerProp) {",
        "        for (var m = 0; m < CUES.length; m++) {",
        "          var mv = new MarkerValue(CUES[m][3]);",
        "          mv.duration = Math.max(0, CUES[m][1] - CUES[m][0]);",
        "          markerProp.setValueAtTime(startOffset + CUES[m][0], mv);",
        "        }",
        "      }",
        "    }",
        "  } finally {",
        "    app.endUndoGroup();",
        "  }",
        "})();",
    ]
    return "\n".join(lines) + "\n"


def export_spine_json(
    cues: list[MouthCue],
    animation_name: str = "lipsync",
    slot_name: str = "mouth",
    attachment_prefix: str = "mouth_",
    spine_version: str = "4.2.00",
) -> str:
    """Export cues as a Spine 2D 4.x JSON skeleton + slot attachment timeline."""
    attachments_skin = {
        f"{attachment_prefix}{shape}": {"width": 256, "height": 256}
        for shape in RHUBARB_SHAPES
    }
    timeline = [
        {"time": round(float(c.start), 4), "name": f"{attachment_prefix}{c.value}"}
        for c in cues
    ]
    payload = {
        "skeleton": {
            "hash": "lipsync-2d",
            "spine": spine_version,
            "width": 256,
            "height": 256,
            "images": "./mouths/",
        },
        "bones": [
            {"name": "root"},
            {"name": slot_name, "parent": "root"},
        ],
        "slots": [
            {
                "name": slot_name,
                "bone": slot_name,
                "attachment": f"{attachment_prefix}X",
            }
        ],
        "skins": [
            {
                "name": "default",
                "attachments": {
                    slot_name: attachments_skin,
                },
            }
        ],
        "animations": {
            animation_name: {
                "slots": {
                    slot_name: {
                        "attachment": timeline,
                    }
                }
            }
        },
    }
    return json.dumps(payload, indent=2) + "\n"


def _unity_float_curve_yaml(
    attribute: str,
    path: str,
    keys: list[tuple[float, float]],
    stepped: bool = False,
) -> list[str]:
    slope = "Infinity" if stepped else "0"
    tmode = 103 if stepped else 0
    lines = [
        "  - serializedVersion: 2",
        "    curve:",
        "      serializedVersion: 2",
        "      m_Curve:",
    ]
    for t_sec, val in keys:
        lines.extend(
            [
                "      - serializedVersion: 3",
                f"        time: {round(float(t_sec), 4)}",
                f"        value: {round(float(val), 4)}",
                f"        inSlope: {slope}",
                f"        outSlope: {slope}",
                f"        tangentMode: {tmode}",
                "        weightedMode: 0",
                "        inWeight: 0",
                "        outWeight: 0",
            ]
        )
    lines.extend(
        [
            "      m_PreInfinity: 2",
            "      m_PostInfinity: 2",
            "      m_RotationOrder: 4",
            f"    attribute: {_yaml_quote(attribute)}",
            f"    path: {_yaml_quote(path)}",
            "    classID: 114",
            "    script: {fileID: 0}",
            "    flags: 0",
        ]
    )
    return lines


def export_unity_anim(
    cues: list[MouthCue],
    mouth_curves: np.ndarray | None = None,
    frame_dt: float = 0.02,
    fps: float = 50.0,
    clip_name: str = "lipsync",
    object_path: str = "Mouth",
) -> str:
    """Export cues and optional continuous mouth curves as a Unity AnimationClip (.anim) YAML asset."""
    fps = _validate_fps(fps)
    shape_to_idx = {s: i for i, s in enumerate(RHUBARB_SHAPES)}
    duration = cues[-1].end if cues else 0.0
    if mouth_curves is not None and len(mouth_curves) > 0:
        duration = max(duration, len(mouth_curves) * frame_dt)

    viseme_keys = [(float(c.start), float(shape_to_idx.get(c.value, 0))) for c in cues]
    if cues and duration > cues[-1].start:
        viseme_keys.append((float(duration), float(shape_to_idx.get(cues[-1].value, 0))))
    if not viseme_keys:
        viseme_keys = [(0.0, 0.0)]

    lines = [
        "%YAML 1.1",
        "%TAG !u! tag:unity3d.com,2011:",
        "--- !u!74 &7400000",
        "AnimationClip:",
        "  m_ObjectHideFlags: 0",
        "  m_CorrespondingSourceObject: {fileID: 0}",
        "  m_PrefabInstance: {fileID: 0}",
        "  m_PrefabAsset: {fileID: 0}",
        f"  m_Name: {_yaml_quote(clip_name)}",
        "  serializedVersion: 7",
        "  m_Legacy: 0",
        "  m_Compressed: 0",
        "  m_UseHighQualityCurve: 1",
        "  m_RotationCurves: []",
        "  m_CompressedRotationCurves: []",
        "  m_EulerCurves: []",
        "  m_PositionCurves: []",
        "  m_ScaleCurves: []",
        "  m_FloatCurves:",
    ]
    lines.extend(_unity_float_curve_yaml("rhubarbViseme", object_path, viseme_keys, stepped=True))

    if mouth_curves is not None and len(mouth_curves) > 0:
        arr = np.asarray(mouth_curves, dtype=np.float32)
        for col, attr in enumerate(("jawOpen", "lipRound", "lipClose")):
            keys = [(i * frame_dt, float(np.clip(arr[i, col], 0.0, 1.0))) for i in range(arr.shape[0])]
            lines.extend(_unity_float_curve_yaml(attr, object_path, keys, stepped=False))

    lines.extend(
        [
            "  m_PPtrCurves: []",
            f"  m_SampleRate: {round(float(fps), 4)}",
            "  m_WrapMode: 0",
            "  m_Bounds:",
            "    m_Center: {x: 0, y: 0, z: 0}",
            "    m_Extent: {x: 0, y: 0, z: 0}",
            "  m_ClipBindingConstant:",
            "    genericBindings: []",
            "    pptrCurveMapping: []",
            "  m_AnimationClipSettings:",
            "    serializedVersion: 2",
            "    m_AdditiveReferencePoseClip: {fileID: 0}",
            "    m_AdditiveReferencePoseTime: 0",
            "    m_StartTime: 0",
            f"    m_StopTime: {round(float(duration), 4)}",
            "    m_OrientationOffsetY: 0",
            "    m_Level: 0",
            "    m_CycleOffset: 0",
            "    m_HasAdditiveReferencePose: 0",
            "    m_LoopTime: 0",
            "    m_LoopBlend: 0",
            "    m_LoopBlendOrientation: 0",
            "    m_LoopBlendPositionY: 0",
            "    m_LoopBlendPositionXZ: 0",
            "    m_KeepOriginalOrientation: 0",
            "    m_KeepOriginalPositionY: 1",
            "    m_KeepOriginalPositionXZ: 0",
            "    m_HeightFromFeet: 0",
            "    m_Mirror: 0",
            "  m_EditorCurves: []",
            "  m_EulerEditorCurves: []",
            "  m_HasGenericRootTransform: 0",
            "  m_HasMotionFloatCurves: 0",
            "  m_Events: []",
        ]
    )
    return "\n".join(lines) + "\n"
