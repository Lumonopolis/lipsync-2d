import {
  ANIME_VOWELS,
  ANIME_VOWEL_KANA,
  OCULUS_VISEMES,
  OPENNESS3_KANA,
  OPENNESS3_LEVELS,
  OPENNESS4_KANA,
  OPENNESS4_LEVELS,
  RHUBARB_SHAPES,
  RHUBARB_TO_ANIME_VOWEL,
  RHUBARB_TO_OPENNESS3,
  RHUBARB_TO_OPENNESS4,
  type AnimeVowel,
  type FramePrediction,
  type LipSyncCue,
  type MouthSetMode,
  type Openness3Level,
  type Openness4Level,
  type RhubarbJsonOutput,
  type RhubarbShape,
} from "./constants.js";

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

export const PRESTON_BLAIR_MAP: Record<RhubarbShape, string> = {
  X: "rest",
  A: "MBP",
  B: "etc",
  C: "E",
  D: "AI",
  E: "O",
  F: "U",
  G: "FV",
  H: "L",
};

function escapeXml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function clamp11(v: number): number {
  return Math.min(1, Math.max(-1, v));
}

/**
 * Export cues in 100% Rhubarb Lip Sync compatible JSON schema.
 */
export function toRhubarbJson(
  cues: readonly LipSyncCue<string>[],
  duration: number,
  soundFile: string,
): string {
  const payload: RhubarbJsonOutput = {
    metadata: {
      soundFile,
      duration: round2(duration),
    },
    mouthCues: cues.map((cue) => ({
      start: round2(cue.start),
      end: round2(cue.end),
      value: cue.value,
    })),
  };
  return JSON.stringify(payload, null, 2);
}

/**
 * Export cues in official Rhubarb Lip Sync TSV format (start<TAB>value).
 */
export function toRhubarbTsv(cues: readonly LipSyncCue<string>[]): string {
  if (cues.length === 0) return "";
  return cues.map((cue) => `${cue.start.toFixed(2)}\t${cue.value}`).join("\n") + "\n";
}

/**
 * Export cues in Rhubarb Lip Sync XML format.
 */
export function toRhubarbXml(
  cues: readonly LipSyncCue<string>[],
  duration: number,
  soundFile: string,
): string {
  const lines: string[] = [
    '<?xml version="1.0" encoding="utf-8"?>',
    "<rhubarbResult>",
    "  <metadata>",
    `    <soundFile>${escapeXml(soundFile)}</soundFile>`,
    `    <duration>${duration.toFixed(2)}</duration>`,
    "  </metadata>",
    "  <mouthCues>",
  ];

  for (const cue of cues) {
    lines.push(
      `    <mouthCue start="${cue.start.toFixed(2)}" end="${cue.end.toFixed(2)}">${escapeXml(cue.value)}</mouthCue>`,
    );
  }

  lines.push("  </mouthCues>", "</rhubarbResult>");
  return lines.join("\n") + "\n";
}

export interface Live2DJsonOutput {
  version: number;
  fps: number;
  duration: number;
  frameCount: number;
  parameters: {
    ParamMouthOpenY: number[];
    ParamMouthForm: number[];
    jawOpen: number[];
    lipRound: number[];
    lipClose: number[];
  };
  visemes: Record<string, number[]>;
}

/**
 * Export 50 Hz frame predictions (resampled to target fps) for Live2D Cubism parameters.
 */
export function toLive2DJson(frames: readonly FramePrediction[], fps = 50): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }

  const duration =
    frames.length === 0
      ? 0
      : Math.max(
          (frames[frames.length - 1]?.time ?? 0) + 0.02,
          frames.length * 0.02,
        );
  const outCount = frames.length === 0 ? 0 : Math.max(1, Math.round(duration * fps));

  const paramMouthOpenY: number[] = [];
  const paramMouthForm: number[] = [];
  const jawOpen: number[] = [];
  const lipRound: number[] = [];
  const lipClose: number[] = [];
  const visemes: Record<string, number[]> = {};
  for (const v of OCULUS_VISEMES) {
    visemes[v] = [];
  }

  for (let i = 0; i < outCount; i++) {
    const t = i / fps;
    const srcIdx = Math.min(frames.length - 1, Math.max(0, Math.round(t * 50)));
    const f = frames[srcIdx]!;

    const jaw = clamp01(f.mouthCurves.jawOpen);
    const round = clamp01(f.mouthCurves.lipRound);
    const close = clamp01(f.mouthCurves.lipClose);
    const spread = (f.viseme15Probs[11] ?? 0) + (f.viseme15Probs[12] ?? 0);
    const form = clamp11(spread - round * 0.9);

    paramMouthOpenY.push(Math.round(jaw * 10000) / 10000);
    paramMouthForm.push(Math.round(form * 10000) / 10000);
    jawOpen.push(Math.round(jaw * 10000) / 10000);
    lipRound.push(Math.round(round * 10000) / 10000);
    lipClose.push(Math.round(close * 10000) / 10000);

    for (let vIdx = 0; vIdx < OCULUS_VISEMES.length; vIdx++) {
      const name = OCULUS_VISEMES[vIdx]!;
      visemes[name]!.push(Math.round((f.viseme15Probs[vIdx] ?? 0) * 10000) / 10000);
    }
  }

  const payload: Live2DJsonOutput = {
    version: 1,
    fps,
    duration: round2(duration),
    frameCount: outCount,
    parameters: {
      ParamMouthOpenY: paramMouthOpenY,
      ParamMouthForm: paramMouthForm,
      jawOpen,
      lipRound,
      lipClose,
    },
    visemes,
  };

  return JSON.stringify(payload, null, 2);
}

/**
 * Export cues as a valid Godot 4 Animation `.tres` resource.
 */
export function toGodotTres(
  cues: readonly LipSyncCue<RhubarbShape>[],
  duration: number,
  nodePath = "MouthSprite:animation",
): string {
  const safeDuration = Math.max(0.02, round2(duration));
  const times = cues.map((c) => round2(c.start).toString());
  const transitions = cues.map(() => "1");
  const values = cues.map((c) => JSON.stringify(c.value));

  return [
    '[gd_resource type="Animation" format=3]',
    "",
    "[resource]",
    'resource_name = "lipsync"',
    `length = ${safeDuration.toFixed(2)}`,
    "loop_mode = 0",
    "step = 0.02",
    'tracks/0/type = "value"',
    "tracks/0/imported = false",
    "tracks/0/enabled = true",
    `tracks/0/path = NodePath(${JSON.stringify(nodePath)})`,
    "tracks/0/interp = 0",
    "tracks/0/loop_wrap = true",
    "tracks/0/keys = {",
    `"times": PackedFloat32Array(${times.join(", ")}),`,
    `"transitions": PackedFloat32Array(${transitions.join(", ")}),`,
    '"update": 1,',
    `"values": [${values.join(", ")}]`,
    "}",
    "",
  ].join("\n");
}

/**
 * Export cues as a runnable Blender Python keyframe script.
 */
export function toBlenderPython(
  cues: readonly LipSyncCue<RhubarbShape>[],
  fps = 24,
  objectName = "MouthRig",
  propertyName = "mouth_shape",
): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }
  const keyframes = cues.map((c) => {
    const frame = Math.round(c.start * fps) + 1;
    const shapeIdx = RHUBARB_SHAPES.indexOf(c.value);
    return `    (${frame}, ${shapeIdx >= 0 ? shapeIdx : 0}, ${JSON.stringify(c.value)}),`;
  });

  return [
    "import bpy",
    "import json",
    "",
    `FPS = ${Math.round(fps)}`,
    `OBJECT_NAME = ${JSON.stringify(objectName)}`,
    `PROP_NAME = ${JSON.stringify(propertyName)}`,
    `SHAPES = ${JSON.stringify([...RHUBARB_SHAPES])}`,
    "CUES = [",
    ...keyframes,
    "]",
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
    "def apply_lipsync():",
    "    scene = bpy.context.scene",
    "    scene.render.fps = FPS",
    "    obj = bpy.data.objects.get(OBJECT_NAME)",
    "    if obj is None:",
    '        raise LookupError(f"Blender object {OBJECT_NAME!r} not found")',
    "    if PROP_NAME not in obj:",
    "        obj[PROP_NAME] = 0",
    '    data_path = f"[{json.dumps(PROP_NAME)}]"',
    "    for frame, shape_idx, _label in CUES:",
    "        obj[PROP_NAME] = shape_idx",
    "        obj.keyframe_insert(data_path=data_path, frame=frame)",
    "    if obj.animation_data and obj.animation_data.action:",
    "        for fcurve in _iter_action_fcurves(obj.animation_data.action):",
    "            if fcurve.data_path == data_path:",
    "                for kp in fcurve.keyframe_points:",
    "                    kp.interpolation = 'CONSTANT'",
    "",
    'if __name__ == "__main__":',
    "    apply_lipsync()",
    "",
  ].join("\n");
}

export function cuesToAnimeVowels(
  cues: readonly LipSyncCue<RhubarbShape>[],
  kana = false,
): LipSyncCue<string>[] {
  const out: LipSyncCue<string>[] = [];
  for (const c of cues) {
    const base: AnimeVowel = RHUBARB_TO_ANIME_VOWEL[c.value] ?? "N";
    const value = kana ? ANIME_VOWEL_KANA[base] : base;
    const prev = out[out.length - 1];
    if (prev && prev.value === value && Math.abs(prev.end - c.start) <= 0.005) {
      prev.end = c.end;
      prev.confidence = Math.min(prev.confidence, c.confidence);
    } else {
      out.push({ start: c.start, end: c.end, value, confidence: c.confidence });
    }
  }
  return out;
}

export function cuesToOpenness(
  cues: readonly LipSyncCue<string>[],
  levels: 3 | 4 = 4,
  kana = false,
): LipSyncCue<string>[] {
  const out: LipSyncCue<string>[] = [];
  for (const c of cues) {
    let value: string;
    if (levels === 4) {
      const base: Openness4Level =
        (RHUBARB_TO_OPENNESS4 as Record<string, Openness4Level>)[c.value] ??
        ((OPENNESS4_LEVELS as readonly string[]).includes(c.value) ? (c.value as Openness4Level) : "closed");
      value = kana ? OPENNESS4_KANA[base] : base;
    } else {
      const base: Openness3Level =
        (RHUBARB_TO_OPENNESS3 as Record<string, Openness3Level>)[c.value] ??
        ((OPENNESS3_LEVELS as readonly string[]).includes(c.value) ? (c.value as Openness3Level) : "closed");
      value = kana ? OPENNESS3_KANA[base] : base;
    }
    const prev = out[out.length - 1];
    if (prev && prev.value === value && Math.abs(prev.end - c.start) <= 0.005) {
      prev.end = c.end;
      prev.confidence = Math.min(prev.confidence, c.confidence);
    } else {
      out.push({ start: c.start, end: c.end, value, confidence: c.confidence });
    }
  }
  return out;
}

function decimateLinearPoints(
  times: readonly number[],
  values: readonly number[],
  eps = 0.015,
): Array<readonly [number, number]> {
  const n = times.length;
  if (n <= 2) return times.map((t, i) => [t, values[i]!] as const);
  const out: Array<readonly [number, number]> = [[times[0]!, values[0]!]];
  let lastI = 0;
  for (let i = 1; i < n - 1; i++) {
    const t0 = times[lastI]!;
    const v0 = values[lastI]!;
    const t2 = times[i + 1]!;
    const v2 = values[i + 1]!;
    const interp = t2 > t0 ? v0 + (v2 - v0) * ((times[i]! - t0) / (t2 - t0)) : v0;
    if (Math.abs(values[i]! - interp) > eps || Math.abs(values[i]! - v0) > 0.25) {
      out.push([times[i]!, values[i]!]);
      lastI = i;
    }
  }
  out.push([times[n - 1]!, values[n - 1]!]);
  return out;
}

function packCubismLinearSegments(points: ReadonlyArray<readonly [number, number]>): {
  segments: number[];
  segmentCount: number;
  pointCount: number;
} {
  if (points.length === 0) return { segments: [0, 0], segmentCount: 0, pointCount: 1 };
  const segments: number[] = [round4(points[0]![0]), round4(points[0]![1])];
  for (let i = 1; i < points.length; i++) {
    segments.push(0, round4(points[i]![0]), round4(points[i]![1]));
  }
  return {
    segments,
    segmentCount: Math.max(0, points.length - 1),
    pointCount: points.length,
  };
}

/**
 * Export official Live2D Cubism 3/4/5 `.motion3.json` (Live2D/CubismSpecs compliant).
 */
export function toLive2DMotion3Json(
  frames: readonly FramePrediction[],
  cues: readonly LipSyncCue<RhubarbShape>[] = [],
  fps = 30,
  includeUserData = true,
  includeVowelParams = false,
): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }
  const nFrames = frames.length;
  let duration = nFrames > 0 ? round4(nFrames * 0.02) : 0.02;
  let times: number[];
  let openY: number[];
  let form: number[];
  const vowelDefs: ReadonlyArray<readonly [string, number]> = [
    ["ParamA", 10],
    ["ParamI", 12],
    ["ParamU", 14],
    ["ParamE", 11],
    ["ParamO", 13],
  ];
  const vowelSeries: Record<string, number[]> = {
    ParamA: [],
    ParamI: [],
    ParamU: [],
    ParamE: [],
    ParamO: [],
  };

  if (nFrames > 0) {
    times = frames.map((_, i) => round4(i * 0.02));
    openY = frames.map((f) => clamp01(f.mouthCurves.jawOpen));
    form = frames.map((f) => {
      const spread = (f.viseme15Probs[11] ?? 0) + (f.viseme15Probs[12] ?? 0);
      return clamp11(spread - clamp01(f.mouthCurves.lipRound) * 0.9);
    });
    if (includeVowelParams) {
      for (const f of frames) {
        const active = Math.max(0, 1 - clamp01(f.mouthCurves.lipClose));
        for (const [pname, col] of vowelDefs) {
          vowelSeries[pname]!.push(clamp01((f.viseme15Probs[col] ?? 0) * active));
        }
      }
    }
    if (duration > times[times.length - 1]!) {
      times.push(duration);
      openY.push(openY[openY.length - 1]!);
      form.push(form[form.length - 1]!);
      if (includeVowelParams) {
        for (const [pname] of vowelDefs) {
          const arr = vowelSeries[pname]!;
          arr.push(arr[arr.length - 1]!);
        }
      }
    }
  } else {
    times = [0, 0.02];
    openY = [0, 0];
    form = [0, 0];
    if (includeVowelParams) {
      for (const [pname] of vowelDefs) {
        vowelSeries[pname] = [0, 0];
      }
    }
  }

  const openPts = decimateLinearPoints(times, openY, 0.015);
  const formPts = decimateLinearPoints(times, form, 0.02);
  const ls = packCubismLinearSegments(openPts);
  const op = packCubismLinearSegments(openPts);
  const fm = packCubismLinearSegments(formPts);

  const curves = [
    { Target: "Model", Id: "LipSync", Segments: ls.segments },
    { Target: "Parameter", Id: "ParamMouthOpenY", Segments: op.segments },
    { Target: "Parameter", Id: "ParamMouthForm", Segments: fm.segments },
  ];
  let totalSegs = ls.segmentCount + op.segmentCount + fm.segmentCount;
  let totalPts = ls.pointCount + op.pointCount + fm.pointCount;

  if (includeVowelParams) {
    for (const [pname] of vowelDefs) {
      const vPts = decimateLinearPoints(times, vowelSeries[pname]!, 0.015);
      const vp = packCubismLinearSegments(vPts);
      curves.push({ Target: "Parameter", Id: pname, Segments: vp.segments });
      totalSegs += vp.segmentCount;
      totalPts += vp.pointCount;
    }
  }

  const meta: Record<string, unknown> = {
    Duration: round4(duration),
    Fps: Math.round(fps * 1000) / 1000,
    Loop: false,
    AreBeziersRestricted: true,
    FadeInTime: 0.0,
    FadeOutTime: 0.0,
    CurveCount: curves.length,
    TotalSegmentCount: totalSegs,
    TotalPointCount: totalPts,
  };

  const payload: Record<string, unknown> = {
    Version: 3,
    Meta: meta,
    Curves: curves,
  };

  if (includeUserData && cues.length > 0) {
    const encoder = new TextEncoder();
    const userData = cues.map((c) => ({ Time: round4(c.start), Value: String(c.value) }));
    meta.UserDataCount = userData.length;
    meta.TotalUserDataSize = userData.reduce((acc, u) => acc + encoder.encode(u.Value).length, 0);
    payload.UserData = userData;
  }

  return JSON.stringify(payload, null, 2) + "\n";
}

/**
 * Export AviUtl / AviUtl2 PSDToolKit `.lab` (100 ns HTS timestamps + a/i/u/e/o/pau vowels).
 */
export function toPsdToolkitLab(cues: readonly LipSyncCue<RhubarbShape>[], usePau = true): string {
  const animeCues = cuesToAnimeVowels(cues, false);
  const lines = animeCues.map((c) => {
    const t0 = Math.max(0, Math.round(c.start * 10_000_000));
    const t1 = Math.max(t0 + 1, Math.round(c.end * 10_000_000));
    const lbl = usePau && c.value === "N" ? "pau" : c.value;
    return `${t0} ${t1} ${lbl}`;
  });
  return lines.length > 0 ? lines.join("\n") + "\n" : "";
}

/**
 * Export cues as a Moho / OpenToonz / Tahoma2D switch-layer `.dat` file (`MohoSwitch1`).
 */
export function toMohoDat(
  cues: readonly LipSyncCue<RhubarbShape>[],
  fps = 24,
  usePrestonBlair = false,
  mouthSet: MouthSetMode = "rhubarb",
): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }
  const activeCues: readonly LipSyncCue<string>[] =
    mouthSet === "anime"
      ? cuesToAnimeVowels(cues, false)
      : mouthSet === "openness4"
        ? cuesToOpenness(cues, 4, false)
        : mouthSet === "openness3"
          ? cuesToOpenness(cues, 3, false)
          : cues;
  const frameMap = new Map<number, string>();
  for (const c of activeCues) {
    const frame = Math.max(1, Math.round(c.start * fps) + 1);
    const label =
      mouthSet === "rhubarb"
        ? usePrestonBlair
          ? PRESTON_BLAIR_MAP[c.value as RhubarbShape]
          : c.value
        : c.value;
    frameMap.set(frame, label);
  }
  const sortedFrames = Array.from(frameMap.keys()).sort((a, b) => a - b);
  const lines = ["MohoSwitch1"];
  let lastLabel: string | null = null;
  for (const frame of sortedFrames) {
    const label = frameMap.get(frame)!;
    if (label === lastLabel) continue;
    lines.push(`${frame} ${label}`);
    lastLabel = label;
  }
  return lines.join("\n") + "\n";
}

function es3String(value: string): string {
  return JSON.stringify(value).replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
}

/**
 * Export cues as a strictly ES3 Adobe After Effects ExtendScript (`.jsx`) script
 * applying HOLD Time Remapping keyframes + layer markers.
 */
export function toAfterEffectsJsx(
  cues: readonly LipSyncCue<RhubarbShape>[],
  fps = 24,
  layerName = "Mouth",
  addMarkers = true,
  mouthSet: MouthSetMode = "rhubarb",
): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }
  const activeCues: readonly LipSyncCue<string>[] =
    mouthSet === "anime"
      ? cuesToAnimeVowels(cues, false)
      : mouthSet === "openness4"
        ? cuesToOpenness(cues, 4, false)
        : mouthSet === "openness3"
          ? cuesToOpenness(cues, 3, false)
          : cues;
  const usageHint =
    mouthSet === "anime"
      ? "// Usage: Select your 6-frame anime mouth precomp layer (frames 0..5 = N,a,i,u,e,o)"
      : mouthSet === "openness4"
        ? "// Usage: Select your 4-frame kuchipaku mouth precomp layer (frames 0..3 = closed,small,mid,open)"
        : mouthSet === "openness3"
          ? "// Usage: Select your 3-frame kuchipaku mouth precomp layer (frames 0..2 = closed,half,open)"
          : "// Usage: Select your 9-frame mouth precomp layer (frames 0..8 = X,A,B,C,D,E,F,G,H)";
  const cueRows = activeCues.map((c) => {
    const idx =
      mouthSet === "anime"
        ? Math.max(0, (ANIME_VOWELS as readonly string[]).indexOf(c.value))
        : mouthSet === "openness4"
          ? Math.max(0, (OPENNESS4_LEVELS as readonly string[]).indexOf(c.value))
          : mouthSet === "openness3"
            ? Math.max(0, (OPENNESS3_LEVELS as readonly string[]).indexOf(c.value))
            : Math.max(0, RHUBARB_SHAPES.indexOf(c.value as RhubarbShape));
    return `    [${round4(c.start)}, ${round4(c.end)}, ${idx}, ${es3String(c.value)}]`;
  });
  return [
    "// LipSync 2D - Adobe After Effects ExtendScript (ES3)",
    usageHint,
    "// then run File -> Scripts -> Run Script File...",
    "(function () {",
    `  var TARGET_LAYER_NAME = ${es3String(layerName)};`,
    `  var SOURCE_FPS = ${round4(fps)};`,
    `  var ADD_MARKERS = ${addMarkers ? "true" : "false"};`,
    "  var CUES = [",
    cueRows.join(",\n"),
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
    "",
  ].join("\n");
}

/**
 * Export cues as a Spine 2D 4.x JSON skeleton + slot attachment timeline.
 */
export function toSpineJson(
  cues: readonly LipSyncCue<RhubarbShape>[],
  animationName = "lipsync",
  slotName = "mouth",
  attachmentPrefix = "mouth_",
  spineVersion = "4.2.00",
): string {
  const attachmentsSkin: Record<string, { width: number; height: number }> = {};
  for (const shape of RHUBARB_SHAPES) {
    attachmentsSkin[`${attachmentPrefix}${shape}`] = { width: 256, height: 256 };
  }
  const timeline = cues.map((c) => ({
    time: round4(c.start),
    name: `${attachmentPrefix}${c.value}`,
  }));
  const payload = {
    skeleton: {
      hash: "lipsync-2d",
      spine: spineVersion,
      width: 256,
      height: 256,
      images: "./mouths/",
    },
    bones: [
      { name: "root" },
      { name: slotName, parent: "root" },
    ],
    slots: [
      {
        name: slotName,
        bone: slotName,
        attachment: `${attachmentPrefix}X`,
      },
    ],
    skins: [
      {
        name: "default",
        attachments: {
          [slotName]: attachmentsSkin,
        },
      },
    ],
    animations: {
      [animationName]: {
        slots: {
          [slotName]: {
            attachment: timeline,
          },
        },
      },
    },
  };
  return JSON.stringify(payload, null, 2) + "\n";
}

function unityFloatCurveYaml(
  attribute: string,
  path: string,
  keys: ReadonlyArray<readonly [number, number]>,
  stepped: boolean,
): string[] {
  const slope = stepped ? "Infinity" : "0";
  const tmode = stepped ? 103 : 0;
  const lines = [
    "  - serializedVersion: 2",
    "    curve:",
    "      serializedVersion: 2",
    "      m_Curve:",
  ];
  for (const [tSec, val] of keys) {
    lines.push(
      "      - serializedVersion: 3",
      `        time: ${round4(tSec)}`,
      `        value: ${round4(val)}`,
      `        inSlope: ${slope}`,
      `        outSlope: ${slope}`,
      `        tangentMode: ${tmode}`,
      "        weightedMode: 0",
      "        inWeight: 0",
      "        outWeight: 0",
    );
  }
  lines.push(
    "      m_PreInfinity: 2",
    "      m_PostInfinity: 2",
    "      m_RotationOrder: 4",
    `    attribute: ${JSON.stringify(attribute)}`,
    `    path: ${JSON.stringify(path)}`,
    "    classID: 114",
    "    script: {fileID: 0}",
    "    flags: 0",
  );
  return lines;
}

/**
 * Export cues and optional continuous mouth curves as a Unity AnimationClip (`.anim`) YAML asset.
 */
export function toUnityAnim(
  cues: readonly LipSyncCue<RhubarbShape>[],
  frames: readonly FramePrediction[] = [],
  fps = 50,
  clipName = "lipsync",
  objectPath = "Mouth",
): string {
  if (fps <= 0 || !Number.isFinite(fps)) {
    throw new RangeError(`Invalid fps: ${fps}`);
  }
  let duration = cues.length > 0 ? cues[cues.length - 1]!.end : 0;
  if (frames.length > 0) {
    duration = Math.max(duration, frames.length * 0.02);
  }
  const visemeKeys: Array<[number, number]> = cues.map((c) => [
    c.start,
    Math.max(0, RHUBARB_SHAPES.indexOf(c.value)),
  ]);
  if (cues.length > 0 && duration > cues[cues.length - 1]!.start) {
    visemeKeys.push([duration, Math.max(0, RHUBARB_SHAPES.indexOf(cues[cues.length - 1]!.value))]);
  }
  if (visemeKeys.length === 0) {
    visemeKeys.push([0, 0]);
  }

  const lines: string[] = [
    "%YAML 1.1",
    "%TAG !u! tag:unity3d.com,2011:",
    "--- !u!74 &7400000",
    "AnimationClip:",
    "  m_ObjectHideFlags: 0",
    "  m_CorrespondingSourceObject: {fileID: 0}",
    "  m_PrefabInstance: {fileID: 0}",
    "  m_PrefabAsset: {fileID: 0}",
    `  m_Name: ${JSON.stringify(clipName)}`,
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
    ...unityFloatCurveYaml("rhubarbViseme", objectPath, visemeKeys, true),
  ];

  if (frames.length > 0) {
    const jawKeys = frames.map((f, i) => [i * 0.02, clamp01(f.mouthCurves.jawOpen)] as const);
    const rndKeys = frames.map((f, i) => [i * 0.02, clamp01(f.mouthCurves.lipRound)] as const);
    const clsKeys = frames.map((f, i) => [i * 0.02, clamp01(f.mouthCurves.lipClose)] as const);
    lines.push(
      ...unityFloatCurveYaml("jawOpen", objectPath, jawKeys, false),
      ...unityFloatCurveYaml("lipRound", objectPath, rndKeys, false),
      ...unityFloatCurveYaml("lipClose", objectPath, clsKeys, false),
    );
  }

  lines.push(
    "  m_PPtrCurves: []",
    `  m_SampleRate: ${round4(fps)}`,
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
    `    m_StopTime: ${round4(duration)}`,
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
    "",
  );
  return lines.join("\n");
}
