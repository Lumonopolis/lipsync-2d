import type { LipSyncCue, RhubarbShape } from "./constants.js";

export type TimelineFps = 12 | 24 | 30;

function round4(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

/** Snap a timestamp in seconds to the nearest frame boundary at `fps`. */
export function snapTimeToFps(timeSec: number, fps: number, duration?: number): number {
  if (fps <= 0 || !Number.isFinite(fps)) return Math.max(0, round4(timeSec));
  const snapped = Math.round(timeSec * fps) / fps;
  const clamped = duration !== undefined ? Math.min(duration, Math.max(0, snapped)) : Math.max(0, snapped);
  return round4(clamped);
}

/** Update the mouth shape of cue `index` cleanly without dropping contiguous timing. */
export function setCueShape(
  cues: readonly LipSyncCue<RhubarbShape>[],
  index: number,
  shape: RhubarbShape,
): LipSyncCue<RhubarbShape>[] {
  if (index < 0 || index >= cues.length) return cues.map((c) => ({ ...c }));
  return cues.map((c, i) => (i === index ? { ...c, value: shape, confidence: 1.0 } : { ...c }));
}

/**
 * Move the shared boundary between cues[rightIndex - 1] and cues[rightIndex],
 * snapping cleanly to `fps` while enforcing a 1-frame minimum cue duration.
 */
export function moveCueBoundary(
  cues: readonly LipSyncCue<RhubarbShape>[],
  rightIndex: number,
  targetTimeSec: number,
  fps: number,
): LipSyncCue<RhubarbShape>[] {
  if (rightIndex <= 0 || rightIndex >= cues.length) return cues.map((c) => ({ ...c }));
  const left = cues[rightIndex - 1]!;
  const right = cues[rightIndex]!;
  const step = 1 / Math.max(1, fps);
  const minT = left.start + step;
  const maxT = right.end - step;
  if (minT >= maxT) return cues.map((c) => ({ ...c }));
  const snapped = Math.min(maxT, Math.max(minT, snapTimeToFps(targetTimeSec, fps)));
  const clamped = round4(snapped);
  return cues.map((c, i) => {
    if (i === rightIndex - 1) return { ...c, end: clamped };
    if (i === rightIndex) return { ...c, start: clamped };
    return { ...c };
  });
}

/** Split the cue covering `timeSec` at the nearest frame boundary into two contiguous cues. */
export function splitCueAtTime(
  cues: readonly LipSyncCue<RhubarbShape>[],
  timeSec: number,
  fps: number,
): { cues: LipSyncCue<RhubarbShape>[]; newIndex: number } {
  if (cues.length === 0) return { cues: [], newIndex: -1 };
  const step = 1 / Math.max(1, fps);
  const targetIdx = cues.findIndex((c, i) =>
    i === cues.length - 1 ? timeSec >= c.start && timeSec <= c.end : timeSec >= c.start && timeSec < c.end,
  );
  if (targetIdx < 0) return { cues: cues.map((c) => ({ ...c })), newIndex: -1 };

  const cue = cues[targetIdx]!;
  let splitT = snapTimeToFps(timeSec, fps);
  const minT = round4(cue.start + step);
  const maxT = round4(cue.end - step);
  if (minT > maxT + 1e-5) {
    // Cue is too short to split at this fps; keep intact.
    return { cues: cues.map((c) => ({ ...c })), newIndex: targetIdx };
  }
  splitT = round4(Math.min(maxT, Math.max(minT, splitT)));
  if (splitT <= cue.start + 1e-5 || splitT >= cue.end - 1e-5) {
    splitT = round4((cue.start + cue.end) / 2);
  }

  const out = cues.map((c) => ({ ...c }));
  out.splice(
    targetIdx,
    1,
    { ...cue, end: splitT },
    { ...cue, start: splitT, confidence: 1.0 },
  );
  return { cues: out, newIndex: targetIdx + 1 };
}

/** Merge cue `index` with an adjacent cue (`left` or `right`), preserving the selected cue's shape. */
export function mergeCueWithNeighbor(
  cues: readonly LipSyncCue<RhubarbShape>[],
  index: number,
  direction: "left" | "right" = "right",
): { cues: LipSyncCue<RhubarbShape>[]; mergedIndex: number } {
  if (cues.length <= 1 || index < 0 || index >= cues.length) {
    return { cues: cues.map((c) => ({ ...c })), mergedIndex: Math.max(0, Math.min(index, cues.length - 1)) };
  }
  const out = cues.map((c) => ({ ...c }));
  let mergeDir = direction;
  if (mergeDir === "right" && index === out.length - 1) mergeDir = "left";
  if (mergeDir === "left" && index === 0) mergeDir = "right";

  if (mergeDir === "right") {
    const cur = out[index]!;
    const nxt = out[index + 1]!;
    out.splice(index, 2, { ...cur, end: nxt.end, confidence: 1.0 });
    return { cues: out, mergedIndex: index };
  }
  const prev = out[index - 1]!;
  const cur = out[index]!;
  out.splice(index - 1, 2, { ...cur, start: prev.start, confidence: 1.0 });
  return { cues: out, mergedIndex: index - 1 };
}
