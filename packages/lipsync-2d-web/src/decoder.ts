import {
  ANIME_VOWELS,
  ANIME_VOWEL_KANA,
  FRAME_DURATION_SEC,
  OCULUS_VISEMES,
  OPENNESS3_KANA,
  OPENNESS3_LEVELS,
  OPENNESS4_KANA,
  OPENNESS4_LEVELS,
  RHUBARB_SHAPES,
  type AnimeVowel,
  type LipSyncCue,
  type OculusViseme,
  type Openness3Level,
  type Openness4Level,
  type RhubarbShape,
} from "./constants.js";

export const VOCAL_GATE_ENTER = 0.18;
export const VOCAL_GATE_EXIT = 0.75;
export const VOCAL_GATE_SMOOTH_FRAMES = 5;
export const VOCAL_GATE_HANGOVER_FRAMES = 5;
export const VOCAL_GATE_MIN_ACTIVE_FRAMES = 7;
export const VOCAL_GATE_MAX_BACKTRACK_FRAMES = 8;
export const VOCAL_GATE_PRE_OPEN_FRAMES = 2;

export interface VocalGateOptions {
  enter?: number;
  exitProb?: number;
  smoothFrames?: number;
  hangoverFrames?: number;
  minActiveFrames?: number;
  maxBacktrackFrames?: number;
  preOpenFrames?: number;
}

/**
 * Causal hysteresis + hangover + brief-blip vocal-activity gate matching Python `compute_vocal_gate_closed`.
 * Returns a Uint8Array where 1 = non-vocal / BGM closed, 0 = vocal active.
 */
export function computeVocalGateClosed(
  vocalProbs: Float32Array,
  options: VocalGateOptions = {},
): Uint8Array {
  const tLen = vocalProbs.length;
  const closed = new Uint8Array(tLen);
  if (tLen === 0) return closed;

  const enter = options.enter ?? VOCAL_GATE_ENTER;
  const exitProb = options.exitProb ?? VOCAL_GATE_EXIT;
  const smoothFrames = options.smoothFrames ?? VOCAL_GATE_SMOOTH_FRAMES;
  const hangoverFrames = options.hangoverFrames ?? VOCAL_GATE_HANGOVER_FRAMES;
  const minActiveFrames = options.minActiveFrames ?? VOCAL_GATE_MIN_ACTIVE_FRAMES;
  const maxBacktrackFrames = options.maxBacktrackFrames ?? VOCAL_GATE_MAX_BACKTRACK_FRAMES;
  const preOpenFrames = options.preOpenFrames ?? VOCAL_GATE_PRE_OPEN_FRAMES;

  let pvS: Float32Array;
  if (smoothFrames > 1) {
    pvS = new Float32Array(tLen);
    const invW = 1.0 / smoothFrames;
    for (let i = 0; i < tLen; i++) {
      let acc = 0;
      for (let k = 0; k < smoothFrames; k++) {
        const idx = i >= k ? i - k : 0;
        acc += vocalProbs[idx]!;
      }
      pvS[i] = acc * invW;
    }
  } else {
    pvS = vocalProbs;
  }

  let inBgm = true;
  let hang = 0;
  for (let i = 0; i < tLen; i++) {
    const pRaw = vocalProbs[i]!;
    const pSm = pvS[i]!;
    if (inBgm) {
      if (pRaw >= exitProb || pSm >= exitProb) {
        inBgm = false;
        hang = hangoverFrames;
      }
    } else if (pRaw >= enter || pSm >= enter) {
      hang = hangoverFrames;
    } else if (hang > 0) {
      hang--;
    } else {
      inBgm = true;
    }
    closed[i] = inBgm ? 1 : 0;
  }

  if (minActiveFrames > 1) {
    let i = 0;
    while (i < tLen) {
      if (closed[i] === 0) {
        let j = i;
        let rawHits = 0;
        while (j < tLen && closed[j] === 0) {
          if (vocalProbs[j]! >= enter) rawHits++;
          j++;
        }
        if (rawHits < minActiveFrames) {
          for (let k = i; k < j; k++) closed[k] = 1;
        }
        i = j;
      } else {
        i++;
      }
    }
  }

  if (maxBacktrackFrames > 0 || preOpenFrames > 0) {
    let i = 0;
    while (i < tLen) {
      if (closed[i] === 0) {
        let k = i - 1;
        let steps = 0;
        while (
          k >= 0 &&
          closed[k] === 1 &&
          steps < maxBacktrackFrames &&
          (vocalProbs[k]! >= enter || pvS[k]! >= enter)
        ) {
          closed[k] = 0;
          k--;
          steps++;
        }
        for (let p = 0; p < preOpenFrames; p++) {
          if (k >= 0 && closed[k] === 1) {
            closed[k] = 0;
            k--;
          }
        }
        while (i < tLen && closed[i] === 0) i++;
      } else {
        i++;
      }
    }
  }
  return closed;
}

export interface ViterbiDecodeOptions {
  frameDurationSec?: number;
  switchPenalty?: number;
  silenceIndex?: number;
  enterSilenceThreshold?: number;
  exitSilenceThreshold?: number;
  minDurationFrames?: number;
  protectedClasses?: readonly number[];
  protectedMinFrames?: number;
  audioRmsDb?: Float32Array;
  rmsSilenceDb?: number;
  totalDurationSec?: number;
  hardNonSpeech?: Uint8Array | undefined;
  vocalGateClosed?: Uint8Array | undefined;
  denoiseStrength?: number;
}

/**
 * Apply dev-calibrated silence prior bias to flattened [T * C] logits when noise/BGM suppression is active.
 */
export function applyNoiseAwareSilencePrior(
  flatLogits: Float32Array,
  numClasses: number,
  denoiseStrength: number,
  softNonSpeech?: Uint8Array,
  silenceIndex = 0,
  silBias = 0.35,
  softPenalty = 1.6,
): Float32Array {
  const out = new Float32Array(flatLogits);
  if (denoiseStrength <= 0.01 || numClasses <= 0) return out;
  const numFrames = Math.floor(out.length / numClasses);
  for (let t = 0; t < numFrames; t++) {
    let add = silBias * denoiseStrength;
    if (softNonSpeech && t < softNonSpeech.length && softNonSpeech[t] !== 0) {
      add += softPenalty * denoiseStrength;
    }
    out[t * numClasses + silenceIndex] = out[t * numClasses + silenceIndex]! + add;
  }
  return out;
}

interface FrameRun {
  startFrame: number;
  endFrame: number;
  classIdx: number;
}

function roundTime(sec: number): number {
  return Math.round(sec * 1000) / 1000;
}

function mergeShortRuns(
  runs: FrameRun[],
  probs: Float32Array,
  numClasses: number,
  minDurationFrames: number,
  protectedClasses: ReadonlySet<number>,
  protectedMinFrames: number,
): FrameRun[] {
  if (runs.length <= 1 || (minDurationFrames <= 1 && protectedMinFrames <= 1)) {
    return runs;
  }

  const working = runs.map((r) => ({ ...r }));

  while (working.length > 1) {
    let shortestIdx = -1;
    let shortestLen = Infinity;
    for (let i = 0; i < working.length; i++) {
      const run = working[i]!;
      const req = protectedClasses.has(run.classIdx) ? protectedMinFrames : minDurationFrames;
      const len = run.endFrame - run.startFrame;
      if (len < req && len < shortestLen) {
        shortestLen = len;
        shortestIdx = i;
      }
    }

    if (shortestIdx === -1) {
      break;
    }

    const target = working[shortestIdx]!;
    const left = shortestIdx > 0 ? working[shortestIdx - 1] : undefined;
    const right = shortestIdx < working.length - 1 ? working[shortestIdx + 1] : undefined;

    let mergeLeft = false;
    if (left && right) {
      let leftScore = 0;
      let rightScore = 0;
      for (let t = target.startFrame; t < target.endFrame; t++) {
        leftScore += probs[t * numClasses + left.classIdx] ?? 0;
        rightScore += probs[t * numClasses + right.classIdx] ?? 0;
      }
      mergeLeft = leftScore >= rightScore;
    } else if (left) {
      mergeLeft = true;
    }

    if (mergeLeft && left) {
      left.endFrame = target.endFrame;
      working.splice(shortestIdx, 1);
    } else if (right) {
      right.startFrame = target.startFrame;
      working.splice(shortestIdx, 1);
    } else {
      break;
    }

    for (let i = working.length - 1; i > 0; i--) {
      if (working[i]!.classIdx === working[i - 1]!.classIdx) {
        working[i - 1]!.endFrame = working[i]!.endFrame;
        working.splice(i, 1);
      }
    }
  }

  return working;
}

/**
 * Decode 50 Hz frame class probabilities into clean, non-overlapping cues using
 * silence-gate hysteresis, log-space Viterbi DP, and minimum-duration merging.
 */
export function decodeViterbiCues<T extends string>(
  flatProbs: Float32Array,
  labels: readonly T[],
  options: ViterbiDecodeOptions = {},
): LipSyncCue<T>[] {
  const numClasses = labels.length;
  if (numClasses === 0 || flatProbs.length === 0) {
    return [];
  }
  const numFrames = Math.floor(flatProbs.length / numClasses);
  if (numFrames === 0) {
    return [];
  }

  const frameDuration = options.frameDurationSec ?? FRAME_DURATION_SEC;
  const denoiseStrength = options.denoiseStrength ?? 0;
  const baseSwitchPenalty = options.switchPenalty ?? 0.8;
  const switchPenalty =
    denoiseStrength > 0.01 ? baseSwitchPenalty + denoiseStrength * 0.4 : baseSwitchPenalty;
  const silenceIndex = options.silenceIndex ?? 0;
  const baseEnter = options.enterSilenceThreshold ?? 0.65;
  const baseExit = options.exitSilenceThreshold ?? 0.45;
  const enterSilenceThreshold =
    denoiseStrength > 0.01 ? baseEnter + denoiseStrength * (0.52 - 0.65) : baseEnter;
  const exitSilenceThreshold =
    denoiseStrength > 0.01 ? baseExit + denoiseStrength * (0.58 - 0.45) : baseExit;
  const minDurationFrames = Math.max(1, options.minDurationFrames ?? 2);
  const protectedClasses = new Set(options.protectedClasses ?? [1]);
  const protectedMinFrames = Math.max(1, options.protectedMinFrames ?? 1);
  const audioRmsDb = options.audioRmsDb;
  const hardNonSpeech = options.hardNonSpeech;
  const vocalGateClosed = options.vocalGateClosed;
  const rmsSilenceDb = options.rmsSilenceDb ?? -52.0;

  // Silence-gate hysteresis generates per-frame log-likelihoods matching Python decode.py.
  const logEmit = new Float64Array(numFrames * numClasses);
  let inSilence = true;

  for (let t = 0; t < numFrames; t++) {
    const base = t * numClasses;
    const pSil = flatProbs[base + silenceIndex] ?? 0;
    const pSpeech = 1.0 - pSil;
    const hardQuiet =
      denoiseStrength > 0.1 && hardNonSpeech !== undefined && t < hardNonSpeech.length && hardNonSpeech[t] !== 0;
    const vgQuiet =
      vocalGateClosed !== undefined && t < vocalGateClosed.length && vocalGateClosed[t] !== 0;
    const rmsQuiet =
      hardQuiet || vgQuiet || (audioRmsDb !== undefined && t < audioRmsDb.length && audioRmsDb[t]! < rmsSilenceDb);

    if (inSilence) {
      if (!rmsQuiet && pSpeech >= exitSilenceThreshold) {
        inSilence = false;
      }
    } else if (rmsQuiet || pSil >= enterSilenceThreshold) {
      inSilence = true;
    }

    for (let c = 0; c < numClasses; c++) {
      const p = Math.min(1.0, Math.max(flatProbs[base + c] ?? 0, 1e-6));
      let lp = Math.log(p);
      if (inSilence) {
        lp = c === silenceIndex ? 0.0 : -12.0;
      } else if (c === silenceIndex) {
        lp = Math.min(lp, -4.0);
      }
      logEmit[base + c] = lp;
    }
  }

  const backptr = new Uint8Array(numFrames * numClasses);
  let prevScores = new Float64Array(numClasses);
  let currScores = new Float64Array(numClasses);

  for (let c = 0; c < numClasses; c++) {
    prevScores[c] = logEmit[c]!;
  }

  let pen: Float64Array | null = null;
  if (numClasses === 9 && labels[2] === "B") {
    pen = new Float64Array(81);
    pen.fill(switchPenalty);
    for (let i = 0; i < 9; i++) {
      pen[i * 9 + i] = 0;
    }
    for (const v of [3, 4, 5, 6, 8]) {
      pen[2 * 9 + v] = switchPenalty * 0.25;
      pen[v * 9 + 2] = switchPenalty * 0.5;
    }
  }

  for (let t = 1; t < numFrames; t++) {
    const base = t * numClasses;

    if (pen !== null) {
      for (let c = 0; c < 9; c++) {
        let bestPrevIdx = 0;
        let bestPrevScore = prevScores[0]! - pen[c]!;
        for (let p = 1; p < 9; p++) {
          const cand = prevScores[p]! - pen[p * 9 + c]!;
          if (cand > bestPrevScore) {
            bestPrevScore = cand;
            bestPrevIdx = p;
          }
        }
        currScores[c] = logEmit[base + c]! + bestPrevScore;
        backptr[base + c] = bestPrevIdx;
      }
    } else {
      let bestPrevIdx = 0;
      let bestPrevScore = prevScores[0]!;
      for (let c = 1; c < numClasses; c++) {
        if (prevScores[c]! > bestPrevScore) {
          bestPrevScore = prevScores[c]!;
          bestPrevIdx = c;
        }
      }

      for (let c = 0; c < numClasses; c++) {
        const stayScore = prevScores[c]!;
        const switchScore = bestPrevScore - switchPenalty;
        if (stayScore >= switchScore) {
          currScores[c] = logEmit[base + c]! + stayScore;
          backptr[base + c] = c;
        } else {
          currScores[c] = logEmit[base + c]! + switchScore;
          backptr[base + c] = bestPrevIdx;
        }
      }
    }

    const tmp = prevScores;
    prevScores = currScores;
    currScores = tmp;
  }

  const path = new Int32Array(numFrames);
  let lastClass = 0;
  let bestFinal = prevScores[0]!;
  for (let c = 1; c < numClasses; c++) {
    if (prevScores[c]! > bestFinal) {
      bestFinal = prevScores[c]!;
      lastClass = c;
    }
  }
  path[numFrames - 1] = lastClass;
  for (let t = numFrames - 1; t > 0; t--) {
    path[t - 1] = backptr[t * numClasses + path[t]!]!;
  }

  const rawRuns: FrameRun[] = [];
  let runStart = 0;
  let runClass = path[0]!;
  for (let t = 1; t < numFrames; t++) {
    if (path[t]! !== runClass) {
      rawRuns.push({ startFrame: runStart, endFrame: t, classIdx: runClass });
      runStart = t;
      runClass = path[t]!;
    }
  }
  rawRuns.push({ startFrame: runStart, endFrame: numFrames, classIdx: runClass });

  const merged = mergeShortRuns(
    rawRuns,
    flatProbs,
    numClasses,
    minDurationFrames,
    protectedClasses,
    protectedMinFrames,
  );
  const totalDuration = options.totalDurationSec ?? numFrames * frameDuration;

  const cues: LipSyncCue<T>[] = [];
  for (let i = 0; i < merged.length; i++) {
    const run = merged[i]!;
    const start = i === 0 ? 0 : roundTime(run.startFrame * frameDuration);
    const end =
      i === merged.length - 1
        ? Math.max(start, roundTime(totalDuration))
        : roundTime(run.endFrame * frameDuration);

    let confSum = 0;
    const len = Math.max(1, run.endFrame - run.startFrame);
    for (let t = run.startFrame; t < run.endFrame; t++) {
      confSum += flatProbs[t * numClasses + run.classIdx] ?? 0;
    }

    cues.push({
      start,
      end,
      value: labels[run.classIdx]!,
      confidence: Math.round((confSum / len) * 1000) / 1000,
    });
  }

  return cues;
}

export function decodeRhubarbCues(
  rhubarbProbs: Float32Array,
  options?: ViterbiDecodeOptions,
): LipSyncCue<RhubarbShape>[] {
  return decodeViterbiCues(rhubarbProbs, RHUBARB_SHAPES, options);
}

export function decodeVisemeCues(
  visemeProbs: Float32Array,
  options?: ViterbiDecodeOptions,
): LipSyncCue<OculusViseme>[] {
  return decodeViterbiCues(visemeProbs, OCULUS_VISEMES, options);
}

/**
 * Project flattened [T * 15] Oculus viseme probabilities directly to [T * 6] anime vowel probs (N, a, i, u, e, o).
 */
export function viseme15ProbsToAnime6(visemeProbs: Float32Array): Float32Array {
  const numFrames = Math.floor(visemeProbs.length / 15);
  const out = new Float32Array(numFrames * 6);
  for (let t = 0; t < numFrames; t++) {
    const src = t * 15;
    const dst = t * 6;
    const n = (visemeProbs[src] ?? 0) + (visemeProbs[src + 1] ?? 0);
    const a = visemeProbs[src + 10] ?? 0;
    const i = visemeProbs[src + 12] ?? 0;
    const u = visemeProbs[src + 14] ?? 0;
    const e = visemeProbs[src + 11] ?? 0;
    const o = visemeProbs[src + 13] ?? 0;
    const denom = Math.max(n + a + i + u + e + o, 1e-6);
    out[dst] = n / denom;
    out[dst + 1] = a / denom;
    out[dst + 2] = i / denom;
    out[dst + 3] = u / denom;
    out[dst + 4] = e / denom;
    out[dst + 5] = o / denom;
  }
  return out;
}

/**
 * Decode 6-state Japanese/anime vowels directly from 15-class Oculus probabilities.
 */
export function decodeAnimeCues(
  visemeProbs: Float32Array,
  options?: ViterbiDecodeOptions & { kana?: boolean },
): LipSyncCue<string>[] {
  const p6 = viseme15ProbsToAnime6(visemeProbs);
  const labels: readonly string[] = options?.kana
    ? ANIME_VOWELS.map((v: AnimeVowel) => ANIME_VOWEL_KANA[v])
    : ANIME_VOWELS;
  return decodeViterbiCues(p6, labels, {
    protectedClasses: [0],
    protectedMinFrames: 1,
    ...options,
  });
}

/**
 * Project flattened [T * 15] Oculus viseme probabilities (+ optional [T * 3] mouthCurves)
 * to [T * 4] Japanese 口パク openness probabilities (closed, small, mid, open).
 */
export function viseme15ProbsToOpenness4(
  visemeProbs: Float32Array,
  mouthCurves?: Float32Array,
): Float32Array {
  const numFrames = Math.floor(visemeProbs.length / 15);
  const out = new Float32Array(numFrames * 4);
  for (let t = 0; t < numFrames; t++) {
    const src = t * 15;
    const dst = t * 4;
    const cTight =
      (visemeProbs[src + 2] ?? 0) +
      (visemeProbs[src + 3] ?? 0) +
      (visemeProbs[src + 4] ?? 0) +
      (visemeProbs[src + 5] ?? 0) +
      (visemeProbs[src + 6] ?? 0) +
      (visemeProbs[src + 7] ?? 0) +
      (visemeProbs[src + 8] ?? 0);
    const pCls = (visemeProbs[src] ?? 0) + (visemeProbs[src + 1] ?? 0);
    let pSml = (visemeProbs[src + 12] ?? 0) + (visemeProbs[src + 14] ?? 0) + 0.15 * cTight;
    let pMid = (visemeProbs[src + 11] ?? 0) + (visemeProbs[src + 13] ?? 0) + 0.25 * (visemeProbs[src + 9] ?? 0);
    let pOpn = visemeProbs[src + 10] ?? 0;
    if (mouthCurves !== undefined && t * 3 < mouthCurves.length) {
      const jaw = Math.min(1, Math.max(0, mouthCurves[t * 3] ?? 0));
      const up = Math.min(1, Math.max(0, (jaw - 0.68) / 0.22)) * 0.35;
      const dn = Math.min(1, Math.max(0, (0.26 - jaw) / 0.18)) * 0.25;
      pSml = pSml + pMid * dn;
      pOpn = pOpn + pMid * up;
      pMid = pMid * (1 - up - dn);
    }
    const denom = Math.max(pCls + pSml + pMid + pOpn, 1e-6);
    out[dst] = pCls / denom;
    out[dst + 1] = pSml / denom;
    out[dst + 2] = pMid / denom;
    out[dst + 3] = pOpn / denom;
  }
  return out;
}

/**
 * Project flattened [T * 15] Oculus viseme probabilities (+ optional [T * 3] mouthCurves)
 * to [T * 3] Japanese 口パク openness probabilities (closed, half, open).
 */
export function viseme15ProbsToOpenness3(
  visemeProbs: Float32Array,
  mouthCurves?: Float32Array,
): Float32Array {
  const numFrames = Math.floor(visemeProbs.length / 15);
  const out = new Float32Array(numFrames * 3);
  for (let t = 0; t < numFrames; t++) {
    const src = t * 15;
    const dst = t * 3;
    const cTight =
      (visemeProbs[src + 2] ?? 0) +
      (visemeProbs[src + 3] ?? 0) +
      (visemeProbs[src + 4] ?? 0) +
      (visemeProbs[src + 5] ?? 0) +
      (visemeProbs[src + 6] ?? 0) +
      (visemeProbs[src + 7] ?? 0) +
      (visemeProbs[src + 8] ?? 0);
    const pCls = (visemeProbs[src] ?? 0) + (visemeProbs[src + 1] ?? 0);
    let pHlf =
      (visemeProbs[src + 12] ?? 0) +
      (visemeProbs[src + 14] ?? 0) +
      0.15 * cTight +
      0.25 * (visemeProbs[src + 9] ?? 0) +
      0.60 * (visemeProbs[src + 11] ?? 0) +
      0.35 * (visemeProbs[src + 13] ?? 0);
    let pOpn =
      (visemeProbs[src + 10] ?? 0) +
      0.40 * (visemeProbs[src + 11] ?? 0) +
      0.65 * (visemeProbs[src + 13] ?? 0);
    if (mouthCurves !== undefined && t * 3 < mouthCurves.length) {
      const jaw = Math.min(1, Math.max(0, mouthCurves[t * 3] ?? 0));
      const up = Math.min(1, Math.max(0, (jaw - 0.65) / 0.25)) * 0.35;
      const dn = Math.min(1, Math.max(0, (0.28 - jaw) / 0.18)) * 0.25;
      const newHlf = pHlf * (1 - up) + pOpn * dn;
      const newOpn = pOpn * (1 - dn) + pHlf * up;
      pHlf = newHlf;
      pOpn = newOpn;
    }
    const denom = Math.max(pCls + pHlf + pOpn, 1e-6);
    out[dst] = pCls / denom;
    out[dst + 1] = pHlf / denom;
    out[dst + 2] = pOpn / denom;
  }
  return out;
}

/**
 * Decode 4-level Japanese 口パク openness cues (closed/small/mid/open or 閉/小/中/大).
 */
export function decodeOpenness4Cues(
  visemeProbs: Float32Array,
  options?: ViterbiDecodeOptions & { mouthCurves?: Float32Array | undefined; kana?: boolean },
): LipSyncCue<string>[] {
  const p4 = viseme15ProbsToOpenness4(visemeProbs, options?.mouthCurves);
  const labels: readonly string[] = options?.kana
    ? OPENNESS4_LEVELS.map((v: Openness4Level) => OPENNESS4_KANA[v])
    : OPENNESS4_LEVELS;
  return decodeViterbiCues(p4, labels, {
    protectedClasses: [0],
    protectedMinFrames: 1,
    ...options,
  });
}

/**
 * Decode 3-level Japanese 口パク openness cues (closed/half/open or 閉/半開/開).
 */
export function decodeOpenness3Cues(
  visemeProbs: Float32Array,
  options?: ViterbiDecodeOptions & { mouthCurves?: Float32Array | undefined; kana?: boolean },
): LipSyncCue<string>[] {
  const p3 = viseme15ProbsToOpenness3(visemeProbs, options?.mouthCurves);
  const labels: readonly string[] = options?.kana
    ? OPENNESS3_LEVELS.map((v: Openness3Level) => OPENNESS3_KANA[v])
    : OPENNESS3_LEVELS;
  return decodeViterbiCues(p3, labels, {
    protectedClasses: [0],
    protectedMinFrames: 1,
    ...options,
  });
}
