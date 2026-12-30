import {
  FRAME_DURATION_SEC,
  OCULUS_VISEMES,
  RHUBARB_SHAPES,
  VISEME15_MOUTH_CURVES,
  type FramePrediction,
  type LipSyncCue,
  type OculusViseme,
  type RhubarbShape,
} from "./constants.js";

export const SCORE_EXTENSIONS = [".ustx", ".svp", ".ust", ".vsqx", ".lab"] as const;
const SVP_BLICKS_PER_QUARTER = 705_600_000;
const DEFAULT_TICKS_PER_QUARTER = 480;

const REST_TOKENS = new Set([
  "", "r", "R", "br", "BR", "ap", "AP", "sp", "SP", "sil", "pau", "cl", "q", "rest", "息",
]);
const TIE_TOKENS = new Set(["-", "+", "ー", "−", "—", "~"]);

const KANA_DIGRAPHS: Record<string, readonly string[]> = {
  きゃ: ["k", "y", "a"], きゅ: ["k", "y", "u"], きょ: ["k", "y", "o"], きぇ: ["k", "y", "e"],
  ぎゃ: ["g", "y", "a"], ぎゅ: ["g", "y", "u"], ぎょ: ["g", "y", "o"], ぎぇ: ["g", "y", "e"],
  しゃ: ["sh", "a"], しゅ: ["sh", "u"], しょ: ["sh", "o"], しぇ: ["sh", "e"],
  じゃ: ["jh", "a"], じゅ: ["jh", "u"], じょ: ["jh", "o"], じぇ: ["jh", "e"],
  ちゃ: ["ch", "a"], ちゅ: ["ch", "u"], ちょ: ["ch", "o"], ちぇ: ["ch", "e"],
  にゃ: ["n", "y", "a"], にゅ: ["n", "y", "u"], にょ: ["n", "y", "o"], にぇ: ["n", "y", "e"],
  ひゃ: ["h", "y", "a"], ひゅ: ["h", "y", "u"], ひょ: ["h", "y", "o"], ひぇ: ["h", "y", "e"],
  びゃ: ["b", "y", "a"], びゅ: ["b", "y", "u"], びょ: ["b", "y", "o"], びぇ: ["b", "y", "e"],
  ぴゃ: ["p", "y", "a"], ぴゅ: ["p", "y", "u"], ぴょ: ["p", "y", "o"], ぴぇ: ["p", "y", "e"],
  みゃ: ["m", "y", "a"], みゅ: ["m", "y", "u"], みょ: ["m", "y", "o"], みぇ: ["m", "y", "e"],
  りゃ: ["r", "y", "a"], りゅ: ["r", "y", "u"], りょ: ["r", "y", "o"], りぇ: ["r", "y", "e"],
  ふぁ: ["f", "a"], ふぃ: ["f", "i"], ふぇ: ["f", "e"], ふぉ: ["f", "o"], ふゅ: ["f", "y", "u"],
  ゔぁ: ["v", "a"], ゔぃ: ["v", "i"], ゔぇ: ["v", "e"], ゔぉ: ["v", "o"], ゔゅ: ["v", "y", "u"],
  てぃ: ["t", "i"], でぃ: ["d", "i"], とぅ: ["t", "u"], どぅ: ["d", "u"],
  うぃ: ["w", "i"], うぇ: ["w", "e"], うぉ: ["w", "o"],
  つぁ: ["ts", "a"], つぃ: ["ts", "i"], つぇ: ["ts", "e"], つぉ: ["ts", "o"],
  ちぃ: ["ch", "i"], すぃ: ["s", "i"], ずぃ: ["z", "i"],
};

const KANA_SINGLE: Record<string, readonly string[]> = {
  あ: ["a"], い: ["i"], う: ["u"], え: ["e"], お: ["o"],
  ぁ: ["a"], ぃ: ["i"], ぅ: ["u"], ぇ: ["e"], ぉ: ["o"],
  か: ["k", "a"], き: ["k", "i"], く: ["k", "u"], け: ["k", "e"], こ: ["k", "o"],
  が: ["g", "a"], ぎ: ["g", "i"], ぐ: ["g", "u"], げ: ["g", "e"], ご: ["g", "o"],
  さ: ["s", "a"], し: ["sh", "i"], す: ["s", "u"], せ: ["s", "e"], そ: ["s", "o"],
  ざ: ["z", "a"], じ: ["jh", "i"], ず: ["z", "u"], ぜ: ["z", "e"], ぞ: ["z", "o"],
  た: ["t", "a"], ち: ["ch", "i"], つ: ["ts", "u"], て: ["t", "e"], と: ["t", "o"],
  だ: ["d", "a"], ぢ: ["jh", "i"], づ: ["z", "u"], で: ["d", "e"], ど: ["d", "o"],
  な: ["n", "a"], に: ["n", "i"], ぬ: ["n", "u"], ね: ["n", "e"], の: ["n", "o"],
  は: ["h", "a"], ひ: ["h", "i"], ふ: ["f", "u"], へ: ["h", "e"], ほ: ["h", "o"],
  ば: ["b", "a"], び: ["b", "i"], ぶ: ["b", "u"], べ: ["b", "e"], ぼ: ["b", "o"],
  ぱ: ["p", "a"], ぴ: ["p", "i"], ぷ: ["p", "u"], ぺ: ["p", "e"], ぽ: ["p", "o"],
  ま: ["m", "a"], み: ["m", "i"], む: ["m", "u"], め: ["m", "e"], も: ["m", "o"],
  や: ["y", "a"], ゆ: ["y", "u"], よ: ["y", "o"],
  ゃ: ["y", "a"], ゅ: ["y", "u"], ょ: ["y", "o"],
  ら: ["r", "a"], り: ["r", "i"], る: ["r", "u"], れ: ["r", "e"], ろ: ["r", "o"],
  わ: ["w", "a"], ゐ: ["w", "i"], ゑ: ["w", "e"], を: ["o"],
  ん: ["m"], ゔ: ["v", "u"], っ: ["X"],
};

// [viseme15Idx, rhubarb9Idx, isVowel]
const PHONEME_TABLE: Record<string, readonly [number, number, boolean]> = {
  X: [0, 0, false], sil: [0, 0, false], pau: [0, 0, false], sp: [0, 0, false],
  ap: [0, 0, false], br: [0, 0, false], cl: [0, 0, false], q: [0, 0, false],
  p: [1, 1, false], b: [1, 1, false], m: [1, 1, false], "p\\": [1, 1, false],
  B: [1, 1, false], ph: [1, 1, false], bh: [1, 1, false],
  py: [1, 1, false], by: [1, 1, false], my: [1, 1, false], pj: [1, 1, false], bj: [1, 1, false], mj: [1, 1, false],
  f: [2, 7, false], v: [2, 7, false], F: [2, 7, false], fy: [2, 7, false], vy: [2, 7, false],
  th: [3, 2, false], dh: [3, 2, false], T: [3, 2, false], D: [3, 2, false],
  t: [4, 2, false], d: [4, 2, false], dx: [4, 2, false], ty: [4, 2, false], dy: [4, 2, false],
  k: [5, 2, false], g: [5, 2, false], ng: [5, 2, false], hh: [5, 2, false], h: [5, 2, false],
  x: [5, 2, false], C: [5, 2, false], N: [5, 2, false], "N\\": [5, 2, false],
  ky: [5, 2, false], gy: [5, 2, false], hy: [5, 2, false], kh: [5, 2, false], gh: [5, 2, false],
  ch: [6, 2, false], jh: [6, 2, false], sh: [6, 2, false], zh: [6, 2, false],
  S: [6, 2, false], Z: [6, 2, false], tS: [6, 2, false], dZ: [6, 2, false], dz: [7, 2, false],
  s: [7, 2, false], z: [7, 2, false], ts: [7, 2, false], sy: [6, 2, false], zy: [6, 2, false],
  cy: [6, 2, false], j: [6, 2, false], c: [7, 2, false],
  n: [8, 2, false], ny: [8, 2, false], J: [8, 2, false], nj: [8, 2, false],
  y: [12, 2, false], Y: [12, 2, false],
  l: [8, 8, false], L: [8, 8, false], ly: [8, 8, false], ll: [8, 8, false],
  r: [9, 5, false], "4": [8, 8, false], "4'": [8, 8, false], ry: [8, 8, false], R: [9, 5, false],
  a: [10, 4, true], aa: [10, 4, true], ae: [10, 4, true], ay: [10, 4, true], aw: [10, 4, true],
  A: [10, 4, true], "{": [10, 4, true], aI: [10, 4, true], aU: [10, 4, true],
  e: [11, 3, true], eh: [11, 3, true], ah: [11, 3, true], ax: [11, 3, true],
  er: [11, 3, true], ey: [11, 3, true], E: [11, 3, true], "@": [11, 3, true],
  V: [11, 3, true], "3": [11, 3, true], eI: [11, 3, true], "6": [11, 3, true],
  i: [12, 2, true], ih: [12, 2, true], iy: [12, 2, true], I: [12, 2, true], "1": [12, 2, true],
  o: [13, 5, true], ao: [13, 5, true], ow: [13, 5, true], oy: [13, 5, true],
  O: [13, 5, true], Q: [13, 5, true], OI: [13, 5, true], oU: [13, 5, true],
  u: [14, 6, true], uw: [14, 6, true], uh: [14, 6, true], M: [14, 6, true],
  U: [14, 6, true], w: [14, 6, false], W: [14, 6, false],
};

export interface ScoreNote {
  startSec: number;
  endSec: number;
  lyric: string;
  phonemes: string;
  pitch: number;
}

export interface ScoreTrackInfo {
  index: number;
  name: string;
  noteCount: number;
}

export interface ScoreTimeline {
  formatName: "ustx" | "svp" | "ust" | "vsqx" | "lab";
  sourceName: string;
  duration: number;
  rhubarbCues: LipSyncCue<RhubarbShape>[];
  frames: FramePrediction[];
  notes: ScoreNote[];
  tracks: ScoreTrackInfo[];
  selectedTrack: number;
}

export function isScoreFilename(filename: string): boolean {
  const low = filename.toLowerCase();
  return SCORE_EXTENSIONS.some((ext) => low.endsWith(ext));
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

function katakanaToHiragana(text: string): string {
  let out = "";
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code >= 0x30a1 && code <= 0x30f6) {
      out += String.fromCharCode(code - 0x60);
    } else if (ch === "ヴ") {
      out += "ゔ";
    } else {
      out += ch;
    }
  }
  return out;
}

function stripVcvPrefix(lyric: string): string {
  let s = lyric.trim().replace(/[↑↓]+$/, "");
  if (!s) return "";
  const parts = s.split(/\s+/);
  if (parts.length >= 2 && /^[-a-zA-Z0-9*]+$/.test(parts[0]!)) {
    return parts[parts.length - 1]!;
  }
  return s;
}

function lookupPhoneme(tok: string): readonly [number, number, boolean] | null {
  if (!tok) return null;
  const clean = tok.trim().replace(/^'+|'+$/g, "");
  if (Object.prototype.hasOwnProperty.call(PHONEME_TABLE, clean)) {
    return PHONEME_TABLE[clean]!;
  }
  const stripped = clean.replace(/[0-5]+$/, "");
  if (Object.prototype.hasOwnProperty.call(PHONEME_TABLE, stripped)) {
    return PHONEME_TABLE[stripped]!;
  }
  const low = stripped.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(PHONEME_TABLE, low)) {
    return PHONEME_TABLE[low]!;
  }
  return null;
}

function orthographicToPhonemes(word: string): string[] {
  let s = word.normalize("NFKC").trim().toLowerCase().replace(/[^a-z]/g, "");
  if (!s) return [];
  if (["r", "br", "sp", "ap", "sil", "pau", "rest"].includes(s)) return ["X"];
  if (["n", "nn", "m", "mm", "hm", "hmm"].includes(s)) return ["m"];
  if (Object.prototype.hasOwnProperty.call(PHONEME_TABLE, s)) return [s];

  if (s.length >= 3 && s.endsWith("e") && !"aeiouy".includes(s[s.length - 2]!) && /[aeiouy]/.test(s.slice(0, -2))) {
    s = s.slice(0, -1);
  }
  const tokens: string[] = [];
  let i = 0;
  while (i < s.length) {
    const rem = s.slice(i);
    if (rem.startsWith("ph")) { tokens.push("f"); i += 2; continue; }
    const c2 = rem.slice(0, 2);
    if (["sh", "ch", "th", "ts", "ng", "zh", "wh"].includes(c2)) {
      tokens.push(c2 === "wh" ? "w" : c2); i += 2; continue;
    }
    if (["oo", "ou", "ow"].includes(c2)) { tokens.push(c2 === "oo" ? "u" : "o"); i += 2; continue; }
    if (["ee", "ea", "ie"].includes(c2)) { tokens.push("i"); i += 2; continue; }
    if (["ai", "ay", "au", "aw", "aa"].includes(c2)) { tokens.push("a"); i += 2; continue; }
    if (["ei", "ey", "eh", "ae", "er"].includes(c2)) { tokens.push("e"); i += 2; continue; }
    if (["oa", "oi", "oy", "ao"].includes(c2)) { tokens.push("o"); i += 2; continue; }
    if (c2 === "qu") { tokens.push("k", "w"); i += 2; continue; }
    const ch = s[i]!;
    if (ch === "c") {
      tokens.push(i + 1 < s.length && "eiy".includes(s[i + 1]!) ? "s" : "k");
    } else if (ch === "x") {
      tokens.push("k", "s");
    } else if (ch === "q") {
      tokens.push("k");
    } else {
      tokens.push(ch);
    }
    i += 1;
  }
  return tokens;
}

export function lyricToPhonemes(lyric: string, phonemes = ""): string[] {
  if (phonemes && phonemes.trim()) {
    const out: string[] = [];
    for (const raw of phonemes.trim().split(/[\s,]+/)) {
      const tok = raw.replace(/^\.+|\.+$/g, "");
      if (!tok) continue;
      if (lookupPhoneme(tok) !== null) {
        out.push(tok);
      } else {
        out.push(...orthographicToPhonemes(tok));
      }
    }
    if (out.length > 0) return out;
  }

  const cleaned = stripVcvPrefix(lyric);
  if (!cleaned || REST_TOKENS.has(cleaned)) return ["X"];
  if (TIE_TOKENS.has(cleaned)) return ["__TIE__"];

  const hira = katakanaToHiragana(cleaned);
  const tokens: string[] = [];
  let latinBuf = "";
  const flushLatin = () => {
    if (latinBuf) {
      tokens.push(...orthographicToPhonemes(latinBuf));
      latinBuf = "";
    }
  };

  let i = 0;
  while (i < hira.length) {
    const pair = hira.slice(i, i + 2);
    if (pair.length === 2 && Object.prototype.hasOwnProperty.call(KANA_DIGRAPHS, pair)) {
      flushLatin();
      tokens.push(...KANA_DIGRAPHS[pair]!);
      i += 2;
      continue;
    }
    const ch = hira[i]!;
    if (Object.prototype.hasOwnProperty.call(KANA_SINGLE, ch)) {
      flushLatin();
      tokens.push(...KANA_SINGLE[ch]!);
      i += 1;
      continue;
    }
    if (ch === "ー") {
      flushLatin();
      if (tokens.length === 0) tokens.push("__TIE__");
      i += 1;
      continue;
    }
    if (/^[a-zA-Z]$/.test(ch)) {
      latinBuf += ch;
      i += 1;
      continue;
    }
    flushLatin();
    i += 1;
  }
  flushLatin();
  return tokens.length > 0 ? tokens : ["a"];
}

type TempoAnchor = readonly [number, number, number];

function buildTempoMap(tempos: ReadonlyArray<readonly [number, number]>, unitsPerQuarter: number): TempoAnchor[] {
  const cleaned = tempos
    .filter(([, bpm]) => Number.isFinite(bpm) && bpm > 0)
    .map(([pos, bpm]) => [Math.max(0, pos), bpm] as const)
    .sort((a, b) => a[0] - b[0]);

  const list: Array<[number, number]> = cleaned.length > 0 ? cleaned.map(([p, b]) => [p, b]) : [[0, 120]];
  if (list[0]![0] > 0) list.unshift([0, list[0]![1]]);

  const dedup: Array<[number, number]> = [];
  for (const [pos, bpm] of list) {
    if (dedup.length > 0 && Math.abs(dedup[dedup.length - 1]![0] - pos) < 1e-9) {
      dedup[dedup.length - 1] = [pos, bpm];
    } else {
      dedup.push([pos, bpm]);
    }
  }

  const anchors: TempoAnchor[] = [[dedup[0]![0], 0, dedup[0]![1]]];
  for (let i = 1; i < dedup.length; i++) {
    const [pos, bpm] = dedup[i]!;
    const [prevPos, prevSec, prevBpm] = anchors[anchors.length - 1]!;
    const dt = ((pos - prevPos) / unitsPerQuarter) * (60 / prevBpm);
    anchors.push([pos, prevSec + dt, bpm]);
  }
  return anchors;
}

function unitToSec(unitPos: number, anchors: readonly TempoAnchor[], unitsPerQuarter: number): number {
  const pos = Math.max(0, unitPos);
  let chosen = anchors[0]!;
  for (const a of anchors) {
    if (a[0] <= pos) chosen = a;
    else break;
  }
  return chosen[1] + ((pos - chosen[0]) / unitsPerQuarter) * (60 / chosen[2]);
}

function selectTrackIndex(
  trackNotes: Map<number, ScoreNote[]>,
  trackNames: Map<number, string>,
  track?: number | string,
): { selected: number; tracks: ScoreTrackInfo[] } {
  const allIds = Array.from(new Set([...trackNotes.keys(), ...trackNames.keys()])).sort((a, b) => a - b);
  const tracks: ScoreTrackInfo[] = allIds.map((idx) => ({
    index: idx,
    name: trackNames.get(idx) ?? `Track ${idx + 1}`,
    noteCount: trackNotes.get(idx)?.length ?? 0,
  }));
  if (tracks.length === 0) return { selected: 0, tracks: [] };
  if (typeof track === "number") {
    if (trackNotes.has(track) || trackNames.has(track)) return { selected: track, tracks };
    throw new RangeError(`Track index ${track} not found`);
  }
  if (typeof track === "string" && track.trim()) {
    const q = track.trim();
    if (/^\d+$/.test(q)) {
      const idx = Number.parseInt(q, 10);
      if (trackNotes.has(idx) || trackNames.has(idx)) return { selected: idx, tracks };
    }
    const found = tracks.find((t) => t.name.toLowerCase() === q.toLowerCase());
    if (found) return { selected: found.index, tracks };
    throw new RangeError(`Track "${track}" not found`);
  }
  const firstNonEmpty = tracks.find((t) => t.noteCount > 0);
  return { selected: firstNonEmpty ? firstNonEmpty.index : tracks[0]!.index, tracks };
}

function notesToTimeline(
  notes: readonly ScoreNote[],
  opts: {
    formatName: ScoreTimeline["formatName"];
    sourceName: string;
    tracks: ScoreTrackInfo[];
    selectedTrack: number;
    maxOnsetSec?: number;
    maxCodaSec?: number;
  },
): ScoreTimeline {
  const maxOnsetSec = opts.maxOnsetSec ?? 0.065;
  const maxCodaSec = opts.maxCodaSec ?? 0.045;
  const ordered = notes.filter((n) => n.endSec > n.startSec).sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
  if (ordered.length === 0) {
    return {
      formatName: opts.formatName,
      sourceName: opts.sourceName,
      duration: 0,
      rhubarbCues: [],
      frames: [],
      notes: [],
      tracks: opts.tracks,
      selectedTrack: opts.selectedTrack,
    };
  }

  const clamped: ScoreNote[] = [];
  for (let i = 0; i < ordered.length; i++) {
    const n = ordered[i]!;
    let endSec = n.endSec;
    if (i + 1 < ordered.length && ordered[i + 1]!.startSec < endSec) {
      endSec = Math.max(n.startSec, ordered[i + 1]!.startSec);
    }
    if (endSec > n.startSec + 1e-4) {
      clamped.push({ ...n, endSec });
    }
  }

  const rawSegments: Array<[number, number, number, number]> = [];
  let lastVowel: readonly [number, number] = [10, 4];

  for (const note of clamped) {
    const phs = lyricToPhonemes(note.lyric, note.phonemes);
    if (phs.length === 1 && phs[0] === "__TIE__") {
      rawSegments.push([note.startSec, note.endSec, lastVowel[0], lastVowel[1]]);
      continue;
    }
    if (phs.length === 1 && phs[0] === "X") {
      rawSegments.push([note.startSec, note.endSec, 0, 0]);
      continue;
    }
    const mapped = phs.map((p) => lookupPhoneme(p) ?? ([10, 4, true] as const));
    const vowelIndices = mapped.map((m, idx) => (m[2] ? idx : -1)).filter((idx) => idx >= 0);
    const dur = note.endSec - note.startSec;

    if (vowelIndices.length === 0) {
      const m0 = mapped[0]!;
      rawSegments.push([note.startSec, note.endSec, m0[0], m0[1]]);
      continue;
    }

    const firstV = vowelIndices[0]!;
    const lastV = vowelIndices[vowelIndices.length - 1]!;
    const onsetPhs = mapped.slice(0, firstV);
    const nucleusPhs = mapped.slice(firstV, lastV + 1);
    const codaPhs = mapped.slice(lastV + 1);

    let onsetDur = onsetPhs.length > 0 ? Math.min(maxOnsetSec, dur * 0.28) : 0;
    let codaDur = codaPhs.length > 0 ? Math.min(maxCodaSec, dur * 0.2) : 0;
    if (onsetDur + codaDur > dur * 0.45) {
      const scale = (dur * 0.45) / (onsetDur + codaDur);
      onsetDur *= scale;
      codaDur *= scale;
    }
    const nucStart = note.startSec + onsetDur;
    const nucEnd = note.endSec - codaDur;

    if (onsetPhs.length > 0 && onsetDur >= 0.012) {
      let chosen = onsetPhs[0]!;
      for (const cand of onsetPhs) {
        if (cand[1] === 1 || cand[1] === 7 || cand[1] === 8) { chosen = cand; break; }
      }
      rawSegments.push([note.startSec, nucStart, chosen[0], chosen[1]]);
    }

    const nucVowels = nucleusPhs.filter((m) => m[2]);
    const activeNuc = nucVowels.length > 0 ? nucVowels : [nucleusPhs[0]!];
    const step = (nucEnd - nucStart) / activeNuc.length;
    for (let k = 0; k < activeNuc.length; k++) {
      const [v15i, r9i] = activeNuc[k]!;
      const s0 = nucStart + k * step;
      const s1 = k === activeNuc.length - 1 ? nucEnd : nucStart + (k + 1) * step;
      rawSegments.push([s0, s1, v15i, r9i]);
      lastVowel = [v15i, r9i];
    }

    if (codaPhs.length > 0 && codaDur >= 0.012) {
      let chosen = codaPhs[codaPhs.length - 1]!;
      for (const cand of codaPhs) {
        if (cand[1] === 1 || cand[1] === 7 || cand[1] === 8) { chosen = cand; break; }
      }
      rawSegments.push([nucEnd, note.endSec, chosen[0], chosen[1]]);
    }
  }

  const duration = round4(Math.max(...rawSegments.map((s) => s[1])));
  const filled: Array<[number, number, number, number]> = [];
  let cursor = 0;
  for (const [s0, s1, v15i, r9i] of rawSegments) {
    if (s0 > cursor + 0.015) {
      filled.push([cursor, s0, 0, 0]);
    } else if (filled.length > 0 && s0 > cursor) {
      filled[filled.length - 1]![1] = s0;
    }
    if (s1 > s0 + 1e-4) {
      filled.push([s0, s1, v15i, r9i]);
      cursor = s1;
    }
  }

  const rhubarbCues: LipSyncCue<RhubarbShape>[] = [];
  for (const [s0, s1, , r9i] of filled) {
    const val = RHUBARB_SHAPES[r9i]!;
    const rs0 = round4(s0);
    const rs1 = round4(s1);
    if (rs1 <= rs0) continue;
    const prev = rhubarbCues[rhubarbCues.length - 1];
    if (prev && prev.value === val && Math.abs(prev.end - rs0) <= 0.005) {
      prev.end = rs1;
    } else {
      rhubarbCues.push({ start: rs0, end: rs1, value: val, confidence: 1.0 });
    }
  }

  const nFrames = Math.max(1, Math.round(duration / FRAME_DURATION_SEC));
  const frameV15 = new Int32Array(nFrames);
  const frameR9 = new Int32Array(nFrames);
  for (const [s0, s1, v15i, r9i] of filled) {
    const i0 = Math.max(0, Math.min(nFrames, Math.round(s0 / FRAME_DURATION_SEC)));
    const i1 = Math.max(0, Math.min(nFrames, Math.round(s1 / FRAME_DURATION_SEC)));
    for (let t = i0; t < i1; t++) {
      frameV15[t] = v15i;
      frameR9[t] = r9i;
    }
  }

  const rawCurves: Array<[number, number, number]> = [];
  for (let t = 0; t < nFrames; t++) {
    const c = VISEME15_MOUTH_CURVES[frameV15[t]!]!;
    rawCurves.push([c[0], c[1], c[2]]);
  }

  const frames: FramePrediction[] = [];
  for (let t = 0; t < nFrames; t++) {
    const v15Probs = new Float32Array(OCULUS_VISEMES.length);
    const r9Probs = new Float32Array(RHUBARB_SHAPES.length);
    const vi = frameV15[t]!;
    const ri = frameR9[t]!;
    v15Probs[vi] = 1;
    r9Probs[ri] = 1;
    let jaw = rawCurves[t]![0];
    let rnd = rawCurves[t]![1];
    let cls = rawCurves[t]![2];
    if (nFrames >= 3 && t > 0 && t < nFrames - 1) {
      jaw = 0.25 * rawCurves[t - 1]![0] + 0.5 * jaw + 0.25 * rawCurves[t + 1]![0];
      rnd = 0.25 * rawCurves[t - 1]![1] + 0.5 * rnd + 0.25 * rawCurves[t + 1]![1];
      cls = 0.25 * rawCurves[t - 1]![2] + 0.5 * cls + 0.25 * rawCurves[t + 1]![2];
    }
    frames.push({
      time: round4(t * FRAME_DURATION_SEC),
      viseme15Probs: v15Probs,
      rhubarb9Probs: r9Probs,
      viseme15: OCULUS_VISEMES[vi] as OculusViseme,
      rhubarb9: RHUBARB_SHAPES[ri] as RhubarbShape,
      mouthCurves: {
        jawOpen: Math.min(1, Math.max(0, jaw)),
        lipRound: Math.min(1, Math.max(0, rnd)),
        lipClose: Math.min(1, Math.max(0, cls)),
      },
    });
  }

  return {
    formatName: opts.formatName,
    sourceName: opts.sourceName,
    duration,
    rhubarbCues,
    frames,
    notes: clamped,
    tracks: opts.tracks,
    selectedTrack: opts.selectedTrack,
  };
}

function unquoteYamlScalar(val: string): string {
  const s = val.trim();
  if (s.length >= 2 && s[0] === '"' && s[s.length - 1] === '"') {
    try {
      return String(JSON.parse(s));
    } catch {
      return s.slice(1, -1);
    }
  }
  if (s.length >= 2 && s[0] === "'" && s[s.length - 1] === "'") {
    return s.slice(1, -1).replace(/''/g, "'");
  }
  return s;
}

export function parseUstx(text: string, sourceName = "score.ustx", track?: number | string): ScoreTimeline {
  const lines = text.split(/\r?\n/);
  let resolution = DEFAULT_TICKS_PER_QUARTER;
  let legacyBpm = 120;
  const tempos: Array<[number, number]> = [];
  const trackNames = new Map<number, string>();
  interface RawNote { position: number; duration: number; lyric: string; tone: number; overrides: string[]; }
  interface RawPart { trackNo: number; position: number; name: string; notes: RawNote[]; }
  const rawParts: RawPart[] = [];

  let section: string | null = null;
  let curTempo: { position?: number; bpm?: number } | null = null;
  let curTrackIdx = -1;
  let curPart: RawPart | null = null;
  let partIndent: number | null = null;
  let notesIndent: number | null = null;
  let noteIndent: number | null = null;
  let subblockIndent: number | null = null;
  let overridesIndent: number | null = null;
  let inNotes = false;
  let curNote: RawNote | null = null;
  let inOverrides = false;
  let curOverride: { phoneme?: string } | null = null;

  const flushOverride = () => {
    if (curOverride?.phoneme && curNote) curNote.overrides.push(curOverride.phoneme);
    curOverride = null;
  };
  const flushNote = () => {
    flushOverride();
    if (curNote && curPart) curPart.notes.push(curNote);
    curNote = null;
    subblockIndent = null;
    overridesIndent = null;
    inOverrides = false;
  };
  const flushPart = () => {
    flushNote();
    if (curPart) rawParts.push(curPart);
    curPart = null;
    inNotes = false;
    inOverrides = false;
    notesIndent = null;
    noteIndent = null;
  };
  const flushTempo = () => {
    if (curTempo && curTempo.bpm !== undefined) {
      tempos.push([curTempo.position ?? 0, curTempo.bpm]);
    }
    curTempo = null;
  };

  for (const rawLine of lines) {
    let stripped = rawLine.trim();
    if (!stripped || stripped.startsWith("#")) continue;
    const indent = rawLine.length - rawLine.trimStart().length;

    if (indent === 0 && !stripped.startsWith("-")) {
      flushTempo();
      flushPart();
      const ci = stripped.indexOf(":");
      if (ci < 0) continue;
      const key = stripped.slice(0, ci).trim();
      const val = stripped.slice(ci + 1).trim();
      if (key === "bpm" && val) {
        const parsed = Number.parseFloat(val);
        if (Number.isFinite(parsed)) legacyBpm = parsed;
        section = null;
      } else if (key === "resolution" && val) {
        const parsed = Number.parseFloat(val);
        if (Number.isFinite(parsed)) resolution = parsed;
        section = null;
      } else if (key === "tempos" || key === "tracks" || key === "voice_parts" || key === "voiceParts") {
        section = key === "voiceParts" ? "voice_parts" : key;
      } else {
        section = null;
      }
      continue;
    }

    if (section === "tempos") {
      if (stripped.startsWith("- ")) {
        flushTempo();
        curTempo = {};
        stripped = stripped.slice(2).trim();
      }
      const ci = stripped.indexOf(":");
      if (curTempo && ci >= 0) {
        const k = stripped.slice(0, ci).trim();
        const v = Number.parseFloat(unquoteYamlScalar(stripped.slice(ci + 1)));
        if ((k === "position" || k === "bpm") && Number.isFinite(v)) curTempo[k] = v;
      }
      continue;
    }

    if (section === "tracks") {
      if (stripped.startsWith("- ")) {
        curTrackIdx += 1;
        if (!trackNames.has(curTrackIdx)) trackNames.set(curTrackIdx, `Track ${curTrackIdx + 1}`);
        stripped = stripped.slice(2).trim();
      }
      const ci = stripped.indexOf(":");
      if (curTrackIdx >= 0 && ci >= 0) {
        const k = stripped.slice(0, ci).trim();
        const v = unquoteYamlScalar(stripped.slice(ci + 1));
        if ((k === "track_name" || k === "trackName" || k === "singer") && v) {
          if (k !== "singer" || (trackNames.get(curTrackIdx) ?? "").startsWith("Track ")) {
            trackNames.set(curTrackIdx, v);
          }
        }
      }
      continue;
    }

    if (section === "voice_parts") {
      if (stripped.startsWith("- ") && (partIndent === null || indent === partIndent)) {
        partIndent = indent;
        flushPart();
        curPart = { trackNo: 0, position: 0, name: "", notes: [] };
        stripped = stripped.slice(2).trim();
      }
      if (!curPart) continue;

      const pFieldMax = (partIndent ?? 0) + 2;
      if (indent <= pFieldMax && !stripped.startsWith("- ") && stripped.includes(":")) {
        const ci = stripped.indexOf(":");
        const k = stripped.slice(0, ci).trim();
        const v = stripped.slice(ci + 1).trim();
        if (k === "notes") {
          inNotes = true;
          notesIndent = indent;
          noteIndent = null;
          inOverrides = false;
          subblockIndent = null;
          continue;
        }
        if (k === "curves" || k === "masked_curves" || k === "maskedCurves") {
          flushNote(); inNotes = false; inOverrides = false; continue;
        }
        if (!inNotes) {
          if (k === "track_no" || k === "trackNo") {
            const n = Number.parseInt(unquoteYamlScalar(v), 10);
            if (Number.isFinite(n)) curPart.trackNo = n;
          } else if (k === "position") {
            const n = Number.parseFloat(unquoteYamlScalar(v));
            if (Number.isFinite(n)) curPart.position = n;
          } else if (k === "name") {
            curPart.name = unquoteYamlScalar(v);
          }
          continue;
        }
      }

      if (inNotes) {
        if (subblockIndent !== null && indent <= subblockIndent) subblockIndent = null;
        if (inOverrides && overridesIndent !== null && indent <= overridesIndent && !(indent === overridesIndent && stripped.startsWith("- "))) {
          flushOverride();
          inOverrides = false;
          overridesIndent = null;
        }
        const isNewNote = stripped.startsWith("- ") && (
          (noteIndent === null && indent >= (notesIndent ?? 0)) ||
          (noteIndent !== null && indent === noteIndent)
        );
        if (isNewNote) {
          noteIndent = indent;
          flushNote();
          curNote = { position: 0, duration: 0, lyric: "", tone: 60, overrides: [] };
          stripped = stripped.slice(2).trim();
        }
        if (!curNote) continue;
        if (subblockIndent !== null) continue;
        const nFieldIndent = (noteIndent ?? 0) + 2;
        if (indent >= nFieldIndent && (stripped.startsWith("phoneme_overrides:") || stripped.startsWith("phonemeOverrides:"))) {
          inOverrides = true;
          overridesIndent = indent;
          continue;
        }
        if (indent >= nFieldIndent && /^(pitch|vibrato|phoneme_expressions|phonemeExpressions):/.test(stripped)) {
          flushOverride();
          inOverrides = false;
          overridesIndent = null;
          if (stripped.endsWith(":")) subblockIndent = indent;
          continue;
        }
        if (inOverrides) {
          if (stripped.startsWith("- ")) {
            flushOverride();
            curOverride = {};
            stripped = stripped.slice(2).trim();
          }
          const ci = stripped.indexOf(":");
          if (curOverride && ci >= 0 && stripped.slice(0, ci).trim() === "phoneme") {
            curOverride.phoneme = unquoteYamlScalar(stripped.slice(ci + 1));
          }
          continue;
        }
        if (indent <= nFieldIndent && stripped.includes(":")) {
          const ci = stripped.indexOf(":");
          const k = stripped.slice(0, ci).trim();
          const v = unquoteYamlScalar(stripped.slice(ci + 1));
          if (k === "position") { const n = Number.parseFloat(v); if (Number.isFinite(n)) curNote.position = n; }
          else if (k === "duration") { const n = Number.parseFloat(v); if (Number.isFinite(n)) curNote.duration = n; }
          else if (k === "lyric") curNote.lyric = v;
          else if (k === "tone") { const n = Number.parseInt(v, 10); if (Number.isFinite(n)) curNote.tone = n; }
        }
      }
    }
  }
  flushTempo();
  flushPart();

  if (tempos.length === 0) tempos.push([0, legacyBpm]);
  const anchors = buildTempoMap(tempos, resolution);
  const trackNotes = new Map<number, ScoreNote[]>();

  for (const part of rawParts) {
    if (part.name && !trackNames.has(part.trackNo)) trackNames.set(part.trackNo, part.name);
    let bucket = trackNotes.get(part.trackNo);
    if (!bucket) { bucket = []; trackNotes.set(part.trackNo, bucket); }
    for (const n of part.notes) {
      if (n.duration <= 0) continue;
      const sTick = part.position + n.position;
      const eTick = sTick + n.duration;
      bucket.push({
        startSec: unitToSec(sTick, anchors, resolution),
        endSec: unitToSec(eTick, anchors, resolution),
        lyric: n.lyric,
        phonemes: n.overrides.join(" "),
        pitch: n.tone,
      });
    }
  }

  const { selected, tracks } = selectTrackIndex(trackNotes, trackNames, track);
  return notesToTimeline(trackNotes.get(selected) ?? [], {
    formatName: "ustx",
    sourceName,
    tracks,
    selectedTrack: selected,
  });
}

export function parseSvp(text: string, sourceName = "score.svp", track?: number | string): ScoreTimeline {
  const doc = JSON.parse(text) as Record<string, unknown>;
  const timeObj = (doc.time ?? {}) as Record<string, unknown>;
  const rawTempos = Array.isArray(timeObj.tempo) ? timeObj.tempo : [];
  const tempos: Array<[number, number]> = rawTempos
    .filter((t): t is Record<string, unknown> => typeof t === "object" && t !== null)
    .map((t) => [Number(t.position ?? 0), Number(t.bpm ?? 120)]);
  const anchors = buildTempoMap(tempos, SVP_BLICKS_PER_QUARTER);

  const libraryGroups = new Map<string, Array<Record<string, unknown>>>();
  if (Array.isArray(doc.library)) {
    for (const grp of doc.library) {
      if (grp && typeof grp === "object" && typeof (grp as Record<string, unknown>).uuid === "string") {
        const g = grp as Record<string, unknown>;
        libraryGroups.set(String(g.uuid), Array.isArray(g.notes) ? (g.notes as Array<Record<string, unknown>>) : []);
      }
    }
  }

  const trackNotes = new Map<number, ScoreNote[]>();
  const trackNames = new Map<number, string>();
  const rawTracks = Array.isArray(doc.tracks) ? doc.tracks : [];
  rawTracks.forEach((tr, idx) => {
    if (!tr || typeof tr !== "object") return;
    const tObj = tr as Record<string, unknown>;
    trackNames.set(idx, String(tObj.name || `Track ${idx + 1}`));
    const bucket: ScoreNote[] = [];
    trackNotes.set(idx, bucket);

    const ingest = (notesList: unknown, blickOffset: number) => {
      if (!Array.isArray(notesList)) return;
      for (const n of notesList) {
        if (!n || typeof n !== "object") continue;
        const no = n as Record<string, unknown>;
        const durB = Number(no.duration ?? 0);
        if (!Number.isFinite(durB) || durB <= 0) continue;
        const onsetB = blickOffset + Number(no.onset ?? 0);
        bucket.push({
          startSec: unitToSec(onsetB, anchors, SVP_BLICKS_PER_QUARTER),
          endSec: unitToSec(onsetB + durB, anchors, SVP_BLICKS_PER_QUARTER),
          lyric: String(no.lyrics ?? ""),
          phonemes: String(no.phonemes ?? ""),
          pitch: Number(no.pitch ?? 60),
        });
      }
    };

    const mainRef = (tObj.mainRef ?? {}) as Record<string, unknown>;
    const mainOffset = Number(mainRef.blickOffset ?? 0);
    const mainGroup = tObj.mainGroup as Record<string, unknown> | undefined;
    if (mainGroup && typeof mainGroup === "object") ingest(mainGroup.notes, mainOffset);
    if (Array.isArray(tObj.groups)) {
      for (const ref of tObj.groups) {
        if (!ref || typeof ref !== "object") continue;
        const ro = ref as Record<string, unknown>;
        const gid = String(ro.groupID ?? "");
        const libNotes = libraryGroups.get(gid);
        if (libNotes) ingest(libNotes, Number(ro.blickOffset ?? 0));
      }
    }
  });

  const { selected, tracks } = selectTrackIndex(trackNotes, trackNames, track);
  return notesToTimeline(trackNotes.get(selected) ?? [], {
    formatName: "svp",
    sourceName,
    tracks,
    selectedTrack: selected,
  });
}

export function parseUst(text: string, sourceName = "score.ust"): ScoreTimeline {
  let bpm = 120;
  const sections: Array<[string, Record<string, string>]> = [];
  let curSecName = "";
  let curKv: Record<string, string> = {};

  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith("[") && line.endsWith("]")) {
      if (curSecName) sections.push([curSecName, curKv]);
      curSecName = line.slice(1, -1).trim();
      curKv = {};
    } else {
      const eq = line.indexOf("=");
      if (eq >= 0) curKv[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
    }
  }
  if (curSecName) sections.push([curSecName, curKv]);

  const notes: ScoreNote[] = [];
  let curSec = 0;
  for (const [secName, kv] of sections) {
    if (secName.toUpperCase() === "#SETTING") {
      if (kv.Tempo) {
        const parsed = Number.parseFloat(kv.Tempo.replace(",", "."));
        if (Number.isFinite(parsed) && parsed > 0) bpm = parsed;
      }
      continue;
    }
    if (!/^#\d+$/.test(secName)) continue;
    if (kv.Tempo) {
      const parsed = Number.parseFloat(kv.Tempo.replace(",", "."));
      if (Number.isFinite(parsed) && parsed > 0) bpm = parsed;
    }
    const len = Number.parseFloat(kv.Length ?? "0");
    if (!Number.isFinite(len) || len <= 0) continue;
    const durSec = (len / DEFAULT_TICKS_PER_QUARTER) * (60 / bpm);
    notes.push({
      startSec: curSec,
      endSec: curSec + durSec,
      lyric: kv.Lyric ?? "",
      phonemes: "",
      pitch: Number.parseInt(kv.NoteNum ?? "60", 10) || 60,
    });
    curSec += durSec;
  }

  return notesToTimeline(notes, {
    formatName: "ust",
    sourceName,
    tracks: [{ index: 0, name: "Track 1", noteCount: notes.length }],
    selectedTrack: 0,
  });
}

function xmlDecode(s: string): string {
  return s
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, "&")
    .trim();
}

function matchTagBlocks(xml: string, tagNames: readonly string[]): string[] {
  const pat = new RegExp(`<(?:[\\w-]+:)?(?:${tagNames.join("|")})(?:\\s[^>]*)?>([\\s\\S]*?)<\\/(?:[\\w-]+:)?(?:${tagNames.join("|")})>`, "g");
  const out: string[] = [];
  let m: RegExpExecArray | null;
  while ((m = pat.exec(xml)) !== null) out.push(m[1]!);
  return out;
}

function matchFirstTagText(xml: string, tagNames: readonly string[]): string {
  const blocks = matchTagBlocks(xml, tagNames);
  return blocks.length > 0 ? xmlDecode(blocks[0]!) : "";
}

export function parseVsqx(text: string, sourceName = "score.vsqx", track?: number | string): ScoreTimeline {
  let resolution = DEFAULT_TICKS_PER_QUARTER;
  const tempos: Array<[number, number]> = [];
  const masterBlocks = matchTagBlocks(text, ["masterTrack"]);
  if (masterBlocks.length > 0) {
    const mt = masterBlocks[0]!;
    const resStr = matchFirstTagText(mt, ["resolution"]);
    if (resStr) {
      const parsed = Number.parseFloat(resStr);
      if (Number.isFinite(parsed) && parsed > 0) resolution = parsed;
    }
    for (const tb of matchTagBlocks(mt, ["tempo"])) {
      const pos = Number.parseFloat(matchFirstTagText(tb, ["posTick", "t"]) || "0");
      const rawBpm = Number.parseFloat(matchFirstTagText(tb, ["bpm", "v"]) || "0");
      if (Number.isFinite(rawBpm) && rawBpm > 0) {
        tempos.push([pos, rawBpm > 1000 ? rawBpm / 100 : rawBpm]);
      }
    }
  }
  const anchors = buildTempoMap(tempos, resolution);

  const trackNotes = new Map<number, ScoreNote[]>();
  const trackNames = new Map<number, string>();
  const vsTracks = matchTagBlocks(text, ["vsTrack"]);
  vsTracks.forEach((trXml, vsIdx) => {
    const tNoStr = matchFirstTagText(trXml, ["vsTrackNo", "tNo"]);
    const tIdx = /^\d+$/.test(tNoStr) ? Number.parseInt(tNoStr, 10) : vsIdx;
    const tName = matchFirstTagText(trXml, ["trackName", "name"]) || `Track ${tIdx + 1}`;
    trackNames.set(tIdx, tName);
    const bucket: ScoreNote[] = [];
    trackNotes.set(tIdx, bucket);

    for (const partXml of matchTagBlocks(trXml, ["musicalPart", "vsPart"])) {
      const headXml = partXml.split(/<(?:[\w-]+:)?note[\s>]/)[0] ?? partXml;
      const pPos = Number.parseFloat(matchFirstTagText(headXml, ["posTick", "t"]) || "0");
      for (const noteXml of matchTagBlocks(partXml, ["note"])) {
        const nPos = pPos + Number.parseFloat(matchFirstTagText(noteXml, ["posTick", "t"]) || "0");
        const nDur = Number.parseFloat(matchFirstTagText(noteXml, ["durTick", "dur"]) || "0");
        if (!Number.isFinite(nDur) || nDur <= 0) continue;
        bucket.push({
          startSec: unitToSec(nPos, anchors, resolution),
          endSec: unitToSec(nPos + nDur, anchors, resolution),
          lyric: matchFirstTagText(noteXml, ["lyric", "y"]),
          phonemes: matchFirstTagText(noteXml, ["phnms", "p"]),
          pitch: Number.parseInt(matchFirstTagText(noteXml, ["noteNum", "n"]) || "60", 10) || 60,
        });
      }
    }
  });

  const { selected, tracks } = selectTrackIndex(trackNotes, trackNames, track);
  return notesToTimeline(trackNotes.get(selected) ?? [], {
    formatName: "vsqx",
    sourceName,
    tracks,
    selectedTrack: selected,
  });
}

function extractHtsCenterPhoneme(label: string): string {
  const m = /-([^+/\s]+)\+/.exec(label.trim());
  if (m) return m[1]!;
  return label.trim().split("/")[0]!;
}

export function parseLab(text: string, sourceName = "score.lab"): ScoreTimeline {
  const notes: ScoreNote[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    if (parts.length < 3) continue;
    const sRaw = parts[0]!;
    const eRaw = parts[1]!;
    const ph = extractHtsCenterPhoneme(parts[2]!);
    const isFloat = sRaw.includes(".") || eRaw.includes(".");
    const sVal = Number.parseFloat(sRaw);
    const eVal = Number.parseFloat(eRaw);
    if (!Number.isFinite(sVal) || !Number.isFinite(eVal)) continue;
    const scale = !isFloat && (eVal >= 10_000 || sVal >= 10_000) ? 10_000_000 : 1;
    const startSec = sVal / scale;
    const endSec = eVal / scale;
    if (endSec > startSec) {
      notes.push({ startSec, endSec, lyric: ph, phonemes: ph, pitch: 60 });
    }
  }
  return notesToTimeline(notes, {
    formatName: "lab",
    sourceName,
    tracks: [{ index: 0, name: "Labels", noteCount: notes.length }],
    selectedTrack: 0,
    maxOnsetSec: 0,
    maxCodaSec: 0,
  });
}

export function parseScoreText(text: string, filename: string, track?: number | string): ScoreTimeline {
  const low = filename.toLowerCase();
  if (low.endsWith(".ustx")) return parseUstx(text, filename, track);
  if (low.endsWith(".svp")) return parseSvp(text, filename, track);
  if (low.endsWith(".ust")) return parseUst(text, filename);
  if (low.endsWith(".vsqx")) return parseVsqx(text, filename, track);
  if (low.endsWith(".lab")) return parseLab(text, filename);
  throw new Error(`Unsupported vocal score format for ${filename}`);
}
