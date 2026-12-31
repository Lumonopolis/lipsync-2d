import { describe, expect, it } from "vitest";
import {
  F_MAX,
  F_MIN,
  HOP_LENGTH,
  N_FFT,
  N_FREQ_BINS,
  N_MELS,
  OCULUS_VISEMES,
  RHUBARB_SHAPES,
  SAMPLE_RATE,
  WIN_LENGTH,
  LogMelExtractor,
  Radix2PowerFFT,
  StreamingMelExtractor,
  StreamingResampler,
  createHannWindow,
  createSlaneyMelFilterbank,
  computeVocalGateClosed,
  decodeAnimeCues,
  decodeOpenness3Cues,
  decodeOpenness4Cues,
  decodeRhubarbCues,
  decodeVisemeCues,
  viseme15ProbsToAnime6,
  viseme15ProbsToOpenness3,
  viseme15ProbsToOpenness4,
  hzToMelSlaney,
  melToHzSlaney,
  mergeCueWithNeighbor,
  moveCueBoundary,
  resampleTo16kMono,
  setCueShape,
  snapTimeToFps,
  splitCueAtTime,
  toAfterEffectsJsx,
  toBlenderPython,
  toGodotTres,
  toLive2DJson,
  toLive2DMotion3Json,
  toMohoDat,
  toPsdToolkitLab,
  toRhubarbJson,
  toRhubarbTsv,
  toRhubarbXml,
  toSpineJson,
  toUnityAnim,
  tryDecodeWavPcm,
  cuesToAnimeVowels,
  cuesToOpenness,
  parseLab,
  parseScoreText,
  parseSvp,
  parseUst,
  parseUstx,
  parseVsqx,
  type FramePrediction,
} from "../src/index.js";

describe("Slaney Mel filterbank & STFT frontend", () => {
  it("inverts Slaney Hz <-> Mel cleanly across linear and log regions", () => {
    for (const hz of [64, 250, 500, 999, 1000, 1001, 2400, 4800, 7800]) {
      const m = hzToMelSlaney(hz);
      const back = melToHzSlaney(m);
      expect(Math.abs(back - hz)).toBeLessThan(1e-6);
    }
  });

  it("constructs a non-negative 80x257 Slaney Mel filterbank bounded to 64-7800 Hz", () => {
    const bank = createSlaneyMelFilterbank(SAMPLE_RATE, N_FFT, N_MELS, F_MIN, F_MAX);
    expect(bank.length).toBe(N_MELS * N_FREQ_BINS);

    for (let m = 0; m < N_MELS; m++) {
      let rowSum = 0;
      let nonZeroCount = 0;
      for (let k = 0; k < N_FREQ_BINS; k++) {
        const w = bank[m * N_FREQ_BINS + k]!;
        expect(w).toBeGreaterThanOrEqual(0);
        if (w > 0) {
          nonZeroCount++;
          const freq = (k * SAMPLE_RATE) / N_FFT;
          expect(freq).toBeGreaterThanOrEqual(F_MIN);
          expect(freq).toBeLessThanOrEqual(F_MAX);
        }
        rowSum += w;
      }
      expect(nonZeroCount).toBeGreaterThanOrEqual(1);
      expect(rowSum).toBeGreaterThan(0);
    }
  });

  it("computes exact Parseval energy in Radix2PowerFFT", () => {
    const fft = new Radix2PowerFFT(N_FFT);
    const frame = new Float32Array(N_FFT);
    let timeEnergy = 0;
    for (let n = 0; n < WIN_LENGTH; n++) {
      const val = Math.sin((2 * Math.PI * 440 * n) / SAMPLE_RATE) * 0.5;
      frame[n] = val;
      timeEnergy += val * val;
    }
    const power = new Float32Array(N_FREQ_BINS);
    fft.computePowerSpectrum(frame, power);

    // Sum two-sided energy: DC + Nyquist once, interior bins twice.
    let freqEnergy = power[0]! + power[N_FREQ_BINS - 1]!;
    for (let k = 1; k < N_FREQ_BINS - 1; k++) {
      freqEnergy += 2 * power[k]!;
    }
    freqEnergy /= N_FFT;

    expect(Math.abs(freqEnergy - timeEnergy)).toBeLessThan(1e-4);
  });

  it("peaks at the expected Mel bin for a 1 kHz sine wave and matches periodic Hann window", () => {
    const win = createHannWindow(WIN_LENGTH);
    expect(win.length).toBe(WIN_LENGTH);
    expect(win[0]).toBeCloseTo(0, 6);
    expect(win[WIN_LENGTH / 2]).toBeCloseTo(1, 6);

    const pcm = new Float32Array(SAMPLE_RATE);
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = Math.sin((2 * Math.PI * 1000 * i) / SAMPLE_RATE);
    }

    const extractor = new LogMelExtractor();
    const res = extractor.extract(pcm, { causal: true, standardize: "none" });
    expect(res.bins).toBe(N_MELS);
    expect(res.frames).toBe(Math.floor(SAMPLE_RATE / HOP_LENGTH));

    // Check center frame peak bin corresponds to ~1000 Hz.
    const midFrame = Math.floor(res.frames / 2);
    let peakBin = 0;
    let peakVal = -Infinity;
    for (let m = 0; m < N_MELS; m++) {
      const v = res.data[midFrame * N_MELS + m]!;
      if (v > peakVal) {
        peakVal = v;
        peakBin = m;
      }
    }
    const melMin = hzToMelSlaney(F_MIN);
    const melMax = hzToMelSlaney(F_MAX);
    const expectedBin = Math.round(((hzToMelSlaney(1000) - melMin) / (melMax - melMin)) * (N_MELS + 1)) - 1;
    expect(Math.abs(peakBin - expectedBin)).toBeLessThanOrEqual(1);
  });

  it("downmixes stereo 48 kHz audio to 16 kHz mono and matches offline causal Mel frame-for-frame when streaming", () => {
    const sr = 48000;
    const len = sr;
    const left = new Float32Array(len);
    const right = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      left[i] = Math.sin((2 * Math.PI * 500 * i) / sr);
      right[i] = left[i]!;
    }
    const mono16k = resampleTo16kMono([left, right], sr, SAMPLE_RATE);
    expect(mono16k.length).toBe(16000);

    const offline = new LogMelExtractor().extract(mono16k, { causal: true, standardize: "fixed" });
    const streaming = new StreamingMelExtractor("fixed");
    const c1 = streaming.push(mono16k.subarray(0, 4000));
    const c2 = streaming.push(mono16k.subarray(4000, 16000));
    expect(c1.frames + c2.frames).toBe(offline.frames);

    const combined = new Float32Array((c1.frames + c2.frames) * N_MELS);
    combined.set(c1.data, 0);
    combined.set(c2.data, c1.data.length);
    for (let i = 0; i < combined.length; i++) {
      expect(Math.abs(combined[i]! - offline.data[i]!)).toBeLessThan(1e-5);
    }

    // Also verify causal EMA mode matches offline causal EMA.
    const offlineCausal = new LogMelExtractor().extract(mono16k, { causal: true, standardize: "causal" });
    const streamingCausal = new StreamingMelExtractor("causal");
    const e1 = streamingCausal.push(mono16k.subarray(0, 4000));
    const e2 = streamingCausal.push(mono16k.subarray(4000, 16000));
    const combinedCausal = new Float32Array((e1.frames + e2.frames) * N_MELS);
    combinedCausal.set(e1.data, 0);
    combinedCausal.set(e2.data, e1.data.length);
    for (let i = 0; i < combinedCausal.length; i++) {
      expect(Math.abs(combinedCausal[i]! - offlineCausal.data[i]!)).toBeLessThan(1e-5);
    }

    // Verify stateful StreamingResampler produces exact sample count without drift across 128-sample 48 kHz quanta.
    const resampler = new StreamingResampler(48000, SAMPLE_RATE);
    let totalOut = 0;
    for (let pos = 0; pos < left.length; pos += 128) {
      totalOut += resampler.push(left.subarray(pos, Math.min(pos + 128, left.length))).length;
    }
    expect(Math.abs(totalOut - SAMPLE_RATE)).toBeLessThanOrEqual(1);
  });
});

describe("Viterbi cue decoder", () => {
  function makeProbs(sequence: Array<[number, number]>, numClasses: number): Float32Array {
    const out = new Float32Array(sequence.length * numClasses);
    for (let t = 0; t < sequence.length; t++) {
      const [dominant, conf] = sequence[t]!;
      const rem = (1 - conf) / (numClasses - 1);
      for (let c = 0; c < numClasses; c++) {
        out[t * numClasses + c] = c === dominant ? conf : rem;
      }
    }
    return out;
  }

  it("eliminates 1-frame jitter, enforces min duration, and guarantees contiguous non-overlapping timestamps", () => {
    // Pattern: X (5 frames), D (4 frames), 1-frame B spike, D (4 frames), X (5 frames)
    const seq: Array<[number, number]> = [
      [0, 0.92], [0, 0.92], [0, 0.92], [0, 0.92], [0, 0.92],
      [4, 0.88], [4, 0.88], [4, 0.88], [4, 0.88],
      [2, 0.70], // 1-frame jitter inside D!
      [4, 0.88], [4, 0.88], [4, 0.88], [4, 0.88],
      [0, 0.94], [0, 0.94], [0, 0.94], [0, 0.94], [0, 0.94],
    ];
    const probs = makeProbs(seq, RHUBARB_SHAPES.length);
    const cues = decodeRhubarbCues(probs, { minDurationFrames: 2, switchPenalty: 1.0 });

    expect(cues.map((c) => c.value)).toEqual(["X", "D", "X"]);
    expect(cues[0]!.start).toBe(0);
    expect(cues[cues.length - 1]!.end).toBeCloseTo(seq.length * 0.02, 4);

    for (let i = 0; i < cues.length; i++) {
      expect(cues[i]!.end).toBeGreaterThan(cues[i]!.start);
      if (i > 0) {
        expect(cues[i]!.start).toBe(cues[i - 1]!.end);
      }
    }
  });

  it("recovers a 60 ms C vowel flanked by B consonants while rejecting 1-frame jitter", () => {
    const n = 18;
    const probs = new Float32Array(n * 9);
    const setFrame = (t: number, vals: Record<number, number>) => {
      let sum = 0;
      for (let c = 0; c < 9; c++) {
        const v = vals[c] ?? 0.01;
        probs[t * 9 + c] = v;
        sum += v;
      }
      for (let c = 0; c < 9; c++) probs[t * 9 + c] = probs[t * 9 + c]! / sum;
    };
    for (let t = 0; t < 3; t++) setFrame(t, { 0: 0.92 });
    for (let t = 3; t < 8; t++) setFrame(t, { 2: 0.82 });
    for (let t = 8; t < 11; t++) setFrame(t, { 3: 0.55, 2: 0.35 });
    for (let t = 11; t < 15; t++) setFrame(t, { 2: 0.82 });
    for (let t = 15; t < 18; t++) setFrame(t, { 0: 0.92 });

    expect(decodeRhubarbCues(probs).map((c) => c.value)).toEqual(["X", "B", "C", "B", "X"]);

    const glitch = new Float32Array(probs);
    for (let t = 8; t < 11; t++) {
      for (let c = 0; c < 9; c++) glitch[t * 9 + c] = probs[4 * 9 + c]!;
    }
    let gsum = 0;
    for (let c = 0; c < 9; c++) {
      const v = c === 3 ? 0.65 : c === 2 ? 0.27 : 0.01;
      glitch[9 * 9 + c] = v;
      gsum += v;
    }
    for (let c = 0; c < 9; c++) glitch[9 * 9 + c] = glitch[9 * 9 + c]! / gsum;
    expect(decodeRhubarbCues(glitch).map((c) => c.value)).toEqual(["X", "B", "X"]);
  });

  it("applies silence-gate hysteresis against weak breath noise during silence", () => {
    const seq: Array<[number, number]> = [
      [0, 0.9], [0, 0.9], [0, 0.9],
      // Weak non-silence frame where sil still has 0.56 prob (below exit speech threshold)
      [0, 0.56], [0, 0.58],
      // Strong speech D
      [4, 0.92], [4, 0.92], [4, 0.92], [4, 0.92],
    ];
    const probs = makeProbs(seq, OCULUS_VISEMES.length);
    const cues = decodeVisemeCues(probs);
    expect(cues[0]!.value).toBe("sil");
    expect(cues[cues.length - 1]!.value).toBe("DD");
  });

  it("suppresses brief BGM blips, backtracks confirmed onsets, and bridges unvoiced dips in computeVocalGateClosed", () => {
    const pv = new Float32Array(44).fill(0.05);
    pv.fill(0.82, 2, 5); // 3-frame false spike < minActiveFrames=7 -> suppressed
    pv[16] = 0.35;       // onset ramp recovered via confirmed-onset backtrack
    pv[17] = 0.55;
    pv.fill(0.85, 18, 24);
    pv.fill(0.08, 24, 26); // 2-frame consonant dip -> bridged by hangover=5
    pv.fill(0.8, 26, 31);

    const closed = computeVocalGateClosed(pv);
    for (let t = 0; t < 14; t++) expect(closed[t]).toBe(1);
    for (let t = 14; t < 31; t++) expect(closed[t]).toBe(0);
    expect(closed[43]).toBe(1);

    const probs = makeProbs(
      Array.from({ length: 44 }, () => [4, 0.92] as [number, number]),
      RHUBARB_SHAPES.length,
    );
    const cues = decodeRhubarbCues(probs, { vocalGateClosed: closed, denoiseStrength: 0 });
    expect(cues.map((c) => c.value)).toEqual(["X", "D", "X"]);
    expect(cues[1]!.start).toBeCloseTo(0.28, 3);
  });
});

describe("Format exporters", () => {
  const sampleCues = [
    { start: 0.0, end: 0.12, value: "X" as const, confidence: 0.95 },
    { start: 0.12, end: 0.28, value: "D" as const, confidence: 0.88 },
    { start: 0.28, end: 0.44, value: "A" as const, confidence: 0.91 },
    { start: 0.44, end: 0.6, value: "X" as const, confidence: 0.96 },
  ];

  const sampleFrames: FramePrediction[] = Array.from({ length: 30 }, (_, i) => {
    const vProbs = new Float32Array(OCULUS_VISEMES.length);
    const rProbs = new Float32Array(RHUBARB_SHAPES.length);
    const active = i >= 6 && i < 14;
    vProbs[active ? 10 : 0] = 0.9;
    rProbs[active ? 4 : 0] = 0.9;
    return {
      time: i * 0.02,
      viseme15Probs: vProbs,
      rhubarb9Probs: rProbs,
      viseme15: active ? "aa" : "sil",
      rhubarb9: active ? "D" : "X",
      mouthCurves: {
        jawOpen: active ? 0.92 : 0.0,
        lipRound: active ? 0.05 : 0.0,
        lipClose: active ? 0.0 : 1.0,
      },
    };
  });

  it("produces 100% Rhubarb schema valid JSON, TSV, and XML", () => {
    const jsonStr = toRhubarbJson(sampleCues, 0.6, "voice & test.wav");
    const parsed = JSON.parse(jsonStr);
    expect(parsed).toEqual({
      metadata: { soundFile: "voice & test.wav", duration: 0.6 },
      mouthCues: [
        { start: 0, end: 0.12, value: "X" },
        { start: 0.12, end: 0.28, value: "D" },
        { start: 0.28, end: 0.44, value: "A" },
        { start: 0.44, end: 0.6, value: "X" },
      ],
    });

    const tsv = toRhubarbTsv(sampleCues);
    expect(tsv).toBe("0.00\tX\n0.12\tD\n0.28\tA\n0.44\tX\n");

    const xml = toRhubarbXml(sampleCues, 0.6, "voice & test.wav");
    expect(xml).toContain('<?xml version="1.0" encoding="utf-8"?>');
    expect(xml).toContain("<soundFile>voice &amp; test.wav</soundFile>");
    expect(xml).toContain("<duration>0.60</duration>");
    expect(xml).toContain('<mouthCue start="0.12" end="0.28">D</mouthCue>');
  });

  it("produces valid Live2D JSON with ParamMouthOpenY, ParamMouthForm, and 15 Oculus visemes", () => {
    const live2d = JSON.parse(toLive2DJson(sampleFrames, 50));
    expect(live2d.fps).toBe(50);
    expect(live2d.frameCount).toBe(30);
    expect(live2d.parameters.ParamMouthOpenY).toHaveLength(30);
    expect(live2d.parameters.ParamMouthForm).toHaveLength(30);
    expect(Object.keys(live2d.visemes)).toEqual([...OCULUS_VISEMES]);
    expect(live2d.parameters.ParamMouthOpenY[8]).toBeCloseTo(0.92, 2);
  });

  it("produces valid Godot 4 Animation .tres resource and runnable Blender Python script", () => {
    const tres = toGodotTres(sampleCues, 0.6);
    expect(tres).toContain('[gd_resource type="Animation" format=3]');
    expect(tres).toContain("length = 0.60");
    expect(tres).toContain('"times": PackedFloat32Array(0, 0.12, 0.28, 0.44)');
    expect(tres).toContain('"values": ["X", "D", "A", "X"]');

    const py = toBlenderPython(sampleCues, 24);
    expect(py).toContain("import bpy");
    expect(py).toContain("FPS = 24");
    expect(py).toContain('obj.keyframe_insert(data_path=data_path, frame=frame)');
    expect(py).toContain("kp.interpolation = 'CONSTANT'");

    const dat = toMohoDat(sampleCues, 24);
    expect(dat.startsWith("MohoSwitch1\n")).toBe(true);
    expect(dat).toContain("1 X\n");
    const datPb = toMohoDat(sampleCues, 24, true);
    expect(datPb).toContain("1 rest\n");
    expect(datPb).toContain("AI\n");
    expect(datPb).toContain("MBP\n");

    const jsx = toAfterEffectsJsx(sampleCues, 24);
    expect(jsx).toContain("app.beginUndoGroup");
    expect(jsx).toContain("KeyframeInterpolationType.HOLD");
    expect(jsx).not.toContain("=>");

    const spine = JSON.parse(toSpineJson(sampleCues));
    expect(spine.skeleton.spine).toMatch(/^4\./);
    expect(spine.animations.lipsync.slots.mouth.attachment).toHaveLength(4);

    const anim = toUnityAnim(sampleCues, sampleFrames, 50);
    expect(anim).toContain("%YAML 1.1");
    expect(anim).toContain("inSlope: Infinity");
    expect(anim).toContain('attribute: "rhubarbViseme"');
    expect(anim).toContain('attribute: "jawOpen"');

    // Hostile strings & ES3 line separators escaped cleanly across Unity, AE, and Blender
    const hostile = 'foo: [bar]\n  m_LoopTime: 1\u2028\u2029"quoted"';
    const hostileUnity = toUnityAnim(sampleCues, [], 24, hostile, hostile);
    expect(hostileUnity).not.toContain("\n  m_LoopTime: 1");
    expect(hostileUnity).toContain('m_Name: "foo: [bar]\\n');

    const hostileAe = toAfterEffectsJsx(sampleCues, 24, hostile);
    expect(hostileAe).not.toContain("\u2028");
    expect(hostileAe).not.toContain("\u2029");
    expect(hostileAe).toContain("\\u2028");
    expect(hostileAe).toContain("layer.source && layer.source.frameRate");

    const hostilePy = toBlenderPython(sampleCues, 24, "MouthRig", 'prop"evil');
    expect(hostilePy).toContain("import json");
    expect(hostilePy).toContain('data_path = f"[{json.dumps(PROP_NAME)}]"');
  });

  it("sanitizes NaN/Inf PCM samples cleanly in robust Mel frontend", () => {
    const extractor = new LogMelExtractor();
    const bad = new Float32Array(1600);
    bad[10] = Number.NaN;
    bad[20] = Number.POSITIVE_INFINITY;
    bad[30] = Number.NEGATIVE_INFINITY;
    const res = extractor.extractRobust(bad, "auto");
    expect(Number.isFinite(res.denoiseStrength)).toBe(true);
    for (let i = 0; i < res.data.length; i++) {
      expect(Number.isFinite(res.data[i]!)).toBe(true);
    }
  });

  it("edits cues cleanly with FPS snapping, boundary dragging, split, and merge", () => {
    expect(snapTimeToFps(0.13, 24)).toBeCloseTo(3 / 24, 3);
    const swapped = setCueShape(sampleCues, 1, "A");
    expect(swapped[1]!.value).toBe("A");

    const moved = moveCueBoundary(swapped, 2, 0.34, 24);
    expect(moved[1]!.end).toBe(moved[2]!.start);
    expect(moved[1]!.end).toBeCloseTo(8 / 24, 3);

    const { cues: split, newIndex } = splitCueAtTime(moved, 0.2, 24);
    expect(split).toHaveLength(5);
    expect(newIndex).toBe(2);
    expect(split[1]!.end).toBe(split[2]!.start);

    const { cues: merged } = mergeCueWithNeighbor(split, 1, "right");
    expect(merged).toHaveLength(4);
    expect(merged[1]!.end).toBe(moved[1]!.end);
  });
});

describe("Vocal synth score parsers, Cubism .motion3.json, PSDToolKit .lab, and anime vowels", () => {
  const sampleUstx = [
    "name: MikuTest",
    "resolution: 480",
    "tempos:",
    "  - position: 0",
    "    bpm: 120",
    "  - position: 960",
    "    bpm: 180",
    "tracks:",
    "  - track_name: Lead Vocal",
    "  - track_name: Harmony",
    "voice_parts:",
    "  - name: Chorus",
    "    track_no: 0",
    "    position: 480",
    "    notes:",
    "      - position: 0",
    "        duration: 480",
    "        tone: 64",
    '        lyric: "ま"',
    "      - position: 480",
    "        duration: 480",
    "        tone: 66",
    '        lyric: "ー"',
    "      - position: 960",
    "        duration: 240",
    "        tone: 67",
    '        lyric: "a ふぁ"',
    "      - position: 1200",
    "        duration: 240",
    "        tone: 67",
    '        lyric: "R"',
    "      - position: 1440",
    "        duration: 480",
    "        tone: 69",
    '        lyric: "love"',
    "        phoneme_overrides:",
    "          - index: 0",
    '            phoneme: "l"',
    "          - index: 1",
    '            phoneme: "aa"',
    "          - index: 2",
    '            phoneme: "v"',
    "  - name: Harm",
    "    track_no: 1",
    "    position: 0",
    "    notes:",
    "      - position: 0",
    "        duration: 480",
    "        tone: 60",
    '        lyric: "お"',
  ].join("\n");

  const sampleSvp = JSON.stringify({
    version: 1,
    time: {
      tempo: [
        { position: 0, bpm: 120 },
        { position: 1411200000, bpm: 240 },
      ],
    },
    library: [
      {
        uuid: "grp-chorus",
        notes: [{ onset: 0, duration: 705600000, lyrics: "ふぉ", phonemes: "f o", pitch: 67 }],
      },
    ],
    tracks: [
      {
        name: "Kasane Teto",
        mainRef: { blickOffset: 0 },
        mainGroup: {
          notes: [
            { onset: 0, duration: 705600000, lyrics: "ぱ", phonemes: "", pitch: 62 },
            { onset: 705600000, duration: 705600000, lyrics: "-", phonemes: "", pitch: 64 },
          ],
        },
        groups: [{ groupID: "grp-chorus", blickOffset: 1411200000 }],
      },
    ],
  });

  const sampleUst = [
    "[#SETTING]",
    "Tempo=120.00",
    "[#0000]",
    "Length=480",
    "Lyric=R",
    "[#0001]",
    "Length=480",
    "Lyric=a ま",
    "[#0002]",
    "Length=480",
    "Lyric=-",
    "Tempo=240.00",
    "[#0003]",
    "Length=480",
    "Lyric=ふ",
  ].join("\n");

  const sampleVsqx = `<?xml version="1.0" encoding="UTF-8"?>
<vsq4 xmlns="http://www.yamaha.co.jp/vocaloid/schema/vsq4/">
  <masterTrack><resolution>480</resolution><tempo><t>0</t><v>12000</v></tempo></masterTrack>
  <vsTrack><tNo>0</tNo><name>Miku</name><vsPart><t>480</t>
    <note><t>0</t><dur>480</dur><n>64</n><y>み</y><p>m' i</p></note>
    <note><t>480</t><dur>480</dur><n>65</n><y>く</y><p>k M</p></note>
  </vsPart></vsTrack>
</vsq4>`;

  const sampleLab = [
    "0 2000000 pau",
    "2000000 3000000 xx^pau-m+a=k/A:0",
    "3000000 8000000 pau^m-a+k=u/A:0",
    "8000000 10000000 m^a-f+u=pau/A:0",
    "10000000 15000000 a^f-u+pau=xx/A:0",
  ].join("\n");

  it("parses .ustx, .svp, .ust, .vsqx, and .lab identically to Python", () => {
    const tlUstx = parseUstx(sampleUstx, "miku.ustx");
    expect(tlUstx.selectedTrack).toBe(0);
    expect(tlUstx.tracks).toHaveLength(2);
    expect(tlUstx.rhubarbCues.slice(0, 3).map((c) => c.value)).toEqual(["X", "A", "D"]);
    expect(tlUstx.rhubarbCues[2]!.end).toBeCloseTo(1 + 1 / 3, 2);
    expect(tlUstx.rhubarbCues[tlUstx.rhubarbCues.length - 1]!.value).toBe("G");
    expect(parseUstx(sampleUstx, "miku.ustx", "Harmony").rhubarbCues.map((c) => c.value)).toEqual(["E"]);

    const tlSvp = parseSvp(sampleSvp, "teto.svp");
    expect(tlSvp.rhubarbCues.map((c) => c.value)).toEqual(["A", "D", "G", "E"]);
    expect(tlSvp.duration).toBeCloseTo(1.25, 3);

    const tlUst = parseUst(sampleUst, "song.ust");
    expect(tlUst.rhubarbCues.map((c) => c.value)).toEqual(["X", "A", "D", "G", "F"]);
    expect(tlUst.duration).toBeCloseTo(1.5, 3);

    const tlVsqx = parseVsqx(sampleVsqx, "miku.vsqx");
    expect(tlVsqx.rhubarbCues.map((c) => c.value)).toEqual(["X", "A", "B", "F"]);
    expect(tlVsqx.duration).toBeCloseTo(1.5, 3);

    const tlLab = parseLab(sampleLab, "take.lab");
    expect(tlLab.rhubarbCues.map((c) => c.value)).toEqual(["X", "A", "D", "G", "F"]);
    expect(parseScoreText(sampleSvp, "song.svp").duration).toBeCloseTo(1.25, 3);

    // Real OpenUtau (YamlDotNet) 0-indent dashes + nested pitch.data items
    const realOpenUtauUstx = [
      'name: RealOpenUtau',
      'ustx_version: "0.10"',
      'tempos:',
      '- position: 0',
      '  bpm: 146',
      'tracks:',
      '- id: t1',
      '  track_name: Lead',
      'voice_parts:',
      '- duration: 1920',
      '  track_no: 0',
      '  position: 0',
      '  notes:',
      '  - position: 0',
      '    duration: 480',
      '    tone: 69',
      '    lyric: さ',
      '    pitch:',
      '      data:',
      '      - {x: -40, y: -80, shape: io}',
      '  - position: 480',
      '    duration: 480',
      '    tone: 71',
      '    lyric: び',
    ].join("\n");
    const tlReal = parseUstx(realOpenUtauUstx, "real.ustx");
    expect(tlReal.notes).toHaveLength(2);
    expect(tlReal.rhubarbCues.some((c) => c.value === "A")).toBe(true);
    expect(tlReal.rhubarbCues.some((c) => c.value === "D")).toBe(true);
  });

  it("exports spec-compliant Live2D .motion3.json, PSDToolKit .lab, and 5-vowel anime presets", () => {
    const tl = parseSvp(sampleSvp);
    const m3 = JSON.parse(toLive2DMotion3Json(tl.frames, tl.rhubarbCues, 30));
    expect(m3.Version).toBe(3);
    expect(m3.Meta.CurveCount).toBe(3);
    expect(m3.Curves.map((c: { Id: string }) => c.Id)).toEqual(["LipSync", "ParamMouthOpenY", "ParamMouthForm"]);
    expect(m3.Meta.UserDataCount).toBe(tl.rhubarbCues.length);
    let totalSegs = 0;
    let totalPts = 0;
    for (const c of m3.Curves as Array<{ Segments: number[] }>) {
      let idx = 2;
      totalPts += 1;
      while (idx < c.Segments.length) {
        expect(c.Segments[idx]).toBe(0);
        totalSegs += 1;
        totalPts += 1;
        idx += 3;
      }
      expect(idx).toBe(c.Segments.length);
    }
    expect(totalSegs).toBe(m3.Meta.TotalSegmentCount);
    expect(totalPts).toBe(m3.Meta.TotalPointCount);

    const lab = toPsdToolkitLab(tl.rhubarbCues);
    expect(lab.split("\n")[0]).toMatch(/^\d+ \d+ pau$/);
    expect(lab).toContain(" a\n");
    expect(lab).toContain(" o\n");

    expect(cuesToAnimeVowels(tl.rhubarbCues).map((c) => c.value)).toEqual(["N", "a", "u", "o"]);
    expect(toMohoDat(tl.rhubarbCues, 24, false, "anime")).toContain("1 N\n");
    expect(toAfterEffectsJsx(tl.rhubarbCues, 24, "Mouth", true, "anime")).toContain("6-frame anime mouth");

    const m3Vowels = JSON.parse(toLive2DMotion3Json(tl.frames, tl.rhubarbCues, 30, true, true));
    expect(m3Vowels.Meta.CurveCount).toBe(8);
    expect(m3Vowels.Curves.map((c: { Id: string }) => c.Id)).toEqual([
      "LipSync",
      "ParamMouthOpenY",
      "ParamMouthForm",
      "ParamA",
      "ParamI",
      "ParamU",
      "ParamE",
      "ParamO",
    ]);

    const flat15 = new Float32Array(tl.frames.length * 15);
    tl.frames.forEach((f, idx) => flat15.set(f.viseme15Probs, idx * 15));
    const p6 = viseme15ProbsToAnime6(flat15);
    expect(p6.length).toBe(tl.frames.length * 6);
    const directAnime = decodeAnimeCues(flat15, { totalDurationSec: tl.duration });
    expect(directAnime.some((c) => c.value === "a")).toBe(true);
    expect(directAnime.some((c) => c.value === "o")).toBe(true);
    const directKana = decodeAnimeCues(flat15, { kana: true, totalDurationSec: tl.duration });
    expect(directKana.some((c) => c.value === "あ")).toBe(true);
  });

  it("preserves sustained vowels in short vocal-dense excerpts while suppressing pure tonal BGM", () => {
    const extractor = new LogMelExtractor();
    const sr = 16000;
    const nV = Math.floor(1.8 * sr);
    const nB = Math.floor(0.15 * sr);
    const shortSing = new Float32Array(2 * nB + 2 * nV);
    for (let seg = 0; seg < 2; seg++) {
      const base = seg * (nB + nV) + nB;
      for (let i = 0; i < nV; i++) {
        const t = i / sr;
        shortSing[base + i] = 0.3 * Math.sin(2 * Math.PI * 520 * t) + 0.12 * Math.sin(2 * Math.PI * 2600 * t);
      }
    }
    const autoRes = extractor.extractRobust(shortSing, "auto", "fixed");
    expect(autoRes.denoiseStrength).toBe(0);
    expect(Array.from(autoRes.hardNonSpeech).reduce((a, b) => a + b, 0)).toBe(0);

    const onRes = extractor.extractRobust(shortSing, "on", "fixed");
    let vowelMuted = 0;
    for (let f = 25; f < 80; f++) vowelMuted += onRes.hardNonSpeech[f]!;
    expect(vowelMuted).toBe(0);

    const fluteBgm = new Float32Array(3 * sr);
    for (let i = 0; i < fluteBgm.length; i++) {
      const t = i / sr;
      fluteBgm[i] = 0.35 * Math.sin(2 * Math.PI * 784 * t) + 0.07 * Math.sin(2 * Math.PI * 1568 * t);
    }
    const bgmRes = extractor.extractRobust(fluteBgm, "auto", "fixed");
    expect(bgmRes.denoiseStrength).toBe(1);
    const bgmMutedFrac = Array.from(bgmRes.hardNonSpeech).reduce((a, b) => a + b, 0) / bgmRes.hardNonSpeech.length;
    expect(bgmMutedFrac).toBeGreaterThan(0.9);
  });

  it("decodes Japanese 4-level (閉/小/中/大) and 3-level (閉/半開/開) openness cues and exports cleanly", () => {
    const T = 24;
    const v15 = new Float32Array(T * 15).fill(1e-4);
    const mc = new Float32Array(T * 3);
    for (let t = 0; t < T; t++) {
      const idx = t < 4 ? 0 : t < 9 ? 12 : t < 14 ? 11 : t < 19 ? 10 : t < 20 ? 1 : 0;
      v15[t * 15 + idx] = 0.92;
      let s = 0;
      for (let c = 0; c < 15; c++) s += v15[t * 15 + c]!;
      for (let c = 0; c < 15; c++) v15[t * 15 + c] = v15[t * 15 + c]! / s;
      mc[t * 3] = t < 4 || t >= 19 ? 0 : t < 9 ? 0.3 : t < 14 ? 0.55 : 0.92;
    }

    const p4 = viseme15ProbsToOpenness4(v15, mc);
    const p3 = viseme15ProbsToOpenness3(v15, mc);
    expect(p4.length).toBe(T * 4);
    expect(p3.length).toBe(T * 3);

    const c4 = decodeOpenness4Cues(v15, { mouthCurves: mc });
    const c4Kana = decodeOpenness4Cues(v15, { mouthCurves: mc, kana: true });
    const c3 = decodeOpenness3Cues(v15, { mouthCurves: mc });
    const c3Kana = decodeOpenness3Cues(v15, { mouthCurves: mc, kana: true });
    expect(c4.map((c) => c.value)).toEqual(["closed", "small", "mid", "open", "closed"]);
    expect(c4Kana.map((c) => c.value)).toEqual(["閉", "小", "中", "大", "閉"]);
    expect(c3.map((c) => c.value)).toEqual(["closed", "half", "open", "closed"]);
    expect(c3Kana.map((c) => c.value)).toEqual(["閉", "半開", "開", "閉"]);

    const vgClosed = new Uint8Array(T).fill(1);
    expect(decodeOpenness4Cues(v15, { mouthCurves: mc, vocalGateClosed: vgClosed }).map((c) => c.value)).toEqual([
      "closed",
    ]);

    const rbCues = [
      { start: 0, end: 0.1, value: "X" as const, confidence: 0.9 },
      { start: 0.1, end: 0.2, value: "B" as const, confidence: 0.9 },
      { start: 0.2, end: 0.3, value: "C" as const, confidence: 0.9 },
      { start: 0.3, end: 0.4, value: "D" as const, confidence: 0.9 },
    ];
    expect(cuesToOpenness(rbCues, 4, true).map((c) => c.value)).toEqual(["閉", "小", "中", "大"]);
    expect(cuesToOpenness(rbCues, 3, true).map((c) => c.value)).toEqual(["閉", "半開", "開"]);
    expect(toMohoDat(rbCues, 24, false, "openness4")).toContain("closed\n");
    expect(toMohoDat(rbCues, 24, false, "openness4")).toContain("open\n");
    expect(toAfterEffectsJsx(rbCues, 24, "Mouth", true, "openness4")).toContain("4-frame kuchipaku mouth");
    expect(toAfterEffectsJsx(rbCues, 24, "Mouth", true, "openness3")).toContain("3-frame kuchipaku mouth");
  });

  it("decodes RIFF WAV PCM directly without browser AudioContext resampling drift", () => {
    const sr = 16000;
    const samples = [0, 16384, -16384, 32767, -32768];
    const dataBytes = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
    const dv = new DataView(buf);
    const u8 = new Uint8Array(buf);
    u8.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
    dv.setUint32(4, 36 + dataBytes, true);
    u8.set([0x57, 0x41, 0x56, 0x45], 8); // WAVE
    u8.set([0x66, 0x6d, 0x74, 0x20], 12); // fmt 
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true); // PCM
    dv.setUint16(22, 1, true); // mono
    dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * 2, true);
    dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true);
    u8.set([0x64, 0x61, 0x74, 0x61], 36); // data
    dv.setUint32(40, dataBytes, true);
    samples.forEach((v, i) => dv.setInt16(44 + i * 2, v, true));

    const dec = tryDecodeWavPcm(buf);
    expect(dec).not.toBeNull();
    expect(dec!.sampleRate).toBe(16000);
    expect(dec!.pcm.length).toBe(samples.length);
    expect(dec!.pcm[1]).toBeCloseTo(0.5, 5);
    expect(dec!.pcm[2]).toBeCloseTo(-0.5, 5);
    expect(dec!.pcm[4]).toBeCloseTo(-1.0, 5);

    // Non-WAV bytes return null cleanly so callers fall back to decodeAudioData
    expect(tryDecodeWavPcm(new Uint8Array([0x49, 0x44, 0x33, 0x04, 0, 0, 0, 0, 0, 0, 0, 0]))).toBeNull();
  });
});
