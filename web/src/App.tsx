import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FRAME_DURATION_SEC,
  LipSyncEngine,
  OPENNESS3_TO_RHUBARB,
  OPENNESS4_TO_RHUBARB,
  RHUBARB_SHAPES,
  decodeAnimeCues,
  decodeOpenness3Cues,
  decodeOpenness4Cues,
  isScoreFilename,
  mergeCueWithNeighbor,
  moveCueBoundary,
  parseScoreText,
  setCueShape,
  splitCueAtTime,
  tryDecodeWavPcm,
  type AnalysisResult,
  type DecodedWavPcm,
  type DenoiseMode,
  type FramePrediction,
  type InferenceBackend,
  type LipSyncCue,
  type MouthSetMode,
  type Openness3Level,
  type Openness4Level,
  type RhubarbShape,
  type StreamingMicHandle,
  type TimelineFps,
} from "lipsync-2d-web";
import {
  buildVectorCharacterSvgString,
  type VectorStyle,
} from "./components/CharacterStage.tsx";
import { ExportBar } from "./components/ExportBar.tsx";
import { Timeline } from "./components/Timeline.tsx";
import { LightTable, MouthCards, Curves } from "./components/LightTable.tsx";
import {
  EMPTY_CUSTOM_RIG,
  createDemoSpriteRig,
  fileToDataUrl,
  matchShapeFromFilename,
  type CustomRigConfig,
} from "./utils/customRig.ts";
import { exportPngSequenceZip } from "./utils/pngExport.ts";

const BASE_URL = import.meta.env.BASE_URL ?? "/";
function assetUrl(relPath: string): string {
  return `${BASE_URL.replace(/\/$/, "")}/${relPath.replace(/^\//, "")}`;
}

const DEMO_SAMPLES = [
  { id: "en", label: "EN", title: "English speech demo", url: assetUrl("samples/hello_studio.wav"), file: "hello_studio.wav" },
  { id: "ja", label: "JA", title: "Japanese speech demo", url: assetUrl("samples/ja_demo.wav"), file: "ja_demo.wav" },
  { id: "es", label: "ES", title: "Spanish speech demo", url: assetUrl("samples/es_demo.wav"), file: "es_demo.wav" },
  { id: "sing", label: "Sing", title: "Anime chorus vocal demo — Vocal: CHiAKi (DiffSinger)", url: assetUrl("samples/sing_demo.wav"), file: "sing_demo.wav" },
  { id: "sweep", label: "Sweep", title: "Phoneme sweep demo", url: assetUrl("samples/phoneme_sweep.wav"), file: "phoneme_sweep.wav" },
] as const;

const DEFAULT_SIMD_WASM_URL = assetUrl("wasm/lipsync2d_simd.wasm");
const DEFAULT_LS2D_MODEL_URL = assetUrl("models/lipsync2d.ls2d");
const FALLBACK_HF_LS2D_URL =
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/lipsync_student_q4.ls2d";
const DEFAULT_MODEL_URL = assetUrl("models/lipsync2d.onnx");
const DEFAULT_STREAM_MODEL_URL = assetUrl("models/lipsync2d_stream.onnx");
const FALLBACK_HF_MODEL_URL =
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_offline_fp16.onnx";
const FALLBACK_HF_STREAM_URL =
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_streaming_fp16.onnx";
const ORT_WASM_BASE = `${BASE_URL.replace(/\/$/, "")}/ort/`;

const ANIME_TO_CANONICAL_RHUBARB: Record<string, RhubarbShape> = {
  N: "X",
  a: "D",
  i: "B",
  u: "F",
  e: "C",
  o: "E",
};

function decodeDirectAnimeAsRhubarbCues(res: AnalysisResult): LipSyncCue<RhubarbShape>[] {
  if (res.animeCues && res.animeCues.length > 0) {
    return res.animeCues.map((c) => ({
      start: c.start,
      end: c.end,
      value: ANIME_TO_CANONICAL_RHUBARB[c.value] ?? "X",
      confidence: c.confidence,
    }));
  }
  if (res.frames.length === 0) return cloneCues(res.rhubarbCues);
  const flat15 = new Float32Array(res.frames.length * 15);
  for (let i = 0; i < res.frames.length; i++) {
    flat15.set(res.frames[i]!.viseme15Probs, i * 15);
  }
  const animeCues = decodeAnimeCues(flat15, {
    denoiseStrength: res.denoiseStrength,
    totalDurationSec: res.duration,
  });
  return animeCues.map((c) => ({
    start: c.start,
    end: c.end,
    value: ANIME_TO_CANONICAL_RHUBARB[c.value] ?? "X",
    confidence: c.confidence,
  }));
}

function decodeDirectOpennessAsRhubarbCues(
  res: AnalysisResult,
  levels: 3 | 4,
): LipSyncCue<RhubarbShape>[] {
  const cached = levels === 4 ? res.openness4Cues : res.openness3Cues;
  const toRhubarb = (val: string): RhubarbShape =>
    levels === 4
      ? (OPENNESS4_TO_RHUBARB[val as Openness4Level] ?? "X")
      : (OPENNESS3_TO_RHUBARB[val as Openness3Level] ?? "X");
  if (cached && cached.length > 0) {
    return cached.map((c) => ({
      start: c.start,
      end: c.end,
      value: toRhubarb(c.value),
      confidence: c.confidence,
    }));
  }
  if (res.frames.length === 0) return cloneCues(res.rhubarbCues);
  const flat15 = new Float32Array(res.frames.length * 15);
  const flatCurves = new Float32Array(res.frames.length * 3);
  for (let i = 0; i < res.frames.length; i++) {
    const f = res.frames[i]!;
    flat15.set(f.viseme15Probs, i * 15);
    flatCurves[i * 3] = f.mouthCurves.jawOpen;
    flatCurves[i * 3 + 1] = f.mouthCurves.lipRound;
    flatCurves[i * 3 + 2] = f.mouthCurves.lipClose;
  }
  const oCues =
    levels === 4
      ? decodeOpenness4Cues(flat15, {
          mouthCurves: flatCurves,
          denoiseStrength: res.denoiseStrength,
          totalDurationSec: res.duration,
        })
      : decodeOpenness3Cues(flat15, {
          mouthCurves: flatCurves,
          denoiseStrength: res.denoiseStrength,
          totalDurationSec: res.duration,
        });
  return oCues.map((c) => ({
    start: c.start,
    end: c.end,
    value: toRhubarb(c.value),
    confidence: c.confidence,
  }));
}

function getPresetCues(
  res: AnalysisResult | null,
  mode: MouthSetMode,
  hasAudio: boolean,
): LipSyncCue<RhubarbShape>[] {
  if (!res) return [];
  if (mode === "openness4") return decodeDirectOpennessAsRhubarbCues(res, 4);
  if (mode === "openness3") return decodeDirectOpennessAsRhubarbCues(res, 3);
  return mode === "anime" && hasAudio
    ? decodeDirectAnimeAsRhubarbCues(res)
    : cloneCues(res.rhubarbCues);
}

type ModelStatus = "loading" | "ready" | "missing";

function cloneCues(cues: readonly LipSyncCue<RhubarbShape>[]): LipSyncCue<RhubarbShape>[] {
  return cues.map((c) => ({ ...c }));
}

function cuesDiffer(
  a: readonly LipSyncCue<RhubarbShape>[],
  b: readonly LipSyncCue<RhubarbShape>[] | undefined | null,
): boolean {
  if (!b) return a.length > 0;
  if (a.length !== b.length) return true;
  for (let i = 0; i < a.length; i++) {
    const ca = a[i]!;
    const cb = b[i]!;
    if (ca.value !== cb.value || Math.abs(ca.start - cb.start) > 1e-4 || Math.abs(ca.end - cb.end) > 1e-4) {
      return true;
    }
  }
  return false;
}

function findCueAtTime(cues: readonly LipSyncCue<RhubarbShape>[], time: number): RhubarbShape | null {
  for (let i = 0; i < cues.length; i++) {
    const c = cues[i]!;
    if (time >= c.start && time < c.end) {
      return c.value;
    }
  }
  return cues.length > 0 && time >= cues[cues.length - 1]!.start ? cues[cues.length - 1]!.value : null;
}

function formatTime(sec: number): string {
  return sec.toFixed(2);
}

function downloadBlob(filename: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function App() {
  const engineRef = useRef<LipSyncEngine | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const micHandleRef = useRef<StreamingMicHandle | null>(null);
  const rafRef = useRef<number | null>(null);
  const playStartCtxTimeRef = useRef(0);
  const playStartOffsetRef = useRef(0);
  const lastScrubMsRef = useRef(0);

  const audioFileInputRef = useRef<HTMLInputElement | null>(null);
  const modelFileInputRef = useRef<HTMLInputElement | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus>("loading");
  const [backend, setBackend] = useState<InferenceBackend | null>(null);

  const [audioBuffer, setAudioBuffer] = useState<AudioBuffer | null>(null);
  const [audioFileName, setAudioFileName] = useState<string>("hello_studio.wav");
  const [selectedSampleUrl, setSelectedSampleUrl] = useState<string>(DEMO_SAMPLES[0].url);
  const request = useRef(0);
  const analysisRun = useRef(0);

  const [revision, setRevision] = useState(0);
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [denoiseMode, setDenoiseMode] = useState<DenoiseMode>("auto");
  const [mouthSet, setMouthSet] = useState<MouthSetMode>("rhubarb");
  const mouthSetRef = useRef<MouthSetMode>("rhubarb");

  // Interactive cue editor state (synchronized refs prevent stale closures during drags/shortcuts)
  const [editedCues, setEditedCues] = useState<LipSyncCue<RhubarbShape>[]>([]);
  const [historyPast, setHistoryPast] = useState<LipSyncCue<RhubarbShape>[][]>([]);
  const [historyFuture, setHistoryFuture] = useState<LipSyncCue<RhubarbShape>[][]>([]);
  const [selectedCueIdx, setSelectedCueIdx] = useState<number | null>(null);
  const [isEdited, setIsEdited] = useState(false);
  const [fps, setFps] = useState<TimelineFps>(24);
  const [scrubAudio, setScrubAudio] = useState(true);

  const editedCuesRef = useRef<LipSyncCue<RhubarbShape>[]>([]);
  const baselineCuesRef = useRef<LipSyncCue<RhubarbShape>[]>([]);
  const isEditedRef = useRef(false);
  const historyPastRef = useRef<LipSyncCue<RhubarbShape>[][]>([]);
  const historyFutureRef = useRef<LipSyncCue<RhubarbShape>[][]>([]);
  const boundaryDragStartRef = useRef<LipSyncCue<RhubarbShape>[] | null>(null);
  const fpsRef = useRef<TimelineFps>(24);
  const currentTimeRef = useRef(0);
  const selectedCueIdxRef = useRef<number | null>(null);
  const denoiseModeRef = useRef<DenoiseMode>("auto");
  const analysisRef = useRef<AnalysisResult | null>(null);
  const audioBufferRef = useRef<AudioBuffer | null>(null);
  const analysisPcmRef = useRef<DecodedWavPcm | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const [isMicActive, setIsMicActive] = useState(false);
  const [liveFrame, setLiveFrame] = useState<FramePrediction | null>(null);

  const [vectorStyle, setVectorStyle] = useState<VectorStyle>("editorial");
  const [customRig, setCustomRig] = useState<CustomRigConfig>(() => {
    try {
      return createDemoSpriteRig();
    } catch {
      return EMPTY_CUSTOM_RIG;
    }
  });
  const [lockedShape, setLockedShape] = useState<RhubarbShape | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [note, setNote] = useState("");
  useEffect(() => {
    if (!errorMsg && !note) return;
    const timer = window.setTimeout(() => { setErrorMsg(null); setNote(""); }, 2500);
    return () => window.clearTimeout(timer);
  }, [errorMsg, note]);
  useEffect(() => {
    fpsRef.current = fps;
  }, [fps]);

  useEffect(() => {
    currentTimeRef.current = currentTime;
  }, [currentTime]);

  useEffect(() => {
    selectedCueIdxRef.current = selectedCueIdx;
  }, [selectedCueIdx]);

  useEffect(() => {
    denoiseModeRef.current = denoiseMode;
  }, [denoiseMode]);

  useEffect(() => {
    mouthSetRef.current = mouthSet;
  }, [mouthSet]);

  useEffect(() => {
    analysisRef.current = analysis;
  }, [analysis]);

  useEffect(() => {
    audioBufferRef.current = audioBuffer;
  }, [audioBuffer]);

  const setCueState = useCallback(
    (
      nextCues: LipSyncCue<RhubarbShape>[],
      nextPast: LipSyncCue<RhubarbShape>[][],
      nextFuture: LipSyncCue<RhubarbShape>[][],
      nextBaseline?: LipSyncCue<RhubarbShape>[],
    ) => {
      if (nextBaseline !== undefined) {
        baselineCuesRef.current = cloneCues(nextBaseline);
      }
      editedCuesRef.current = nextCues;
      historyPastRef.current = nextPast;
      historyFutureRef.current = nextFuture;
      setEditedCues(nextCues);
      setHistoryPast(nextPast);
      setHistoryFuture(nextFuture);
      const edited = cuesDiffer(nextCues, baselineCuesRef.current);
      isEditedRef.current = edited;
      setIsEdited(edited);
    },
    [],
  );

  const pushCueEdit = useCallback(
    (nextCues: LipSyncCue<RhubarbShape>[]) => {
      const snap = cloneCues(editedCuesRef.current);
      const nextPast = [...historyPastRef.current.slice(-59), snap];
      setCueState(nextCues, nextPast, []);
    },
    [setCueState],
  );

  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current || audioCtxRef.current.state === "closed") {
      audioCtxRef.current = new AudioContext();
    }
    return audioCtxRef.current;
  }, []);

  const playScrubGrain = useCallback(
    (timeSec: number) => {
      if (!scrubAudio || !audioBufferRef.current) return;
      const nowMs = performance.now();
      if (nowMs - lastScrubMsRef.current < 45) return;
      lastScrubMsRef.current = nowMs;
      try {
        const ctx = getAudioContext();
        if (ctx.state === "suspended") {
          void ctx.resume().catch(() => {});
        }
        const buf = audioBufferRef.current;
        const grainDur = 0.052;
        const startAt = Math.min(Math.max(0, timeSec - 0.012), Math.max(0, buf.duration - grainDur));
        const src = ctx.createBufferSource();
        const gain = ctx.createGain();
        src.buffer = buf;
        const t0 = ctx.currentTime;
        gain.gain.setValueAtTime(0.0001, t0);
        gain.gain.linearRampToValueAtTime(0.55, t0 + 0.008);
        gain.gain.linearRampToValueAtTime(0.0001, t0 + grainDur);
        src.connect(gain);
        gain.connect(ctx.destination);
        src.onended = () => {
          try {
            src.disconnect();
            gain.disconnect();
          } catch {
            // Ignore already-disconnected nodes.
          }
        };
        src.start(t0, startAt, grainDur);
      } catch {
        // Ignore headless / ungestured WebAudio scrub blocks.
      }
    },
    [getAudioContext, scrubAudio],
  );

  const stopPlayback = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (sourceNodeRef.current) {
      try {
        sourceNodeRef.current.onended = null;
        sourceNodeRef.current.stop();
        sourceNodeRef.current.disconnect();
      } catch {
        // Ignore already-stopped source errors.
      }
      sourceNodeRef.current = null;
    }
    setIsPlaying(false);
  }, []);

  const runAnalysis = useCallback(
    async (buf: AudioBuffer, mode: DenoiseMode = denoiseModeRef.current) => {
      const engine = engineRef.current;
      if (!engine || !engine.isLoaded()) {
        analysisRef.current = null;
        setAnalysis(null);
        setCueState([], [], [], []);
        setSelectedCueIdx(null);
        return;
      }
      const run = ++analysisRun.current;
      setIsAnalyzing(true);
      setErrorMsg(null);
      try {
        const rawPcm = analysisPcmRef.current;
        const res = rawPcm
          ? await engine.analyzeAudio(rawPcm.pcm, rawPcm.sampleRate, { denoise: mode })
          : await engine.analyzeAudio(buf, buf.sampleRate, { denoise: mode });
        if (run !== analysisRun.current) return;
        analysisRef.current = res;
        setAnalysis(res);
        setRevision(n => n + 1);
        const initialCues = getPresetCues(res, mouthSetRef.current, true);
        setCueState(initialCues, [], [], initialCues);
        setSelectedCueIdx(null);
      } catch (err) {
        if (run !== analysisRun.current) return;
        setErrorMsg(err instanceof Error ? err.message : String(err));
        analysisRef.current = null;
        setAnalysis(null);
        setCueState([], [], [], []);
        setSelectedCueIdx(null);
      } finally {
        if (run === analysisRun.current) setIsAnalyzing(false);
      }
    },
    [setCueState],
  );

  const loadDefaultModel = useCallback(async () => {
    const engine =
      engineRef.current ??
      new LipSyncEngine({ wasmPaths: ORT_WASM_BASE, simdWasmUrl: DEFAULT_SIMD_WASM_URL });
    engineRef.current = engine;
    setModelStatus("loading");
    const preferLocal =
      typeof window !== "undefined" &&
      new URLSearchParams(window.location.search).get("localModel") === "1";
    const firstUrl = preferLocal ? DEFAULT_MODEL_URL : FALLBACK_HF_MODEL_URL;
    const secondUrl = preferLocal ? FALLBACK_HF_MODEL_URL : DEFAULT_MODEL_URL;
    const firstStream = preferLocal ? DEFAULT_STREAM_MODEL_URL : FALLBACK_HF_STREAM_URL;
    const secondStream = preferLocal ? FALLBACK_HF_STREAM_URL : DEFAULT_STREAM_MODEL_URL;
    try {
      // Load HF-hosted Q4_g64 + VocalGate v4e .ls2d first in production (zero 404 console noise); use ?localModel=1 locally
      const ls2dUrls = preferLocal
        ? [DEFAULT_LS2D_MODEL_URL, FALLBACK_HF_LS2D_URL]
        : [FALLBACK_HF_LS2D_URL, DEFAULT_LS2D_MODEL_URL];
      for (const ls2dUrl of ls2dUrls) {
        try {
          const simdBackend = await engine.loadSimdModel(ls2dUrl, DEFAULT_SIMD_WASM_URL);
          setBackend(simdBackend);
          setModelStatus("ready");
          setErrorMsg(null);
          return;
        } catch {
          // Try next .ls2d source or fall back transparently to ONNX Runtime Web
        }
      }
      let activeBackend: InferenceBackend;
      let streamUrl = firstStream;
      try {
        activeBackend = await engine.loadModel(firstUrl);
      } catch {
        activeBackend = await engine.loadModel(secondUrl);
        streamUrl = secondStream;
      }
      try {
        await engine.loadStreamingModel(streamUrl);
      } catch {
        // Dedicated streaming model is optional.
      }
      setBackend(activeBackend);
      setModelStatus("ready");
      setErrorMsg(null);
    } catch {
      setBackend(null);
      setModelStatus("missing");
    }
  }, []);

  useEffect(() => {
    void loadDefaultModel();
    return () => {
      stopPlayback();
      void micHandleRef.current?.stop();
      void engineRef.current?.disposeSession();
      if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
        void audioCtxRef.current.close().catch(() => {});
      }
    };
  }, [loadDefaultModel, stopPlayback]);

  useEffect(() => {
    if (modelStatus === "ready" && audioBufferRef.current && !analysisRef.current && !analysisRun.current) {
      void runAnalysis(audioBufferRef.current, denoiseModeRef.current);
    }
  }, [modelStatus, runAnalysis]);

  const loadAudioArrayBuffer = useCallback(
    async (arrayBuf: ArrayBuffer, name: string, url = "", id = ++request.current) => {
      stopPlayback();
      setErrorMsg(null);
      setNote("");
      try {
        const ctx = getAudioContext();
        const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
        if (id !== request.current) return;
        let rawPcm = tryDecodeWavPcm(arrayBuf);
        if (!rawPcm && typeof AudioContext !== "undefined") {
          try {
            const dec16 = new AudioContext({ sampleRate: 16000 });
            try {
              const decBuf = await dec16.decodeAudioData(arrayBuf.slice(0));
              if (id !== request.current) return;
              const nCh = decBuf.numberOfChannels;
              const len = decBuf.length;
              const mono = new Float32Array(len);
              if (nCh === 1) {
                mono.set(decBuf.getChannelData(0));
              } else {
                const inv = 1 / nCh;
                for (let c = 0; c < nCh; c++) {
                  const ch = decBuf.getChannelData(c);
                  for (let i = 0; i < len; i++) mono[i] = mono[i]! + ch[i]! * inv;
                }
              }
              rawPcm = { pcm: mono, sampleRate: decBuf.sampleRate };
            } finally {
              void dec16.close().catch(() => {});
            }
          } catch {
            // Fall back to playback AudioBuffer if 16 kHz AudioContext is unsupported
          }
        }
        if (id !== request.current) return;
        audioBufferRef.current = decoded;
        analysisPcmRef.current = rawPcm;
        setAudioBuffer(decoded);
        setAudioFileName(name);
        setSelectedSampleUrl(url);
        setCurrentTime(0);
        currentTimeRef.current = 0;
        analysisRef.current = null;
        setAnalysis(null);
        setCueState([], [], [], []);
        setSelectedCueIdx(null);
        setLockedShape(null);
        if (engineRef.current?.isLoaded()) {
          await runAnalysis(decoded, denoiseModeRef.current);
        }
      } catch (err) {
        setErrorMsg(`Failed to decode audio (${name}): ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [getAudioContext, runAnalysis, setCueState, stopPlayback],
  );

  const loadScoreFileText = useCallback(
    (text: string, name: string, track?: number | string) => {
      stopPlayback();
      setErrorMsg(null);
      setNote("");
      try {
        const tl = parseScoreText(text, name, track);
        const res: AnalysisResult = {
          duration: tl.duration,
          frames: tl.frames,
          rhubarbCues: tl.rhubarbCues,
          visemeCues: [],
          inferenceMs: 0,
          backend: "wasm",
          denoiseStrength: 0,
          clipSnrDb: 60,
        };
        audioBufferRef.current = null;
        analysisPcmRef.current = null;
        setAudioBuffer(null);
        setAudioFileName(name);
        setSelectedSampleUrl("");
        setCurrentTime(0);
        currentTimeRef.current = 0;
        analysisRef.current = res;
        setAnalysis(res);
        setRevision((n) => n + 1);
        const scoreCues = getPresetCues(res, mouthSetRef.current, false);
        setCueState(scoreCues, [], [], scoreCues);
        setSelectedCueIdx(null);
        setLockedShape(null);
        setNote(`${tl.formatName.toUpperCase()} score · ${tl.notes.length} notes · ${tl.rhubarbCues.length} cues`);
      } catch (err) {
        setErrorMsg(`Failed to parse score (${name}): ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [setCueState, stopPlayback],
  );

  const handleLoadSample = useCallback(
    async (url: string) => {
      const id = ++request.current;
      if (!url) return;
      const sample = DEMO_SAMPLES.find((s) => s.url === url);
      const name = sample?.file ?? "sample.wav";
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        if (id === request.current) await loadAudioArrayBuffer(buf, name, url, id);
      } catch (err) {
        setErrorMsg(`Failed to load demo: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [loadAudioArrayBuffer],
  );

  useEffect(() => {
    void handleLoadSample(DEMO_SAMPLES[0].url);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleModelFiles = useCallback(
    async (files: FileList | File[]) => {
      const list = Array.from(files);
      if (list.length === 0) return;
      const engine = engineRef.current ?? new LipSyncEngine({ wasmPaths: ORT_WASM_BASE });
      engineRef.current = engine;
      setModelStatus("loading");
      setErrorMsg(null);
      try {
        const streamFile = list.find((f) => f.name.toLowerCase().includes("stream"));
        const primaryFile = list.find((f) => f !== streamFile) ?? list[0]!;
        const primaryBuf = await primaryFile.arrayBuffer();
        const streamBuf = streamFile ? await streamFile.arrayBuffer() : undefined;
        const activeBackend = await engine.loadModel(primaryBuf, streamBuf);
        setBackend(activeBackend);
        setModelStatus("ready");
        if (audioBufferRef.current) {
          await runAnalysis(audioBufferRef.current, denoiseModeRef.current);
        }
      } catch (err) {
        setModelStatus("missing");
        setBackend(null);
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [runAnalysis],
  );

  const handleMouthSetChange = useCallback(
    (next: MouthSetMode) => {
      if (mouthSetRef.current === next) return;
      mouthSetRef.current = next;
      setMouthSet(next);
      const curAnalysis = analysisRef.current;
      if (curAnalysis && !isEditedRef.current) {
        const nextCues = getPresetCues(curAnalysis, next, Boolean(audioBufferRef.current));
        setCueState(nextCues, [], [], nextCues);
        setSelectedCueIdx(null);
      }
    },
    [setCueState],
  );

  const handleDenoiseChange = useCallback(
    async (mode: DenoiseMode) => {
      denoiseModeRef.current = mode;
      setDenoiseMode(mode);
      if (audioBufferRef.current && engineRef.current?.isLoaded()) {
        await runAnalysis(audioBufferRef.current, mode);
      }
    },
    [runAnalysis],
  );

  const startPlaybackFrom = useCallback(
    async (offsetSec: number) => {
      const buf = audioBufferRef.current;
      if (!buf) return;
      stopPlayback();
      const ctx = getAudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }

      const clampedOffset = Math.min(Math.max(0, offsetSec), Math.max(0, buf.duration - 0.01));
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);

      playStartCtxTimeRef.current = ctx.currentTime;
      playStartOffsetRef.current = clampedOffset;
      sourceNodeRef.current = src;

      src.onended = () => {
        if (sourceNodeRef.current === src) {
          stopPlayback();
          setCurrentTime(0);
          currentTimeRef.current = 0;
        }
      };

      src.start(0, clampedOffset);
      setIsPlaying(true);

      const tick = () => {
        if (!sourceNodeRef.current) return;
        const elapsed = ctx.currentTime - playStartCtxTimeRef.current;
        const nextTime = playStartOffsetRef.current + elapsed;
        if (nextTime >= buf.duration) {
          stopPlayback();
          setCurrentTime(buf.duration);
          currentTimeRef.current = buf.duration;
          return;
        }
        currentTimeRef.current = nextTime;
        setCurrentTime(nextTime);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [getAudioContext, stopPlayback],
  );

  const togglePlayback = useCallback(() => {
    const buf = audioBufferRef.current;
    if (!buf || micHandleRef.current) return;
    setLockedShape(null);
    if (isPlaying) {
      const ctx = audioCtxRef.current;
      const pauseAt = ctx
        ? Math.min(buf.duration, playStartOffsetRef.current + (ctx.currentTime - playStartCtxTimeRef.current))
        : currentTimeRef.current;
      stopPlayback();
      currentTimeRef.current = pauseAt;
      setCurrentTime(pauseAt);
    } else {
      const startAt = currentTimeRef.current >= buf.duration - 0.03 ? 0 : currentTimeRef.current;
      void startPlaybackFrom(startAt);
    }
  }, [isPlaying, startPlaybackFrom, stopPlayback]);

  const handleSeek = useCallback(
    (timeSec: number, scrub = false) => {
      const buf = audioBufferRef.current;
      const maxDur = buf?.duration ?? analysisRef.current?.duration ?? 0;
      if (maxDur <= 0) return;
      setLockedShape(null);
      const clamped = Math.min(Math.max(0, timeSec), maxDur);
      currentTimeRef.current = clamped;
      setCurrentTime(clamped);
      if (isPlaying && buf) {
        void startPlaybackFrom(clamped);
      } else if (scrub && buf) {
        playScrubGrain(clamped);
      }
    },
    [isPlaying, playScrubGrain, startPlaybackFrom],
  );

  const stepFrame = useCallback(
    (deltaFrames: number) => {
      const buf = audioBufferRef.current;
      const maxDur = buf?.duration ?? analysisRef.current?.duration ?? 0;
      if (maxDur <= 0) return;
      stopPlayback();
      setLockedShape(null);
      const stepSec = 1 / fpsRef.current;
      const next = Math.min(
        maxDur,
        Math.max(0, Math.round((currentTimeRef.current + deltaFrames * stepSec) * fpsRef.current) / fpsRef.current),
      );
      currentTimeRef.current = next;
      setCurrentTime(next);
      if (buf) playScrubGrain(next);
    },
    [playScrubGrain, stopPlayback],
  );

  const handleSelectShapeButton = useCallback(
    (code: RhubarbShape) => {
      const sel = selectedCueIdxRef.current;
      const cur = editedCuesRef.current;
      if (sel !== null && sel >= 0 && sel < cur.length) {
        setLockedShape(null);
        const targetCue = cur[sel]!;
        if (targetCue.value === code) {
          if (currentTimeRef.current < targetCue.start || currentTimeRef.current >= targetCue.end) {
            const mid = (targetCue.start + targetCue.end) / 2;
            currentTimeRef.current = mid;
            setCurrentTime(mid);
          }
          return;
        }
        setNote("cue " + (sel + 1) + " · " + targetCue.value + " → " + code);
        const next = setCueShape(cur, sel, code);
        pushCueEdit(next);
        const cue = next[sel]!;
        if (currentTimeRef.current < cue.start || currentTimeRef.current >= cue.end) {
          const mid = (cue.start + cue.end) / 2;
          currentTimeRef.current = mid;
          setCurrentTime(mid);
        }
        return;
      }
      setLockedShape((prev) => (prev === code ? null : code));
    },
    [pushCueEdit],
  );

  const handleMoveBoundary = useCallback(
    (rightIdx: number, targetSec: number, mode: "preview" | "commit" | "cancel") => {
      if (mode === "cancel") {
        const snap = boundaryDragStartRef.current;
        boundaryDragStartRef.current = null;
        if (snap) {
          editedCuesRef.current = snap;
          setEditedCues(snap);
          const edited = cuesDiffer(snap, baselineCuesRef.current);
          isEditedRef.current = edited;
          setIsEdited(edited);
        }
        return;
      }
      const cur = editedCuesRef.current;
      if (cur.length === 0) return;
      if (!boundaryDragStartRef.current) {
        boundaryDragStartRef.current = cloneCues(cur);
      }
      const next = moveCueBoundary(cur, rightIdx, targetSec, fpsRef.current);
      editedCuesRef.current = next;
      setEditedCues(next);
      if (mode === "commit") {
        const startSnap = boundaryDragStartRef.current;
        boundaryDragStartRef.current = null;
        if (startSnap && cuesDiffer(startSnap, next)) {
          const nextPast = [...historyPastRef.current.slice(-59), startSnap];
          setCueState(next, nextPast, []);
          setNote("cue " + (rightIdx + 1) + " · start " + next[rightIdx]!.start.toFixed(3) + " s");
        }
      }
    },
    [setCueState],
  );

  const handleSplitAtPlayhead = useCallback(() => {
    const cur = editedCuesRef.current;
    if (cur.length === 0) return;
    const res = splitCueAtTime(cur, currentTimeRef.current, fpsRef.current);
    if (res.cues.length > cur.length) {
      pushCueEdit(res.cues);
      setSelectedCueIdx(res.newIndex);
    }
  }, [pushCueEdit]);

  const handleMergeSelected = useCallback(() => {
    const sel = selectedCueIdxRef.current;
    const cur = editedCuesRef.current;
    if (sel === null || cur.length <= 1) return;
    const res = mergeCueWithNeighbor(cur, sel, "right");
    if (res.cues.length < cur.length) {
      pushCueEdit(res.cues);
      setSelectedCueIdx(res.mergedIndex);
    }
  }, [pushCueEdit]);

  const handleUndo = useCallback(() => {
    const past = historyPastRef.current;
    if (past.length === 0) return;
    const prev = past[past.length - 1]!;
    const nextPast = past.slice(0, -1);
    const nextFuture = [cloneCues(editedCuesRef.current), ...historyFutureRef.current.slice(0, 59)];
    setCueState(prev, nextPast, nextFuture);
    setSelectedCueIdx((idx) => (idx !== null && idx < prev.length ? idx : null));
  }, [setCueState]);

  const handleRedo = useCallback(() => {
    const future = historyFutureRef.current;
    if (future.length === 0) return;
    const next = future[0]!;
    const nextFuture = future.slice(1);
    const nextPast = [...historyPastRef.current.slice(-59), cloneCues(editedCuesRef.current)];
    setCueState(next, nextPast, nextFuture);
    setSelectedCueIdx((idx) => (idx !== null && idx < next.length ? idx : null));
  }, [setCueState]);

  const handleResetCues = useCallback(() => {
    const raw = getPresetCues(analysisRef.current, mouthSetRef.current, Boolean(audioBufferRef.current));
    if (raw.length === 0) return;
    if (!cuesDiffer(editedCuesRef.current, raw)) return;
    const snap = cloneCues(editedCuesRef.current);
    const nextPast = [...historyPastRef.current.slice(-59), snap];
    setCueState(raw, nextPast, [], raw);
    setSelectedCueIdx(null);
  }, [setCueState]);

  const handleExportPngZip = useCallback(async () => {
    const cues = editedCuesRef.current;
    if (cues.length === 0) return;
    const dur = audioBufferRef.current?.duration ?? analysisRef.current?.duration ?? 0;
    const baseName = audioFileName.replace(/\.[^/.]+$/, "") || "lipsync";
    try {
      const rate = fpsRef.current;
      const zipBytes = await exportPngSequenceZip({
        cues,
        duration: dur,
        fps: fpsRef.current,
        soundFile: audioFileName,
        customRig: vectorStyle === "custom" ? customRig : null,
        renderSvgForShape:
          vectorStyle === "custom"
            ? undefined
            : (s) => buildVectorCharacterSvgString(vectorStyle, s),
        size: 512,
      });
      const file = `${baseName}_${rate}fps_png.zip`;
      downloadBlob(file, new Blob([zipBytes as unknown as BlobPart], { type: "application/zip" }));
      return file;
    } catch (err) {
      setErrorMsg(`PNG zip export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [audioFileName, customRig, vectorStyle]);

  const toggleMic = useCallback(async () => {
    if (isMicActive) {
      await micHandleRef.current?.stop();
      micHandleRef.current = null;
      setIsMicActive(false);
      setLiveFrame(null);
      return;
    }

    const engine = engineRef.current;
    if (!engine || !engine.isLoaded()) {
      setErrorMsg("Model not loaded yet.");
      return;
    }

    stopPlayback();
    setErrorMsg(null);
    setLockedShape(null);
    try {
      const handle = await engine.startMicrophone(
        (frames) => {
          const last = frames[frames.length - 1];
          if (last) setLiveFrame(last);
        },
        (err) => {
          setErrorMsg(`Mic error: ${err.message}`);
          setIsMicActive(false);
        },
      );
      micHandleRef.current = handle;
      setIsMicActive(true);
    } catch (err) {
      setErrorMsg(`Mic unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [isMicActive, stopPlayback]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSelectedCueIdx(null);
        setLockedShape(null);
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleRedo();
        return;
      }
      if (mod || e.altKey) return;

      if (e.code === "Space") {
        if (tag === "BUTTON" || tag === "SUMMARY" || tag === "A") return;
        e.preventDefault();
        togglePlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepFrame(1);
      } else if (e.key.toLowerCase() === "s") {
        e.preventDefault();
        handleSplitAtPlayhead();
      } else if (e.key.toLowerCase() === "m") {
        e.preventDefault();
        handleMergeSelected();
      } else if (selectedCueIdxRef.current !== null) {
        const up = e.key.toUpperCase();
        if ((RHUBARB_SHAPES as readonly string[]).includes(up)) {
          e.preventDefault();
          handleSelectShapeButton(up as RhubarbShape);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleMergeSelected,
    handleRedo,
    handleSelectShapeButton,
    handleSplitAtPlayhead,
    handleUndo,
    stepFrame,
    togglePlayback,
  ]);

  const activePlaybackFrame = useMemo(() => {
    if (!analysis || analysis.frames.length === 0) return null;
    const idx = Math.min(
      analysis.frames.length - 1,
      Math.max(0, Math.floor(currentTime / FRAME_DURATION_SEC)),
    );
    return analysis.frames[idx] ?? null;
  }, [analysis, currentTime]);

  const activeFrame = isMicActive ? liveFrame : activePlaybackFrame;

  const activeShape: RhubarbShape = useMemo(() => {
    if (lockedShape) return lockedShape;
    if (isMicActive && liveFrame) return liveFrame.rhubarb9;
    if (editedCues.length > 0) {
      const cueShape = findCueAtTime(editedCues, currentTime);
      if (cueShape) return cueShape;
    }
    return activeFrame?.rhubarb9 ?? "X";
  }, [activeFrame, currentTime, editedCues, isMicActive, liveFrame, lockedShape]);

  const duration = audioBuffer?.duration ?? analysis?.duration ?? 0;

  useEffect(() => {
    const win = window as unknown as Record<string, unknown>;
    win.__lipsyncStudioState = {
      modelStatus,
      isAnalyzing,
      audioFileName,
      duration,
      currentTime,
      isPlaying,
      vectorStyle,
      fps,
      denoiseMode,
      mouthSet,
      selectedCueIdx,
      isEdited,
      canUndo: historyPast.length > 0,
      canRedo: historyFuture.length > 0,
      cuesCount: editedCues.length,
      cues: editedCues,
      activeShape,
      customRigName: customRig.name,
      denoiseStrength: analysis?.denoiseStrength ?? 0,
      clipSnrDb: analysis?.clipSnrDb ?? 0,
    };
  }, [
    activeShape,
    analysis,
    audioFileName,
    currentTime,
    customRig.name,
    denoiseMode,
    duration,
    editedCues,
    fps,
    historyFuture.length,
    historyPast.length,
    isAnalyzing,
    isEdited,
    isPlaying,
    modelStatus,
    mouthSet,
    selectedCueIdx,
    vectorStyle,
  ]);

  useEffect(() => {
    const win = window as unknown as Record<string, unknown>;
    win.__LIPSYNC_STUDIO_DEMO__ = {
      getState: () => win.__lipsyncStudioState,
      loadSample: async (id: string) => {
        const sample = DEMO_SAMPLES.find((s) => s.id === id);
        if (!sample) throw new Error(`Unknown sample: ${id}`);
        await handleLoadSample(sample.url);
      },
      loadScoreText: (text: string, name: string, track?: number | string) =>
        loadScoreFileText(text, name, track),
      setStyle: (style: VectorStyle) => setVectorStyle(style),
      setFps: (next: TimelineFps) => setFps(next),
      setMouthSet: (next: MouthSetMode) => handleMouthSetChange(next),
      setDenoise: async (mode: DenoiseMode) => handleDenoiseChange(mode),
      setTime: (sec: number) => {
        currentTimeRef.current = sec;
        setCurrentTime(sec);
      },
      setPlaying: (playing: boolean) => setIsPlaying(playing),
      selectCue: (idx: number | null) => { setLockedShape(null); setSelectedCueIdx(idx); },
      swapSelectedCue: (shape: RhubarbShape) => handleSelectShapeButton(shape),
      moveBoundary: (rightIdx: number, targetSec: number, commit = true) =>
        handleMoveBoundary(rightIdx, targetSec, commit ? "commit" : "preview"),
      setCustomRigPlacement: (mouthX: number, mouthY: number, mouthScale: number) =>
        setCustomRig((prev) => ({ ...prev, mouthX, mouthY, mouthScale })),
      splitAtPlayhead: () => handleSplitAtPlayhead(),
      mergeSelected: () => handleMergeSelected(),
      undo: () => handleUndo(),
      redo: () => handleRedo(),
      resetCues: () => handleResetCues(),
    };
    return () => {
      delete win.__LIPSYNC_STUDIO_DEMO__;
    };
  }, [
    handleDenoiseChange,
    handleLoadSample,
    handleMouthSetChange,
    loadScoreFileText,
    handleMergeSelected,
    handleMoveBoundary,
    handleRedo,
    handleResetCues,
    handleSelectShapeButton,
    handleSplitAtPlayhead,
    handleUndo,
  ]);

  const total = Math.max(1, Math.ceil(duration * fps));
  const frame = Math.min(total - 1, Math.floor(currentTime * fps + 1e-6));
  const page = Math.floor(frame / (5 * fps));
  const pages = Math.ceil(total / (5 * fps));
  const index = editedCues.findIndex(c => currentTime < c.end);
  const previous = editedCues[(index < 0 ? editedCues.length : index) - 1]?.value ?? null;
  const curves = isMicActive || (!lockedShape && !isEdited) ? activeFrame?.mouthCurves : undefined;

  function selectCue(idx: number, toggle = false) {
    const cue = editedCues[idx];
    if (!cue) return;
    setSelectedCueIdx(toggle && idx === selectedCueIdx ? null : idx);
    handleSeek((cue.start + cue.end) / 2, true);
  }

  function nudge(delta: number) {
    if (!selectedCueIdx) return;
    const start = editedCues[selectedCueIdx]!.start;
    handleMoveBoundary(selectedCueIdx, start + delta / fps, "commit");
    const cue = editedCuesRef.current[selectedCueIdx]!;
    handleSeek((cue.start + cue.end) / 2, true);
  }

  const actions = (
    <div id="actions">
      <button className="tab" id="split" disabled={!editedCues.length} onClick={handleSplitAtPlayhead}>Split</button>
      <button className="tab" id="merge" disabled={selectedCueIdx === null || editedCues.length < 2} onClick={handleMergeSelected}>Merge</button>
      <button className="tab" id="undo" disabled={!historyPast.length} onClick={handleUndo}>Undo</button>
      <button className="tab" id="redo" disabled={!historyFuture.length} onClick={handleRedo}>Redo</button>
      <button className="tab" id="reset" disabled={!isEdited} onClick={handleResetCues}>Reset</button>
      <button className="tab" id="scrub" aria-pressed={scrubAudio} onClick={() => setScrubAudio(!scrubAudio)}>
        <span className={scrubAudio ? "box on" : "box"}><i/>Scrub</span>
      </button>
      <button className="tab" id="prev" disabled={!editedCues.length || selectedCueIdx === 0}
        onClick={() => selectCue((selectedCueIdx ?? editedCues.length) - 1)}>Prev cue</button>
      <button className="tab" id="next" disabled={!editedCues.length || selectedCueIdx === editedCues.length - 1}
        onClick={() => selectCue((selectedCueIdx ?? -1) + 1)}>Next cue</button>
      <button className="tab" id="earlier" disabled={!selectedCueIdx} onClick={() => nudge(-1)}>Start ▲</button>
      <button className="tab" id="later" disabled={!selectedCueIdx} onClick={() => nudge(1)}>Start ▼</button>
    </div>
  );

  return (
    <div
      id="desk" className={`desk ${isDragging ? "is-dragging" : ""}`}
      data-model-status={modelStatus}
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        const files = Array.from(e.dataTransfer.files);
        if (files.length === 0) return;
        const onnxFiles = files.filter((f) => f.name.toLowerCase().endsWith(".onnx"));
        if (onnxFiles.length > 0) {
          void handleModelFiles(onnxFiles);
          return;
        }
        if (files.every((f) => f.type.startsWith("image/"))) {
          setVectorStyle("custom");
          if (files.length === 1) {
            const f = files[0]!;
            const shapeHit = matchShapeFromFilename(f.name);
            void fileToDataUrl(f)
              .then((url) => {
                if (shapeHit) {
                  setCustomRig((prev) => ({
                    ...prev,
                    mouthDataUrls: { ...prev.mouthDataUrls, [shapeHit]: url },
                  }));
                } else {
                  setCustomRig((prev) => ({
                    ...prev,
                    name: f.name.replace(/\.[^/.]+$/, ""),
                    baseDataUrl: url,
                  }));
                }
              })
              .catch((err) => setErrorMsg(`Failed to read image: ${err instanceof Error ? err.message : String(err)}`));
          } else {
            void Promise.all(
              files.map(async (f) => ({ s: matchShapeFromFilename(f.name), url: await fileToDataUrl(f) })),
            )
              .then((items) => {
                const matched = items.filter((it) => it.s !== null);
                if (matched.length === 0) {
                  setErrorMsg("Name mouth images X.png, A.png..H.png (or MBP.png, AI.png, rest.png)");
                  return;
                }
                setCustomRig((prev) => {
                  const nextMouths = { ...prev.mouthDataUrls };
                  for (const it of matched) {
                    if (it.s) nextMouths[it.s] = it.url;
                  }
                  return { ...prev, mouthDataUrls: nextMouths };
                });
              })
              .catch((err) => setErrorMsg(`Failed to read images: ${err instanceof Error ? err.message : String(err)}`));
          }
          return;
        }
        const firstFile = files[0]!;
        if (isScoreFilename(firstFile.name)) {
          void firstFile
            .text()
            .then((txt) => loadScoreFileText(txt, firstFile.name))
            .catch((err) => setErrorMsg(`Failed to read score: ${err instanceof Error ? err.message : String(err)}`));
          return;
        }
        void firstFile
          .arrayBuffer()
          .then((buf) => loadAudioArrayBuffer(buf, firstFile.name))
          .catch((err) => setErrorMsg(`Failed to read audio: ${err instanceof Error ? err.message : String(err)}`));
      }}
    >
      <input
        id="track-file" ref={audioFileInputRef}
        type="file"
        accept="audio/*,.wav,.mp3,.ogg,.m4a,.ustx,.svp,.ust,.vsqx,.lab"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            if (isScoreFilename(f.name)) {
              void f
                .text()
                .then((txt) => loadScoreFileText(txt, f.name))
                .catch((err) => setErrorMsg(`Failed to read score: ${err instanceof Error ? err.message : String(err)}`));
            } else {
              void f
                .arrayBuffer()
                .then((buf) => loadAudioArrayBuffer(buf, f.name))
                .catch((err) => setErrorMsg(`Failed to read audio: ${err instanceof Error ? err.message : String(err)}`));
            }
          }
          e.target.value = "";
        }}
      />
      <input
        ref={modelFileInputRef}
        type="file"
        accept=".onnx"
        multiple
        hidden
        onChange={(e) => {
          if (e.target.files) void handleModelFiles(e.target.files);
          e.target.value = "";
        }}
      />
      <LightTable style={vectorStyle} frame={frame + 1} shape={activeShape} previous={isMicActive ? null : previous}
        customRig={customRig} curves={curves} onStageError={setErrorMsg} onUpdateCustomRig={setCustomRig}/>
      <div id="transport">
        <button className="tab" aria-label="Previous frame" onClick={() => stepFrame(-1)}>◀|</button>
        <button className="tab" id="play" disabled={!audioBuffer || isMicActive}
          aria-label={isPlaying ? "Pause" : "Play"} onClick={togglePlayback}>{isPlaying ? "❚❚" : "▶"}</button>
        <button className="tab" aria-label="Next frame" onClick={() => stepFrame(1)}>|▶</button>
        <span className="paper">{Math.floor(currentTime / 60)}:{formatTime(currentTime % 60).padStart(5, "0")} <span>/ {formatTime(duration)}</span></span>
      </div>
      <MouthCards shape={activeShape} mouthSet={mouthSet} onSelect={handleSelectShapeButton}/>
      <div id="sources">
        <button className="tab" id="load" title="Load audio (.wav, .mp3, .ogg) or vocal score (.ustx, .svp, .ust, .vsqx, .lab)"
          onClick={() => audioFileInputRef.current?.click()}>Load audio / score</button>
        <button className="tab" id="mic" aria-pressed={isMicActive} onClick={toggleMic}><i/>Live mic</button>
      </div>
      <section className="xs" id="sheet">
        <header id="header">
          <div className="sheet-title">
            <h1 className="lg">Exposure sheet</h1>
            <span>Sheet <b className="kl">{page+1}</b> of <b className="kl">{pages}</b></span>
          </div>
          {pages > 1 && <div className="pages">
            <button id="page-prev" disabled={page === 0} onClick={() => handleSeek(5 * (page - 1))}>◀ Prev sheet</button>
            <button id="page-next" disabled={page === pages-1} onClick={() => handleSeek(5 * (page + 1))}>Next sheet ▶</button>
          </div>}
          <div className="hdr"><span className="lg">Track</span><span className="kl" title={audioFileName}>{audioFileName}</span></div>
          <div className="hdr"><span className="lg">Scene</span>
            {DEMO_SAMPLES.map(s => <button key={s.id} className="box" data-sample={s.id} title={s.title}
              aria-pressed={selectedSampleUrl === s.url} onClick={() => handleLoadSample(s.url)}><i/>{s.label}</button>)}
          </div>
          <div className="hdr"><span className="lg">Rig</span>
            {(["editorial", "indie", "custom"] as const).map((style,i) => <button key={style} className="box" data-style={style}
              aria-pressed={vectorStyle === style} onClick={() => setVectorStyle(style)}><i/>{["Otto","Mira","Yours"][i]}</button>)}
          </div>
          <div className="hdr mouth-row"><span className="lg">Mouth</span>
            <button className="box" data-mouth-set="rhubarb" aria-pressed={mouthSet === "rhubarb"}
              title="9 standard mouth shapes (X, A–H)"
              onClick={() => handleMouthSetChange("rhubarb")}><i/>9-Shape</button>
            <button className="box kana-opt" data-mouth-set="anime" aria-pressed={mouthSet === "anime"}
              title="Anime 5-vowel mouth preset (ん, あ, い, う, え, お)"
              onClick={() => handleMouthSetChange("anime")}><i/><span>あいうえお</span></button>
            <button className="box kana-opt" data-mouth-set="openness4" aria-pressed={mouthSet === "openness4"}
              title="4-level Japanese 口パク openness preset (閉, 小, 中, 大)"
              onClick={() => handleMouthSetChange("openness4")}><i/><span>口パク4</span></button>
            <button className="box kana-opt" data-mouth-set="openness3" aria-pressed={mouthSet === "openness3"}
              title="3-level Japanese 口パク openness preset (閉, 半開, 開)"
              onClick={() => handleMouthSetChange("openness3")}><i/><span>口パク3</span></button>
          </div>
          <div className="hdr"><span className="lg">FPS</span>
            {([12,24,30] as const).map(f => <button key={f} className="box" data-fps={f}
              aria-pressed={fps === f} onClick={() => setFps(f)}><i/>{f}</button>)}
          </div>
          <div className="hdr"><span className="lg">Noise</span>
            {(["auto","on","off"] as const).map(m => <button key={m} className="box" data-noise={m}
              aria-pressed={denoiseMode === m} onClick={() => handleDenoiseChange(m)}><i/>{m}</button>)}
          </div>
        </header>
        <Timeline key={revision} audio={audioBuffer} analysis={analysis} frame={frame} fps={fps} page={page}
          cues={editedCues} mouthSet={mouthSet} selected={selectedCueIdx} onSelect={selectCue} onMove={handleMoveBoundary}
          onSeek={handleSeek} onNudge={nudge}/>
        {actions}
        <footer>
          <span className="lg">Read by</span>
          {modelStatus === "missing" ? <button onClick={() => modelFileInputRef.current?.click()}>Load ONNX model…</button>
            : <span>{isAnalyzing || !backend ? "reading…" : "lipsync-2d · " + backend.toUpperCase()}
              {!isAnalyzing && analysis && " · " + (analysis.inferenceMs / Math.max(1, analysis.frames.length)).toFixed(2) + " ms/frame"}</span>}
          <span className="lg">Notes</span>
          <output aria-live="polite" className="kl" id="notes" title={errorMsg ?? note}>{errorMsg ?? note}</output>
        </footer>
      </section>
      <Curves curves={activeFrame?.mouthCurves}/>
      <ExportBar cues={editedCues} labCues={!isEdited && analysis?.animeCues?.length ? decodeDirectAnimeAsRhubarbCues(analysis) : undefined}
        frames={analysis?.frames ?? []} duration={duration} fps={fps}
        mouthSet={mouthSet} soundFile={audioFileName} revision={revision} onExportPngZip={handleExportPngZip}/>
    </div>
  );
}
