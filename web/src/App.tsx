import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FRAME_DURATION_SEC,
  LipSyncEngine,
  RHUBARB_SHAPES,
  mergeCueWithNeighbor,
  moveCueBoundary,
  setCueShape,
  splitCueAtTime,
  type AnalysisResult,
  type DenoiseMode,
  type FramePrediction,
  type InferenceBackend,
  type LipSyncCue,
  type RhubarbShape,
  type StreamingMicHandle,
  type TimelineFps,
} from "lipsync-2d-web";
import {
  CharacterStage,
  buildVectorCharacterSvgString,
  type VectorStyle,
} from "./components/CharacterStage.tsx";
import { ExportBar } from "./components/ExportBar.tsx";
import { Timeline } from "./components/Timeline.tsx";
import { VisemePanel } from "./components/VisemePanel.tsx";
import {
  ChevronDownIcon,
  CloseIcon,
  CpuIcon,
  DownloadIcon,
  FrameBackIcon,
  FrameForwardIcon,
  MicIcon,
  MoonIcon,
  PauseIcon,
  PlayIcon,
  SunIcon,
  UploadIcon,
  WaveMarkIcon,
} from "./components/Icons.tsx";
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
  { id: "en", label: "EN", title: "English demo", url: assetUrl("samples/hello_studio.wav"), file: "hello_studio.wav" },
  { id: "ja", label: "JA", title: "Japanese demo", url: assetUrl("samples/ja_demo.wav"), file: "ja_demo.wav" },
  { id: "es", label: "ES", title: "Spanish demo", url: assetUrl("samples/es_demo.wav"), file: "es_demo.wav" },
  { id: "sweep", label: "Sweep", title: "Phoneme sweep demo", url: assetUrl("samples/phoneme_sweep.wav"), file: "phoneme_sweep.wav" },
] as const;

const DEFAULT_MODEL_URL = assetUrl("models/lipsync2d.onnx");
const DEFAULT_STREAM_MODEL_URL = assetUrl("models/lipsync2d_stream.onnx");
const FALLBACK_HF_MODEL_URL =
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_offline_fp16.onnx";
const FALLBACK_HF_STREAM_URL =
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_streaming_fp16.onnx";
const ORT_WASM_BASE = `${BASE_URL.replace(/\/$/, "")}/ort/`;

type ModelStatus = "loading" | "ready" | "missing";

interface DemoCueBar {
  badge: string;
  title: string;
  tone?: "accent" | "warn" | "green";
}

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

function computeWaveformPeaks(buffer: AudioBuffer, bucketCount = 360): Float32Array {
  const ch = buffer.getChannelData(0);
  const len = ch.length;
  const count = Math.min(bucketCount, Math.max(1, len));
  const peaks = new Float32Array(count);
  const blockSize = len / count;

  let globalMax = 0;
  for (let b = 0; b < count; b++) {
    const start = Math.floor(b * blockSize);
    const end = Math.min(len, Math.floor((b + 1) * blockSize));
    let peak = 0;
    for (let i = start; i < end; i++) {
      const v = Math.abs(ch[i] ?? 0);
      if (v > peak) peak = v;
    }
    peaks[b] = peak;
    if (peak > globalMax) globalMax = peak;
  }

  if (globalMax > 0) {
    const norm = 1 / globalMax;
    for (let b = 0; b < count; b++) {
      peaks[b] = (peaks[b] ?? 0) * norm;
    }
  }
  return peaks;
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
  const sheetTriggerRef = useRef<HTMLButtonElement | null>(null);

  const [theme, setTheme] = useState<"light" | "dark">(() =>
    window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light",
  );
  const [modelStatus, setModelStatus] = useState<ModelStatus>("loading");
  const [backend, setBackend] = useState<InferenceBackend | null>(null);

  const [audioBuffer, setAudioBuffer] = useState<AudioBuffer | null>(null);
  const [audioFileName, setAudioFileName] = useState<string>("hello_studio.wav");
  const [isCustomAudio, setIsCustomAudio] = useState(false);
  const [selectedSampleUrl, setSelectedSampleUrl] = useState<string>(DEMO_SAMPLES[0].url);
  const [waveformPeaks, setWaveformPeaks] = useState<Float32Array | null>(null);

  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [denoiseMode, setDenoiseMode] = useState<DenoiseMode>("auto");

  // Interactive cue editor state (synchronized refs prevent stale closures during drags/shortcuts)
  const [editedCues, setEditedCues] = useState<LipSyncCue<RhubarbShape>[]>([]);
  const [historyPast, setHistoryPast] = useState<LipSyncCue<RhubarbShape>[][]>([]);
  const [historyFuture, setHistoryFuture] = useState<LipSyncCue<RhubarbShape>[][]>([]);
  const [selectedCueIdx, setSelectedCueIdx] = useState<number | null>(null);
  const [isEdited, setIsEdited] = useState(false);
  const [fps, setFps] = useState<TimelineFps>(24);
  const [scrubAudio, setScrubAudio] = useState(true);

  const editedCuesRef = useRef<LipSyncCue<RhubarbShape>[]>([]);
  const historyPastRef = useRef<LipSyncCue<RhubarbShape>[][]>([]);
  const historyFutureRef = useRef<LipSyncCue<RhubarbShape>[][]>([]);
  const boundaryDragStartRef = useRef<LipSyncCue<RhubarbShape>[] | null>(null);
  const fpsRef = useRef<TimelineFps>(24);
  const currentTimeRef = useRef(0);
  const selectedCueIdxRef = useRef<number | null>(null);
  const denoiseModeRef = useRef<DenoiseMode>("auto");
  const analysisRef = useRef<AnalysisResult | null>(null);
  const audioBufferRef = useRef<AudioBuffer | null>(null);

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
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);
  const [demoBar, setDemoBar] = useState<DemoCueBar | null>(null);
  const [highlightExport, setHighlightExport] = useState<string | null>(null);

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
    analysisRef.current = analysis;
  }, [analysis]);

  useEffect(() => {
    audioBufferRef.current = audioBuffer;
  }, [audioBuffer]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const setCueState = useCallback(
    (
      nextCues: LipSyncCue<RhubarbShape>[],
      nextPast: LipSyncCue<RhubarbShape>[][],
      nextFuture: LipSyncCue<RhubarbShape>[][],
    ) => {
      editedCuesRef.current = nextCues;
      historyPastRef.current = nextPast;
      historyFutureRef.current = nextFuture;
      setEditedCues(nextCues);
      setHistoryPast(nextPast);
      setHistoryFuture(nextFuture);
      setIsEdited(cuesDiffer(nextCues, analysisRef.current?.rhubarbCues));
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
        setCueState([], [], []);
        setSelectedCueIdx(null);
        return;
      }
      setIsAnalyzing(true);
      setErrorMsg(null);
      try {
        const res = await engine.analyzeAudio(buf, buf.sampleRate, { denoise: mode });
        analysisRef.current = res;
        setAnalysis(res);
        setCueState(cloneCues(res.rhubarbCues), [], []);
        setSelectedCueIdx(null);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
        analysisRef.current = null;
        setAnalysis(null);
        setCueState([], [], []);
        setSelectedCueIdx(null);
      } finally {
        setIsAnalyzing(false);
      }
    },
    [setCueState],
  );

  const loadDefaultModel = useCallback(async () => {
    const engine = engineRef.current ?? new LipSyncEngine({ wasmPaths: ORT_WASM_BASE });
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
    if (modelStatus === "ready" && audioBuffer && !analysis && !isAnalyzing) {
      void runAnalysis(audioBuffer, denoiseMode);
    }
  }, [modelStatus, audioBuffer, analysis, isAnalyzing, denoiseMode, runAnalysis]);

  const loadAudioArrayBuffer = useCallback(
    async (arrayBuf: ArrayBuffer, name: string, custom: boolean) => {
      stopPlayback();
      setErrorMsg(null);
      try {
        const ctx = getAudioContext();
        const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
        audioBufferRef.current = decoded;
        setAudioBuffer(decoded);
        setAudioFileName(name);
        setIsCustomAudio(custom);
        setWaveformPeaks(computeWaveformPeaks(decoded));
        setCurrentTime(0);
        currentTimeRef.current = 0;
        analysisRef.current = null;
        setAnalysis(null);
        setCueState([], [], []);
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

  const handleLoadSample = useCallback(
    async (url: string) => {
      setSelectedSampleUrl(url);
      if (!url) return;
      const sample = DEMO_SAMPLES.find((s) => s.url === url);
      const name = sample?.file ?? "sample.wav";
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        await loadAudioArrayBuffer(buf, name, false);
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
    if (!buf) return;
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
      if (!buf) return;
      const clamped = Math.min(Math.max(0, timeSec), buf.duration);
      currentTimeRef.current = clamped;
      setCurrentTime(clamped);
      if (isPlaying) {
        void startPlaybackFrom(clamped);
      } else if (scrub) {
        playScrubGrain(clamped);
      }
    },
    [isPlaying, playScrubGrain, startPlaybackFrom],
  );

  const stepFrame = useCallback(
    (deltaFrames: number) => {
      const buf = audioBufferRef.current;
      if (!buf) return;
      stopPlayback();
      const stepSec = 1 / fpsRef.current;
      const next = Math.min(
        buf.duration,
        Math.max(0, Math.round((currentTimeRef.current + deltaFrames * stepSec) * fpsRef.current) / fpsRef.current),
      );
      currentTimeRef.current = next;
      setCurrentTime(next);
      playScrubGrain(next);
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
          setIsEdited(cuesDiffer(snap, analysisRef.current?.rhubarbCues));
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
    const raw = analysisRef.current?.rhubarbCues;
    if (!raw || raw.length === 0) return;
    if (!cuesDiffer(editedCuesRef.current, raw)) return;
    const snap = cloneCues(editedCuesRef.current);
    const nextPast = [...historyPastRef.current.slice(-59), snap];
    setCueState(cloneCues(raw), nextPast, []);
    setSelectedCueIdx(null);
  }, [setCueState]);

  const handleExportPngZip = useCallback(async () => {
    const cues = editedCuesRef.current;
    if (cues.length === 0) return;
    const dur = audioBufferRef.current?.duration ?? analysisRef.current?.duration ?? 0;
    const baseName = audioFileName.replace(/\.[^/.]+$/, "") || "lipsync";
    try {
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
      downloadBlob(`${baseName}_${fpsRef.current}fps_png.zip`, new Blob([zipBytes as unknown as BlobPart], { type: "application/zip" }));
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

  const closeSheet = useCallback(() => {
    setMobileSheetOpen(false);
    sheetTriggerRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (mobileSheetOpen) {
          closeSheet();
        } else {
          setSelectedCueIdx(null);
          setLockedShape(null);
        }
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
    closeSheet,
    handleMergeSelected,
    handleRedo,
    handleSelectShapeButton,
    handleSplitAtPlayhead,
    handleUndo,
    mobileSheetOpen,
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

  // Expose live state & deterministic demo/QA hook on window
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
      setStyle: (style: VectorStyle) => setVectorStyle(style),
      setTheme: (next: "light" | "dark") => setTheme(next),
      setFps: (next: TimelineFps) => setFps(next),
      setDenoise: async (mode: DenoiseMode) => handleDenoiseChange(mode),
      setTime: (sec: number) => {
        currentTimeRef.current = sec;
        setCurrentTime(sec);
      },
      setPlaying: (playing: boolean) => setIsPlaying(playing),
      selectCue: (idx: number | null) => setSelectedCueIdx(idx),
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
      setDemoBar: (bar: DemoCueBar | null) => setDemoBar(bar),
      highlightExport: (target: string | null) => setHighlightExport(target),
    };
    return () => {
      delete win.__LIPSYNC_STUDIO_DEMO__;
    };
  }, [
    handleDenoiseChange,
    handleLoadSample,
    handleMergeSelected,
    handleMoveBoundary,
    handleRedo,
    handleResetCues,
    handleSelectShapeButton,
    handleSplitAtPlayhead,
    handleUndo,
  ]);

  const sheetTitle = isCustomAudio
    ? `Export · ${audioFileName.replace(/\.[^/.]+$/, "")}`
    : "Export & Inspector";

  const renderInspectorContent = () => (
    <>
      <ExportBar
        cues={editedCues}
        frames={analysis?.frames ?? []}
        duration={duration}
        fps={fps}
        soundFile={audioFileName}
        onExportPngZip={handleExportPngZip}
        highlightExport={highlightExport}
      />

      <div className="rail-group rail-row-group" aria-label="Noisy audio denoise">
        <span className="details-title">Denoise</span>
        <div className="segmented segmented-xs" role="group" aria-label="Denoise mode">
          {(["auto", "on", "off"] as const).map((m) => (
            <button
              key={m}
              type="button"
              className={`segmented-btn ${denoiseMode === m ? "is-active" : ""}`}
              aria-pressed={denoiseMode === m}
              onClick={() => void handleDenoiseChange(m)}
            >
              {m === "auto" ? "Auto" : m === "on" ? "On" : "Off"}
            </button>
          ))}
        </div>
      </div>

      <VisemePanel frame={lockedShape ? null : activeFrame} />

      <details className="rail-details">
        <summary className="details-summary">
          <span className="details-title">
            <CpuIcon size={14} />
            Model
          </span>
          <ChevronDownIcon className="details-chevron" size={14} />
        </summary>
        <div className="details-body">
          <button
            type="button"
            className="btn btn-full"
            onClick={() => modelFileInputRef.current?.click()}
          >
            <UploadIcon size={14} />
            Load .onnx
          </button>
          {analysis && (
            <div className="meta-line">
              {analysis.backend.toUpperCase()} · {Math.round(analysis.inferenceMs)} ms
              {analysis.denoiseStrength > 0.05 ? ` · NR ${Math.round(analysis.denoiseStrength * 100)}%` : ""}
            </div>
          )}
          {!analysis && backend && <div className="meta-line">{backend.toUpperCase()}</div>}
        </div>
      </details>
    </>
  );

  return (
    <div
      className={`studio-shell ${isDragging ? "is-dragging" : ""}`}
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
        const audioFile = files[0]!;
        setSelectedSampleUrl("");
        void audioFile
          .arrayBuffer()
          .then((buf) => loadAudioArrayBuffer(buf, audioFile.name, true))
          .catch((err) => setErrorMsg(`Failed to read audio: ${err instanceof Error ? err.message : String(err)}`));
      }}
    >
      <input
        ref={audioFileInputRef}
        type="file"
        accept="audio/*,.wav,.mp3,.ogg,.m4a"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            setSelectedSampleUrl("");
            void f
              .arrayBuffer()
              .then((buf) => loadAudioArrayBuffer(buf, f.name, true))
              .catch((err) => setErrorMsg(`Failed to read audio: ${err instanceof Error ? err.message : String(err)}`));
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

      <header className="studio-header">
        <div className="header-brand">
          <WaveMarkIcon size={18} className="brand-mark" />
          <h1 className="brand-title">LipSync 2D</h1>
        </div>

        <div className="header-controls">
          <button
            type="button"
            className="icon-btn"
            aria-label="Upload audio file"
            title="Upload audio"
            onClick={() => audioFileInputRef.current?.click()}
          >
            <UploadIcon size={16} />
          </button>

          <button
            type="button"
            className={`icon-btn ${isMicActive ? "is-danger" : ""}`}
            aria-label={isMicActive ? "Stop live microphone" : "Start live microphone"}
            aria-pressed={isMicActive}
            title={isMicActive ? "Stop mic" : "Live mic"}
            onClick={() => void toggleMic()}
          >
            <MicIcon size={16} />
          </button>

          <button
            type="button"
            className="icon-btn"
            aria-label="Toggle color theme"
            title={theme === "dark" ? "Light theme" : "Dark theme"}
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
          >
            {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
          </button>
        </div>

        {(modelStatus === "loading" || isAnalyzing) && <div className="header-progress" aria-hidden="true" />}
      </header>

      {modelStatus === "missing" && (
        <div className="model-notice" role="status">
          <span>Model unavailable</span>
          <div className="model-notice-actions">
            <button type="button" className="btn" onClick={() => void loadDefaultModel()}>
              Retry
            </button>
            <button type="button" className="btn btn-primary" onClick={() => modelFileInputRef.current?.click()}>
              .onnx
            </button>
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="error-banner" role="alert">
          <span>{errorMsg}</span>
          <button
            type="button"
            className="icon-btn icon-btn-sm"
            aria-label="Dismiss error"
            onClick={() => setErrorMsg(null)}
          >
            <CloseIcon size={14} />
          </button>
        </div>
      )}

      <main className="studio-main">
        <div className="workspace-col">
          <div className="subbar">
            <div className="sample-pills" role="group" aria-label="Demo audio samples">
              {DEMO_SAMPLES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`pill-btn ${selectedSampleUrl === s.url ? "is-active" : ""}`}
                  aria-label={s.title}
                  aria-pressed={selectedSampleUrl === s.url}
                  title={s.title}
                  onClick={() => void handleLoadSample(s.url)}
                >
                  {s.label}
                </button>
              ))}
            </div>

            <div className="segmented" role="group" aria-label="Character rig style">
              <button
                type="button"
                className={`segmented-btn ${vectorStyle === "editorial" ? "is-active" : ""}`}
                aria-pressed={vectorStyle === "editorial"}
                onClick={() => setVectorStyle("editorial")}
              >
                Editorial
              </button>
              <button
                type="button"
                className={`segmented-btn ${vectorStyle === "indie" ? "is-active" : ""}`}
                aria-pressed={vectorStyle === "indie"}
                onClick={() => setVectorStyle("indie")}
              >
                Indie
              </button>
              <button
                type="button"
                className={`segmented-btn ${vectorStyle === "custom" ? "is-active" : ""}`}
                aria-pressed={vectorStyle === "custom"}
                onClick={() => setVectorStyle("custom")}
              >
                Custom
              </button>
            </div>
          </div>

          <div className="stage-shell-wrap">
            {demoBar && (
              <div className={`demo-bar is-${demoBar.tone ?? "accent"}`} aria-hidden="true">
                <span className="demo-badge">{demoBar.badge}</span>
                <span className="demo-title">{demoBar.title}</span>
              </div>
            )}

            <CharacterStage
              shape={activeShape}
              style={vectorStyle}
              curves={lockedShape || isEdited ? undefined : activeFrame?.mouthCurves}
              lockedShape={lockedShape}
              selectedCueIdx={selectedCueIdx}
              customRig={customRig}
              onSelectShapeButton={handleSelectShapeButton}
              onUnlockPreview={() => setLockedShape(null)}
              onUpdateCustomRig={setCustomRig}
              onStageError={setErrorMsg}
            />
          </div>

          <Timeline
            peaks={waveformPeaks}
            cues={editedCues}
            duration={duration}
            currentTime={currentTime}
            theme={theme}
            fps={fps}
            selectedCueIdx={selectedCueIdx}
            canUndo={historyPast.length > 0}
            canRedo={historyFuture.length > 0}
            isEdited={isEdited}
            scrubAudio={scrubAudio}
            onChangeFps={setFps}
            onSeek={handleSeek}
            onSelectCue={setSelectedCueIdx}
            onMoveBoundary={handleMoveBoundary}
            onSplitAtPlayhead={handleSplitAtPlayhead}
            onMergeSelected={handleMergeSelected}
            onUndo={handleUndo}
            onRedo={handleRedo}
            onResetCues={handleResetCues}
            onToggleScrubAudio={() => setScrubAudio((v) => !v)}
          />
        </div>

        <aside className="inspector-col" aria-label="Export and visemes">
          {renderInspectorContent()}
        </aside>
      </main>

      <footer className="transport-dock" aria-label="Playback controls">
        <div className="dock-spacer" />

        <div className="dock-center">
          <button
            type="button"
            className="icon-btn dock-btn"
            disabled={!audioBuffer}
            aria-label={`Previous ${fps}fps frame`}
            title="Step back 1 frame (Left Arrow)"
            onClick={() => stepFrame(-1)}
          >
            <FrameBackIcon size={16} />
          </button>

          <button
            type="button"
            className="play-btn"
            disabled={!audioBuffer}
            aria-label={isPlaying ? "Pause" : "Play"}
            title={isPlaying ? "Pause (Space)" : "Play (Space)"}
            onClick={togglePlayback}
          >
            {isPlaying ? <PauseIcon size={20} /> : <PlayIcon size={20} />}
          </button>

          <button
            type="button"
            className="icon-btn dock-btn"
            disabled={!audioBuffer}
            aria-label={`Next ${fps}fps frame`}
            title="Step forward 1 frame (Right Arrow)"
            onClick={() => stepFrame(1)}
          >
            <FrameForwardIcon size={16} />
          </button>

          <span className="timecode">
            {formatTime(currentTime)} / {formatTime(duration)}s
          </span>
        </div>

        <div className="dock-right">
          <button
            type="button"
            className={`icon-btn dock-btn mobile-only ${mobileSheetOpen ? "is-active" : ""}`}
            aria-label="Open export and visemes"
            aria-expanded={mobileSheetOpen}
            title="Export & visemes"
            onClick={(e) => {
              sheetTriggerRef.current = e.currentTarget;
              setMobileSheetOpen((v) => !v);
            }}
          >
            <DownloadIcon size={17} />
          </button>
        </div>
      </footer>

      {mobileSheetOpen && (
        <div className="sheet-backdrop" onClick={closeSheet}>
          <div
            className="mobile-sheet"
            role="dialog"
            aria-label="Export and visemes"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sheet-head">
              <span className="sheet-title">{sheetTitle}</span>
              <button
                type="button"
                className="icon-btn icon-btn-sm"
                aria-label="Close panel"
                onClick={closeSheet}
              >
                <CloseIcon size={16} />
              </button>
            </div>
            <div className="sheet-body">{renderInspectorContent()}</div>
          </div>
        </div>
      )}
    </div>
  );
}
