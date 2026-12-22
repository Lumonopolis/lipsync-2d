import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FRAME_DURATION_SEC,
  LipSyncEngine,
  type AnalysisResult,
  type FramePrediction,
  type InferenceBackend,
  type LipSyncCue,
  type RhubarbShape,
  type StreamingMicHandle,
} from "lipsync-2d-web";
import { CharacterStage, type VectorStyle } from "./components/CharacterStage.tsx";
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

export function App() {
  const engineRef = useRef<LipSyncEngine | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const micHandleRef = useRef<StreamingMicHandle | null>(null);
  const rafRef = useRef<number | null>(null);
  const playStartCtxTimeRef = useRef(0);
  const playStartOffsetRef = useRef(0);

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

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const [isMicActive, setIsMicActive] = useState(false);
  const [liveFrame, setLiveFrame] = useState<FramePrediction | null>(null);

  const [vectorStyle, setVectorStyle] = useState<VectorStyle>("editorial");
  const [lockedShape, setLockedShape] = useState<RhubarbShape | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const getAudioContext = useCallback(() => {
    if (!audioCtxRef.current || audioCtxRef.current.state === "closed") {
      audioCtxRef.current = new AudioContext();
    }
    return audioCtxRef.current;
  }, []);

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

  const runAnalysis = useCallback(async (buf: AudioBuffer) => {
    const engine = engineRef.current;
    if (!engine || !engine.isLoaded()) {
      setAnalysis(null);
      return;
    }
    setIsAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await engine.analyzeAudio(buf);
      setAnalysis(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setAnalysis(null);
    } finally {
      setIsAnalyzing(false);
    }
  }, []);

  const loadDefaultModel = useCallback(async () => {
    const engine = engineRef.current ?? new LipSyncEngine({ wasmPaths: ORT_WASM_BASE });
    engineRef.current = engine;
    setModelStatus("loading");
    try {
      let activeBackend: InferenceBackend;
      let streamUrl = DEFAULT_STREAM_MODEL_URL;
      try {
        activeBackend = await engine.loadModel(DEFAULT_MODEL_URL);
      } catch {
        activeBackend = await engine.loadModel(FALLBACK_HF_MODEL_URL);
        streamUrl = FALLBACK_HF_STREAM_URL;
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
    };
  }, [loadDefaultModel, stopPlayback]);

  useEffect(() => {
    if (modelStatus === "ready" && audioBuffer && !analysis && !isAnalyzing) {
      void runAnalysis(audioBuffer);
    }
  }, [modelStatus, audioBuffer, analysis, isAnalyzing, runAnalysis]);

  const loadAudioArrayBuffer = useCallback(
    async (arrayBuf: ArrayBuffer, name: string, custom: boolean) => {
      stopPlayback();
      setErrorMsg(null);
      try {
        const ctx = getAudioContext();
        const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
        setAudioBuffer(decoded);
        setAudioFileName(name);
        setIsCustomAudio(custom);
        setWaveformPeaks(computeWaveformPeaks(decoded));
        setCurrentTime(0);
        setAnalysis(null);
        setLockedShape(null);
        if (engineRef.current?.isLoaded()) {
          await runAnalysis(decoded);
        }
      } catch (err) {
        setErrorMsg(`Failed to decode audio (${name}): ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [getAudioContext, runAnalysis, stopPlayback],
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
        if (audioBuffer) {
          await runAnalysis(audioBuffer);
        }
      } catch (err) {
        setModelStatus("missing");
        setBackend(null);
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    },
    [audioBuffer, runAnalysis],
  );

  const startPlaybackFrom = useCallback(
    async (offsetSec: number) => {
      if (!audioBuffer) return;
      stopPlayback();
      const ctx = getAudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }

      const clampedOffset = Math.min(Math.max(0, offsetSec), Math.max(0, audioBuffer.duration - 0.01));
      const src = ctx.createBufferSource();
      src.buffer = audioBuffer;
      src.connect(ctx.destination);

      playStartCtxTimeRef.current = ctx.currentTime;
      playStartOffsetRef.current = clampedOffset;
      sourceNodeRef.current = src;

      src.onended = () => {
        if (sourceNodeRef.current === src) {
          stopPlayback();
          setCurrentTime(0);
        }
      };

      src.start(0, clampedOffset);
      setIsPlaying(true);

      const tick = () => {
        if (!sourceNodeRef.current) return;
        const elapsed = ctx.currentTime - playStartCtxTimeRef.current;
        const nextTime = playStartOffsetRef.current + elapsed;
        if (nextTime >= audioBuffer.duration) {
          stopPlayback();
          setCurrentTime(audioBuffer.duration);
          return;
        }
        setCurrentTime(nextTime);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [audioBuffer, getAudioContext, stopPlayback],
  );

  const togglePlayback = useCallback(() => {
    if (!audioBuffer) return;
    if (isPlaying) {
      const ctx = audioCtxRef.current;
      const pauseAt = ctx
        ? Math.min(audioBuffer.duration, playStartOffsetRef.current + (ctx.currentTime - playStartCtxTimeRef.current))
        : currentTime;
      stopPlayback();
      setCurrentTime(pauseAt);
    } else {
      const startAt = currentTime >= audioBuffer.duration - 0.03 ? 0 : currentTime;
      void startPlaybackFrom(startAt);
    }
  }, [audioBuffer, currentTime, isPlaying, startPlaybackFrom, stopPlayback]);

  const handleSeek = useCallback(
    (timeSec: number) => {
      if (!audioBuffer) return;
      const clamped = Math.min(Math.max(0, timeSec), audioBuffer.duration);
      setCurrentTime(clamped);
      if (isPlaying) {
        void startPlaybackFrom(clamped);
      }
    },
    [audioBuffer, isPlaying, startPlaybackFrom],
  );

  const stepFrame = useCallback(
    (deltaFrames: number) => {
      if (!audioBuffer) return;
      stopPlayback();
      setCurrentTime((prev) =>
        Math.min(audioBuffer.duration, Math.max(0, Math.round((prev + deltaFrames * FRAME_DURATION_SEC) * 50) / 50)),
      );
    },
    [audioBuffer, stopPlayback],
  );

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
      if (e.key === "Escape" && mobileSheetOpen) {
        closeSheet();
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlayback();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepFrame(1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [closeSheet, mobileSheetOpen, stepFrame, togglePlayback]);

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
    if (analysis) {
      const cueShape = findCueAtTime(analysis.rhubarbCues, currentTime);
      if (cueShape) return cueShape;
    }
    return activeFrame?.rhubarb9 ?? "X";
  }, [activeFrame, analysis, currentTime, isMicActive, liveFrame, lockedShape]);

  const duration = audioBuffer?.duration ?? analysis?.duration ?? 0;
  const sheetTitle = isCustomAudio
    ? `Export · ${audioFileName.replace(/\.[^/.]+$/, "")}`
    : "Export & Inspector";

  const renderInspectorContent = () => (
    <>
      <ExportBar
        cues={analysis?.rhubarbCues ?? []}
        frames={analysis?.frames ?? []}
        duration={duration}
        soundFile={audioFileName}
      />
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
        const audioFile = files[0]!;
        setSelectedSampleUrl("");
        void audioFile.arrayBuffer().then((buf) => loadAudioArrayBuffer(buf, audioFile.name, true));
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
            void f.arrayBuffer().then((buf) => loadAudioArrayBuffer(buf, f.name, true));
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
            </div>
          </div>

          <CharacterStage
            shape={activeShape}
            style={vectorStyle}
            curves={lockedShape ? undefined : activeFrame?.mouthCurves}
            lockedShape={lockedShape}
            onSelectPreviewShape={setLockedShape}
          />

          <Timeline
            peaks={waveformPeaks}
            cues={analysis?.rhubarbCues ?? []}
            duration={duration}
            currentTime={currentTime}
            theme={theme}
            onSeek={handleSeek}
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
            aria-label="Previous 20ms frame"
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
            aria-label="Next 20ms frame"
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
