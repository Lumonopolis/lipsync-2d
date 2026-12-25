import { useEffect, useRef, useState } from "react";
import type { LipSyncCue, RhubarbShape, TimelineFps } from "lipsync-2d-web";
import { MergeIcon, RedoIcon, ResetIcon, SplitIcon, UndoIcon, VolumeIcon } from "./Icons.tsx";

interface TimelineProps {
  peaks: Float32Array | null;
  cues: readonly LipSyncCue<RhubarbShape>[];
  duration: number;
  currentTime: number;
  theme: "light" | "dark";
  fps: TimelineFps;
  selectedCueIdx: number | null;
  canUndo: boolean;
  canRedo: boolean;
  isEdited: boolean;
  scrubAudio: boolean;
  onChangeFps: (fps: TimelineFps) => void;
  onSeek: (timeSec: number, scrub?: boolean) => void;
  onSelectCue: (idx: number | null) => void;
  onMoveBoundary: (rightCueIdx: number, targetSec: number, mode: "preview" | "commit" | "cancel") => void;
  onSplitAtPlayhead: () => void;
  onMergeSelected: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onResetCues: () => void;
  onToggleScrubAudio: () => void;
}

const SHAPE_COLORS: Record<RhubarbShape, string> = {
  X: "#5c5954",
  A: "#b5383e",
  B: "#2d6496",
  C: "#2e7340",
  D: "#a65912",
  E: "#7c4296",
  F: "#1b7082",
  G: "#8a640b",
  H: "#a63460",
};

const PAD_X = 8;
const CUE_H = 26;
const CUE_BOTTOM = 4;
const BOUNDARY_HIT_PX = 7;

type DragMode =
  | { kind: "none" }
  | { kind: "scrub" }
  | { kind: "boundary"; rightIdx: number; moved: boolean };

export function Timeline({
  peaks,
  cues,
  duration,
  currentTime,
  theme,
  fps,
  selectedCueIdx,
  canUndo,
  canRedo,
  isEdited,
  scrubAudio,
  onChangeFps,
  onSeek,
  onSelectCue,
  onMoveBoundary,
  onSplitAtPlayhead,
  onMergeSelected,
  onUndo,
  onRedo,
  onResetCues,
  onToggleScrubAudio,
}: TimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<DragMode>({ kind: "none" });
  const [hoverBoundary, setHoverBoundary] = useState<number | null>(null);

  const clientXToTime = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0) return 0;
    const rect = canvas.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - PAD_X * 2);
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left - PAD_X) / plotW));
    return ratio * duration;
  };

  const hitTestCueZone = (clientX: number, clientY: number): { inCueRow: boolean; boundaryRightIdx: number | null; cueIdx: number | null } => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0 || cues.length === 0) {
      return { inCueRow: false, boundaryRightIdx: null, cueIdx: null };
    }
    const rect = canvas.getBoundingClientRect();
    const y = clientY - rect.top;
    const x = clientX - rect.left;
    const cueTop = rect.height - CUE_H - CUE_BOTTOM;
    const inCueRow = y >= cueTop - 2 && y <= rect.height;
    if (!inCueRow) return { inCueRow: false, boundaryRightIdx: null, cueIdx: null };

    const plotW = Math.max(1, rect.width - PAD_X * 2);
    // Check interior shared boundaries first for crisp drag-resize handles
    let bestBoundary: number | null = null;
    let bestDist = BOUNDARY_HIT_PX + 1;
    for (let i = 1; i < cues.length; i++) {
      const bx = PAD_X + (cues[i]!.start / duration) * plotW;
      const dist = Math.abs(x - bx);
      if (dist <= BOUNDARY_HIT_PX && dist < bestDist) {
        bestDist = dist;
        bestBoundary = i;
      }
    }
    if (bestBoundary !== null) {
      return { inCueRow: true, boundaryRightIdx: bestBoundary, cueIdx: null };
    }

    const t = clientXToTime(clientX);
    let hitIdx: number | null = null;
    for (let i = 0; i < cues.length; i++) {
      const c = cues[i]!;
      if (t >= c.start && (i === cues.length - 1 ? t <= c.end : t < c.end)) {
        hitIdx = i;
        break;
      }
    }
    return { inCueRow: true, boundaryRightIdx: null, cueIdx: hitIdx };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width === 0 || height === 0) return;

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const styles = getComputedStyle(document.documentElement);
    const waveColor = styles.getPropertyValue("--accent").trim() || "#2e6fa7";
    const gridColor = styles.getPropertyValue("--border-default").trim() || "#d6cfc3";
    const playheadColor = styles.getPropertyValue("--error").trim() || "#c73737";

    ctx.clearRect(0, 0, width, height);

    const plotW = Math.max(1, width - PAD_X * 2);
    const cueTop = height - CUE_H - CUE_BOTTOM;
    const waveHeight = cueTop - 6;
    const waveCenterY = 4 + waveHeight / 2;

    // Subtle FPS frame ticks along top of cue lane
    if (duration > 0) {
      const totalFrames = Math.ceil(duration * fps);
      const stepFrames = totalFrames > 160 ? Math.ceil(totalFrames / 80) : 1;
      ctx.strokeStyle = gridColor;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1;
      for (let f = 0; f <= totalFrames; f += stepFrames) {
        const fx = PAD_X + ((f / fps) / duration) * plotW;
        if (fx > PAD_X + plotW) break;
        ctx.beginPath();
        ctx.moveTo(fx, cueTop - 4);
        ctx.lineTo(fx, cueTop);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD_X, waveCenterY);
    ctx.lineTo(PAD_X + plotW, waveCenterY);
    ctx.stroke();

    if (peaks && peaks.length > 0) {
      ctx.fillStyle = waveColor;
      ctx.globalAlpha = 0.72;
      const barCount = peaks.length;
      const step = plotW / barCount;
      for (let i = 0; i < barCount; i++) {
        const amp = Math.max(0.03, peaks[i] ?? 0);
        const h = amp * Math.max(8, waveHeight - 8);
        const x = PAD_X + i * step;
        ctx.fillRect(x, waveCenterY - h / 2, Math.max(1, step - 0.5), h);
      }
      ctx.globalAlpha = 1;
    }

    if (duration > 0 && cues.length > 0) {
      ctx.font = "bold 11.5px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (let i = 0; i < cues.length; i++) {
        const cue = cues[i]!;
        const x0 = PAD_X + (cue.start / duration) * plotW;
        const x1 = PAD_X + (cue.end / duration) * plotW;
        const w = Math.max(1, x1 - x0);
        const isSel = selectedCueIdx === i;

        ctx.fillStyle = SHAPE_COLORS[cue.value] ?? "#73706a";
        ctx.fillRect(x0, cueTop, Math.max(1, w - 1), CUE_H);

        if (isSel) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.strokeRect(x0 + 1, cueTop + 1, Math.max(1, w - 3), CUE_H - 2);
        }

        if (w >= 14) {
          ctx.fillStyle = "#ffffff";
          ctx.fillText(cue.value, x0 + w / 2, cueTop + CUE_H / 2);
        }
      }

      // Highlight active/hovered boundary grab handle
      const activeB =
        dragRef.current.kind === "boundary" ? dragRef.current.rightIdx : hoverBoundary;
      if (activeB !== null && activeB > 0 && activeB < cues.length) {
        const bx = PAD_X + (cues[activeB]!.start / duration) * plotW;
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(bx - 2, cueTop - 2, 4, CUE_H + 4);
      }
    }

    if (duration > 0) {
      const px = PAD_X + Math.min(plotW, Math.max(0, (currentTime / duration) * plotW));
      ctx.strokeStyle = playheadColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();

      ctx.fillStyle = playheadColor;
      ctx.beginPath();
      ctx.moveTo(px - 5, 0);
      ctx.lineTo(px + 5, 0);
      ctx.lineTo(px, 7);
      ctx.closePath();
      ctx.fill();
    }
  }, [peaks, cues, duration, currentTime, theme, fps, selectedCueIdx, hoverBoundary]);

  const selCue =
    selectedCueIdx !== null && selectedCueIdx >= 0 && selectedCueIdx < cues.length
      ? cues[selectedCueIdx]!
      : null;

  return (
    <div className="timeline-shell">
      <div className="timeline-toolbar" role="toolbar" aria-label="Cue timeline editor">
        <div className="tl-group">
          <div className="segmented segmented-xs" role="group" aria-label="Snap FPS">
            {([12, 24, 30] as const).map((f) => (
              <button
                key={f}
                type="button"
                className={`segmented-btn ${fps === f ? "is-active" : ""}`}
                aria-pressed={fps === f}
                title={`Snap to ${f} fps`}
                onClick={() => onChangeFps(f)}
              >
                {f}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="tl-btn"
            disabled={cues.length === 0}
            aria-label="Split cue at playhead"
            title="Split cue (S)"
            onClick={onSplitAtPlayhead}
          >
            <SplitIcon size={13} />
          </button>
          <button
            type="button"
            className="tl-btn"
            disabled={selectedCueIdx === null || cues.length <= 1}
            aria-label="Merge selected cue with neighbor"
            title="Merge cue (M)"
            onClick={onMergeSelected}
          >
            <MergeIcon size={13} />
          </button>

          <button
            type="button"
            className="tl-btn"
            disabled={!canUndo}
            aria-label="Undo cue edit"
            title="Undo (Cmd/Ctrl+Z)"
            onClick={onUndo}
          >
            <UndoIcon size={13} />
          </button>
          <button
            type="button"
            className="tl-btn"
            disabled={!canRedo}
            aria-label="Redo cue edit"
            title="Redo (Cmd/Ctrl+Shift+Z)"
            onClick={onRedo}
          >
            <RedoIcon size={13} />
          </button>

          {isEdited && (
            <button
              type="button"
              className="tl-btn"
              aria-label="Reset cues to AI output"
              title="Reset to AI cues"
              onClick={onResetCues}
            >
              <ResetIcon size={13} />
            </button>
          )}
        </div>

        <div className="tl-group">
          {selCue && (
            <span className="cue-pill" aria-live="polite">
              #{selectedCueIdx! + 1} · <b>{selCue.value}</b> · {selCue.start.toFixed(2)}–{selCue.end.toFixed(2)}s
            </span>
          )}
          <button
            type="button"
            className={`tl-btn ${scrubAudio ? "is-active" : ""}`}
            aria-label={scrubAudio ? "Mute audio scrub" : "Enable audio scrub"}
            aria-pressed={scrubAudio}
            title={scrubAudio ? "Audio scrub on" : "Audio scrub off"}
            onClick={onToggleScrubAudio}
          >
            <VolumeIcon size={13} muted={!scrubAudio} />
          </button>
        </div>
      </div>

      <div
        className={`timeline-canvas-wrap ${hoverBoundary !== null ? "is-resizing" : ""}`}
        role="slider"
        aria-label="Interactive audio and cue timeline"
        aria-valuemin={0}
        aria-valuemax={Math.round(duration * 100) / 100}
        aria-valuenow={Math.round(currentTime * 100) / 100}
        tabIndex={0}
        onPointerDown={(e) => {
          const hit = hitTestCueZone(e.clientX, e.clientY);
          e.currentTarget.setPointerCapture(e.pointerId);
          if (hit.boundaryRightIdx !== null) {
            dragRef.current = { kind: "boundary", rightIdx: hit.boundaryRightIdx, moved: false };
            onSelectCue(hit.boundaryRightIdx);
            return;
          }
          if (hit.inCueRow && hit.cueIdx !== null) {
            onSelectCue(hit.cueIdx);
            const c = cues[hit.cueIdx]!;
            onSeek(Math.min(c.end - 0.005, Math.max(c.start + 0.005, clientXToTime(e.clientX))), true);
            dragRef.current = { kind: "none" };
            return;
          }
          dragRef.current = { kind: "scrub" };
          onSeek(clientXToTime(e.clientX), true);
        }}
        onPointerMove={(e) => {
          if (dragRef.current.kind === "boundary") {
            dragRef.current.moved = true;
            const idx = dragRef.current.rightIdx;
            const rawT = clientXToTime(e.clientX);
            const left = cues[idx - 1];
            const right = cues[idx];
            const step = 1 / Math.max(1, fps);
            const snappedT = Math.round(rawT * fps) / fps;
            const clampedT =
              left && right
                ? Math.min(right.end - step, Math.max(left.start + step, snappedT))
                : rawT;
            onMoveBoundary(idx, clampedT, "preview");
            onSeek(clampedT, true);
            return;
          }
          if (dragRef.current.kind === "scrub") {
            onSeek(clientXToTime(e.clientX), true);
            return;
          }
          const hit = hitTestCueZone(e.clientX, e.clientY);
          if (hit.boundaryRightIdx !== hoverBoundary) {
            setHoverBoundary(hit.boundaryRightIdx);
          }
        }}
        onPointerUp={(e) => {
          if (dragRef.current.kind === "boundary") {
            if (dragRef.current.moved) {
              onMoveBoundary(dragRef.current.rightIdx, clientXToTime(e.clientX), "commit");
            } else {
              onMoveBoundary(dragRef.current.rightIdx, 0, "cancel");
            }
          }
          dragRef.current = { kind: "none" };
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        onPointerLeave={() => {
          if (dragRef.current.kind === "none") setHoverBoundary(null);
        }}
        onPointerCancel={() => {
          if (dragRef.current.kind === "boundary") {
            onMoveBoundary(dragRef.current.rightIdx, 0, "cancel");
          }
          dragRef.current = { kind: "none" };
          setHoverBoundary(null);
        }}
      >
        <canvas ref={canvasRef} className="timeline-canvas" />
      </div>
    </div>
  );
}
