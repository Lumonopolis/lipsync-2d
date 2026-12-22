import { useEffect, useRef } from "react";
import type { LipSyncCue, RhubarbShape } from "lipsync-2d-web";

interface TimelineProps {
  peaks: Float32Array | null;
  cues: readonly LipSyncCue<RhubarbShape>[];
  duration: number;
  currentTime: number;
  theme: "light" | "dark";
  onSeek: (timeSec: number) => void;
}

const SHAPE_COLORS: Record<RhubarbShape, string> = {
  X: "#73706a",
  A: "#c74b50",
  B: "#437fb5",
  C: "#4e9a62",
  D: "#d27d2d",
  E: "#9b59b6",
  F: "#2b9eb3",
  G: "#c29224",
  H: "#d65a8a",
};

const PAD_X = 8;

export function Timeline({ peaks, cues, duration, currentTime, theme, onSeek }: TimelineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  const seekFromClientX = (clientX: number) => {
    const canvas = canvasRef.current;
    if (!canvas || duration <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - PAD_X * 2);
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left - PAD_X) / plotW));
    onSeek(ratio * duration);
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
    const cueH = 22;
    const cueTop = height - cueH - 4;
    const waveHeight = cueTop - 6;
    const waveCenterY = 4 + waveHeight / 2;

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
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (const cue of cues) {
        const x0 = PAD_X + (cue.start / duration) * plotW;
        const x1 = PAD_X + (cue.end / duration) * plotW;
        const w = Math.max(1, x1 - x0);
        ctx.fillStyle = SHAPE_COLORS[cue.value] ?? "#73706a";
        ctx.fillRect(x0, cueTop, Math.max(1, w - 1), cueH);
        if (w >= 14) {
          ctx.fillStyle = "#ffffff";
          ctx.fillText(cue.value, x0 + w / 2, cueTop + cueH / 2);
        }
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
  }, [peaks, cues, duration, currentTime, theme]);

  return (
    <div
      className="timeline-canvas-wrap"
      role="slider"
      aria-label="Audio timeline"
      aria-valuemin={0}
      aria-valuemax={Math.round(duration * 100) / 100}
      aria-valuenow={Math.round(currentTime * 100) / 100}
      tabIndex={0}
      onPointerDown={(e) => {
        draggingRef.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
        seekFromClientX(e.clientX);
      }}
      onPointerMove={(e) => {
        if (draggingRef.current) {
          seekFromClientX(e.clientX);
        }
      }}
      onPointerUp={(e) => {
        draggingRef.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      }}
      onPointerCancel={() => {
        draggingRef.current = false;
      }}
    >
      <canvas ref={canvasRef} className="timeline-canvas" />
    </div>
  );
}
