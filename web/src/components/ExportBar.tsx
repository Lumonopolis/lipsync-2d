import { useState } from "react";
import {
  toAfterEffectsJsx,
  toBlenderPython,
  toGodotTres,
  toLive2DJson,
  toMohoDat,
  toRhubarbJson,
  toRhubarbTsv,
  toRhubarbXml,
  toSpineJson,
  toUnityAnim,
  type FramePrediction,
  type LipSyncCue,
  type RhubarbShape,
  type TimelineFps,
} from "lipsync-2d-web";
import { ArchiveIcon, DownloadIcon } from "./Icons.tsx";

interface ExportBarProps {
  cues: readonly LipSyncCue<RhubarbShape>[];
  frames: readonly FramePrediction[];
  duration: number;
  fps: TimelineFps;
  soundFile: string;
  onExportPngZip: () => Promise<void>;
  highlightExport?: string | null;
}

function downloadText(filename: string, content: string, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ExportBar({
  cues,
  frames,
  duration,
  fps,
  soundFile,
  onExportPngZip,
  highlightExport = null,
}: ExportBarProps) {
  const [exportingZip, setExportingZip] = useState(false);
  const hasCues = cues.length > 0;
  const baseName = soundFile.replace(/\.[^/.]+$/, "") || "lipsync";

  const handleZip = async () => {
    if (!hasCues || exportingZip) return;
    setExportingZip(true);
    try {
      await onExportPngZip();
    } finally {
      setExportingZip(false);
    }
  };

  return (
    <div className="rail-group" aria-label="Export lip-sync">
      <div className="section-head">
        <span className="details-title">
          <DownloadIcon size={14} />
          Export
        </span>
        <span className="export-fps-tag">{fps} fps</span>
      </div>

      <button
        type="button"
        data-export="png-zip"
        className={`btn btn-primary btn-full zip-btn ${highlightExport === "png-zip" ? "is-highlight" : ""}`}
        disabled={!hasCues || exportingZip}
        aria-label="Download transparent PNG frame sequence zip"
        title="Transparent PNG sequence + cues.json (.zip)"
        onClick={() => void handleZip()}
      >
        <ArchiveIcon size={14} />
        {exportingZip ? "Rendering…" : "PNG Sequence .zip"}
      </button>

      <div className="export-grid">
        <button
          type="button"
          data-export="ae"
          className={`chip-btn ${highlightExport === "ae" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download After Effects ExtendScript .jsx"
          title="After Effects ExtendScript (.jsx)"
          onClick={() => downloadText(`${baseName}_ae.jsx`, toAfterEffectsJsx(cues, fps), "application/javascript")}
        >
          AE .jsx
        </button>
        <button
          type="button"
          data-export="moho"
          className={`chip-btn ${highlightExport === "moho" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Moho and OpenToonz .dat"
          title="Moho / OpenToonz (.dat)"
          onClick={() => downloadText(`${baseName}.dat`, toMohoDat(cues, fps), "text/plain")}
        >
          Moho .dat
        </button>
        <button
          type="button"
          data-export="spine"
          className={`chip-btn ${highlightExport === "spine" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Spine 2D JSON"
          title="Spine 2D 4.x JSON"
          onClick={() => downloadText(`${baseName}_spine.json`, toSpineJson(cues, baseName), "application/json")}
        >
          Spine
        </button>
        <button
          type="button"
          data-export="unity"
          className={`chip-btn ${highlightExport === "unity" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Unity AnimationClip .anim"
          title="Unity AnimationClip (.anim)"
          onClick={() => downloadText(`${baseName}.anim`, toUnityAnim(cues, frames, fps, baseName), "text/yaml")}
        >
          Unity
        </button>
        <button
          type="button"
          data-export="godot"
          className={`chip-btn ${highlightExport === "godot" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Godot Animation .tres"
          title="Godot 4 .tres"
          onClick={() => downloadText(`${baseName}.tres`, toGodotTres(cues, duration), "text/plain")}
        >
          Godot
        </button>
        <button
          type="button"
          data-export="blender"
          className={`chip-btn ${highlightExport === "blender" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Blender Python script"
          title="Blender 5 .py"
          onClick={() => downloadText(`${baseName}_blender.py`, toBlenderPython(cues, fps), "text/x-python;charset=utf-8")}
        >
          Blender
        </button>
        <button
          type="button"
          data-export="live2d"
          className={`chip-btn ${highlightExport === "live2d" ? "is-highlight" : ""}`}
          disabled={frames.length === 0}
          aria-label="Download Live2D JSON"
          title="Live2D JSON"
          onClick={() => downloadText(`${baseName}_live2d.json`, toLive2DJson(frames, 50), "application/json")}
        >
          Live2D
        </button>
        <button
          type="button"
          data-export="json"
          className={`chip-btn ${highlightExport === "json" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Rhubarb JSON"
          title="Rhubarb JSON"
          onClick={() => downloadText(`${baseName}.json`, toRhubarbJson(cues, duration, soundFile), "application/json")}
        >
          JSON
        </button>
        <button
          type="button"
          data-export="tsv"
          className={`chip-btn ${highlightExport === "tsv" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Rhubarb TSV"
          title="Rhubarb TSV"
          onClick={() => downloadText(`${baseName}.tsv`, toRhubarbTsv(cues), "text/tab-separated-values")}
        >
          TSV
        </button>
        <button
          type="button"
          data-export="xml"
          className={`chip-btn ${highlightExport === "xml" ? "is-highlight" : ""}`}
          disabled={!hasCues}
          aria-label="Download Rhubarb XML"
          title="Rhubarb XML"
          onClick={() => downloadText(`${baseName}.xml`, toRhubarbXml(cues, duration, soundFile), "application/xml")}
        >
          XML
        </button>
      </div>
    </div>
  );
}
