import {
  toBlenderPython,
  toGodotTres,
  toLive2DJson,
  toRhubarbJson,
  toRhubarbTsv,
  toRhubarbXml,
  type FramePrediction,
  type LipSyncCue,
  type RhubarbShape,
} from "lipsync-2d-web";
import { DownloadIcon } from "./Icons.tsx";

interface ExportBarProps {
  cues: readonly LipSyncCue<RhubarbShape>[];
  frames: readonly FramePrediction[];
  duration: number;
  soundFile: string;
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
  URL.revokeObjectURL(url);
}

export function ExportBar({ cues, frames, duration, soundFile }: ExportBarProps) {
  const hasCues = cues.length > 0;
  const baseName = soundFile.replace(/\.[^/.]+$/, "") || "lipsync";

  return (
    <div className="rail-group" aria-label="Export lip-sync">
      <div className="section-head">
        <span className="details-title">
          <DownloadIcon size={14} />
          Export
        </span>
      </div>
      <div className="export-grid">
        <button
          type="button"
          className="chip-btn"
          disabled={!hasCues}
          aria-label="Download Rhubarb JSON"
          title="Rhubarb JSON"
          onClick={() => downloadText(`${baseName}.json`, toRhubarbJson(cues, duration, soundFile), "application/json")}
        >
          JSON
        </button>
        <button
          type="button"
          className="chip-btn"
          disabled={!hasCues}
          aria-label="Download Rhubarb TSV"
          title="Rhubarb TSV"
          onClick={() => downloadText(`${baseName}.tsv`, toRhubarbTsv(cues), "text/tab-separated-values")}
        >
          TSV
        </button>
        <button
          type="button"
          className="chip-btn"
          disabled={!hasCues}
          aria-label="Download Rhubarb XML"
          title="Rhubarb XML"
          onClick={() => downloadText(`${baseName}.xml`, toRhubarbXml(cues, duration, soundFile), "application/xml")}
        >
          XML
        </button>
        <button
          type="button"
          className="chip-btn"
          disabled={frames.length === 0}
          aria-label="Download Live2D JSON"
          title="Live2D JSON"
          onClick={() => downloadText(`${baseName}_live2d.json`, toLive2DJson(frames, 50), "application/json")}
        >
          Live2D
        </button>
        <button
          type="button"
          className="chip-btn"
          disabled={!hasCues}
          aria-label="Download Godot Animation .tres"
          title="Godot .tres"
          onClick={() => downloadText(`${baseName}.tres`, toGodotTres(cues, duration), "text/plain")}
        >
          Godot
        </button>
        <button
          type="button"
          className="chip-btn"
          disabled={!hasCues}
          aria-label="Download Blender Python script"
          title="Blender .py"
          onClick={() => downloadText(`${baseName}_blender.py`, toBlenderPython(cues, 24), "text/x-python;charset=utf-8")}
        >
          Blender
        </button>
      </div>
    </div>
  );
}
