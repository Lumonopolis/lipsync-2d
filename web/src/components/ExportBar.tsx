import { useEffect, useState } from "react";
import {
  cuesToOpenness,
  toAfterEffectsJsx,
  toBlenderPython,
  toGodotTres,
  toLive2DMotion3Json,
  toMohoDat,
  toPsdToolkitLab,
  toRhubarbJson,
  toRhubarbTsv,
  toRhubarbXml,
  toSpineJson,
  toUnityAnim,
  type FramePrediction,
  type LipSyncCue,
  type MouthSetMode,
  type RhubarbShape,
  type TimelineFps,
} from "lipsync-2d-web";

interface ExportBarProps {
  cues: readonly LipSyncCue<RhubarbShape>[];
  labCues?: readonly LipSyncCue<RhubarbShape>[];
  frames: readonly FramePrediction[];
  duration: number;
  fps: TimelineFps;
  mouthSet?: MouthSetMode;
  soundFile: string;
  revision?: number;
  onExportPngZip: () => Promise<string | undefined>;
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
  labCues,
  frames,
  duration,
  fps,
  mouthSet = "rhubarb",
  soundFile,
  revision = 0,
  onExportPngZip,
}: ExportBarProps) {
  const [exportingZip, setExportingZip] = useState(false);
  const hasCues = cues.length > 0;
  const baseName = soundFile.replace(/\.[^/.]+$/, "") || "lipsync";

  const [sent, setSent] = useState({ key: "", file: "" });
  useEffect(() => {
    setSent({ key: "", file: "" });
  }, [soundFile, revision]);
  const exportedTextCues: readonly LipSyncCue<string>[] =
    mouthSet === "openness4"
      ? cuesToOpenness(cues, 4, false)
      : mouthSet === "openness3"
        ? cuesToOpenness(cues, 3, false)
        : cues;
  const formats = [
    { key: "ae", label: "AE .jsx", title: "After Effects ExtendScript (.jsx)", file: `${baseName}_ae.jsx`, save: (file: string) => downloadText(file, toAfterEffectsJsx(cues, fps, "Mouth", true, mouthSet), "application/javascript") },
    { key: "moho", label: "Moho .dat", title: "Moho / OpenToonz (.dat)", file: `${baseName}.dat`, save: (file: string) => downloadText(file, toMohoDat(cues, fps, false, mouthSet), "text/plain") },
    { key: "spine", label: "Spine", title: "Spine 2D 4.x JSON", file: `${baseName}_spine.json`, save: (file: string) => downloadText(file, toSpineJson(cues, baseName), "application/json") },
    { key: "unity", label: "Unity", title: "Unity AnimationClip (.anim)", file: `${baseName}.anim`, save: (file: string) => downloadText(file, toUnityAnim(cues, frames, fps, baseName), "text/yaml") },
    { key: "godot", label: "Godot", title: "Godot 4 .tres", file: `${baseName}.tres`, save: (file: string) => downloadText(file, toGodotTres(cues, duration), "text/plain") },
    { key: "blender", label: "Blender", title: "Blender 5 .py", file: `${baseName}_blender.py`, save: (file: string) => downloadText(file, toBlenderPython(cues, fps), "text/x-python;charset=utf-8") },
    { key: "motion3", label: "Live2D .motion3", title: "Live2D Cubism 3/4/5 .motion3.json", file: `${baseName}.motion3.json`, save: (file: string) => downloadText(file, toLive2DMotion3Json(frames, cues, fps, true, mouthSet === "anime"), "application/json") },
    { key: "lab", label: "AviUtl .lab", title: "AviUtl2 / PSDToolKit 5-vowel .lab", file: `${baseName}.lab`, save: (file: string) => downloadText(file, toPsdToolkitLab(labCues ?? cues), "text/plain") },
    { key: "json", label: "JSON", title: "Rhubarb / Kuchipaku JSON (.json)", file: `${baseName}.json`, save: (file: string) => downloadText(file, toRhubarbJson(exportedTextCues, duration, soundFile), "application/json") },
    { key: "tsv", label: "TSV", title: "Rhubarb / Kuchipaku TSV (.tsv)", file: `${baseName}.tsv`, save: (file: string) => downloadText(file, toRhubarbTsv(exportedTextCues), "text/tab-separated-values") },
    { key: "xml", label: "XML", title: "Rhubarb / Kuchipaku XML (.xml)", file: `${baseName}.xml`, save: (file: string) => downloadText(file, toRhubarbXml(exportedTextCues, duration, soundFile), "application/xml") },
  ];

  async function zip() {
    setExportingZip(true);
    try {
      const file = await onExportPngZip();
      if (file) setSent({ key: "png-zip", file });
    } finally {
      setExportingZip(false);
    }
  }

  return (
    <section id="deliver" className="xs" aria-label="Deliver">
      <div>
        <span className="lg">Deliver</span>
        {sent.file && (
          <>
            <span className="lg">Sent</span>
            <output className="kl" id="sent" title={sent.file}>{sent.file}</output>
          </>
        )}
      </div>
      <div className="formats">
        <button data-export="png-zip" className={sent.key === "png-zip" ? "dl done" : "dl"}
          title="Transparent PNG sequence and cues.json · original vector or custom rig"
          disabled={!hasCues || exportingZip} onClick={zip}>
          <i aria-hidden/>{exportingZip ? "Rendering…" : "PNG seq · zip"}
        </button>
        {formats.map(({ key, label, title, file, save }) => (
          <button key={key} data-export={key} className={sent.key === key ? "dl done" : "dl"}
            title={title} disabled={key === "motion3" ? !frames.length : !hasCues}
            onClick={() => { save(file); setSent({ key, file }); }}>
            <i aria-hidden/>{label}
          </button>
        ))}
      </div>
    </section>
  );
}
