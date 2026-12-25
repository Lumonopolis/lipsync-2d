import { toRhubarbJson, type LipSyncCue, type RhubarbShape } from "lipsync-2d-web";
import { loadImageFromUrl, type CustomRigConfig } from "./customRig.ts";
import { createZipArchive, type ZipEntryInput } from "./zip.ts";

function findShapeAtTime(cues: readonly LipSyncCue<RhubarbShape>[], time: number): RhubarbShape {
  for (let i = 0; i < cues.length; i++) {
    const c = cues[i]!;
    if (time >= c.start && time < c.end) return c.value;
  }
  return cues.length > 0 ? cues[cues.length - 1]!.value : "X";
}

function canvasToPngBytes(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("PNG encoding failed"));
          return;
        }
        void blob.arrayBuffer().then((buf) => resolve(new Uint8Array(buf)));
      },
      "image/png",
    );
  });
}

/**
 * Render an SVG string onto a transparent RGBA PNG Uint8Array at `size x size`.
 */
async function svgMarkupToPngBytes(svgMarkup: string, size = 512): Promise<Uint8Array> {
  const blob = new Blob([svgMarkup], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const img = await loadImageFromUrl(url);
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D unavailable");
    ctx.clearRect(0, 0, size, size);
    const scale = Math.min(size / (img.naturalWidth || 280), size / (img.naturalHeight || 260));
    const dw = (img.naturalWidth || 280) * scale;
    const dh = (img.naturalHeight || 260) * scale;
    ctx.drawImage(img, (size - dw) / 2, (size - dh) / 2, dw, dh);
    return await canvasToPngBytes(canvas);
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Render a Custom Rig (base character PNG + placed mouth sprite) for one Rhubarb shape
 * onto a transparent `size x size` PNG.
 */
async function renderCustomShapePngBytes(
  rig: CustomRigConfig,
  shape: RhubarbShape,
  baseImg: HTMLImageElement | null,
  mouthImgs: Partial<Record<RhubarbShape, HTMLImageElement>>,
  size = 512,
): Promise<Uint8Array> {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");
  ctx.clearRect(0, 0, size, size);

  if (baseImg) {
    const scale = Math.min(size / baseImg.naturalWidth, size / baseImg.naturalHeight);
    const dw = baseImg.naturalWidth * scale;
    const dh = baseImg.naturalHeight * scale;
    ctx.drawImage(baseImg, (size - dw) / 2, (size - dh) / 2, dw, dh);
  }

  const mouthImg = mouthImgs[shape] ?? mouthImgs.X;
  if (mouthImg) {
    const targetW = (rig.mouthScale / 100) * size;
    const aspect = mouthImg.naturalHeight / Math.max(1, mouthImg.naturalWidth);
    const targetH = targetW * aspect;
    const cx = (rig.mouthX / 100) * size;
    const cy = (rig.mouthY / 100) * size;
    ctx.drawImage(mouthImg, cx - targetW / 2, cy - targetH / 2, targetW, targetH);
  }

  return await canvasToPngBytes(canvas);
}

/**
 * Build a transparent PNG frame-sequence `.zip` (`frame_0001.png`..`frame_NNNN.png` + `cues.json`)
 * at the chosen FPS, caching unique rendered Rhubarb shapes for near-instant browser export.
 */
export async function exportPngSequenceZip(options: {
  cues: readonly LipSyncCue<RhubarbShape>[];
  duration: number;
  fps: number;
  soundFile: string;
  renderSvgForShape?: (shape: RhubarbShape) => string;
  customRig?: CustomRigConfig | null;
  size?: number;
}): Promise<Uint8Array> {
  const { cues, duration, fps, soundFile, renderSvgForShape, customRig, size = 512 } = options;
  const totalFrames = Math.max(1, Math.ceil(Math.max(0.02, duration) * fps));
  const usedShapes = new Set<RhubarbShape>();
  const frameShapes: RhubarbShape[] = [];
  for (let i = 0; i < totalFrames; i++) {
    const t = i / fps;
    const s = findShapeAtTime(cues, t);
    frameShapes.push(s);
    usedShapes.add(s);
  }

  const shapePngCache = new Map<RhubarbShape, Uint8Array>();

  if (customRig && (customRig.baseDataUrl || Object.keys(customRig.mouthDataUrls).length > 0)) {
    const baseImg = customRig.baseDataUrl ? await loadImageFromUrl(customRig.baseDataUrl) : null;
    const mouthImgs: Partial<Record<RhubarbShape, HTMLImageElement>> = {};
    for (const [k, url] of Object.entries(customRig.mouthDataUrls)) {
      if (url) mouthImgs[k as RhubarbShape] = await loadImageFromUrl(url);
    }
    for (const s of usedShapes) {
      shapePngCache.set(s, await renderCustomShapePngBytes(customRig, s, baseImg, mouthImgs, size));
    }
  } else if (renderSvgForShape) {
    for (const s of usedShapes) {
      shapePngCache.set(s, await svgMarkupToPngBytes(renderSvgForShape(s), size));
    }
  } else {
    throw new Error("No rig renderer available for PNG sequence export");
  }

  const entries: ZipEntryInput[] = [];
  const padDigits = Math.max(4, String(totalFrames).length);
  for (let i = 0; i < totalFrames; i++) {
    const num = String(i + 1).padStart(padDigits, "0");
    entries.push({
      name: `frame_${num}.png`,
      data: shapePngCache.get(frameShapes[i]!)!,
    });
  }

  const encoder = new TextEncoder();
  entries.push({
    name: "cues.json",
    data: encoder.encode(toRhubarbJson(cues, duration, soundFile) + "\n"),
  });

  return createZipArchive(entries);
}
