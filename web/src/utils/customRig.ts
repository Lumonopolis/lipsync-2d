import { RHUBARB_SHAPES, type RhubarbShape } from "lipsync-2d-web";

export interface CustomRigConfig {
  name: string;
  baseDataUrl: string | null;
  mouthDataUrls: Partial<Record<RhubarbShape, string>>;
  mouthX: number;     // 0..100 (% of canvas width)
  mouthY: number;     // 0..100 (% of canvas height)
  mouthScale: number; // 8..80 (% of canvas width)
}

export const EMPTY_CUSTOM_RIG: CustomRigConfig = {
  name: "Custom Rig",
  baseDataUrl: null,
  mouthDataUrls: {},
  mouthX: 50,
  mouthY: 66,
  mouthScale: 26,
};

const PRESTON_BLAIR_ALIASES: Record<string, RhubarbShape> = {
  rest: "X",
  sil: "X",
  silence: "X",
  idle: "X",
  mbp: "A",
  pp: "A",
  closed: "X",
  close: "X",
  etc: "B",
  ih: "B",
  small: "B",
  mid: "C",
  medium: "C",
  half: "C",
  ai: "D",
  aa: "D",
  open: "D",
  wide: "D",
  large: "D",
  o: "E",
  oh: "E",
  u: "F",
  ou: "F",
  wq: "F",
  fv: "G",
  ff: "G",
  l: "H",
  "閉": "X",
  "閉じ": "X",
  "閉じ口": "X",
  "閉口": "X",
  "とじ": "X",
  "ん": "X",
  "小": "B",
  "小口": "B",
  "微開": "B",
  "中": "C",
  "中口": "C",
  "半開": "C",
  "半開き": "C",
  "大": "D",
  "大口": "D",
  "開": "D",
  "開き": "D",
  "全開": "D",
  "あ": "D",
  "い": "B",
  "う": "F",
  "え": "C",
  "お": "E",
};

const OPENNESS_NUM_MAP: Record<string, RhubarbShape> = {
  "0": "X",
  "00": "X",
  "1": "B",
  "01": "B",
  "2": "C",
  "02": "C",
  "3": "D",
  "03": "D",
};

/** Infer a Rhubarb/openness shape (`X`, `A`..`H`) from a sprite filename (e.g. `mouth_A.png`, `閉.png`, `口.0.png`). */
export function matchShapeFromFilename(filename: string): RhubarbShape | null {
  const stem = filename.normalize("NFKC").replace(/\.[^/.]+$/, "").trim().replace(/^[*!#_-]+/, "");
  const lower = stem.toLowerCase();
  if (PRESTON_BLAIR_ALIASES[lower]) return PRESTON_BLAIR_ALIASES[lower]!;
  if (OPENNESS_NUM_MAP[lower]) return OPENNESS_NUM_MAP[lower]!;
  const dotMatch = /\.([0-3])$/.exec(lower);
  if (dotMatch && OPENNESS_NUM_MAP[dotMatch[1]!]) return OPENNESS_NUM_MAP[dotMatch[1]!]!;

  const upper = stem.toUpperCase();
  if ((RHUBARB_SHAPES as readonly string[]).includes(upper)) return upper as RhubarbShape;

  // Tokenized match: mouth_A, viseme-G, 01_B, shape_rest, 00_閉, 口(大), etc.
  const tokens = stem.split(/[^a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]+/).filter(Boolean);
  for (let i = tokens.length - 1; i >= 0; i--) {
    const tok = tokens[i]!;
    const tLow = tok.toLowerCase();
    if (PRESTON_BLAIR_ALIASES[tLow]) return PRESTON_BLAIR_ALIASES[tLow]!;
    const tUp = tok.toUpperCase();
    if (tUp.length === 1 && (RHUBARB_SHAPES as readonly string[]).includes(tUp)) {
      return tUp as RhubarbShape;
    }
  }
  return null;
}

export function loadImageFromUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to decode image"));
    img.src = url;
  });
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

/**
 * Slice a 9-mouth sprite sheet (`9x1` strip, `1x9` strip, or `3x3` grid in `X, A..H` order)
 * into individual transparent PNG data URLs.
 */
export async function sliceMouthSpriteSheet(
  sheetDataUrl: string,
): Promise<Partial<Record<RhubarbShape, string>>> {
  const img = await loadImageFromUrl(sheetDataUrl);
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  if (w < 9 || h < 9) {
    throw new Error("Sprite sheet image is too small");
  }

  let cols = 3;
  let rows = 3;
  if (w / h >= 4.0) {
    cols = 9;
    rows = 1;
  } else if (h / w >= 4.0) {
    cols = 1;
    rows = 9;
  }

  const cellW = Math.floor(w / cols);
  const cellH = Math.floor(h / rows);
  const out: Partial<Record<RhubarbShape, string>> = {};
  const canvas = document.createElement("canvas");
  canvas.width = cellW;
  canvas.height = cellH;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D unavailable");

  for (let idx = 0; idx < RHUBARB_SHAPES.length; idx++) {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    ctx.clearRect(0, 0, cellW, cellH);
    ctx.drawImage(img, col * cellW, row * cellH, cellW, cellH, 0, 0, cellW, cellH);
    out[RHUBARB_SHAPES[idx]!] = canvas.toDataURL("image/png");
  }
  return out;
}

/**
 * Generate a built-in transparent cel-shaded 2D mascot PNG + 9-mouth sprite sheet
 * so animators can preview Custom Rig placement and PNG sequence export in 1 click.
 */
export function createDemoSpriteRig(): CustomRigConfig {
  const size = 512;
  const baseCanvas = document.createElement("canvas");
  baseCanvas.width = size;
  baseCanvas.height = size;
  const b = baseCanvas.getContext("2d")!;

  // Cel-shaded friendly fox/cat VTuber mascot head (transparent background!)
  b.lineJoin = "round";
  b.lineCap = "round";

  // Ears
  const drawEar = (flip: number) => {
    b.save();
    b.translate(size / 2, 0);
    b.scale(flip, 1);
    b.beginPath();
    b.moveTo(-132, 184);
    b.quadraticCurveTo(-170, 62, -96, 44);
    b.quadraticCurveTo(-48, 72, -46, 134);
    b.closePath();
    b.fillStyle = "#e07a3f";
    b.fill();
    b.lineWidth = 8;
    b.strokeStyle = "#261b18";
    b.stroke();

    b.beginPath();
    b.moveTo(-116, 152);
    b.quadraticCurveTo(-138, 86, -98, 74);
    b.quadraticCurveTo(-68, 92, -68, 134);
    b.closePath();
    b.fillStyle = "#f7c4b5";
    b.fill();
    b.restore();
  };
  drawEar(1);
  drawEar(-1);

  // Shoulders / scarf
  b.beginPath();
  b.moveTo(118, 492);
  b.quadraticCurveTo(132, 396, 256, 396);
  b.quadraticCurveTo(380, 396, 394, 492);
  b.closePath();
  b.fillStyle = "#2b7a78";
  b.fill();
  b.lineWidth = 8;
  b.strokeStyle = "#261b18";
  b.stroke();

  // Head silhouette
  b.beginPath();
  b.ellipse(256, 264, 152, 138, 0, 0, Math.PI * 2);
  b.fillStyle = "#e68649";
  b.fill();
  b.lineWidth = 8;
  b.strokeStyle = "#261b18";
  b.stroke();

  // Cream lower cheeks/muzzle patch
  b.beginPath();
  b.ellipse(256, 314, 114, 78, 0, 0, Math.PI * 2);
  b.fillStyle = "#fff4e6";
  b.fill();

  // Hair tuft
  b.beginPath();
  b.moveTo(212, 134);
  b.quadraticCurveTo(246, 94, 266, 134);
  b.quadraticCurveTo(286, 102, 306, 140);
  b.quadraticCurveTo(260, 154, 212, 134);
  b.fillStyle = "#c9622a";
  b.fill();
  b.lineWidth = 6;
  b.strokeStyle = "#261b18";
  b.stroke();

  // Expressive anime eyes
  for (const ex of [196, 316]) {
    b.beginPath();
    b.ellipse(ex, 244, 26, 30, 0, 0, Math.PI * 2);
    b.fillStyle = "#ffffff";
    b.fill();
    b.lineWidth = 6;
    b.strokeStyle = "#261b18";
    b.stroke();

    b.beginPath();
    b.ellipse(ex + (ex < 256 ? 3 : -3), 248, 16, 20, 0, 0, Math.PI * 2);
    b.fillStyle = "#26615f";
    b.fill();

    b.beginPath();
    b.ellipse(ex + (ex < 256 ? 3 : -3), 249, 9, 12, 0, 0, Math.PI * 2);
    b.fillStyle = "#1a1716";
    b.fill();

    b.beginPath();
    b.arc(ex - 6, 236, 6, 0, Math.PI * 2);
    b.fillStyle = "#ffffff";
    b.fill();
  }

  // Blush + nose
  b.fillStyle = "rgba(232, 106, 116, 0.36)";
  b.beginPath();
  b.ellipse(158, 286, 20, 10, 0, 0, Math.PI * 2);
  b.ellipse(354, 286, 20, 10, 0, 0, Math.PI * 2);
  b.fill();

  b.beginPath();
  b.moveTo(244, 276);
  b.lineTo(268, 276);
  b.lineTo(256, 290);
  b.closePath();
  b.fillStyle = "#261b18";
  b.fill();

  // Build 9 bold stylized cel-shaded mouth sprites (160x120 each)
  const mw = 160;
  const mh = 120;
  const mouthDataUrls: Partial<Record<RhubarbShape, string>> = {};
  const mc = document.createElement("canvas");
  mc.width = mw;
  mc.height = mh;
  const m = mc.getContext("2d")!;

  for (const shape of RHUBARB_SHAPES) {
    m.clearRect(0, 0, mw, mh);
    m.lineJoin = "round";
    m.lineCap = "round";
    const cx = mw / 2;
    const cy = mh / 2;
    m.strokeStyle = "#261b18";
    m.lineWidth = 7;

    if (shape === "X") {
      m.beginPath();
      m.moveTo(cx - 34, cy - 4);
      m.quadraticCurveTo(cx - 17, cy + 12, cx, cy);
      m.quadraticCurveTo(cx + 17, cy + 12, cx + 34, cy - 4);
      m.stroke();
    } else if (shape === "A") {
      m.beginPath();
      m.moveTo(cx - 40, cy + 2);
      m.quadraticCurveTo(cx, cy - 6, cx + 40, cy + 2);
      m.lineWidth = 8.5;
      m.stroke();
      m.lineWidth = 4.5;
      m.beginPath();
      m.moveTo(cx - 46, cy - 7);
      m.quadraticCurveTo(cx - 52, cy + 2, cx - 46, cy + 10);
      m.moveTo(cx + 46, cy - 7);
      m.quadraticCurveTo(cx + 52, cy + 2, cx + 46, cy + 10);
      m.stroke();
    } else if (shape === "F") {
      m.beginPath();
      m.ellipse(cx, cy + 4, 20, 22, 0, 0, Math.PI * 2);
      m.fillStyle = "#691f2a";
      m.fill();
      m.stroke();
    } else if (shape === "G") {
      m.beginPath();
      m.moveTo(cx - 38, cy + 4);
      m.quadraticCurveTo(cx, cy + 24, cx + 38, cy + 4);
      m.closePath();
      m.fillStyle = "#e88b92";
      m.fill();
      m.stroke();
      m.fillStyle = "#ffffff";
      m.fillRect(cx - 28, cy - 11, 56, 16);
      m.strokeRect(cx - 28, cy - 11, 56, 16);
    } else {
      const rx = shape === "E" ? 32 : shape === "D" ? 44 : 42;
      const ry = shape === "B" ? 15 : shape === "C" ? 26 : shape === "D" ? 40 : shape === "E" ? 32 : 24;
      m.beginPath();
      m.ellipse(cx, cy + 4, rx, ry, 0, 0, Math.PI * 2);
      m.fillStyle = "#691f2a";
      m.fill();
      m.save();
      m.clip();
      // Upper teeth
      m.fillStyle = "#ffffff";
      m.fillRect(cx - rx, cy + 4 - ry - 2, rx * 2, shape === "B" ? ry : 14);
      // Tongue
      if (shape !== "B") {
        m.beginPath();
        m.ellipse(cx, shape === "H" ? cy - 2 : cy + 4 + ry * 0.65, rx * 0.65, ry * 0.52, 0, 0, Math.PI * 2);
        m.fillStyle = "#ec6d7b";
        m.fill();
      }
      m.restore();
      m.stroke();
    }
    mouthDataUrls[shape] = mc.toDataURL("image/png");
  }

  return {
    name: "Kitsune Sprite Rig",
    baseDataUrl: baseCanvas.toDataURL("image/png"),
    mouthDataUrls,
    mouthX: 50,
    mouthY: 66,
    mouthScale: 26,
  };
}
