import { useEffect, useRef, useState } from "react";
import {
  RHUBARB_DESCRIPTIONS,
  RHUBARB_SHAPES,
  type MouthCurves,
  type RhubarbShape,
} from "lipsync-2d-web";
import { CloseIcon, ImageIcon, SlidersIcon, UploadIcon } from "./Icons.tsx";
import {
  fileToDataUrl,
  matchShapeFromFilename,
  sliceMouthSpriteSheet,
  type CustomRigConfig,
} from "../utils/customRig.ts";

export type VectorStyle = "editorial" | "indie" | "custom";

interface CharacterStageProps {
  shape: RhubarbShape;
  style: VectorStyle;
  curves?: MouthCurves;
  lockedShape: RhubarbShape | null;
  selectedCueIdx: number | null;
  customRig: CustomRigConfig;
  onSelectShapeButton: (shape: RhubarbShape) => void;
  onUnlockPreview: () => void;
  onUpdateCustomRig: (next: CustomRigConfig) => void;
  onStageError?: (msg: string) => void;
}

interface MouthGeom {
  width: number;
  openHeight: number;
  roundness: number;
  showUpperTeeth: boolean;
  showLowerTeeth: boolean;
  teethBiteLip: boolean;
  showTongue: boolean;
  tongueTipUp: boolean;
  pressedLip: boolean;
}

const BASE_MOUTH_GEOM: Record<RhubarbShape, MouthGeom> = {
  X: { width: 24, openHeight: 0, roundness: 0, showUpperTeeth: false, showLowerTeeth: false, teethBiteLip: false, showTongue: false, tongueTipUp: false, pressedLip: false },
  A: { width: 28, openHeight: 0, roundness: 0, showUpperTeeth: false, showLowerTeeth: false, teethBiteLip: false, showTongue: false, tongueTipUp: false, pressedLip: true },
  B: { width: 30, openHeight: 7, roundness: 0.15, showUpperTeeth: true, showLowerTeeth: true, teethBiteLip: false, showTongue: false, tongueTipUp: false, pressedLip: false },
  C: { width: 30, openHeight: 15, roundness: 0.35, showUpperTeeth: true, showLowerTeeth: true, teethBiteLip: false, showTongue: true, tongueTipUp: false, pressedLip: false },
  D: { width: 30, openHeight: 25, roundness: 0.45, showUpperTeeth: true, showLowerTeeth: true, teethBiteLip: false, showTongue: true, tongueTipUp: false, pressedLip: false },
  E: { width: 21, openHeight: 19, roundness: 0.85, showUpperTeeth: true, showLowerTeeth: false, teethBiteLip: false, showTongue: true, tongueTipUp: false, pressedLip: false },
  F: { width: 12, openHeight: 11, roundness: 1.0, showUpperTeeth: false, showLowerTeeth: false, teethBiteLip: false, showTongue: false, tongueTipUp: false, pressedLip: false },
  G: { width: 28, openHeight: 7, roundness: 0.1, showUpperTeeth: true, showLowerTeeth: false, teethBiteLip: true, showTongue: false, tongueTipUp: false, pressedLip: false },
  H: { width: 27, openHeight: 14, roundness: 0.3, showUpperTeeth: true, showLowerTeeth: false, teethBiteLip: false, showTongue: true, tongueTipUp: true, pressedLip: false },
};

function MouthRenderer({
  shape,
  curves,
  cx,
  cy,
  inkColor,
  cavityColor,
  tongueColor,
  lipFill,
}: {
  shape: RhubarbShape;
  curves?: MouthCurves;
  cx: number;
  cy: number;
  inkColor: string;
  cavityColor: string;
  tongueColor: string;
  lipFill: string;
}) {
  const base = BASE_MOUTH_GEOM[shape];
  const hasCurves = curves !== undefined;
  const openBoost = hasCurves && base.openHeight > 0 ? (curves.jawOpen - 0.5) * 5 : 0;
  const roundAdjust = hasCurves && base.openHeight > 0 ? (curves.lipRound - 0.3) * 4 : 0;

  const halfW = Math.max(5.5, base.width / 2 - roundAdjust * 0.45);
  const openH = Math.max(0, base.openHeight + openBoost);

  if (shape === "X") {
    return (
      <g>
        <path
          d={`M ${cx - halfW} ${cy} Q ${cx} ${cy + 2.5} ${cx + halfW} ${cy}`}
          fill="none"
          stroke={inkColor}
          strokeWidth={2.5}
          strokeLinecap="round"
        />
      </g>
    );
  }

  if (shape === "A" || base.pressedLip) {
    return (
      <g>
        <path
          d={`M ${cx - halfW} ${cy + 0.5} Q ${cx} ${cy - 1.2} ${cx + halfW} ${cy + 0.5}`}
          fill="none"
          stroke={inkColor}
          strokeWidth={3.1}
          strokeLinecap="round"
        />
        <path
          d={`M ${cx - halfW - 2.5} ${cy - 2} Q ${cx - halfW - 4} ${cy + 0.5} ${cx - halfW - 2} ${cy + 3}`}
          fill="none"
          stroke={inkColor}
          strokeWidth={1.6}
          strokeLinecap="round"
        />
        <path
          d={`M ${cx + halfW + 2.5} ${cy - 2} Q ${cx + halfW + 4} ${cy + 0.5} ${cx + halfW + 2} ${cy + 3}`}
          fill="none"
          stroke={inkColor}
          strokeWidth={1.6}
          strokeLinecap="round"
        />
      </g>
    );
  }

  if (shape === "G" || base.teethBiteLip) {
    return (
      <g>
        <path
          d={`M ${cx - halfW} ${cy + 1} Q ${cx} ${cy + 8} ${cx + halfW} ${cy + 1} Q ${cx} ${cy + 3.5} ${cx - halfW} ${cy + 1} Z`}
          fill={lipFill}
          stroke={inkColor}
          strokeWidth={2}
          strokeLinejoin="round"
        />
        <path
          d={`M ${cx - halfW * 0.8} ${cy - 3.5} L ${cx + halfW * 0.8} ${cy - 3.5} L ${cx + halfW * 0.72} ${cy + 2.2} Q ${cx} ${cy + 3.2} ${cx - halfW * 0.72} ${cy + 2.2} Z`}
          fill="#ffffff"
          stroke={inkColor}
          strokeWidth={1.8}
          strokeLinejoin="round"
        />
        <path
          d={`M ${cx - halfW - 1} ${cy - 2} Q ${cx} ${cy - 5} ${cx + halfW + 1} ${cy - 2}`}
          fill="none"
          stroke={inkColor}
          strokeWidth={2.2}
          strokeLinecap="round"
        />
      </g>
    );
  }

  if (shape === "F") {
    const rX = Math.max(5.5, halfW * 0.88);
    const rY = Math.max(5.5, openH * 0.52);
    return (
      <g>
        <ellipse cx={cx} cy={cy + 2} rx={rX + 2.8} ry={rY + 2.4} fill={lipFill} opacity={0.7} />
        <ellipse cx={cx} cy={cy + 2} rx={rX} ry={rY} fill={cavityColor} stroke={inkColor} strokeWidth={2.4} />
      </g>
    );
  }

  const topY = cy - openH * 0.34;
  const botY = cy + openH * 0.66;
  const cornerY = cy + openH * 0.04;
  const ctrlCurve = base.roundness * 0.55;
  const topCtrlX = halfW * (1 - ctrlCurve);
  const clipId = `mouth-clip-${shape}`;

  const pathD =
    shape === "E"
      ? `M ${cx - halfW} ${cornerY} C ${cx - halfW} ${topY - 3}, ${cx + halfW} ${topY - 3}, ${cx + halfW} ${cornerY} C ${cx + halfW} ${botY + 3}, ${cx - halfW} ${botY + 3}, ${cx - halfW} ${cornerY} Z`
      : `M ${cx - halfW} ${cornerY} Q ${cx - topCtrlX} ${topY} ${cx} ${topY} Q ${cx + topCtrlX} ${topY} ${cx + halfW} ${cornerY} Q ${cx + halfW * 0.72} ${botY} ${cx} ${botY} Q ${cx - halfW * 0.72} ${botY} ${cx - halfW} ${cornerY} Z`;

  return (
    <g>
      <defs>
        <clipPath id={clipId}>
          <path d={pathD} />
        </clipPath>
      </defs>
      <path d={pathD} fill={cavityColor} />
      <g clipPath={`url(#${clipId})`}>
        {base.showUpperTeeth && (
          <rect
            x={cx - halfW}
            y={topY - 1}
            width={halfW * 2}
            height={shape === "B" ? openH * 0.55 : Math.min(6.2, openH * 0.34)}
            rx={2}
            fill="#ffffff"
            stroke={inkColor}
            strokeWidth={1.2}
          />
        )}
        {base.showLowerTeeth && (
          <rect
            x={cx - halfW * 0.85}
            y={botY - (shape === "B" ? openH * 0.45 : 4.2)}
            width={halfW * 1.7}
            height={shape === "B" ? openH * 0.5 : 5.2}
            rx={2}
            fill="#f7f7f7"
            stroke={inkColor}
            strokeWidth={1.1}
          />
        )}
        {base.showTongue && !base.tongueTipUp && (
          <ellipse cx={cx} cy={botY - 1} rx={halfW * 0.72} ry={Math.max(4.5, openH * 0.34)} fill={tongueColor} />
        )}
        {base.tongueTipUp && (
          <path
            d={`M ${cx - halfW * 0.65} ${botY + 2} Q ${cx - 4} ${topY + 4.5} ${cx} ${topY + 3.5} Q ${cx + 5} ${topY + 4.5} ${cx + halfW * 0.65} ${botY + 2} Z`}
            fill={tongueColor}
            stroke={inkColor}
            strokeWidth={1.3}
          />
        )}
      </g>
      <path d={pathD} fill="none" stroke={inkColor} strokeWidth={2.4} strokeLinejoin="round" />
    </g>
  );
}

/** Build standalone SVG markup for transparent PNG sequence export (Editorial & Indie). */
export function buildVectorCharacterSvgString(style: "editorial" | "indie", shape: RhubarbShape): string {
  const base = BASE_MOUTH_GEOM[shape];
  const jawOffset = shape === "D" ? 4 : shape === "C" || shape === "E" ? 2.5 : 0;
  const cx = 140;
  const cy = (style === "editorial" ? 169 : 171) + jawOffset * 0.25;
  const ink = style === "editorial" ? "#221e1a" : "#181d2c";
  const cav = style === "editorial" ? "#4a1c20" : "#5c1b28";
  const tng = style === "editorial" ? "#dc6a74" : "#ee7483";
  const lip = style === "editorial" ? "#df8c84" : "#eb9490";
  const halfW = Math.max(5.5, base.width / 2);
  const openH = base.openHeight;

  let mouthSvg = "";
  if (shape === "X") {
    mouthSvg = `<path d="M ${cx - halfW} ${cy} Q ${cx} ${cy + 2.5} ${cx + halfW} ${cy}" fill="none" stroke="${ink}" stroke-width="2.5" stroke-linecap="round"/>`;
  } else if (shape === "A") {
    mouthSvg = `<path d="M ${cx - halfW} ${cy + 0.5} Q ${cx} ${cy - 1.2} ${cx + halfW} ${cy + 0.5}" fill="none" stroke="${ink}" stroke-width="3.1" stroke-linecap="round"/><path d="M ${cx - halfW - 2.5} ${cy - 2} Q ${cx - halfW - 4} ${cy + 0.5} ${cx - halfW - 2} ${cy + 3}" fill="none" stroke="${ink}" stroke-width="1.6" stroke-linecap="round"/><path d="M ${cx + halfW + 2.5} ${cy - 2} Q ${cx + halfW + 4} ${cy + 0.5} ${cx + halfW + 2} ${cy + 3}" fill="none" stroke="${ink}" stroke-width="1.6" stroke-linecap="round"/>`;
  } else if (shape === "G") {
    mouthSvg = `<path d="M ${cx - halfW} ${cy + 1} Q ${cx} ${cy + 8} ${cx + halfW} ${cy + 1} Q ${cx} ${cy + 3.5} ${cx - halfW} ${cy + 1} Z" fill="${lip}" stroke="${ink}" stroke-width="2" stroke-linejoin="round"/><path d="M ${cx - halfW * 0.8} ${cy - 3.5} L ${cx + halfW * 0.8} ${cy - 3.5} L ${cx + halfW * 0.72} ${cy + 2.2} Q ${cx} ${cy + 3.2} ${cx - halfW * 0.72} ${cy + 2.2} Z" fill="#ffffff" stroke="${ink}" stroke-width="1.8" stroke-linejoin="round"/>`;
  } else if (shape === "F") {
    const rX = Math.max(5.5, halfW * 0.88);
    const rY = Math.max(5.5, openH * 0.52);
    mouthSvg = `<ellipse cx="${cx}" cy="${cy + 2}" rx="${rX + 2.8}" ry="${rY + 2.4}" fill="${lip}" opacity="0.7"/><ellipse cx="${cx}" cy="${cy + 2}" rx="${rX}" ry="${rY}" fill="${cav}" stroke="${ink}" stroke-width="2.4"/>`;
  } else {
    const topY = cy - openH * 0.34;
    const botY = cy + openH * 0.66;
    const cornerY = cy + openH * 0.04;
    const topCtrlX = halfW * (1 - base.roundness * 0.55);
    const d =
      shape === "E"
        ? `M ${cx - halfW} ${cornerY} C ${cx - halfW} ${topY - 3}, ${cx + halfW} ${topY - 3}, ${cx + halfW} ${cornerY} C ${cx + halfW} ${botY + 3}, ${cx - halfW} ${botY + 3}, ${cx - halfW} ${cornerY} Z`
        : `M ${cx - halfW} ${cornerY} Q ${cx - topCtrlX} ${topY} ${cx} ${topY} Q ${cx + topCtrlX} ${topY} ${cx + halfW} ${cornerY} Q ${cx + halfW * 0.72} ${botY} ${cx} ${botY} Q ${cx - halfW * 0.72} ${botY} ${cx - halfW} ${cornerY} Z`;
    const ut = base.showUpperTeeth ? `<rect x="${cx - halfW}" y="${topY - 1}" width="${halfW * 2}" height="${shape === "B" ? openH * 0.55 : Math.min(6.2, openH * 0.34)}" rx="2" fill="#ffffff" stroke="${ink}" stroke-width="1.2"/>` : "";
    const lt = base.showLowerTeeth ? `<rect x="${cx - halfW * 0.85}" y="${botY - (shape === "B" ? openH * 0.45 : 4.2)}" width="${halfW * 1.7}" height="${shape === "B" ? openH * 0.5 : 5.2}" rx="2" fill="#f7f7f7" stroke="${ink}" stroke-width="1.1"/>` : "";
    const tg = base.showTongue && !base.tongueTipUp ? `<ellipse cx="${cx}" cy="${botY - 1}" rx="${halfW * 0.72}" ry="${Math.max(4.5, openH * 0.34)}" fill="${tng}"/>` : base.tongueTipUp ? `<path d="M ${cx - halfW * 0.65} ${botY + 2} Q ${cx - 4} ${topY + 4.5} ${cx} ${topY + 3.5} Q ${cx + 5} ${topY + 4.5} ${cx + halfW * 0.65} ${botY + 2} Z" fill="${tng}" stroke="${ink}" stroke-width="1.3"/>` : "";
    mouthSvg = `<defs><clipPath id="mc"><path d="${d}"/></clipPath></defs><path d="${d}" fill="${cav}"/><g clip-path="url(#mc)">${ut}${lt}${tg}</g><path d="${d}" fill="none" stroke="${ink}" stroke-width="2.4" stroke-linejoin="round"/>`;
  }

  const headBody =
    style === "editorial"
      ? `<path d="M 118 194 L 118 228 L 162 228 L 162 194 Z" fill="#efc8ab" stroke="#221e1a" stroke-width="2.4"/><path d="M 76 250 C 82 218, 108 214, 140 214 C 172 214, 198 218, 204 250 Z" fill="#2e6fa7" stroke="#221e1a" stroke-width="2.4"/><ellipse cx="76" cy="136" rx="11" ry="16" fill="#efc8ab" stroke="#221e1a" stroke-width="2.4"/><ellipse cx="204" cy="136" rx="11" ry="16" fill="#efc8ab" stroke="#221e1a" stroke-width="2.4"/><path d="M 82 114 C 82 64, 198 64, 198 114 L 196 ${154 + jawOffset * 0.4} C 194 ${194 + jawOffset}, 166 ${206 + jawOffset}, 140 ${206 + jawOffset} C 114 ${206 + jawOffset}, 86 ${194 + jawOffset}, 84 ${154 + jawOffset * 0.4} Z" fill="#f7d7be" stroke="#221e1a" stroke-width="2.6"/><path d="M 78 112 C 74 56, 128 38, 168 48 C 198 56, 208 82, 202 118 C 192 94, 174 86, 148 86 C 118 86, 94 94, 78 112 Z" fill="#2c2724" stroke="#221e1a" stroke-width="2.4" stroke-linejoin="round"/><path d="M 101 107 Q 114 102 126 107" fill="none" stroke="#2c2724" stroke-width="2.8" stroke-linecap="round"/><path d="M 154 107 Q 166 102 179 107" fill="none" stroke="#2c2724" stroke-width="2.8" stroke-linecap="round"/><circle cx="114" cy="126" r="5.5" fill="#221e1a"/><circle cx="116" cy="124" r="1.8" fill="#ffffff"/><circle cx="166" cy="126" r="5.5" fill="#221e1a"/><circle cx="168" cy="124" r="1.8" fill="#ffffff"/><path d="M 140 126 L 136 144 L 145 145" fill="none" stroke="#221e1a" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><ellipse cx="99" cy="146" rx="8" ry="4" fill="#e58a77" opacity="0.32"/><ellipse cx="181" cy="146" rx="8" ry="4" fill="#e58a77" opacity="0.32"/>`
      : `<path d="M 66 126 C 62 66, 102 36, 140 36 C 178 36, 218 66, 214 126 L 210 184 L 182 174 L 98 174 L 70 184 Z" fill="#29324b" stroke="#181d2c" stroke-width="2.6" stroke-linejoin="round"/><rect x="122" y="190" width="36" height="34" fill="#f3cbb1" stroke="#181d2c" stroke-width="2.4"/><path d="M 74 248 C 82 214, 110 212, 140 212 C 170 212, 198 214, 206 248 Z" fill="#465c96" stroke="#181d2c" stroke-width="2.6"/><ellipse cx="78" cy="140" rx="9" ry="14" fill="#f6d5be" stroke="#181d2c" stroke-width="2.2"/><ellipse cx="202" cy="140" rx="9" ry="14" fill="#f6d5be" stroke="#181d2c" stroke-width="2.2"/><path d="M 82 110 C 82 66, 198 66, 198 110 L 195 ${152 + jawOffset * 0.35} C 190 ${184 + jawOffset * 0.7}, 158 ${204 + jawOffset}, 140 ${205 + jawOffset} C 122 ${204 + jawOffset}, 90 ${184 + jawOffset * 0.7}, 85 ${152 + jawOffset * 0.35} Z" fill="#fce1ce" stroke="#181d2c" stroke-width="2.6"/><path d="M 88 106 Q 140 120 192 106 L 192 94 Q 140 84 88 94 Z" fill="#e6bca2" opacity="0.55"/><ellipse cx="112" cy="130" rx="14" ry="13" fill="#ffffff" stroke="#181d2c" stroke-width="2.2"/><ellipse cx="114" cy="131" rx="8.5" ry="10.5" fill="#3a6bc4"/><ellipse cx="114" cy="132" rx="4.5" ry="5.8" fill="#181d2c"/><circle cx="110" cy="126" r="3" fill="#ffffff"/><circle cx="118" cy="136" r="1.5" fill="#ffffff"/><path d="M 96 125 Q 112 114 127 124" fill="none" stroke="#181d2c" stroke-width="3.4" stroke-linecap="round"/><ellipse cx="168" cy="130" rx="14" ry="13" fill="#ffffff" stroke="#181d2c" stroke-width="2.2"/><ellipse cx="166" cy="131" rx="8.5" ry="10.5" fill="#3a6bc4"/><ellipse cx="166" cy="132" rx="4.5" ry="5.8" fill="#181d2c"/><circle cx="162" cy="126" r="3" fill="#ffffff"/><circle cx="170" cy="136" r="1.5" fill="#ffffff"/><path d="M 153 124 Q 168 114 184 125" fill="none" stroke="#181d2c" stroke-width="3.4" stroke-linecap="round"/><path d="M 98 110 Q 112 104 125 110" fill="none" stroke="#181d2c" stroke-width="2.3" stroke-linecap="round"/><path d="M 155 110 Q 168 104 182 110" fill="none" stroke="#181d2c" stroke-width="2.3" stroke-linecap="round"/><path d="M 74 116 C 72 62, 114 42, 140 42 C 166 42, 208 62, 206 116 L 194 90 L 182 114 L 166 84 L 144 116 L 130 82 L 106 112 L 90 88 Z" fill="#354162" stroke="#181d2c" stroke-width="2.4" stroke-linejoin="round"/><path d="M 139 144 L 141 148" fill="none" stroke="#181d2c" stroke-width="2" stroke-linecap="round"/><ellipse cx="97" cy="150" rx="9" ry="4.5" fill="#f07e78" opacity="0.34"/><ellipse cx="183" cy="150" rx="9" ry="4.5" fill="#f07e78" opacity="0.34"/>`;

  return `<svg xmlns="http://www.w3.org/2000/svg" width="280" height="260" viewBox="0 0 280 260">${headBody}${mouthSvg}</svg>`;
}

export function CharacterStage({
  shape,
  style,
  curves,
  lockedShape,
  selectedCueIdx,
  customRig,
  onSelectShapeButton,
  onUnlockPreview,
  onUpdateCustomRig,
  onStageError,
}: CharacterStageProps) {
  const [isBlinking, setIsBlinking] = useState(false);
  const [rigControlsOpen, setRigControlsOpen] = useState(false);
  const baseInputRef = useRef<HTMLInputElement | null>(null);
  const sheetInputRef = useRef<HTMLInputElement | null>(null);
  const mouthsInputRef = useRef<HTMLInputElement | null>(null);
  const customBoxRef = useRef<HTMLDivElement | null>(null);
  const draggingMouthRef = useRef(false);

  useEffect(() => {
    let timeoutId: number;
    let blinkEndId: number;
    const scheduleBlink = () => {
      const delay = 2600 + Math.random() * 2600;
      timeoutId = window.setTimeout(() => {
        setIsBlinking(true);
        blinkEndId = window.setTimeout(() => {
          setIsBlinking(false);
          scheduleBlink();
        }, 130);
      }, delay);
    };
    scheduleBlink();
    return () => {
      window.clearTimeout(timeoutId);
      window.clearTimeout(blinkEndId);
    };
  }, []);

  const jawOffset = curves ? curves.jawOpen * 4.5 : shape === "D" ? 4 : shape === "C" || shape === "E" ? 2.5 : 0;
  const info = RHUBARB_DESCRIPTIONS[shape];
  const customMouthUrl = customRig.mouthDataUrls[shape] ?? customRig.mouthDataUrls.X ?? null;

  const handleBaseUpload = async (file: File) => {
    try {
      const url = await fileToDataUrl(file);
      onUpdateCustomRig({ ...customRig, name: file.name.replace(/\.[^/.]+$/, ""), baseDataUrl: url });
    } catch (err) {
      onStageError?.(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSheetUpload = async (file: File) => {
    try {
      const url = await fileToDataUrl(file);
      const sliced = await sliceMouthSpriteSheet(url);
      onUpdateCustomRig({ ...customRig, mouthDataUrls: sliced });
    } catch (err) {
      onStageError?.(err instanceof Error ? err.message : String(err));
    }
  };

  const handleMultiMouthUpload = async (files: FileList) => {
    try {
      const next = { ...customRig.mouthDataUrls };
      let mapped = 0;
      for (const f of Array.from(files)) {
        const s = matchShapeFromFilename(f.name);
        const url = await fileToDataUrl(f);
        if (s) {
          next[s] = url;
          mapped++;
        } else if (files.length === 1) {
          next[shape] = url;
          mapped++;
        }
      }
      if (mapped === 0) {
        onStageError?.("Name mouth files X.png, A.png..H.png (or MBP.png, AI.png, rest.png)");
        return;
      }
      onUpdateCustomRig({ ...customRig, mouthDataUrls: next });
    } catch (err) {
      onStageError?.(err instanceof Error ? err.message : String(err));
    }
  };

  const moveMouthFromPointer = (clientX: number, clientY: number) => {
    const box = customBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.round(Math.min(95, Math.max(5, ((clientX - rect.left) / rect.width) * 100)));
    const y = Math.round(Math.min(95, Math.max(5, ((clientY - rect.top) / rect.height) * 100)));
    onUpdateCustomRig({ ...customRig, mouthX: x, mouthY: y });
  };

  return (
    <section className="stage-panel" aria-label="2D Character Stage">
      <input
        ref={baseInputRef}
        type="file"
        accept="image/png,image/webp,image/svg+xml,image/jpeg"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleBaseUpload(f);
          e.target.value = "";
        }}
      />
      <input
        ref={sheetInputRef}
        type="file"
        accept="image/png,image/webp,image/svg+xml"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleSheetUpload(f);
          e.target.value = "";
        }}
      />
      <input
        ref={mouthsInputRef}
        type="file"
        accept="image/png,image/webp,image/svg+xml"
        multiple
        hidden
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) void handleMultiMouthUpload(e.target.files);
          e.target.value = "";
        }}
      />

      <div className="stage-canvas-wrap">
        {lockedShape && (
          <button
            type="button"
            className="stage-unlock-btn"
            aria-label="Unlock preview and sync to audio"
            title="Sync to audio"
            onClick={onUnlockPreview}
          >
            {lockedShape}
            <CloseIcon size={12} />
          </button>
        )}

        {style === "custom" && (
          <div className="rig-float-bar" role="toolbar" aria-label="Custom sprite rig controls">
            <button
              type="button"
              className="rig-btn"
              title="Upload character base PNG/SVG"
              aria-label="Upload character PNG"
              onClick={() => baseInputRef.current?.click()}
            >
              <ImageIcon size={13} />
              <span>Char</span>
            </button>
            <button
              type="button"
              className="rig-btn"
              title="Upload 9-mouth sprite sheet (3x3 or 9x1, X A-H)"
              aria-label="Upload 9-mouth sprite sheet"
              onClick={() => sheetInputRef.current?.click()}
            >
              <UploadIcon size={13} />
              <span>Sheet</span>
            </button>
            <button
              type="button"
              className="rig-btn"
              title="Upload individual mouth PNG/SVG files (X, A-H)"
              aria-label="Upload individual mouth sprites"
              onClick={() => mouthsInputRef.current?.click()}
            >
              <UploadIcon size={13} />
              <span>A–H</span>
            </button>
            <button
              type="button"
              className={`rig-btn ${rigControlsOpen ? "is-active" : ""}`}
              aria-label="Adjust mouth position and scale"
              aria-expanded={rigControlsOpen}
              title="Mouth X / Y / Scale"
              onClick={() => setRigControlsOpen((v) => !v)}
            >
              <SlidersIcon size={13} />
            </button>
          </div>
        )}

        {style === "custom" && rigControlsOpen && (
          <div className="rig-popover" role="group" aria-label="Mouth placement">
            <label className="rig-slider-row">
              <span>X</span>
              <input
                type="range"
                min={10}
                max={90}
                value={customRig.mouthX}
                onChange={(e) => onUpdateCustomRig({ ...customRig, mouthX: Number(e.target.value) })}
              />
              <em>{customRig.mouthX}%</em>
            </label>
            <label className="rig-slider-row">
              <span>Y</span>
              <input
                type="range"
                min={10}
                max={90}
                value={customRig.mouthY}
                onChange={(e) => onUpdateCustomRig({ ...customRig, mouthY: Number(e.target.value) })}
              />
              <em>{customRig.mouthY}%</em>
            </label>
            <label className="rig-slider-row">
              <span>Size</span>
              <input
                type="range"
                min={10}
                max={75}
                value={customRig.mouthScale}
                onChange={(e) => onUpdateCustomRig({ ...customRig, mouthScale: Number(e.target.value) })}
              />
              <em>{customRig.mouthScale}%</em>
            </label>
          </div>
        )}

        {style === "custom" ? (
          <div
            ref={customBoxRef}
            className="custom-rig-stage"
            role="img"
            aria-label={`Custom 2D rig mouth shape ${shape}: ${info.label}`}
          >
            {customRig.baseDataUrl && (
              <img src={customRig.baseDataUrl} alt="" className="custom-rig-base" draggable={false} />
            )}
            {customMouthUrl && (
              <img
                src={customMouthUrl}
                alt={`Mouth ${shape}`}
                className="custom-rig-mouth"
                draggable={false}
                style={{
                  left: `${customRig.mouthX}%`,
                  top: `${customRig.mouthY}%`,
                  width: `${customRig.mouthScale}%`,
                }}
                onPointerDown={(e) => {
                  draggingMouthRef.current = true;
                  e.currentTarget.setPointerCapture(e.pointerId);
                }}
                onPointerMove={(e) => {
                  if (draggingMouthRef.current) moveMouthFromPointer(e.clientX, e.clientY);
                }}
                onPointerUp={(e) => {
                  draggingMouthRef.current = false;
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                    e.currentTarget.releasePointerCapture(e.pointerId);
                  }
                }}
                onPointerCancel={() => {
                  draggingMouthRef.current = false;
                }}
              />
            )}
          </div>
        ) : (
          <svg
            className="stage-svg"
            viewBox="0 0 280 260"
            role="img"
            aria-label={`2D character mouth shape ${shape}: ${info.label}`}
          >
            {style === "editorial" ? (
              <g>
                <circle cx="140" cy="136" r="104" fill="#e6dfd1" stroke="#b9b09f" strokeWidth="1.5" />
                <path d="M 118 194 L 118 228 L 162 228 L 162 194 Z" fill="#efc8ab" stroke="#221e1a" strokeWidth="2.4" />
                <path d="M 76 250 C 82 218, 108 214, 140 214 C 172 214, 198 218, 204 250 Z" fill="#2e6fa7" stroke="#221e1a" strokeWidth="2.4" />
                <ellipse cx="76" cy="136" rx="11" ry="16" fill="#efc8ab" stroke="#221e1a" strokeWidth="2.4" />
                <ellipse cx="204" cy="136" rx="11" ry="16" fill="#efc8ab" stroke="#221e1a" strokeWidth="2.4" />
                <path
                  d={`M 82 114 C 82 64, 198 64, 198 114 L 196 ${154 + jawOffset * 0.4} C 194 ${194 + jawOffset}, 166 ${206 + jawOffset}, 140 ${206 + jawOffset} C 114 ${206 + jawOffset}, 86 ${194 + jawOffset}, 84 ${154 + jawOffset * 0.4} Z`}
                  fill="#f7d7be"
                  stroke="#221e1a"
                  strokeWidth="2.6"
                />
                <path
                  d="M 78 112 C 74 56, 128 38, 168 48 C 198 56, 208 82, 202 118 C 192 94, 174 86, 148 86 C 118 86, 94 94, 78 112 Z"
                  fill="#2c2724"
                  stroke="#221e1a"
                  strokeWidth="2.4"
                  strokeLinejoin="round"
                />
                <path d="M 101 107 Q 114 102 126 107" fill="none" stroke="#2c2724" strokeWidth="2.8" strokeLinecap="round" />
                <path d="M 154 107 Q 166 102 179 107" fill="none" stroke="#2c2724" strokeWidth="2.8" strokeLinecap="round" />
                {isBlinking ? (
                  <g stroke="#221e1a" strokeWidth="2.6" strokeLinecap="round">
                    <path d="M 104 126 Q 114 130 124 126" fill="none" />
                    <path d="M 156 126 Q 166 130 176 126" fill="none" />
                  </g>
                ) : (
                  <g>
                    <circle cx="114" cy="126" r="5.5" fill="#221e1a" />
                    <circle cx="116" cy="124" r="1.8" fill="#ffffff" />
                    <circle cx="166" cy="126" r="5.5" fill="#221e1a" />
                    <circle cx="168" cy="124" r="1.8" fill="#ffffff" />
                  </g>
                )}
                <path d="M 140 126 L 136 144 L 145 145" fill="none" stroke="#221e1a" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                <ellipse cx="99" cy="146" rx="8" ry="4" fill="#e58a77" opacity="0.32" />
                <ellipse cx="181" cy="146" rx="8" ry="4" fill="#e58a77" opacity="0.32" />

                <MouthRenderer
                  shape={shape}
                  curves={curves}
                  cx={140}
                  cy={169 + jawOffset * 0.25}
                  inkColor="#221e1a"
                  cavityColor="#4a1c20"
                  tongueColor="#dc6a74"
                  lipFill="#df8c84"
                />
              </g>
            ) : (
              <g>
                <rect x="28" y="24" width="224" height="224" rx="28" fill="#dce7f2" stroke="#9db6cd" strokeWidth="1.5" />
                <path
                  d="M 66 126 C 62 66, 102 36, 140 36 C 178 36, 218 66, 214 126 L 210 184 L 182 174 L 98 174 L 70 184 Z"
                  fill="#29324b"
                  stroke="#181d2c"
                  strokeWidth="2.6"
                  strokeLinejoin="round"
                />
                <rect x="122" y="190" width="36" height="34" fill="#f3cbb1" stroke="#181d2c" strokeWidth="2.4" />
                <path d="M 74 248 C 82 214, 110 212, 140 212 C 170 212, 198 214, 206 248 Z" fill="#465c96" stroke="#181d2c" strokeWidth="2.6" />
                <ellipse cx="78" cy="140" rx="9" ry="14" fill="#f6d5be" stroke="#181d2c" strokeWidth="2.2" />
                <ellipse cx="202" cy="140" rx="9" ry="14" fill="#f6d5be" stroke="#181d2c" strokeWidth="2.2" />
                <path
                  d={`M 82 110 C 82 66, 198 66, 198 110 L 195 ${152 + jawOffset * 0.35} C 190 ${184 + jawOffset * 0.7}, 158 ${204 + jawOffset}, 140 ${205 + jawOffset} C 122 ${204 + jawOffset}, 90 ${184 + jawOffset * 0.7}, 85 ${152 + jawOffset * 0.35} Z`}
                  fill="#fce1ce"
                  stroke="#181d2c"
                  strokeWidth="2.6"
                />
                <path d="M 88 106 Q 140 120 192 106 L 192 94 Q 140 84 88 94 Z" fill="#e6bca2" opacity="0.55" />
                {isBlinking ? (
                  <g stroke="#181d2c" strokeWidth="3" strokeLinecap="round">
                    <path d="M 97 132 Q 112 138 126 132" fill="none" />
                    <path d="M 154 132 Q 168 138 183 132" fill="none" />
                  </g>
                ) : (
                  <g>
                    <ellipse cx="112" cy="130" rx="14" ry="13" fill="#ffffff" stroke="#181d2c" strokeWidth="2.2" />
                    <ellipse cx="114" cy="131" rx="8.5" ry="10.5" fill="#3a6bc4" />
                    <ellipse cx="114" cy="132" rx="4.5" ry="5.8" fill="#181d2c" />
                    <circle cx="110" cy="126" r="3" fill="#ffffff" />
                    <circle cx="118" cy="136" r="1.5" fill="#ffffff" />
                    <path d="M 96 125 Q 112 114 127 124" fill="none" stroke="#181d2c" strokeWidth="3.4" strokeLinecap="round" />

                    <ellipse cx="168" cy="130" rx="14" ry="13" fill="#ffffff" stroke="#181d2c" strokeWidth="2.2" />
                    <ellipse cx="166" cy="131" rx="8.5" ry="10.5" fill="#3a6bc4" />
                    <ellipse cx="166" cy="132" rx="4.5" ry="5.8" fill="#181d2c" />
                    <circle cx="162" cy="126" r="3" fill="#ffffff" />
                    <circle cx="170" cy="136" r="1.5" fill="#ffffff" />
                    <path d="M 153 124 Q 168 114 184 125" fill="none" stroke="#181d2c" strokeWidth="3.4" strokeLinecap="round" />
                  </g>
                )}
                <path d="M 98 110 Q 112 104 125 110" fill="none" stroke="#181d2c" strokeWidth="2.3" strokeLinecap="round" />
                <path d="M 155 110 Q 168 104 182 110" fill="none" stroke="#181d2c" strokeWidth="2.3" strokeLinecap="round" />
                <path
                  d="M 74 116 C 72 62, 114 42, 140 42 C 166 42, 208 62, 206 116 L 194 90 L 182 114 L 166 84 L 144 116 L 130 82 L 106 112 L 90 88 Z"
                  fill="#354162"
                  stroke="#181d2c"
                  strokeWidth="2.4"
                  strokeLinejoin="round"
                />
                <path d="M 139 144 L 141 148" fill="none" stroke="#181d2c" strokeWidth="2" strokeLinecap="round" />
                <ellipse cx="97" cy="150" rx="9" ry="4.5" fill="#f07e78" opacity="0.34" />
                <ellipse cx="183" cy="150" rx="9" ry="4.5" fill="#f07e78" opacity="0.34" />

                <MouthRenderer
                  shape={shape}
                  curves={curves}
                  cx={140}
                  cy={171 + jawOffset * 0.28}
                  inkColor="#181d2c"
                  cavityColor="#5c1b28"
                  tongueColor="#ee7483"
                  lipFill="#eb9490"
                />
              </g>
            )}
          </svg>
        )}
      </div>

      <div
        className={`shape-strip ${selectedCueIdx !== null ? "is-cue-editing" : ""}`}
        role="group"
        aria-label={selectedCueIdx !== null ? "Set selected cue mouth shape" : "Rhubarb mouth shapes"}
      >
        {RHUBARB_SHAPES.map((code) => {
          const desc = RHUBARB_DESCRIPTIONS[code];
          const active = shape === code;
          return (
            <button
              key={code}
              type="button"
              className={`shape-btn ${active ? "is-active" : ""}`}
              aria-pressed={lockedShape === code}
              aria-label={
                selectedCueIdx !== null
                  ? `Set cue to ${code}: ${desc.label}`
                  : `Shape ${code}: ${desc.label} (${desc.phonemes})`
              }
              title={
                selectedCueIdx !== null
                  ? `Swap cue -> ${code} (${desc.phonemes})`
                  : `${code}: ${desc.label} (${desc.phonemes})`
              }
              onClick={() => onSelectShapeButton(code)}
            >
              {code}
            </button>
          );
        })}
      </div>
    </section>
  );
}
