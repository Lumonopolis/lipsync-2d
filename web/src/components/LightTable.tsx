import { memo, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import {
  ANIME_VOWEL_KANA,
  OPENNESS3_KANA,
  OPENNESS4_KANA,
  RHUBARB_DESCRIPTIONS,
  RHUBARB_SHAPES,
  RHUBARB_TO_ANIME_VOWEL,
  RHUBARB_TO_OPENNESS3,
  RHUBARB_TO_OPENNESS4,
  type AnimeVowel,
  type MouthCurves,
  type MouthSetMode,
  type Openness3Level,
  type Openness4Level,
  type RhubarbShape,
} from "lipsync-2d-web";
import { createDemoSpriteRig, fileToDataUrl, loadImageFromUrl, matchShapeFromFilename, sliceMouthSpriteSheet, type CustomRigConfig } from "../utils/customRig.ts";
import type { VectorStyle } from "./CharacterStage.tsx";
import "../styles/table.css";

interface TableProps {
  shape: RhubarbShape;
  previous: RhubarbShape | null;
  style: VectorStyle;
  curves?: MouthCurves;
  frame: number;
  customRig: CustomRigConfig;
  onUpdateCustomRig: (next: CustomRigConfig) => void;
  onStageError: (msg: string) => void;
}

const inkDark = "#211E24", blue = "#6AA8E8", carmine = "#E55A56", ivory = "#F5EFE4", cardInk = "#E6DFD2";
const geometry: Record<RhubarbShape, [number, number, number]> = {
  X: [24, 0, 0], A: [28, 0, 0], B: [30, 7, .15], C: [30, 15, .35], D: [30, 25, .45],
  E: [21, 19, .85], F: [12, 11, 1], G: [28, 7, .1], H: [27, 14, .3],
};

function Mouth({
  shape,
  curves,
  ghost = false,
  darkCard = false,
}: {
  shape: RhubarbShape;
  curves?: MouthCurves;
  ghost?: boolean;
  darkCard?: boolean;
}) {
  const clip = useId();
  const [width, height, round] = geometry[shape];
  const w = Math.max(5.5, width / 2 - (curves && height ? (curves.lipRound - .3) * 1.8 : 0));
  const h = height + (curves && height ? (curves.jawOpen - .5) * 5 : 0);
  const ink = ghost ? "#C8323C" : darkCard ? cardInk : inkDark;
  const cavity = darkCard ? "#121016" : "#4E2028";
  const tongue = darkCard ? "#C86A73" : "#D46E78";
  const teeth = darkCard ? "#EFE9DC" : ivory;
  const k = w * (1 - round * .55);
  const d = shape === "E" || shape === "F"
    ? `M${-w} 0 C${-w} ${-.56*h} ${w} ${-.56*h} ${w} 0 C${w} ${.86*h} ${-w} ${.86*h} ${-w} 0Z`
    : `M${-w} 0 C${-k} ${-.43*h} ${k} ${-.43*h} ${w} 0 C${k} ${.9*h} ${-k} ${.9*h} ${-w} 0Z`;
  const lower = "BCD".includes(shape);
  const upperY = Math.max(2.5, h * .25) - .34*h;
  const lowerY = h * .64 - Math.max(2.7, h * .23);
  return <g fill="none" stroke={ink} strokeWidth={ghost ? 1.5 : 2} strokeLinecap="round" strokeLinejoin="round">
    {shape === "X" ? <path d="M-11.5 0 Q0 2.6 11.5 -.2"/> :
      shape === "A" ? <>
        <path d="M-13.5 0 Q0 -1.5 13.5 0" strokeWidth="2.5"/>
        <path d="M-16 -2.4q-1.5 2.4 .4 4.8M16 -2.4q1.5 2.4 -.4 4.8" strokeWidth="1.35"/>
      </> : shape === "G" ? <>
        <path d="M-13.5 1 Q0 7.6 13.5 1M-13.5 -3.8Q0 -6.2 13.5 -3.8"/>
        <path d="M-11 -3.3H11L9.8 2.5Q0 3.4 -9.8 2.5Z" fill={ghost ? "none" : teeth} strokeWidth="1.55"/>
      </> : <>
        <clipPath id={clip}><path d={d}/></clipPath>
        {!ghost && <g clipPath={`url(#${clip})`} strokeWidth=".85">
          <path d={d} fill={cavity}/>
          {shape !== "F" && <path d={`M-16 -12H16V${upperY} Q0 ${upperY + .65} -16 ${upperY}Z`} fill={teeth}/>}
          {"CDE".includes(shape) && <ellipse cx="0" cy={h * (lower ? .43 : .56)} rx={w * .64} ry={h * .2} fill={tongue}/>}
          {lower && <path d={`M-16 ${lowerY}Q0 ${lowerY + .85} 16 ${lowerY}V22H-16Z`} fill={teeth}/>}
          {shape === "B" && <path d={`M${-w} 0.4 Q0 1.2 ${w} 0.4`} stroke={darkCard ? "#2A262E" : inkDark} strokeWidth="1.2"/>}
          {shape === "H" && <path d="M-8 11Q-6 -2 0 -.8 Q6 -1 8 11Z" fill={tongue}/>}
        </g>}
        <path d={d}/>
      </>}
  </g>;
}

const Disc = memo(function Disc() {
  return <>
    <defs>
      <radialGradient id="light" cy=".45" r=".58">
        <stop stopColor="#C2BDB2"/><stop offset=".68" stopColor="#ADA89D"/><stop offset="1" stopColor="#8F8B81"/>
      </radialGradient>
      <radialGradient id="spill">
        <stop offset=".68" stopColor="#E7A965" stopOpacity=".11"/><stop offset="1" stopColor="#E7A965" stopOpacity="0"/>
      </radialGradient>
      <clipPath id="unlit"><path clipRule="evenodd" d="M0 0H860V600H0Z M158 312a252 252 0 1 0 504 0a252 252 0 1 0 -504 0"/></clipPath>
      <clipPath id="glass"><circle cx="410" cy="312" r="252"/></clipPath>
    </defs>
    <circle cx="410" cy="312" r="326" fill="url(#spill)"/>
    <circle cx="410" cy="312" r="268" fill="#0C1014" stroke="#2D3742" strokeWidth="1.4"/>
    {Array.from({ length: 72 }, (_, i) =>
      <path key={i} transform={`rotate(${i*5} 410 312)`} d={i % 6 ? "M410 56v-4" : "M410 56v-8"}
        stroke={i % 6 ? "#556470" : "#8EA0AE"} strokeWidth={i % 6 ? .8 : 1.25}/>)}
    <circle cx="410" cy="312" r="252" fill="url(#light)" stroke="#232B33" strokeWidth="1.2"/>
    <g clipPath="url(#unlit)">
      <rect transform="rotate(-3 410 312)" x="142" y="88" width="540" height="440" fill="#000" opacity=".42"/>
      <rect transform="rotate(-3 410 312)" x="140" y="82" width="540" height="440" fill="#232A32" stroke="#36424E" strokeWidth="1.1"/>
    </g>
    <g clipPath="url(#glass)">
      <rect x="140" y="82" width="540" height="440" transform="rotate(-3 410 312)" fill="#D6D1C5" opacity=".28"/>
    </g>
    <g transform="rotate(-3 410 312)" fill="#0C1014">
      <path d="M254 519H566V531H254Z" fill="#1E252D" stroke="#323E4A" strokeWidth=".9"/>
      <path d="M255 520H565" stroke="#536473" strokeWidth=".9"/>
      <rect x="291" y="499" width="36" height="9" rx="4" stroke="#3C4957" strokeWidth=".7"/>
      <circle cx="410" cy="504" r="7" stroke="#3C4957" strokeWidth=".7"/>
      <rect x="493" y="499" width="36" height="9" rx="4" stroke="#3C4957" strokeWidth=".7"/>
    </g>
  </>;
});

const CelPortrait = memo(function CelPortrait({ mira, jaw }: { mira: boolean; jaw: number }) {
  if (mira) {
    return <>
      {/* Subtle studio non-photo blue registration guides */}
      <g fill="none" stroke="#4D84BA" opacity=".22" strokeWidth=".9">
        <path d="M140 34V256M64 130H216"/>
        <circle cx="140" cy="126" r="66" strokeDasharray="3 4"/>
      </g>
      {/* Back hair silhouette (deep indigo-slate cel) */}
      <path
        d="M72 132 C68 68, 102 38, 140 38 C178 38, 212 68, 208 132 L205 202 C196 208, 186 202, 180 194 L100 194 C94 202, 84 208, 75 202 Z"
        fill="#273147" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"
      />
      {/* Back hair shadow plane */}
      <path d="M80 166 L200 166 L197 196 L83 196 Z" fill="#1B2233" opacity=".68"/>
      {/* Neck + warm cel shadow cast by jaw */}
      <path d="M123 192 L123 230 L157 230 L157 192 Z" fill="#F0CEB5" stroke={inkDark} strokeWidth="2.1"/>
      <path d={`M123 ${196 + jaw * .4} Q140 ${214 + jaw} 157 ${196 + jaw * .4} L157 ${212 + jaw * .5} Q140 ${222 + jaw * .6} 123 ${212 + jaw * .5} Z`} fill="#D5A68C"/>
      {/* Collar & studio jacket shoulders */}
      <path d="M62 254 C70 222, 104 218, 140 218 C176 218, 210 222, 218 254 Z" fill="#3B4D6B" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"/>
      <path d="M114 220 L140 239 L166 220" fill="none" stroke="#DCE2EA" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round"/>
      <path d="M114 220 L140 239 L166 220" fill="none" stroke={inkDark} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"/>
      {/* Ears */}
      <path d="M82 132 C72 130, 72 152, 85 154" fill="#F2D2BA" stroke={inkDark} strokeWidth="2" strokeLinecap="round"/>
      <path d="M198 132 C208 130, 208 152, 195 154" fill="#F2D2BA" stroke={inkDark} strokeWidth="2" strokeLinecap="round"/>
      {/* Face cel fill + subtle jaw motion */}
      <path
        d={`M84 112 C84 68, 196 68, 196 112 L193 ${150 + jaw * .35} C188 ${184 + jaw * .8}, 160 ${202 + jaw}, 140 ${204 + jaw} C120 ${202 + jaw}, 92 ${184 + jaw * .8}, 87 ${150 + jaw * .35} Z`}
        fill="#F8DEC9" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"
      />
      {/* Bang cast shadow + soft cheek warmth */}
      <path d="M86 106 Q140 120 194 106 L194 92 Q140 84 86 92 Z" fill="#DFB69D" opacity=".55"/>
      <ellipse cx="98" cy="149" rx="9" ry="4.2" fill="#E68A82" opacity=".32"/>
      <ellipse cx="182" cy="149" rx="9" ry="4.2" fill="#E68A82" opacity=".32"/>
      {/* Expressive anime studio eyes */}
      {[113, 167].map((cx, idx) => (
        <g key={cx}>
          <ellipse cx={cx} cy="130" rx="13.5" ry="12" fill="#FCFBF8" stroke={inkDark} strokeWidth="1.6"/>
          <ellipse cx={cx + (idx ? -1 : 1)} cy="131" rx="8" ry="9.8" fill="#3B629E"/>
          <ellipse cx={cx + (idx ? -1 : 1)} cy="134" rx="6.2" ry="5.5" fill="#6D95CF" opacity=".7"/>
          <ellipse cx={cx + (idx ? -1 : 1)} cy="130.5" rx="4.2" ry="5.2" fill="#181D2B"/>
          <circle cx={cx - 3.2} cy="126.2" r="2.7" fill="#FFFFFF"/>
          <circle cx={cx + 3.6} cy="135.2" r="1.4" fill="#FFFFFF" opacity=".9"/>
          <path d={`M${cx - 15} 125 Q${cx} 114.5 ${cx + 15} 125`} fill="none" stroke={inkDark} strokeWidth="3.3" strokeLinecap="round"/>
          <path d={`M${cx - 10} 142 Q${cx} 144.2 ${cx + 10} 142`} fill="none" stroke={inkDark} strokeWidth="1.2" opacity=".7" strokeLinecap="round"/>
        </g>
      ))}
      {/* Thin round glasses + bridge */}
      <g fill="none" stroke="#2D3645" strokeWidth="1.55" opacity=".82">
        <circle cx="113" cy="131" r="17.5"/>
        <circle cx="167" cy="131" r="17.5"/>
        <path d="M130.5 130 Q140 125 149.5 130M88 128 L95.5 130M184.5 130 L192 128"/>
      </g>
      {/* Eyebrows + clean anime nose mark */}
      <path d="M99 109 Q113 103.5 125 108.5 M155 108.5 Q167 103.5 181 109" fill="none" stroke="#222938" strokeWidth="2.1" strokeLinecap="round"/>
      <path d="M139 144 L141.5 148.5" fill="none" stroke={inkDark} strokeWidth="1.8" strokeLinecap="round"/>
      {/* Layered front bangs + cel specular ribbon */}
      <path
        d="M78 118 C76 64, 108 42, 140 42 C172 42, 204 64, 202 118 L192 92 L182 115 L167 84 L146 115 L133 82 L111 112 L96 86 Z"
        fill="#33405C" stroke={inkDark} strokeWidth="2.2" strokeLinejoin="round"
      />
      <path d="M98 76 Q118 65 136 72 M148 72 Q166 66 184 78" fill="none" stroke="#6E82A8" strokeWidth="2.8" strokeLinecap="round" opacity=".55"/>
    </>;
  }

  return <>
    {/* Subtle studio non-photo blue registration guides */}
    <g fill="none" stroke="#4D84BA" opacity=".22" strokeWidth=".9">
      <path d="M140 34V256M64 130H216"/>
      <circle cx="140" cy="126" r="66" strokeDasharray="3 4"/>
    </g>
    {/* Neck + dynamic chin-cast shadow */}
    <path d="M121 192 L121 232 L159 232 L159 192 Z" fill="#E8C2A4" stroke={inkDark} strokeWidth="2.1"/>
    <path d={`M121 ${196 + jaw * .4} Q140 ${215 + jaw} 159 ${196 + jaw * .4} L159 ${214 + jaw * .5} Q140 ${224 + jaw * .6} 121 ${214 + jaw * .5} Z`} fill="#C9997C"/>
    {/* Clean indie studio sweater & collar shoulders */}
    <path d="M60 254 C68 222, 102 216, 140 216 C178 216, 212 222, 220 254 Z" fill="#3B5B6E" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"/>
    <path d="M114 218 L140 236 L166 218" fill="#E8E1D4" stroke={inkDark} strokeWidth="2" strokeLinejoin="round"/>
    <path d="M114 218 L124 234 L140 227 L156 234 L166 218" fill="none" stroke={inkDark} strokeWidth="1.9" strokeLinejoin="round"/>
    {/* Balanced ears */}
    <path d="M84 126 C72 124, 71 150, 86 153" fill="#EDCCB1" stroke={inkDark} strokeWidth="2.1" strokeLinecap="round"/>
    <path d="M81 134 C77 137, 78 144, 84 146" fill="none" stroke="#B78C72" strokeWidth="1.4" strokeLinecap="round"/>
    <path d="M196 126 C208 124, 209 150, 194 153" fill="#EDCCB1" stroke={inkDark} strokeWidth="2.1" strokeLinecap="round"/>
    <path d="M199 134 C203 137, 202 144, 196 146" fill="none" stroke="#B78C72" strokeWidth="1.4" strokeLinecap="round"/>
    {/* Sculpted cel face & jaw */}
    <path
      d={`M85 112 C84 68, 196 68, 195 112 L193 ${152 + jaw * .35} C189 ${188 + jaw * .85}, 163 ${204 + jaw}, 140 ${206 + jaw} C117 ${204 + jaw}, 91 ${188 + jaw * .85}, 87 ${152 + jaw * .35} Z`}
      fill="#F3D4BA" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"
    />
    {/* Subtle cel side-plane shadow & cheek warmth */}
    <path d={`M176 96 C190 116, 190 158, 174 ${188 + jaw * .6} C186 ${174 + jaw * .5}, 193 ${150 + jaw * .3}, 194 112 Z`} fill="#DFB597" opacity=".48"/>
    <ellipse cx="100" cy="147" rx="8.5" ry="4" fill="#DC8374" opacity=".26"/>
    <ellipse cx="180" cy="147" rx="8.5" ry="4" fill="#DC8374" opacity=".26"/>
    {/* Expressive editorial-indie eyes */}
    {[114, 166].map((cx) => (
      <g key={cx}>
        <ellipse cx={cx} cy="127" rx="11.5" ry="9.5" fill="#FCFBF8" stroke={inkDark} strokeWidth="1.6"/>
        <circle cx={cx + 1.2} cy="127.5" r="5.8" fill="#3B4F5C"/>
        <circle cx={cx + 1.2} cy="127.5" r="3.4" fill="#1B1F26"/>
        <circle cx={cx - 1.5} cy="124.8" r="1.9" fill="#FFFFFF"/>
        <path d={`M${cx - 13} 123.5 Q${cx} 114.5 ${cx + 13} 123.5`} fill="none" stroke={inkDark} strokeWidth="3" strokeLinecap="round"/>
      </g>
    ))}
    {/* Confident eyebrows & clean studio nose */}
    <path d="M99 107 Q114 101 128 106.5 M152 106.5 Q166 101 181 107" fill="none" stroke="#2D2421" strokeWidth="2.9" strokeLinecap="round"/>
    <path d="M139 126 L136 144 Q140 147 146 145" fill="none" stroke={inkDark} strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round"/>
    <path d="M135 147 Q141 151 147 147" fill="none" stroke="#C9997C" strokeWidth="1.4" opacity=".7" strokeLinecap="round"/>
    {/* Swept warm-espresso cel hair with layered fringe & highlight band */}
    <path
      d="M80 116 C72 78, 92 44, 130 40 C138 34, 152 36, 156 42 C176 44, 194 56, 200 76 C206 94, 204 108, 198 122 C192 102, 180 90, 162 92 L152 84 L144 92 C128 84, 110 88, 98 98 C89 100, 85 107, 80 116 Z"
      fill="#392E2B" stroke={inkDark} strokeWidth="2.3" strokeLinejoin="round"
    />
    <path d="M98 73 Q126 57 162 62 M116 80 Q142 70 174 75" fill="none" stroke="#6F5C54" strokeWidth="2.4" strokeLinecap="round" opacity=".52"/>
  </>;
});

function Character({ shape, previous, style, curves }: Pick<TableProps, "shape" | "previous" | "style" | "curves">) {
  const mira = style === "indie";
  const jaw = curves ? curves.jawOpen * 4.5 : shape === "D" ? 4 : shape === "C" || shape === "E" ? 2.5 : 0;
  return <g transform="translate(211.2 108.4) scale(1.42)">
    <CelPortrait mira={mira} jaw={jaw}/>
    {previous && <g transform="translate(139 170.5) scale(1.16)" opacity=".34"><Mouth shape={previous} ghost/></g>}
    <g transform={`translate(140 ${170 + jaw * .25}) scale(1.15)`}><Mouth shape={shape} curves={curves}/></g>
  </g>;
}

type RigProps = Pick<TableProps, "shape" | "customRig" | "onUpdateCustomRig" | "onStageError">;
type Source = "base" | "sheet" | "sprites";
const uploads: [Source, string, string][] = [
  ["base", "Base PNG", "Upload character base image"],
  ["sprites", "Mouth files", "Upload mouth sprites, X and A–H"],
  ["sheet", "Mouth sheet", "Upload a 3×3, 9×1 or 1×9 mouth sprite sheet, X then A–H"],
];
const bound = (value: number, min: number, max: number) => Math.max(min, Math.min(max, Math.round(value*10)/10));

function CustomArt({ customRig: rig, shape, onUpdateCustomRig: update, onStageError }: RigProps) {
  const field = useRef<SVGSVGElement>(null);
  const [guide, showGuide] = useState(true);
  const { mouthX: x, mouthY: y, mouthScale: size } = rig;
  const mouth = rig.mouthDataUrls[shape] ?? rig.mouthDataUrls.X;
  const drag = useRef<{ start: DOMPoint; x: number; y: number; size: number } | null>(null);
  const move = (a: number, b: number) => update({ ...rig, mouthX: bound(a,5,95), mouthY: bound(b,5,95) });
  const scale = (s: number) => update({ ...rig, mouthScale: bound(s,10,75) });
  const point = (e: PointerEvent) =>
    new DOMPoint(e.clientX, e.clientY).matrixTransform(field.current!.getScreenCTM()!.inverse());
  function handlers(resize: boolean) {
    return {
      onPointerDown(e: PointerEvent<HTMLButtonElement>) {
        if (e.button !== 0 || !e.isPrimary) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = { start: point(e), x, y, size };
      },
      onPointerMove(e: PointerEvent<HTMLButtonElement>) {
        const d = drag.current;
        if (!d || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
        const p = point(e), dx = p.x - d.start.x, dy = p.y - d.start.y;
        if (resize) scale(d.size + 1.28 * (dx * (x <= 63 ? 1 : -1) + .75 * dy * (y <= 68 ? 1 : -1)));
        else move(d.x + dx, d.y + dy);
      },
      onLostPointerCapture() { drag.current = null; },
      onKeyDown(e: KeyboardEvent) {
        const step = e.shiftKey ? 5 : 1;
        const dx = e.key === "ArrowRight" ? step : e.key === "ArrowLeft" ? -step : 0;
        const dy = e.key === "ArrowDown" ? step : e.key === "ArrowUp" ? -step : 0;
        if (!dx && !dy) return;
        e.preventDefault();
        e.stopPropagation();
        if (resize) scale(size + dx - dy);
        else move(x + dx, y + dy);
      },
    };
  }

  async function upload(source: Source, files: File[]) {
    if (!files.length) return;
    try {
      const read = async (file: File) => {
        const url = await fileToDataUrl(file);
        await loadImageFromUrl(url);
        return url;
      };
      if (source === "base") {
        update({ ...rig, name: files[0].name.replace(/\.[^/.]+$/, ""), baseDataUrl: await read(files[0]) });
      } else if (source === "sheet") {
        update({ ...rig, mouthDataUrls: await sliceMouthSpriteSheet(await fileToDataUrl(files[0])) });
      } else {
        const next = { ...rig.mouthDataUrls };
        let mapped = 0;
        for (const file of files) {
          const code = matchShapeFromFilename(file.name) ?? (files.length === 1 ? shape : null);
          if (code && RHUBARB_SHAPES.includes(code)) {
            next[code] = await read(file);
            mapped++;
          }
        }
        if (!mapped) throw new Error("Name mouth files X.png, A.png–H.png, MBP.png, AI.png or rest.png");
        update({ ...rig, mouthDataUrls: next });
      }
      showGuide(true);
    } catch (err) {
      onStageError(err instanceof Error ? err.message : String(err));
    }
  }

  return <>
    <div className="field-plane">
      <div className="sprite-crop">
        {rig.baseDataUrl && <img src={rig.baseDataUrl} alt={rig.name} className="rig-base" draggable={false}/>}
        {mouth && <img className="rig-mouth" src={mouth} alt={`Mouth ${shape}`} draggable={false}
          style={{ left: x+"%", top: y+"%", width: size+"%" }}/>}
      </div>
      {guide && <>
        <svg id="field" ref={field} viewBox="0 0 100 100" fill="none" stroke="#2D68A8" aria-hidden>
          <path d="M0 0H100V100H0ZM50 -3V103M-3 50H103" strokeWidth=".3" opacity=".68"/>
          <path d="M0 0L100 100M0 100L100 0" strokeWidth=".2" strokeDasharray="1 1" opacity=".46"/>
          {Array.from({ length: 11 }, (_, i) => {
            const t = (i+1)*100/12;
            return <path key={i} d={`M${t} 0V100M0 ${t}H100`} strokeWidth=".18" opacity=".35"/>;
          })}
          {Array.from({ length: 12 }, (_, i) =>
            <text key={i} x="-2" y={(i+.64)*100/12} fontFamily="CP" fontWeight="700" fontSize="3.2"
              textAnchor="end" fill="#6AA8E8" stroke="none">{i+1}</text>)}
        </svg>
        <div className="mouth-box" style={{ width: size+"%", left: x+"%", top: y+"%" }}>
          <button type="button" id="cross" aria-label={`Place mouth, ${x}% across, ${y}% down. Use arrow keys.`}
            data-x={x} data-y={y} {...handlers(false)}>
            <svg width="44" height="44" viewBox="0 0 44 44" aria-hidden>
              <path d="M22 2V13M22 31V42M2 22H13M31 22H42" stroke="#111519" strokeWidth="3.2"/>
              <path d="M22 2V13M22 31V42M2 22H13M31 22H42M22 20V24M20 22H24" stroke={blue} strokeWidth="1.7"/>
            </svg>
          </button>
          <button type="button" id="scale-handle" role="slider" aria-label="Mouth scale"
            aria-valuenow={size} aria-valuemin={10} aria-valuemax={75} aria-valuetext={size+"%"}
            style={{ left: x <= 63 ? "100%" : 0, top: y <= 68 ? "100%" : 0,
              cursor: (x <= 63) === (y <= 68) ? "nwse-resize" : "nesw-resize" }} {...handlers(true)}/>
        </div>
      </>}
    </div>
    <div className="rig-tabs" role="group" aria-label="Custom character">
      {uploads.map(([source,name,title]) => <div key={source}>
        <input id={source+"-file"} type="file" hidden multiple={source === "sprites"}
          accept={"image/png,image/webp,image/svg+xml"+(source === "base" ? ",image/jpeg" : "")}
          onChange={e => {
            void upload(source, Array.from(e.currentTarget.files ?? []));
            e.currentTarget.value = "";
          }}/>
        <button id={"load-"+source} className="tab" type="button" aria-label={title} title={title}
          onClick={() => document.getElementById(source+"-file")!.click()}>{name}</button>
      </div>)}
      <button type="button" className="tab" id="guide" aria-pressed={guide} onClick={() => showGuide(!guide)}><span className={guide ? "box on" : "box"}><i/>Guide</span></button>
      <button type="button" className="tab" id="restore-rig" title="Restore Kitsune and reset placement"
        onClick={() => { update(createDemoSpriteRig()); showGuide(true); }}>Restore</button>
      <button type="button" className="tab" id="size-minus" onClick={() => scale(size-1)}>Size −</button>
      <button type="button" className="tab" id="size-plus" onClick={() => scale(size+1)}>Size +</button>
    </div>
  </>;
}

export function LightTable(props: TableProps) {
  const { shape, style, frame } = props;
  const name = style === "editorial" ? "Otto" : style === "indie" ? "Mira" : props.customRig.name;
  return <section id="table" aria-label="Light table">
    <div className="table-art">
      <svg viewBox="0 0 860 600" role="img" aria-label={`${name}, mouth ${shape}, frame ${frame}`}>
        <Disc/>
        <g transform="rotate(-3 410 312)">
          {style !== "custom" && <Character {...props}/>}
          <text x="662" y="116" className="drawing-number" textAnchor="end" fill="#B8C2CC">{String(frame).padStart(4,"0")}</text>
        </g>
      </svg>
      {style === "custom" && <CustomArt {...props}/>}
    </div>
  </section>;
}

const CardArt = memo(function CardArt({ shape }: { shape: RhubarbShape }) {
  return <svg viewBox="0 0 82 104" aria-hidden>
    <g fill="#0C1014" stroke="#303B47" strokeWidth=".7"><circle cx="25" cy="7" r="2.6"/><circle cx="57" cy="7" r="2.6"/></g>
    <text x="7" y="31" className="letter">{shape}</text>
    <g transform="translate(41 55) scale(1.48)"><Mouth shape={shape} darkCard/></g>
    <text x="41" y="96" textAnchor="middle" className="hint">
      {shape === "B" ? "k s t d" : RHUBARB_DESCRIPTIONS[shape].phonemes.replaceAll(",", "")}
    </text>
  </svg>;
});

const ANIME_CARD_META: ReadonlyArray<{
  vowel: AnimeVowel;
  kana: string;
  rhubarb: RhubarbShape;
  hint: string;
}> = [
  { vowel: "N", kana: ANIME_VOWEL_KANA.N, rhubarb: "X", hint: "rest" },
  { vowel: "a", kana: ANIME_VOWEL_KANA.a, rhubarb: "D", hint: "a" },
  { vowel: "i", kana: ANIME_VOWEL_KANA.i, rhubarb: "B", hint: "i" },
  { vowel: "u", kana: ANIME_VOWEL_KANA.u, rhubarb: "F", hint: "u" },
  { vowel: "e", kana: ANIME_VOWEL_KANA.e, rhubarb: "C", hint: "e" },
  { vowel: "o", kana: ANIME_VOWEL_KANA.o, rhubarb: "E", hint: "o" },
];

const OPENNESS4_CARD_META: ReadonlyArray<{
  level: Openness4Level;
  kana: string;
  rhubarb: RhubarbShape;
  hint: string;
}> = [
  { level: "closed", kana: OPENNESS4_KANA.closed, rhubarb: "X", hint: "closed" },
  { level: "small", kana: OPENNESS4_KANA.small, rhubarb: "B", hint: "small" },
  { level: "mid", kana: OPENNESS4_KANA.mid, rhubarb: "C", hint: "mid" },
  { level: "open", kana: OPENNESS4_KANA.open, rhubarb: "D", hint: "open" },
];

const OPENNESS3_CARD_META: ReadonlyArray<{
  level: Openness3Level;
  kana: string;
  rhubarb: RhubarbShape;
  hint: string;
}> = [
  { level: "closed", kana: OPENNESS3_KANA.closed, rhubarb: "X", hint: "closed" },
  { level: "half", kana: OPENNESS3_KANA.half, rhubarb: "C", hint: "half" },
  { level: "open", kana: OPENNESS3_KANA.open, rhubarb: "D", hint: "open" },
];

const AnimeCardArt = memo(function AnimeCardArt({
  kana,
  rhubarb,
  hint,
}: {
  kana: string;
  rhubarb: RhubarbShape;
  hint: string;
}) {
  return <svg viewBox="0 0 82 104" aria-hidden>
    <g fill="#0C1014" stroke="#303B47" strokeWidth=".7"><circle cx="25" cy="7" r="2.6"/><circle cx="57" cy="7" r="2.6"/></g>
    <text x="7" y="30" className={kana.length > 1 ? "letter kana two-char" : "letter kana"}>{kana}</text>
    <g transform="translate(41 56) scale(1.48)"><Mouth shape={rhubarb} darkCard/></g>
    <text x="41" y="96" textAnchor="middle" className="hint">{hint}</text>
  </svg>;
});

export function MouthCards({
  shape,
  mouthSet = "rhubarb",
  onSelect,
}: {
  shape: RhubarbShape;
  mouthSet?: MouthSetMode;
  onSelect: (s: RhubarbShape) => void;
}) {
  if (mouthSet === "anime") {
    const activeVowel: AnimeVowel = RHUBARB_TO_ANIME_VOWEL[shape] ?? "N";
    return <div id="chart" className="anime" role="group" aria-label="Anime 5-vowel mouth chart">
      {ANIME_CARD_META.map(({ vowel, kana, rhubarb, hint }) => (
        <button
          key={vowel}
          type="button"
          data-shape={rhubarb}
          data-anime={vowel}
          aria-pressed={activeVowel === vowel}
          aria-label={`${kana} (${hint})`}
          onClick={() => onSelect(rhubarb)}
        >
          <AnimeCardArt kana={kana} rhubarb={rhubarb} hint={hint} />
        </button>
      ))}
    </div>;
  }
  if (mouthSet === "openness4") {
    const activeLevel: Openness4Level = RHUBARB_TO_OPENNESS4[shape] ?? "closed";
    return <div id="chart" className="openness4" role="group" aria-label="4-level Japanese kuchipaku openness chart">
      {OPENNESS4_CARD_META.map(({ level, kana, rhubarb, hint }) => (
        <button
          key={level}
          type="button"
          data-shape={rhubarb}
          data-openness={level}
          aria-pressed={activeLevel === level}
          aria-label={`${kana} (${hint})`}
          onClick={() => onSelect(rhubarb)}
        >
          <AnimeCardArt kana={kana} rhubarb={rhubarb} hint={hint} />
        </button>
      ))}
    </div>;
  }
  if (mouthSet === "openness3") {
    const activeLevel: Openness3Level = RHUBARB_TO_OPENNESS3[shape] ?? "closed";
    return <div id="chart" className="openness3" role="group" aria-label="3-level Japanese kuchipaku openness chart">
      {OPENNESS3_CARD_META.map(({ level, kana, rhubarb, hint }) => (
        <button
          key={level}
          type="button"
          data-shape={rhubarb}
          data-openness={level}
          aria-pressed={activeLevel === level}
          aria-label={`${kana} (${hint})`}
          onClick={() => onSelect(rhubarb)}
        >
          <AnimeCardArt kana={kana} rhubarb={rhubarb} hint={hint} />
        </button>
      ))}
    </div>;
  }
  return <div id="chart" role="group" aria-label="Mouth chart">
    {RHUBARB_SHAPES.map(s => <button key={s} type="button" data-shape={s} aria-pressed={s === shape}
      aria-label={`${s} ${RHUBARB_DESCRIPTIONS[s].label}`} onClick={() => onSelect(s)}>
      <CardArt shape={s}/>
    </button>)}
  </div>;
}

export function Curves({ curves }: { curves?: MouthCurves }) {
  const values = [curves?.jawOpen, curves?.lipRound, curves?.lipClose];
  return <section id="curves" aria-label="Mouth curves">
    <h2>Mouth curves</h2>
    <div>{["JAW","ROUND","CLOSE"].map((name,i) => {
      const value = values[i] ?? 0;
      return <div key={name} role="meter" aria-label={name} aria-valuemin={0} aria-valuemax={1} aria-valuenow={value}>
        <svg viewBox="0 0 40 178" aria-hidden>
          <path stroke="#5B8EA3" strokeWidth="1.2" d="M20 11V167"/>
          {Array.from({ length: 11 }, (_, k) => <path key={k} d={k%5 ? "M15 0H25" : "M11 0H29"}
            transform={`translate(0 ${167-15.6*k})`} stroke="#5B8EA3" strokeWidth={k%5 ? .85 : 1.2}/>)}
          <path d="M7 -5L17 0L7 5M18 0H33" transform={`translate(0 ${167-156*value})`} stroke={carmine}
            fill="none" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.2"/>
        </svg>
        {name}
      </div>;
    })}</div>
  </section>;
}
