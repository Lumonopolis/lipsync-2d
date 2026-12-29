import { memo, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import {
  ANIME_VOWEL_KANA,
  RHUBARB_DESCRIPTIONS,
  RHUBARB_SHAPES,
  RHUBARB_TO_ANIME_VOWEL,
  type AnimeVowel,
  type MouthCurves,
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

const graphite = "#3B3F45", blue = "#4A86C8", carmine = "#C8323C", white = "#FFFAF0";
const geometry: Record<RhubarbShape, [number, number, number]> = {
  X: [24, 0, 0], A: [28, 0, 0], B: [30, 7, .15], C: [30, 15, .35], D: [30, 25, .45],
  E: [21, 19, .85], F: [12, 11, 1], G: [28, 7, .1], H: [27, 14, .3],
};

function Mouth({ shape, curves, ghost = false }: { shape: RhubarbShape; curves?: MouthCurves; ghost?: boolean }) {
  const clip = useId();
  const [width, height, round] = geometry[shape];
  const w = Math.max(5.5, width / 2 - (curves && height ? (curves.lipRound - .3) * 1.8 : 0));
  const h = height + (curves && height ? (curves.jawOpen - .5) * 5 : 0);
  const ink = ghost ? carmine : graphite;
  const k = w * (1 - round * .55);
  const d = shape === "E" || shape === "F"
    ? `M${-w} 0 C${-w} ${-.56*h} ${w} ${-.56*h} ${w} 0 C${w} ${.86*h} ${-w} ${.86*h} ${-w} 0Z`
    : `M${-w} 0 C${-k} ${-.43*h} ${k} ${-.43*h} ${w} 0 C${k} ${.9*h} ${-k} ${.9*h} ${-w} 0Z`;
  const lower = "BCD".includes(shape);
  const upperY = Math.max(2.5, h * .25) - .34*h;
  const lowerY = h * .64 - Math.max(2.7, h * .23);
  return <g fill="none" stroke={ink} strokeWidth={ghost ? 1.55 : 2} strokeLinecap="round" strokeLinejoin="round">
    {shape === "X" ? <path d="M-12 0 Q-.6 3 12 -.25"/> :
      shape === "A" ? <>
        <path d="M-14 0 Q0 -1.6 14 0" strokeWidth="2.7"/>
        <path d="M-16.5 -2.5q-1.6 2.5 .4 5M16.5 -2.5q1.6 2.5 -.4 5" strokeWidth="1.4"/>
      </> : shape === "G" ? <>
        <path d="M-14 1 Q0 8 14 1M-14 -4Q0 -6.5 14 -4"/>
        <path d="M-11.2 -3.5H11.2L10 2.6Q0 3.6 -10 2.6Z" fill={ghost ? "none" : white} strokeWidth="1.6"/>
      </> : <>
        <clipPath id={clip}><path d={d}/></clipPath>
        {!ghost && <g clipPath={`url(#${clip})`} strokeWidth=".9">
          <path d={d} fill="#5A5452"/>
          {shape !== "F" && <path d={`M-16 -12H16V${upperY} Q0 ${upperY + .65} -16 ${upperY}Z`} fill={white}/>}
          {"CDE".includes(shape) && <ellipse cx="0" cy={h * (lower ? .41 : .55)} rx={w * .64} ry={h * .19} fill="#9D8F8F"/>}
          {lower && <path d={`M-16 ${lowerY}Q0 ${lowerY + .85} 16 ${lowerY}V22H-16Z`} fill={white}/>}
          {shape === "H" && <path d="M-8 11Q-6 -2 0 -.8 Q6 -1 8 11Z" fill="#9D8F8F"/>}
        </g>}
        <path d={d}/>
      </>}
  </g>;
}

const Disc = memo(function Disc() {
  return <>
    <defs>
      <filter id="pencil" x="-15%" y="-20%" width="130%" height="140%">
        <feTurbulence type="fractalNoise" baseFrequency=".85" numOctaves="2" seed="4" result="grain"/>
        <feDisplacementMap in="SourceGraphic" in2="grain" scale="1.5" xChannelSelector="R" yChannelSelector="G"/>
      </filter>
      <pattern id="hair" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(-35)">
        <path d="M1 0V4" stroke={graphite} strokeWidth=".93" opacity=".6"/>
      </pattern>
      <radialGradient id="light" cy=".45" r=".55">
        <stop stopColor="#FFF7E4"/><stop offset=".65" stopColor="#FBF3E2"/><stop offset="1" stopColor="#E4E9E6"/>
      </radialGradient>
      <radialGradient id="spill">
        <stop offset=".72" stopColor="#FFF0D2" stopOpacity=".2"/><stop offset="1" stopColor="#FFF0D2" stopOpacity="0"/>
      </radialGradient>
      <clipPath id="unlit"><path clipRule="evenodd" d="M0 0H860V600H0Z M158 312a252 252 0 1 0 504 0a252 252 0 1 0 -504 0"/></clipPath>
      <clipPath id="glass"><circle cx="410" cy="312" r="252"/></clipPath>
    </defs>
    <circle cx="410" cy="312" r="324" fill="url(#spill)"/>
    <circle cx="410" cy="312" r="267" fill="#0F1517" stroke="#344146"/>
    {Array.from({ length: 72 }, (_, i) =>
      <path key={i} transform={`rotate(${i*5} 410 312)`} d={i % 6 ? "M410 56v-4" : "M410 56v-8"}
        stroke="#7D8B8E" strokeWidth={i % 6 ? .75 : 1.2}/>)}
    <circle cx="410" cy="312" r="252" fill="url(#light)"/>
    <g clipPath="url(#unlit)">
      <rect transform="rotate(-3 410 312)" x="141" y="86" width="540" height="440" opacity=".17"/>
      <rect transform="rotate(-3 410 312)" x="140" y="82" width="540" height="440" fill="#B9BCB4" opacity=".9"/>
    </g>
    <g clipPath="url(#glass)">
      <rect x="140" y="82" width="540" height="440" transform="rotate(-3 410 312)" fill="#FFFAF0" opacity=".78"/>
    </g>
    <g transform="rotate(-3 410 312)" fill="#1A2224">
      <path d="M254 519H566V531H254Z" fill="#2A3235"/>
      <path d="M255 520H565" stroke="#566368"/>
      <rect x="291" y="499" width="36" height="9" rx="4"/>
      <circle cx="410" cy="504" r="7"/>
      <rect x="493" y="499" width="36" height="9" rx="4"/>
    </g>
  </>;
});

const Portrait = memo(function Portrait({ mira }: { mira: boolean }) {
  return <>
    <g fill="none" stroke={blue} opacity=".75">
      <circle cx="140" cy="118" r="64"/>
      <path d="M140 40Q137 140 140 226M74 125Q140 132 206 125M104 170Q140 177 176 170M82 138Q94 208 140 214Q186 208 198 138"/>
      <path d="M118 150H162" strokeDasharray="3 3"/>
    </g>
    <g filter="url(#pencil)" fill="none" stroke={graphite} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      {mira ? <>
        <path d="M74 152 C62 90 92 40 140 40 C188 40 218 90 206 152 C204 168 198 178 189 182 L189 112 C182 90 168 84 158 96 C150 80 132 80 124 96 C114 84 98 90 91 112 L91 182 C82 178 76 168 74 152Z" fill="url(#hair)" strokeWidth="2.1"/>
        <path d="M91 112 C98 96 110 92 124 96 M158 96 C170 92 184 98 189 112M126 57Q137 49 146 50M152 58Q163 58 171 66" strokeWidth="1.4"/>
        <path d="M101 111 Q112 105 124 109 M156 109 Q168 105 179 111" strokeWidth="2.3"/>
        <path d="M92 126L98 128M128 128Q140 121 152 128M182 128L188 126M141 140Q136 151 143 153" strokeWidth="1.9"/>
        {[113,167].map(x => <g key={x}>
          <circle cx={x} cy="130" r="15" strokeWidth="1.9"/>
          <ellipse cx={x} cy="131" rx="4.6" ry="5.8" fill={graphite} stroke="none"/>
          <circle cx={x-1.5} cy="128.5" r="1.5" fill={white} stroke="none"/>
        </g>)}
        <path d="M104 150h.1M110 156h.1M98 156h.1M176 150h.1M170 156h.1M182 156h.1M106 147h.1M174 147h.1" strokeWidth="2.45"/>
        <path d="M114 228 Q140 236 166 228 L168 240 Q140 248 112 240Z M60 252 C68 240 96 236 112 240 M168 240 C184 236 212 240 220 252"/>
      </> : <>
        <path d="M80 112 C70 80 88 50 118 46 C126 34 150 32 162 42 C186 40 206 62 200 96 C204 104 202 112 196 116 C190 100 176 92 166 98 C158 86 140 86 132 96 C122 88 104 92 96 108 C90 104 84 108 80 112Z" fill="url(#hair)" strokeWidth="2.1"/>
        <path d="M140 42 C134 26 152 20 154 32 M100 70 C108 62 116 64 120 58 M148 56 C156 52 164 56 170 50" strokeWidth="1.6"/>
        <path d="M88 118 C72 110 70 142 90 148 M84 126 C80 130 82 138 88 140 M192 118 C208 110 210 142 190 148 M196 126 C200 130 198 138 192 140" strokeWidth="1.9"/>
        <path d="M100 107 C107 98 120 97 128 103 M153 106 C162 103 172 103 181 108" strokeWidth="2.6"/>
        {[114,166].map(x => <g key={x}>
          <ellipse cx={x} cy="125" rx="9.5" ry="11.5" strokeWidth="1.8"/>
          <circle cx={x+3.5} cy="127" r="4.6" fill={graphite} stroke="none"/>
          <circle cx={x+2} cy="125" r="1.5" fill={white} stroke="none"/>
        </g>)}
        <path d="M139 130 C134 141 127 149 134 155 C140 160 149 157 151 150 C152 146 148 143 144 145"/>
        <path d="M102 240 L122 227 L140 242 L158 227 L178 240 M58 252 C68 238 94 234 102 240 M178 240 C186 234 212 238 222 252"/>
      </>}
    </g>
  </>;
});

function Character({ shape, previous, style, curves }: Pick<TableProps, "shape" | "previous" | "style" | "curves">) {
  const mira = style === "indie";
  const jaw = curves ? curves.jawOpen * 4.5 : shape === "D" ? 4 : shape === "C" || shape === "E" ? 2.5 : 0;
  return <g transform="translate(211.2 108.4) scale(1.42)">
    <Portrait mira={mira}/>
    <path d={mira
      ? `M92 116 C92 156 104 ${194+jaw} 140 ${204+jaw} C176 ${194+jaw} 188 156 188 116 M124 ${197+jaw}L124 230 M156 ${197+jaw}L156 230`
      : `M88 110 C84 150 98 ${196+jaw} 140 ${208+jaw} C182 ${196+jaw} 196 150 192 110 M124 ${201+jaw}L122 227 M156 ${201+jaw}L158 227`}
      fill="none" stroke={graphite} strokeLinecap="round" strokeWidth="2.1" filter="url(#pencil)"/>
    {previous && <g transform="translate(138 171.5) scale(1.2)" opacity=".38"><Mouth shape={previous} ghost/></g>}
    <g transform={`translate(140 ${170+jaw*.25}) scale(1.15)`} filter="url(#pencil)"><Mouth shape={shape} curves={curves}/></g>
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
        <svg id="field" ref={field} viewBox="0 0 100 100" fill="none" stroke={blue} aria-hidden>
          <path d="M0 0H100V100H0ZM50 -3V103M-3 50H103" strokeWidth=".3" opacity=".72"/>
          <path d="M0 0L100 100M0 100L100 0" strokeWidth=".2" strokeDasharray="1 1" opacity=".5"/>
          {Array.from({ length: 11 }, (_, i) => {
            const t = (i+1)*100/12;
            return <path key={i} d={`M${t} 0V100M0 ${t}H100`} strokeWidth=".18" opacity=".37"/>;
          })}
          {Array.from({ length: 12 }, (_, i) =>
            <text key={i} x="-2" y={(i+.64)*100/12} fontFamily="CP" fontWeight="700" fontSize="3.2"
              textAnchor="end" fill={blue} stroke="none">{i+1}</text>)}
        </svg>
        <div className="mouth-box" style={{ width: size+"%", left: x+"%", top: y+"%" }}>
          <button type="button" id="cross" aria-label={`Place mouth, ${x}% across, ${y}% down. Use arrow keys.`}
            data-x={x} data-y={y} {...handlers(false)}>
            <svg width="44" height="44" viewBox="0 0 44 44" aria-hidden>
              <path d="M22 2V13M22 31V42M2 22H13M31 22H42" stroke={white} strokeWidth="3"/>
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
          <text x="662" y="116" className="drawing-number" textAnchor="end" fill={graphite}>{String(frame).padStart(4,"0")}</text>
        </g>
      </svg>
      {style === "custom" && <CustomArt {...props}/>}
    </div>
  </section>;
}

const CardArt = memo(function CardArt({ shape }: { shape: RhubarbShape }) {
  return <svg viewBox="0 0 82 104" aria-hidden>
    <g fill="#1D2629" opacity=".9"><circle cx="25" cy="7" r="2.6"/><circle cx="57" cy="7" r="2.6"/></g>
    <text x="7" y="31" className="letter">{shape}</text>
    <g transform="translate(41 54) scale(1.53)" filter="url(#pencil)"><Mouth shape={shape}/></g>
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
    <g fill="#1D2629" opacity=".9"><circle cx="25" cy="7" r="2.6"/><circle cx="57" cy="7" r="2.6"/></g>
    <text x="7" y="30" className="letter kana">{kana}</text>
    <g transform="translate(41 55) scale(1.53)" filter="url(#pencil)"><Mouth shape={rhubarb}/></g>
    <text x="41" y="96" textAnchor="middle" className="hint">{hint}</text>
  </svg>;
});

export function MouthCards({
  shape,
  mouthSet = "rhubarb",
  onSelect,
}: {
  shape: RhubarbShape;
  mouthSet?: "rhubarb" | "anime";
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
          <path stroke={blue} strokeWidth="1.2" d="M20 11V167"/>
          {Array.from({ length: 11 }, (_, k) => <path key={k} d={k%5 ? "M15 0H25" : "M11 0H29"}
            transform={`translate(0 ${167-15.6*k})`} stroke={blue} strokeWidth={k%5 ? .85 : 1.2}/>)}
          <path d="M7 -5L17 0L7 5M18 0H33" transform={`translate(0 ${167-156*value})`} stroke={carmine}
            fill="none" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.2"/>
        </svg>
        {name}
      </div>;
    })}</div>
  </section>;
}
