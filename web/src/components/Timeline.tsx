import { useMemo, useRef, useState, type PointerEvent } from "react";
import {
  ANIME_VOWEL_KANA,
  OPENNESS3_KANA,
  OPENNESS4_KANA,
  RHUBARB_TO_ANIME_VOWEL,
  RHUBARB_TO_OPENNESS3,
  RHUBARB_TO_OPENNESS4,
  type AnalysisResult,
  type LipSyncCue,
  type MouthSetMode,
  type RhubarbShape,
  type TimelineFps,
} from "lipsync-2d-web";

interface TimelineProps {
  audio: AudioBuffer | null;
  analysis: AnalysisResult | null;
  cues: LipSyncCue<RhubarbShape>[];
  mouthSet?: MouthSetMode;
  fps: TimelineFps;
  page: number;
  frame: number;
  selected: number | null;
  onSeek: (time: number, scrub: boolean) => void;
  onSelect: (index: number, toggle?: boolean) => void;
  onNudge: (delta: number) => void;
  onMove: (right: number, time: number, mode: "preview" | "commit" | "cancel") => void;
}

type Drag = { id: number; first: number; cue: number; right?: number; start: number; moved: boolean; dial: boolean };

function envelope(audio: AudioBuffer | null, fps: number) {
  if (!audio) return [];
  const data = audio.getChannelData(0);
  const stride = audio.sampleRate / (fps * 4);
  let max = 0;
  const peaks = Array.from({ length: Math.ceil(data.length / stride) }, (_, i) => {
    let peak = 0;
    const end = Math.min(data.length, Math.floor((i+1) * stride));
    for (let j = Math.floor(i * stride); j < end; j++) peak = Math.max(peak, Math.abs(data[j]!));
    max = Math.max(max, peak);
    return peak;
  });
  return peaks.map(v => max ? 21 * (v / max) ** .7 : 0);
}

function dial(peaks: number[], first: number, rows: number, h: number) {
  const values = peaks.slice(first * 4, (first + rows) * 4);
  if (!values.length) return "";
  const side = (sign: number) => values.map((v,i) =>
    (51 + sign * v).toFixed(1) + " " + ((i + .5) * h / 4).toFixed(1));
  return "M" + [...side(-1), ...side(1).reverse()].join("L") + "Z";
}

export function Timeline({ audio, analysis, cues, mouthSet = "rhubarb", fps, frame, page, selected, onSeek, onSelect, onMove, onNudge }: TimelineProps) {
  const rows = fps * 5 / 3;
  const first = page * 5 * fps;
  const h = 584 / rows;
  const [moving, setMoving] = useState<number>();
  const drag = useRef<Drag | null>(null);
  const peaks = useMemo(() => envelope(audio, fps), [audio, fps]);
  const paths = useMemo(() => [0,1,2].map(c => dial(peaks, first + c * rows, rows, h)), [peaks, first, rows, h]);
  const total = Math.ceil((audio?.duration ?? analysis?.duration ?? 0) * fps);
  const spans = useMemo(() => {
    const spans = [];
    const groups = new Map<number, number>();
    for (let i = 0; i < cues.length; i++) {
      const cue = cues[i]!;
      const a = Math.min(total - 1, Math.round(cue.start * fps));
      const b = i === cues.length - 1 ? total : Math.round(cue.end * fps);
      if (a >= first + rows * 3) break;
      if (b < first) continue;
      const slot = groups.get(a) ?? 0;
      groups.set(a, slot + 1);
      spans.push({ i, a, b, slot, value: cue.value });
    }
    return spans.map(s => {
      const count = groups.get(s.a)!;
      const width = count === 1 ? 32 : 40 / count;
      return { ...s, width, x: 96 + (s.slot - (count - 1) / 2) * width };
    });
  }, [cues, first, fps, rows, total]);

  function locate(e: PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width * 3;
    const col = Math.min(2, Math.max(0, Math.floor(x)));
    const row = Math.floor((e.clientY - rect.top) * rows / rect.height);
    return { f: first + col * rows + Math.max(0, Math.min(rows - 1, row)), dial: x-col < 76/123 };
  }

  function down(e: PointerEvent<HTMLDivElement>) {
    if (e.button || drag.current) return;
    const { f, dial } = locate(e);
    if (f >= total) return;
    const mark = (e.target as Element).closest<SVGElement>("[data-cue],[data-boundary]");
    const cue = Number(mark?.dataset.cue ?? spans.find(c => f >= c.a && f < c.b)?.i ?? -1);
    const right = Number(mark?.dataset.boundary ?? mark?.dataset.cue) || undefined;
    setMoving(right);
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { id: e.pointerId, first: f, cue, right, start: right ? cues[right]!.start : 0, moved: false, dial };
  }

  function move(e: PointerEvent<HTMLDivElement>, end = false) {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    const { f } = locate(e);
    d.moved ||= f !== d.first;
    if (d.moved && d.right) {
      onMove(d.right, d.start + (f - d.first) / fps, end ? "commit" : "preview");
    } else if (d.moved && d.dial) {
      onSeek(f / fps, true);
    } else if (end && !d.moved) {
      if (d.cue >= 0) onSelect(d.cue, true);
      else onSeek(f / fps, true);
    }
    if (end) {
      drag.current = null;
      setMoving(undefined);
    }
  }

  function cancel() {
    if (drag.current?.right) onMove(drag.current.right, 0, "cancel");
    drag.current = null;
    setMoving(undefined);
  }

  return (
    <div id="xsheet" role="slider" tabIndex={0} aria-label="Exposure sheet, left or right to step, up or down to select cues, Shift to move start"
      aria-valuemin={1} aria-valuemax={Math.max(total,1)} aria-valuenow={frame + 1}
      aria-valuetext={"Frame " + (frame+1) + (selected === null ? "" : ", cue " + (selected+1) + " " + cues[selected]?.value)}
      onPointerDown={down} onPointerMove={move} onPointerUp={e => move(e,true)}
      onPointerCancel={cancel} onLostPointerCapture={cancel}
      onKeyDown={e => {
        if (e.key === "Escape") cancel();
        if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
        e.preventDefault();
        const delta = e.key === "ArrowUp" ? -1 : 1;
        if (e.shiftKey) onNudge(delta);
        else onSelect((selected ?? (delta > 0 ? -1 : cues.length)) + delta);
      }}>
      {paths.map((path, col) => {
        const start = first + rows * col;
        const play = frame - start;
        return (
          <div data-column={col} key={col}>
            <div className="lg"><span>FR</span><span>Dial</span><span>Mouth</span></div>
            <svg viewBox="0 0 123 584" preserveAspectRatio="none">
              <g fill="var(--print)" stroke="var(--print)">
                <path d="M0 0V584 M117 0V584" strokeWidth="1.3"/>
                <path d="M26 0V584 M76 0V584" strokeWidth=".8"/>
                {Array.from({length: rows+1}, (_,r) => {
                  const f = start+r;
                  return <g key={r} transform={"translate(0 " + (r*h) + ")"}>
                    <path d="M0 0H117" strokeWidth={f%fps===0 ? 1.8 : f%8===0 ? 1.1 : .45}/>
                    {r < rows && <g data-frame={f}>
                      <rect width="117" height={h} fill="transparent" stroke="none"/>
                      <text x="23" y={h*.5+3.1} stroke="none" textAnchor="end" fontSize={f>9998 ? 7 : f>=999 ? 8.5 : 10}
                        fontWeight={(f+1)%fps ? 400 : 700}>{f+1}</text>
                    </g>}
                  </g>;
                })}
              </g>
              <path d={path} fill="#79b0c238" stroke="#9fc5d2" strokeWidth=".85" strokeLinejoin="round"/>
              {analysis && <g className="notation" style={{animationDelay: (col*200)+"ms"}}>
                {spans.map(({i,a,b,value,x,width}) => {
                  if (a >= start + rows || (a < start && b <= start)) return null;
                  const y = (a-start)*h;
                  const end = (b-start)*h;
                  const length = Math.min(end-2.5,584) - Math.max(0,y+h);
                  const tick = b > a && b <= start+rows && i+1 < cues.length;
                  return <g key={i}>
                    {a >= start && <g data-cue={i} color={moving === i ? "var(--carmine)" : undefined} transform={"translate(" + x + " " + (y+h/2) + ")"}>
                      <rect x={-width/2} y={-h/2} width={width} height={h} fill="transparent"/>
                      {(() => {
                        const isJp = mouthSet !== "rhubarb";
                        const label =
                          mouthSet === "anime"
                            ? ANIME_VOWEL_KANA[RHUBARB_TO_ANIME_VOWEL[value]]
                            : mouthSet === "openness4"
                              ? OPENNESS4_KANA[RHUBARB_TO_OPENNESS4[value]]
                              : mouthSet === "openness3"
                                ? OPENNESS3_KANA[RHUBARB_TO_OPENNESS3[value]]
                                : value;
                        const baseSize = isJp
                          ? (label.length > 1 ? (fps === 30 ? 7.8 : 8.8) : (fps === 30 ? 9.5 : 11))
                          : (fps === 30 ? 13 : 15);
                        return (
                          <text
                            y={isJp ? "0.4" : "5.9"}
                            dominantBaseline={isJp ? "central" : undefined}
                            textAnchor="middle"
                            fill="currentColor"
                            fontFamily={isJp ? "sans-serif" : "KL"}
                            fontWeight="700"
                            fontSize={Math.min(width, baseSize)}
                          >{label}</text>
                        );
                      })()}
                      {selected === i && <rect x={-Math.min(width,22)/2} y={-h/2+.6} width={Math.min(width,22)} height={h-1} fill="none" stroke="var(--carmine)" strokeWidth="1.8" transform="rotate(-2)"/>}
                    </g>}
                    {length > 0 && <path d={"M96 " + Math.max(0,y+h) + "l.6 " + length} stroke="currentColor" strokeWidth="1.5"/>}
                    {tick && <g data-boundary={i+1} color={moving === i+1 ? "var(--carmine)" : undefined} transform={"translate(96 " + (end-2.5) + ")"}>
                      {(length > 0 || moving === i+1) && <path d="M-4 0H5" stroke="currentColor" strokeWidth={moving === i+1 ? 2.2 : 1.4}/>}
                      <rect x="-15" y={length > 0 ? -7 : -.5} width="30" height={length > 0 ? 10 : 3} fill="transparent"/>
                    </g>}
                  </g>;
                })}
              </g>}
              {play>=0 && play<rows && <g className="ruler" transform={"translate(0 " + (play+1)*h + ")"}>
                <rect x="-9" width="130" height="18" fill="#e7a96524" stroke="var(--amber)"/>
                {Array.from({length:17},(_,k) => <path key={k} d={"M"+(k*7.6-5)+" 0v"+(k%4?3:6)} stroke="var(--amber)" strokeWidth=".8"/>)}
                <path d={"M-12 "+(-h/2-5)+"l7 5-7 5Z"} fill="var(--carmine)"/>
              </g>}
            </svg>
            {spans.map(({a,b,i}) => {
              const from = Math.max(start, a+1);
              const to = Math.min(start+rows, b-1);
              if (to <= from) return null;
              return <div key={i} className="pan" style={{top: (from-start)*100/rows+"%", height: (to-from)*100/rows+"%"}}/>;
            })}
            {total < start+rows && <div className="pan" style={{bottom: 0, width: "100%", height: Math.min(rows,start+rows-total)*100/rows+"%"}}/>}
          </div>
        );
      })}
    </div>
  );
}
