import { OCULUS_VISEMES, type FramePrediction } from "lipsync-2d-web";
import { BarsIcon, ChevronDownIcon } from "./Icons.tsx";

interface VisemePanelProps {
  frame: FramePrediction | null;
}

export function VisemePanel({ frame }: VisemePanelProps) {
  const curves = frame?.mouthCurves ?? { jawOpen: 0, lipRound: 0, lipClose: 1 };

  const curveItems = [
    ["Jaw", curves.jawOpen],
    ["Round", curves.lipRound],
    ["Close", curves.lipClose],
  ] as const;

  return (
    <>
      <div className="rail-group" aria-label="Mouth curves">
        {curveItems.map(([label, val]) => {
          const pct = Math.round(val * 100);
          const barPct = pct < 2 ? 0 : pct;
          return (
            <div key={label} className="curve-bar-row">
              <span className="curve-label">{label}</span>
              <div className="bar-track" aria-hidden="true">
                <div className="bar-fill" style={{ width: `${barPct}%` }} />
              </div>
              <span className="curve-val">{pct}%</span>
            </div>
          );
        })}
      </div>

      <details className="rail-details">
        <summary className="details-summary">
          <span className="details-title">
            <BarsIcon size={14} />
            Visemes
          </span>
          <ChevronDownIcon className="details-chevron" size={14} />
        </summary>
        <div className="details-body">
          <div className="viseme-grid">
            {OCULUS_VISEMES.map((name, idx) => {
              const prob = frame ? (frame.viseme15Probs[idx] ?? 0) : idx === 0 ? 1 : 0;
              const pct = Math.round(prob * 100);
              const isTop = frame ? frame.viseme15 === name : idx === 0;
              return (
                <div key={name} className={`viseme-row ${isTop ? "is-top" : ""}`}>
                  <span className="viseme-name">{name}</span>
                  <div className="bar-track" aria-hidden="true">
                    <div className="bar-fill" style={{ width: `${pct < 2 ? 0 : pct}%` }} />
                  </div>
                  <span className="viseme-val">{pct}%</span>
                </div>
              );
            })}
          </div>
        </div>
      </details>
    </>
  );
}
