import type { TheoryDiagramKind } from '../problems.types'

type TheoryDiagramProps = {
  kind: TheoryDiagramKind
  caption: string
}

function DiagramSvg({ kind }: { kind: TheoryDiagramKind }) {
  switch (kind) {
    case 'scaling-range':
      return (
        <svg viewBox="0 0 420 140" className="theory-svg" aria-hidden="true">
          <line x1="32" y1="40" x2="388" y2="40" stroke="currentColor" strokeOpacity="0.25" strokeWidth="1.5" />
          <line x1="32" y1="102" x2="388" y2="102" stroke="#047857" strokeOpacity="0.65" strokeWidth="1.75" />
          {[
            [60, 120],
            [140, 175],
            [260, 260],
            [355, 325],
          ].map(([xTop, xBot], idx) => (
            <g key={idx}>
              <line x1={xTop} y1="46" x2={xBot} y2="96" stroke="currentColor" strokeOpacity="0.3" strokeDasharray="3 3" />
              <circle cx={xTop} cy="40" r="4.5" fill="#171716" />
              <circle cx={xBot} cy="102" r="4.5" fill="#047857" />
            </g>
          ))}
          <text x="32" y="24" className="svg-label">Raw scale [x_min ... x_max]</text>
          <text x="32" y="124" className="svg-label-accent">Normalized [0.0 ... 1.0] or clipped [q_low, q_high]</text>
        </svg>
      )

    case 'vector-angle':
      return (
        <svg viewBox="0 0 420 155" className="theory-svg" aria-hidden="true">
          <circle cx="120" cy="118" r="76" fill="none" stroke="currentColor" strokeOpacity="0.16" strokeDasharray="4 4" />
          <line x1="36" y1="118" x2="250" y2="118" stroke="currentColor" strokeOpacity="0.25" />
          <line x1="120" y1="142" x2="120" y2="24" stroke="currentColor" strokeOpacity="0.25" />
          <line x1="120" y1="118" x2="225" y2="54" stroke="#171716" strokeWidth="2" />
          <line x1="120" y1="118" x2="205" y2="118" stroke="#047857" strokeWidth="2" />
          <path d="M 164 118 A 44 44 0 0 0 157 95" fill="none" stroke="#b45309" strokeWidth="1.75" />
          <text x="172" y="106" className="svg-label-warn">θ</text>
          <text x="230" y="54" className="svg-label">a / ||a||₂</text>
          <text x="210" y="122" className="svg-label-accent">b / ||b||₂</text>
          <text x="275" y="72" className="svg-label">cos(θ) = +1 aligned</text>
          <text x="275" y="92" className="svg-label">cos(θ) =  0 orthogonal</text>
          <text x="275" y="112" className="svg-label">cos(θ) = -1 opposite</text>
        </svg>
      )

    case 'sigmoid-softmax':
      return (
        <svg viewBox="0 0 420 150" className="theory-svg" aria-hidden="true">
          <line x1="35" y1="122" x2="215" y2="122" stroke="currentColor" strokeOpacity="0.25" />
          <line x1="125" y1="22" x2="125" y2="132" stroke="currentColor" strokeOpacity="0.2" />
          <line x1="35" y1="30" x2="215" y2="30" stroke="currentColor" strokeOpacity="0.16" strokeDasharray="3 3" />
          <path
            d="M 40 120 C 90 120, 108 112, 125 76 C 142 40, 160 32, 210 32"
            fill="none"
            stroke="#047857"
            strokeWidth="2.2"
          />
          <circle cx="125" cy="76" r="3.5" fill="#171716" />
          <text x="132" y="74" className="svg-label">0.5</text>
          <text x="42" y="25" className="svg-label">1.0</text>
          <text x="42" y="138" className="svg-label">z ≪ 0 (use exp(z))</text>
          <text x="235" y="46" className="svg-label">Shift trick: z - max(z)</text>
          <rect x="235" y="58" width="155" height="22" rx="4" fill="#f4f4f5" stroke="currentColor" strokeOpacity="0.14" />
          <text x="244" y="73" className="svg-label">max shifted exponent = 0</text>
          <rect x="235" y="90" width="155" height="22" rx="4" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.3" />
          <text x="244" y="105" className="svg-label-accent">0 &lt; exp(z - m) ≤ 1</text>
        </svg>
      )

    case 'leakage-split':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <text x="24" y="24" className="svg-label">Dataset Groups / Classes</text>
          <rect x="24" y="34" width="110" height="36" rx="5" fill="#f4f4f5" stroke="currentColor" strokeOpacity="0.2" />
          <text x="34" y="56" className="svg-label">Group A / Class 0</text>
          <rect x="148" y="34" width="110" height="36" rx="5" fill="#f4f4f5" stroke="currentColor" strokeOpacity="0.2" />
          <text x="158" y="56" className="svg-label">Group B / Class 1</text>
          <rect x="272" y="34" width="120" height="36" rx="5" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.45" />
          <text x="284" y="56" className="svg-label-accent">Group C (Val Split)</text>
          <line x1="79" y1="70" x2="120" y2="96" stroke="currentColor" strokeOpacity="0.35" />
          <line x1="203" y1="70" x2="155" y2="96" stroke="currentColor" strokeOpacity="0.35" />
          <line x1="332" y1="70" x2="332" y2="96" stroke="#047857" strokeOpacity="0.65" />
          <rect x="24" y="96" width="234" height="34" rx="5" fill="#ffffff" stroke="#171716" strokeWidth="1.25" />
          <text x="38" y="117" className="svg-label">Train Fold (fit scaler / mean / std here)</text>
          <rect x="272" y="96" width="120" height="34" rx="5" fill="#ecfdf5" stroke="#047857" strokeWidth="1.25" />
          <text x="286" y="117" className="svg-label-accent">Validation (zero leak)</text>
        </svg>
      )

    case 'gd-landscape':
      return (
        <svg viewBox="0 0 420 150" className="theory-svg" aria-hidden="true">
          <path d="M 38 30 Q 150 165, 262 30" fill="none" stroke="currentColor" strokeOpacity="0.28" strokeWidth="1.75" />
          <circle cx="62" cy="58" r="4.5" fill="#171716" />
          <circle cx="105" cy="95" r="4.5" fill="#171716" />
          <circle cx="150" cy="112" r="5" fill="#047857" />
          <line x1="65" y1="61" x2="100" y2="91" stroke="#b45309" strokeWidth="1.75" />
          <line x1="109" y1="97" x2="144" y2="110" stroke="#047857" strokeWidth="1.75" />
          <text x="44" y="22" className="svg-label">Loss L(w, b)</text>
          <text x="156" y="132" className="svg-label-accent">w* (minimum)</text>
          <rect x="278" y="34" width="122" height="86" rx="6" fill="#f9f9f7" stroke="currentColor" strokeOpacity="0.14" />
          <text x="288" y="54" className="svg-label">θ ← θ - η · ∇L(θ)</text>
          <text x="288" y="76" className="svg-label">• Simultaneous step</text>
          <text x="288" y="94" className="svg-label">• Warmup + decay η</text>
          <text x="288" y="112" className="svg-label">• Clipped ||∇|| ≤ cap</text>
        </svg>
      )

    case 'pca-eigen':
      return (
        <svg viewBox="0 0 420 150" className="theory-svg" aria-hidden="true">
          <line x1="36" y1="126" x2="365" y2="30" stroke="#047857" strokeWidth="1.75" />
          <line x1="168" y1="22" x2="218" y2="132" stroke="currentColor" strokeOpacity="0.22" strokeDasharray="3 3" />
          {[
            [95, 92, 100, 108],
            [135, 72, 141, 95],
            [180, 96, 174, 86],
            [232, 54, 236, 68],
            [276, 70, 270, 58],
            [312, 34, 315, 45],
          ].map(([x, y, px, py], idx) => (
            <g key={idx}>
              <line x1={x} y1={y} x2={px} y2={py} stroke="#b45309" strokeOpacity="0.55" strokeWidth="1" />
              <circle cx={x} cy={y} r="3.5" fill="#171716" />
              <circle cx={px} cy={py} r="2.8" fill="#047857" />
            </g>
          ))}
          <text x="280" y="25" className="svg-label-accent">Principal axis v₁ (max variance)</text>
          <text x="28" y="142" className="svg-label">Centered points x - μ projected orthogonally onto eigenvectors</text>
        </svg>
      )

    case 'attention-matrix':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <rect x="26" y="34" width="68" height="72" rx="4" fill="#ffffff" stroke="currentColor" strokeOpacity="0.3" />
          <text x="48" y="74" className="svg-label">Q·Kᵀ</text>
          <text x="34" y="26" className="svg-label">Scores / √d_k</text>
          <text x="104" y="74" className="svg-label">→</text>
          <g transform="translate(124, 34)">
            {[0, 1, 2].map((r) =>
              [0, 1, 2].map((c) => {
                const masked = c > r
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={c * 24}
                    y={r * 24}
                    width="22"
                    height="22"
                    rx="2"
                    fill={masked ? '#f4f4f5' : '#ecfdf5'}
                    stroke={masked ? '#d4d4cc' : '#047857'}
                    strokeOpacity={masked ? 0.8 : 0.45}
                  />
                )
              }),
            )}
          </g>
          <text x="124" y="26" className="svg-label-accent">Masked Softmax W</text>
          <text x="206" y="74" className="svg-label">× V →</text>
          <rect x="252" y="34" width="136" height="72" rx="4" fill="#f9f9f7" stroke="#171716" strokeWidth="1.2" />
          <text x="264" y="64" className="svg-label">Contextual Output</text>
          <text x="264" y="84" className="svg-label">masked cells weight = 0</text>
        </svg>
      )

    case 'tree-split':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <rect x="135" y="16" width="150" height="36" rx="6" fill="#ffffff" stroke="#171716" strokeWidth="1.2" />
          <text x="150" y="38" className="svg-label">Parent: H(S) or Gini(S)</text>
          <line x1="175" y1="52" x2="105" y2="88" stroke="currentColor" strokeOpacity="0.45" />
          <line x1="245" y1="52" x2="315" y2="88" stroke="currentColor" strokeOpacity="0.45" />
          <text x="95" y="72" className="svg-label">x ≤ t</text>
          <text x="292" y="72" className="svg-label">x &gt; t</text>
          <rect x="34" y="88" width="144" height="40" rx="6" fill="#ecfdf5" stroke="#047857" strokeWidth="1.2" />
          <text x="48" y="112" className="svg-label-accent">Left Child (purer)</text>
          <rect x="242" y="88" width="144" height="40" rx="6" fill="#ecfdf5" stroke="#047857" strokeWidth="1.2" />
          <text x="256" y="112" className="svg-label-accent">Right Child (purer)</text>
        </svg>
      )

    case 'kmeans-voronoi':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <line x1="210" y1="16" x2="210" y2="132" stroke="currentColor" strokeOpacity="0.25" strokeDasharray="4 4" />
          <circle cx="110" cy="76" r="6" fill="none" stroke="#047857" strokeWidth="2.2" />
          <circle cx="310" cy="76" r="6" fill="none" stroke="#b45309" strokeWidth="2.2" />
          {[
            [72, 52],
            [86, 102],
            [138, 60],
            [128, 98],
          ].map(([x, y], i) => (
            <g key={`l-${i}`}>
              <line x1={x} y1={y} x2="110" y2="76" stroke="#047857" strokeOpacity="0.35" />
              <circle cx={x} cy={y} r="3.5" fill="#171716" />
            </g>
          ))}
          {[
            [274, 48],
            [284, 104],
            [340, 62],
            [346, 96],
          ].map(([x, y], i) => (
            <g key={`r-${i}`}>
              <line x1={x} y1={y} x2="310" y2="76" stroke="#b45309" strokeOpacity="0.35" />
              <circle cx={x} cy={y} r="3.5" fill="#171716" />
            </g>
          ))}
          <text x="86" y="136" className="svg-label-accent">Centroid c₀ (mean)</text>
          <text x="284" y="136" className="svg-label-warn">Centroid c₁ (mean)</text>
        </svg>
      )

    case 'confusion-roc':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <g transform="translate(26, 28)">
            <rect x="0" y="0" width="66" height="46" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.4" />
            <text x="22" y="27" className="svg-label-accent">TN</text>
            <rect x="68" y="0" width="66" height="46" fill="#fff1f2" stroke="#be123c" strokeOpacity="0.35" />
            <text x="91" y="27" className="svg-label">FP</text>
            <rect x="0" y="48" width="66" height="46" fill="#fff1f2" stroke="#be123c" strokeOpacity="0.35" />
            <text x="22" y="75" className="svg-label">FN</text>
            <rect x="68" y="48" width="66" height="46" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.4" />
            <text x="91" y="75" className="svg-label-accent">TP</text>
          </g>
          <g transform="translate(226, 24)">
            <rect x="0" y="0" width="104" height="96" fill="none" stroke="currentColor" strokeOpacity="0.25" />
            <line x1="0" y1="96" x2="104" y2="0" stroke="currentColor" strokeOpacity="0.2" strokeDasharray="3 3" />
            <path d="M 0 96 L 0 46 L 34 46 L 34 14 L 104 0" fill="none" stroke="#047857" strokeWidth="2" />
            <text x="28" y="114" className="svg-label">FPR → 1</text>
            <text x="112" y="48" className="svg-label-accent">ROC / PR</text>
            <text x="112" y="66" className="svg-label">Ranking Area</text>
          </g>
        </svg>
      )

    case 'calibration-bins':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <line x1="40" y1="120" x2="210" y2="24" stroke="currentColor" strokeOpacity="0.3" strokeDasharray="4 4" />
          <rect x="52" y="96" width="26" height="24" fill="#f4f4f5" stroke="#171716" strokeOpacity="0.3" />
          <rect x="92" y="70" width="26" height="50" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.5" />
          <rect x="132" y="54" width="26" height="66" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.5" />
          <rect x="172" y="34" width="26" height="86" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.5" />
          <text x="40" y="138" className="svg-label">0.0        Confidence Bins        1.0</text>
          <text x="234" y="48" className="svg-label">Perfect calibration: y = x</text>
          <text x="234" y="70" className="svg-label-accent">ECE = Σ (|Bₘ|/N) |acc - conf|</text>
          <text x="234" y="94" className="svg-label">Interval bounds: [lo, hi]</text>
        </svg>
      )

    case 'sql-fanout-window':
      return (
        <svg viewBox="0 0 420 148" className="theory-svg" aria-hidden="true">
          <rect x="24" y="30" width="94" height="72" rx="5" fill="#ffffff" stroke="#171716" strokeWidth="1.2" />
          <text x="36" y="52" className="svg-label">Table A /</text>
          <text x="36" y="70" className="svg-label">Partition</text>
          <text x="36" y="88" className="svg-label">Keys</text>
          <line x1="118" y1="66" x2="152" y2="48" stroke="currentColor" strokeOpacity="0.4" />
          <line x1="118" y1="66" x2="152" y2="86" stroke="currentColor" strokeOpacity="0.4" />
          <rect x="152" y="28" width="112" height="32" rx="4" fill="#f4f4f5" stroke="currentColor" strokeOpacity="0.2" />
          <text x="162" y="48" className="svg-label">Aggregate / CTE</text>
          <rect x="152" y="70" width="112" height="32" rx="4" fill="#ecfdf5" stroke="#047857" strokeOpacity="0.45" />
          <text x="162" y="90" className="svg-label-accent">Window Frame</text>
          <text x="276" y="68" className="svg-label">→</text>
          <rect x="296" y="34" width="100" height="64" rx="5" fill="#ffffff" stroke="#047857" strokeWidth="1.2" />
          <text x="310" y="60" className="svg-label-accent">Deterministic</text>
          <text x="310" y="78" className="svg-label-accent">Grain Output</text>
        </svg>
      )
  }
}

export function TheoryDiagram({ kind, caption }: TheoryDiagramProps) {
  return (
    <figure className="theory-diagram-card">
      <DiagramSvg kind={kind} />
      <figcaption className="theory-diagram-caption">{caption}</figcaption>
    </figure>
  )
}
