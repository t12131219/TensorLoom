import { useMemo, useState } from 'react';
import { einopsRule, formatDim } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

const presets: Array<{ label: string; pattern: string; shape: number[]; axisSizes: Record<string, number> }> = [
  { label: 'NCHW ↔ NHWC', pattern: 'b (h w) c -> b c h w', shape: [2, 196, 768], axisSizes: { h: 14, w: 14 } },
  { label: 'Flatten', pattern: 'b c h w -> b (h w) c', shape: [2, 64, 14, 14], axisSizes: {} },
  { label: 'Split Heads', pattern: 'b l (h d) -> b h l d', shape: [2, 16, 256], axisSizes: { h: 8 } },
  { label: 'Patchify', pattern: 'b c (h p1) (w p2) -> b (c p1 p2) h w', shape: [2, 3, 28, 28], axisSizes: { p1: 2, p2: 2 } },
];

const axisColors = ['#34d399', '#38bdf8', '#a78bfa', '#f59e0b', '#f472b6'];

export function EinopsWirerWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const initial = presets[0];
  const [pattern, setPattern] = useState(typeof params.pattern === 'string' ? params.pattern : initial.pattern);
  const [shape, setShape] = useState<number[]>(inputShape.length >= 3 ? inputShape : initial.shape);
  const [axisSizes, setAxisSizes] = useState<Record<string, number>>(initial.axisSizes);

  const result = useMemo(() => einopsRule(shape, pattern, axisSizes), [axisSizes, pattern, shape]);

  const [lhsRaw = '', rhsRaw = ''] = pattern.split('->').map((s) => s.trim());
  const lhsTokens = lhsRaw.match(/\([^)]+\)|\S+/g) ?? [];
  const rhsTokens = rhsRaw.match(/\([^)]+\)|\S+/g) ?? [];

  // Flatten axes for left/right visual cards while tracking composite groups like "(h w)"
  const lhsCards = useMemo(() => {
    const cards: Array<{ id: string; label: string; dimText: string; groupLabel?: string; groupIndex: number; color: string }> = [];
    let colorIdx = 0;
    lhsTokens.forEach((tok, gIdx) => {
      const dimVal = shape[gIdx] !== undefined ? String(shape[gIdx]) : '?';
      if (tok.startsWith('(') && tok.endsWith(')')) {
        const inner = tok.slice(1, -1).trim().split(/\s+/);
        inner.forEach((ax) => {
          const axVal = axisSizes[ax] !== undefined ? String(axisSizes[ax]) : '?';
          cards.push({ id: ax, label: `${ax} : ${axVal}`, dimText: axVal, groupLabel: `${tok} : ${dimVal}`, groupIndex: gIdx, color: axisColors[colorIdx++ % axisColors.length] });
        });
      } else {
        cards.push({ id: tok, label: `${tok} : ${dimVal}`, dimText: dimVal, groupIndex: gIdx, color: axisColors[colorIdx++ % axisColors.length] });
      }
    });
    return cards;
  }, [axisSizes, lhsTokens, shape]);

  const rhsCards = useMemo(() => {
    const outDims = result.outputShape?.map(formatDim) ?? [];
    const colorByAxis = new Map(lhsCards.map((c) => [c.id, c.color]));
    return rhsTokens.map((tok, idx) => {
      const clean = tok.replace(/[()]/g, '').trim().split(/\s+/)[0] ?? tok;
      return {
        id: tok,
        rawAxes: tok.replace(/[()]/g, '').trim().split(/\s+/),
        label: `${tok} : ${outDims[idx] ?? '?'}`,
        color: colorByAxis.get(clean) ?? axisColors[idx % axisColors.length],
      };
    });
  }, [lhsCards, result.outputShape, rhsTokens]);

  function applyPreset(p: (typeof presets)[number]) {
    setPattern(p.pattern);
    setShape(p.shape);
    setAxisSizes(p.axisSizes);
    onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'pattern', value: p.pattern });
  }

  const rowH = 38;
  const svgH = Math.max(lhsCards.length, rhsCards.length) * rowH + 46;
  const lhsY = (i: number) => 34 + i * rowH;
  const rhsY = (i: number) => 34 + i * rowH;

  const axisArgsStr = Object.entries(axisSizes)
    .map(([k, v]) => `, ${k}=${v}`)
    .join('');

  return (
    <div className="vw-card vw-einops">
      <div className="vw-code-bar mono">
        <span className="vw-code-fn">rearrange</span>(x,{' '}
        <input
          type="text"
          className="vw-inline-input mono"
          value={pattern}
          onChange={(e) => {
            setPattern(e.target.value);
            onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'pattern', value: e.target.value });
          }}
          aria-label="Einops rearrange pattern"
        />
        <span className="vw-code-arg">{axisArgsStr}</span>)
      </div>

      <div className="vw-viz-box">
        <div className="vw-viz-label">
          <span>INPUT AXES</span>
          <span className="vw-live-dot">● Symbolic Shape: Live</span>
          <span>OUTPUT AXES</span>
        </div>
        <svg viewBox={`0 0 420 ${svgH}`} className="vw-svg" role="img" aria-label="Einops axis permutation wirer">
          {/* Colored glowing bezier ribbons */}
          {lhsCards.map((lc, li) => {
            const targetIdx = rhsCards.findIndex((rc) => rc.rawAxes.includes(lc.id));
            if (targetIdx < 0) return null;
            const y1 = lhsY(li) + 14;
            const y2 = rhsY(targetIdx) + 14;
            return (
              <g key={`wire-${lc.id}-${li}`}>
                <path
                  d={`M 134 ${y1} C 204 ${y1}, 216 ${y2}, 286 ${y2}`}
                  fill="none"
                  stroke={lc.color}
                  strokeWidth="6"
                  strokeOpacity="0.16"
                  strokeLinecap="round"
                />
                <path
                  d={`M 134 ${y1} C 204 ${y1}, 216 ${y2}, 286 ${y2}`}
                  fill="none"
                  stroke={lc.color}
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
                <circle cx="134" cy={y1} r="4" fill={lc.color} />
                <circle cx="286" cy={y2} r="4" fill={lc.color} />
              </g>
            );
          })}

          {/* Left Input Axis Cards */}
          {lhsCards.map((lc, i) => {
            const y = lhsY(i);
            return (
              <g key={`lhs-${i}`}>
                <rect x="8" y={y} width="124" height="28" rx="6" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
                <rect x="8" y={y} width="4" height="28" rx="2" fill={lc.color} />
                <text x="20" y={y + 18} fontSize="11" fill="var(--text)" className="mono">
                  {lc.label}
                </text>
              </g>
            );
          })}

          {/* Right Output Axis Cards */}
          {rhsCards.map((rc, i) => {
            const y = rhsY(i);
            return (
              <g key={`rhs-${i}`}>
                <rect x="288" y={y} width="124" height="28" rx="6" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
                <rect x="288" y={y} width="4" height="28" rx="2" fill={rc.color} />
                <text x="300" y={y + 18} fontSize="11" fill="var(--text)" className="mono">
                  {rc.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="vw-preset-pills">
        {presets.map((p) => (
          <button
            key={p.label}
            type="button"
            className={`vw-chip-btn${pattern === p.pattern ? ' active' : ''}`}
            onClick={() => applyPreset(p)}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className={`vw-status status-${result.status}`}>
        <span>
          {result.status === 'mismatch'
            ? `⚠ ${result.message}`
            : '✓ Valid Permutation · Elements Conserved'}
        </span>
        {result.outputShape && (
          <span className="mono vw-eq">
            {shape.join(' × ')} = {result.outputShape.map(formatDim).join(' × ')}
          </span>
        )}
      </div>
    </div>
  );
}
