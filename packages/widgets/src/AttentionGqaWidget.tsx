import { useMemo, useState } from 'react';
import { attentionGqaRule } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

type MaskKind = 'causal' | 'sliding' | 'prefix' | 'full';

export function AttentionGqaWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const defaultEmbed = Number(params.embed_dim ?? inputShape.at(-1) ?? 256) || 256;
  const defaultHeads = Number(params.num_heads ?? 16) || 16;
  const defaultKv = Number(params.num_kv_heads ?? Math.max(1, Math.min(defaultHeads, 4))) || 4;

  const [numHeads, setNumHeads] = useState(defaultHeads);
  const [numKvHeads, setNumKvHeads] = useState(defaultKv);
  const [headDim, setHeadDim] = useState(Number(params.head_dim ?? Math.max(16, Math.floor(defaultEmbed / defaultHeads))) || 64);
  const [maskKind, setMaskKind] = useState<MaskKind>('sliding');
  const [windowSize, setWindowSize] = useState(Number(params.window_size ?? 4096) || 4096);
  const [useRope, setUseRope] = useState(true);

  const embedDim = numHeads * headDim;
  const shape = inputShape.length >= 2 ? [...inputShape.slice(0, -1), embedDim] : [2, 16, embedDim];
  const rule = useMemo(
    () => attentionGqaRule(shape, { embed_dim: embedDim, num_heads: numHeads, num_kv_heads: numKvHeads }),
    [embedDim, numHeads, numKvHeads, shape],
  );

  const mode = numKvHeads === numHeads ? 'MHA' : numKvHeads === 1 ? 'MQA' : 'GQA';
  const kvSavings = Math.round((1 - numKvHeads / Math.max(1, numHeads)) * 100);
  const kvKbPerToken = ((2 * numKvHeads * headDim * 2) / 1024).toFixed(2);
  const displayQ = Math.min(numHeads, 16);
  const displayKv = Math.min(numKvHeads, 4);
  const gridN = 8;
  const visWindow = Math.max(2, Math.min(6, Math.round(Math.log2(Math.max(2, windowSize / 64)))));

  function setMode(nextMode: 'MHA' | 'GQA' | 'MQA') {
    const nextKv = nextMode === 'MHA' ? numHeads : nextMode === 'MQA' ? 1 : Math.max(1, Math.floor(numHeads / 4) || 2);
    setNumKvHeads(nextKv);
    onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'num_kv_heads', value: nextKv });
  }

  function applyHeads(q: number, kv: number) {
    setNumHeads(q);
    setNumKvHeads(kv);
    onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'num_heads', value: q });
    onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'num_kv_heads', value: kv });
  }

  return (
    <div className="vw-card vw-attn">
      <div className="vw-header">
        <div className="vw-segmented" role="group" aria-label="Attention mode">
          {(['MHA', 'GQA', 'MQA'] as const).map((m) => (
            <button key={m} type="button" className={mode === m ? 'active' : ''} onClick={() => setMode(m)}>
              {m}
            </button>
          ))}
        </div>
        <span className={`vw-pill ${kvSavings > 0 ? 'emerald' : 'muted'}`}>
          KV Cache: {kvSavings > 0 ? `-${kvSavings}%` : '0%'}
        </span>
      </div>

      <div className="vw-two-col">
        {/* Left: Head Grouping */}
        <div className="vw-viz-box">
          <div className="vw-viz-label">
            <span>Head Grouping · Ratio {rule.q_per_kv ?? '?'}:1</span>
          </div>
          <svg viewBox="0 0 220 132" className="vw-svg" role="img" aria-label="Q to KV head grouping">
            <text x="110" y="13" textAnchor="middle" fontSize="9" fill="var(--muted)">Query Heads (Q)</text>
            {Array.from({ length: displayQ }).map((_, qi) => {
              const qx = 14 + (qi * 192) / Math.max(1, displayQ - 1 || 1);
              const kvIdx = Math.min(displayKv - 1, Math.floor((qi * displayKv) / displayQ));
              const kvx = displayKv === 1 ? 110 : 32 + (kvIdx * 156) / Math.max(1, displayKv - 1);
              return (
                <g key={qi}>
                  <path
                    d={`M ${qx} 36 C ${qx} 66, ${kvx} 64, ${kvx} 92`}
                    fill="none"
                    stroke={rule.status === 'mismatch' ? 'var(--crimson)' : '#8b7cf6'}
                    strokeOpacity="0.72"
                    strokeWidth="1.5"
                  />
                  <rect x={qx - 4.5} y={22} width={9} height={13} rx={2.5} fill="#8b7cf6" fillOpacity="0.92" />
                </g>
              );
            })}
            {Array.from({ length: displayKv }).map((_, ki) => {
              const kvx = displayKv === 1 ? 110 : 32 + (ki * 156) / Math.max(1, displayKv - 1);
              return (
                <g key={ki}>
                  <rect x={kvx - 16} y={92} width={32} height={18} rx={9} fill="var(--emerald)" />
                  <text x={kvx} y={104} textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--accent-ink)" className="mono">
                    KV{ki}
                  </text>
                </g>
              );
            })}
            <text x="110" y="125" textAnchor="middle" fontSize="9" fill="var(--muted)">Key-Value Heads (KV)</text>
          </svg>
        </div>

        {/* Right: Attention Mask Matrix */}
        <div className="vw-viz-box">
          <div className="vw-viz-label">
            <span>Attention Mask Matrix</span>
          </div>
          <svg viewBox="0 0 132 112" className="vw-svg vw-mask-center" role="img" aria-label="Attention mask matrix">
            {Array.from({ length: gridN * gridN }).map((_, idx) => {
              const r = Math.floor(idx / gridN);
              const c = idx % gridN;
              const active =
                maskKind === 'full'
                  ? true
                  : maskKind === 'causal'
                    ? c <= r
                    : maskKind === 'prefix'
                      ? c <= r || (r < 3 && c < 3)
                      : c <= r && r - c < visWindow;
              return (
                <rect
                  key={idx}
                  x={14 + c * 13}
                  y={4 + r * 13}
                  width={11.5}
                  height={11.5}
                  rx={2}
                  fill={active ? 'var(--emerald)' : 'var(--bg-surface-2)'}
                  fillOpacity={active ? (r === c ? 0.95 : 0.65) : 0.9}
                  stroke="var(--border)"
                  strokeWidth="0.6"
                />
              );
            })}
          </svg>
          <div className="vw-preset-pills compact">
            {([
              ['causal', 'Causal'],
              ['sliding', 'Sliding'],
              ['prefix', 'Prefix'],
              ['full', 'Full'],
            ] as const).map(([k, lbl]) => (
              <button key={k} type="button" className={`vw-chip-btn${maskKind === k ? ' active' : ''}`} onClick={() => setMaskKind(k)}>
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Bottom 2x2 Parameter Sliders + RoPE Toggle */}
      <div className="vw-grid-2">
        <label className="vw-slider-card">
          <div className="vw-slider-head">
            <span>num_q_heads</span>
            <code className="mono">{numHeads}</code>
          </div>
          <input type="range" min={1} max={32} step={1} value={numHeads} onChange={(e) => applyHeads(Number(e.target.value), Math.min(numKvHeads, Number(e.target.value)))} />
        </label>
        <label className="vw-slider-card">
          <div className="vw-slider-head">
            <span>num_kv_heads</span>
            <code className="mono">{numKvHeads}</code>
          </div>
          <input type="range" min={1} max={numHeads} step={1} value={numKvHeads} onChange={(e) => applyHeads(numHeads, Number(e.target.value))} />
        </label>
        <label className="vw-slider-card">
          <div className="vw-slider-head">
            <span>head_dim</span>
            <code className="mono">{headDim}</code>
          </div>
          <input
            type="range"
            min={16}
            max={256}
            step={16}
            value={headDim}
            onChange={(e) => {
              const v = Number(e.target.value);
              setHeadDim(v);
              onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'head_dim', value: v });
            }}
          />
        </label>
        <label className="vw-slider-card">
          <div className="vw-slider-head">
            <span>window_size</span>
            <code className="mono">{windowSize}</code>
          </div>
          <input
            type="range"
            min={128}
            max={8192}
            step={128}
            value={windowSize}
            onChange={(e) => {
              const v = Number(e.target.value);
              setWindowSize(v);
              onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'window_size', value: v });
            }}
          />
        </label>
      </div>

      <div className="vw-toggle-row">
        <button type="button" className={`vw-switch${useRope ? ' on' : ''}`} onClick={() => setUseRope(!useRope)}>
          <i />
          <span>RoPE: {useRope ? 'On' : 'Off'}</span>
        </button>
        <span className="mono vw-muted-stat">KV Cache / Token: {kvKbPerToken} KB</span>
      </div>

      <div className={`vw-status status-${rule.status}`}>
        <span>
          {rule.status === 'mismatch'
            ? `⚠ ${rule.message}`
            : `✓ Output: [B, L, ${embedDim}] · ${mode} (${rule.q_per_kv ?? 1}Q/KV)`}
        </span>
      </div>
    </div>
  );
}
