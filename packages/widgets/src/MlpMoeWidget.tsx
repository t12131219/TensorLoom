import { useMemo, useState } from 'react';
import { mlpMoeRule } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

const routerScores = [0.06, 0.14, 0.78, 0.09, 0.19, 0.64, 0.11, 0.07];

export function MlpMoeWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const inFeat = Number(params.in_features ?? inputShape.at(-1) ?? 256) || 256;
  const [isMoe, setIsMoe] = useState(Number(params.num_experts ?? 8) > 1);
  const [hiddenFeat, setHiddenFeat] = useState(Number(params.hidden_features ?? inFeat * 2) || 512);
  const [numExperts, setNumExperts] = useState(Number(params.num_experts ?? 8) || 8);
  const [topK, setTopK] = useState(Number(params.top_k ?? 2) || 2);
  const [sharedExperts, setSharedExperts] = useState(Number(params.shared_experts ?? 1) || 1);

  const shape = inputShape.length >= 2 ? inputShape : [2, 16, inFeat];
  const rule = useMemo(
    () =>
      mlpMoeRule(shape, {
        in_features: inFeat,
        hidden_features: hiddenFeat,
        moe: isMoe,
        num_experts: isMoe ? numExperts : 1,
        top_k: isMoe ? Math.min(topK, numExperts) : 1,
        shared_experts: isMoe ? sharedExperts : 0,
      }),
    [hiddenFeat, inFeat, isMoe, numExperts, shape, sharedExperts, topK],
  );

  const totalP = rule.totalParameters ?? 0;
  const activeP = rule.activeParametersPerToken ?? totalP;
  const activePct = totalP > 0 ? Math.round((activeP / totalP) * 1000) / 10 : 100;
  const displayExperts = Math.min(numExperts, 8);
  const activeIndices = useMemo(() => {
    return Array.from({ length: displayExperts }, (_, i) => i)
      .sort((a, b) => (routerScores[b % routerScores.length] ?? 0) - (routerScores[a % routerScores.length] ?? 0))
      .slice(0, Math.min(topK, displayExperts));
  }, [displayExperts, topK]);

  const fmt = (n: number) => Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 }).format(n);

  return (
    <div className="vw-card vw-moe">
      <div className="vw-header">
        <div className="vw-segmented">
          <button type="button" className={!isMoe ? 'active' : ''} onClick={() => setIsMoe(false)}>Dense SwiGLU</button>
          <button
            type="button"
            className={isMoe ? 'active' : ''}
            onClick={() => {
              setIsMoe(true);
              onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'num_experts', value: numExperts });
              onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'top_k', value: topK });
            }}
          >
            Sparse MoE
          </button>
        </div>
        {isMoe && <span className="vw-pill amber">Routing: data-dependent</span>}
      </div>

      <div className="vw-viz-box">
        <div className="vw-viz-label">
          <span>{isMoe ? `Top-${topK} Sparse Routing` : 'Dense SwiGLU Gated FFN'}</span>
          <span className="mono">x [B, L, {inFeat}]</span>
        </div>
        <svg viewBox="0 0 420 176" className="vw-svg" role="img" aria-label="MLP and MoE router architecture">
          {/* Input tensor pill */}
          <rect x="6" y="76" width="68" height="24" rx="5" fill="var(--bg-input)" stroke="var(--border-strong)" />
          <text x="40" y="91" textAnchor="middle" fontSize="9" fill="var(--text)" className="mono">x [B,L,{inFeat}]</text>

          {isMoe ? (
            <>
              {/* Shared Expert Top Branch */}
              {sharedExperts > 0 && (
                <g>
                  <path d="M 74 88 C 122 88, 134 22, 214 22" fill="none" stroke="var(--emerald)" strokeWidth="2" />
                  <path d="M 294 22 C 322 22, 326 88, 344 88" fill="none" stroke="var(--emerald)" strokeWidth="2" />
                  <rect x="214" y="10" width="80" height="24" rx="6" fill="var(--accent-soft)" stroke="var(--emerald)" strokeWidth="1.4" />
                  <text x="254" y="25" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--emerald)" className="mono">
                    Shared ×{sharedExperts}
                  </text>
                </g>
              )}

              {/* Router Gate Box with Softmax Bar Chart */}
              <line x1="74" y1="88" x2="98" y2="88" stroke="var(--emerald)" strokeWidth="1.5" />
              <rect x="98" y="54" width="86" height="68" rx="7" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
              <text x="141" y="68" textAnchor="middle" fontSize="8.5" fill="var(--text)" fontWeight="600">Router Gate</text>
              {Array.from({ length: displayExperts }).map((_, i) => {
                const h = Math.round((routerScores[i % routerScores.length] ?? 0.1) * 34);
                const rank = activeIndices.indexOf(i);
                const fill = rank === 0 ? '#38bdf8' : rank >= 1 ? '#a78bfa' : 'var(--border-strong)';
                return (
                  <g key={`bar-${i}`}>
                    <rect x={106 + i * 9} y={108 - h} width="6" height={h} rx="1.5" fill={fill} />
                    <text x={109 + i * 9} y={117} textAnchor="middle" fontSize="6.5" fill="var(--muted)" className="mono">{i}</text>
                  </g>
                );
              })}

              {/* Vertical Expert Stack E0..E7 */}
              {Array.from({ length: displayExperts }).map((_, i) => {
                const y = 42 + i * 16;
                const rank = activeIndices.indexOf(i);
                const isActive = rank >= 0;
                const color = rank === 0 ? '#38bdf8' : '#a78bfa';
                return (
                  <g key={`exp-${i}`}>
                    {isActive && (
                      <>
                        <path d={`M 184 88 C 198 88, 200 ${y + 6.5}, 214 ${y + 6.5}`} fill="none" stroke={color} strokeWidth="1.8" />
                        <path d={`M 294 ${y + 6.5} C 318 ${y + 6.5}, 324 88, 344 88`} fill="none" stroke={color} strokeWidth="1.8" />
                      </>
                    )}
                    <rect
                      x="214"
                      y={y}
                      width="80"
                      height="13"
                      rx="4"
                      fill={isActive ? `${color}26` : 'var(--bg-surface-2)'}
                      stroke={isActive ? color : 'var(--border)'}
                      strokeWidth={isActive ? 1.3 : 0.7}
                    />
                    <text x="254" y={y + 9.5} textAnchor="middle" fontSize="8.5" fontWeight={isActive ? '700' : '400'} fill={isActive ? color : 'var(--muted)'} className="mono">
                      E{i}
                    </text>
                  </g>
                );
              })}

              {/* Weighted Sum Output */}
              <rect x="344" y="68" width="70" height="40" rx="7" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
              <text x="379" y="85" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--text)">Σ Sum</text>
              <text x="379" y="99" textAnchor="middle" fontSize="7.5" fill="var(--muted)" className="mono">Σ wᵢ·Eᵢ(x)</text>
            </>
          ) : (
            <g>
              <path d="M 74 88 L 136 58 M 74 88 L 136 118" stroke="#38bdf8" strokeWidth="1.8" />
              <rect x="136" y="42" width="110" height="32" rx="6" fill="var(--accent-soft)" stroke="var(--emerald)" />
              <text x="191" y="61" textAnchor="middle" fontSize="10" fill="var(--emerald)" className="mono">SiLU(W_gate x)</text>
              <rect x="136" y="102" width="110" height="32" rx="6" fill="var(--bg-surface-2)" stroke="#38bdf8" />
              <text x="191" y="121" textAnchor="middle" fontSize="10" fill="#38bdf8" className="mono">W_up x</text>
              <path d="M 246 58 L 288 88 M 246 118 L 288 88" stroke="var(--emerald)" strokeWidth="1.8" />
              <circle cx="298" cy="88" r="12" fill="var(--bg-input)" stroke="var(--emerald)" strokeWidth="1.5" />
              <text x="298" y="92" textAnchor="middle" fontSize="13" fill="var(--emerald)">⊗</text>
              <line x1="310" y1="88" x2="340" y2="88" stroke="var(--emerald)" strokeWidth="1.8" />
              <rect x="340" y="72" width="72" height="32" rx="6" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
              <text x="376" y="91" textAnchor="middle" fontSize="10" fill="var(--text)" className="mono">W_down</text>
            </g>
          )}
        </svg>
      </div>

      <div className="vw-grid-2">
        <label className="vw-slider-card">
          <div className="vw-slider-head"><span>ffn_dim (SwiGLU)</span><code className="mono">{hiddenFeat}</code></div>
          <input type="range" min={128} max={4096} step={128} value={hiddenFeat} onChange={(e) => { const v = Number(e.target.value); setHiddenFeat(v); onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'hidden_features', value: v }); }} />
        </label>
        {isMoe && (
          <>
            <label className="vw-slider-card">
              <div className="vw-slider-head"><span>num_experts</span><code className="mono">{numExperts}</code></div>
              <input type="range" min={2} max={16} value={numExperts} onChange={(e) => { const v = Number(e.target.value); setNumExperts(v); if (topK > v) setTopK(v); onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'num_experts', value: v }); }} />
            </label>
            <label className="vw-slider-card">
              <div className="vw-slider-head"><span>top_k</span><code className="mono">{topK}</code></div>
              <input type="range" min={1} max={numExperts} value={topK} onChange={(e) => { const v = Number(e.target.value); setTopK(v); onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'top_k', value: v }); }} />
            </label>
            <label className="vw-slider-card">
              <div className="vw-slider-head"><span>shared_experts</span><code className="mono">{sharedExperts}</code></div>
              <input type="range" min={0} max={2} value={sharedExperts} onChange={(e) => setSharedExperts(Number(e.target.value))} />
            </label>
          </>
        )}
      </div>

      <div className="vw-budget">
        <div className="vw-budget-labels mono">
          <span style={{ color: '#38bdf8' }}>Active / Token: {fmt(activeP)} ({activePct}%)</span>
          <span>Total Params: {fmt(totalP)}</span>
        </div>
        <div className="vw-budget-bar">
          <div className="vw-budget-fill" style={{ width: `${Math.min(100, activePct)}%` }} />
        </div>
      </div>
    </div>
  );
}
