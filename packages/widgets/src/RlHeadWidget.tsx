import { useMemo, useState } from 'react';
import { rlHeadRule } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

type PolicyMode = 'Continuous Gaussian' | 'Discrete' | 'Tanh-SAC';

export function RlHeadWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const inDim = Number(params.in_features ?? inputShape.at(-1) ?? 256) || 256;
  const [policyMode, setPolicyMode] = useState<PolicyMode>('Continuous Gaussian');
  const [actionDim, setActionDim] = useState(Number(params.action_dim ?? params.out_features ?? 12) || 12);
  const [logStd, setLogStd] = useState(Number(params.log_std ?? -0.5));
  const [actorGain, setActorGain] = useState(0.01);
  const [criticGain, setCriticGain] = useState(1.0);
  const [twinQ, setTwinQ] = useState(false);

  const shape = inputShape.length >= 2 ? inputShape : [16, inDim];
  const rule = useMemo(
    () => rlHeadRule(shape, { in_features: inDim, action_dim: actionDim, log_std: logStd }),
    [actionDim, inDim, logStd, shape],
  );

  const std = Math.exp(logStd);
  const curve = useMemo(() => {
    const pts: string[] = [];
    const band: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const x = -2.2 + (i / 60) * 4.4;
      const pdf = Math.exp(-0.5 * (x / std) ** 2) / (std * Math.sqrt(2 * Math.PI));
      const px = 16 + (i / 60) * 204;
      const py = Math.max(14, 102 - Math.min(pdf, 1.4) * 58);
      pts.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`);
      if (Math.abs(x) <= std) band.push(`${px.toFixed(1)},${py.toFixed(1)}`);
    }
    const bandPoly = band.length
      ? `${band[0].split(',')[0]},102 ${band.join(' ')} ${band[band.length - 1].split(',')[0]},102`
      : '';
    return { path: pts.join(' '), bandPoly };
  }, [std]);

  return (
    <div className="vw-card vw-rl">
      <div className="vw-segmented full">
        {(['Continuous Gaussian', 'Discrete', 'Tanh-SAC'] as const).map((m) => (
          <button key={m} type="button" className={policyMode === m ? 'active' : ''} onClick={() => setPolicyMode(m)}>
            {m}
          </button>
        ))}
      </div>

      <div className="vw-two-col">
        {/* Left: Dual-Head Topology */}
        <div className="vw-viz-box">
          <div className="vw-viz-label"><span>Dual-Head Topology</span></div>
          <svg viewBox="0 0 236 124" className="vw-svg" role="img" aria-label="Actor-Critic dual head topology">
            <rect x="6" y="48" width="66" height="26" rx="13" fill="var(--bg-surface-2)" stroke="var(--border-strong)" />
            <text x="39" y="64" textAnchor="middle" fontSize="9.5" fill="var(--text)" className="mono">[B, {inDim}]</text>
            <text x="39" y="86" textAnchor="middle" fontSize="7.5" fill="var(--muted)">Shared Trunk</text>

            {/* Fork paths */}
            <path d="M 72 61 C 96 61, 96 32, 114 32" fill="none" stroke="#a78bfa" strokeWidth="1.6" />
            <path d="M 72 61 C 96 61, 96 94, 114 94" fill="none" stroke="var(--emerald)" strokeWidth="1.6" />

            {/* Actor Policy Head */}
            <rect x="114" y="10" width="116" height="48" rx="7" fill="var(--bg-surface-2)" stroke="#a78bfa" strokeWidth="1.2" />
            <rect x="114" y="10" width="4" height="48" rx="2" fill="#a78bfa" />
            <text x="125" y="25" fontSize="9.5" fontWeight="700" fill="var(--text)">Actor Policy Head</text>
            <text x="125" y="39" fontSize="8.5" fill="#a78bfa" className="mono">mu [B, {actionDim}]</text>
            <text x="125" y="51" fontSize="8.5" fill="var(--muted)" className="mono">log_std [B, {actionDim}]</text>

            {/* Critic Value Head */}
            <rect x="114" y="72" width="116" height="40" rx="7" fill="var(--bg-surface-2)" stroke="var(--emerald)" strokeWidth="1.2" />
            <rect x="114" y="72" width="4" height="40" rx="2" fill="var(--emerald)" />
            <text x="125" y="88" fontSize="9.5" fontWeight="700" fill="var(--text)">
              {twinQ ? 'Twin Q Critics' : 'Critic Value Head'}
            </text>
            <text x="125" y="102" fontSize="8.5" fill="var(--emerald)" className="mono">
              {twinQ ? 'Q1, Q2 [B, 1]' : 'V(s) [B, 1]'}
            </text>
          </svg>
        </div>

        {/* Right: Action Distribution Preview */}
        <div className="vw-viz-box">
          <div className="vw-viz-label">
            <span>Action Distribution</span>
            <span className="mono">H(π) = {rule.entropy?.toFixed(2) ?? '—'}</span>
          </div>
          <svg viewBox="0 0 236 124" className="vw-svg" role="img" aria-label="Gaussian policy density preview">
            {[26, 52, 78, 102].map((y) => (
              <line key={y} x1="16" y1={y} x2="220" y2={y} stroke="var(--border)" strokeWidth="0.6" />
            ))}
            <line x1="71.6" y1="14" x2="71.6" y2="102" stroke="var(--amber)" strokeDasharray="3 2.5" strokeWidth="1.1" />
            <line x1="164.4" y1="14" x2="164.4" y2="102" stroke="var(--amber)" strokeDasharray="3 2.5" strokeWidth="1.1" />
            {curve.bandPoly && <polygon points={curve.bandPoly} fill="#8b7cf6" fillOpacity="0.28" />}
            <path d={curve.path} fill="none" stroke="#a78bfa" strokeWidth="2.3" />
            <text x="118" y="84" textAnchor="middle" fontSize="9" fill="#c4b5fd" fontWeight="700" className="mono">±1σ</text>
            <text x="71.6" y="114" textAnchor="middle" fontSize="8" fill="var(--amber)" className="mono">-1.0</text>
            <text x="164.4" y="114" textAnchor="middle" fontSize="8" fill="var(--amber)" className="mono">+1.0</text>
          </svg>
        </div>
      </div>

      {/* Hyperparameters Strip */}
      <div className="vw-grid-2">
        <label className="vw-slider-card">
          <div className="vw-slider-head"><span>action_dim</span><code className="mono">{actionDim}</code></div>
          <input
            type="range"
            min={1}
            max={24}
            value={actionDim}
            onChange={(e) => {
              const v = Number(e.target.value);
              setActionDim(v);
              onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'out_features', value: v });
            }}
          />
        </label>
        <label className="vw-slider-card">
          <div className="vw-slider-head"><span>log_std (σ={std.toFixed(2)})</span><code className="mono">{logStd.toFixed(2)}</code></div>
          <input type="range" min={-2.0} max={0.5} step={0.05} value={logStd} onChange={(e) => setLogStd(Number(e.target.value))} />
        </label>
      </div>

      <div className="vw-toggle-row">
        <span className="mono vw-muted-stat">actor_gain: {actorGain} · critic_gain: {criticGain.toFixed(1)}</span>
        <button type="button" className={`vw-switch${twinQ ? ' on' : ''}`} onClick={() => setTwinQ(!twinQ)}>
          <i /><span>Twin Q: {twinQ ? 'On' : 'Off'}</span>
        </button>
      </div>
    </div>
  );
}
