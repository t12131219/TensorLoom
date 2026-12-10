import { useMemo, useState } from 'react';
import { normActRule } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

type NormKind = 'LayerNorm' | 'RMSNorm' | 'BatchNorm' | 'GroupNorm';
type ActKind = 'GELU' | 'SiLU' | 'ReLU' | 'SwiGLU' | 'Mish';

function evalAct(kind: ActKind, x: number, beta: number): [number, number] {
  if (kind === 'ReLU') return [Math.max(0, x), x > 0 ? 1 : 0];
  if (kind === 'SiLU' || kind === 'SwiGLU') {
    const bx = beta * x;
    const s = 1 / (1 + Math.exp(-bx));
    return [x * s, s * (1 + bx * (1 - s))];
  }
  if (kind === 'Mish') {
    const sp = Math.log(1 + Math.exp(x));
    const t = Math.tanh(sp);
    const sig = 1 / (1 + Math.exp(-x));
    return [x * t, t + x * (1 - t * t) * sig];
  }
  const k = Math.sqrt(2 / Math.PI);
  const inner = k * (x + 0.044715 * x * x * x);
  const t = Math.tanh(inner);
  const y = 0.5 * x * (1 + t);
  const dt = (1 - t * t) * k * (1 + 3 * 0.044715 * x * x);
  return [y, 0.5 * (1 + t) + 0.5 * x * dt];
}

export function NormActWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const [normKind, setNormKind] = useState<NormKind>('RMSNorm');
  const [actKind, setActKind] = useState<ActKind>('SiLU');
  const [eps, setEps] = useState(Number(params.eps ?? 1e-6) || 1e-6);
  const [affine, setAffine] = useState(true);
  const [bias, setBias] = useState(false);
  const [beta, setBeta] = useState(1.0);

  const shape = inputShape.length >= 2 ? inputShape : [2, 16, 256];
  const rule = useMemo(
    () => normActRule(shape, { kind: normKind, normalized_shape: shape.at(-1), num_features: shape.at(1), num_groups: 4 }),
    [normKind, shape],
  );

  const curvePaths = useMemo(() => {
    const ptsF: string[] = [];
    const ptsD: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const x = -4 + (i / 60) * 8;
      const [y, dy] = evalAct(actKind, x, beta);
      const px = 28 + (i / 60) * 326;
      const pyF = Math.max(10, Math.min(104, 78 - y * 15));
      const pyD = Math.max(10, Math.min(104, 78 - dy * 18));
      ptsF.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${pyF.toFixed(1)}`);
      ptsD.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${pyD.toFixed(1)}`);
    }
    return { f: ptsF.join(' '), df: ptsD.join(' ') };
  }, [actKind, beta]);

  return (
    <div className="vw-card vw-norm">
      <div className="vw-segmented full">
        {(['LayerNorm', 'RMSNorm', 'BatchNorm', 'GroupNorm'] as const).map((n) => (
          <button key={n} type="button" className={normKind === n ? 'active' : ''} onClick={() => setNormKind(n)}>
            {n}
          </button>
        ))}
      </div>

      <div className="vw-two-col">
        {/* Left: Gridded Isometric 3D Tensor Cube */}
        <div className="vw-viz-box">
          <div className="vw-viz-label">
            <span>Normalization Slice</span>
            <span className="mono">axes [{(rule.normalizedAxes ?? [-1]).join(',')}]</span>
          </div>
          <svg viewBox="0 0 220 144" className="vw-svg" role="img" aria-label="3D tensor normalization slice">
            {/* Back/Top/Left/Right faces */}
            <polygon points="105,16 175,46 105,76 35,46" fill="var(--bg-surface-2)" stroke="var(--border-strong)" strokeWidth="1" />
            <polygon points="35,46 105,76 105,126 35,96" fill="var(--bg-input)" stroke="var(--border-strong)" strokeWidth="1" />
            <polygon points="105,76 175,46 175,96 105,126" fill="var(--bg-surface-2)" stroke="var(--border-strong)" strokeWidth="1" />

            {/* Subtle 3D Grid Lines */}
            {[1, 2, 3].map((k) => {
              const t = k / 4;
              return (
                <g key={k} stroke="var(--border)" strokeWidth="0.6" strokeOpacity="0.8">
                  <line x1={35 + 70 * t} y1={46 + 30 * t} x2={35 + 70 * t} y2={96 + 30 * t} />
                  <line x1={105 + 70 * t} y1={76 - 30 * t} x2={105 + 70 * t} y2={126 - 30 * t} />
                  <line x1={35} y1={46 + 50 * t} x2={105} y2={76 + 50 * t} />
                  <line x1={105} y1={76 + 50 * t} x2={175} y2={46 + 50 * t} />
                </g>
              );
            })}

            {/* Highlighted Target Slice */}
            {normKind === 'BatchNorm' ? (
              <polygon points="122,23 140,31 140,111 122,118 122,68 105,76 105,26" fill="var(--emerald)" fillOpacity="0.45" stroke="var(--emerald)" strokeWidth="1.5" />
            ) : normKind === 'GroupNorm' ? (
              <polygon points="105,76 140,61 140,98 105,113" fill="#8b7cf6" fillOpacity="0.52" stroke="#a78bfa" strokeWidth="1.5" />
            ) : (
              <polygon points="105,90 175,60 175,74 105,104" fill="var(--emerald)" fillOpacity="0.52" stroke="var(--emerald)" strokeWidth="1.6" />
            )}

            {/* Axis Labels */}
            <text x="16" y="74" fontSize="8.5" fill="var(--muted)" className="mono">N</text>
            <text x="58" y="122" fontSize="8.5" fill="var(--muted)" className="mono">L (Seq)</text>
            <text x="150" y="122" fontSize="8.5" fill="var(--muted)" className="mono">D (Ch)</text>
          </svg>
        </div>

        {/* Right: Norm Config Card */}
        <div className="vw-viz-box vw-norm-controls">
          <label className="vw-slider-card">
            <div className="vw-slider-head"><span>eps</span><code className="mono">{eps.toExponential(0)}</code></div>
            <select
              className="vw-mini-select"
              value={String(eps)}
              onChange={(e) => {
                const v = Number(e.target.value);
                setEps(v);
                onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key: 'eps', value: v });
              }}
            >
              <option value="1e-5">1e-5</option>
              <option value="1e-6">1e-6</option>
              <option value="1e-8">1e-8</option>
            </select>
          </label>

          <button type="button" className={`vw-switch${affine ? ' on' : ''}`} onClick={() => setAffine(!affine)}>
            <i /><span>affine_weight: {affine ? 'On' : 'Off'}</span>
          </button>
          <button type="button" className={`vw-switch${bias ? ' on' : ''}`} onClick={() => setBias(!bias)}>
            <i /><span>bias: {bias ? 'On' : 'Off'}</span>
          </button>
          <div className="vw-muted-stat mono">
            Mean Centering: {normKind === 'RMSNorm' ? 'Off (RMS)' : 'On'}
          </div>
        </div>
      </div>

      {/* Activation Function & Derivative */}
      <div className="vw-segmented full">
        {(['GELU', 'SiLU', 'ReLU', 'SwiGLU', 'Mish'] as const).map((a) => (
          <button key={a} type="button" className={actKind === a ? 'active' : ''} onClick={() => setActKind(a)}>
            {a}
          </button>
        ))}
      </div>

      <div className="vw-viz-box">
        <svg viewBox="0 0 368 118" className="vw-svg" role="img" aria-label="Activation function and derivative">
          {/* Coordinate Grid */}
          {[22, 50, 78, 104].map((y) => (
            <line key={y} x1="28" y1={y} x2="354" y2={y} stroke="var(--border)" strokeWidth="0.7" />
          ))}
          {[28, 109.5, 191, 272.5, 354].map((x) => (
            <line key={x} x1={x} y1="10" x2={x} y2="104" stroke="var(--border)" strokeWidth="0.7" />
          ))}
          <line x1="28" y1="78" x2="354" y2="78" stroke="var(--border-strong)" strokeWidth="1" />
          <line x1="191" y1="10" x2="191" y2="104" stroke="var(--border-strong)" strokeWidth="1" />

          <path d={curvePaths.df} fill="none" stroke="#8b7cf6" strokeWidth="1.6" strokeDasharray="4 3" />
          <path d={curvePaths.f} fill="none" stroke="var(--emerald)" strokeWidth="2.3" />

          <text x="36" y="22" fontSize="9" fill="var(--emerald)" className="mono">— f(x)</text>
          <text x="82" y="22" fontSize="9" fill="#a78bfa" className="mono">-- f'(x)</text>
          <text x="28" y="114" fontSize="8" fill="var(--muted)" className="mono">-4</text>
          <text x="191" y="114" textAnchor="middle" fontSize="8" fill="var(--muted)" className="mono">0</text>
          <text x="354" y="114" textAnchor="end" fontSize="8" fill="var(--muted)" className="mono">4</text>
        </svg>
        <label className="vw-slider-card" style={{ marginTop: 6 }}>
          <div className="vw-slider-head"><span>beta</span><code className="mono">{beta.toFixed(1)}</code></div>
          <input type="range" min={0.1} max={5.0} step={0.1} value={beta} onChange={(e) => setBeta(Number(e.target.value))} />
        </label>
      </div>
    </div>
  );
}
