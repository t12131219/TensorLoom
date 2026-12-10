import { useMemo, useState } from 'react';
import { conv2dRule, evalDim, formatDim } from '@tensorloom/shape';
import type { WidgetRenderProps } from './registry.js';

export function ConvReceptiveWidget({ nodeId, inputShape, params, onStageOp }: WidgetRenderProps) {
  const [inCh, setInCh] = useState(Number(params.in_channels ?? inputShape.at(-3) ?? 3) || 3);
  const [outCh, setOutCh] = useState(Number(params.out_channels ?? 16) || 16);
  const [kernel, setKernel] = useState(Number(Array.isArray(params.kernel_size) ? params.kernel_size[0] : params.kernel_size ?? 3) || 3);
  const [stride, setStride] = useState(Number(Array.isArray(params.stride) ? params.stride[0] : params.stride ?? 1) || 1);
  const [padding, setPadding] = useState(Number(Array.isArray(params.padding) ? params.padding[0] : params.padding ?? 1) || 0);
  const [dilation, setDilation] = useState(Number(Array.isArray(params.dilation) ? params.dilation[0] : params.dilation ?? 1) || 1);
  const [depthwise, setDepthwise] = useState(false);

  const groups = depthwise ? Math.max(1, inCh) : 1;
  const shape = inputShape.length === 4 ? inputShape : [2, inCh, 16, 16];
  const rule = useMemo(
    () =>
      conv2dRule(shape, {
        in_channels: inCh,
        out_channels: depthwise ? inCh : outCh,
        kernel_size: kernel,
        stride,
        padding,
        dilation,
        groups,
      }),
    [depthwise, dilation, groups, inCh, kernel, outCh, padding, shape, stride],
  );

  const gridSize = 9;
  const effK = 1 + (kernel - 1) * dilation;
  const startOffset = Math.max(0, Math.floor((gridSize - effK) / 2));
  const outGrid = Math.max(2, Math.min(6, Math.floor((gridSize + 2 * padding - effK) / stride) + 1));

  function update(key: string, value: number, setter: (v: number) => void, min = 0, max = 512) {
    const clamped = Math.max(min, Math.min(max, value));
    setter(clamped);
    onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key, value: clamped });
  }

  const flopsNum = rule.forwardFlops ? evalDim(rule.forwardFlops) : undefined;
  const fmt = (n?: number) => (n !== undefined ? Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format(n) : '—');

  return (
    <div className="vw-card vw-conv">
      <div className="vw-header">
        <span className="vw-muted-stat mono">RF: {rule.receptiveField ? `${rule.receptiveField[0]}×${rule.receptiveField[1]}` : '—'}</span>
        <div className="vw-segmented">
          <button type="button" className={!depthwise ? 'active' : ''} onClick={() => setDepthwise(false)}>Standard</button>
          <button type="button" className={depthwise ? 'active' : ''} onClick={() => setDepthwise(true)}>Depthwise</button>
        </div>
      </div>

      <div className="vw-viz-box">
        <div className="vw-viz-label">
          <span>Input Grid + Padding ({gridSize}×{gridSize})</span>
          <span>Output Feature Map ({outGrid}×{outGrid})</span>
        </div>
        <svg viewBox="0 0 380 156" className="vw-svg" role="img" aria-label="Conv2d receptive field geometry">
          {/* Dashed Padding Frame */}
          {padding > 0 && (
            <rect x="14" y="14" width="122" height="122" rx="6" fill="var(--accent-soft)" fillOpacity="0.25" stroke="var(--emerald)" strokeDasharray="4 3" strokeWidth="1.2" />
          )}
          <text x="20" y="25" fontSize="8.5" fill="var(--emerald)" className="mono">padding={padding}</text>

          {/* 9x9 Input Grid */}
          {Array.from({ length: gridSize * gridSize }).map((_, idx) => {
            const r = Math.floor(idx / gridSize);
            const c = idx % gridSize;
            const relR = r - startOffset;
            const relC = c - startOffset;
            const isSample =
              relR >= 0 && relC >= 0 && relR < effK && relC < effK && relR % dilation === 0 && relC % dilation === 0;
            const x = 22 + c * 11.8;
            const y = 30 + r * 11.2;
            return (
              <rect
                key={idx}
                x={x}
                y={y}
                width={10}
                height={9.5}
                rx={2}
                fill={isSample ? '#f59e0b' : 'var(--bg-surface-2)'}
                fillOpacity={isSample ? 0.92 : 0.9}
                stroke={isSample ? '#fbbf24' : 'var(--border)'}
                strokeWidth={isSample ? 1.2 : 0.6}
              />
            );
          })}

          {/* Stride Arrow */}
          <line x1="36" y1="145" x2="108" y2="145" stroke="#f59e0b" strokeWidth="1.3" />
          <polygon points="108,142 114,145 108,148" fill="#f59e0b" />
          <text x="72" y="154" textAnchor="middle" fontSize="8.5" fill="#f59e0b" className="mono">stride = {stride}</text>

          {/* Projection Cone */}
          <path
            d={`M ${22 + (startOffset + effK) * 11.8} ${30 + startOffset * 11.2} L 266 56 L 266 76 L ${22 + (startOffset + effK) * 11.8} ${30 + (startOffset + effK) * 11.2} Z`}
            fill="#f59e0b"
            fillOpacity="0.16"
            stroke="#f59e0b"
            strokeDasharray="3 2.5"
            strokeOpacity="0.55"
            strokeWidth="1"
          />

          {/* Output Feature Map */}
          {Array.from({ length: outGrid * outGrid }).map((_, idx) => {
            const r = Math.floor(idx / outGrid);
            const c = idx % outGrid;
            const isTarget = r === 1 && c === 0;
            const cell = Math.min(20, Math.floor(88 / outGrid));
            return (
              <rect
                key={idx}
                x={266 + c * (cell + 2)}
                y={34 + r * (cell + 2)}
                width={cell}
                height={cell}
                rx={3}
                fill={isTarget ? 'var(--emerald)' : 'var(--bg-surface-2)'}
                stroke={isTarget ? 'var(--emerald)' : 'var(--border-strong)'}
                strokeWidth="1"
              />
            );
          })}
        </svg>
      </div>

      {/* 2-Column Stepper + Slider Cards */}
      <div className="vw-grid-2">
        {[
          { key: 'kernel_size', label: 'kernel_size', val: kernel, display: `${kernel} × ${kernel}`, min: 1, max: 7, step: 2, set: setKernel },
          { key: 'stride', label: 'stride', val: stride, display: String(stride), min: 1, max: 4, step: 1, set: setStride },
          { key: 'padding', label: 'padding', val: padding, display: String(padding), min: 0, max: 4, step: 1, set: setPadding },
          { key: 'dilation', label: 'dilation', val: dilation, display: String(dilation), min: 1, max: 3, step: 1, set: setDilation },
          { key: 'in_channels', label: 'in_channels', val: inCh, display: String(inCh), min: 1, max: 256, step: 1, set: setInCh },
          { key: 'out_channels', label: 'out_channels', val: outCh, display: String(outCh), min: 4, max: 256, step: 4, set: setOutCh },
        ].map((item) => (
          <div key={item.key} className="vw-slider-card">
            <div className="vw-slider-head">
              <span>{item.label}</span>
              <div className="vw-stepper">
                <button type="button" onClick={() => update(item.key, item.val - item.step, item.set, item.min, item.max)}>−</button>
                <code className="mono">{item.display}</code>
                <button type="button" onClick={() => update(item.key, item.val + item.step, item.set, item.min, item.max)}>+</button>
              </div>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step={item.step}
              value={item.val}
              onChange={(e) => update(item.key, Number(e.target.value), item.set, item.min, item.max)}
            />
          </div>
        ))}
      </div>

      <div className={`vw-status status-${rule.status}`}>
        <span>
          {rule.status === 'mismatch'
            ? `⚠ ${rule.message}`
            : `✓ Out: [${rule.outputShape?.map(formatDim).join(', ') ?? '?'}]`}
        </span>
        <span className="mono vw-eq">Params: {fmt(rule.parameterCount)} · FLOPs: {fmt(flopsNum)}</span>
      </div>
    </div>
  );
}
