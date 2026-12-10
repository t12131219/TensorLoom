import { useState } from 'react';
import type { WidgetRenderProps } from './registry.js';

export interface DeclarativeWidgetSchema {
  title: string;
  description?: string;
  fields: Array<{
    key: string;
    label: string;
    type: 'number' | 'boolean' | 'enum' | 'string';
    min?: number;
    max?: number;
    step?: number;
    options?: string[];
  }>;
}

export function DeclarativeWidget({
  nodeId,
  params,
  schema,
  readOnly,
  onStageOp,
}: WidgetRenderProps & { schema: DeclarativeWidgetSchema }) {
  const [values, setValues] = useState<Record<string, unknown>>({ ...params });

  function update(key: string, value: unknown) {
    setValues((prev) => ({ ...prev, [key]: value }));
    if (!readOnly) onStageOp({ op: 'set_init_kwarg', node_id: nodeId, key, value });
  }

  return (
    <div className="vw-card">
      {schema.description && <p className="vw-muted-stat" style={{ margin: 0 }}>{schema.description}</p>}
      <div className="vw-grid-2">
        {schema.fields.map((field) => {
          const val = values[field.key];
          if (field.type === 'boolean') {
            const on = Boolean(val);
            return (
              <button key={field.key} type="button" className={`vw-switch${on ? ' on' : ''}`} onClick={() => update(field.key, !on)}>
                <i />
                <span>{field.label}: {on ? 'On' : 'Off'}</span>
              </button>
            );
          }
          if (field.type === 'enum' && field.options?.length) {
            return (
              <label key={field.key} className="vw-slider-card">
                <div className="vw-slider-head"><span>{field.label}</span></div>
                <select className="vw-mini-select" value={String(val ?? field.options[0])} onChange={(e) => update(field.key, e.target.value)}>
                  {field.options.map((opt) => (
                    <option key={opt} value={opt}>{opt}</option>
                  ))}
                </select>
              </label>
            );
          }
          if (field.type === 'number') {
            const num = Number(val ?? field.min ?? 1);
            return (
              <label key={field.key} className="vw-slider-card">
                <div className="vw-slider-head">
                  <span>{field.label}</span>
                  <code className="mono">{num}</code>
                </div>
                <input
                  type="range"
                  min={field.min ?? 1}
                  max={field.max ?? Math.max(256, num * 2)}
                  step={field.step ?? 1}
                  value={num}
                  onChange={(e) => update(field.key, Number(e.target.value))}
                />
              </label>
            );
          }
          return (
            <label key={field.key} className="vw-slider-card">
              <div className="vw-slider-head"><span>{field.label}</span></div>
              <input type="text" className="vw-inline-input mono" value={String(val ?? '')} onChange={(e) => update(field.key, e.target.value)} />
            </label>
          );
        })}
      </div>
    </div>
  );
}
