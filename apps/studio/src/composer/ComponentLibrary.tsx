import { useMemo, useState } from 'react';
import type { ComponentCatalog, PresetComponent, StagingOp } from '../api.js';

const categoryColor: Record<string, string> = {
  attention: '#8b7cf6',
  feed_forward: '#4db8f0',
  normalization: '#5fd1a5',
  routing: '#f59e56',
  shape: '#a78bfa',
  convolution: '#f59e56',
  custom: '#38d9c0',
};

const presetLabels: Record<string, string> = {
  attention_gqa: 'Attention / GQA',
  swiglu_mlp: 'SwiGLU MLP',
  rmsnorm: 'RMSNorm',
  moe_router: 'MoE Router',
  einops_reshape: 'Einops Reshape',
  conv2d: 'Conv2d',
};

function opSummary(op: StagingOp) {
  switch (op.op) {
    case 'set_init_kwarg': {
      const shortNode = op.node_id.split('/').at(-1) ?? op.node_id;
      return `${shortNode}.${op.key} = ${JSON.stringify(op.value)}`;
    }
    case 'add_node':
      return `+ ${op.node_id} (${op.target})`;
    case 'remove_node':
      return `- ${op.node_id.split('/').at(-1) ?? op.node_id}`;
    case 'connect':
      return `→ ${op.edge.source.node_id.split('/').at(-1)} → ${op.edge.target.node_id.split('/').at(-1)}`;
    case 'disconnect':
      return `✕ edge ${op.edge_id}`;
  }
}

export function ComponentLibrary({
  catalog,
  stagedOps,
  selectedNodeId,
  onStagePreset,
  onRemoveOp,
  onClearOps,
}: {
  catalog?: ComponentCatalog;
  stagedOps: StagingOp[];
  selectedNodeId?: string;
  onStagePreset: (preset: PresetComponent) => void;
  onRemoveOp: (index: number) => void;
  onClearOps: () => void;
}) {
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();

  const presets = useMemo(
    () =>
      (catalog?.presets ?? []).filter(
        (item) =>
          !q ||
          item.id.toLowerCase().includes(q) ||
          (presetLabels[item.id] ?? '').toLowerCase().includes(q) ||
          item.category.toLowerCase().includes(q),
      ),
    [catalog, q],
  );

  const custom = useMemo(
    () =>
      (catalog?.custom ?? []).filter(
        (item) => !q || item.label.toLowerCase().includes(q) || item.id.toLowerCase().includes(q),
      ),
    [catalog, q],
  );

  return (
    <aside className="library-pane" aria-label="Component Library">
      <header className="pane-header">
        <h2>Component Library</h2>
      </header>
      <div className="library-body">
        <div className="library-search">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search components…"
            aria-label="Search components"
          />
        </div>

        <section className="library-section">
          <h3>Preset Blocks</h3>
          <div className="component-list">
            {presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="component-card"
                draggable
                onDragStart={(e) => {
                  e.dataTransfer.setData('application/tensorloom-preset', JSON.stringify(preset));
                  e.dataTransfer.effectAllowed = 'copy';
                }}
                title={`${preset.description} (Drag onto canvas or click to stage)`}
                onClick={() => onStagePreset(preset)}
              >
                <span className="drag-dots" aria-hidden="true">⋮⋮</span>
                <span
                  className="cat-dot"
                  style={{ background: categoryColor[preset.category] ?? '#79e3c5' }}
                  aria-hidden="true"
                />
                <span className="component-name">{presetLabels[preset.id] ?? preset.id}</span>
                <span className="component-action">{selectedNodeId ? 'Stage' : '+ Add'}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="library-section">
          <h3>Custom Blocks</h3>
          {custom.length ? (
            <div className="component-list">
              {custom.map((item) => {
                const asPreset: PresetComponent = {
                  id: item.target,
                  category: 'custom',
                  description: item.description,
                  widgetId: item.widgetId,
                  defaultParams: item.defaultParams as PresetComponent['defaultParams'],
                };
                return (
                <button
                  key={item.id}
                  type="button"
                  className="component-card"
                  draggable
                  onDragStart={(e) => {
                    e.dataTransfer.setData('application/tensorloom-preset', JSON.stringify(asPreset));
                    e.dataTransfer.effectAllowed = 'copy';
                  }}
                  title={`${item.description} (Drag onto canvas or click to stage)`}
                  onClick={() => onStagePreset(asPreset)}
                >
                  <span className="drag-dots" aria-hidden="true">⋮⋮</span>
                  <span className="cat-dot" style={{ background: categoryColor.custom }} aria-hidden="true" />
                  <span className="component-name">{item.label}</span>
                </button>
                );
              })}
            </div>
          ) : (
            <p className="library-empty">No custom nn.Module blocks in this view.</p>
          )}
        </section>

        <section className="library-section staging-section">
          <div className="staging-header">
            <h3>
              Staged Queue <span className="queue-count">{stagedOps.length}</span>
            </h3>
            {stagedOps.length > 0 && (
              <button type="button" className="text-btn" onClick={onClearOps}>
                Clear
              </button>
            )}
          </div>
          {stagedOps.length ? (
            <ul className="staging-list">
              {stagedOps.map((op, index) => (
                <li key={`${op.op}-${index}`}>
                  <code title={opSummary(op)}>{opSummary(op)}</code>
                  <button
                    type="button"
                    className="icon-x"
                    aria-label="Remove staged edit"
                    onClick={() => onRemoveOp(index)}
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="library-empty">Select a node on the canvas to stage parameter edits, or click a block above.</p>
          )}
        </section>
      </div>
    </aside>
  );
}
