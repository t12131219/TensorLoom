import { useEffect, useState } from 'react';
import type { GraphIR } from '@tensorloom/protocol';
import { DeclarativeWidget, getWidget, listWidgets, matchWidgetForKind, type DeclarativeWidgetSchema } from '@tensorloom/widgets';
import { api, type ProfileResult, type SourceExcerpt, type StagingOp } from '../api.js';
import type { LayoutNode } from '../layout/elkLayout.js';
import { callName, formatMetricValue, metrics, nodeMetric, tensorShape, type Metric } from './model.js';
import type { StudioMode } from '../store.js';

const metricCoverageKey: Partial<Record<Metric, keyof GraphIR['metrics_coverage']>> = {
  parameter_count: 'parameter_count',
  forward_flops: 'forward_flops',
  activation_bytes: 'activation_bytes',
};
const formatCount = (value: number) => Intl.NumberFormat('en').format(value);

function SourceViewer({ sessionId, anchor }: {
  sessionId?: string;
  anchor?: GraphIR['call_occurrences'][number]['source_anchor'];
}) {
  const key = sessionId && anchor ? `${sessionId}:${anchor.file}:${anchor.start_line}-${anchor.end_line}` : '';
  const [state, setState] = useState<{ key: string; excerpt?: SourceExcerpt; error?: string }>();
  useEffect(() => {
    if (!sessionId || !anchor) return;
    const controller = new AbortController();
    const query = new URLSearchParams({
      path: anchor.file,
      start: String(anchor.start_line),
      end: String(anchor.end_line),
    });
    api<SourceExcerpt>(`/sessions/${encodeURIComponent(sessionId)}/source?${query}`, { signal: controller.signal })
      .then((excerpt) => {
        if (!controller.signal.aborted) setState({ key, excerpt });
      })
      .catch((error) => {
        if (!controller.signal.aborted) setState({ key, error: error.message });
      });
    return () => controller.abort();
  }, [anchor, key, sessionId]);

  if (!anchor) return <p className="muted">No source anchor recorded.</p>;
  const excerpt = state?.key === key ? state.excerpt : undefined;
  const error = state?.key === key ? state.error : undefined;
  return (
    <div className="source-viewer">
      <div className="source-path">
        <span>{anchor.file}</span>
        <span>
          L{anchor.start_line}–{anchor.end_line}
        </span>
      </div>
      {excerpt ? (
        <pre>
          {excerpt.lines.map((line, index) => {
            const number = excerpt.startLine + index;
            const anchored =
              anchor.start_line !== undefined &&
              anchor.end_line !== undefined &&
              number >= anchor.start_line &&
              number <= anchor.end_line;
            return (
              <span key={number} className={`source-line${anchored ? ' anchored' : ''}`}>
                <span className="line-number">{number}</span>
                {line}
              </span>
            );
          })}
        </pre>
      ) : (
        <p className="source-status">{error ?? 'Loading source excerpt…'}</p>
      )}
    </div>
  );
}

function ParamEditor({
  callId,
  initKwargs,
  stagedOps,
  onStageOp,
}: {
  callId: string;
  initKwargs?: Record<string, unknown>;
  stagedOps: StagingOp[];
  onStageOp: (op: StagingOp) => void;
}) {
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const entries = Object.entries(initKwargs ?? {});

  useEffect(() => {
    const initial: Record<string, string> = {};
    for (const [key, val] of Object.entries(initKwargs ?? {})) {
      const staged = stagedOps.find(
        (op): op is Extract<StagingOp, { op: 'set_init_kwarg' }> =>
          op.op === 'set_init_kwarg' && op.node_id === callId && op.key === key,
      );
      const activeVal = staged ? staged.value : val;
      initial[key] = typeof activeVal === 'string' ? activeVal : JSON.stringify(activeVal);
    }
    setDrafts(initial);
  }, [callId, initKwargs, stagedOps]);

  function commitParam(key: string, origVal: unknown) {
    const raw = drafts[key];
    if (raw === undefined) return;
    let parsed: unknown = raw;
    if (typeof origVal === 'number') {
      const n = Number(raw);
      if (!Number.isFinite(n)) return;
      parsed = n;
    } else if (typeof origVal === 'boolean') {
      parsed = raw === 'true';
    } else if (typeof origVal !== 'string') {
      try {
        parsed = JSON.parse(raw);
      } catch {
        return;
      }
    }
    onStageOp({ op: 'set_init_kwarg', node_id: callId, key, value: parsed });
  }

  return (
    <section className="param-editor-section">
      <h3>
        Parameters <span>Stage edits</span>
      </h3>
      {entries.length ? (
        <div className="param-grid">
          {entries.map(([key, origVal]) => {
            const isStaged = stagedOps.some(
              (op) => op.op === 'set_init_kwarg' && op.node_id === callId && op.key === key,
            );
            return (
              <div key={key} className={`param-row${isStaged ? ' staged' : ''}`}>
                <label className="param-key mono">{key}</label>
                {typeof origVal === 'boolean' ? (
                  <select
                    value={drafts[key] ?? String(origVal)}
                    onChange={(e) => {
                      const val = e.target.value;
                      setDrafts((prev) => ({ ...prev, [key]: val }));
                      onStageOp({ op: 'set_init_kwarg', node_id: callId, key, value: val === 'true' });
                    }}
                  >
                    <option value="true">true</option>
                    <option value="false">false</option>
                  </select>
                ) : (
                  <div className="param-input-wrap">
                    <input
                      type={typeof origVal === 'number' ? 'number' : 'text'}
                      value={drafts[key] ?? ''}
                      onChange={(e) => setDrafts((prev) => ({ ...prev, [key]: e.target.value }))}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') commitParam(key, origVal);
                      }}
                    />
                    <button type="button" className="btn-stage-mini" onClick={() => commitParam(key, origVal)}>
                      Stage
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <p className="muted">No editable constructor kwargs captured for this node.</p>
      )}
      <div className="edit-danger-row">
        <button
          type="button"
          className="btn-remove-node"
          onClick={() => onStageOp({ op: 'remove_node', node_id: callId })}
        >
          Stage Remove Node
        </button>
      </div>
    </section>
  );
}

export function Inspector({
  graph,
  sessionId,
  node,
  mode,
  stagedOps,
  profile,
  widgetBindings,
  expand,
  onStageOp,
  onEnterEdit,
  onDrillInto,
  onSaveWidgetBinding,
  onAskAgent,
}: {
  graph?: GraphIR;
  sessionId?: string;
  node?: LayoutNode;
  mode: StudioMode;
  stagedOps: StagingOp[];
  profile?: ProfileResult;
  widgetBindings?: Record<string, { widget_id: string; ast_hash: string; schema?: unknown }>;
  expand: (groupId: string, memberId: string) => void;
  onStageOp: (op: StagingOp) => void;
  onEnterEdit: () => void;
  onDrillInto?: (nodeId: string) => void;
  onSaveWidgetBinding?: (nodeId: string, astHash: string, widgetId: string, schema?: unknown) => void;
  onAskAgent: () => void;
}) {
  const definitions = new Map(graph?.module_definitions.map((definition) => [definition.id, definition]) ?? []);
  const call = node?.calls[0];
  const definition = call ? definitions.get(call.module_definition_id) : undefined;
  const diagnostics =
    graph && node
      ? graph.diagnostics.filter((item) => node.calls.some(({ id }) => id === item.node_id))
      : [];
  const allWidgets = listWidgets();
  const autoWidget = definition ? matchWidgetForKind(definition.kind) : undefined;
  const [manualWidgetId, setManualWidgetId] = useState<string | null>(null);
  const [wideOpen, setWideOpen] = useState(false);
  useEffect(() => {
    setManualWidgetId(null);
  }, [call?.id]);
  const isEdit = mode === 'edit';
  const activeWidget = isEdit
    ? (manualWidgetId ? getWidget(manualWidgetId) : autoWidget) ?? allWidgets[0]
    : autoWidget;
  const ActiveWidgetComponent = activeWidget?.component;
  const noopStage = () => {};

  const savedBinding = call ? widgetBindings?.[call.id] : undefined;
  const savedDeclarativeSchema = savedBinding?.schema as DeclarativeWidgetSchema | undefined;
  const autoDeclarativeSchema: DeclarativeWidgetSchema | undefined =
    savedDeclarativeSchema ??
    (!autoWidget && definition && Object.keys(definition.init_kwargs ?? {}).length > 0
      ? {
          title: `${definition.kind} (Declarative)`,
          description: `Auto-generated from ${definition.kind}.__init__`,
          fields: Object.entries(definition.init_kwargs ?? {}).map(([key, val]) => ({
            key,
            label: key,
            type: typeof val === 'boolean' ? 'boolean' : typeof val === 'number' ? 'number' : 'string',
          })),
        }
      : undefined);

  return (
    <aside className="inspector" aria-label="Node inspector">
      <header className="pane-header">
        <h2>{mode === 'edit' ? 'Parameter Workbench' : 'Node inspector'}</h2>
        {node?.group && (
          <span className="diff-rev-pill">{node.group.label}</span>
        )}
      </header>
      {!graph || !node || !call ? (
        <p className="inspector-empty">Select a node in the graph to inspect tensors, metrics, and source code.</p>
      ) : (
        <div className="inspector-body">
          <section className="identity">
            <div className="identity-title">
              <h2>
                {node.group
                  ? `${definition?.kind.split('.').at(-1) ?? 'Repeated modules'} ${node.group.label}`
                  : callName(call)}
              </h2>
              {node.group && (
                <button type="button" onClick={() => expand(node.group!.id, call.id)}>
                  Expand
                </button>
              )}
              {node.canDrill && onDrillInto && (
                <button type="button" className="vw-tiny-btn vw-edit-cta" onClick={() => onDrillInto(call.id)}>
                  ⤵ Dive In
                </button>
              )}
              {call.opaque && <span className="opaque-label">Opaque</span>}
            </div>
            <dl>
              <dt>Canonical ID</dt>
              <dd className="mono break-word">{node.group ? node.group.id : call.id}</dd>
              <dt>Module type</dt>
              <dd>{definition?.kind ?? 'Unknown'}</dd>
              <dt>AST hash</dt>
              <dd className="mono" title={call.ast_hash}>
                {call.ast_hash.slice(0, 12)}
              </dd>
              {node.group && (
                <>
                  <dt>Members</dt>
                  <dd className="mono break-word">{node.group.node_ids.join(', ')}</dd>
                </>
              )}
            </dl>
          </section>

          {!ActiveWidgetComponent && autoDeclarativeSchema && (
            <section className={`visual-widget-section${!isEdit ? ' vw-readonly' : ''}`}>
              <h3>
                <span>
                  {autoDeclarativeSchema.title}
                  {!isEdit && <em className="vw-ro-badge">Read-only</em>}
                </span>
                <span className="vw-header-actions">
                  {onSaveWidgetBinding && (
                    <button
                      type="button"
                      className="vw-tiny-btn"
                      onClick={() => onSaveWidgetBinding(call.id, call.ast_hash, 'declarative_custom', autoDeclarativeSchema)}
                    >
                      Save to Git
                    </button>
                  )}
                  {!isEdit && (
                    <button type="button" className="vw-tiny-btn vw-edit-cta" onClick={onEnterEdit}>
                      ✎ Edit
                    </button>
                  )}
                </span>
              </h3>
              <DeclarativeWidget
                nodeId={call.id}
                moduleKind={definition?.kind ?? ''}
                inputShape={call.inputs[0]?.shape ?? []}
                params={definition?.init_kwargs ?? {}}
                schema={autoDeclarativeSchema}
                readOnly={!isEdit}
                onStageOp={isEdit ? onStageOp : noopStage}
              />
            </section>
          )}

          {ActiveWidgetComponent && activeWidget && (
            <section className={`visual-widget-section${!isEdit ? ' vw-readonly' : ''}`}>
              <h3>
                <span>
                  {isEdit ? 'Visual Parameter Workbench' : activeWidget.title}
                  {!isEdit && <em className="vw-ro-badge">Read-only</em>}
                </span>
                <span className="vw-header-actions">
                  {!isEdit && (
                    <button type="button" className="vw-tiny-btn vw-edit-cta" onClick={onEnterEdit}>
                      ✎ Edit
                    </button>
                  )}
                  <button type="button" className="vw-tiny-btn" onClick={() => setWideOpen(true)} title="Open wide parameter workbench">
                    ⤢ Wide
                  </button>
                </span>
              </h3>
              {isEdit && (
                <div className="vw-switcher" role="tablist" aria-label="Visual parameter widgets">
                  {allWidgets.map((w) => (
                    <button
                      key={w.id}
                      type="button"
                      role="tab"
                      aria-selected={activeWidget.id === w.id}
                      className={activeWidget.id === w.id ? 'active' : ''}
                      onClick={() => setManualWidgetId(w.id)}
                    >
                      {w.shortLabel}
                    </button>
                  ))}
                </div>
              )}
              <ActiveWidgetComponent
                key={`${call.id}-${activeWidget.id}-${mode}`}
                nodeId={call.id}
                moduleKind={definition?.kind ?? ''}
                inputShape={call.inputs[0]?.shape ?? []}
                params={definition?.init_kwargs ?? {}}
                readOnly={!isEdit}
                onStageOp={isEdit ? onStageOp : noopStage}
              />
            </section>
          )}
          {wideOpen && ActiveWidgetComponent && activeWidget && (
            <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={activeWidget.title} onClick={() => setWideOpen(false)}>
              <div className={`compose-modal vw-wide-modal${!isEdit ? ' vw-readonly' : ''}`} onClick={(e) => e.stopPropagation()}>
                <header className="pane-header">
                  <h2>
                    {activeWidget.title} — {isEdit ? 'Wide Workbench' : 'Read-only Inspect'}
                  </h2>
                  {isEdit ? (
                    <div className="vw-switcher" style={{ margin: 0 }}>
                      {allWidgets.map((w) => (
                        <button
                          key={w.id}
                          type="button"
                          className={activeWidget.id === w.id ? 'active' : ''}
                          onClick={() => setManualWidgetId(w.id)}
                        >
                          {w.shortLabel}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="vw-tiny-btn vw-edit-cta"
                      onClick={() => {
                        setWideOpen(false);
                        onEnterEdit();
                      }}
                    >
                      ✎ Switch to Edit Mode
                    </button>
                  )}
                  <button type="button" className="icon-x" onClick={() => setWideOpen(false)} aria-label="Close">×</button>
                </header>
                <div className="compose-body vw-wide-body">
                  <ActiveWidgetComponent
                    key={`wide-${call.id}-${activeWidget.id}-${mode}`}
                    nodeId={call.id}
                    moduleKind={definition?.kind ?? ''}
                    inputShape={call.inputs[0]?.shape ?? []}
                    params={definition?.init_kwargs ?? {}}
                    readOnly={!isEdit}
                    onStageOp={isEdit ? onStageOp : noopStage}
                  />
                </div>
              </div>
            </div>
          )}

          {mode === 'edit' && !node.group && (
            <ParamEditor
              callId={call.id}
              initKwargs={definition?.init_kwargs}
              stagedOps={stagedOps}
              onStageOp={onStageOp}
            />
          )}

          <section>
            <h3>Tensors</h3>
            <div className="tensor-box">
              {[
                ['Inputs', call.inputs],
                ['Outputs', call.outputs],
              ].map(([title, ports]) => (
                <div key={title as string} className="port-group">
                  <h4>{title as string}</h4>
                  {(ports as typeof call.inputs).length ? (
                    (ports as typeof call.inputs).map((port) => (
                      <div key={port.port} className="port mono">
                        <code>{port.port}</code>
                        <span>
                          {tensorShape(port)} {port.dtype}
                        </span>
                      </div>
                    ))
                  ) : (
                    <span className="muted">None captured</span>
                  )}
                </div>
              ))}
            </div>
          </section>

          <section>
            <h3>
              Metrics <span>Graph coverage</span>
            </h3>
            <dl className="metric-list">
              {(Object.entries(metrics) as [Metric, string][]).map(([key, label]) => {
                const value = nodeMetric(node, definitions, key, profile, graph);
                const covKey = metricCoverageKey[key];
                const badge = covKey ? graph.metrics_coverage[covKey] : profile ? profile.device : 'run profiler';
                return (
                  <div key={key}>
                    <dt>{label}</dt>
                    <dd className="mono">
                      {value === undefined ? '—' : covKey ? formatCount(value) : formatMetricValue(key, value)}
                      <span>{badge}</span>
                    </dd>
                  </div>
                );
              })}
            </dl>
          </section>

          {diagnostics.length > 0 && (
            <section>
              <h3>Diagnostics</h3>
              <ul className="diagnostics">
                {diagnostics.map((item, index) => (
                  <li key={`${item.code}-${index}`}>
                    <strong>
                      {item.severity.toUpperCase()} · {item.code}
                    </strong>
                    <p>{item.message}</p>
                  </li>
                ))}
              </ul>
            </section>
          )}

          <section>
            <h3>Source code</h3>
            <SourceViewer sessionId={sessionId} anchor={call.source_anchor ?? definition?.source_anchor} />
          </section>

          <section className="ask-agent-section">
            <button type="button" className="btn-ghost full-width" onClick={onAskAgent}>
              Ask Agent about selection
            </button>
          </section>
        </div>
      )}
    </aside>
  );
}
