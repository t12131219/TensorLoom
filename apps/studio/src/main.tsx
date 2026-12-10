import { Component, useCallback, useEffect, useMemo, useState, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import '@xyflow/react/dist/style.css';
import { propagateGraphShapes } from '@tensorloom/shape';
import { api, type Fixture, type PresetComponent } from './api.js';
import { GraphCanvas, type Layout } from './canvas/GraphCanvas.js';
import { Inspector } from './canvas/Inspector.js';
import { metrics, type Metric } from './canvas/model.js';
import { ComponentLibrary } from './composer/ComponentLibrary.js';
import { ComposeModal } from './composer/ComposeModal.js';
import { DiffReviewPanel } from './inspector/DiffReviewPanel.js';
import { computeDeterministicLayout, groupsForView } from './layout/elkLayout.js';
import { useStudio } from './store.js';
import './studio.css';

function Studio() {
  const state = useStudio();
  const { load, selectNode, snapshot, candidate, viewId, drillStack, expandedGroups, mode, theme, stagedOps } = state;
  const drillNodeId = drillStack.at(-1);
  const [fixtures, setFixtures] = useState<Fixture[]>([]);
  const [fixtureId, setFixtureId] = useState('');
  const [customPath, setCustomPath] = useState('');
  const [catalogError, setCatalogError] = useState<string>();
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [showCompose, setShowCompose] = useState(false);
  const [portalViewId, setPortalViewId] = useState<string>('');
  const [portalOpen, setPortalOpen] = useState(true);
  const [telemetry, setTelemetry] = useState<{
    git: { branch: string | null; dirty: boolean };
    gpu: { available: boolean; deviceName: string | null; vramUsedGb: number | null; vramTotalGb: number | null; torchVersion: string | null };
    agent: { configured: boolean; command: string | null };
  }>();

  const graph = snapshot?.graphIr;
  const view = graph?.views.find((v) => v.id === viewId);
  const subModuleViews = useMemo(
    () => (view?.kind === 'system_graph' ? (graph?.views.filter((v) => v.kind === 'module_graph') ?? []) : []),
    [graph, view],
  );
  const activePortalView = subModuleViews.find((v) => v.id === portalViewId) ?? subModuleViews[0];
  const effectivePortalViewId = portalOpen ? activePortalView?.id : undefined;
  const shapeResult = useMemo(() => {
    if (!graph || !viewId) return undefined;
    try {
      return propagateGraphShapes(graph, viewId, stagedOps);
    } catch {
      return undefined;
    }
  }, [graph, stagedOps, viewId]);
  const input = useMemo(
    () => ({ graph, viewId, expandedGroups, drillNodeId, portalViewId: effectivePortalViewId }),
    [graph, viewId, expandedGroups, drillNodeId, effectivePortalViewId],
  );
  const [result, setResult] = useState<{ input: typeof input; layout?: Layout; error?: string }>();
  const layout = result?.input === input ? result.layout : undefined;
  const layoutError = result?.input === input ? result.error : undefined;
  const groups = graph && view ? groupsForView(graph, view) : [];
  const allExpanded = groups.length > 0 && groups.every((group) => expandedGroups.has(group.id));
  const selectedGroup = groups.find((group) => group.id === state.selectedId);
  const selected = layout?.nodes.find(
    (node) =>
      node.id === state.selectedId ||
      node.group?.node_ids.includes(state.selectedId ?? '') ||
      node.id === selectedGroup?.node_ids[0],
  );

  useEffect(() => {
    const controller = new AbortController();
    setCatalogError(undefined);
    const urlSession = new URLSearchParams(window.location.search).get('session');
    api<Fixture[]>('/fixtures', { signal: controller.signal })
      .then((list) => {
        if (controller.signal.aborted) return;
        setFixtures(list);
        if (urlSession) {
          setFixtureId('custom');
          void state.loadSessionById(urlSession);
          return;
        }
        const first = list.find((item) => item.id === 'llama_gqa_moe') ?? list.find((item) => item.id === 'mini_transformer') ?? list[0];
        if (first) {
          setFixtureId(first.id);
          void load(first.manifestPath);
        } else setFixtureId('custom');
      })
      .catch((error) => {
        if (!controller.signal.aborted) setCatalogError(error.message);
      });
    return () => controller.abort();
  }, [load, catalogAttempt]);

  useEffect(() => {
    if (!input.graph) return;
    let current = true;
    computeDeterministicLayout(input.graph, input)
      .then((computed) => {
        if (current) setResult({ input, layout: computed });
      })
      .catch((error) => {
        if (current) setResult({ input, error: error.message });
      });
    return () => {
      current = false;
    };
  }, [input]);

  const handleSelectNode = useCallback(
    (id?: string) => {
      selectNode(id);
      if (id && subModuleViews.length > 0) {
        const lower = id.toLowerCase();
        const matched = subModuleViews.find((sv) => lower.includes(sv.id.toLowerCase()));
        if (matched) {
          setPortalViewId(matched.id);
          setPortalOpen(true);
        }
      }
    },
    [selectNode, subModuleViews],
  );

  useEffect(() => {
    const sid = snapshot?.sessionId;
    const query = sid ? `?sessionId=${encodeURIComponent(sid)}` : '';
    let active = true;
    const poll = () => {
      api<typeof telemetry>(`/telemetry${query}`)
        .then((data) => {
          if (active) setTelemetry(data);
        })
        .catch(() => {});
    };
    poll();
    const timer = window.setInterval(poll, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [snapshot?.sessionId]);

  function selectFixture(id: string) {
    setFixtureId(id);
    const fixture = fixtures.find((item) => item.id === id);
    if (fixture) void load(fixture.manifestPath);
  }

  function submitManifest(event: FormEvent) {
    event.preventDefault();
    if (customPath.trim()) void load(customPath.trim());
  }

  function handleStagePreset(preset: PresetComponent) {
    const idx = stagedOps.filter((op) => op.op === 'add_node').length + 1;
    const shortId = preset.id.split(':').at(-1)?.replace(/[^a-zA-Z0-9_]/g, '_') ?? 'block';
    state.stageOp({
      op: 'add_node',
      node_id: `${viewId || 'model'}/${shortId}_${idx}`,
      target: preset.id,
      init_kwargs: { ...preset.defaultParams },
    });
    state.notify(`Staged + ${shortId}_${idx}`);
  }

  function handleConnectEdge(sourceId: string, targetId: string) {
    const idx = stagedOps.filter((op) => op.op === 'connect').length + 1;
    state.stageOp({
      op: 'connect',
      edge: {
        id: `staged_edge_${idx}`,
        source: { node_id: sourceId, port: 'output' },
        target: { node_id: targetId, port: 'input' },
      },
    });
    state.notify(`Staged edge ${sourceId.split('/').at(-1)} → ${targetId.split('/').at(-1)}`);
  }

  async function handleAutoFixEdge(edgeId: string, message: string) {
    if (!snapshot) return;
    state.notify('Running Agent Auto-Fix…');
    try {
      const res = await api<{ status: string; prompt?: string }>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/autofix`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ edgeId, message }),
      });
      if (res.status === 'prompt_ready' && res.prompt) {
        void navigator.clipboard?.writeText(res.prompt).catch(() => {});
        state.notify('Copied Auto-Fix prompt (set TENSORLOOM_AGENT_CMD for 1-click auto-edit)');
      } else {
        state.notify('Auto-Fix verified with FakeTensor · Visual Diff ready');
      }
    } catch (err) {
      state.notify(`Auto-Fix failed: ${(err as Error).message}`);
    }
  }

  function handleAskAgent() {
    const call = selected?.calls[0];
    const def = graph?.module_definitions.find((d) => d.id === call?.module_definition_id);
    const anchor = call?.source_anchor ?? def?.source_anchor;
    const text = call
      ? `[TensorLoom Selection] Node: ${call.id} (${def?.kind ?? 'Module'})\nSource: ${
          anchor ? `${anchor.file}:L${anchor.start_line}-${anchor.end_line}` : 'N/A'
        }\nInputs: ${call.inputs.map((i) => `${i.port}=[${i.shape.join(',')}] ${i.dtype}`).join(', ') || 'none'}\nOutputs: ${
          call.outputs.map((o) => `${o.port}=[${o.shape.join(',')}] ${o.dtype}`).join(', ') || 'none'
        }`
      : `[TensorLoom Session] Manifest: ${snapshot?.manifestPath ?? 'N/A'} (r${snapshot?.revision ?? 0})`;
    void navigator.clipboard?.writeText(text).catch(() => {});
    state.notify('Copied selection context for Agent');
  }

  const diffSummary = candidate?.graphDiff?.summary;

  return (
    <div className={`studio mode-${mode}`}>
      <header className="masthead">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            <i />
            <i />
            <i />
            <i />
          </div>
          <strong>
            TensorLoom <span>Studio</span>
          </strong>
          <span className="version-pill mono">v0.2</span>
        </div>

        <nav className="mode-switch" aria-label="Studio mode">
          <button
            type="button"
            className={mode === 'preview' ? 'active' : ''}
            onClick={() => state.setMode('preview')}
          >
            <i className="mode-dot" aria-hidden="true" />
            Preview &amp; Diff
          </button>
          <button
            type="button"
            className={mode === 'edit' ? 'active' : ''}
            onClick={() => state.setMode('edit')}
          >
            <i className="mode-dot" aria-hidden="true" />
            Edit Mode
          </button>
        </nav>

        <div className="masthead-right">
          {graph && (
            <div
              className="fingerprint"
              title={Object.entries(graph.metrics_coverage)
                .map(([key, value]) => `${key}: ${value}`)
                .join('\n')}
            >
              <span>
                <i /> IR <code title={graph.ir_hash}>{graph.ir_hash.slice(0, 8)}</code>
              </span>
              <span>
                torch <code>{graph.runtime_fingerprint.torch.split('+')[0]}</code>
              </span>
              <span>
                r<code>{snapshot?.revision}</code>
              </span>
            </div>
          )}

          {diffSummary && mode === 'preview' && (
            <div className="diff-summary-pill mono" title="Active candidate visual diff">
              <span className="delta-add">+{diffSummary.added} added</span>
              <span className="delta-mod">~{diffSummary.modified} mod</span>
              <span className="delta-rem">-{diffSummary.removed} rem</span>
            </div>
          )}

          {shapeResult && shapeResult.warnings.length > 0 && (
            <span
              className="shape-warn-pill mono"
              title={shapeResult.warnings.map((w) => w.message).join('\n')}
            >
              ⚠ {shapeResult.warnings.length} Shape Warning{shapeResult.warnings.length === 1 ? '' : 's'}
            </span>
          )}

          {mode === 'edit' && (
            <button
              type="button"
              className="btn-apply-agent"
              disabled={!stagedOps.length || state.applying}
              onClick={() => void state.applyStaged(shapeResult?.warnings ?? [])}
            >
              {state.applying
                ? 'Verifying with FakeTensor…'
                : `${stagedOps.length} Staged Edit${stagedOps.length === 1 ? '' : 's'} · Apply via Agent`}
            </button>
          )}

          <button
            type="button"
            className="theme-toggle"
            onClick={state.toggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to Light theme' : 'Switch to Dark theme'}
          >
            {theme === 'dark' ? '☀ Light' : '☾ Dark'}
          </button>
        </div>
      </header>

      <div className="toolbar" aria-label="Graph controls">
        <label>
          Fixture / Manifest
          <select
            aria-label="Fixture / Manifest"
            value={fixtureId}
            onChange={(event) => selectFixture(event.target.value)}
          >
            <option value="" disabled>
              Select a fixture
            </option>
            {fixtures.map(({ id }) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
            <option value="custom">Custom manifest…</option>
          </select>
        </label>
        <label>
          View
          <select
            aria-label="View"
            value={viewId}
            disabled={!graph}
            onChange={(event) => state.selectView(event.target.value)}
          >
            {!graph && <option value="">—</option>}
            {graph?.views.map(({ id }) => (
              <option key={id}>{id}</option>
            ))}
          </select>
        </label>
        <div className="toolbar-field">
          <span>Folding</span>
          <button
            type="button"
            disabled={!groups.length}
            onClick={() => state.setExpandedGroups(allExpanded ? [] : groups.map(({ id }) => id))}
          >
            {allExpanded ? 'Fold ×N' : 'Expand All'}
          </button>
        </div>
        <label>
          Heatmap overlay
          <select
            aria-label="Heatmap overlay"
            value={state.overlay}
            onChange={(event) => state.setOverlay(event.target.value as Metric | '')}
          >
            <option value="">None</option>
            {Object.entries(metrics).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <div className="toolbar-field">
          <span>GPU Profiler</span>
          <button
            type="button"
            className="btn-compose-new"
            disabled={!snapshot || state.profiling}
            onClick={() => void state.runProfiler()}
          >
            {state.profiling ? 'Profiling…' : '⚡ Profile GPU'}
          </button>
        </div>
        <div className="toolbar-field">
          <span>Compose</span>
          <button type="button" className="btn-compose-new" onClick={() => setShowCompose(true)}>
            + New Model
          </button>
        </div>
        <div className="toolbar-field">
          <span>Git Sidecar</span>
          <button type="button" disabled={!snapshot} onClick={() => void state.saveViewOverlay()}>
            Save View
          </button>
        </div>
        {fixtureId === 'custom' && (
          <form onSubmit={submitManifest} className="custom-manifest">
            <label>
              Manifest path
              <input
                value={customPath}
                onChange={(event) => setCustomPath(event.target.value)}
                placeholder="path/to/model_graph.yaml"
                required
              />
            </label>
            <button type="submit">Analyze</button>
          </form>
        )}
      </div>

      <main className={`workbench${mode === 'edit' ? ' three-col' : ''}`}>
        {mode === 'edit' && (
          <ComponentLibrary
            catalog={state.components}
            stagedOps={stagedOps}
            selectedNodeId={selected?.calls[0]?.id}
            onStagePreset={handleStagePreset}
            onRemoveOp={state.removeStagedOp}
            onClearOps={state.clearStagedOps}
          />
        )}

        <section className="graph-pane" aria-label="Graph workspace">
          <header className="pane-header">
            <h2>{candidate && mode === 'preview' ? 'Visual Diff View' : 'Model graph'}</h2>
            {drillStack.length > 0 ? (
              <div className="drill-crumbs mono">
                <button type="button" className="vw-tiny-btn" onClick={() => state.drillUpTo(-1)}>
                  ← Root
                </button>
                {drillStack.map((id, idx) => (
                  <span key={id}>
                    {' › '}
                    <button type="button" className="text-btn" onClick={() => state.drillUpTo(idx)}>
                      {id.split('/').at(-1)?.replace(/#\d+$/, '')}
                    </button>
                  </span>
                ))}
              </div>
            ) : (
              <span title={snapshot?.manifestPath} className="graph-path">
                {snapshot?.manifestPath.split('/').slice(-2).join('/')}
              </span>
            )}
            <button
              type="button"
              className={`masthead-heat-toggle${state.overlay ? ' active' : ''}`}
              style={{ marginLeft: 'auto', height: 26, fontSize: 11 }}
              onClick={() => state.setOverlay(state.overlay ? '' : 'forward_flops')}
              title="Toggle FLOPs thermal heatmap overlay on the architecture graph"
            >
              <span className="heat-switch-track">
                <i />
              </span>
              <span>Heatmap: {state.overlay ? metrics[state.overlay] : 'FLOPs'}</span>
            </button>
            {subModuleViews.length > 0 && activePortalView && (
              <div className="vw-header-actions">
                <div className="vw-segmented">
                  {subModuleViews.map((sv) => (
                    <button
                      key={sv.id}
                      type="button"
                      className={portalOpen && activePortalView.id === sv.id ? 'active' : ''}
                      onClick={() => {
                        setPortalViewId(sv.id);
                        setPortalOpen(true);
                      }}
                    >
                      {sv.id}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="vw-tiny-btn"
                  onClick={() => setPortalOpen((open) => !open)}
                >
                  {portalOpen ? 'Hide Portal' : 'Inspect Net'}
                </button>
              </div>
            )}
            {layout && (
              <span className="graph-count">
                {layout.nodes.length} nodes · {layout.edges.length} edges
              </span>
            )}
          </header>

          {state.staleOverlayEntries.length > 0 && (
            <div className="error-banner" role="status" style={{ background: '#f59e0b1f', borderBottomColor: '#f59e0b66', color: 'var(--amber)' }}>
              <span>
                ⚠ {state.staleOverlayEntries.length} stale Git sidecar binding(s) in model_graph.view.json (AST changed)
              </span>
              <button type="button" onClick={() => void state.saveViewOverlay()}>
                Rebind to current AST
              </button>
            </div>
          )}

          {(state.error || catalogError || layoutError) && (
            <div className="error-banner" role="alert">
              <span>{state.error ?? catalogError ?? layoutError}</span>
              {catalogError && (
                <button type="button" onClick={() => setCatalogAttempt((attempt) => attempt + 1)}>
                  Retry fixtures
                </button>
              )}
            </div>
          )}

          <div className="canvas" aria-busy={state.loading || Boolean(graph && !layout && !layoutError)}>
            {graph && view && layout?.nodes.length ? (
              <GraphCanvas
                graph={graph}
                view={view}
                layout={layout}
                theme={theme}
                mode={mode}
                graphDiff={mode === 'preview' ? candidate?.graphDiff : undefined}
                shapeResult={shapeResult}
                profile={state.profile}
                stagedOps={stagedOps}
                selectedId={selected?.id}
                overlay={state.overlay}
                select={handleSelectNode}
                toggle={state.toggleGroup}
                onDropPreset={handleStagePreset}
                onConnectEdge={handleConnectEdge}
                onAutoFixEdge={handleAutoFixEdge}
                onDrillInto={state.drillInto}
              />
            ) : (
              <p className="canvas-empty">
                {state.loading
                  ? 'Analyzing manifest…'
                  : layout
                    ? 'No captured calls in this view'
                    : layoutError
                      ? 'Layout unavailable'
                      : graph
                        ? 'Computing layout…'
                        : 'Choose a fixture or manifest to view its graph.'}
              </p>
            )}
            {state.loading && layout && (
              <span role="status" className="loading-badge">
                Analyzing manifest…
              </span>
            )}
            {state.toast && (
              <div role="status" className="studio-toast">
                {state.toast}
              </div>
            )}
          </div>
        </section>

        {candidate && mode === 'preview' ? (
          <DiffReviewPanel
            candidate={candidate}
            busy={state.applying}
            onApprove={() => void state.approveCandidate()}
            onRollback={() => void state.rollbackCandidate()}
            onAskAgent={handleAskAgent}
          />
        ) : (
          <Inspector
            graph={graph}
            sessionId={snapshot?.sessionId}
            node={selected}
            mode={mode}
            stagedOps={stagedOps}
            profile={state.profile}
            widgetBindings={state.widgetBindings}
            expand={state.toggleGroup}
            onStageOp={state.stageOp}
            onEnterEdit={() => state.setMode('edit')}
            onDrillInto={state.drillInto}
            onSaveWidgetBinding={(nodeId, astHash, widgetId, schema) => void state.saveWidgetBinding(nodeId, astHash, widgetId, schema)}
            onAskAgent={handleAskAgent}
          />
        )}
      </main>
      <footer className="status-bar mono" aria-label="Workspace telemetry">
        <div className="status-crumbs">
          <span>workspace</span>
          <span>/</span>
          <span>{fixtureId || 'session'}</span>
          {viewId && (
            <>
              <span>/</span>
              <span>{viewId}</span>
            </>
          )}
          {selected && (
            <>
              <span>/</span>
              <span className="crumb-active">{selected.id.split('/').at(-1)}</span>
            </>
          )}
        </div>
        <div className="status-metrics">
          <span>
            {telemetry?.gpu.available
              ? `CUDA:0 · ${telemetry.gpu.deviceName ?? 'GPU'} · ${telemetry.gpu.vramUsedGb?.toFixed(1) ?? '?'}GB/${telemetry.gpu.vramTotalGb?.toFixed(1) ?? '?'}GB`
              : `CPU · torch ${telemetry?.gpu.torchVersion?.split('+')[0] ?? graph?.runtime_fingerprint.torch.split('+')[0] ?? '—'}`}
          </span>
          <span>
            Branch: {telemetry?.git.branch ?? 'detached'}
            {telemetry?.git.dirty ? ' *' : ''}
          </span>
          <span className={shapeResult?.warnings.length ? 'status-err' : 'status-ok'}>
            {shapeResult?.warnings.length
              ? `⚠ ${shapeResult.warnings.length} Shape Warning`
              : '✓ Shapes Valid'}
          </span>
          <span>Agent: {telemetry?.agent.configured ? 'Auto-Fix Active' : 'MCP Ready'}</span>
        </div>
      </footer>
      {showCompose && (
        <ComposeModal
          onClose={() => setShowCompose(false)}
          onScaffolded={(manifestPath) => {
            setFixtureId('custom');
            setCustomPath(manifestPath);
            void load(manifestPath);
            state.notify(`Scaffolded & verified ${manifestPath}`);
          }}
        />
      )}
    </div>
  );
}

class StudioErrorBoundary extends Component<{ children: ReactNode }, { error?: Error }> {
  state: { error?: Error } = {};
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (this.state.error) {
      return (
        <div style={{ padding: 32, color: '#f8fafc', background: '#0b0e14', minHeight: '100vh', fontFamily: 'system-ui, sans-serif' }}>
          <h2 style={{ marginTop: 0, color: '#f87171' }}>TensorLoom Studio encountered an unexpected error</h2>
          <pre style={{ padding: 16, background: '#111622', borderRadius: 8, overflow: 'auto', fontSize: 12 }}>
            {this.state.error.message}
          </pre>
          <button
            type="button"
            onClick={() => this.setState({ error: undefined })}
            style={{ marginTop: 12, padding: '8px 16px', borderRadius: 6, border: '1px solid #334155', background: '#1e293b', color: '#f8fafc', cursor: 'pointer' }}
          >
            Recover Workspace
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

createRoot(document.getElementById('root')!).render(
  <StudioErrorBoundary>
    <Studio />
  </StudioErrorBoundary>,
);
