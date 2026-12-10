import { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  callMcpTool,
  initializeHost,
  isEmbeddedHost,
  sendMessageToAgent,
  type McpSnapshot,
} from './bridge.js';
import './inspector.css';

function EmbeddedInspector() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [snapshot, setSnapshot] = useState<McpSnapshot>();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [studioUrl, setStudioUrl] = useState<string>('http://localhost:5173');
  const [status, setStatus] = useState<string>('Connecting to TensorLoom session…');
  const [toast, setToast] = useState<string>();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const querySession = params.get('session');

    async function boot() {
      const init = await initializeHost();
      if (init?.theme === 'light' || init?.theme === 'dark') setTheme(init.theme);
      const sid = init?.toolResult?.session_id ?? querySession;
      if (!sid) {
        setStatus('Waiting for tl_inspect_model or ?session=<id>…');
        return;
      }
      setStudioUrl(`http://localhost:5173/?session=${encodeURIComponent(sid)}`);
      try {
        if (isEmbeddedHost()) {
          const snap = await callMcpTool<McpSnapshot>('tl_get_graph_snapshot', { session_id: sid });
          setSnapshot(snap);
          const handoff = await callMcpTool<{ studioUrl?: string }>('tl_open_studio', { session_id: sid }).catch(() => null);
          if (handoff?.studioUrl) setStudioUrl(handoff.studioUrl);
        } else {
          const resp = await fetch(`/api/sessions/${encodeURIComponent(sid)}/snapshot`);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          setSnapshot((await resp.json()) as McpSnapshot);
        }
        setStatus('');
      } catch (err) {
        setStatus((err as Error).message);
      }
    }
    void boot();
  }, []);

  const graph = snapshot?.graphIr;
  const view = graph?.views[0];
  const definitions = useMemo(
    () => new Map(graph?.module_definitions.map((d) => [d.id, d]) ?? []),
    [graph],
  );

  const visibleCalls = useMemo(() => {
    if (!graph || !view) return [];
    const ids = new Set(view.call_occurrence_ids);
    const foldedMembers = new Set<string>();
    const foldedPrefixes: string[] = [];
    for (const g of graph.folding_groups) {
      for (const id of g.node_ids) {
        foldedMembers.add(id);
        const call = graph.call_occurrences.find((c) => c.id === id);
        if (call) foldedPrefixes.push(`${call.module_definition_id}.`);
      }
    }
    const items: Array<{ id: string; label: string; kind: string; shape: string; badge?: string }> = [];
    for (const g of graph.folding_groups) {
      const first = graph.call_occurrences.find((c) => c.id === g.node_ids[0]);
      if (!first || !ids.has(first.id)) continue;
      const def = definitions.get(first.module_definition_id);
      const out = first.outputs[0];
      items.push({
        id: g.id,
        label: def?.kind.split('.').at(-1) ?? 'Repeated Block',
        kind: 'Repeated block',
        shape: out ? `[${out.shape.join(' × ')}] ${out.dtype}` : '—',
        badge: g.label,
      });
    }
    for (const c of graph.call_occurrences) {
      if (!ids.has(c.id) || foldedMembers.has(c.id)) continue;
      if (foldedPrefixes.some((p) => c.module_definition_id.startsWith(p))) continue;
      const def = definitions.get(c.module_definition_id);
      const out = c.outputs[0] ?? c.inputs[0];
      items.push({
        id: c.id,
        label: c.module_definition_id.split('/').at(-1) ?? c.id,
        kind: def?.kind ?? 'Module',
        shape: out ? `[${out.shape.join(' × ')}] ${out.dtype}` : '—',
        badge: c.opaque ? 'Opaque' : undefined,
      });
    }
    return items;
  }, [definitions, graph, view]);

  function toggleSelect(id: string, multi: boolean) {
    setSelectedIds((prev) =>
      multi ? (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]) : [id],
    );
  }

  async function askAgent() {
    const selected = visibleCalls.filter((c) => selectedIds.includes(c.id));
    const text = selected.length
      ? `[TensorLoom Inspector · r${snapshot?.revision ?? 1}]\nSelected nodes:\n${selected
          .map((n) => `- ${n.label} (${n.kind}) ${n.shape} [${n.id}]`)
          .join('\n')}`
      : `[TensorLoom Inspector · r${snapshot?.revision ?? 1}] Manifest: ${snapshot?.manifestPath ?? 'N/A'}`;
    const sent = await sendMessageToAgent(text);
    setToast(sent ? 'Sent selection to Agent' : 'Copied selection for Agent');
    window.setTimeout(() => setToast(undefined), 2200);
  }

  return (
    <div className="mcp-shell">
      <header className="mcp-header">
        <div className="mcp-brand">
          <span className="mcp-mark" aria-hidden="true" />
          <strong>TensorLoom</strong>
          {graph && (
            <span className="mcp-chip mono">
              IR {graph.ir_hash.slice(0, 8)} · r{snapshot?.revision}
            </span>
          )}
        </div>
        <div className="mcp-actions">
          <button
            type="button"
            className="mcp-btn"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          >
            {theme === 'dark' ? '☀' : '☾'}
          </button>
          <a className="mcp-btn primary" href={studioUrl} target="_blank" rel="noreferrer">
            Open in Studio ↗
          </a>
        </div>
      </header>

      <main className="mcp-body">
        {snapshot?.staleEntries && snapshot.staleEntries.length > 0 && (
          <div className="mcp-warn">
            ⚠ {snapshot.staleEntries.length} stale view overlay binding(s) detected
          </div>
        )}
        {visibleCalls.length ? (
          <div className="mcp-flow">
            {visibleCalls.map((node, idx) => (
              <div key={node.id} className="mcp-step">
                <button
                  type="button"
                  className={`mcp-node${selectedIds.includes(node.id) ? ' selected' : ''}${node.badge === 'Opaque' ? ' opaque' : ''}`}
                  onClick={(e) => toggleSelect(node.id, e.shiftKey || e.metaKey || e.ctrlKey)}
                >
                  <div className="mcp-node-top">
                    <strong>{node.label}</strong>
                    {node.badge && <span className="mcp-badge mono">{node.badge}</span>}
                  </div>
                  <div className="mcp-node-meta">
                    <span>{node.kind}</span>
                    <code className="mono">{node.shape}</code>
                  </div>
                </button>
                {idx < visibleCalls.length - 1 && <div className="mcp-arrow" aria-hidden="true">↓</div>}
              </div>
            ))}
          </div>
        ) : (
          <p className="mcp-empty">{status || 'No nodes captured.'}</p>
        )}
      </main>

      <footer className="mcp-footer">
        <span className="mcp-sel-count mono">
          {selectedIds.length ? `${selectedIds.length} selected (Shift+Click for multi)` : 'Click nodes to inspect'}
        </span>
        <button type="button" className="mcp-btn primary" onClick={() => void askAgent()}>
          Ask Agent about selection
        </button>
      </footer>
      {toast && <div className="mcp-toast">{toast}</div>}
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<EmbeddedInspector />);
