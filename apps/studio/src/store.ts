import { create } from 'zustand';
import type { GraphPatchIntent } from '@tensorloom/protocol';
import {
  api,
  connectSessionWs,
  type CandidateRevision,
  type ComponentCatalog,
  type OverlayResponse,
  type ProfileResult,
  type Snapshot,
  type StagingBatch,
  type StagingOp,
  type StaleOverlayEntry,
} from './api.js';
import type { Metric } from './canvas/model.js';

export type Theme = 'dark' | 'light';
export type StudioMode = 'preview' | 'edit';

let activeLoad: AbortController | undefined;
let disconnectWs: (() => void) | undefined;

function initialTheme(): Theme {
  if (typeof window === 'undefined') return 'dark';
  const stored = window.localStorage.getItem('tensorloom-theme');
  return stored === 'light' ? 'light' : 'dark';
}

function applyThemeToDom(theme: Theme) {
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.theme = theme;
  }
  if (typeof window !== 'undefined') {
    window.localStorage.setItem('tensorloom-theme', theme);
  }
}

type StudioState = {
  theme: Theme;
  mode: StudioMode;
  snapshot?: Snapshot;
  candidate?: CandidateRevision;
  components?: ComponentCatalog;
  viewId: string;
  drillStack: string[];
  selectedId?: string;
  expandedGroups: Set<string>;
  overlay: Metric | '';
  stagedOps: StagingOp[];
  staleOverlayEntries: StaleOverlayEntry[];
  widgetBindings: Record<string, { widget_id: string; ast_hash: string; schema?: unknown }>;
  profile?: ProfileResult;
  profiling: boolean;
  applying: boolean;
  loading: boolean;
  error?: string;
  toast?: string;
  toggleTheme: () => void;
  setMode: (mode: StudioMode) => void;
  load: (manifestPath: string) => Promise<void>;
  loadSessionById: (sessionId: string) => Promise<void>;
  saveViewOverlay: () => Promise<void>;
  saveWidgetBinding: (nodeId: string, astHash: string, widgetId: string, schema?: unknown) => Promise<void>;
  runProfiler: () => Promise<void>;
  selectView: (viewId: string) => void;
  drillInto: (nodeId: string) => void;
  drillUpTo: (index: number) => void;
  selectNode: (selectedId?: string) => void;
  setOverlay: (overlay: Metric | '') => void;
  toggleGroup: (groupId: string, memberId: string) => void;
  setExpandedGroups: (groupIds: string[]) => void;
  stageOp: (op: StagingOp) => void;
  removeStagedOp: (index: number) => void;
  clearStagedOps: () => void;
  applyStaged: (warnings?: GraphPatchIntent['frontend_shape_warnings']) => Promise<void>;
  approveCandidate: () => Promise<void>;
  rollbackCandidate: () => Promise<void>;
  notify: (message: string) => void;
};

const startTheme = initialTheme();
applyThemeToDom(startTheme);

export const useStudio = create<StudioState>((set, get) => ({
  theme: startTheme,
  mode: 'preview',
  viewId: '',
  drillStack: [],
  expandedGroups: new Set(),
  overlay: '',
  stagedOps: [],
  staleOverlayEntries: [],
  widgetBindings: {},
  profiling: false,
  applying: false,
  loading: false,

  toggleTheme() {
    const next: Theme = get().theme === 'dark' ? 'light' : 'dark';
    applyThemeToDom(next);
    set({ theme: next });
  },

  setMode(mode) {
    set({ mode, error: undefined });
  },

  notify(toast) {
    set({ toast });
    window.setTimeout(() => {
      if (get().toast === toast) set({ toast: undefined });
    }, 2600);
  },

  async load(manifestPath) {
    activeLoad?.abort();
    disconnectWs?.();
    const controller = new AbortController();
    activeLoad = controller;
    set({ loading: true, error: undefined, candidate: undefined, stagedOps: [] });
    try {
      const snapshot = await api<Snapshot>('/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ manifestPath }),
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      const view = snapshot.graphIr.views.find((item) => item.kind === 'system_graph') ?? snapshot.graphIr.views[0];
      const [components, latestStaging, overlayData] = await Promise.all([
        api<ComponentCatalog>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/components`, { signal: controller.signal }).catch(() => undefined),
        api<StagingBatch | null>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/staging`, { signal: controller.signal }).catch(() => null),
        api<OverlayResponse>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/overlay`, { signal: controller.signal }).catch(() => ({ overlay: null, staleEntries: [] })),
      ]);
      if (controller.signal.aborted) return;
      const draftOps = latestStaging?.status === 'draft' ? latestStaging.intent.staging_ops : [];
      set({
        snapshot,
        components,
        viewId: view.id,
        drillStack: [],
        selectedId: view.call_occurrence_ids[0],
        expandedGroups: new Set(),
        stagedOps: draftOps,
        staleOverlayEntries: overlayData.staleEntries ?? [],
        widgetBindings: overlayData.overlay?.widget_bindings ?? {},
        profile: undefined,
        loading: false,
      });

      disconnectWs = connectSessionWs(snapshot.sessionId, (event) => {
        if (event.sessionId !== get().snapshot?.sessionId) return;
        if (event.type === 'diff_ready') {
          const rev = event.payload as CandidateRevision;
          set((state) => ({
            candidate: rev,
            snapshot: state.snapshot
              ? { ...state.snapshot, revision: rev.revision, sourceDigest: rev.sourceDigest, graphIr: rev.graphIr, verification: rev.verification }
              : state.snapshot,
            mode: 'preview',
          }));
        } else if (event.type === 'revision_updated') {
          const snap = event.payload as Snapshot;
          set({ snapshot: snap, candidate: undefined, stagedOps: [] });
        } else if (event.type === 'staging_updated') {
          const batch = event.payload as StagingBatch;
          if (batch.status === 'draft') set({ stagedOps: batch.intent.staging_ops });
        } else if (event.type === 'overlay_updated') {
          const data = event.payload as OverlayResponse;
          set({ staleOverlayEntries: data?.staleEntries ?? [] });
        }
      });
    } catch (error) {
      if (!controller.signal.aborted) set({ loading: false, error: (error as Error).message });
    }
  },

  async loadSessionById(sessionId) {
    set({ loading: true, error: undefined });
    try {
      const snapshot = await api<Snapshot>(`/sessions/${encodeURIComponent(sessionId)}/snapshot`);
      const view = snapshot.graphIr.views.find((item) => item.kind === 'system_graph') ?? snapshot.graphIr.views[0];
      const [components, latestStaging, overlayData] = await Promise.all([
        api<ComponentCatalog>(`/sessions/${encodeURIComponent(sessionId)}/components`).catch(() => undefined),
        api<StagingBatch | null>(`/sessions/${encodeURIComponent(sessionId)}/staging`).catch(() => null),
        api<OverlayResponse>(`/sessions/${encodeURIComponent(sessionId)}/overlay`).catch(() => ({ overlay: null, staleEntries: [] })),
      ]);
      const draftOps = latestStaging?.status === 'draft' ? latestStaging.intent.staging_ops : [];
      set({
        snapshot,
        components,
        viewId: view.id,
        drillStack: [],
        selectedId: view.call_occurrence_ids[0],
        expandedGroups: new Set(),
        stagedOps: draftOps,
        staleOverlayEntries: overlayData.staleEntries ?? [],
        widgetBindings: overlayData.overlay?.widget_bindings ?? {},
        profile: undefined,
        loading: false,
      });
      disconnectWs?.();
      disconnectWs = connectSessionWs(snapshot.sessionId, (event) => {
        if (event.sessionId !== get().snapshot?.sessionId) return;
        if (event.type === 'diff_ready') {
          const rev = event.payload as CandidateRevision;
          set((state) => ({
            candidate: rev,
            snapshot: state.snapshot
              ? { ...state.snapshot, revision: rev.revision, sourceDigest: rev.sourceDigest, graphIr: rev.graphIr, verification: rev.verification }
              : state.snapshot,
            mode: 'preview',
          }));
        } else if (event.type === 'revision_updated') {
          const snap = event.payload as Snapshot;
          set({ snapshot: snap, candidate: undefined, stagedOps: [] });
        }
      });
    } catch (error) {
      set({ loading: false, error: (error as Error).message });
    }
  },

  async saveViewOverlay() {
    const { snapshot, viewId } = get();
    if (!snapshot) return;
    const view = snapshot.graphIr.views.find((v) => v.id === viewId) ?? snapshot.graphIr.views[0];
    const members = (view?.call_occurrence_ids ?? [])
      .map((id) => snapshot.graphIr.call_occurrences.find((c) => c.id === id))
      .filter((c): c is NonNullable<typeof c> => Boolean(c))
      .slice(0, 8)
      .map((c) => ({ node_id: c.id, ast_hash: c.ast_hash }));
    const overlay = {
      schema_version: 1,
      positions: {},
      semantic_groups: members.length
        ? [{ id: `${view?.id ?? 'default'}_pinned`, label: 'Pinned View Anchor', members }]
        : [],
      widget_bindings: {},
    };
    try {
      const res = await api<OverlayResponse>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/overlay`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...overlay, widget_bindings: get().widgetBindings }),
      });
      set({ staleOverlayEntries: res.staleEntries ?? [] });
      get().notify('Saved model_graph.view.json sidecar');
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  async saveWidgetBinding(nodeId, astHash, widgetId, schema) {
    const { snapshot, widgetBindings } = get();
    if (!snapshot) return;
    const nextBindings = {
      ...widgetBindings,
      [nodeId]: { widget_id: widgetId, ast_hash: astHash, ...(schema ? { schema } : {}) },
    };
    try {
      const current = await api<OverlayResponse>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/overlay`).catch(() => ({ overlay: null, staleEntries: [] }));
      const payload = {
        schema_version: 1,
        positions: current.overlay?.positions ?? {},
        semantic_groups: current.overlay?.semantic_groups ?? [],
        widget_bindings: nextBindings,
      };
      const res = await api<OverlayResponse>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/overlay`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      set({ widgetBindings: nextBindings, staleOverlayEntries: res.staleEntries ?? [] });
      get().notify('Saved custom widget binding to model_graph.view.json');
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  async runProfiler() {
    const { snapshot } = get();
    if (!snapshot) return;
    set({ profiling: true, error: undefined });
    try {
      const res = await api<{ profile: ProfileResult }>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/profile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device: 'auto', warmup: 1, steps: 2 }),
      });
      set({ profiling: false, profile: res.profile, overlay: 'forward_ms' });
      get().notify(`Profiled on ${res.profile.device} · ${res.profile.total_forward_ms.toFixed(2)} ms · peak ${res.profile.peak_memory_mb.toFixed(1)} MB`);
    } catch (error) {
      set({ profiling: false, error: (error as Error).message });
    }
  },

  selectView: (viewId) =>
    set((state) => ({
      viewId,
      drillStack: [],
      expandedGroups: new Set(),
      selectedId: state.snapshot?.graphIr.views.find((view) => view.id === viewId)?.call_occurrence_ids[0],
    })),

  drillInto: (nodeId) =>
    set((state) => ({
      drillStack: [...state.drillStack, nodeId],
      selectedId: undefined,
    })),

  drillUpTo: (index) =>
    set((state) => ({
      drillStack: index < 0 ? [] : state.drillStack.slice(0, index + 1),
      selectedId: undefined,
    })),

  selectNode: (selectedId) => set((state) => (state.selectedId === selectedId ? state : { selectedId })),

  setOverlay: (overlay) => set({ overlay }),

  toggleGroup: (groupId, memberId) =>
    set((state) => {
      const expandedGroups = new Set(state.expandedGroups);
      if (expandedGroups.delete(groupId)) return { expandedGroups, selectedId: groupId };
      expandedGroups.add(groupId);
      return { expandedGroups, selectedId: memberId };
    }),

  setExpandedGroups: (groupIds) => set({ expandedGroups: new Set(groupIds) }),

  stageOp(op) {
    set((state) => {
      const next = [...state.stagedOps];
      if (op.op === 'set_init_kwarg') {
        const idx = next.findIndex((item) => item.op === 'set_init_kwarg' && item.node_id === op.node_id && item.key === op.key);
        if (idx >= 0) {
          next[idx] = op;
          return { stagedOps: next, error: undefined };
        }
      }
      next.push(op);
      return { stagedOps: next, error: undefined };
    });
  },

  removeStagedOp(index) {
    set((state) => ({ stagedOps: state.stagedOps.filter((_, i) => i !== index) }));
  },

  clearStagedOps() {
    set({ stagedOps: [] });
  },

  async applyStaged(warnings = []) {
    const { snapshot, stagedOps } = get();
    if (!snapshot || !stagedOps.length) return;
    set({ applying: true, error: undefined });
    const intent: GraphPatchIntent = {
      intent_id: typeof crypto !== 'undefined' && 'randomUUID' in crypto ? crypto.randomUUID() : `intent-${Date.now()}`,
      base_revision: String(snapshot.revision),
      source_digest: snapshot.sourceDigest,
      mode: 'edit_existing',
      staging_ops: stagedOps,
      frontend_shape_warnings: warnings,
      verify_with: ['analyze_model', 'diff_graphs'],
    };
    try {
      await api<StagingBatch>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/staging`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(intent),
      });
      const candidate = await api<CandidateRevision>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/apply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ intent_id: intent.intent_id }),
      });
      set({
        applying: false,
        candidate,
        snapshot: {
          ...snapshot,
          revision: candidate.revision,
          sourceDigest: candidate.sourceDigest,
          graphIr: candidate.graphIr,
          verification: candidate.verification,
        },
        stagedOps: [],
        mode: 'preview',
      });
      get().notify('FakeTensor Dry Run OK · Visual Diff ready');
    } catch (error) {
      set({ applying: false, error: (error as Error).message });
    }
  },

  async approveCandidate() {
    const { snapshot } = get();
    if (!snapshot) return;
    set({ applying: true, error: undefined });
    try {
      const updated = await api<Snapshot>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/approve`, {
        method: 'POST',
      });
      set({ applying: false, snapshot: updated, candidate: undefined, stagedOps: [] });
      get().notify(`Revision r${updated.revision} approved & committed`);
    } catch (error) {
      set({ applying: false, error: (error as Error).message });
    }
  },

  async rollbackCandidate() {
    const { snapshot } = get();
    if (!snapshot) return;
    set({ applying: true, error: undefined });
    try {
      const updated = await api<Snapshot>(`/sessions/${encodeURIComponent(snapshot.sessionId)}/rollback`, {
        method: 'POST',
      });
      set({ applying: false, snapshot: updated, candidate: undefined, stagedOps: [] });
      get().notify(`Rolled back cleanly to revision r${updated.revision}`);
    } catch (error) {
      set({ applying: false, error: (error as Error).message });
    }
  },
}));
