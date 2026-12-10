import type { GraphDiff, GraphIR, GraphPatchIntent } from '@tensorloom/protocol';

export type VerificationStatus = {
  status: 'unverified' | 'passed' | 'approved' | 'rolled_back' | 'failed';
  diagnostics?: GraphIR['diagnostics'];
};

export type Snapshot = {
  sessionId: string;
  revision: number;
  manifestPath: string;
  graphIr: GraphIR;
  sourceDigest: string;
  verification?: VerificationStatus;
};

export type SourceDiffLine = {
  kind: 'context' | 'add' | 'remove';
  oldLine: number | null;
  newLine: number | null;
  text: string;
};

export type SourceDiff = {
  path: string;
  hunks: { oldStart: number; newStart: number; lines: SourceDiffLine[] }[];
};

export type CandidateRevision = {
  revision: number;
  baseRevision: number | null;
  sourceDigest: string;
  graphIr: GraphIR;
  graphDiff?: GraphDiff;
  sourceDiff?: SourceDiff[];
  verification: VerificationStatus;
  createdAt: string;
};

export type PresetComponent = {
  id: string;
  category: string;
  description: string;
  widgetId: string;
  defaultParams: Record<string, string | number | boolean | readonly number[]>;
};

export type CustomComponent = {
  id: string;
  target: string;
  label: string;
  category: 'custom';
  description: string;
  widgetId: string;
  defaultParams: Record<string, unknown>;
  sourceAnchor?: { file: string; start_line: number; end_line: number };
  astHash?: string;
};

export type ComponentCatalog = {
  presets: PresetComponent[];
  custom: CustomComponent[];
};

export type StagingOp = GraphPatchIntent['staging_ops'][number];

export type StagingBatch = {
  intentId: string;
  sessionId: string;
  baseRevision: string;
  status: string;
  intent: GraphPatchIntent;
  errorMessage?: string | null;
  resultRevision?: number | null;
};

export type SessionEvent = {
  type: 'snapshot' | 'staging_updated' | 'job_status' | 'diff_ready' | 'revision_updated' | 'overlay_updated';
  sessionId: string;
  revision: number;
  payload: unknown;
};

export type StaleOverlayEntry = {
  nodeId: string;
  expectedAstHash: string;
  currentAstHash: string | null;
  reason: 'ast_hash_changed' | 'node_missing';
};

export type OverlayResponse = {
  overlay: {
    schema_version?: number;
    positions?: Record<string, { x: number; y: number }>;
    semantic_groups?: Array<{ id: string; label: string; members: Array<{ node_id: string; ast_hash: string }> }>;
    widget_bindings?: Record<string, { widget_id: string; ast_hash: string; schema?: unknown }>;
  } | null;
  staleEntries: StaleOverlayEntry[];
};

export type ModuleProfile = {
  forward_ms: number;
  memory_mb: number;
  grad_norm: number | null;
};

export type ProfileResult = {
  device: string;
  torch_version: string;
  total_forward_ms: number;
  peak_memory_mb: number;
  modules: Record<string, ModuleProfile>;
};

export type Fixture = { id: string; manifestPath: string };
export type SourceExcerpt = { path: string; startLine: number; endLine: number; lines: string[] };

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => undefined);
    throw new Error(body?.error || `Request failed (${response.status})`);
  }
  return response.json();
}

export function connectSessionWs(sessionId: string, onEvent: (event: SessionEvent) => void): () => void {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${protocol}//${window.location.host}/api/sessions/${encodeURIComponent(sessionId)}/ws`;
  let closed = false;
  let socket: WebSocket | undefined;
  let reconnectTimer: number | undefined;

  const open = () => {
    if (closed) return;
    socket = new WebSocket(url);
    socket.onmessage = (message) => {
      try {
        onEvent(JSON.parse(String(message.data)) as SessionEvent);
      } catch {
        // Ignore malformed messages
      }
    };
    socket.onclose = () => {
      if (!closed) {
        reconnectTimer = window.setTimeout(open, 1500);
      }
    };
  };
  open();

  return () => {
    closed = true;
    if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer);
    socket?.close();
  };
}
