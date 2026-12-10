import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { z } from 'zod';
import { listComponents } from '../catalog/components.js';
import type { ApplyCoordinator } from '../coordinator/apply-coordinator.js';
import { CoordinatorError } from '../coordinator/error.js';
import { defaultWorkspaceRoot } from '../session/sqlite-store.js';
import { loadViewOverlay } from '../session/view-overlay.js';

export function createMcpServer(coordinator: ApplyCoordinator, workspaceRoot = defaultWorkspaceRoot) {
  const server = new McpServer({ name: 'tensorloom', version: '0.1.0' });
  const inspectorUri = 'ui://tensorloom/inspector';
  server.registerResource('tensorloom-inspector', inspectorUri, { mimeType: 'text/html;profile=mcp-app' }, async (uri) => {
    const path = join(workspaceRoot, 'apps', 'mcp-app', 'dist', 'inspector.html');
    const text = await readFile(path, 'utf8').catch(() => '<!doctype html><html><body><p>TensorLoom MCP App bundle not built yet. Run: npm run build -w @tensorloom/mcp-app</p></body></html>');
    return { contents: [{ uri: uri.href, mimeType: 'text/html;profile=mcp-app', text }] };
  });
  const session_id = z.string().min(1);
  const result = async (action: () => object | Promise<object>) => {
    try {
      const value = await action();
      return { structuredContent: { ...value }, content: [{ type: 'text' as const, text: JSON.stringify(value) }] };
    } catch (error) {
      const text = error instanceof CoordinatorError ? `${error.code}: ${error.message}` : String(error);
      return { isError: true, content: [{ type: 'text' as const, text }] };
    }
  };

  server.registerTool('tl_inspect_model', {
    description: 'Analyze a local manifest with FakeTensor and open or refresh its TensorLoom session.',
    inputSchema: { manifest_path: z.string().min(1) },
    _meta: { ui: { resourceUri: inspectorUri } },
  }, ({ manifest_path }) => result(async () => {
    const session = await coordinator.inspectModel(workspaceRoot, manifest_path, true);
    const { graphIr, revision, sessionId } = session;
    return {
      session_id: sessionId, revision, ir_hash: graphIr.ir_hash, source_digest: coordinator.sessionSnapshot(session).sourceDigest,
      summary: { views: graphIr.views.length, modules: graphIr.module_definitions.length, calls: graphIr.call_occurrences.length,
        edges: graphIr.edges.length, diagnostics: graphIr.diagnostics },
    };
  }));

  server.registerTool('tl_get_staging_intent', {
    description: 'Get the pending patch intent and the base source anchors and AST hashes.', inputSchema: { session_id },
  }, ({ session_id }) => result(() => coordinator.pendingIntent(session_id) ?? { intent: null }));

  server.registerTool('tl_verify_and_diff', {
    description: 'Verify edits already made on disk and save a candidate revision and graph diff.',
    inputSchema: { session_id, intent_id: z.string().min(1).optional() },
    _meta: { ui: { resourceUri: inspectorUri } },
  }, ({ session_id, intent_id }) => result(async () => {
    const revision = await coordinator.verifyAndDiff(session_id, intent_id);
    return {
      revision: revision.revision, ir_hash: revision.graphIr.ir_hash, verification: revision.verification,
      summary: revision.graphDiff?.summary, graph_diff: revision.graphDiff,
    };
  }));

  server.registerTool('tl_get_graph_snapshot', {
    description: 'Get the current graph, overlay, and verification state for the embedded inspector.',
    inputSchema: { session_id },
    _meta: { ui: { resourceUri: inspectorUri } },
  }, ({ session_id }) => result(async () => {
    const session = coordinator.requireSession(session_id);
    const revision = coordinator.store.getRevision(session_id, session.revision)!;
    const overlay = await loadViewOverlay(session.manifestPath, session.graphIr);
    return { sessionId: session.sessionId, revision: session.revision, manifestPath: session.manifestPath,
      ir_hash: session.graphIr.ir_hash, graphIr: session.graphIr, overlay: overlay.overlay,
      staleEntries: overlay.staleEntries, verification: revision.verification };
  }));

  server.registerTool('tl_open_studio', {
    description: 'Open the TensorLoom Studio for a session.', inputSchema: { session_id },
  }, ({ session_id }) => result(() => {
    const session = coordinator.requireSession(session_id);
    const studioBaseUrl = process.env.TENSORLOOM_STUDIO_URL || 'http://localhost:5173';
    const url = new URL(studioBaseUrl);
    url.searchParams.set('session', session_id);
    return { sessionId: session.sessionId, revision: session.revision, studioUrl: url.href };
  }));

  server.registerTool('tl_list_components', {
    description: 'List preset components and custom modules from an optional TensorLoom session.',
    inputSchema: { session_id: session_id.optional() },
  }, ({ session_id }) => result(() => listComponents(session_id ? coordinator.requireSession(session_id).graphIr : undefined)));
  return server;
}
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
