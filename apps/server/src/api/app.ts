import { constants } from 'node:fs';
import { open, readdir, realpath, stat } from 'node:fs/promises';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import cors from '@fastify/cors';
import websocket from '@fastify/websocket';
import { listComponents } from '../catalog/components.js';
import { ApplyCoordinator } from '../coordinator/apply-coordinator.js';
import { CoordinatorError } from '../coordinator/error.js';
import { scaffoldModel, type ScaffoldOptions } from '../coordinator/scaffold.js';
import Fastify from 'fastify';
import { KernelRpcError, LocalStdioKernelClient } from '../kernel-client/stdio-client.js';
import { defaultWorkspaceRoot, SqliteSessionStore } from '../session/sqlite-store.js';
import { loadViewOverlay, saveViewOverlay, staleEntries } from '../session/view-overlay.js';
import { createSystemTelemetry } from '../telemetry/system-telemetry.js';
import { validator, type ViewOverlay } from '@tensorloom/protocol';

const maxSourceBytes = 2 * 1024 * 1024;

function inside(root: string, file: string) {
  const path = relative(root, file);
  return Boolean(path && path !== '..' && !path.startsWith(`..${sep}`) && !isAbsolute(path));
}

interface AppOptions {
  workspaceRoot?: string;
  store?: SqliteSessionStore;
  scaffold?: ScaffoldOptions;
}

export function createApp({ workspaceRoot = defaultWorkspaceRoot,
  store = new SqliteSessionStore(undefined, workspaceRoot), scaffold }: AppOptions = {}) {
  const app = Fastify();
  const kernel = new LocalStdioKernelClient(workspaceRoot);
  const coordinator = new ApplyCoordinator(store, kernel);
  const profiles = new Map<string, unknown>();
  const telemetry = createSystemTelemetry();
  app.addHook('onClose', async () => {
    kernel.close();
    store.close();
  });
  app.setErrorHandler((error, _request, reply) => {
    if (error instanceof CoordinatorError) {
      return reply.code(error.statusCode).send({ error: error.message, code: error.code, details: error.details });
    }
    if (error instanceof KernelRpcError) {
      return reply.code(422).send({ error: typeof error.data === 'string' ? error.data : error.message });
    }
    return reply.send(error);
  });
  app.register(websocket);
  app.register(cors, { origin: /^https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/ });
  app.addHook('onRequest', async (request, reply) => {
    const origin = request.headers.origin;
    if (origin && !/^https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(origin)) {
      return reply.code(403).send({ error: 'Expected a local origin' });
    }
  });

  app.get('/api/health', async (_request, reply) => {
    try {
      return { ok: true, kernel_ping: await kernel.ping() };
    } catch (error) {
      return reply.code(503).send({ ok: false, error: String(error) });
    }
  });

  app.get<{ Querystring: { sessionId?: string } }>('/api/telemetry', async ({ query }) =>
    telemetry(query.sessionId === undefined ? workspaceRoot : coordinator.requireSession(query.sessionId).sourceRoot));

  app.get('/api/fixtures', async () => {
    const root = join(workspaceRoot, 'fixtures', 'models');
    const entries = await readdir(root, { withFileTypes: true });
    const fixtures = await Promise.all(entries.filter((entry) => entry.isDirectory()).map(async ({ name }) => {
      const manifestPath = join(root, name, 'model_graph.yaml');
      const file = await stat(manifestPath).catch(() => undefined);
      return file?.isFile() ? { id: name, manifestPath: relative(workspaceRoot, manifestPath) } : undefined;
    }));
    return fixtures.filter((fixture) => fixture !== undefined).sort((a, b) => a.id.localeCompare(b.id));
  });

  app.post<{ Body: { manifestPath?: unknown } }>('/api/sessions', async (request, reply) => {
    const input = request.body?.manifestPath;
    if (typeof input !== 'string' || !input.trim() || input.includes('\0')) {
      return reply.code(400).send({ error: 'Expected a manifestPath string' });
    }
    const session = await coordinator.inspectModel(workspaceRoot, input);
    return reply.code(201).send(coordinator.sessionSnapshot(session));
  });

  app.post('/api/scaffold', async (request, reply) =>
    reply.code(201).send(await scaffoldModel(coordinator, workspaceRoot, request.body, scaffold)));

  type SessionRoute = { Params: { id: string } };
  app.get<SessionRoute>('/api/sessions/:id/snapshot', async ({ params }) =>
    coordinator.sessionSnapshot(coordinator.requireSession(params.id)));
  app.get<SessionRoute>('/api/sessions/:id/overlay', async ({ params }) => {
    const session = coordinator.requireSession(params.id);
    return loadViewOverlay(session.manifestPath, session.graphIr);
  });
  app.post<SessionRoute & { Body?: { device?: string; warmup?: number; steps?: number } }>(
    '/api/sessions/:id/profile', async ({ params, body }) => {
      const session = coordinator.requireSession(params.id);
      const result = await kernel.profileModel(session.manifestPath, body as Parameters<typeof kernel.profileModel>[1] ?? {});
      const { call_occurrences: _callOccurrences, ...profile } = result;
      profiles.set(params.id, profile);
      return { sessionId: params.id, revision: session.revision, profile };
    },
  );
  app.put<SessionRoute & { Body: unknown }>('/api/sessions/:id/overlay', async ({ params, body }, reply) => {
    const session = coordinator.requireSession(params.id);
    const validate = validator('view-overlay');
    if (!validate(body)) return reply.code(400).send({ error: 'Invalid view overlay' });
    const overlay = await saveViewOverlay(session.manifestPath, body as ViewOverlay);
    const result = { overlay, staleEntries: staleEntries(overlay, session.graphIr) };
    store.publish({ type: 'overlay_updated', sessionId: session.sessionId, revision: session.revision, payload: result });
    return result;
  });
  app.get<SessionRoute>('/api/sessions/:id/components', async ({ params }) =>
    listComponents(coordinator.requireSession(params.id).graphIr));
  app.get<SessionRoute>('/api/sessions/:id/staging', async ({ params }) => {
    coordinator.requireSession(params.id);
    return store.getLatestStagingBatch(params.id) ?? null;
  });
  app.put<SessionRoute>('/api/sessions/:id/staging', async ({ params, body }) => coordinator.stage(params.id, body));
  app.post<SessionRoute & { Body?: { intentId?: unknown; intent_id?: unknown } }>('/api/sessions/:id/apply', async ({ params, body }) => {
    const intentId = body?.intentId ?? body?.intent_id;
    if (intentId !== undefined && (typeof intentId !== 'string' || !intentId)) {
      throw new CoordinatorError(400, 'INVALID_INTENT_ID', 'Expected an intent ID string');
    }
    return coordinator.apply(params.id, intentId);
  });
  app.post<SessionRoute>('/api/sessions/:id/approve', async ({ params }) => coordinator.approveRevision(params.id));
  app.post<SessionRoute>('/api/sessions/:id/autofix', async ({ params, body }, reply) => {
    const result = await coordinator.autofix(params.id, body);
    return reply.code(result.status === 'failed' ? 422 : 200).send(result);
  });
  app.post<SessionRoute>('/api/sessions/:id/rollback', async ({ params }) => coordinator.rollbackRevision(params.id));

  app.register(async (routes) => {
    routes.get<SessionRoute>('/api/sessions/:id/ws', {
      websocket: true,
      preValidation: async ({ params }) => { coordinator.requireSession(params.id); },
    }, (socket, { params: { id } }) => {
      const initial = store.transaction(() => ({
        cursor: store.eventCursor(), payload: coordinator.sessionSnapshot(coordinator.requireSession(id)),
      }));
      socket.send(JSON.stringify({ type: 'snapshot', sessionId: id, revision: initial.payload.revision, payload: initial.payload }));
      let cursor = initial.cursor;
      const polling = setInterval(() => {
        if (socket.readyState !== socket.OPEN) return;
        for (const item of store.eventsAfter(cursor)) {
          cursor = item.id;
          if (item.event.sessionId === id) {
            if (socket.bufferedAmount > 8 * 1024 * 1024) {
              socket.close(1013, 'Reconnect to synchronize');
              return;
            }
            socket.send(JSON.stringify(item.event));
          }
        }
      }, 40);
      socket.once('close', () => clearInterval(polling));
      socket.on('error', () => socket.terminate());
    });
  });

  app.get<{ Params: { id: string }; Querystring: { path?: string; start?: string; end?: string } }>(
    '/api/sessions/:id/source', async (request, reply) => {
      const session = store.getSession(request.params.id);
      if (!session) return reply.code(404).send({ error: 'Session not found' });
      const { path, start, end } = request.query;
      const first = Number(start);
      const last = Number(end);
      if (typeof path !== 'string' || !path || path.includes('\0') ||
          typeof start !== 'string' || typeof end !== 'string' || !/^\d+$/.test(start) || !/^\d+$/.test(end) ||
          !Number.isSafeInteger(first) || !Number.isSafeInteger(last) || first < 1 || last < first) {
        return reply.code(400).send({ error: 'Expected a path and a valid 1-based line range' });
      }
      const root = session.sourceRoot;
      const candidate = resolve(root, path);
      if (!inside(root, candidate)) return reply.code(403).send({ error: 'Source path is outside the manifest root' });
      try {
        const canonical = await realpath(candidate);
        if (!inside(root, canonical)) return reply.code(403).send({ error: 'Source path is outside the manifest root' });
        const file = await open(canonical, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
        try {
          // Verify the opened descriptor before reading in case a parent directory changed.
          if (process.platform === 'linux' && !inside(root, await realpath(`/proc/self/fd/${file.fd}`))) {
            return reply.code(403).send({ error: 'Source path is outside the manifest root' });
          }
          const metadata = await file.stat();
          if (!metadata.isFile()) return reply.code(404).send({ error: 'Source file not found' });
          if (metadata.size > maxSourceBytes) return reply.code(413).send({ error: 'Source file exceeds 2 MiB' });
          const buffer = Buffer.alloc(metadata.size);
          const { bytesRead } = await file.read(buffer, 0, buffer.length, 0);
          const text = buffer.toString('utf8', 0, bytesRead);
          const lines = text.split(/\r\n|\n|\r/);
          if (lines.at(-1) === '') lines.pop();
          if (first > lines.length) return reply.code(416).send({ error: 'Source range is beyond end of file' });
          const from = Math.max(1, first - 3);
          const to = Math.min(lines.length, last + 3);
          return { path, startLine: from, endLine: to, lines: lines.slice(from - 1, to) };
        } finally {
          await file.close();
        }
      } catch {
        return reply.code(404).send({ error: 'Source file not found' });
      }
    },
  );
  return app;
}
