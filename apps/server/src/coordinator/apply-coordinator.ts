import { randomUUID } from 'node:crypto';
import { realpath, stat } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { GraphIR } from '@tensorloom/protocol';
import { KernelRpcError, type LocalStdioKernelClient } from '../kernel-client/stdio-client.js';
import { type Revision, type SessionEvent, type SqliteSessionStore, type StagingBatch } from '../session/sqlite-store.js';
import { snapshot, type Session } from '../session/store.js';
import { autofixPrompt, autofixRequest, runAutofixAgent } from './autofix-adapter.js';
import { CoordinatorError } from './error.js';
import { patchTargets, validateIntent } from './intent.js';
import { planLocalPatch } from './local-patcher.js';
import { changedFiles, diffSources, readSources, restoreSources, sourceDigest, writeSources, type SourceFiles } from './source.js';

const repoQueue = new Map<string, Promise<unknown>>();
const notFound = (message: string) => new CoordinatorError(404, 'NOT_FOUND', message);
const conflict = (code: string, message: string) => new CoordinatorError(409, code, message);
const errorMessage = (error: unknown) => error instanceof KernelRpcError && typeof error.data === 'string'
  ? error.data : error instanceof Error ? error.message : String(error);

export class ApplyCoordinator {
  constructor(readonly store: SqliteSessionStore, private readonly kernel: LocalStdioKernelClient) {}

  private async locked<T>(root: string, action: () => Promise<T> | T): Promise<T> {
    const prior = repoQueue.get(root);
    const task = (prior ?? Promise.resolve()).catch(() => {}).then(async () => {
      if (!this.store.claimRepo(root)) throw conflict('REPO_BUSY', 'Another TensorLoom process is working on this repository');
      try { return await action(); } finally { this.store.releaseRepo(root); }
    });
    repoQueue.set(root, task);
    try { return await task; } finally { if (repoQueue.get(root) === task) repoQueue.delete(root); }
  }

  requireSession(id: string) {
    const session = this.store.getSession(id);
    if (!session) throw notFound('Session not found');
    return session;
  }

  sessionSnapshot(session: Session) {
    const revision = this.store.getRevision(session.sessionId, session.revision)!;
    return { ...snapshot(session), sourceDigest: revision.sourceDigest, verification: revision.verification };
  }

  private emit(session: Session, type: SessionEvent['type'], payload: unknown, revision = session.revision) {
    this.store.publish({ type, sessionId: session.sessionId, revision, payload });
  }

  async inspectModel(workspaceRoot: string, path: string, refresh = false, requireVerified = false) {
    if (!path.trim() || path.includes('\0')) throw new CoordinatorError(400, 'INVALID_MANIFEST', 'Expected a manifest path');
    const manifest = await realpath(resolve(workspaceRoot, path)).catch(() => undefined);
    if (!manifest || !(await stat(manifest).catch(() => undefined))?.isFile()) throw notFound('Manifest file not found');
    const root = dirname(manifest);
    return this.locked(root, async () => {
      const existing = this.store.findSession(manifest);
      const files = await readSources(root, manifest);
      const digest = sourceDigest(files);
      const base = existing && this.store.getRevision(existing.sessionId, existing.revision)!;
      if (existing && base) {
        const live = await this.kernel.runtimeFingerprint();
        const cached = base.graphIr.runtime_fingerprint;
        const fresh = digest === base.sourceDigest && live?.python === cached.python &&
          live?.torch === cached.torch && live?.capture_backend === cached.capture_backend;
        if (fresh && (!refresh || base.verification.status === 'passed')) {
          await this.assertSourcesUnchanged(root, manifest, files);
          if (requireVerified) this.assertVerified(base.graphIr);
          return existing;
        }
        this.requireApprovedBase(base);
      }
      const graphIr = await this.kernel.analyzeModel(manifest);
      if (requireVerified) this.assertVerified(graphIr);
      await this.assertSourcesUnchanged(root, manifest, files);
      if (existing && base) {
        if (digest !== base.sourceDigest || base.graphIr.ir_hash !== graphIr.ir_hash) {
          if (refresh) {
            this.assertVerified(graphIr);
            await this.saveCandidate(existing, base, this.store.getRevisionSources(existing.sessionId, base.revision), files, graphIr);
          } else {
            this.store.transaction(() => {
              const id = existing.sessionId;
              const revision = this.store.nextRevision(id);
              this.store.saveRevision(id, {
                revision, baseRevision: base.revision, sourceDigest: digest, graphIr, graphDiff: null, sourceDiff: [],
                verification: { status: 'approved', diagnostics: graphIr.diagnostics }, createdAt: new Date().toISOString(),
              }, files);
              this.store.updateSessionRevision(id, revision);
              this.store.supersedeDrafts(id, '');
              this.emit(existing, 'revision_updated', this.sessionSnapshot(this.requireSession(id)), revision);
            });
          }
        }
        return this.requireSession(existing.sessionId);
      }
      const session = {
        sessionId: randomUUID(), revision: 1, manifestPath: manifest, sourceRoot: root, graphIr,
        runtimeFingerprint: graphIr.runtime_fingerprint, updatedAt: new Date().toISOString(),
      };
      return this.store.createSession(session, digest, files);
    });
  }

  async stage(id: string, input: unknown) {
    const intent = validateIntent(input);
    return this.locked(this.requireSession(id).sourceRoot, () => this.store.transaction(() => {
      const session = this.requireSession(id);
      const existing = this.store.getStagingBatch(intent.intent_id);
      if (existing && existing.sessionId !== id) throw conflict('INTENT_ID_IN_USE', 'Intent ID belongs to another session');
      if (existing && ['verified', 'applied', 'rolled_back', 'applying'].includes(existing.status)) return existing;
      const batch = this.store.upsertStagingBatch(id, intent);
      this.store.supersedeDrafts(id, intent.intent_id);
      this.emit(session, 'staging_updated', batch);
      return batch;
    }));
  }

  private requireApprovedBase(base: Revision) {
    if (base.verification.status === 'passed') throw conflict('CANDIDATE_PENDING', 'Approve or roll back the current candidate first');
  }

  private targets(session: Session, base: Revision, batch: StagingBatch) {
    if (batch.baseRevision !== String(session.revision)) {
      throw conflict('STALE_BASE_REVISION', `Expected revision ${session.revision}, received ${batch.baseRevision}`);
    }
    const targets = patchTargets(batch.intent, base.graphIr);
    if (batch.intent.source_digest !== base.sourceDigest) throw conflict('STALE_SOURCE_DIGEST', 'Intent source digest differs from its base revision');
    return targets;
  }

  pendingIntent(id: string) {
    const session = this.requireSession(id);
    const batch = this.store.getLatestStagingBatch(id);
    if (batch?.status !== 'draft' && batch?.status !== 'failed') return null;
    const base = this.store.getRevision(id, session.revision)!;
    return { intent: batch.intent, targets: this.targets(session, base, batch), status: batch.status };
  }

  async apply(id: string, intentId?: string) {
    const command = process.env.TENSORLOOM_AGENT_CMD;
    const batch = this.store.getLatestStagingBatch(id);
    const complex = batch?.sessionId === id && batch.intent.staging_ops.some((op) =>
      op.op === 'add_node' || op.op === 'connect' || op.op === 'disconnect');
    if (command && complex) return this.applyViaAgent(id, intentId, command);
    try {
      return await this.runVerification(id, intentId, true);
    } catch (error) {
      if (!command || !batch || batch.sessionId !== id) throw error;
      return this.applyViaAgent(id, intentId, command);
    }
  }
  verifyAndDiff(id: string, intentId?: string) { return this.runVerification(id, intentId, false); }

  async autofix(id: string, input: unknown) {
    const request = autofixRequest(input);
    const initial = this.requireSession(id);
    const command = process.env.TENSORLOOM_AGENT_CMD;
    if (!command) return { status: 'prompt_ready' as const, prompt: autofixPrompt(initial, request), sessionId: id };

    return this.locked(initial.sourceRoot, async () => {
      const session = this.requireSession(id);
      const { sourceRoot, manifestPath } = session;
      const base = this.store.getRevision(id, session.revision)!;
      this.requireApprovedBase(base);
      const before = await readSources(sourceRoot, manifestPath);
      if (sourceDigest(before) !== base.sourceDigest) {
        throw conflict('STALE_SOURCE_DIGEST', 'Repository sources changed since the base revision');
      }
      this.store.saveRollbackSnapshot(id, this.store.nextRevision(id), before);
      const prompt = autofixPrompt(session, request);
      let previousError: string | null = null;
      let previousDigest: string | null = base.sourceDigest;
      try {
        for (let attempt = 1; attempt <= request.maxRetries; attempt++) {
          const beforeAttempt: string | null = previousDigest;
          const agentError: string | null = await runAutofixAgent(command, { manifestPath, sourceRoot, prompt, attempt, previousError })
            .then(() => null, errorMessage);
          let verified;
          try {
            previousDigest = null;
            const files = await readSources(sourceRoot, manifestPath);
            previousDigest = sourceDigest(files);
            if (agentError !== null) {
              previousError = agentError;
              continue;
            }
            if (previousDigest === beforeAttempt || previousDigest === base.sourceDigest) {
              previousError = 'NO_SOURCE_CHANGES: Auto-Fix produced no source edits';
              continue;
            }
            const graphIr = await this.kernel.analyzeModel(manifestPath);
            this.assertVerified(graphIr);
            verified = { files, graphIr };
          } catch (error) {
            previousError = agentError ?? errorMessage(error);
            continue;
          }
          const candidate = await this.saveCandidate(session, base, before, verified.files, verified.graphIr);
          return { status: 'verified' as const, revision: candidate.revision, candidate };
        }
      } catch (error) {
        await this.restoreAutofix(session, before, errorMessage(error));
        throw error;
      }
      const error = previousError ?? 'Auto-Fix verification failed';
      await this.restoreAutofix(session, before, error);
      return { status: 'failed' as const, error, restored: true };
    });
  }

  private async applyViaAgent(id: string, intentId: string | undefined, command: string) {
    return this.locked(this.requireSession(id).sourceRoot, async () => {
      const session = this.requireSession(id);
      const base = this.store.getRevision(id, session.revision)!;
      const batch = intentId === undefined ? this.store.getLatestStagingBatch(id) : this.store.getStagingBatch(intentId);
      if (!batch || batch.sessionId !== id) throw notFound('Staging batch not found');
      this.requireApprovedBase(base);
      const targets = this.targets(session, base, batch);
      const before = await readSources(session.sourceRoot, session.manifestPath);
      if (sourceDigest(before) !== base.sourceDigest) throw conflict('STALE_SOURCE_DIGEST', 'Repository sources changed since the base revision');
      const candidate = this.store.nextRevision(id);
      this.store.saveRollbackSnapshot(id, candidate, before);
      let previousError: string | null = null;
      let previousDigest = base.sourceDigest;
      for (let attempt = 1; attempt <= 3; attempt++) {
        const beforeAttempt = previousDigest;
        const agentError = await runAutofixAgent(command, {
          manifestPath: session.manifestPath,
          sourceRoot: session.sourceRoot,
          attempt,
          previousError,
          prompt: {
            task: 'Apply the supplied GraphPatchIntent by editing model sources. Preserve source anchors and make the model verifiable with FakeTensor.',
            sessionId: id,
            baseRevision: session.revision,
            intent: batch.intent,
            targets,
          },
        }).then(() => null, errorMessage);
        try {
          const files = await readSources(session.sourceRoot, session.manifestPath);
          previousDigest = sourceDigest(files);
          if (agentError) throw new Error(agentError);
          if (previousDigest === beforeAttempt) throw new CoordinatorError(422, 'NO_SOURCE_CHANGES', 'Agent produced no source edits');
          const graphIr = await this.kernel.analyzeModel(session.manifestPath);
          this.assertVerified(graphIr);
          return await this.saveCandidate(session, base, before, files, graphIr, batch);
        } catch (error) {
          previousError = errorMessage(error);
        }
      }
      await this.restoreAutofix(session, before, previousError ?? 'Agent verification failed');
      this.store.updateBatch(batch.intentId, 'failed', previousError);
      throw new CoordinatorError(422, 'AGENT_APPLY_FAILED', previousError ?? 'Agent verification failed');
    });
  }

  private async restoreAutofix(session: Session, before: SourceFiles, error: string) {
    try {
      await restoreSources(session.sourceRoot, session.manifestPath, before);
      await this.assertSourcesUnchanged(session.sourceRoot, session.manifestPath, before);
    } catch (restoreError) {
      throw new CoordinatorError(500, 'RESTORE_FAILED', `${error}. Restoration failed: ${errorMessage(restoreError)}`);
    }
  }

  private async runVerification(id: string, intentId: string | undefined, local: boolean) {
    return this.locked(this.requireSession(id).sourceRoot, async () => {
      const session = this.requireSession(id);
      const base = this.store.getRevision(id, session.revision)!;
      const batch = intentId === undefined ? this.store.getLatestStagingBatch(id) : this.store.getStagingBatch(intentId);
      if ((intentId !== undefined || local) && batch?.sessionId !== id) throw notFound('Staging batch not found');
      if (batch?.resultRevision != null && ['verified', 'applied', 'rolled_back'].includes(batch.status)) {
        return this.store.getRevision(id, batch.resultRevision)!;
      }
      if (!local && !batch && base.verification.status === 'passed') return base;
      const before = this.store.getRevisionSources(id, base.revision);
      const candidate = this.store.nextRevision(id);
      const root = session.sourceRoot;
      let restore: ReturnType<typeof changedFiles> | undefined;
      const jobId = randomUUID();
      this.store.transaction(() => {
        this.store.startJob(jobId, session, local ? 'apply' : 'verify', batch?.intentId ?? null);
        if (batch) this.store.updateBatch(batch.intentId, 'applying');
        this.emit(session, 'job_status', { jobId, intentId: batch?.intentId, status: 'running' });
      });
      try {
        const targets = batch ? this.targets(session, base, batch) : {};
        this.requireApprovedBase(base);
        const onDisk = await readSources(root, session.manifestPath);
        let files = onDisk;
        if (batch && local) {
          const edits = await planLocalPatch(batch.intent, targets, onDisk, before);
          if (sourceDigest(onDisk) !== base.sourceDigest) throw conflict('STALE_SOURCE_DIGEST', 'Repository sources changed since the base revision');
          files = { ...onDisk, ...edits };
        }
        const changes = changedFiles(before, files);
        if (batch && !Object.keys(changes).length) throw new CoordinatorError(422, 'NO_SOURCE_CHANGES', 'Intent produced no source edits');
        this.store.saveRollbackSnapshot(id, candidate, before);
        if (local) {
          await this.assertSourcesUnchanged(root, session.manifestPath, onDisk);
          restore = changedFiles(files, onDisk);
          await writeSources(root, changes);
        }
        const graphIr = await this.kernel.analyzeModel(session.manifestPath);
        this.assertVerified(graphIr);
        await this.assertSourcesUnchanged(root, session.manifestPath, files);
        return await this.saveCandidate(session, base, before, files, graphIr, batch, jobId);
      } catch (error) {
        let failure = error;
        if (restore) {
          try { await writeSources(root, restore); }
          catch (restoreError) {
            failure = new CoordinatorError(500, 'RESTORE_FAILED', `${errorMessage(error)}. Restoration failed: ${errorMessage(restoreError)}`);
          }
        }
        this.finishJob(session, jobId, batch, errorMessage(failure));
        if (failure instanceof KernelRpcError) throw new CoordinatorError(422, 'VERIFICATION_FAILED', errorMessage(failure));
        throw failure;
      }
    });
  }

  private assertVerified(graph: GraphIR) {
    const diagnostics = graph.diagnostics.filter((item) => item.code.startsWith('capture.') || item.severity === 'error');
    if (diagnostics.length) {
      throw new CoordinatorError(422, 'VERIFICATION_FAILED', diagnostics.map((item) => item.message).join('\n'), diagnostics);
    }
  }

  private async assertSourcesUnchanged(root: string, manifest: string, files: SourceFiles) {
    if (sourceDigest(await readSources(root, manifest)) !== sourceDigest(files)) {
      throw conflict('STALE_SOURCE_DIGEST', 'Repository sources changed during the job');
    }
  }

  private finishJob(session: Session, jobId: string, batch: StagingBatch | undefined, error: string | null) {
    this.store.transaction(() => {
      this.store.finishJob(jobId, error);
      if (batch && error) {
        this.store.updateBatch(batch.intentId, 'failed', error);
        this.emit(session, 'staging_updated', this.store.getStagingBatch(batch.intentId));
      }
      this.emit(session, 'job_status', { jobId, intentId: batch?.intentId, status: error ? 'failed' : 'succeeded', error });
    });
  }

  private async saveCandidate(session: Session, base: Revision, before: SourceFiles, files: SourceFiles, graphIr: GraphIR, batch?: StagingBatch, jobId?: string) {
    const graphDiff = await this.kernel.diffGraphs(base.graphIr, graphIr);
    await this.assertSourcesUnchanged(session.sourceRoot, session.manifestPath, files);
    const id = session.sessionId;
    const revision: Revision = {
      revision: this.store.nextRevision(id), baseRevision: base.revision, sourceDigest: sourceDigest(files), graphIr, graphDiff,
      sourceDiff: diffSources(before, files), verification: { status: 'passed', diagnostics: graphIr.diagnostics },
      createdAt: new Date().toISOString(),
    };
    return this.store.transaction(() => {
      if (!jobId) this.store.saveRollbackSnapshot(id, revision.revision, before);
      this.store.saveRevision(id, revision, files);
      this.store.updateSessionRevision(id, revision.revision);
      if (batch) this.store.updateBatch(batch.intentId, 'verified', null, revision.revision);
      if (jobId) {
        this.store.finishJob(jobId, null);
        this.emit(session, 'job_status', { jobId, intentId: batch?.intentId, status: 'succeeded' }, revision.revision);
      }
      this.emit(session, 'diff_ready', revision, revision.revision);
      return revision;
    });
  }

  async approveRevision(id: string) {
    return this.locked(this.requireSession(id).sourceRoot, async () => {
      const session = this.requireSession(id);
      const candidate = this.requireCandidate(session);
      const files = this.store.getRevisionSources(id, candidate.revision);
      await this.assertSourcesUnchanged(session.sourceRoot, session.manifestPath, files);
      return this.store.transaction(() => {
        this.store.setVerificationStatus(id, candidate.revision, 'approved');
        const batch = this.store.getRevisionBatch(id, candidate.revision);
        if (batch) this.store.updateBatch(batch.intentId, 'applied', null, candidate.revision);
        this.store.supersedeDrafts(id, '');
        const result = this.sessionSnapshot(session);
        this.emit(session, 'revision_updated', result);
        return result;
      });
    });
  }

  private requireCandidate(session: Session) {
    const candidate = this.store.getRevision(session.sessionId, session.revision)!;
    if (candidate.verification.status !== 'passed' || candidate.baseRevision === null) {
      throw conflict('NO_CANDIDATE', 'No candidate revision is awaiting review');
    }
    return { ...candidate, baseRevision: candidate.baseRevision };
  }

  async rollbackRevision(id: string) {
    return this.locked(this.requireSession(id).sourceRoot, async () => {
      const session = this.requireSession(id);
      const candidate = this.requireCandidate(session);
      const before = this.store.getRollbackSnapshot(id, candidate.revision);
      if (!before) throw new Error('Rollback snapshot missing');
      const files = this.store.getRevisionSources(id, candidate.revision);
      const base = this.store.getRevision(id, candidate.baseRevision)!;
      const root = session.sourceRoot;
      await this.assertSourcesUnchanged(root, session.manifestPath, files);
      try {
        await writeSources(root, changedFiles(files, before), true);
        const restored = await this.kernel.analyzeModel(session.manifestPath);
        await this.assertSourcesUnchanged(root, session.manifestPath, before);
        if (restored.ir_hash !== base.graphIr.ir_hash) throw conflict('ROLLBACK_GRAPH_MISMATCH', 'Restored graph differs from the base revision');
        return this.store.transaction(() => {
          this.store.setVerificationStatus(id, candidate.revision, 'rolled_back');
          this.store.updateSessionRevision(id, base.revision);
          const batch = this.store.getRevisionBatch(id, candidate.revision);
          if (batch) this.store.updateBatch(batch.intentId, 'rolled_back', null, candidate.revision);
          this.store.supersedeDrafts(id, '');
          const result = this.sessionSnapshot(this.requireSession(id));
          this.emit(session, 'revision_updated', result, result.revision);
          return result;
        });
      } catch (error) {
        await writeSources(root, changedFiles(before, files), true);
        throw error;
      }
    });
  }
}
