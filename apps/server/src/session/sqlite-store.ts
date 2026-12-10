import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync, type SQLOutputValue } from 'node:sqlite';
import type { GraphDiff, GraphIR } from '@tensorloom/protocol';
import type { PatchIntent } from '../coordinator/intent.js';
import type { SourceDiff, SourceFiles } from '../coordinator/source.js';
import type { Session } from './store.js';

type Row = Record<string, SQLOutputValue>;
export type BatchStatus = 'draft' | 'applying' | 'failed' | 'verified' | 'applied' | 'rolled_back' | 'superseded';
export interface Revision {
  revision: number;
  baseRevision: number | null;
  sourceDigest: string;
  graphIr: GraphIR;
  graphDiff: GraphDiff | null;
  sourceDiff: SourceDiff[];
  verification: { status: 'passed' | 'approved' | 'rolled_back'; diagnostics: GraphIR['diagnostics'] };
  createdAt: string;
}
export interface SessionEvent {
  type: 'snapshot' | 'staging_updated' | 'job_status' | 'diff_ready' | 'revision_updated' | 'overlay_updated';
  sessionId: string;
  revision: number;
  payload: unknown;
}
export interface StagingBatch {
  intentId: string;
  sessionId: string;
  baseRevision: string | null;
  status: BatchStatus;
  intent: PatchIntent;
  errorMessage: string | null;
  resultRevision: number | null;
  createdAt: string;
  updatedAt: string;
}

export const defaultWorkspaceRoot = fileURLToPath(new URL('../../../../', import.meta.url));
const now = () => new Date().toISOString();
function decodeRevision(row: Row): Revision {
  const graphIr: GraphIR = JSON.parse(String(row.graph_ir_json));
  return {
    revision: Number(row.revision), baseRevision: row.base_revision as number | null,
    sourceDigest: String(row.source_digest), graphIr,
    graphDiff: JSON.parse(String(row.diff_json)), sourceDiff: JSON.parse(String(row.source_diff_json)),
    verification: { status: row.verification_status as Revision['verification']['status'], diagnostics: graphIr.diagnostics },
    createdAt: String(row.created_at),
  };
}

export class SqliteSessionStore {
  private readonly db: DatabaseSync;

  constructor(path?: string, workspaceRoot = defaultWorkspaceRoot) {
    path ??= process.env.TENSORLOOM_DB_PATH || '.tensorloom/state.db';
    if (path !== ':memory:') path = resolve(workspaceRoot, path);
    if (path !== ':memory:') mkdirSync(dirname(path), { recursive: true });
    this.db = new DatabaseSync(path);
    this.db.exec(`
      PRAGMA busy_timeout = 5000;
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY, manifest_path TEXT NOT NULL UNIQUE, repo_root TEXT NOT NULL,
        current_revision INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS revisions (
        session_id TEXT NOT NULL REFERENCES sessions(id), revision INTEGER NOT NULL, base_revision INTEGER,
        ir_hash TEXT NOT NULL, source_digest TEXT NOT NULL, graph_ir_json TEXT NOT NULL, diff_json TEXT NOT NULL,
        source_diff_json TEXT NOT NULL, verification_status TEXT NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY (session_id, revision)
      );
      CREATE TABLE IF NOT EXISTS staging_batches (
        intent_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), base_revision TEXT,
        status TEXT NOT NULL, intent_json TEXT NOT NULL, error_message TEXT, result_revision INTEGER,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS staging_session ON staging_batches(session_id);
      CREATE TABLE IF NOT EXISTS rollback_snapshots (
        session_id TEXT NOT NULL REFERENCES sessions(id), revision INTEGER NOT NULL, files_json TEXT NOT NULL,
        PRIMARY KEY (session_id, revision)
      );
      CREATE TABLE IF NOT EXISTS revision_sources (
        session_id TEXT NOT NULL, revision INTEGER NOT NULL, files_json TEXT NOT NULL,
        PRIMARY KEY (session_id, revision), FOREIGN KEY (session_id, revision) REFERENCES revisions(session_id, revision)
      );
      CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), repo_root TEXT NOT NULL,
        intent_id TEXT REFERENCES staging_batches(intent_id), kind TEXT NOT NULL, status TEXT NOT NULL,
        error_message TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS session_events (
        id INTEGER PRIMARY KEY, event_json TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS repo_locks (repo_root TEXT PRIMARY KEY, pid INTEGER NOT NULL);
    `);
  }

  close() { this.db.close(); }

  transaction<T>(action: () => T): T {
    this.db.exec('BEGIN IMMEDIATE');
    try {
      const result = action();
      this.db.exec('COMMIT');
      return result;
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
  }

  createSession(session: Session, sourceDigest: string, files: SourceFiles) {
    this.transaction(() => {
      this.db.prepare('INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)').run(
        session.sessionId, session.manifestPath, session.sourceRoot, session.revision, session.updatedAt, session.updatedAt);
      this.saveRevision(session.sessionId, {
        revision: session.revision, baseRevision: null, sourceDigest, graphIr: session.graphIr,
        graphDiff: null, sourceDiff: [], verification: { status: 'approved', diagnostics: session.graphIr.diagnostics },
        createdAt: session.updatedAt,
      }, files);
    });
    return session;
  }

  getSession(id: string): Session | undefined {
    const row = this.db.prepare(`SELECT s.*, r.graph_ir_json FROM sessions s JOIN revisions r
      ON r.session_id = s.id AND r.revision = s.current_revision WHERE s.id = ?`).get(id);
    if (!row) return;
    const graphIr: GraphIR = JSON.parse(String(row.graph_ir_json));
    return {
      sessionId: id, manifestPath: String(row.manifest_path), sourceRoot: String(row.repo_root),
      revision: Number(row.current_revision), updatedAt: String(row.updated_at), graphIr,
      runtimeFingerprint: graphIr.runtime_fingerprint,
    };
  }

  findSession(manifestPath: string) {
    const row = this.db.prepare('SELECT id FROM sessions WHERE manifest_path = ?').get(manifestPath);
    return row && this.getSession(String(row.id));
  }

  saveRevision(id: string, revision: Revision, files: SourceFiles) {
    this.db.prepare('INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)').run(
      id, revision.revision, revision.baseRevision, revision.graphIr.ir_hash, revision.sourceDigest,
      JSON.stringify(revision.graphIr), JSON.stringify(revision.graphDiff), JSON.stringify(revision.sourceDiff),
      revision.verification.status, revision.createdAt);
    this.db.prepare('INSERT INTO revision_sources VALUES (?, ?, ?)').run(id, revision.revision, JSON.stringify(files));
  }

  getRevision(id: string, revision: number) {
    const row = this.db.prepare('SELECT * FROM revisions WHERE session_id = ? AND revision = ?').get(id, revision);
    return row && decodeRevision(row);
  }

  listRevisions(id: string) {
    return this.db.prepare('SELECT * FROM revisions WHERE session_id = ? ORDER BY revision').all(id).map(decodeRevision);
  }

  nextRevision(id: string) {
    return Number(this.db.prepare('SELECT MAX(revision) AS revision FROM revisions WHERE session_id = ?').get(id)?.revision) + 1;
  }

  updateSessionRevision(id: string, revision: number) {
    this.db.prepare('UPDATE sessions SET current_revision = ?, updated_at = ? WHERE id = ?').run(revision, now(), id);
  }

  setVerificationStatus(id: string, revision: number, status: Revision['verification']['status']) {
    this.db.prepare('UPDATE revisions SET verification_status = ? WHERE session_id = ? AND revision = ?').run(status, id, revision);
  }

  upsertStagingBatch(id: string, intent: PatchIntent) {
    const time = now();
    this.db.prepare(`INSERT INTO staging_batches VALUES (?, ?, ?, 'draft', ?, NULL, NULL, ?, ?)
      ON CONFLICT(intent_id) DO UPDATE SET base_revision = excluded.base_revision, status = 'draft',
      intent_json = excluded.intent_json, error_message = NULL, updated_at = excluded.updated_at
      WHERE session_id = excluded.session_id AND status IN ('draft', 'failed', 'superseded')`).run(
      intent.intent_id, id, intent.base_revision, JSON.stringify(intent), time, time);
    return this.getStagingBatch(intent.intent_id)!;
  }

  private decodeBatch(row: Row): StagingBatch {
    return {
      intentId: String(row.intent_id), sessionId: String(row.session_id), baseRevision: row.base_revision as string | null,
      status: row.status as BatchStatus, intent: JSON.parse(String(row.intent_json)), errorMessage: row.error_message as string | null,
      resultRevision: row.result_revision as number | null, createdAt: String(row.created_at), updatedAt: String(row.updated_at),
    };
  }

  getStagingBatch(intentId: string) {
    const row = this.db.prepare('SELECT * FROM staging_batches WHERE intent_id = ?').get(intentId);
    return row && this.decodeBatch(row);
  }

  getLatestStagingBatch(id: string) {
    const row = this.db.prepare(`SELECT * FROM staging_batches WHERE session_id = ? AND status IN ('draft', 'applying', 'failed', 'verified')
      ORDER BY CASE WHEN status = 'verified' THEN 1 ELSE 0 END, updated_at DESC, rowid DESC LIMIT 1`).get(id);
    return row && this.decodeBatch(row);
  }

  getRevisionBatch(id: string, revision: number) {
    const row = this.db.prepare('SELECT * FROM staging_batches WHERE session_id = ? AND result_revision = ?').get(id, revision);
    return row && this.decodeBatch(row);
  }

  supersedeDrafts(id: string, except: string) {
    this.db.prepare(`UPDATE staging_batches SET status = 'superseded', updated_at = ?
      WHERE session_id = ? AND intent_id <> ? AND status IN ('draft', 'failed')`).run(now(), id, except);
  }

  updateBatch(intentId: string, status: BatchStatus, error: string | null = null, revision: number | null = null) {
    this.db.prepare(`UPDATE staging_batches SET status = ?, error_message = ?, result_revision = ?, updated_at = ?
      WHERE intent_id = ?`).run(status, error, revision, now(), intentId);
  }

  saveRollbackSnapshot(id: string, revision: number, files: SourceFiles) {
    this.db.prepare('INSERT OR REPLACE INTO rollback_snapshots VALUES (?, ?, ?)').run(id, revision, JSON.stringify(files));
  }

  getRollbackSnapshot(id: string, revision: number): SourceFiles | undefined {
    const row = this.db.prepare('SELECT files_json FROM rollback_snapshots WHERE session_id = ? AND revision = ?').get(id, revision);
    return row && JSON.parse(String(row.files_json));
  }

  getRevisionSources(id: string, revision: number): SourceFiles {
    const row = this.db.prepare('SELECT files_json FROM revision_sources WHERE session_id = ? AND revision = ?').get(id, revision);
    if (!row) throw new Error('Revision source snapshot missing');
    return JSON.parse(String(row.files_json));
  }

  claimRepo(root: string) {
    return this.transaction(() => {
      const lock = this.db.prepare('SELECT pid FROM repo_locks WHERE repo_root = ?').get(root);
      if (lock) {
        try {
          process.kill(Number(lock.pid), 0);
          return false;
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== 'ESRCH') throw error;
        }
      }
      this.db.prepare('INSERT OR REPLACE INTO repo_locks VALUES (?, ?)').run(root, process.pid);
      return true;
    });
  }

  releaseRepo(root: string) {
    this.db.prepare('DELETE FROM repo_locks WHERE repo_root = ? AND pid = ?').run(root, process.pid);
  }

  startJob(jobId: string, session: Session, kind: string, intentId: string | null) {
    const time = now();
    this.db.prepare("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, 'running', NULL, ?, ?)").run(
      jobId, session.sessionId, session.sourceRoot, intentId, kind, time, time);
  }

  finishJob(jobId: string, error: string | null) {
    this.db.prepare('UPDATE jobs SET status = ?, error_message = ?, updated_at = ? WHERE id = ?').run(
      error ? 'failed' : 'succeeded', error, now(), jobId);
  }

  publish(event: SessionEvent) {
    this.db.prepare('INSERT INTO session_events(event_json) VALUES (?)').run(JSON.stringify(event));
  }

  eventCursor() {
    return Number(this.db.prepare('SELECT COALESCE(MAX(id), 0) AS id FROM session_events').get()?.id);
  }

  eventsAfter(id: number) {
    return this.db.prepare('SELECT * FROM session_events WHERE id > ? ORDER BY id LIMIT 100').all(id)
      .map((row) => ({ id: Number(row.id), event: JSON.parse(String(row.event_json)) as SessionEvent }));
  }
}
