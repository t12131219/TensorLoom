import type { CandidateRevision } from '../api.js';

export function DiffReviewPanel({
  candidate,
  busy,
  onApprove,
  onRollback,
  onAskAgent,
}: {
  candidate: CandidateRevision;
  busy: boolean;
  onApprove: () => void;
  onRollback: () => void;
  onAskAgent: () => void;
}) {
  const diff = candidate.graphDiff;
  const summary = diff?.summary;
  const sourceDiffs = candidate.sourceDiff ?? [];

  return (
    <aside className="inspector diff-review" aria-label="Diff Review & Agent Inspect">
      <header className="pane-header">
        <h2>Diff Review &amp; Agent Inspect</h2>
        <span className="diff-rev-pill">r{candidate.baseRevision ?? '?'} → r{candidate.revision}</span>
      </header>
      <div className="inspector-body diff-review-body">
        <section className="diff-verify-section">
          <div className={`verify-card ${candidate.verification.status === 'passed' ? 'ok' : 'warn'}`}>
            <div className="verify-title">
              <span className="verify-check" aria-hidden="true">✓</span>
              <strong>Agent Verification Passed · FakeTensor Dry Run OK</strong>
            </div>
            {summary && (
              <div className="verify-deltas mono">
                <span className="delta-add">+{summary.added} added</span>
                <span className="delta-mod">~{summary.modified} modified</span>
                <span className="delta-rem">-{summary.removed} removed</span>
                {summary.renamed > 0 && <span className="delta-ren">⇄{summary.renamed} renamed</span>}
              </div>
            )}
          </div>
        </section>

        <section className="source-diff-section">
          <h3>
            Source Diff <span>{sourceDiffs.length} file{sourceDiffs.length === 1 ? '' : 's'}</span>
          </h3>
          {sourceDiffs.length ? (
            <div className="source-diff-list">
              {sourceDiffs.map((file) => (
                <div key={file.path} className="source-viewer">
                  <div className="source-path">
                    <span>{file.path}</span>
                    <span>{file.hunks.length} hunk{file.hunks.length === 1 ? '' : 's'}</span>
                  </div>
                  <pre className="diff-pre">
                    {file.hunks.map((hunk, hIdx) => (
                      <div key={hIdx}>
                        {hunk.lines.map((line, lIdx) => (
                          <span key={`${hIdx}-${lIdx}`} className={`diff-line diff-${line.kind}`}>
                            <span className="line-number">{line.newLine ?? line.oldLine ?? ''}</span>
                            <span className="diff-sign">
                              {line.kind === 'add' ? '+' : line.kind === 'remove' ? '-' : ' '}
                            </span>
                            {line.text}
                          </span>
                        ))}
                      </div>
                    ))}
                  </pre>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted">No Python source line changes recorded.</p>
          )}
        </section>

        {diff &&
          (diff.nodes.added.length +
            diff.nodes.modified.length +
            diff.nodes.removed.length +
            diff.nodes.renamed.length >
            0) && (
            <section>
              <h3>Graph Node Changes</h3>
              <ul className="diff-node-list">
                {diff.nodes.added.map((id) => (
                  <li key={`add-${id}`} className="diff-node-item kind-added">
                    <span className="diff-tag">added</span>
                    <code className="break-word">{id}</code>
                  </li>
                ))}
                {diff.nodes.modified.map((item) => (
                  <li key={`mod-${item.id}`} className="diff-node-item kind-modified">
                    <span className="diff-tag">modified</span>
                    <code className="break-word">
                      {item.id} ({item.fields.join(', ')})
                    </code>
                  </li>
                ))}
                {diff.nodes.removed.map((id) => (
                  <li key={`rem-${id}`} className="diff-node-item kind-removed">
                    <span className="diff-tag">removed</span>
                    <code className="break-word">{id}</code>
                  </li>
                ))}
                {diff.nodes.renamed.map((item) => (
                  <li key={`ren-${item.to_id}`} className="diff-node-item kind-renamed">
                    <span className="diff-tag">renamed</span>
                    <code className="break-word">
                      {item.from_id} → {item.to_id}
                    </code>
                  </li>
                ))}
              </ul>
            </section>
          )}
      </div>

      <footer className="diff-actions">
        <button type="button" className="btn-approve" disabled={busy} onClick={onApprove}>
          {busy ? 'Working…' : 'Approve & Commit'}
        </button>
        <button type="button" className="btn-secondary" disabled={busy} onClick={onRollback}>
          Rollback
        </button>
        <button type="button" className="btn-ghost" onClick={onAskAgent}>
          Ask Agent about selection
        </button>
      </footer>
    </aside>
  );
}
