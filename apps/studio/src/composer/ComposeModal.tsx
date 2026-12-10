import { useState, type FormEvent } from 'react';
import { api, type Snapshot } from '../api.js';

type DraftBlock = {
  id: string;
  kind: string;
  params: Record<string, unknown>;
};

const starterTemplates: Record<string, { inputShape: number[]; blocks: DraftBlock[] }> = {
  'Conv2d Classifier': {
    inputShape: [2, 3, 16, 16],
    blocks: [
      { id: 'conv1', kind: 'conv2d', params: { in_channels: 3, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 } },
      { id: 'act1', kind: 'relu', params: {} },
      { id: 'conv2', kind: 'conv2d', params: { in_channels: 16, out_channels: 32, kernel_size: 3, stride: 2, padding: 1 } },
      { id: 'flat', kind: 'flatten', params: { start_dim: 1 } },
      { id: 'head', kind: 'linear', params: { in_features: 2048, out_features: 10 } },
    ],
  },
  'MLP Policy Net': {
    inputShape: [4, 32],
    blocks: [
      { id: 'fc1', kind: 'linear', params: { in_features: 32, out_features: 64 } },
      { id: 'norm1', kind: 'rmsnorm', params: { normalized_shape: 64 } },
      { id: 'act1', kind: 'silu', params: {} },
      { id: 'policy_head', kind: 'linear', params: { in_features: 64, out_features: 6 } },
    ],
  },
};

export function ComposeModal({
  onClose,
  onScaffolded,
}: {
  onClose: () => void;
  onScaffolded: (manifestPath: string, snapshot: Snapshot) => void;
}) {
  const [name, setName] = useState('my_custom_net');
  const [template, setTemplate] = useState<string>('Conv2d Classifier');
  const [inputShapeStr, setInputShapeStr] = useState('2, 3, 16, 16');
  const [blocks, setBlocks] = useState<DraftBlock[]>(starterTemplates['Conv2d Classifier'].blocks);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  function pickTemplate(next: string) {
    setTemplate(next);
    const tpl = starterTemplates[next];
    if (tpl) {
      setInputShapeStr(tpl.inputShape.join(', '));
      setBlocks(tpl.blocks.map((b) => ({ ...b, params: { ...b.params } })));
    }
  }

  function addBlock(kind: string) {
    const idx = blocks.length + 1;
    const defaults: Record<string, Record<string, unknown>> = {
      conv2d: { in_channels: 16, out_channels: 16, kernel_size: 3, stride: 1, padding: 1 },
      linear: { in_features: 64, out_features: 64 },
      rmsnorm: { normalized_shape: 64 },
      relu: {},
      silu: {},
      flatten: { start_dim: 1 },
    };
    setBlocks([...blocks, { id: `${kind}_${idx}`, kind, params: defaults[kind] ?? {} }]);
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    const inputShape = inputShapeStr
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0);
    if (!inputShape.length) {
      setError('Enter a valid comma-separated positive integer input shape.');
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      const res = await api<{ session: Snapshot; manifestPath: string }>('/scaffold', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name.trim(), inputShape, blocks }),
      });
      onScaffolded(res.manifestPath, res.session);
      onClose();
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Compose New PyTorch Model">
      <form className="compose-modal" onSubmit={(e) => void submit(e)}>
        <header className="pane-header">
          <h2>Compose New PyTorch Model (From Scratch)</h2>
          <button type="button" className="icon-x" onClick={onClose} aria-label="Close">
            ×
          </button>
        </header>
        <div className="compose-body">
          <div className="compose-row">
            <label>
              Project Name
              <input value={name} onChange={(e) => setName(e.target.value)} required pattern="[a-zA-Z][a-zA-Z0-9_-]*" />
            </label>
            <label>
              Starter Template
              <select value={template} onChange={(e) => pickTemplate(e.target.value)}>
                {Object.keys(starterTemplates).map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Dummy Input Shape
              <input className="mono" value={inputShapeStr} onChange={(e) => setInputShapeStr(e.target.value)} />
            </label>
          </div>

          <div className="compose-blocks-header">
            <h3>Layer Pipeline ({blocks.length} blocks)</h3>
            <div className="compose-add-bar">
              {['conv2d', 'linear', 'rmsnorm', 'relu', 'silu', 'flatten'].map((kind) => (
                <button key={kind} type="button" className="vw-tiny-btn" onClick={() => addBlock(kind)}>
                  + {kind}
                </button>
              ))}
            </div>
          </div>

          <ol className="compose-block-list">
            {blocks.map((block, idx) => (
              <li key={`${block.id}-${idx}`}>
                <span className="mono compose-idx">{idx + 1}.</span>
                <strong className="mono">{block.id}</strong>
                <span className="diff-rev-pill">{block.kind}</span>
                <code className="compose-params">{JSON.stringify(block.params)}</code>
                <button
                  type="button"
                  className="icon-x"
                  onClick={() => setBlocks(blocks.filter((_, i) => i !== idx))}
                  aria-label="Remove block"
                >
                  ×
                </button>
              </li>
            ))}
          </ol>

          {error && <div className="vw-status status-mismatch">⚠ {error}</div>}
        </div>
        <footer className="compose-footer">
          <button type="button" className="btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn-apply-agent" disabled={busy || !blocks.length}>
            {busy ? 'Generating & Verifying with FakeTensor…' : 'Generate PyTorch & Verify'}
          </button>
        </footer>
      </form>
    </div>
  );
}
