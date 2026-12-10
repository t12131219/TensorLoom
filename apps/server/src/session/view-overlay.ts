import { lstat, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { validator, type GraphIR, type ViewOverlay } from '@tensorloom/protocol';

const validateOverlay = validator('view-overlay');
export interface StaleOverlayEntry {
  nodeId: string;
  expectedAstHash: string;
  currentAstHash: string | null;
  reason: 'ast_hash_changed' | 'node_missing';
}

function currentHashes(graphIr: GraphIR) {
  const hashes = new Map<string, string>();
  for (const node of [...graphIr.module_definitions, ...graphIr.call_occurrences]) hashes.set(node.id, node.ast_hash);
  return hashes;
}

export function staleEntries(overlay: ViewOverlay, graphIr: GraphIR): StaleOverlayEntry[] {
  const hashes = currentHashes(graphIr);
  const entries: StaleOverlayEntry[] = [];
  for (const group of overlay.semantic_groups) {
    for (const member of group.members) {
      const current = hashes.get(member.node_id) ?? null;
      if (current === null) entries.push({ nodeId: member.node_id, expectedAstHash: member.ast_hash, currentAstHash: null, reason: 'node_missing' });
      else if (current !== member.ast_hash) entries.push({ nodeId: member.node_id, expectedAstHash: member.ast_hash, currentAstHash: current, reason: 'ast_hash_changed' });
    }
  }
  for (const [nodeId, binding] of Object.entries(overlay.widget_bindings ?? {})) {
    const current = hashes.get(nodeId) ?? null;
    if (current === null) entries.push({ nodeId, expectedAstHash: binding.ast_hash, currentAstHash: null, reason: 'node_missing' });
    else if (current !== binding.ast_hash) entries.push({ nodeId, expectedAstHash: binding.ast_hash, currentAstHash: current, reason: 'ast_hash_changed' });
  }
  return entries;
}

export async function loadViewOverlay(manifestPath: string, graphIr: GraphIR) {
  const path = join(dirname(manifestPath), 'model_graph.view.json');
  let overlay: ViewOverlay;
  try {
    overlay = JSON.parse(await readFile(path, 'utf8'));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { overlay: null, staleEntries: [] };
    throw error;
  }
  if (!validateOverlay(overlay)) throw new Error('Invalid view overlay');
  return { overlay, staleEntries: staleEntries(overlay, graphIr) };
}

export async function saveViewOverlay(manifestPath: string, overlay: ViewOverlay) {
  if (!validateOverlay(overlay)) throw new Error('Invalid view overlay');
  const path = join(dirname(manifestPath), 'model_graph.view.json');
  const existing = await lstat(path).catch(() => undefined);
  if (existing?.isSymbolicLink()) throw new Error('Overlay path must not be a symlink');
  const temp = `${path}.${process.pid}.${randomUUID()}.tmp`;
  try {
    await writeFile(temp, `${JSON.stringify(overlay, null, 2)}\n`, { flag: 'wx', mode: 0o600 });
    await rename(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
  return overlay;
}
