import type { GraphIR } from '@tensorloom/protocol';

export interface McpSnapshot {
  sessionId: string;
  revision: number;
  manifestPath: string;
  ir_hash?: string;
  graphIr: GraphIR;
  staleEntries?: Array<{ nodeId: string; reason: string }>;
}

let rpcId = 1;
const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

if (typeof window !== 'undefined') {
  window.addEventListener('message', (event) => {
    const data = event.data;
    if (!data || typeof data !== 'object' || data.jsonrpc !== '2.0') return;
    if (typeof data.id === 'number' && pending.has(data.id)) {
      const entry = pending.get(data.id)!;
      pending.delete(data.id);
      if (data.error) entry.reject(new Error(data.error.message || 'MCP host RPC error'));
      else entry.resolve(data.result);
    }
  });
}

export function isEmbeddedHost(): boolean {
  return typeof window !== 'undefined' && window.parent !== window;
}

export function postHostRpc<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  if (!isEmbeddedHost()) {
    return Promise.reject(new Error('Not running inside an MCP App host iframe'));
  }
  const id = rpcId++;
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      pending.delete(id);
      reject(new Error(`MCP host RPC timeout: ${method}`));
    }, 8000);
    pending.set(id, {
      resolve: (v) => {
        window.clearTimeout(timer);
        resolve(v as T);
      },
      reject: (e) => {
        window.clearTimeout(timer);
        reject(e);
      },
    });
    window.parent.postMessage({ jsonrpc: '2.0', id, method, params }, '*');
  });
}

export async function initializeHost() {
  if (!isEmbeddedHost()) return null;
  try {
    return await postHostRpc<{ theme?: 'dark' | 'light'; toolResult?: { session_id?: string } }>('ui/initialize', {
      appInfo: { name: '@tensorloom/mcp-app', version: '0.1.0' },
      protocolVersion: '2026-01-26',
    });
  } catch {
    return null;
  }
}

export async function callMcpTool<T>(name: string, args: Record<string, unknown>): Promise<T> {
  const res = await postHostRpc<{ structuredContent?: T; content?: Array<{ text?: string }> }>('tools/call', {
    name,
    arguments: args,
  });
  if (res?.structuredContent) return res.structuredContent;
  const text = res?.content?.[0]?.text;
  return text ? (JSON.parse(text) as T) : (res as unknown as T);
}

export async function sendMessageToAgent(text: string): Promise<boolean> {
  if (isEmbeddedHost()) {
    try {
      await postHostRpc('ui/message', { role: 'user', content: [{ type: 'text', text }] });
      return true;
    } catch {
      // fall through to clipboard
    }
  }
  await navigator.clipboard?.writeText(text).catch(() => {});
  return false;
}
