import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { ApplyCoordinator } from '../coordinator/apply-coordinator.js';
import { LocalStdioKernelClient } from '../kernel-client/stdio-client.js';
import { defaultWorkspaceRoot, SqliteSessionStore } from '../session/sqlite-store.js';
import { createMcpServer } from './mcp-server.js';

const store = new SqliteSessionStore();
const kernel = new LocalStdioKernelClient(defaultWorkspaceRoot);
const server = createMcpServer(new ApplyCoordinator(store, kernel));
server.server.onclose = () => {
  kernel.close();
  store.close();
};
for (const signal of ['SIGINT', 'SIGTERM'] as const) {
  process.once(signal, () => {
    process.stdin.pause();
    void server.close();
  });
}
try {
  await server.connect(new StdioServerTransport());
} catch (error) {
  console.error(error);
  await server.close();
  process.exitCode = 1;
}
