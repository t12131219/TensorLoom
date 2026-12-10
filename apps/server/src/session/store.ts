import type { GraphIR } from '@tensorloom/protocol';

export interface SessionSnapshot {
  readonly sessionId: string;
  readonly manifestPath: string;
  readonly revision: number;
  readonly graphIr: GraphIR;
}

export interface Session extends SessionSnapshot {
  readonly sourceRoot: string;
  readonly runtimeFingerprint: GraphIR['runtime_fingerprint'];
  readonly updatedAt: string;
}

export function snapshot({ sessionId, manifestPath, revision, graphIr }: Session): SessionSnapshot {
  return { sessionId, manifestPath, revision, graphIr };
}
