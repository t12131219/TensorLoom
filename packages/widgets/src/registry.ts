import type { ComponentType } from 'react';
import type { GraphPatchIntent } from '@tensorloom/protocol';

export type WidgetStagingOp = GraphPatchIntent['staging_ops'][number];

export interface WidgetRenderProps {
  nodeId: string;
  moduleKind: string;
  inputShape: number[];
  params: Record<string, unknown>;
  readOnly?: boolean;
  onStageOp: (op: WidgetStagingOp) => void;
}

export interface WidgetRegistryEntry {
  id: string;
  version: string;
  title: string;
  shortLabel: string;
  matchKinds: string[];
  component: ComponentType<WidgetRenderProps>;
}

const registry = new Map<string, WidgetRegistryEntry>();

export function registerWidget(entry: WidgetRegistryEntry) {
  registry.set(entry.id, entry);
}

export function listWidgets(): WidgetRegistryEntry[] {
  return [...registry.values()];
}

export function getWidget(id: string): WidgetRegistryEntry | undefined {
  return registry.get(id);
}

export function matchWidgetForKind(moduleKind: string): WidgetRegistryEntry | undefined {
  const normalized = moduleKind.toLowerCase();
  for (const entry of registry.values()) {
    if (entry.matchKinds.some((kw) => normalized.includes(kw))) {
      return entry;
    }
  }
  return undefined;
}
