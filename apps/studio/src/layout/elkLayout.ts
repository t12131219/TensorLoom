import type { GraphIR } from '@tensorloom/protocol';
import ELK, { type ElkExtendedEdge, type ElkNode } from 'elkjs/lib/elk.bundled.js';

const elk = new ELK();
const rootOptions = {
  'elk.algorithm': 'layered',
  'elk.direction': 'DOWN',
  'elk.randomSeed': '1',
  'elk.edgeRouting': 'ORTHOGONAL',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.spacing.nodeNode': '48',
  'elk.layered.spacing.nodeNodeBetweenLayers': '64',
};

const containerOptions = {
  'elk.algorithm': 'layered',
  'elk.direction': 'DOWN',
  'elk.randomSeed': '1',
  'elk.edgeRouting': 'ORTHOGONAL',
  'elk.padding': '[top=52,left=32,bottom=28,right=76]',
  'elk.spacing.nodeNode': '36',
  'elk.layered.spacing.nodeNodeBetweenLayers': '44',
};

type Call = GraphIR['call_occurrences'][number];
type Group = GraphIR['folding_groups'][number];
type Point = { x: number; y: number };
const byId = (a: { id: string }, b: { id: string }) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

export type LayoutNode = {
  id: string;
  position: Point;
  width: number;
  height: number;
  calls: Call[];
  group?: Group;
  parentId?: string;
  isContainer?: boolean;
  isResidual?: boolean;
  canDrill?: boolean;
};

export type LayoutEdge = {
  id: string;
  source: string;
  target: string;
  label?: string;
  labelPosition?: Point;
  routes: Point[][];
  isSkip?: boolean;
};

export function groupsForView(graph: GraphIR, view: GraphIR['views'][number]) {
  const visible = new Set(view.call_occurrence_ids);
  return graph.folding_groups
    .filter((group) => group.node_ids.length > 1 && group.node_ids.every((id) => visible.has(id)))
    .sort(byId);
}

function isDescendantDef(defId: string, ancestorDefId: string): boolean {
  return defId.startsWith(`${ancestorDefId}.`) || defId.startsWith(`${ancestorDefId}/`);
}

function isDirectChildDef(defId: string, parentDefId: string): boolean {
  if (defId.startsWith(`${parentDefId}.`)) {
    const rest = defId.slice(parentDefId.length + 1);
    return rest.length > 0 && !rest.includes('.') && !rest.includes('/');
  }
  if (defId.startsWith(`${parentDefId}/`)) {
    const rest = defId.slice(parentDefId.length + 1);
    return rest.length > 0 && !rest.includes('.') && !rest.includes('/');
  }
  return false;
}

export async function computeDeterministicLayout(
  graph: GraphIR,
  {
    viewId = graph.views[0]?.id,
    expandedGroups = new Set<string>(),
    drillNodeId,
  }: { viewId?: string; expandedGroups?: ReadonlySet<string>; drillNodeId?: string } = {},
) {
  const view = graph.views.find((item) => item.id === viewId);
  if (!view) throw new Error(`Unknown graph view ${viewId}`);
  const visible = new Set(view.call_occurrence_ids);
  const defs = new Map(graph.module_definitions.map((d) => [d.id, d]));
  const calls = graph.call_occurrences.filter((call) => visible.has(call.id)).sort(byId);
  const byCallId = new Map(calls.map((call) => [call.id, call]));

  // Multi-level submodule drill-down: show ONLY the direct children of `drillNodeId`!
  if (drillNodeId) {
    const drillCall = byCallId.get(drillNodeId);
    if (drillCall) {
      const directKids = calls
        .filter((c) => isDirectChildDef(c.module_definition_id, drillCall.module_definition_id))
        .sort(byId);
      if (directKids.length > 0) {
        const kidMapped = new Map<string, string | null>(calls.map(({ id }) => [id, null]));
        const kidNodes: Omit<LayoutNode, 'position'>[] = directKids.map((child) => {
          const kind = defs.get(child.module_definition_id)?.kind ?? '';
          const isResidual = kind === 'ResidualAdd';
          const hasGrandkids = calls.some((c) => isDirectChildDef(c.module_definition_id, child.module_definition_id));
          kidMapped.set(child.id, child.id);
          return {
            id: child.id,
            calls: [child],
            isResidual,
            canDrill: hasGrandkids,
            width: isResidual ? 36 : 236,
            height: isResidual ? 36 : 82,
          };
        });
        for (const call of calls) {
          if (kidMapped.get(call.id)) continue;
          const owner = directKids.find((d) => isDescendantDef(call.module_definition_id, d.module_definition_id));
          if (owner) kidMapped.set(call.id, owner.id);
        }
        const drillEdges: LayoutEdge[] = [];
        const drillElkEdges: ElkExtendedEdge[] = [];
        const seen = new Set<string>();
        for (const edge of [...graph.edges].sort(byId)) {
          const s = kidMapped.get(edge.source.node_id);
          const t = kidMapped.get(edge.target.node_id);
          if (!s || !t || s === t) continue;
          const key = `${s}=>${t}`;
          if (seen.has(key)) continue;
          seen.add(key);
          const tensor = byCallId.get(edge.source.node_id)?.outputs.find(({ port }) => port === edge.source.port);
          const label = tensor && `[${tensor.shape.join(' × ')}] ${tensor.dtype}`;
          drillEdges.push({ id: edge.id, source: s, target: t, label, routes: [] });
          drillElkEdges.push({ id: edge.id, sources: [s], targets: [t] });
        }
        const drillRes = await elk.layout({
          id: 'drill_root',
          layoutOptions: rootOptions,
          children: kidNodes.map(({ id, width, height }) => ({ id, width, height })),
          edges: drillElkEdges,
        });
        const posMap = new Map(drillRes.children?.map(({ id, x = 0, y = 0 }) => [id, { x, y }]));
        return {
          nodes: kidNodes.map((n) => ({ ...n, position: posMap.get(n.id) ?? { x: 0, y: 0 } })),
          edges: drillEdges,
        };
      }
    }
  }
  const mapped = new Map<string, string | null>(calls.map(({ id }) => [id, id]));
  const groups = groupsForView(graph, view);

  const rootNodes: Omit<LayoutNode, 'position'>[] = [];
  const childNodesByContainer = new Map<string, Omit<LayoutNode, 'position'>[]>();
  const containerIds = new Set<string>();

  for (const group of groups) {
    const members = group.node_ids.map((id) => byCallId.get(id));
    if (members.some((call) => !call || mapped.get(call.id) !== call.id)) continue;
    const groupCalls = members.filter((call): call is Call => call !== undefined).sort(byId);

    if (!expandedGroups.has(group.id)) {
      // Folded: collapse all members + all descendants (both '.' and '/') into one ×N node
      for (const call of groupCalls) mapped.set(call.id, group.id);
      for (const call of calls) {
        if (mapped.get(call.id) !== call.id) continue;
        if (groupCalls.some((m) => isDescendantDef(call.module_definition_id, m.module_definition_id))) {
          mapped.set(call.id, group.id);
        }
      }
      rootNodes.push({ id: group.id, group, calls: groupCalls, width: 268, height: 88 });
    } else {
      // Expanded: render a dashed Compound Container wrapping ONLY representative block 0's direct children!
      const rep = groupCalls[0];
      const repDirectChildren = calls
        .filter((c) => isDirectChildDef(c.module_definition_id, rep.module_definition_id))
        .sort(byId);

      if (repDirectChildren.length > 0) {
        containerIds.add(group.id);
        const containerChildren: Omit<LayoutNode, 'position'>[] = [];
        for (const child of repDirectChildren) {
          const kind = defs.get(child.module_definition_id)?.kind ?? '';
          const isResidual = kind === 'ResidualAdd';
          const canDrill = calls.some((c) => isDirectChildDef(c.module_definition_id, child.module_definition_id));
          containerChildren.push({
            id: child.id,
            calls: [child],
            parentId: group.id,
            isResidual,
            canDrill,
            width: isResidual ? 36 : 236,
            height: isResidual ? 36 : 78,
          });
          mapped.set(child.id, child.id);
        }
        // Map deeper grandchildren inside rep to their direct child owner
        for (const call of calls) {
          if (call.id === rep.id) continue;
          if (isDescendantDef(call.module_definition_id, rep.module_definition_id) && !repDirectChildren.some((d) => d.id === call.id)) {
            const owner = repDirectChildren.find((d) => isDescendantDef(call.module_definition_id, d.module_definition_id));
            mapped.set(call.id, owner ? owner.id : null);
          }
        }
        // Representative block wrapper call itself & duplicate blocks 1..N are bridged out cleanly:
        // Incoming edges to rep go to first direct child; outgoing edges from last block go from last direct child!
        const lastRepChild =
          repDirectChildren.filter((c) => defs.get(c.module_definition_id)?.kind === 'ResidualAdd').at(-1) ??
          repDirectChildren.at(-1)!;
        mapped.set(rep.id, null);
        for (let i = 1; i < groupCalls.length; i++) {
          const dup = groupCalls[i];
          const isLastBlock = i === groupCalls.length - 1;
          mapped.set(dup.id, isLastBlock ? lastRepChild.id : null);
          for (const call of calls) {
            if (isDescendantDef(call.module_definition_id, dup.module_definition_id)) {
              mapped.set(call.id, isLastBlock ? lastRepChild.id : null);
            }
          }
        }
        childNodesByContainer.set(group.id, containerChildren);
        rootNodes.push({ id: group.id, group, calls: groupCalls, isContainer: true, width: 320, height: 240 });
      } else {
        // Fallback if repeated module has no sub-children (leaf ModuleList): show members directly
        for (const call of groupCalls) {
          rootNodes.push({ id: call.id, calls: [call], width: 236, height: 82 });
        }
      }
    }
  }

  for (const call of calls) {
    if (mapped.get(call.id) === call.id && !rootNodes.some((n) => n.id === call.id)) {
      const inContainer = [...childNodesByContainer.values()].some((arr) => arr.some((n) => n.id === call.id));
      if (!inContainer) {
        const kind = defs.get(call.module_definition_id)?.kind ?? '';
        const isResidual = kind === 'ResidualAdd';
        rootNodes.push({
          id: call.id,
          calls: [call],
          isResidual,
          width: isResidual ? 36 : 236,
          height: isResidual ? 36 : 82,
        });
      }
    }
  }
  rootNodes.sort(byId);

  const visibleNodeIds = new Set<string>([
    ...rootNodes.map((n) => n.id),
    ...[...childNodesByContainer.values()].flatMap((arr) => arr.map((n) => n.id)),
  ]);

  const edges: LayoutEdge[] = [];
  const elkEdges: ElkExtendedEdge[] = [];
  const seenEdgePairs = new Map<string, number>();

  const parentByNode = new Map<string, string>();
  for (const [cid, arr] of childNodesByContainer.entries()) {
    for (const child of arr) parentByNode.set(child.id, cid);
  }

  for (const edge of [...graph.edges].sort(byId)) {
    const source = mapped.get(edge.source.node_id);
    const target = mapped.get(edge.target.node_id);
    if (!source || !target || source === target) continue;
    if (!visibleNodeIds.has(source) || !visibleNodeIds.has(target)) continue;
    if (containerIds.has(source) || containerIds.has(target)) continue;

    const srcCall = byCallId.get(edge.source.node_id);
    const tgtCall = byCallId.get(edge.target.node_id);
    const tensor =
      srcCall?.outputs.find(({ port }) => port === edge.source.port) ??
      tgtCall?.inputs.find(({ port }) => port === edge.target.port);
    const targetDef = byCallId.get(target) ? defs.get(byCallId.get(target)!.module_definition_id) : undefined;
    const isSkip = targetDef?.kind === 'ResidualAdd' && edge.target.port === 'args/0';

    // Keep container internals crisp: omit redundant edge labels when both ends live inside the same container
    // and the tensor shape is already displayed on every node card.
    const sameContainer = Boolean(parentByNode.get(source) && parentByNode.get(source) === parentByNode.get(target));
    const label = isSkip || sameContainer ? undefined : tensor && `[${tensor.shape.join(' × ')}] ${tensor.dtype}`;

    // Strict deduplication per (source, target) pair so multi-arg calls like attention(h, h, h) never emit double arrows!
    const pairKey = `${source}=>${target}`;
    const existingIdx = seenEdgePairs.get(pairKey);
    if (existingIdx !== undefined) {
      if (!edges[existingIdx].label && label) edges[existingIdx].label = label;
      if (isSkip) edges[existingIdx].isSkip = true;
      continue;
    }
    seenEdgePairs.set(pairKey, edges.length);

    edges.push({ id: edge.id, source, target, label, isSkip, routes: [] });
    elkEdges.push({
      id: edge.id,
      sources: [source],
      targets: [target],
      labels: label ? [{ text: label, width: label.length * 6.8 + 14, height: 19 }] : [],
    });
  }

  if (!rootNodes.length) return { nodes: [], edges: [] };

  const elkChildren: ElkNode[] = rootNodes.map((node) => {
    const nested = childNodesByContainer.get(node.id);
    if (nested) {
      return {
        id: node.id,
        layoutOptions: containerOptions,
        children: nested.map(({ id, width, height }) => ({ id, width, height })),
      };
    }
    return { id: node.id, width: node.width, height: node.height };
  });

  const effectiveRootOptions =
    view.kind === 'system_graph'
      ? { ...rootOptions, 'elk.direction': 'RIGHT', 'elk.spacing.nodeNode': '64', 'elk.layered.spacing.nodeNodeBetweenLayers': '96' }
      : rootOptions;

  const result = await elk.layout({
    id: 'root',
    layoutOptions: effectiveRootOptions,
    children: elkChildren,
    edges: elkEdges,
  });

  const laidOutNodes: LayoutNode[] = [];
  const rootById = new Map(rootNodes.map((n) => [n.id, n]));
  const childById = new Map(
    [...childNodesByContainer.values()].flatMap((arr) => arr.map((n) => [n.id, n] as const)),
  );
  const absOffsets = new Map<string, Point>();

  for (const elkNode of result.children ?? []) {
    const meta = rootById.get(elkNode.id);
    if (!meta) continue;
    const pos = { x: elkNode.x ?? 0, y: elkNode.y ?? 0 };
    absOffsets.set(elkNode.id, pos);
    laidOutNodes.push({
      ...meta,
      position: pos,
      width: elkNode.width ?? meta.width,
      height: elkNode.height ?? meta.height,
    });
    for (const childElk of elkNode.children ?? []) {
      const childMeta = childById.get(childElk.id);
      if (!childMeta) continue;
      laidOutNodes.push({
        ...childMeta,
        position: { x: childElk.x ?? 0, y: childElk.y ?? 0 },
        width: childElk.width ?? childMeta.width,
        height: childElk.height ?? childMeta.height,
      });
    }
  }

  const routed = new Map<string, { edge: ElkExtendedEdge; offset: Point }>();
  for (const e of result.edges ?? []) routed.set(e.id, { edge: e, offset: { x: 0, y: 0 } });
  for (const elkNode of result.children ?? []) {
    const offset = absOffsets.get(elkNode.id) ?? { x: 0, y: 0 };
    for (const e of elkNode.edges ?? []) routed.set(e.id, { edge: e, offset });
  }

  return {
    nodes: laidOutNodes,
    edges: edges.map((edge) => {
      const entry = routed.get(edge.id);
      const layout = entry?.edge;
      const ox = entry?.offset.x ?? 0;
      const oy = entry?.offset.y ?? 0;
      const label = layout?.labels?.[0];
      return {
        ...edge,
        routes:
          layout?.sections?.map(({ startPoint, bendPoints = [], endPoint }) =>
            [startPoint, ...bendPoints, endPoint].map((pt) => ({ x: pt.x + ox, y: pt.y + oy })),
          ) ?? [],
        labelPosition:
          label?.x !== undefined && label.y !== undefined
            ? { x: label.x + ox + (label.width ?? 0) / 2, y: label.y + oy + (label.height ?? 0) / 2 }
            : undefined,
      };
    }),
  };
}
