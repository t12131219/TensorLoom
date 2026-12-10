import { useCallback, useEffect, useMemo, type CSSProperties } from 'react';
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  getSmoothStepPath,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import type { GraphDiff, GraphIR } from '@tensorloom/protocol';
import type { GraphShapeResult } from '@tensorloom/shape';
import type { PresetComponent, ProfileResult, StagingOp } from '../api.js';
import { type LayoutEdge, type LayoutNode } from '../layout/elkLayout.js';
import type { Theme } from '../store.js';
import { callName, formatMetricValue, inlineParamSummary, metrics, nodeMetric, tensorShape, type Metric } from './model.js';

export type Layout = { nodes: LayoutNode[]; edges: LayoutEdge[] };
type Family = 'attn' | 'conv' | 'linear' | 'norm' | 'embed' | 'act' | 'default';
type DiffKind = 'added' | 'modified' | 'removed' | 'renamed';

type CanvasNode = Node<
  {
    name: string;
    kind: string;
    paramLine?: string;
    family: Family;
    horizontal?: boolean;
    isPortalContainer?: boolean;
    portalTitle?: string;
    shape?: string;
    badge?: string;
    diffKind?: DiffKind;
    shapeStatus?: 'compatible' | 'mismatch' | 'unknown';
    shapeMessage?: string;
    staged?: boolean;
    heat?: number;
    metric?: string;
    toggle?: () => void;
    expanded?: boolean;
  },
  'module' | 'system' | 'opaque' | 'group' | 'container' | 'residual'
>;
type CanvasEdge = Edge<LayoutEdge & { diffKind?: DiffKind; shapeMismatch?: string; onAutoFix?: () => void }, 'routed'>;

function moduleFamily(kind: string): Family {
  const k = kind.toLowerCase();
  if (k.includes('attention') || k.includes('mha') || k.includes('gqa')) return 'attn';
  if (k.includes('conv') || k.includes('pool')) return 'conv';
  if (k.includes('linear') || k.includes('mlp') || k.includes('moe')) return 'linear';
  if (k.includes('norm')) return 'norm';
  if (k.includes('embed')) return 'embed';
  if (k.includes('relu') || k.includes('gelu') || k.includes('silu') || k.includes('tanh') || k.includes('sigmoid'))
    return 'act';
  return 'default';
}

function FitViewOnLayout({ layout, mode }: { layout: Layout; mode: string }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const id = requestAnimationFrame(() => {
      void fitView({ padding: 0.22, maxZoom: 1.15, duration: 220 });
    });
    return () => cancelAnimationFrame(id);
  }, [fitView, layout, mode]);
  return null;
}

const diffLabel: Record<DiffKind, string> = {
  added: '+ ADDED',
  modified: '~ MODIFIED',
  removed: '- REMOVED',
  renamed: '⇄ RENAMED',
};

function GraphNode({ data, type, selected }: NodeProps<CanvasNode>) {
  const diffClass = data.diffKind ? ` diff-${data.diffKind}` : '';
  const stagedClass = data.staged ? ' is-staged' : '';
  const shapeClass = data.shapeStatus === 'mismatch' ? ' shape-mismatch' : '';
  const heatLevel =
    data.heat === undefined
      ? ''
      : data.heat >= 0.72
        ? ' heat-high'
        : data.heat >= 0.38
          ? ' heat-mid'
          : ' heat-low';
  const inPos = data.horizontal ? Position.Left : Position.Top;
  const outPos = data.horizontal ? Position.Right : Position.Bottom;
  return (
    <div
      className={`graph-node ${type} fam-${data.family}${diffClass}${stagedClass}${shapeClass}${heatLevel}${selected ? ' selected' : ''}`}
      style={{ '--heat': data.heat ?? 0 } as CSSProperties}
      title={data.shapeMessage}
    >
      <Handle type="target" position={inPos} isConnectable={true} />
      {type === 'system' && <Handle id="portal-out" type="source" position={Position.Bottom} isConnectable={false} />}
      <div className="node-top">
        <span className="node-icon" aria-hidden="true">
          {type === 'opaque' ? '!' : type === 'group' ? '▤' : type === 'system' ? '◇' : '▦'}
        </span>
        <strong title={data.name}>{data.name}</strong>
        {data.shapeStatus === 'mismatch' ? (
          <span className="shape-err-pill" title={data.shapeMessage}>
            ⚠ SHAPE
          </span>
        ) : data.diffKind ? (
          <span className={`diff-pill diff-pill-${data.diffKind}`}>{diffLabel[data.diffKind]}</span>
        ) : data.staged ? (
          <span className="staged-pill">STAGED</span>
        ) : data.toggle ? (
          <button
            className="node-badge nodrag nopan"
            type="button"
            aria-expanded={data.expanded}
            aria-label={data.expanded ? 'Fold repeated modules' : 'Expand repeated modules'}
            onClick={(event) => {
              event.stopPropagation();
              data.toggle?.();
            }}
          >
            {data.badge}
            {!data.expanded ? ' ▸' : ''}
          </button>
        ) : (
          data.badge && <span className="node-badge">{data.badge}</span>
        )}
      </div>
      <div className="node-kind" title={data.paramLine ?? data.kind}>
        {data.paramLine ? <span className="mono">{data.paramLine}</span> : data.kind}
      </div>
      <div className="node-bottom" title={data.shape}>
        {data.shape ?? '—'}
        {data.metric && <span>{data.metric}</span>}
      </div>
      <Handle type="source" position={outPos} isConnectable={true} />
    </div>
  );
}

function buildSkipPath(sx: number, sy: number, tx: number, ty: number) {
  const dropY = sy + 14;
  const laneX = Math.max(sx, tx) + 142;
  const r = 10;
  return `M ${sx} ${sy} L ${sx} ${dropY - r} Q ${sx} ${dropY} ${sx + r} ${dropY} L ${laneX - r} ${dropY} Q ${laneX} ${dropY} ${laneX} ${dropY + r} L ${laneX} ${ty - r} Q ${laneX} ${ty} ${laneX - r} ${ty} L ${tx} ${ty}`;
}

function buildHorizontalArcPath(sx: number, sy: number, tx: number, ty: number, liftY: number): [string, number, number] {
  const r = 12;
  const topY = Math.min(sy, ty) - liftY;
  const dir = tx >= sx ? 1 : -1;
  const outX = sx + 22;
  const inX = tx - 22;
  const path =
    dir > 0
      ? `M ${sx} ${sy} L ${outX - r} ${sy} Q ${outX} ${sy} ${outX} ${sy - r} L ${outX} ${topY + r} Q ${outX} ${topY} ${outX + r} ${topY} L ${inX - r} ${topY} Q ${inX} ${topY} ${inX} ${topY + r} L ${inX} ${ty - r} Q ${inX} ${ty} ${inX + r} ${ty} L ${tx} ${ty}`
      : `M ${sx} ${sy} L ${outX - r} ${sy} Q ${outX} ${sy} ${outX} ${sy - r} L ${outX} ${topY + r} Q ${outX} ${topY} ${outX - r} ${topY} L ${inX + r} ${topY} Q ${inX} ${topY} ${inX} ${topY + r} L ${inX} ${ty - r} Q ${inX} ${ty} ${inX + r} ${ty} L ${tx} ${ty}`;
  return [path, (sx + tx) / 2, topY];
}

function RoutedEdge(props: EdgeProps<CanvasEdge>) {
  const layout = props.data;
  if (layout?.isPortalBeam) {
    // Draw the signature Concept-3 translucent violet projection cone from selected system node to embedded portal!
    const sx = props.sourceX;
    const sy = props.sourceY;
    const tx = props.targetX;
    const ty = props.targetY;
    const conePath = `M ${sx - 64} ${sy} L ${sx + 64} ${sy} L ${tx + 280} ${ty} L ${tx - 280} ${ty} Z`;
    return (
      <path
        d={conePath}
        fill="url(#tensorloom-portal-cone)"
        stroke="none"
        className="portal-projection-cone"
      />
    );
  }
  const [smoothPath, smoothLabelX, smoothLabelY] = getSmoothStepPath({
    sourceX: props.sourceX,
    sourceY: props.sourceY,
    sourcePosition: props.sourcePosition,
    targetX: props.targetX,
    targetY: props.targetY,
    targetPosition: props.targetPosition,
    borderRadius: 12,
  });
  let path = smoothPath;
  let labelX = smoothLabelX;
  let labelY = smoothLabelY;
  if (layout?.isSkip) {
    path = buildSkipPath(props.sourceX, props.sourceY, props.targetX, props.targetY);
  } else if (layout?.horizontal && Math.abs(props.sourceY - props.targetY) < 24) {
    const dx = props.targetX - props.sourceX;
    if (dx < -40) {
      // Feedback loop (right -> left): arc cleanly above the system row
      const lift = Math.abs(dx) > 450 ? 96 : 62;
      [path, labelX, labelY] = buildHorizontalArcPath(props.sourceX, props.sourceY, props.targetX, props.targetY, lift);
    } else if (dx > 280) {
      // Long forward jump (e.g. Env -> Critic skipping over Actor): arc cleanly above the system row
      [path, labelX, labelY] = buildHorizontalArcPath(props.sourceX, props.sourceY, props.targetX, props.targetY, 128);
    }
  }
  const diffKind = layout?.diffKind;
  return (
    <>
      <BaseEdge
        id={props.id}
        path={path}
        markerEnd={props.markerEnd}
        className={`${layout?.isSkip ? 'edge-skip ' : ''}${diffKind ? `edge-diff-${diffKind}` : ''}`.trim() || undefined}
      />
      {layout?.shapeMismatch ? (
        <EdgeLabelRenderer>
          <button
            type="button"
            className="edge-autofix-pill nodrag nopan"
            style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
            onClick={() => layout.onAutoFix?.()}
            title={layout.shapeMismatch}
          >
            ⚠ Shape Mismatch · Auto-fix via Agent
          </button>
        </EdgeLabelRenderer>
      ) : (
        layout?.label && (
          <EdgeLabelRenderer>
            <span
              className={`tensor-edge${diffKind ? ` edge-label-${diffKind}` : ''}`}
              style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
            >
              {layout.label}
            </span>
          </EdgeLabelRenderer>
        )
      )}
    </>
  );
}

function ContainerNode({ data, selected }: NodeProps<CanvasNode>) {
  if (data.isPortalContainer) {
    return (
      <div className={`graph-portal-container${selected ? ' selected' : ''}`}>
        <Handle id="portal-in" type="target" position={Position.Top} isConnectable={false} />
        <div className="portal-container-header">
          <span>{data.portalTitle ?? data.name}</span>
        </div>
      </div>
    );
  }
  return (
    <div className={`graph-container${selected ? ' selected' : ''}`}>
      <div className="container-header">
        <span className="container-title">
          {data.name} <code>{data.badge}</code>
        </span>
        {data.toggle && (
          <button
            type="button"
            className="node-badge nodrag nopan"
            onClick={(event) => {
              event.stopPropagation();
              data.toggle?.();
            }}
          >
            − Fold
          </button>
        )}
      </div>
    </div>
  );
}

function ResidualNode({ data, selected }: NodeProps<CanvasNode>) {
  return (
    <div className={`graph-residual${selected ? ' selected' : ''}`} title={`Residual Add (${data.shape ?? 'tensor'})`}>
      <Handle type="target" position={Position.Top} isConnectable={true} />
      <Handle id="skip" type="target" position={Position.Right} isConnectable={true} />
      <span aria-hidden="true">+</span>
      <Handle type="source" position={Position.Bottom} isConnectable={true} />
    </div>
  );
}

const nodeTypes = {
  module: GraphNode,
  system: GraphNode,
  opaque: GraphNode,
  group: GraphNode,
  container: ContainerNode,
  residual: ResidualNode,
};
const edgeTypes = { routed: RoutedEdge };

export function GraphCanvas({
  graph,
  view,
  layout,
  theme,
  mode,
  graphDiff,
  shapeResult,
  profile,
  stagedOps,
  selectedId,
  overlay,
  select,
  toggle,
  onDropPreset,
  onConnectEdge,
  onAutoFixEdge,
  onDrillInto,
}: {
  graph: GraphIR;
  view: GraphIR['views'][number];
  layout: Layout;
  theme: Theme;
  mode: string;
  graphDiff?: GraphDiff;
  shapeResult?: GraphShapeResult;
  profile?: ProfileResult;
  stagedOps: StagingOp[];
  selectedId?: string;
  overlay: Metric | '';
  select: (id?: string) => void;
  toggle: (groupId: string, memberId: string) => void;
  onDropPreset?: (preset: PresetComponent) => void;
  onConnectEdge?: (sourceId: string, targetId: string) => void;
  onAutoFixEdge?: (edgeId: string, message: string) => void;
  onDrillInto?: (nodeId: string) => void;
}) {
  const definitions = useMemo(() => new Map(graph.module_definitions.map((def) => [def.id, def])), [graph]);

  const diffNodeMap = useMemo(() => {
    const map = new Map<string, DiffKind>();
    if (!graphDiff) return map;
    for (const id of graphDiff.nodes.added) map.set(id, 'added');
    for (const id of graphDiff.nodes.removed) map.set(id, 'removed');
    for (const item of graphDiff.nodes.modified) map.set(item.id, 'modified');
    for (const item of graphDiff.nodes.renamed) map.set(item.to_id, 'renamed');
    return map;
  }, [graphDiff]);

  const diffEdgeMap = useMemo(() => {
    const map = new Map<string, DiffKind>();
    if (!graphDiff) return map;
    for (const id of graphDiff.edges.added) map.set(id, 'added');
    for (const id of graphDiff.edges.removed) map.set(id, 'removed');
    for (const item of graphDiff.edges.modified) map.set(item.id, 'modified');
    for (const item of graphDiff.edges.renamed) map.set(item.to_id, 'renamed');
    return map;
  }, [graphDiff]);

  const stagedNodeIds = useMemo(() => {
    const set = new Set<string>();
    for (const op of stagedOps) {
      if ('node_id' in op && op.node_id) set.add(op.node_id);
      if (op.op === 'connect') {
        set.add(op.edge.source.node_id);
        set.add(op.edge.target.node_id);
      }
    }
    return set;
  }, [stagedOps]);

  const heatStats = useMemo(() => {
    if (!overlay) return { values: [] as (number | undefined)[], min: 0, max: 0 };
    const values = layout.nodes.map((node) =>
      node.isContainer || node.isResidual ? undefined : nodeMetric(node, definitions, overlay, profile, graph),
    );
    const defined = values.filter((v): v is number => v !== undefined);
    const positive = defined.filter((v) => v > 0);
    const min = defined.some((v) => v === 0) ? 0 : positive.length ? Math.min(...positive) : 0;
    const max = positive.length ? Math.max(...positive) : 0;
    return { values, min, max };
  }, [definitions, graph, layout.nodes, overlay, profile]);

  const nodes = useMemo<CanvasNode[]>(() => {
    const { values, min, max } = heatStats;
    const logMin = Math.log1p(min);
    const logMax = Math.log1p(max);
    const groupMembers = new Map(
      graph.folding_groups.flatMap((group) => group.node_ids.map((id) => [id, group] as const)),
    );
    const rlNames: Record<string, string> = {
      env: 'Environment (Env)',
      actor: 'Actor Policy Net',
      critic: 'Critic Value Net',
    };
    return layout.nodes.map((node, index) => {
      const call = node.calls[0];
      const definition = definitions.get(call.module_definition_id);
      const system = view.kind === 'system_graph' && call.module_definition_id.split('/').length === 2;
      const type = node.isContainer
        ? 'container'
        : node.isResidual
          ? 'residual'
          : node.group
            ? 'group'
            : call.opaque
              ? 'opaque'
              : system
                ? 'system'
                : 'module';
      const rawName = node.group ? definition?.kind.split('.').at(-1) ?? 'Repeated modules' : callName(call);
      const name = system && rlNames[rawName] ? rlNames[rawName] : rawName;
      const paramLine = !node.group && !node.isContainer ? inlineParamSummary(definition?.kind ?? '', definition?.init_kwargs) : undefined;
      const value = values[index];
      const tensor = call.outputs[0] ?? call.inputs[0];
      const group = node.group ?? groupMembers.get(node.id);
      const diffKind =
        diffNodeMap.get(node.id) ??
        node.calls.map((c) => diffNodeMap.get(c.id)).find((k) => k !== undefined);
      const staged = stagedNodeIds.has(node.id) || node.calls.some((c) => stagedNodeIds.has(c.id));
      const shapeInfo = shapeResult?.nodeResults[node.id] ?? shapeResult?.nodeResults[call.id];
      return {
        id: node.id,
        type,
        position: node.position,
        width: node.width,
        height: node.height,
        style: node.isContainer ? { width: node.width, height: node.height } : undefined,
        parentId: node.parentId,
        extent: node.parentId ? ('parent' as const) : undefined,
        selected: node.id === selectedId,
        ariaLabel: name,
        data: {
          name,
          kind: node.group ? 'Repeated block' : definition?.kind ?? 'Unknown module',
          paramLine,
          family: node.group ? 'default' : moduleFamily(definition?.kind ?? ''),
          horizontal: node.horizontal,
          isPortalContainer: node.isPortalContainer,
          portalTitle: node.portalTitle,
          shape: tensor && `${tensorShape(tensor)} ${tensor.dtype}`,
          diffKind,
          shapeStatus: shapeInfo?.status,
          shapeMessage: shapeInfo?.message,
          staged,
          heat:
            value === undefined || !max
              ? undefined
              : value <= 0
                ? 0.08
                : logMax > logMin
                  ? Math.max(0.12, Math.min(1, (Math.log1p(value) - logMin) / (logMax - logMin)))
                  : 1,
          metric: overlay && value !== undefined ? formatMetricValue(overlay, value) : undefined,
          badge: node.group
            ? node.group.label
            : group
              ? '−'
              : call.opaque
                ? 'Opaque'
                : system
                  ? 'System'
                  : undefined,
          expanded: group && !node.group,
          toggle: group && (() => toggle(group.id, call.id)),
        },
      };
    });
  }, [definitions, diffNodeMap, graph, heatStats, layout, overlay, selectedId, shapeResult, stagedNodeIds, toggle, view.kind]);

  const edges = useMemo<CanvasEdge[]>(
    () =>
      layout.edges.map((edge) => {
        const edgeShape = shapeResult?.edgeResults[edge.id];
        const diffKind = edgeShape?.status === 'mismatch' ? 'removed' : diffEdgeMap.get(edge.id);
        const arrowColor =
          diffKind === 'added'
            ? '#34d399'
            : diffKind === 'modified'
              ? '#f59e0b'
              : diffKind === 'removed'
                ? '#f87171'
                : theme === 'light'
                  ? '#64748b'
                  : '#64758b';
        return {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          sourceHandle: edge.isPortalBeam ? 'portal-out' : undefined,
          targetHandle: edge.isPortalBeam ? 'portal-in' : edge.isSkip ? 'skip' : undefined,
          type: 'routed',
          data: {
            ...edge,
            diffKind,
            shapeMismatch: edgeShape?.status === 'mismatch' ? (edgeShape.message ?? 'Incompatible tensor shapes') : undefined,
            onAutoFix: edgeShape?.status === 'mismatch' ? () => onAutoFixEdge?.(edge.id, edgeShape.message ?? 'Shape mismatch') : undefined,
          },
          markerEnd: edge.isPortalBeam ? undefined : { type: MarkerType.ArrowClosed, color: arrowColor, width: 16, height: 16 },
        };
      }),
    [diffEdgeMap, layout, shapeResult, theme],
  );

  const handleConnect = useCallback(
    (conn: Connection) => {
      if (conn.source && conn.target) onConnectEdge?.(conn.source, conn.target);
    },
    [onConnectEdge],
  );

  return (
    <div
      className={`canvas-drop-zone${mode === 'edit' ? ' edit-active' : ''}`}
      onDragOver={(e) => {
        if (mode === 'edit') {
          e.preventDefault();
          e.dataTransfer.dropEffect = 'copy';
        }
      }}
      onDrop={(e) => {
        if (mode !== 'edit') return;
        const raw = e.dataTransfer.getData('application/tensorloom-preset');
        if (!raw) return;
        e.preventDefault();
        try {
          onDropPreset?.(JSON.parse(raw) as PresetComponent);
        } catch {
          // ignore malformed drag payload
        }
      }}
    >
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodeClick={(_event, node) => {
          if (node.data.isPortalContainer) return;
          select(node.id);
        }}
        onNodeDoubleClick={(_event, node) => {
          const found = layout.nodes.find((n) => n.id === node.id);
          if (found?.canDrill) onDrillInto?.(found.calls[0].id);
        }}
        onPaneClick={() => select()}
        onConnect={handleConnect}
        nodesDraggable={mode === 'edit'}
        nodesConnectable={mode === 'edit'}
        edgesFocusable={false}
        fitView
        fitViewOptions={{ padding: 0.22, maxZoom: 1.15 }}
        deleteKeyCode={null}
        minZoom={0.06}
        maxZoom={2}
        colorMode={theme}
        aria-label="Model graph"
      >
        <svg style={{ position: 'absolute', width: 0, height: 0 }} aria-hidden="true">
          <defs>
            <linearGradient id="tensorloom-portal-cone" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#8b7cf6" stopOpacity="0.34" />
              <stop offset="100%" stopColor="#8b7cf6" stopOpacity="0.03" />
            </linearGradient>
          </defs>
        </svg>
        <Background
          variant={BackgroundVariant.Dots}
          gap={20}
          size={1.25}
          color={theme === 'light' ? '#cbd5e1' : '#2a3142'}
        />
        <Controls position="bottom-left" showInteractive={false} />
        <FitViewOnLayout layout={layout} mode={mode} />
      </ReactFlow>
      {overlay && (
        <div className="heat-legend" aria-label={`${metrics[overlay]} heatmap, low to high`}>
          <div className="heat-legend-top">
            <span className="heat-legend-title">{metrics[overlay]} Heatmap:</span>
            <span>Low</span>
            <span className="heat-legend-dash" />
            <span>High</span>
          </div>
          <div className="heat-legend-bar" />
          <div className="heat-legend-scale mono">
            <span>{heatStats.max > 0 ? formatMetricValue(overlay, heatStats.min) : '0'}</span>
            <span>{heatStats.max > 0 ? formatMetricValue(overlay, heatStats.max) : '—'}</span>
          </div>
        </div>
      )}
    </div>
  );
}
