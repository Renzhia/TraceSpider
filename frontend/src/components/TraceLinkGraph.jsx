import React, { useEffect, useMemo, useRef, useState } from "react";
import { BaseEdge, EdgeLabelRenderer, Handle, MarkerType, Position } from "@xyflow/react";

export const LINK_TYPE = { control: "Control flow", data: "Data flow" };
const LINK_COLOR = { control: "var(--trace-control)", data: "var(--trace-data)" };
export const ROLE_LABEL = {
  agent: "Agent", tool: "Tool result", context: "Task context", workflow: "Workflow", route: "Routing",
};
const DOT = 54;
const HANDLE = { opacity: 0, minWidth: 0, minHeight: 0, width: 1, height: 1 };

export const stepLabel = (node) => "S" + node.step;

function labelWidth(link) {
  const text = [...link.label].reduce((width, char) => width + (char.charCodeAt(0) > 127 ? 13 : 7), 16);
  return Math.min(210, text + (link.confidence === "inferred" ? 48 : 0));
}

export function neighborhood(trace, center, expanded, filter, { hops = expanded ? 4 : 2, upstream = false } = {}) {
  const limit = expanded ? 24 : 12;
  const incident = new Map(trace.steps.map((node) => [node.id, []]));
  for (const link of trace.links) {
    if (!upstream) incident.get(link.from)?.push(link.to);
    incident.get(link.to)?.push(link.from);
  }
  const around = new Set([center]);
  let frontier = [center];
  let limited = false;
  for (let depth = 0; depth < hops && frontier.length; depth += 1) {
    const next = new Set(frontier.flatMap((node) => incident.get(node) || []).filter((id) => !around.has(id)));
    limited ||= next.size > limit - around.size;
    frontier = [...next].slice(0, limit - around.size);
    frontier.forEach((id) => around.add(id));
  }
  const order = new Map(trace.steps.map((node, index) => [node.id, index]));
  const links = trace.links.filter((link) => around.has(link.from) && around.has(link.to)
    && (hops !== 1 || link.from === center || link.to === center)
    && (filter === "all" || filter === link.kind))
    .sort((a, b) => order.get(a.from) - order.get(b.from) || a.kind.localeCompare(b.kind));
  const visible = new Set([center, ...links.flatMap((link) => [link.from, link.to])]);
  return { nodes: trace.steps.filter((node) => visible.has(node.id)), links, limited };
}

export function TraceStepNode({ data, selected }) {
  const { node, focus, endpoint, direction } = data;
  return (
    <div className={"trace-step" + (focus ? " is-focus" : "") + (selected ? " is-selected" : "")
      + (endpoint ? " trace-endpoint-mark kind-" + endpoint : "")}>
      <Handle type="target" position={Position.Left} style={HANDLE} isConnectable={false} />
      <div className={"trace-step-dot role-" + node.role} aria-hidden="true">{stepLabel(node)}</div>
      <div className="trace-step-caption">
        <strong title={node.label}>{node.label}</strong>
        <span>{direction || (focus ? "Focus" : ROLE_LABEL[node.role] || node.role)}</span>
      </div>
      <Handle type="source" position={Position.Right} style={HANDLE} isConnectable={false} />
    </div>
  );
}

function roundedPath(section) {
  const points = [section.startPoint, ...(section.bendPoints || []), section.endPoint];
  const format = ({ x, y }) => x + " " + y;
  const before = (point, toward) => {
    const length = Math.hypot(toward.x - point.x, toward.y - point.y);
    const ratio = length ? Math.min(0.45, 14 / length) : 0;
    return { x: point.x + (toward.x - point.x) * ratio, y: point.y + (toward.y - point.y) * ratio };
  };
  let path = "M " + format(points[0]);
  for (let i = 1; i < points.length - 1; i += 1) {
    const point = points[i];
    path += " L " + format(before(point, points[i - 1])) + " Q " + format(point) + " " + format(before(point, points[i + 1]));
  }
  return path + " L " + format(points.at(-1));
}

function routedLink(sections, label, parallel, kind, selected) {
  const section = sections[0];
  const position = label && { x: label.x + label.width / 2, y: label.y + label.height / 2 };
  const midpoint = section && {
    x: (section.startPoint.x + section.endPoint.x) / 2,
    y: (section.startPoint.y + section.endPoint.y) / 2,
  };
  if (parallel && sections.length === 1 && !section.bendPoints?.length) {
    const { startPoint: start, endPoint: end } = section;
    const offset = kind === "control" ? -32 : 32;
    const dx = (end.x - start.x) / 3;
    return {
      path: `M ${start.x} ${start.y} C ${start.x + dx} ${start.y + offset}, ${end.x - dx} ${end.y + offset}, ${end.x} ${end.y}`,
      labelPosition: (label || selected) && { x: midpoint.x, y: midpoint.y + offset * 1.04 },
    };
  }
  return { path: sections.map(roundedPath).join(" "),
    labelPosition: position || (selected ? midpoint : null) };
}

function TraceLinkEdge({ id, data, markerEnd, selected, style }) {
  return (
    <>
      <BaseEdge id={id} path={data.path} markerEnd={markerEnd} style={style} interactionWidth={24} />
      {data.labelPosition && (
        <EdgeLabelRenderer>
          <button type="button" className={"trace-edge-label nodrag nopan kind-" + data.link.kind + (selected ? " is-selected" : "")}
            style={{ left: data.labelPosition.x, top: data.labelPosition.y }}
            tabIndex={-1} onClick={() => data.select(id)}>
            {data.link.label}
            {data.link.confidence === "inferred" && <span>Inferred</span>}
          </button>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

export const traceNodeTypes = { traceStep: TraceStepNode };
export const traceEdgeTypes = { traceLink: TraceLinkEdge };

export function useTraceLayout(scope, center, selectLink, selectedLink) {
  const worker = useRef(null);
  const sequence = useRef(0);
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!scope) return;
    worker.current ||= new Worker(new URL("./traceLinkLayout.worker.js", import.meta.url), { type: "module" });
    const workerId = ++sequence.current;
    const current = worker.current;
    current.onmessage = ({ data }) => {
      if (data.id === workerId) setResult({ ...data, scope });
    };
    current.onerror = () => setResult({ error: "Could not start graph layout.", scope });
    current.postMessage({ id: workerId, nodes: scope.nodes.map(({ id }) => ({ id, width: DOT, height: DOT })),
      edges: scope.links.map((link) => ({
        id: link.id, sources: [link.from], targets: [link.to],
        labels: scope.links.length <= 12 || link.from === center || link.to === center ? [{
          text: link.label, width: labelWidth(link), height: 24,
        }] : [],
      })) });
  }, [scope, center]);

  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);

  return useMemo(() => {
    if (!scope || result?.scope !== scope) return { loading: true, nodes: [], edges: [] };
    if (result.error) return { error: result.error, nodes: [], edges: [] };
    const nodes = new Map(scope.nodes.map((node) => [node.id, node]));
    const links = new Map(scope.links.map((link) => [link.id, link]));
    const picked = links.get(selectedLink);
    const pairs = new Map();
    for (const link of scope.links) {
      const pair = link.from + ":" + link.to;
      const kinds = pairs.get(pair) || [];
      kinds.push(link.kind);
      pairs.set(pair, kinds);
    }
    return {
      nodes: (result.graph.children || []).map(({ id, x, y }) => ({
        id, type: "traceStep", position: { x, y }, width: DOT, height: DOT, draggable: false,
        ariaLabel: stepLabel(nodes.get(id)) + " " + nodes.get(id).label,
        data: { node: nodes.get(id), focus: id === center,
          direction: picked?.from === id ? "Source" : picked?.to === id ? "Target" : null,
          endpoint: picked && (picked.from === id || picked.to === id) ? picked.kind : null },
      })),
      edges: (result.graph.edges || []).map(({ id, sections = [], labels = [] }) => {
        const link = links.get(id);
        const source = nodes.get(link.from);
        const target = nodes.get(link.to);
        const selected = id === selectedLink;
        const color = LINK_COLOR[link.kind];
        const kinds = pairs.get(link.from + ":" + link.to);
        const parallel = kinds.length === 2 && kinds[0] !== kinds[1];
        return {
          id, type: "traceLink", source: link.from, target: link.to, selected, zIndex: selected ? 1 : 0,
          ariaLabel: LINK_TYPE[link.kind] + " " + stepLabel(source) + " → " + stepLabel(target) + " " + link.label,
          markerEnd: { type: MarkerType.ArrowClosed, width: 23, height: 23, markerUnits: "userSpaceOnUse", color },
          style: { stroke: color, strokeWidth: "var(--trace-edge-width)", opacity: picked && !selected ? 0.72 : 1,
            strokeDasharray: link.kind === "data" ? "9 5" : undefined },
          data: { ...routedLink(sections, labels[0], parallel, link.kind, selected), link, select: selectLink },
        };
      }),
    };
  }, [scope, result, center, selectLink, selectedLink]);
}
