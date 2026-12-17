import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { LINK_TYPE, stepLabel } from "./TraceLinkGraph.jsx";

const HEIGHT = 112;
const AXIS = 53;
const INSET = 22;
const RANGE_LABEL = 132;
const MAX_ZOOM = 3;

function segmentSize(width, zoom) {
  const available = Math.floor((width - INSET * 2) / 13) + 1;
  const fit = [50, 40, 30, 20, 10, 5].find((size) => size <= available) || 5;
  return Math.max(3, Math.floor(fit / zoom));
}

function layoutRanges(steps, links, size) {
  const locations = new Map();
  const ranges = [];
  steps.forEach((step, index) => {
    const row = Math.floor(index / size);
    if (!ranges[row]) ranges[row] = { steps: [], edges: [], counts: { control: 0, data: 0 } };
    ranges[row].steps.push(step);
    locations.set(step.id, { row, index: index % size, step });
  });
  for (const link of links) {
    const from = locations.get(link.from);
    const to = locations.get(link.to);
    if (!from || !to) continue;
    const cross = from.row !== to.row;
    ranges[from.row].edges.push({ link, from, to, side: cross ? "out" : "both" });
    ranges[from.row].counts[link.kind]++;
    if (cross) {
      ranges[to.row].edges.push({ link, from, to, side: "in" });
      ranges[to.row].counts[link.kind]++;
    }
  }
  return { ranges, locations };
}

function arc(from, to, direction, lane) {
  const distance = Math.abs(to - from);
  const rise = Math.min(28, 10 + distance * 0.18) + lane * 14;
  const y = AXIS + direction * 5;
  const bend = y + direction * rise;
  return ["M", from, y, "C", from, bend, to, bend, to, y].join(" ");
}

function continuation(point, width, direction, side, lane) {
  const inward = point > width - 90 ? -1 : 1;
  const y = AXIS + direction * 5;
  const labelY = AXIS + direction * (18 + lane * 26);
  const end = point + inward * 13;
  const path = side === "out"
    ? ["M", point, y, "Q", point, labelY, end, labelY].join(" ")
    : ["M", end, labelY, "Q", point, labelY, point, y].join(" ");
  return { path, x: end + inward * 7, y: labelY + 4, anchor: inward === 1 ? "start" : "end" };
}

function RangeLink({ edge, xAt, width, markers, active, muted, offset, count, onLink }) {
  const { link, from, to, side } = edge;
  const direction = link.kind === "control" ? -1 : 1;
  const cross = side !== "both";
  const x = xAt(side === "in" ? to.index : from.index);
  const remote = side === "in" ? from.step : to.step;
  const lane = count === 1 ? 0.5 : offset / (count - 1);
  const end = cross ? continuation(x, width, direction, side, lane) : null;
  const path = end?.path || arc(x, xAt(to.index), direction, lane);
  const name = LINK_TYPE[link.kind] + " " + stepLabel(from.step) + " → " + stepLabel(to.step) + ": " + link.label;
  const label = cross ? name + (side === "out" ? " · Outgoing" : " · Incoming") : name;
  return (
    <g className={"trace-overview-link kind-" + link.kind + (active ? " is-selected" : muted ? " is-muted" : "")}
      role="button" tabIndex={0} aria-label={label} aria-pressed={active}
      data-link-id={link.id} data-source={link.from} data-target={link.to} data-kind={link.kind}
      onClick={() => onLink(link.id)} onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onLink(link.id);
        }
      }}>
      <title>{label}</title>
      <path className="trace-overview-stroke" d={path}
        markerEnd={side !== "out" ? "url(#" + markers + "-" + link.kind + ")" : undefined} />
      <path className="trace-overview-hit" d={path} />
      {end && (active || offset < 2) && <text className="trace-overview-cross-label" x={end.x} y={end.y} textAnchor={end.anchor}>
        {side === "out" ? "To " : "From "}{stepLabel(remote)}
      </text>}
    </g>
  );
}

function RangePlot({ range, size, width, markers, connected, center, selected, tabStop, markerRefs, onLink, onStep, onStepKey }) {
  const xAt = (index) => INSET + index * (width - INSET * 2) / (size - 1);
  const selectedPoints = selected ? new Set([selected.from, selected.to]) : new Set();
  const endpointIndexes = range.steps.flatMap((step, index) => selectedPoints.has(step.id) ? [index] : []);
  const focusIndex = range.steps.findIndex((step) => step.id === center);
  const lanes = new Map();
  const edges = range.edges.map((edge) => {
    const points = edge.side === "both" ? [edge.from.index, edge.to.index]
      : [edge.side === "in" ? edge.to.index : edge.from.index];
    const key = [edge.link.kind, edge.side, ...points].join(":");
    const offset = lanes.get(key) || 0;
    lanes.set(key, offset + 1);
    return { edge, offset, key };
  });
  edges.sort((first, second) => Number(first.edge.link.id === selected?.id) - Number(second.edge.link.id === selected?.id));
  return (
    <svg className="trace-range-plot" width={width} height={HEIGHT} viewBox={"0 0 " + width + " " + HEIGHT}
      aria-label={stepLabel(range.steps[0]) + " to " + stepLabel(range.steps.at(-1))}>
      <line className="trace-overview-axis" x1={xAt(0)} x2={xAt(range.steps.length - 1)} y1={AXIS} y2={AXIS} />
      {edges.map(({ edge, offset, key }) => (
        <RangeLink key={edge.link.id} edge={edge} xAt={xAt} width={width} markers={markers}
          active={edge.link.id === selected?.id} muted={Boolean(selected)} offset={offset} count={lanes.get(key)} onLink={onLink} />
      ))}
      {range.steps.map((step, index) => {
        const x = xAt(index);
        const isFocus = step.id === center;
        const isEndpoint = selectedPoints.has(step.id);
        const active = isEndpoint || isFocus;
        const nearEndpoint = endpointIndexes.some((other) => other !== index && Math.abs(xAt(other) - x) < 34);
        const nearFocus = focusIndex >= 0 && focusIndex !== index && Math.abs(xAt(focusIndex) - x) < 34;
        const tick = isEndpoint || (isFocus && !nearEndpoint) ||
          (!active && !nearEndpoint && !nearFocus && (index % 10 === 0 || index === range.steps.length - 1));
        const stagger = isEndpoint && endpointIndexes.some((other) => other < index && x - xAt(other) < 34);
        return (
          <g key={step.id} className={"trace-overview-step" + (connected.has(step.id) ? " is-linked" : "")
            + (isFocus ? " is-focus" : "") + (isEndpoint ? " is-endpoint kind-" + selected.kind : "")}
            role="button" tabIndex={step.id === tabStop ? 0 : -1} aria-current={isFocus ? "step" : undefined}
            aria-label={stepLabel(step) + ": " + step.label}
            onClick={() => onStep(step.id)} onKeyDown={(event) => onStepKey(event, step.id)}
            ref={(element) => {
              if (element) markerRefs.current.set(step.id, element);
              else markerRefs.current.delete(step.id);
            }}>
            <title>{stepLabel(step) + " · " + step.label}</title>
            <circle className="trace-overview-point-hit" cx={x} cy={AXIS} r={6} />
            <circle className="trace-overview-dot" cx={x} cy={AXIS} r={active ? 4.5 : connected.has(step.id) ? 3.2 : 2} />
            {tick && <text className={"trace-overview-tick" + (active ? " is-active" : "")}
              x={x} y={HEIGHT - (stagger ? 6 : 16)} textAnchor="middle">
              {stepLabel(step)}
            </text>}
          </g>
        );
      })}
    </svg>
  );
}

export default function TraceOverview({ steps, links, connected, center, selectedLink, onLink, onStep }) {
  const markers = useId();
  const container = useRef(null);
  const markerRefs = useRef(new Map());
  const lastPosition = useRef(null);
  const [viewport, setViewport] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [tabStop, setTabStop] = useState(center || steps[0]?.id);
  const stacked = viewport < 520;
  const width = Math.max(92, viewport - (stacked ? 0 : RANGE_LABEL));
  const size = segmentSize(width, zoom);
  const { ranges, locations } = useMemo(() => layoutRanges(steps, links, size), [steps, links, size]);
  const selected = links.find((link) => link.id === selectedLink);
  const stepIndex = useMemo(() => new Map(steps.map((step, index) => [step.id, index])), [steps]);

  const revealStep = (id) => {
    const viewport = container.current;
    const row = markerRefs.current.get(id)?.closest("section");
    if (!viewport || !row) return;
    const bounds = viewport.getBoundingClientRect();
    const position = row.getBoundingClientRect();
    if (position.top < bounds.top) viewport.scrollTop += position.top - bounds.top;
    else if (position.bottom > bounds.bottom) viewport.scrollTop += position.bottom - bounds.bottom;
  };

  useEffect(() => {
    const element = container.current;
    const measure = () => setViewport(element.clientWidth);
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    measure();
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    setTabStop(center || steps[0]?.id);
    const position = center + ":" + size;
    if (viewport && lastPosition.current !== position) {
      if (lastPosition.current !== null) revealStep(center);
      lastPosition.current = position;
    }
  }, [center, size, steps, viewport]);

  useEffect(() => {
    if (!selected || !container.current) return;
    const bounds = container.current.getBoundingClientRect();
    const inView = [selected.from, selected.to].some((id) => {
      const marker = markerRefs.current.get(id)?.getBoundingClientRect();
      return marker && marker.top >= bounds.top && marker.top <= bounds.bottom;
    });
    if (!inView) revealStep(selected.from);
  }, [selected]);

  const stepKey = (event, id) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onStep(id);
      return;
    }
    const index = stepIndex.get(id);
    const navigation = { ArrowLeft: index - 1, ArrowRight: index + 1, ArrowUp: index - size,
      ArrowDown: index + size, Home: 0, End: steps.length - 1 };
    const next = navigation[event.key];
    if (next == null || !steps[next]) return;
    event.preventDefault();
    setTabStop(steps[next].id);
    markerRefs.current.get(steps[next].id)?.focus();
  };

  return (
    <div className="trace-overview">
      <div className="row trace-overview-tools" role="group" aria-label="Overview spacing">
        <button type="button" className="small" aria-label="Less spacing" disabled={zoom === 1}
          onClick={() => setZoom(zoom - 1)}>−</button>
        <button type="button" className="small" aria-label="More spacing" disabled={zoom === MAX_ZOOM}
          onClick={() => setZoom(zoom + 1)}>+</button>
        <button type="button" className="small" disabled={zoom === 1} onClick={() => setZoom(1)}>Reset spacing</button>
        <span className="muted">{size} steps per range</span>
      </div>
      <svg className="trace-overview-defs" width="0" height="0" aria-hidden="true">
        <defs>{Object.keys(LINK_TYPE).map((kind) => (
          <marker key={kind} id={markers + "-" + kind}
            markerWidth="7" markerHeight="7" viewBox="0 0 8 8" refX="7" refY="4"
            orient="auto" markerUnits="userSpaceOnUse">
            <path d="M0 0 L8 4 L0 8 Z" className={"trace-arc-arrow kind-" + kind} />
          </marker>
        ))}</defs>
      </svg>
      <div className={"trace-overview-ranges" + (stacked ? " is-stacked" : "")} ref={container}>
        {viewport > 0 && ranges.map((range, row) => {
          const start = stepLabel(range.steps[0]);
          const end = stepLabel(range.steps.at(-1));
          return (
            <section key={range.steps[0].id} className={"trace-range"
              + (locations.get(center)?.row === row ? " is-current" : "")} aria-label={"Steps " + start + "–" + end}>
              <div className="trace-range-meta">
                <strong>{start === end ? start : start + "–" + end}</strong>
                <span title="Links touching this range">{range.counts.control} control · {range.counts.data} data</span>
              </div>
              <RangePlot range={range} size={size} width={width} markers={markers} connected={connected}
                center={center} selected={selected} tabStop={tabStop} markerRefs={markerRefs}
                onLink={onLink} onStep={onStep} onStepKey={stepKey} />
            </section>
          );
        })}
      </div>
    </div>
  );
}
