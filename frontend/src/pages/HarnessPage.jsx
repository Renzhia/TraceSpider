import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Controls, getViewportForBounds, ReactFlow } from "@xyflow/react";
import { api, displayTraceName } from "../api.js";
import {
  LINK_TYPE, ROLE_LABEL, stepLabel, traceEdgeTypes, traceNodeTypes, neighborhood, useTraceLayout,
} from "../components/TraceLinkGraph.jsx";
import TraceOverview from "../components/TraceOverview.jsx";
import TraceInferenceStatus, { useTraceInference } from "../components/TraceInference.jsx";
import { Badge, ErrorBox, Tabs } from "../components/ui.jsx";

const FILTERS = [{ id: "all", label: "All" }, ...Object.entries(LINK_TYPE).map(([id, label]) => ({ id, label }))];
const VIEWS = [{ key: "overview", label: "Overview" }, { key: "focus", label: "Focus" }];
const SOURCES = [{ id: "longtraj", label: "LongTraj" }, { id: "rules", label: "Rule-based" },
  { id: "model", label: "Model-inferred" }];
const FIELD_LABEL = { input: "Request", output: "Response", agent: "Agent label", metadata: "Run metadata" };
const TRACE_MIN_ZOOM = 0.03;
const TRACE_FIT = { padding: { x: "7%", top: "7%", bottom: "17%" }, maxZoom: 1.4 };

function runUrl(runId, node, counts) {
  return "#/runs/" + runId + (counts.get(node.step) > 1
    ? "?span=" + encodeURIComponent(node.span_id) : "?step=" + node.step);
}

function TraceEndpoint({ name, node, runId, counts }) {
  return <div className="trace-endpoint">
    <span className="muted">{name}</span>
    <a href={runUrl(runId, node, counts)}><strong>{stepLabel(node)}</strong> {node.label} ↗</a>
  </div>;
}

function Evidence({ title, text }) {
  return <div className="trace-evidence">
    <h3>{title}</h3>
    {text ? <blockquote>{text}</blockquote> : <p className="muted">Not recorded</p>}
  </div>;
}

function RelationshipEvidence({ relationship, title, index, runId }) {
  const anchor = relationship.implementation_anchor;
  const showFields = relationship.evidence.some((item) => item.field !== "output");
  return <>
    <div className="trace-evidence">
      <h3>{title}</h3>
      <p>{relationship.reason}</p>
      {(relationship.condition || relationship.reuse) && (
        <p className="trace-evidence-rule">{relationship.condition || relationship.reuse}</p>
      )}
      {relationship.limitation && <p className="trace-evidence-note">{relationship.limitation}</p>}
    </div>
    {relationship.evidence.map((item, i) => {
      const step = stepLabel(index.get(item.step_id));
      const evidenceTitle = showFields ? step + " · " + FIELD_LABEL[item.field] : step;
      return <Evidence key={i} title={evidenceTitle} text={item.excerpt} />;
    })}
    {anchor && <div className="trace-evidence">
      <h3>Implementation location</h3>
      <a href={"#/runs/" + runId + "?span=" + encodeURIComponent(anchor.span_id)}>
        {anchor.path}{anchor.line != null ? ":" + anchor.line : ""}{anchor.symbol ? " · " + anchor.symbol : ""} ↗
      </a>
    </div>}
  </>;
}

function StepExcerpt({ node }) {
  const responseLabel = { tool: "Tool output", agent: "Agent response" }[node.role] || "Output";
  const label = node.response ? responseLabel : "Input";
  return <Evidence title={stepLabel(node) + " · " + label} text={node.response || node.request} />;
}

function FlowInspector({ link, index, runId, counts }) {
  const source = index.get(link.from);
  const target = index.get(link.to);
  const type = LINK_TYPE[link.kind];
  return <>
    <div className={"trace-relation kind-" + link.kind}>{type}</div>
    <div className="trace-endpoints">
      <TraceEndpoint name="Source" node={source} runId={runId} counts={counts} />
      <span className="trace-endpoint-arrow" aria-hidden="true">→</span>
      <TraceEndpoint name="Target" node={target} runId={runId} counts={counts} />
    </div>
    <dl className="trace-link-fields">
      {link.label !== type && <div>
        <dt>{link.kind === "data" ? "Related data" : "Related item"}</dt>
        <dd>{link.label}</dd>
      </div>}
      <div>
        <dt>Model explanation</dt>
        <dd>{link.reason || "Unavailable"}</dd>
      </div>
    </dl>
    <details className="trace-excerpts" key={link.id}>
      <summary>Step excerpts</summary>
      <StepExcerpt node={source} />
      <StepExcerpt node={target} />
    </details>
  </>;
}

function LinkInspector({ link, index, runId, counts, modelInferred, longTraj }) {
  if (longTraj) return <FlowInspector link={link} index={index} runId={runId} counts={counts} />;
  const source = link.traceOnly ? "Trace evidence"
    : modelInferred ? "Model-inferred" : link.confidence === "inferred" ? "Inferred" : "Recorded";
  return <>
    <div className="trace-link-meta">
      <span className={"trace-relation kind-" + link.kind}>{LINK_TYPE[link.kind]}</span>
      <Badge tone="neutral">{source}</Badge>
    </div>
    <h2>{link.label}</h2>
    <div className="trace-endpoints">
      <TraceEndpoint name="Source" node={index.get(link.from)} runId={runId} counts={counts} />
      <span className="trace-endpoint-arrow" aria-hidden="true">→</span>
      <TraceEndpoint name="Target" node={index.get(link.to)} runId={runId} counts={counts} />
    </div>
    <RelationshipEvidence relationship={link} index={index} runId={runId}
      title={link.kind === "control" ? "Trigger" : "Data reuse"} />
    {(link.additional_evidence || []).map((relationship) => (
      <RelationshipEvidence key={relationship.relation} relationship={relationship} index={index} runId={runId}
       title={relationship.label + " · " + (relationship.confidence === "inferred" ? "Inferred" : "Recorded")} />
    ))}
    {link.traceEvidence && [link.traceEvidence, ...(link.traceEvidence.additional_evidence || [])].map((relationship) => (
      <RelationshipEvidence key={relationship.relation} relationship={relationship} index={index} runId={runId}
        title={"Trace evidence · " + relationship.label} />
    ))}
  </>;
}

function StepInspector({ node, runId, counts, onFocus }) {
  return <>
    <h2>{stepLabel(node)} · {node.label}</h2>
    <TraceEndpoint name="Original trace" node={node} runId={runId} counts={counts} />
    <p className="trace-step-meta">
      {ROLE_LABEL[node.role] || node.role}{node.status ? " · " + node.status : ""}
      {node.agent && node.agent !== node.label ? " · " + node.agent : ""}
    </p>
    <Evidence title="Request" text={node.request} />
    <Evidence title="Response" text={node.response} />
    <button className="small trace-refocus" onClick={() => onFocus(node.id)}>Focus this step</button>
  </>;
}

function findSteps(steps, query) {
  const text = query.trim().toLowerCase();
  if (!text) return steps;
  const number = /^s?(-?\d+)$/.exec(text);
  if (number) {
    const exact = steps.filter((step) => step.step === Number(number[1]));
    if (exact.length) return exact;
  }
  return steps.filter((step) => (stepLabel(step) + " " + step.label + " " + step.agent).toLowerCase().includes(text));
}

function routeQuery() {
  return new URLSearchParams(window.location.hash.split("?")[1]);
}

function readSource() {
  const source = routeQuery().get("source");
  return SOURCES.some(({ id }) => id === source) ? source : "longtraj";
}

function readView() {
  const query = routeQuery();
  const view = query.get("view");
  if (view === "focus" || view === "overview") return view;
  return query.has("step") || query.has("span") ? "focus" : "overview";
}

function readFilter() {
  const filter = routeQuery().get("filter");
  return filter === "control" || filter === "data" ? filter : "all";
}

function updateRoute(changes) {
  const query = routeQuery();
  for (const [key, value] of Object.entries(changes)) {
    if (value === null) query.delete(key);
    else query.set(key, value);
  }
  const path = window.location.hash.split("?")[0];
  window.history.replaceState(null, "", path + "?" + query);
}

function startStep(trace) {
  const query = routeQuery();
  return trace.steps.find((step) => step.id === query.get("span"))?.id
    || trace.steps.find((step) => String(step.step) === query.get("step"))?.id
    || trace.focus?.step_id || trace.links[0]?.from || trace.steps[0]?.id;
}

function coverage(links) {
  const connected = new Set();
  let control = 0;
  for (const link of links) {
    connected.add(link.from);
    connected.add(link.to);
    if (link.kind === "control") control++;
  }
  return { connected, control, data: links.length - control };
}

function withTraceEvidence(links, evidence) {
  const key = (link) => JSON.stringify([link.from, link.to, link.kind]);
  const byPair = new Map(evidence.map((link) => [key(link), link]));
  const combined = links.map((link) => {
    const pair = key(link);
    const traceEvidence = byPair.get(pair);
    byPair.delete(pair);
    return traceEvidence ? { ...link, traceEvidence } : link;
  });
  return [...combined, ...Array.from(byPair.values(), (link) => ({ ...link, traceOnly: true }))];
}

export default function HarnessPage({ runId }) {
  const [trace, setTrace] = useState(null);
  const [error, setError] = useState(null);
  const [view, setView] = useState(readView);
  const [selectedStep, setCenter] = useState(null);
  const [pickedStep, setPickedStep] = useState(false);
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState(false);
  const [filter, setFilter] = useState(readFilter);
  const [selection, setSelection] = useState(null);
  const [source, setSource] = useState(readSource);
  const [showTraceEvidence, setShowTraceEvidence] = useState(true);
  const [showAll, setShowAll] = useState(true);
  const canvas = useRef(null);
  const modelInferred = source === "model";
  const longTraj = source === "longtraj";
  const inference = useTraceInference(runId, modelInferred);
  const longtrajInference = useTraceInference(runId, longTraj, "longtraj");
  const longtrajResult = longtrajInference.state?.result;
  const anchor = longtrajResult?.anchor_ids?.[0];
  const center = longTraj && !pickedStep && !routeQuery().has("step") && !routeQuery().has("span") && !trace?.focus?.step_id && anchor
    ? anchor : selectedStep;

  useEffect(() => {
    let active = true;
    api("/api/runs/" + runId + "/htir").then((result) => {
      if (!active) return;
      setCenter(startStep(result));
      setView(readView());
      setTrace(result);
    }).catch((failure) => { if (active) setError(failure); });
    return () => { active = false; };
  }, [runId]);

  useEffect(() => {
    if (!trace) return;
    const syncFocus = () => {
      if (window.location.hash.split("?")[0] !== "#/harness/" + runId) return;
      setView(readView()); setCenter(startStep(trace)); setQuery(""); setExpanded(false);
      setSource(readSource());
      setFilter(readFilter()); setSelection(null); setPickedStep(false); setShowAll(true);
    };
    window.addEventListener("hashchange", syncFocus);
    return () => window.removeEventListener("hashchange", syncFocus);
  }, [runId, trace]);

  const overview = view === "overview";
  const hasTraceEvidence = Boolean(trace?.evidence_links?.length);
  const modelLinks = inference.state?.result?.links;
  const projection = useMemo(() => {
    if (trace && longTraj) return { ...trace, links: longtrajResult?.links || [] };
    if (!trace || !modelInferred) return trace;
    const links = modelLinks || [];
    return { ...trace, links: showTraceEvidence && trace.evidence_links ? withTraceEvidence(links, trace.evidence_links) : links };
  }, [trace, modelInferred, modelLinks, showTraceEvidence, longTraj, longtrajResult?.links]);
  const scopedOverview = overview && longTraj && !showAll;
  const scope = useMemo(() => {
    if (!projection || !center || (overview && !scopedOverview)) return null;
    const links = projection.links.filter((link) => filter === "all" || link.kind === filter);
    return neighborhood({ ...projection, links }, center, expanded || scopedOverview);
  }, [projection, center, expanded, filter, overview, longTraj, scopedOverview]);
  const overviewLinks = useMemo(() => scopedOverview ? scope?.links || []
    : (projection?.links || []).filter((link) => filter === "all" || link.kind === filter),
    [projection, filter, scopedOverview, scope]);
  const visibleLinks = overview ? overviewLinks : scope?.links || [];
  const stats = useMemo(() => coverage(scopedOverview ? overviewLinks : projection?.links || []),
    [projection, scopedOverview, overviewLinks]);
  const matches = useMemo(() => findSteps(trace?.steps || [], query), [trace, query]);
  const { index, counts, occurrences } = useMemo(() => {
    const index = new Map();
    const counts = new Map();
    const occurrences = new Map();
    for (const step of trace?.steps || []) {
      index.set(step.id, step);
      const occurrence = (counts.get(step.step) || 0) + 1;
      counts.set(step.step, occurrence);
      occurrences.set(step.id, occurrence);
    }
    return { index, counts, occurrences };
  }, [trace]);
  const overviewList = useMemo(() => {
    const priority = (link) => link.from === center || link.to === center ? 0 : link.kind === "data" ? 1 : 2;
    return [...overviewLinks].sort((a, b) => priority(a) - priority(b));
  }, [overviewLinks, center]);
  const selectLink = useCallback((id) => setSelection({ kind: "link", id }), []);
  const selectNode = useCallback((id) => setSelection({ kind: "node", id }), []);
  const selectedLink = selection?.kind === "link" ? visibleLinks.find((link) => link.id === selection.id) : null;
  const selectedNode = selection?.kind === "node" ? index.get(selection.id) : null;
  const graph = useTraceLayout(scope, center, selectLink, selectedLink?.id);
  const frameGraph = (flow) => {
    if (!canvas.current || !graph.nodes.length) return;
    const { clientWidth: width, clientHeight: height } = canvas.current;
    const bounds = flow.getNodesBounds(graph.nodes);
    const fitted = getViewportForBounds(bounds, width, height, TRACE_MIN_ZOOM, TRACE_FIT.maxZoom, TRACE_FIT.padding);
    const readingZoom = Math.min(0.92, width / 1080);
    const focus = graph.nodes.find((node) => node.id === center);
    // Start with a readable neighborhood when fitting all steps would make it too small.
    if (focus && !expanded && width >= 400 && fitted.zoom < readingZoom * 0.76) {
      const { x, width: focusWidth } = flow.getNodesBounds([focus]);
      const focusBounds = { ...bounds, x, width: focusWidth };
      flow.setViewport(getViewportForBounds(focusBounds, width, height, readingZoom, readingZoom, TRACE_FIT.padding));
    } else {
      flow.setViewport(fitted);
    }
  };

  useEffect(() => {
    const escape = (event) => { if (event.key === "Escape") setSelection(null); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);

  const jumpToStep = (id) => {
    setCenter(id); setQuery(""); setExpanded(false); setSelection(null); setPickedStep(true); updateRoute({ view, span: id, step: null });
  };
  const focusOn = (id) => { jumpToStep(id); setView("focus"); updateRoute({ view: "focus" }); };

  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!trace) return <div className="page muted" role="status">Loading trace…</div>;

  const root = index.get(trace.focus?.step_id);
  const chosen = index.get(center);
  const selectedTitle = selectedLink ? "Link details" : selectedNode ? "Step details" : "Relationships";
  const centerInMatches = matches.some((node) => node.id === center);

  return (
    <div className={"page trace-page" + (overview ? "" : " is-focus-view")}>
      <header className="page-head">
        <div>
          <a className="trace-back" href={"#/runs/" + runId}>← Back to run</a>
          <h1>Trace Flow</h1>
          <p className="trace-name">{displayTraceName(trace.trace_name, "Execution trace")}</p>
        </div>
        {root && <a className="trace-root-link" href={runUrl(runId, root, counts)}>
          Root cause · {stepLabel(root)} ↗
        </a>}
      </header>

      <Tabs tabs={VIEWS} value={view} onChange={(next) => {
        if (next !== view) { setView(next); updateRoute({ view: next }); setSelection(null); }
      }} />

      <div className="trace-source-bar">
        <div className="trace-families" role="group" aria-label="Relationship source">
          {SOURCES.map(({ id, label }) => (
            <button type="button" key={id} className="trace-filter" aria-pressed={source === id}
              onClick={() => {
                if (source !== id) { setSource(id); updateRoute({ source: id }); setSelection(null); setExpanded(false); setShowAll(true); }
              }}>
              {label}
            </button>
          ))}
        </div>
        {modelInferred && <TraceInferenceStatus inference={inference} />}
        {longTraj && <TraceInferenceStatus inference={longtrajInference} longTraj />}
        {modelInferred && hasTraceEvidence && (
          <button type="button" className="trace-filter" aria-pressed={showTraceEvidence}
            title="Include handoffs, edits, reads and error recovery from the original trace"
            onClick={() => { setShowTraceEvidence(!showTraceEvidence); setSelection(null); }}>
            Trace evidence
          </button>
        )}
      </div>

      <div className={"trace-workspace" + (overview ? " is-overview" : "")}>
        <section className="card trace-main" aria-label="Execution relationships">
          <div className="trace-toolbar">
            <div className="trace-families" role="group" aria-label="Show relationships">
              {FILTERS.map(({ id, label }) => (
                <button type="button" key={id} className={"trace-filter kind-" + id}
                  aria-pressed={filter === id} onClick={() => {
                    if (filter !== id) { setFilter(id); updateRoute({ filter: id }); setSelection(null); }
                  }}>
                  {id !== "all" && <span className="trace-key" aria-hidden="true" />}{label}
                </button>
              ))}
            </div>
            <form className="trace-scope" onSubmit={(event) => {
              event.preventDefault();
              if (query.trim() && matches.length) jumpToStep(matches[0].id);
            }}>
              <input type="search" aria-label="Search steps" placeholder="Step or action" value={query}
                onChange={(event) => setQuery(event.target.value)} />
              <select aria-label="Go to step" value={centerInMatches ? center : ""}
                onChange={(event) => { if (event.target.value) jumpToStep(event.target.value); }}>
                {!centerInMatches && (
                  <option value="" disabled>{matches.length ? "Choose a step" : "No matching steps"}</option>
                )}
                {matches.map((node) => <option key={node.id} value={node.id}>
                  {stepLabel(node)} · {node.label}
                  {counts.get(node.step) > 1 ? ` · Entry ${occurrences.get(node.id)}` : ""}
                </option>)}
              </select>
              {!overview && <button type="button" className="small" aria-pressed={expanded}
                onClick={() => { setExpanded(!expanded); setSelection(null); }}>
                {expanded ? "Show fewer" : "Expand"}
              </button>}
              {overview && longTraj && longtrajResult && (
                <button type="button" className="small" aria-pressed={showAll}
                  onClick={() => { setShowAll(!showAll); setSelection(null); }}>
                  {showAll ? "Show nearby links" : "Show all links"}
                </button>
              )}
              {root && root.id !== center && (
                <button type="button" className="small" onClick={() => jumpToStep(root.id)}>Go to root cause</button>
              )}
            </form>
          </div>
          {overview ? (
            <TraceOverview steps={trace.steps} links={visibleLinks} connected={stats.connected} center={center}
              selectedLink={selectedLink?.id} onLink={selectLink} onStep={focusOn} />
          ) : (
            <div ref={canvas} className={"trace-canvas" + ((scope?.nodes.length || 0) < 5 ? " is-compact" : "")}>
              {graph.loading ? <div className="trace-canvas-state" role="status">Laying out relationships…</div>
                : graph.error ? <div className="trace-canvas-state" role="alert">{graph.error}</div>
                : (
                  <ReactFlow nodes={graph.nodes.map((node) => ({ ...node, selected: node.id === selectedNode?.id }))}
                    edges={graph.edges} nodeTypes={traceNodeTypes} edgeTypes={traceEdgeTypes}
                    onInit={frameGraph} minZoom={TRACE_MIN_ZOOM} maxZoom={2}
                    nodesDraggable={false} nodesConnectable={false}
                    onEdgeClick={(_, edge) => selectLink(edge.id)}
                    onNodeClick={(_, node) => selectNode(node.id)}
                    onEdgesChange={(changes) => {
                      const picked = changes.find((change) => change.type === "select" && change.selected);
                      if (picked) selectLink(picked.id);
                    }}
                    onNodesChange={(changes) => {
                      const picked = changes.find((change) => change.type === "select" && change.selected);
                      if (picked) selectNode(picked.id);
                    }}
                    onPaneClick={() => setSelection(null)} colorMode="system" proOptions={{ hideAttribution: true }}>
                    <Controls showInteractive={false} fitViewOptions={TRACE_FIT} />
                  </ReactFlow>
                )}
            </div>
          )}
          <div className="trace-canvas-footer">
            {overview ? (
              <span>{trace.steps.length} steps · {stats.connected.size} linked · {stats.control} control · {stats.data} data
                {scopedOverview ? " · " + visibleLinks.length + " of " + (projection?.links.length || 0) + " links shown"
                  : filter !== "all" ? " · " + visibleLinks.length + " shown" : ""}</span>
            ) : (
              <span>{scope?.nodes.length || 0} steps · {visibleLinks.length} links
                {scope?.limited ? " · Change focus to see more" : ""}</span>
            )}
            <span>{scopedOverview && chosen ? "Near " + stepLabel(chosen) : overview ? "Select a step to open Focus" : visibleLinks.length
              ? "Select an arrow to inspect its evidence" : "No relationships match the current filter"}</span>
          </div>
        </section>

        <aside className={"card trace-inspector" + (!selection ? " is-list" : "")} aria-label={selectedTitle}>
          <div className="trace-inspector-head">
            <strong>{selectedTitle}</strong>
            {selection && <button type="button" className="small" aria-label="Close details" onClick={() => setSelection(null)}>×</button>}
          </div>
          {selectedLink ? <LinkInspector link={selectedLink} index={index} runId={runId} counts={counts}
              modelInferred={modelInferred} longTraj={longTraj} />
            : selectedNode ? <StepInspector node={selectedNode} runId={runId} counts={counts} onFocus={focusOn} />
            : visibleLinks.length ? (
              <div className="trace-link-list">
                {(overview ? overviewList : visibleLinks).map((link) => <button type="button" key={link.id}
                  className={"trace-link-item kind-" + link.kind} onClick={() => selectLink(link.id)}>
                  <span>{stepLabel(index.get(link.from))} → {stepLabel(index.get(link.to))}</span>
                  <strong>{link.label}</strong>
                </button>)}
              </div>
            ) : overview ? <p className="muted">No relationships match the current filter.</p>
              : chosen && <StepInspector node={chosen} runId={runId} counts={counts} onFocus={focusOn} />}
        </aside>
      </div>
      {root && trace.focus.headline && <p className="trace-diagnosis">
        <strong>{stepLabel(root)} · Root cause</strong> {trace.focus.headline}
      </p>}
    </div>
  );
}
