import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Background, Controls, ReactFlow, ReactFlowProvider } from "@xyflow/react";
import { api, displayTraceName, duration, fmtTime, pretty, runTaskPreview } from "../api.js";
import { nodeStatusFromSpans, nodeTypes, toFlow } from "../components/FlowNode.jsx";
import { Badge, Empty, ErrorBox, Field, Icon, Json, Modal, ProviderBadge, Status, Tabs } from "../components/ui.jsx";

const ACTIVE = new Set(["queued", "running", "pausing", "receiving"]);

function branchLabel(run) {
  return `${run.relation === "replay" ? "Replay" : "Branch"} · ${fmtTime(run.created_at)}`;
}

function stepQuery() {
  const m = window.location.hash.match(/[?&]step=(-?\d+)/);
  return m ? Number(m[1]) : null;
}

function spanQuery() {
  const m = window.location.hash.match(/[?&]span=([\w-]+)/);
  return m ? m[1] : null;
}

// Only a fallback: the server sends a real headline for every analysis it writes. This is for a row
// that predates it and has no explanation either to open with.
function firstSentence(text, limit = 200) {
  const flat = String(text || "").replace(/\s+/g, " ").trim();
  const match = flat.match(/.+?[.!?](\s|$)/);
  const head = match ? match[0].trim() : flat;
  return head.length <= limit ? head : `${head.slice(0, limit - 1).trimEnd()}…`;
}

function goQuery() {
  const m = window.location.hash.match(/[?&]go=([\w-]+)/);
  return m ? m[1] : null;
}

/**
 * Land on a panel that is further down, or mounts after its own fetch. The retry is why this is not
 * a plain scrollIntoView call: `?go=fix` arrives before the proposal has anything to show, and a
 * silent give-up is better than scrolling the reader to the wrong place.
 */
function scrollToAnchor(id, tries = 24) {
  const el = document.getElementById(id);
  if (el) { el.scrollIntoView({ block: "start", behavior: "smooth" }); return; }
  if (tries > 0) setTimeout(() => scrollToAnchor(id, tries - 1), 150);
}

export default function RunDetailPage({ runId }) {
  const [run, setRun] = useState(null);
  const [spans, setSpans] = useState([]);
  const [steps, setSteps] = useState([]);
  const [focusStep, setFocusStep] = useState(stepQuery() !== null ? { step: stepQuery(), at: 0 } : null);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState(spanQuery() ? "spans" : stepQuery() !== null ? "steps" : "graph");
  const [selectedSpan, setSelectedSpan] = useState(spanQuery());
  const [actionError, setActionError] = useState(null);
  // "#/runs/x?step=38&go=fix" is the HTIR page's "Fix proposal" link: same tab as the step, but it
  // lands on the proposal instead of the analysis. Consumed once, so it never fights the reader.
  const [landOn, setLandOn] = useState(goQuery());

  const load = useCallback(async () => {
    // Sequential on purpose: spans are written before a run's status changes, so spans read after the run are at
    // least as new. Fetched in parallel, the last poll could show "completed" with the final node still missing.
    const r = await api(`/api/runs/${runId}`);
    const s = await api(`/api/runs/${runId}/spans`);
    const st = await api(`/api/runs/${runId}/steps`).catch(() => []);
    setRun(r); setSpans(s); setSteps(st);
    window.dispatchEvent(new CustomEvent("studio:run-origin", { detail: { studio: "runs", connected: "connected", external: "traces" }[r.origin] || "runs" }));
    return r;
  }, [runId]);

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const r = await load();
        if (!stop && (ACTIVE.has(r.status) || r.active)) setTimeout(tick, 800);
      } catch (e) { setError(e); }
    };
    tick();
    return () => { stop = true; };
  }, [load]);

  // The proposal only exists once the analysis record is in — both are fetched inside AnalyzeBar —
  // so the scroll retries until #fix-panel appears, then stops asking.
  useEffect(() => {
    if (landOn !== "fix" || tab !== "steps" || !steps.length) return;
    scrollToAnchor("fix-panel");
    setLandOn(null);
  }, [landOn, tab, steps.length]);

  const act = async (action) => {
    setActionError(null);
    try { await api(`/api/runs/${runId}/${action}`, { method: "POST" }); setTimeout(() => load().then(() => { const poll = async () => { const r = await load(); if (ACTIVE.has(r.status) || r.active) setTimeout(poll, 800); }; poll(); }), 200); }
    catch (e) { setActionError(e); }
  };

  if (error) return <div className="page"><ErrorBox error={error} /><a href="#/runs">Back to runs</a></div>;
  if (!run) return <div className="page muted">Loading…</div>;
  const caps = run.capabilities || {};
  const external = run.origin === "external";
  const connected = run.origin === "connected";
  const task = runTaskPreview(run.input);
  const errorSpans = spans.filter((s) => s.status === "error");

  const spansVisible = showHiddenTabs() || tab === "spans";
  // Graph nodes, timeline bars and error buttons point at a span; with the Spans tab hidden they open the step it
  // belongs to (the span itself, or the first step recorded inside it).
  const openSpan = (id) => {
    if (spansVisible) { setSelectedSpan(id); setTab("spans"); return; }
    const parentOf = Object.fromEntries(spans.map((x) => [x.id, x.parent_span_id]));
    const within = (sid) => { let cur = sid, n = 0; while (cur && n < 50) { if (cur === id) return true; cur = parentOf[cur]; n += 1; } return false; };
    const hit = steps.find((st) => st.span_id === id || st.nested_span_ids?.includes(id) || st.duplicate_span_ids?.includes(id))
      || steps.find((st) => within(st.span_id));
    if (hit) { setFocusStep({ step: hit.step, at: Date.now() }); setTab("steps"); }
  };

  return (
    <div className="page">
      <div className="run-head">
        <div>
          <div className="row muted" style={{ fontSize: 12.5, marginBottom: 6 }}>
            <a href={external ? "#/traces" : connected ? "#/connected" : "#/runs"}>← {external ? "External traces" : connected ? "Connected agents" : "Runs"}</a>
          </div>
          <h1 className="row">
            {displayTraceName(run.workflow_name || run.integration, external ? "Imported trace" : "Workflow run")} <Status value={run.status} />
            <a className="badge badge-accent" href={`#/harness/${runId}`}
              title="Explore relationships between steps">Flow graph ↗</a>
          </h1>
          {task && <p className="run-task-preview muted">{task}</p>}
          <div className="row" style={{ fontSize: 12.5 }}>
            {external ? <Badge tone="ro" title="No control channel into the external process">trace-only (read-only)</Badge> : <ProviderBadge mode={run.provider_mode} />}
            <span className="muted">started {fmtTime(run.started_at || run.created_at)} · {duration(run.started_at, run.ended_at)}</span>
            {run.workflow_id && <a href={`#/workflows/${run.workflow_id}`}>Open workflow</a>}
          </div>
          {(run.parent || run.children?.length > 0) && <div className="lineage" style={{ marginTop: 8 }}>
            {run.parent && <a href={`#/runs/${run.parent.id}`}>Parent run</a>}
            {run.children?.map((c) => <a key={c.id} href={`#/runs/${c.id}`} className="badge badge-accent">{branchLabel(c)} · {c.status}</a>)}
          </div>}
        </div>
        {!external && (
          <div className="row">
            {["running", "queued"].includes(run.status) && <button onClick={() => act("pause")}><Icon name="pause" /> Pause</button>}
            {run.active && caps.cancel !== false && <button className="danger" onClick={() => act("cancel")}><Icon name="stop" /> Cancel</button>}
            {["paused", "interrupted", "cancelled"].includes(run.status) && (!run.active || connected) && <button className="primary" onClick={() => act("resume")}><Icon name="play" /> Resume</button>}
            {run.status === "failed" && (!run.active || connected) && <button className="primary" onClick={() => act("resume")} title="Re-executes the failed node from the checkpoint before it"><Icon name="replay" /> Retry failed node</button>}
          </div>
        )}
      </div>
      <ErrorBox error={actionError} />
      {run.connector_unavailable && <div className="note">The executor is not reachable right now, so this page shows the last synced state. {run.connector_unavailable}</div>}
      {run.error && run.status !== "failed" && (
        // External traces: the run succeeded (its root span is ok) but some steps reported errors, e.g. a command an
        // agent tried that failed. That is information about a step, not a failed run.
        <div className="note">
          The run completed, but {run.error.error_span_count || errorSpans.length || 1} step(s) reported an error. First:{" "}
          <strong>{run.error.node_id || run.error.type}</strong> — {run.error.message}
          {errorSpans.length > 0 && <> <button className="small" style={{ marginLeft: 8 }} onClick={() => openSpan(errorSpans[0].id)}>Inspect error {spansVisible ? "span" : "step"}</button></>}
        </div>
      )}
      {run.error && run.status === "failed" && (
        <div className="error-box">
          <strong>{run.error.type}</strong>{run.error.node_id ? ` in ${run.error.node_id}` : ""}: {run.error.message}
          {run.error.retry && <div style={{ marginTop: 4, opacity: .85 }}>{run.error.retry}</div>}
          {errorSpans.length > 0 && <div style={{ marginTop: 6 }}><button className="small" onClick={() => openSpan(errorSpans[errorSpans.length - 1].id)}>Inspect failing {spansVisible ? "span" : "step"}</button></div>}
        </div>
      )}
      <Tabs value={tab} onChange={setTab} tabs={[
        { key: "graph", label: "Graph" }, { key: "timeline", label: "Timeline" },
        ...(spansVisible ? [{ key: "spans", label: `Spans (${spans.length})` }] : []),
        { key: "steps", label: `Steps (${steps.length})`, title: "One step per message: an agent message, or a tool / environment result" },
        { key: "checkpoints", label: "Checkpoints & fork", disabled: external, title: external ? "External runs expose no checkpoints" : "" },
        { key: "compare", label: "Compare" }, { key: "io", label: "Run input/output" },
      ]} />
      {tab === "graph" && <ReactFlowProvider><RunGraph run={run} spans={spans} onSelect={openSpan} /></ReactFlowProvider>}
      {tab === "timeline" && <Timeline spans={spans} onSelect={openSpan} />}
      {tab === "spans" && <SpanExplorer spans={spans} selected={selectedSpan} onSelect={setSelectedSpan} />}
      {tab === "steps" && <StepsView runId={runId} steps={steps} spans={spans} onChanged={load} focus={focusStep} showSpans={spansVisible} onOpenSpan={openSpan} />}
      {tab === "checkpoints" && !external && <Checkpoints run={run} />}
      {tab === "compare" && <Compare run={run} />}
      {tab === "io" && <div className="card card-pad"><Json label="Input" value={run.input} /><Json label="Output" value={run.output} /><Json label="Error" value={run.error} collapsed /></div>}
    </div>
  );
}

function RunGraph({ run, spans, onSelect }) {
  const flow = useMemo(() => {
    if (run.origin !== "external" && run.definition) {
      const { status, visits } = nodeStatusFromSpans(spans, Object.fromEntries(run.definition.nodes.map((n) => [n.id, n.type])));
      const done = !ACTIVE.has(run.status);
      const inherited = new Set(run.inherited?.nodes || []);
      const filled = Object.fromEntries(run.definition.nodes.map((n) => [n.id, status[n.id] || (inherited.has(n.id) ? "inherited" : done ? "skipped" : undefined)]));
      return toFlow(run.definition, filled, visits, run.breakpoints || []);
    }
    // External: lay out the span tree (depth -> x, order -> y).
    const byId = Object.fromEntries(spans.map((s) => [s.id, s]));
    const depth = (s) => { let d = 0, cur = s; while (cur.parent_span_id && byId[cur.parent_span_id] && d < 20) { d += 1; cur = byId[cur.parent_span_id]; } return d; };
    const nodes = spans.map((s, i) => ({ id: s.id, type: "wf", position: { x: depth(s) * 260, y: i * 92 },
      data: { id: s.id, nodeType: ["agent", "tool", "llm", "chain"].includes(s.kind) ? s.kind : "external", label: displayTraceName(s.name, "Span"),
              config: { role: displayTraceName(s.node_id, s.kind), tool: displayTraceName(s.attributes?.["tool.name"] || s.node_id || s.name, "Tool") }, status: s.status === "ok" ? "ok" : s.status } }));
    const edges = spans.filter((s) => s.parent_span_id && byId[s.parent_span_id]).map((s) => ({ id: `${s.parent_span_id}-${s.id}`, source: s.parent_span_id, target: s.id }));
    return { nodes, edges };
  }, [run, spans]);
  const nodeSpan = (nodeId) => {
    if (run.origin === "external") return nodeId;
    const type = run.definition.nodes.find((n) => n.id === nodeId)?.type;
    const list = spans.filter((s) => s.node_id === nodeId && s.kind === type);
    return list.length ? list[list.length - 1].id : null;
  };
  return (
    <div>
      <div className="graph-box">
        <ReactFlow nodes={flow.nodes} edges={flow.edges} nodeTypes={nodeTypes} fitView nodesDraggable={false} nodesConnectable={false}
          onNodeClick={(_, n) => { const id = nodeSpan(n.id); if (id) onSelect(id); }} colorMode="system" proOptions={{ hideAttribution: true }}>
          <Background gap={18} size={1} /><Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <p className="muted" style={{ fontSize: 12.5 }}>Select a node to inspect its recorded execution.</p>
    </div>
  );
}

function Timeline({ spans, onSelect }) {
  const timed = spans.filter((s) => s.start_time);
  if (!timed.length) return <Empty title="No timed spans" />;
  const t0 = Math.min(...timed.map((s) => +new Date(s.start_time)));
  const t1 = Math.max(...timed.map((s) => +new Date(s.end_time || Date.now())));
  const total = Math.max(t1 - t0, 1);
  const byId = Object.fromEntries(spans.map((s) => [s.id, s]));
  const depth = (s) => { let d = 0, cur = s; while (cur.parent_span_id && byId[cur.parent_span_id] && d < 10) { d += 1; cur = byId[cur.parent_span_id]; } return d; };
  return (
    <div className="card card-pad timeline">
      <div className="tl-row muted" style={{ cursor: "default" }}><span>span</span><span>0 → {duration(new Date(t0).toISOString(), new Date(t1).toISOString())}</span><span>duration</span></div>
      {timed.map((s) => {
        const start = +new Date(s.start_time) - t0;
        const end = +new Date(s.end_time || Date.now()) - t0;
        const name = displayTraceName(s.name, "Span");
        return (
          <div key={s.id} className="tl-row" onClick={() => onSelect(s.id)} title={`${name} · ${s.status}`}>
            <span style={{ paddingLeft: depth(s) * 14, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              <span className={`badge t-${s.kind}`} style={{ color: "#fff", border: "none", marginRight: 6 }}>{s.kind}</span>{name}
            </span>
            <div className="tl-track"><div className={`tl-bar ${s.status}`} style={{ left: `${(start / total) * 100}%`, width: `${Math.max(((end - start) / total) * 100, 0.4)}%` }} /></div>
            <span className="muted">{duration(s.start_time, s.end_time)}</span>
          </div>
        );
      })}
    </div>
  );
}

// The Spans tab is hidden for now (the step view is the agreed granularity); it comes back with
// localStorage "studio.showHidden" = "1", like the hidden sidebar pages.
function showHiddenTabs() {
  try { return window.localStorage.getItem("studio.showHidden") === "1"; } catch { return false; }
}

const STEP_KIND_LABEL = { route: "routing decision", llm: "agent message (model call)", tool: "tool result", retriever: "retrieval", embedding: "embedding", reranker: "rerank",
  start: "start", output: "output", condition: "condition", agent: "agent node", node: "node", external: "span" };

function fmtTokens(t) {
  if (!t || t.total === undefined) return null;
  return t.prompt !== undefined ? `${t.total} (in ${t.prompt} · out ${t.completion ?? "?"})` : `${t.total}`;
}

const ROLE_LABEL = {
  step: (n) => `is step ${n[0]}`,
  duplicate: (n) => `same call as step ${n[0]}`,
  part: (n) => `part of step ${n[0]}`,
  container: (n) => n.length ? `contains step${n.length > 1 ? "s" : ""} ${fmtRange(n)}` : "container",
  root: (n) => n.length ? `whole run (steps ${fmtRange(n)})` : "whole run",
  plumbing: () => "not a step",
  control: () => "control, not numbered",
};
const ROLE_TONE = { control: "accent", step: "real", duplicate: "det", part: "neutral", container: "neutral", root: "neutral", plumbing: "neutral" };

function fmtRange(nums) {
  if (!nums.length) return "";
  const out = []; let a = nums[0], b = nums[0];
  for (const n of nums.slice(1)) { if (n === b + 1) b = n; else { out.push(a === b ? `${a}` : `${a}–${b}`); a = b = n; } }
  out.push(a === b ? `${a}` : `${a}–${b}`);
  return out.join(", ");
}

function SpanStepMap({ runId, onOpenSpan }) {
  const [data, setData] = useState(null);
  useEffect(() => { api(`/api/runs/${runId}/step-map`).then(setData).catch(() => setData(null)); }, [runId]);
  if (!data) return null;
  const count = (role) => data.roles.filter((r) => r.role === role).length;
  return (
    <details className="card step-map">
      <summary><strong>How {data.spans} spans became {data.steps} steps</strong>
        <span className="muted"> · {count("step")} are steps · {count("duplicate")} duplicate records · {count("part")} part of a step · {count("container") + count("root")} containers · {count("control")} control · {count("plumbing")} not steps</span></summary>
      <p className="muted" style={{ margin: "8px 0 10px" }}>A span is any timed record an instrumentation chose to write, so its count depends on how the agent was instrumented: one model call can be recorded by two instrumentations, and nodes, sequences and the run itself are containers around the calls. A step is one message: an agent's message (a model call) or a result coming back from a tool or the environment.</p>
      <table className="step-map-table">
        <thead><tr><th>Span</th><th>Kind</th><th>Relation to steps</th><th>Why</th></tr></thead>
        <tbody>
          {data.roles.map((r) => (
            <tr key={r.span_id}>
              <td><a href="#" onClick={(e) => { e.preventDefault(); onOpenSpan(r.span_id); }}>{displayTraceName(r.name, "Span")}</a></td>
              <td><span className={`kind t-${r.kind}`} style={{ display: "inline-flex" }}><Icon name={r.kind} size={11} /></span> <span className="muted">{r.kind}</span></td>
              <td><Badge tone={ROLE_TONE[r.role]}>{(ROLE_LABEL[r.role] || (() => r.role))(r.steps)}</Badge></td>
              <td className="muted">{r.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

function stepKindLabel(s) {
  if (s.source === "dataset") return s.kind === "agent" ? "agent message" : s.kind === "tool" ? "environment / tool result" : "task / user message";
  return STEP_KIND_LABEL[s.kind] || s.kind;
}

// Stored mark sources keep their historical spelling; these labels are what a reader sees.
const MARK_LABEL = { located: "root cause step", diagnosed: "root cause analysis" };
const markLabel = (source) => MARK_LABEL[source] || source;
// A ⚑ chip states where the answer came from, so it takes the location colour (red) unless the mark
// is the analysis itself, which stays in the analysis orange. Same split as `.mark-note` vs
// `.mark-note-where`.
const markTone = (source) => (source === "diagnosed" ? "flag-mark" : "flag-root");

// Where before why. The analysis is stored second but it is an answer *about* the located step, so a
// reader who sees the conclusion first reads it as the premise — put the one-line "here" on top.
const markOrder = (m) => (m.source === "diagnosed" ? 1 : 0);
const marksOf = (step) => (step.marks || [])
  .filter((m) => m.note)
  .sort((a, b) => markOrder(a) - markOrder(b));

// The one enum the page still spells out. The analysis also records a defect class — and older rows
// a severity/confidence pair — but those stay in the record for the repair planner and the API: a
// label the model invented cannot be checked by a reader, so it is not put in front of one.
const COMPONENT_LABEL = { main_loop: "main loop", system_prompt: "system prompt", tool_use: "tool use",
  format_parsing: "format parsing", error_handling: "error handling" };
const labelOf = (map, value) => map[value] || (value || "").replace(/_/g, " ");
// The repair proposal's risk level reuses this palette; it is a separate field from the analysis.
const SEVERITY_TONE = { high: "err", medium: "det", low: "ok" };

function StepFlags({ step }) {
  return (
    <>
      {(step.marks || []).map((m) => <span key={m.source} className={`flag ${markTone(m.source)}`} title={m.note || m.source}>⚑ {markLabel(m.source)}</span>)}
    </>
  );
}

function useRootCauseCompletion(task, onPickStep, onChanged, onError) {
  const handledTask = useRef(null);
  useEffect(() => {
    if (task?.status !== "done" || handledTask.current === task.id) return;
    handledTask.current = task.id;
    onPickStep(task.step);
    onChanged?.().catch(onError);
  }, [task, onPickStep, onChanged, onError]);
}

function LocalizeBar({ runId, onChanged, onPickStep }) {
  // Runs the localisation tool over this run's own steps and marks the step it names. The tool is optional: if it
  // is not installed the bar says so instead of hiding, so the reader knows the capability exists.
  const [info, setInfo] = useState(null);
  const [task, setTask] = useState(null);
  const [error, setError] = useState(null);
  const running = task?.status === "running";
  const taskId = task?.id;
  useRootCauseCompletion(task, onPickStep, onChanged, setError);
  useEffect(() => {
    // Availability and run settings (model / profile) come from the server's config file; the UI only triggers the
    // analysis, so two runs are always compared under the same settings.
    api("/api/localize/info")
      .then(setInfo)
      .catch(() => setInfo({ available: false, reason: "the analyser is not available" }));
  }, []);
  useEffect(() => {
    if (!running || !taskId) return;
    let stop = false;
    const poll = async () => {
      try {
        const t = await api(`/api/localize/${taskId}`);
        if (stop) return;
        setTask(t);
        if (t.status === "running") setTimeout(poll, 1500);
      } catch (e) { if (!stop) setError(e); }
    };
    const id = setTimeout(poll, 1500);
    return () => { stop = true; clearTimeout(id); };
  }, [running, taskId]);
  const run = async () => {
    setError(null);
    try { setTask(await api(`/api/runs/${runId}/localize`, { method: "POST", body: {} })); }
    catch (e) { setError(e); }
  };
  if (!info) return null;
  return (
    <div className="card" style={{ marginBottom: 10 }}>
      <div className="row" style={{ padding: 10, flexWrap: "wrap", gap: 8 }}>
        <strong style={{ fontSize: 13 }}>Root cause step</strong>
        {!info.available ? (
          info.config_present === false ? <a href="#/settings">Set up analysis model</a> : <span className="muted">{info.reason}</span>
        ) : (
          <>
            <button className="primary" onClick={run} disabled={running}>
              {running ? `locating… ${Math.round(task.elapsed_s || 0)}s` : "Locate root cause step"}
            </button>
            <span className="muted" style={{ fontSize: 12 }}>
              marks the one step most of the evidence points at
            </span>
            {task?.status === "done" && (
              <span className="muted">
                → step <strong>{task.step}</strong>{" "}(⚑ {task.source})
              </span>
            )}
            {task?.status === "failed" && <span className="err">failed: {task.error}</span>}
          </>
        )}
      </div>
      <ErrorBox error={error} />
    </div>
  );
}

function AnalysisPanel({ analysis, source, onPickStep }) {
  // Rows written before the merge carry two blocks, or HarnessFix's four fields, instead of the
  // paragraph. The server already folds them (`analyzer.derived`), so this is only for a page that
  // was left open across the deploy.
  const explanation = analysis.explanation
    || [analysis.step_failure, analysis.root_cause, analysis.failure_reason, analysis.agent_design_issue]
      .filter(Boolean).join("\n\n");
  const headline = analysis.headline || firstSentence(explanation);
  const chain = analysis.evidence || [];
  const tags = [
    analysis.affected_component && { tone: "accent", key: "component",
      title: "Which part of the agent system carries the defect",
      text: labelOf(COMPONENT_LABEL, analysis.affected_component) },
  ].filter(Boolean);
  return (
    <div className="card analysis-card" style={{ marginBottom: 10 }}>
      <div className="row" style={{ padding: "10px 10px 0", flexWrap: "wrap", gap: 6 }}>
        {analysis.responsible_step != null && (
          <span style={{ fontSize: 13, fontWeight: 600 }}>
            <span className="mono">step {analysis.responsible_step}</span>
            {/* The ⚑ appears only when the step came from an attribution mark; in free mode the
                analysis picked the step itself and saying "marked" would be a lie. It is red because
                what it reports is a location, not a finding. */}
            {analysis.anchor_step != null && (
              <span className="flag flag-root" title={`marked by “${markLabel(source)}”`}> ⚑</span>
            )}
          </span>
        )}
        {tags.map((t) => <Badge key={t.key} tone={t.tone} title={t.title}>{t.key} {t.text}</Badge>)}
        <span className="spacer" />
        {/* The proposal is the next card down, which is easy to miss when the analysis is long. */}
        <button className="small" onClick={() => scrollToAnchor("fix-panel")}
          title="Jump to the change this analysis leads to">where to change →</button>
      </div>
      {/* Conclusion, then the argument, then the evidence — one vertical read. The old three-column
          `.kv` grid put a 130px label gutter in front of each paragraph, which cost about a fifth of
          the line and made a 110-word paragraph look like a wall. */}
      {headline && <p className="analysis-lede">{headline}</p>}
      {/* The paragraph used to run on to 78ch and leave the right half of a wide card empty. The
          chain now sits beside it: the argument is the same height as its own evidence, and the eye
          crosses from "why" to "what happened next" instead of scanning a short line down a wide box. */}
      <div className={`analysis-split${chain.length ? "" : " single"}`}>
        {explanation && <p className="analysis-body">{explanation}</p>}
        {chain.length > 0 && (
          <aside className="analysis-chain">
            <div className="analysis-label">Root-cause chain</div>
            <ol className="chain-list">
              {chain.map((e, i) => (
                <li key={i}>
                  <ChainStep step={e.step} onPick={onPickStep} anchor={analysis.responsible_step} />
                  <span className="chain-what">{e.what}</span>
                </li>
              ))}
            </ol>
          </aside>
        )}
      </div>
    </div>
  );
}

// A step number that goes somewhere: the chain is the analysis naming the steps it read, so clicking
// one should show that message rather than make the reader hunt for it in the list on the left. The
// anchor step is filled in — among three steps that follow each other, it is the one called the cause.
function ChainStep({ step, onPick, anchor }) {
  if (step == null) return null;
  const cls = `chain-step${step === anchor ? " is-anchor" : ""}`;
  const label = <>step <span className="mono">{step}</span></>;
  return onPick
    ? <button type="button" className={cls} onClick={() => onPick(step)} title={`Show step ${step}`}>{label}</button>
    : <span className={cls}>{label}</span>;
}

function AnalyzeBar({ runId, steps, onChanged, onPickStep }) {
  // Chained after the attribution: it decides WHICH step, this explains WHY. The marked step goes in
  // as the premise and the answer is pinned to it, so both flags stay on the run without disagreeing.
  const [info, setInfo] = useState(null);
  const [history, setHistory] = useState(null);
  const [task, setTask] = useState(null);
  const [error, setError] = useState(null);
  const running = task?.status === "running";
  const taskId = task?.id;
  useRootCauseCompletion(task, onPickStep, onChanged, setError);
  useEffect(() => {
    api("/api/analyze/info").then(setInfo)
      .catch(() => setInfo({ available: false, reason: "the analysis is not available" }));
    api(`/api/runs/${runId}/analyze`).then(setHistory).catch(() => setHistory({ tasks: [], records: [] }));
  }, [runId]);
  useEffect(() => {
    if (!running || !taskId) return;
    let stop = false;
    const poll = async () => {
      try {
        const t = await api(`/api/analyze/${taskId}`);
        if (stop) return;
        setTask(t);
        if (t.status === "running") setTimeout(poll, 1500);
      } catch (e) { if (!stop) setError(e); }
    };
    const id = setTimeout(poll, 1500);
    return () => { stop = true; clearTimeout(id); };
  }, [running, taskId]);
  const anchor = (() => {
    for (const s of steps) {
      if ((s.marks || []).some((m) => ["located", "critical"].includes(m.source))) return s.step;
    }
    return null;
  })();
  const run = async () => {
    setError(null);
    try {
      setTask(await api(`/api/runs/${runId}/analyze`,
        { method: "POST", body: { step: anchor, anchor: anchor != null } }));
    } catch (e) { setError(e); }
  };
  if (!info) return null;
  const done = task?.status === "done" ? { analysis: task.analysis, source: task.source, task_id: task.id }
    : history?.records?.length ? { analysis: history.records[history.records.length - 1].result,
                                  source: info.default_source,
                                  task_id: history.records[history.records.length - 1].task_id }
    : null;
  return (
    <>
      <div className="card" style={{ marginBottom: 10 }}>
        <div className="row" style={{ padding: 10, flexWrap: "wrap", gap: 8 }}>
          <strong style={{ fontSize: 13 }}>Root cause analysis</strong>
          {!info.available ? (
            info.config_present === false ? <a href="#/settings">Set up analysis model</a> : <span className="muted">{info.reason}</span>
          ) : (
            <>
              <button className="primary" onClick={run} disabled={running}>
                {running ? `analyzing… ${Math.round(task.elapsed_s || 0)}s` : anchor != null ? `Analyze step ${anchor}` : "Analyze root cause"}
              </button>
              <span className="muted" style={{ fontSize: 12 }}>
                {anchor != null ? "" : "no mark yet — the analysis picks the step itself"}
              </span>
              {task?.status === "failed" && <span className="err">failed: {task.error}</span>}
            </>
          )}
          {/* The analysis reads the run's own compiled representation; the page that shows it is one
              click away, and saying so here is what ties the two views together. */}
          <a className="focus-link" href={`#/harness/${runId}`} style={{ marginLeft: "auto" }}
            title="The harness-trace representation this analysis read">see the structure it read ⤴</a>
        </div>
        <ErrorBox error={error} />
      </div>
      {done?.analysis && <AnalysisPanel analysis={done.analysis} source={done.source || info.default_source} onPickStep={onPickStep} />}
      {done?.analysis && <FixPanel runId={runId} analysis={done.analysis} analysisTaskId={done.task_id} />}
    </>
  );
}

// The fix proposal sits under the analysis it follows: the operator card is answered by HarnessFix's
// table (no model, so it is already there when the panel opens), the model only writes the change.
const FIX_CONFIDENCE_TONE = { exact: "ok", inferred: "det", none: "ro" };

function FixPanel({ runId, analysis, analysisTaskId }) {
  const [info, setInfo] = useState(null);
  const [state, setState] = useState(null);   // {operator, records, harness, operator_reason}
  const [task, setTask] = useState(null);
  const [error, setError] = useState(null);
  const [root, setRoot] = useState("");
  const [mode, setMode] = useState("");
  const [editing, setEditing] = useState(false);
  const [binding, setBinding] = useState(false);
  const running = task?.status === "running";
  const taskId = task?.id;
  const step = analysis.responsible_step;
  const reload = () => api(`/api/runs/${runId}/fix?step=${step}`).then(setState).catch(() => {});
  useEffect(() => {
    api("/api/fix/info").then(setInfo).catch(() => setInfo({ available: false, operators_available: false }));
    api(`/api/runs/${runId}/fix?step=${step}`).then(setState).catch(() => setState(null));
  }, [runId, step]);
  useEffect(() => {
    if (!running || !taskId) return;
    let stop = false;
    const poll = async () => {
      try {
        const t = await api(`/api/fix/${taskId}`);
        if (stop) return;
        setTask(t);
        if (t.status === "running") setTimeout(poll, 1500);
        else if (t.status === "done") reload();
      } catch (e) { if (!stop) setError(e); }
    };
    const id = setTimeout(poll, 1500);
    return () => { stop = true; clearTimeout(id); };
  }, [running, taskId, runId, step]);
  if (!info) return null;
  const card = state?.operator;
  const harness = state?.harness;
  const bound = Boolean(harness?.bound);
  const proposal = task?.status === "done" ? task.proposal
    : state?.records?.length ? state.records[state.records.length - 1].result : null;
  const propose = async () => {
    setError(null);
    try {
      setTask(await api(`/api/runs/${runId}/fix`,
        { method: "POST", body: { step, analysis_task_id: analysisTaskId || "" } }));
    } catch (e) { setError(e); }
  };
  const bind = async (value) => {
    setBinding(true);
    setError(null);
    try {
      await api(`/api/runs/${runId}/harness`,
        { method: "PUT", body: { root: value, mode: mode || harness?.mode || (harness?.modes || [])[0] || "swe" } });
      await reload();
      setEditing(false);
    } catch (e) { setError(e); } finally { setBinding(false); }
  };
  const canPropose = info.available && card?.family && bound;
  const thresholds = card?.validation_thresholds || {};
  return (
    <div className="card" id="fix-panel" style={{ marginBottom: 10, scrollMarginTop: 8 }}>
      <div className="row" style={{ padding: "10px 10px 0", flexWrap: "wrap", gap: 6 }}>
        <strong style={{ fontSize: 13 }}>Fix proposal</strong>
        {card?.family ? (
          <>
            <Badge tone="accent" title={card.basis}>operator {card.family}</Badge>
            <Badge tone={FIX_CONFIDENCE_TONE[card.confidence]} title={card.basis}>{card.confidence}</Badge>
            <Badge tone="run" title="The metrics this operator is validated against">
              targets {(card.target_metrics || []).join(", ") || "—"}
            </Badge>
          </>
        ) : (
          <span className="muted" style={{ fontSize: 12 }}>
            {card?.reason || state?.operator_reason || "no operator card for this analysis"}
          </span>
        )}
      </div>
      {card?.summary && (
        <div className="fix-direction">
          <div className="fix-direction-label">The kind of change</div>
          <div className="fix-direction-text">{card.summary}</div>
        </div>
      )}
      <div className="row" style={{ padding: "0 10px 8px", flexWrap: "wrap", gap: 6, fontSize: 12 }}>
        {bound ? (
          <>
            <Badge tone="ok" title={harness.because}>harness bound</Badge>
            <span className="mono" style={{ fontSize: 11.5 }}>{harness.root}</span>
            <span className="muted">· {harness.mode}</span>
            <button className="small" onClick={() => bind("")} disabled={binding}>Unbind</button>
          </>
        ) : (
          <>
            <Badge tone="neutral" title="Only the kind of change is known, not the file">direction only</Badge>
            <span className="muted">{harness?.because || "no code directory is bound to this run"}</span>
            {editing ? (
              <>
                <input value={root} onChange={(e) => setRoot(e.target.value)} spellCheck={false}
                  placeholder={harness?.suggested_root || "/path/to/agent/checkout"} style={{ width: 300 }} />
                <select value={mode} onChange={(e) => setMode(e.target.value)} style={{ width: 92 }}
                  title="Which agent's file whitelist to use for this directory">
                  {(harness?.modes || ["swe"]).map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
                <button className="small" onClick={() => bind(root)} disabled={binding || !root.trim()}>
                  {binding ? "binding…" : "Bind"}
                </button>
                <button className="small" onClick={() => setEditing(false)}>Cancel</button>
              </>
            ) : (
              <button className="small" onClick={() => {
                setEditing(true);
                setRoot(harness?.suggested_root || "");
                setMode((harness?.modes || [])[0] || "swe");
              }}>
                Bind a code directory
              </button>
            )}
          </>
        )}
      </div>
      {card?.family && bound && (
        <dl className="kv" style={{ padding: "4px 10px 10px" }}>
          <dt>Allowed paths</dt>
          <dd>{(card.allowed_paths || []).length
            ? card.allowed_paths.map((p) => <div key={p} className="mono">{card.path_root}/{p}</div>)
            : <span className="muted">pipeline / memory only — no source file</span>}</dd>
          {(card.static_checks || []).length > 0 && (
            <><dt>Static checks</dt><dd>{(card.static_checks || []).join(" · ")}</dd></>
          )}
          {(card.rollback_conditions || []).length > 0 && (
            <><dt>Roll back if</dt>
              <dd>{(card.rollback_conditions || []).map((c) => <div key={c}>{c}</div>)}</dd></>
          )}
          <dt>Acceptance</dt>
          <dd className="mono">
            Δ ≥ {thresholds.delta_min} · regressions ≤ {thresholds.max_regressions} · cost ≤ {thresholds.max_cost_ratio}×
          </dd>
          {(card.regression_risks || []).length > 0 && (
            <><dt>Regression risk</dt>
              <dd>{(card.regression_risks || []).map((c) => <div key={c}>{c}</div>)}</dd></>
          )}
        </dl>
      )}
      {(bound || task?.status === "failed") && (
        <div className="row" style={{ padding: "0 10px 10px", flexWrap: "wrap", gap: 8 }}>
          <button className="primary" onClick={propose} disabled={running || !canPropose}
            title={!info.available ? info.reason : !card?.family ? "no operator targets this defect class" : ""}>
            {running ? `proposing… ${Math.round(task.elapsed_s || 0)}s` : "Propose one change"}
          </button>
          <span className="muted" style={{ fontSize: 12 }}>
            one change, one file, one symbol — the operator bounds the file, the model only writes the edit
          </span>
          {task?.status === "failed" && <span className="err">failed: {task.error}</span>}
        </div>
      )}
      <ErrorBox error={error} />
      {proposal && (
        <dl className="kv" style={{ padding: "0 10px 10px" }}>
          {proposal.status === "unknown" ? (
            <><dt>Not enough evidence</dt><dd>{proposal.why}</dd></>
          ) : (
            <>
              <dt>Target</dt>
              <dd>
                <span className="mono">{proposal.target_file}</span>
                {proposal.target_symbol && <> · <span className="mono">{proposal.target_symbol}</span></>}
                {proposal.outside_allowlist && (
                  <div className="err" style={{ fontSize: 12 }}>
                    outside the operator's whitelist — an audit would reject this
                  </div>
                )}
              </dd>
              <dt>Change</dt><dd style={{ whiteSpace: "pre-wrap" }}>{proposal.change}</dd>
              <dt>Behavior delta</dt><dd>{proposal.behavior_delta}</dd>
              <dt>Verification</dt><dd className="mono" style={{ fontSize: 12.5 }}>{proposal.verification}</dd>
              <dt>Risk</dt>
              <dd>
                <Badge tone={SEVERITY_TONE[proposal.risk_level] || "neutral"}>{proposal.risk_level}</Badge>
                {proposal.risk_note && <span className="muted"> {proposal.risk_note}</span>}
              </dd>
            </>
          )}
        </dl>
      )}
      {!proposal && card?.family && bound && (
        <p className="muted" style={{ padding: "0 10px 10px", margin: 0, fontSize: 12.5 }}>
          No proposal yet — the operator is chosen, the edit is not written.
        </p>
      )}
    </div>
  );
}

// A step that carries an analysis mark is where a reader lands after running one, so the block has to
// answer all three questions on its own: which step, what was concluded, and which steps that rests
// on. The stored note is `head\n\nheadline` — the head is reused as the meta line instead of being
// repeated, and the chain comes from the record because a note deliberately stops at the headline.
// Orange marks the analysis; the located step keeps its own red, so "where" and "why" never read as
// the same claim.
function MarkNote({ mark, step, analysis, onPick }) {
  const [head, ...rest] = String(mark.note || "").split("\n\n");
  const body = rest.join("\n\n").trim();
  const bits = head.split(" · ");
  const where = mark.source !== "diagnosed";
  const chain = !where && analysis && analysis.responsible_step === step.step ? (analysis.evidence || []) : [];
  return (
    <div className={`mark-note${where ? " mark-note-where" : ""}${body ? "" : " mark-note-thin"}`}>
      <div className="mark-note-head">
        <span className="mark-note-flag">⚑</span>
        <strong>{bits[0] || markLabel(mark.source)}</strong>
        {bits.length > 1 && <span className="mark-note-meta">{bits.slice(1).join(" · ")}</span>}
      </div>
      {body && <p className="mark-note-headline">{body}</p>}
      {chain.length > 0 && (
        <div className="mark-note-chain">
          <div className="analysis-label">Root-cause chain</div>
          <ol className="chain-list">
            {chain.map((e, i) => (
              <li key={i}><ChainStep step={e.step} onPick={onPick} anchor={step.step} /><span className="chain-what">{e.what}</span></li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}

function matchesStepSearch(step, query) {
  return !query || `${step.step} ${step.name} ${step.agent || ""}`.toLowerCase().includes(query.toLowerCase());
}

function StepsView({ runId, steps, spans, onOpenSpan, onChanged, focus, showSpans = true }) {
  const [selection, setSelection] = useState(() => ({ step: focus?.step ?? steps[0]?.step ?? null }));
  const selected = selection.step;
  const stepList = useRef(null);
  const [kind, setKind] = useState("");
  const [q, setQ] = useState("");
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const pickStep = useCallback((number) => {
    if (!Number.isInteger(number)) return;
    const target = steps.find((step) => step.step === number);
    setSelection({ step: number, center: true });
    setKind((current) => target?.kind === current ? current : "");
    setQ((current) => target && matchesStepSearch(target, current) ? current : "");
    setFlaggedOnly((current) => current && Boolean(target?.marks?.length));
  }, [steps]);
  useEffect(() => {
    if (focus) setSelection({ step: focus.step });
  }, [focus]);
  const [markSource, setMarkSource] = useState("localization");
  const [note, setNote] = useState("");
  const [error, setError] = useState(null);
  // The mark on a step only carries the headline (a note is a pointer, not a second copy of the
  // result), so the block below reads the latest record to show the chain too. Fetched only when a
  // step actually carries an analysis mark, and re-read whenever the steps reload (a fresh analysis
  // arrives through `onChanged` → `load`).
  const [analysis, setAnalysis] = useState(null);
  const analysed = steps.some((s) => (s.marks || []).some((m) => m.source === "diagnosed"));
  useEffect(() => {
    if (!analysed) return;
    let stop = false;
    api(`/api/runs/${runId}/analyze`)
      .then((h) => { const rec = h?.records?.[h.records.length - 1]; if (!stop) setAnalysis(rec?.result || null); })
      .catch(() => { if (!stop) setAnalysis(null); });
    return () => { stop = true; };
  }, [runId, analysed, steps]);
  const byId = Object.fromEntries(spans.map((s) => [s.id, s]));
  const dataset = steps[0]?.source === "dataset";
  const kinds = [...new Set(steps.map((s) => s.kind))];
  const flagged = (s) => s.marks?.length > 0;
  const shown = steps.filter((s) => (!kind || s.kind === kind) && (!flaggedOnly || flagged(s))
    && matchesStepSearch(s, q));
  const selectionVisible = shown.some((s) => s.step === selected);
  useEffect(() => {
    if (!selectionVisible) return;
    const list = stepList.current;
    const row = list?.querySelector(".step-row.selected");
    if (!row) return;
    if (!selection.center) {
      row.scrollIntoView({ block: "nearest", inline: "nearest" });
      return;
    }
    const frame = requestAnimationFrame(() => {
      const rowBox = row.getBoundingClientRect();
      const listBox = list.getBoundingClientRect();
      const top = list.scrollTop + rowBox.top - listBox.top - list.clientTop
        - (list.clientHeight - rowBox.height) / 2;
      const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      list.scrollTo({ top, behavior: reducedMotion ? "auto" : "smooth" });
    });
    return () => cancelAnimationFrame(frame);
  }, [selection, selectionVisible]);
  const step = steps.find((s) => s.step === selected) || null;
  const agentMsgs = steps.filter((s) => s.kind === "llm" || (dataset && s.kind === "agent")).length;
  const results = steps.filter((s) => ["tool", "retriever", "embedding", "reranker"].includes(s.kind)).length;
  const tokens = steps.reduce((n, s) => n + (s.tokens?.total || 0), 0);
  const errors = steps.filter((s) => s.status === "error").length;
  const marked = steps.filter((s) => s.marks?.length);
  const mark = async (remove) => {
    setError(null);
    try {
      if (remove) await api(`/api/runs/${runId}/marks?step=${step.step}&source=${encodeURIComponent(markSource)}`, { method: "DELETE" });
      else await api(`/api/runs/${runId}/marks`, { method: "PUT", body: { step: step.step, source: markSource, note } });
      setNote(""); await onChanged?.();
    } catch (e) { setError(e); }
  };
  if (!steps.length) return <Empty title="No steps yet">Steps appear once the run has recorded an agent message (model call) or a tool / environment result.</Empty>;
  const myMark = step?.marks?.find((m) => m.source === markSource);
  return (
    <div>
      <LocalizeBar runId={runId} onChanged={onChanged} onPickStep={pickStep} />
      <AnalyzeBar runId={runId} steps={steps} onChanged={onChanged} onPickStep={pickStep} />
      <div className="steps-summary">
        <span><strong>{steps.length}</strong> steps</span>
        <span><strong>{agentMsgs}</strong> agent messages</span>
        <span><strong>{results}</strong> tool / environment results</span>
        {steps.length - agentMsgs - results > 0 && <span><strong>{steps.length - agentMsgs - results}</strong> other messages</span>}
        {showSpans && <span className="muted">from <strong>{spans.length}</strong> spans</span>}
        {tokens > 0 && <span><strong>{tokens.toLocaleString()}</strong> tokens</span>}
        {errors > 0 && <span className="err"><strong>{errors}</strong> with errors</span>}
        {marked.length > 0 && <span>marked: <strong>{marked.map((s) => `${s.step} (${s.marks.map((m) => markLabel(m.source)).join(", ")})`).join(" · ")}</strong></span>}
      </div>
      <details className="steps-note">
        <summary>what counts as a step</summary>
        <p>
          One step = one message: an agent's message (its reasoning and the action it takes, together) is one step, and the result that comes back from a tool or the environment is the next step. Control decisions (routing, conditions) are not numbered.
          {dataset && " Step numbers are the dataset's own (each history entry's `step` field), so a localisation result points at the same message here."}
        </p>
      </details>
      {!dataset && showSpans && <SpanStepMap runId={runId} onOpenSpan={onOpenSpan} />}
      <div className="split">
        <div className="card">
          <div className="row" style={{ padding: 10, borderBottom: "1px solid var(--border)", flexWrap: "wrap" }}>
            <input placeholder="Step no. / name / agent" value={q} onChange={(e) => setQ(e.target.value)} style={{ flex: 1, minWidth: 120 }} />
            <select value={kind} onChange={(e) => setKind(e.target.value)} style={{ width: 150 }}><option value="">all kinds</option>{kinds.map((k) => <option key={k} value={k}>{stepKindLabel({ kind: k, source: steps[0].source })}</option>)}</select>
            <label className="muted" style={{ fontSize: 12.5, display: "flex", gap: 4, alignItems: "center" }}><input type="checkbox" checked={flaggedOnly} onChange={(e) => setFlaggedOnly(e.target.checked)} style={{ width: "auto" }} /> flagged only</label>
          </div>
          <div className="span-list" ref={stepList}>
            {shown.map((s) => (
              <div key={s.span_id} className={`span-row step-row ${s.step === selected ? "selected" : ""} ${flagged(s) ? "flagged" : ""}`} onClick={() => setSelection({ step: s.step })}>
                <span className="step-no">{s.step}</span>
                <span className={`kind t-${s.kind}`}><Icon name={s.kind} size={12} /></span>
                <span className="name"><span className="step-agent">{s.agent || "—"}</span><span className="muted"> · {stepKindLabel(s)}</span> <StepFlags step={s} />{!dataset && s.name !== s.agent && <><br /><span className="step-sub">{s.name}</span></>}</span>
                {!dataset && <span className="muted" style={{ fontSize: 11.5 }}>{duration(s.start_time, s.end_time)}</span>}
                <Status value={s.status} />
              </div>
            ))}
          </div>
        </div>
        <div className="card span-detail">
          {!step ? <Empty title="Select a step">Pick a step on the left.</Empty> : (
            <>
              <div className="row"><span className="step-no big">{step.step}</span><span className={`badge t-${step.kind}`} style={{ color: "#fff", border: "none" }}>{stepKindLabel(step)}</span><strong style={{ fontSize: 15 }}>{step.agent || step.name}</strong><Status value={step.status} /><StepFlags step={step} /></div>
              {marksOf(step).map((m) => (
                <MarkNote key={m.source} mark={m} step={step} analysis={analysis} onPick={pickStep} />
              ))}
              <div className="row mark-bar">
                <input value={markSource} onChange={(e) => setMarkSource(e.target.value)} title="Who marks this step (e.g. the localisation method)" style={{ width: 130 }} />
                {!myMark && <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="note (optional)" style={{ flex: 1, minWidth: 100 }} />}
                {myMark ? <button onClick={() => mark(true)}>Remove mark</button> : <button className="primary" onClick={() => mark(false)}>⚑ Mark step {step.step}</button>}
              </div>
              <ErrorBox error={error} />
              <dl className="kv">
                <dt>Step</dt><dd>{step.step}{dataset ? ` (history entry ${step.dataset_position + 1} of ${steps.length})` : ` of ${steps.length}`}</dd>
                <dt>{dataset ? "Sender" : "Agent / node"}</dt><dd>{step.agent || "—"}{step.role ? ` · role ${step.role}` : ""}</dd>
                {!dataset && <><dt>Name</dt><dd>{step.name}</dd></>}
                {step.model && <><dt>Model</dt><dd>{step.model}</dd></>}
                {fmtTokens(step.tokens) && <><dt>Tokens</dt><dd className="mono">{fmtTokens(step.tokens)}</dd></>}
                {!dataset && <><dt>Start / end</dt><dd>{fmtTime(step.start_time)} → {step.end_time ? fmtTime(step.end_time) : "…"}</dd><dt>Duration</dt><dd>{duration(step.start_time, step.end_time)}</dd></>}
                {showSpans && <><dt>Source span</dt><dd><a href="#" onClick={(e) => { e.preventDefault(); onOpenSpan(step.span_id); }}>{displayTraceName(byId[step.span_id]?.name, "Open span")}</a></dd></>}
                {showSpans && step.nested_span_ids?.length > 0 && <><dt>Includes</dt><dd>{step.nested_span_ids.map((id, i) => <a key={id} href="#" onClick={(e) => { e.preventDefault(); onOpenSpan(id); }} style={{ marginRight: 8 }}>{displayTraceName(byId[id]?.name, `Span ${i + 1}`)}</a>)}</dd></>}
                {showSpans && step.duplicate_span_ids?.length > 0 && <><dt>Also recorded as</dt><dd className="muted">{step.duplicate_span_ids.map((id, i) => displayTraceName(byId[id]?.name, `Span ${i + 1}`)).join(", ")} (same call, another instrumentation)</dd></>}
              </dl>
              {step.error && <div className="error-box"><strong>{step.error.type}</strong>: {step.error.message}</div>}
              {step.think && <div className="json"><div className="json-head" style={{ cursor: "default" }}>Reasoning (&lt;think&gt;)</div><pre style={{ margin: 0, padding: 10 }}>{step.think}</pre></div>}
              {dataset ? (
                <div className="json"><div className="json-head" style={{ cursor: "default" }}>Message</div><pre style={{ margin: 0, padding: 10, whiteSpace: "pre-wrap" }}>{typeof (step.output ?? step.input) === "string" ? (step.output ?? step.input) : pretty(step.output ?? step.input)}</pre></div>
              ) : step.kind === "llm" && step.input?.messages ? (
                <div className="json"><div className="json-head" style={{ cursor: "default" }}>Messages sent to the model</div>
                  <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}>
                    {step.input.messages.map((m, i) => (
                      <div key={i}><Badge tone={m.role === "user" ? "accent" : m.role === "tool" ? "det" : "neutral"}>{m.role}</Badge>
                        <pre style={{ marginTop: 4 }}>{m.content ?? pretty(m.tool_calls)}</pre></div>
                    ))}
                  </div>
                </div>
              ) : <Json label="Input" value={step.input} />}
              {!dataset && <Json label="Output" value={step.output} />}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function SpanExplorer({ spans, selected, onSelect }) {
  const [kind, setKind] = useState("");
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const byId = Object.fromEntries(spans.map((s) => [s.id, s]));
  const depth = (s) => { let d = 0, cur = s; while (cur.parent_span_id && byId[cur.parent_span_id] && d < 10) { d += 1; cur = byId[cur.parent_span_id]; } return d; };
  const kinds = [...new Set(spans.map((s) => s.kind))];
  const shown = spans.filter((s) => (!kind || s.kind === kind) && (!status || s.status === status) && (!q || `${s.name} ${s.node_id || ""}`.toLowerCase().includes(q.toLowerCase())));
  const span = byId[selected] || null;
  const parent = byId[span?.parent_span_id];
  const children = span ? spans.filter((s) => s.parent_span_id === span.id) : [];
  return (
    <div className="split">
      <div className="card">
        <div className="row" style={{ padding: 10, borderBottom: "1px solid var(--border)" }}>
          <input placeholder="Filter by name / agent" value={q} onChange={(e) => setQ(e.target.value)} style={{ flex: 1, minWidth: 120 }} />
          <select value={kind} onChange={(e) => setKind(e.target.value)} style={{ width: 110 }}><option value="">all kinds</option>{kinds.map((k) => <option key={k}>{k}</option>)}</select>
          <select value={status} onChange={(e) => setStatus(e.target.value)} style={{ width: 100 }}><option value="">all</option>{["ok", "error", "running", "paused", "resumed"].map((k) => <option key={k}>{k}</option>)}</select>
        </div>
        <div className="span-list">
          {shown.map((s) => (
            <div key={s.id} className={`span-row ${s.id === selected ? "selected" : ""}`} onClick={() => onSelect(s.id)} style={{ paddingLeft: 10 + depth(s) * 14 }}>
              <span className={`kind t-${s.kind}`}><Icon name={s.kind === "pause" ? "pauseSpan" : s.kind} size={12} /></span>
              <span className="name">{displayTraceName(s.name, "Span")}</span>
              <span className="muted" style={{ fontSize: 11.5 }}>{duration(s.start_time, s.end_time)}</span>
              <Status value={s.status} />
            </div>
          ))}
        </div>
      </div>
      <div className="card span-detail">
        {!span ? <Empty title="Select a span">Pick a span on the left, a node in the graph, or a bar in the timeline.</Empty> : (
          <>
            <div className="row"><span className={`badge t-${span.kind}`} style={{ color: "#fff", border: "none" }}>{span.kind}</span><strong style={{ fontSize: 15 }}>{displayTraceName(span.name, "Span")}</strong><Status value={span.status} /></div>
            <dl className="kv">
              <dt>Agent / node</dt><dd>{displayTraceName(span.node_id, "—")}</dd>
              <dt>Parent</dt><dd>{parent
                ? <a href="#" onClick={(e) => { e.preventDefault(); onSelect(parent.id); }}>{displayTraceName(parent.name, "Open parent span")}</a>
                : span.parent_span_id ? "Unavailable" : "Root span"}</dd>
              <dt>Start / end</dt><dd>{fmtTime(span.start_time)} → {span.end_time ? fmtTime(span.end_time) : "…"}</dd>
              <dt>Duration</dt><dd>{duration(span.start_time, span.end_time)}</dd>
              {span.attributes?.provider && <><dt>Provider / model</dt><dd>{span.attributes.provider} · {span.attributes.response_model || span.attributes.model}</dd></>}
              {span.attributes?.usage && Object.keys(span.attributes.usage).length > 0 && <><dt>Token usage</dt><dd className="mono">{["prompt_tokens", "completion_tokens", "total_tokens"].filter((k) => span.attributes.usage[k] !== undefined).map((k) => `${k.split("_")[0]} ${span.attributes.usage[k]}`).join(" · ")}</dd></>}
              {children.length > 0 && <><dt>Children</dt><dd>{children.map((c, i) => <a key={c.id} href="#" onClick={(e) => { e.preventDefault(); onSelect(c.id); }} style={{ marginRight: 8 }}>{displayTraceName(c.name, `Span ${i + 1}`)}</a>)}</dd></>}
            </dl>
            {span.error && (
              <div className="error-box"><strong>{span.error.type}</strong>: {span.error.message}
                {span.error.traceback && <details style={{ marginTop: 6 }}><summary>Stack trace</summary><pre>{span.error.traceback}</pre></details>}
              </div>
            )}
            {span.kind === "llm" && span.input?.messages ? (
              <div className="json"><div className="json-head" style={{ cursor: "default" }}>Messages sent to the model</div>
                <div style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}>
                  {span.input.messages.map((m, i) => (
                    <div key={i}><Badge tone={m.role === "user" ? "accent" : m.role === "tool" ? "det" : "neutral"}>{m.role}</Badge>
                      <pre style={{ marginTop: 4 }}>{m.content ?? pretty(m.tool_calls)}</pre></div>
                  ))}
                </div>
              </div>
            ) : <Json label="Input" value={span.input} />}
            <Json label="Output" value={span.output} />
            <Json label="Attributes" value={span.attributes} collapsed />
          </>
        )}
      </div>
    </div>
  );
}

function Checkpoints({ run }) {
  const [data, setData] = useState(null);
  const [selected, setSelected] = useState(null);
  const [mode, setMode] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    let stop = false;
    const load = () => api(`/api/runs/${run.id}/checkpoints`).then((d) => { if (!stop) { setData(d); setSelected((s) => s || d.items.find((c) => c.forkable)?.checkpoint_id || null); } }).catch(setError);
    load();
    const t = ACTIVE.has(run.status) ? setInterval(load, 1500) : null;
    return () => { stop = true; if (t) clearInterval(t); };
  }, [run.id, run.status]);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <div className="muted">Loading…</div>;
  if (!data.supported) return <div className="note">{data.reason}</div>;
  const cp = data.items.find((c) => c.checkpoint_id === selected);
  return (
    <div className="split">
      <div className="card cp-list span-list">
        {data.items.map((c, i) => (
          <div key={c.checkpoint_id} className={`cp ${c.checkpoint_id === selected ? "selected" : ""}`} onClick={() => setSelected(c.checkpoint_id)}>
            <div className="row"><strong>#{data.items.length - 1 - i}</strong>
              <span>{c.after_node ? <>after <b>{c.after_label || c.after_node}</b></> : <span className="muted">initial</span>}</span>
              <span className="muted">→ {c.next.length ? c.next.join(", ") : "end"}</span>
              <span className="spacer" />{c.inherited && <Badge title="Written before this branch existed (parent run)">parent</Badge>}{c.interrupted && <Status value="paused" />}{c.forkable && <Badge tone="accent">forkable</Badge>}
            </div>
            {c.created_at && <time className="muted" dateTime={c.created_at}>{fmtTime(c.created_at)}</time>}
          </div>
        ))}
      </div>
      <div className="card span-detail">
        {!cp ? <Empty title="Select a checkpoint" /> : (
          <>
            <div className="row"><strong>Checkpoint after {cp.after_label || cp.after_node || "start"}</strong><span className="muted">step {cp.step}</span><span className="spacer" />
              <button disabled={!cp.forkable} onClick={() => setMode("replay")} title="Restore this state in a new branch and continue without changes"><Icon name="replay" /> Replay from here</button>
              <button className="primary" disabled={!cp.forkable || !cp.editable?.length} onClick={() => setMode("fork")}
                title={cp.forkable && !cp.editable?.length ? "Nothing produced at this step can be edited" : ""}><Icon name="branch" /> Fork with edits</button>
            </div>
            {!cp.forkable && <div className="note">{cp.next.length ? "This checkpoint precedes the first node. Start a new run with different inputs instead." : "Terminal checkpoint: nothing left to execute."}</div>}
            {cp.forkable && (
              <div className="note">
                <b>Continues from:</b> {cp.next.join(", ")}.{" "}
                {cp.editable?.length
                  ? <>A fork here may change only what <b>{cp.after_label || cp.after_node}</b> produced: {cp.editable.map((e) => <code key={e.path} style={{ marginRight: 6 }}>{e.path}</code>)}</>
                  : <>Nothing produced at this step can be edited (for example a condition, whose result is recomputed); replay is still possible.</>}
                {" "}To change an earlier step, fork from the checkpoint after that step.
              </div>
            )}
            {data.connected ? (
              <>
                <div className="note">Read live from the executor's own checkpoint store. Fork and replay ask the <b>executor</b> to create a new branch from this checkpoint (it becomes a new run here, with lineage). The source run's head and checkpoints are not modified. Model-backed steps may produce different outputs.</div>
                {cp.editable.map((e) => <Json key={e.path} label={`${e.path} (written at this step · editable in a fork)`} value={e.value} />)}
                <Json label="Full executor state at this checkpoint" value={cp.state} collapsed />
              </>
            ) : (
              <>
                <div className="note">Fork and replay copy this checkpoint's state into a <b>new run</b> (new thread). The original run and its history are never modified. Model-backed steps may produce different outputs: state is restored, outputs are not guaranteed identical.</div>
                <Json label="Executed path at this point" value={cp.state.path} />
                <Json label="Inputs" value={cp.state.input} />
                {Object.entries(cp.state.nodes).map(([id, n]) => <Json key={id} label={`nodes.${id}.output (${n.type})`} value={n.output} collapsed={n.type === "start"} />)}
              </>
            )}
          </>
        )}
      </div>
      {mode && cp && <ForkDialog run={run} cp={cp} mode={mode} onClose={() => setMode(null)} />}
    </div>
  );
}

function ForkDialog({ run, cp, mode, onClose }) {
  // The server lists what may be edited at this checkpoint: only what the step that just ran produced.
  const editable = (cp.editable || []).map((e) => ({ path: e.path, value: e.value, type: e.type, description: e.description, choices: e.choices }));
  const [edits, setEdits] = useState({});
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const submit = async () => {
    setBusy(true); setError(null);
    try {
      const changes = {};
      for (const [path, text] of Object.entries(edits)) {
        const spec = editable.find((e) => e.path === path);
        changes[path] = spec?.type === "string" || (spec?.type === undefined && typeof spec?.value === "string") ? text : JSON.parse(text);
      }
      const body = mode === "fork" ? { checkpoint_id: cp.checkpoint_id, changes } : { checkpoint_id: cp.checkpoint_id };
      const created = await api(`/api/runs/${run.id}/${mode}`, { method: "POST", body });
      window.location.hash = `#/runs/${created.id}`;
    } catch (e) { setError(e); } finally { setBusy(false); }
  };
  return (
    <Modal title={mode === "fork" ? `Fork after “${cp.after_label || cp.after_node}”` : `Replay after “${cp.after_label || cp.after_node}”`} onClose={onClose}
      footer={<><button onClick={onClose}>Cancel</button><button className="primary" disabled={busy || (mode === "fork" && !Object.keys(edits).length)} onClick={submit}>
        <Icon name={mode === "fork" ? "branch" : "replay"} /> {busy ? "Starting…" : mode === "fork" ? "Create branch and run" : "Replay in new branch"}</button></>}>
      <ErrorBox error={error} />
      {mode === "replay" ? <div className="note">Continues from this checkpoint ({cp.next.join(", ")} next) in a new run with identical state. Deterministic nodes reproduce the same results; model-backed nodes are called again.</div> : (
        <>
          <div className="note" style={{ marginBottom: 12 }}>
            You can change what <b>{cp.after_label || cp.after_node}</b> produced at this step. Everything else keeps its
            checkpoint value, and nodes before this checkpoint are not re-run (shown as <i>inherited</i>). Execution
            continues with <b>{cp.next.join(", ")}</b>{run.origin === "connected" ? "; the executor validates the values again. Lists are edited as JSON arrays." : "; later conditions are evaluated with the new value."}
            {editable.some((e) => e.choices) && <> Editing a routing decision (a field with fixed choices) changes where execution continues.</>}
          </div>
          {editable.map((e) => (
            <Field key={e.path} label={e.path} hint={edits[e.path] !== undefined ? "edited" : e.description || ""}>
              {e.choices ? (
                <select defaultValue={e.value ?? ""} onChange={(ev) => setEdits({ ...edits, [e.path]: ev.target.value })}>
                  {!e.choices.includes(e.value) && <option value={e.value ?? ""}>{String(e.value ?? "")}</option>}
                  {e.choices.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              ) : (
                <textarea rows={Math.min(8, Math.max(2, pretty(e.value).split("\n").length))} defaultValue={pretty(e.value)}
                  onChange={(ev) => setEdits({ ...edits, [e.path]: ev.target.value })} />
              )}
            </Field>
          ))}
        </>
      )}
    </Modal>
  );
}

function Compare({ run }) {
  const candidates = [
    ...(run.parent ? [{ id: run.parent.id, label: "Parent run" }] : []),
    ...(run.children || []).map((c) => ({ id: c.id, label: branchLabel(c) })),
  ];
  const [other, setOther] = useState(candidates[0]?.id || "");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => {
    setData(null);
    setError(null);
    if (!other) return;
    let active = true;
    api(`/api/runs/${run.id}/compare/${encodeURIComponent(other)}`)
      .then((result) => { if (active) setData(result); })
      .catch((err) => { if (active) setError(err); });
    return () => { active = false; };
  }, [run.id, other]);
  return (
    <div className="card card-pad">
      <div className="row" style={{ marginBottom: 12 }}>
        <label htmlFor="compare-run">Compare with</label>
        <select id="compare-run" value={other} onChange={(e) => setOther(e.target.value)} style={{ maxWidth: 380 }}>
          <option value="">Choose a related run</option>
          {candidates.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
          {other && !candidates.some((c) => c.id === other) && <option value={other}>Run from link or ID</option>}
        </select>
        <input aria-label="Run link or ID" placeholder="Or paste a run link" style={{ maxWidth: 260 }} onKeyDown={(e) => {
          if (e.key !== "Enter") return;
          const value = e.currentTarget.value.trim();
          const linkedRun = value.match(/#\/runs\/([^/?#]+)/);
          if (!value) return;
          setOther(linkedRun?.[1] || value);
          e.currentTarget.value = "";
        }} />
      </div>
      <ErrorBox error={error} />
      {!other ? <div className="note">{candidates.length ? "Choose a related run to view differences." : "Paste a run link or create a branch from Checkpoints."}</div> : !data ? !error && <div className="muted">Loading…</div> : (
        <>
          <div className="row" style={{ marginBottom: 10 }}>
            <div><b>A</b> Current run <Status value={data.a.status} /></div>
            <div><b>B</b> <a href={`#/runs/${data.b.id}`}>{candidates.find((c) => c.id === data.b.id)?.label || "Compared run"}</a> <Status value={data.b.status} /></div>
          </div>
          <Json label="Executed path A" value={data.a.executed_path.join(" → ")} />
          <Json label="Executed path B" value={data.b.executed_path.join(" → ")} />
          <table className="table" style={{ marginTop: 12 }}>
            <thead><tr><th>Node</th><th>A output</th><th>B output</th><th></th></tr></thead>
            <tbody>
              {data.diff.map((d) => (
                <tr key={d.node_id}>
                  <td className="mono">{d.node_id}</td>
                  <td><pre style={{ maxHeight: 140, overflow: "auto" }}>{d.in_a ? pretty(data.a.nodes[d.node_id].output) : data.a.inherited?.includes(d.node_id) ? "— inherited from parent checkpoint (not re-executed)" : "— not executed"}</pre></td>
                  <td><pre style={{ maxHeight: 140, overflow: "auto" }}>{d.in_b ? pretty(data.b.nodes[d.node_id].output) : data.b.inherited?.includes(d.node_id) ? "— inherited from parent checkpoint (not re-executed)" : "— not executed"}</pre></td>
                  <td className={d.verdict === "differs" ? "diff-changed" : "diff-same"}>{d.verdict}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted" style={{ fontSize: 12 }}>{data.note}</p>
        </>
      )}
    </div>
  );
}
