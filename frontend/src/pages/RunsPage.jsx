import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, displayTraceName, fmtTime, meta, runTask, runTaskPreview, runTiming } from "../api.js";
import { Badge, Empty, ErrorBox, Field, Icon, Modal, ProviderBadge, Status } from "../components/ui.jsx";

const MAX_FILE = 150 * 1024 * 1024;

// "Import on top, list below" (like Connected agents): bring traces in from a file or live over OTLP/HTTP.
// Localisation results for imported dataset trajectories: [{"question_ID": "...", "step": 21, "note"?: "..."}]
function MarksImport({ onImported, deletedIds }) {
  const [file, setFile] = useState(null);
  const [source, setSource] = useState("localization");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const links = result?.applied.filter((mark) => !deletedIds.has(mark.run_id)).slice(0, 12) || [];
  const upload = async () => {
    if (!file) return;
    setError(null); setResult(null); setBusy(true);
    try {
      let items = JSON.parse(await file.text());
      if (!Array.isArray(items)) items = items.items || Object.entries(items).map(([question_ID, step]) => ({ question_ID, step }));
      const r = await api("/api/marks/import", { method: "POST", body: { items, source } });
      setResult(r); onImported?.();
    } catch (e) { setError(e); } finally { setBusy(false); }
  };
  return (
    <details className="secondary-details">
      <summary>Import step marks</summary>
      <div className="row" style={{ alignItems: "flex-end" }}>
        <Field label="Marks file (.json)" hint="Use a list of question_ID and step pairs.">
          <input type="file" accept=".json,application/json" onChange={(e) => { setFile(e.target.files?.[0] || null); setResult(null); setError(null); }} />
        </Field>
        <Field label="Mark as"><input value={source} onChange={(e) => setSource(e.target.value)} style={{ width: 150 }} /></Field>
        <button onClick={upload} disabled={!file || busy}>⚑ {busy ? "Importing…" : "Import marks"}</button>
      </div>
      <ErrorBox error={error} />
      {result && (
        <div className="note" style={{ marginTop: 8 }}>
          Marked {result.applied.length} step(s){result.missing.length ? ` · ${result.missing.length} skipped (${[...new Set(result.missing.map((m) => m.reason))].join(", ")}; import those trajectories first)` : ""}.
          <div className="row">
            {links.map((a, index) => (
              <a key={index} href={`#/runs/${a.run_id}?step=${a.step}`}>
                {links.length > 1 ? `Result ${index + 1} · ` : ""}Step {a.step}
              </a>
            ))}
          </div>
        </div>
      )}
    </details>
  );
}

function TraceImport({ onImported, deletedIds }) {
  const [endpoint, setEndpoint] = useState("");
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [showLive, setShowLive] = useState(false);
  const links = result?.runs?.filter((id) => !deletedIds.has(id)) || [];
  useEffect(() => {
    if (showLive) meta().then((m) => setEndpoint(m.otlp_endpoint)).catch(() => {});
  }, [showLive]);
  const upload = async () => {
    if (!file) return;
    setError(null); setResult(null);
    if (file.size > MAX_FILE) { setError(new Error("file too large (limit 150 MB)")); return; }
    setBusy(true);
    try {
      let body;
      if (/\.parquet$/i.test(file.name)) {
        const bytes = new Uint8Array(await file.arrayBuffer());
        let bin = ""; for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        body = { filename: file.name, content: btoa(bin), encoding: "base64" };
      } else body = { filename: file.name, content: await file.text() };
      const r = await api("/api/traces/import", { method: "POST", body });
      setResult(r);
      onImported?.();
    } catch (e) { setError(e); } finally { setBusy(false); }
  };
  return (
    <div className="card card-pad" style={{ marginBottom: 16 }}>
      <div className="row"><h3 style={{ margin: 0, fontSize: 15 }}>Import traces</h3><Badge tone="ro">read-only</Badge></div>
      <p className="muted" style={{ fontSize: 13, marginTop: 6 }}>
        Upload an OpenTelemetry export, a Codex session, or a trajectory dataset.
      </p>
      <div className="row" style={{ alignItems: "flex-end" }}>
        <Field label="Trace file (.json / .jsonl / .parquet)">
          <input type="file" accept=".json,.jsonl,.ndjson,.parquet,application/json" onChange={(e) => { setFile(e.target.files?.[0] || null); setResult(null); setError(null); }} />
        </Field>
        <button className="primary" onClick={upload} disabled={!file || busy}><Icon name="plug" /> {busy ? "Importing…" : "Import file"}</button>
        <button aria-expanded={showLive} onClick={() => setShowLive(!showLive)}>{showLive ? "Hide live setup" : "Set up live traces"}</button>
      </div>
      <ErrorBox error={error} />
      {result && (
        <div className="note" style={{ marginTop: 10 }}>
          Imported {result.accepted} span(s) from {result.filename || "file"}{result.format && result.format !== "otlp" ? ` (converted from ${result.format} format)` : ""}
          {result.duplicates ? ` · ${result.duplicates} already present` : ""}
          {result.rejected?.length ? ` · ${result.rejected.length} rejected (${result.rejected[0]})` : ""}.
          {links.length > 0 && <div className="row">
            {links.map((id, index) => <a key={id} href={`#/runs/${id}`}>{links.length === 1 ? "Open trace" : `Open trace ${index + 1}`}</a>)}
          </div>}
        </div>
      )}
      <MarksImport onImported={onImported} deletedIds={deletedIds} />
      {showLive && (
        <div style={{ marginTop: 12 }}>
          <Field label="OTLP/HTTP traces endpoint"><input readOnly value={endpoint} onFocus={(e) => e.target.select()} /></Field>
          <div className="note" style={{ fontSize: 12.5 }}>
            Python (any framework):
            <pre style={{ marginTop: 6 }}>{`from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
provider.add_span_processor(BatchSpanProcessor(
    OTLPSpanExporter(endpoint="${endpoint}")))`}</pre>
            Or set <code>OTEL_EXPORTER_OTLP_TRACES_ENDPOINT={endpoint}</code>. Recognized attributes: OpenInference
            (<code>openinference.span.kind</code>, <code>input.value</code>, <code>output.value</code>, <code>agent.name</code>, <code>tool.name</code>);
            span errors and <code>exception</code> events become failures with stack traces.
          </div>
        </div>
      )}
    </div>
  );
}

export default function RunsPage({ origin }) {
  const [runs, setRuns] = useState(null);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [traceToDelete, setTraceToDelete] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState(null);
  const [deletedIds, setDeletedIds] = useState(() => new Set());
  const [feedback, setFeedback] = useState("");
  const listRequest = useRef(0);
  const load = useCallback(async () => {
    const request = ++listRequest.current;
    try {
      const next = await api(`/api/runs?origin=${origin}`);
      if (request !== listRequest.current) return;
      setRuns(next);
      setError(null);
      setDeletedIds((previous) => {
        if (previous.size === 0) return previous;
        const listed = new Set(next.map((run) => run.id));
        return new Set([...previous].filter((id) => !listed.has(id)));
      });
    } catch (err) {
      if (request === listRequest.current) setError(err);
    }
  }, [origin]);
  useEffect(() => {
    load();
    const t = setInterval(load, 3000);
    return () => { clearInterval(t); listRequest.current += 1; };
  }, [load]);
  const external = origin === "external";
  const query = q.trim().toLowerCase();
  const shown = (runs || []).filter((r) => (!status || r.status === status) &&
    (!query || `${r.workflow_name || ""} ${runTask(r.input)} ${r.id} ${r.integration || ""}`.toLowerCase().includes(query)));

  const deleteTrace = async () => {
    const { id, name } = traceToDelete;
    setDeleting(true);
    setDeleteError(null);
    try {
      await api(`/api/traces/${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch (err) {
      if (err.status !== 404) {
        setDeleteError(err);
        return;
      }
    } finally {
      setDeleting(false);
    }
    setDeletedIds((previous) => new Set([...previous, id]));
    setRuns((previous) => previous?.filter((run) => run.id !== id));
    setTraceToDelete(null);
    setFeedback(`Deleted ${name}.`);
    load();
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>{external ? "External traces" : "Runs"}</h1>
        </div>
      </div>
      {external && <TraceImport onImported={load} deletedIds={deletedIds} />}
      <div className="row" style={{ marginBottom: 12 }}>
        <input type="search" aria-label="Search runs" placeholder="Search by name or task" value={q} onChange={(e) => setQ(e.target.value)} style={{ maxWidth: 280 }} />
        <select aria-label="Filter by status" value={status} onChange={(e) => setStatus(e.target.value)} style={{ maxWidth: 180 }}>
          <option value="">All statuses</option>
          {["completed", "failed", "running", "paused", "interrupted", "cancelled", "receiving"].map((s) => <option key={s}>{s}</option>)}
        </select>
      </div>
      <ErrorBox error={error} />
      {external && feedback && <p className="muted" role="status">{feedback}</p>}
      <div className="card table-scroll">
        {runs === null ? <div className="empty">Loading…</div> : shown.length === 0 ? (
          runs.length > 0 ? <Empty title="No matching runs">Try a different search or status.</Empty>
            : <Empty title="No runs yet">{external ? "Import a file or set up live traces to get started." : "Open a workflow and press Run."}</Empty>
        ) : (
          <table className="table">
            <thead><tr><th>Status</th><th>{external ? "Trace" : "Workflow"}</th>{!external && <th>Kind</th>}<th>{external ? "Time" : "Started"}</th><th>Duration</th><th>Spans</th><th>Error</th>{external && <th>Actions</th>}</tr></thead>
            <tbody>
              {shown.map((r) => {
                const task = external && runTaskPreview(r.input);
                const name = displayTraceName(r.workflow_name || r.integration, external ? "Imported trace" : "Workflow run");
                const timing = runTiming(r);
                return (
                  <tr key={r.id} className="clickable" onClick={() => (window.location.hash = `#/runs/${r.id}`)}>
                    <td><Status value={r.status} /></td>
                    <td>
                      <a href={`#/runs/${r.id}`} onClick={(event) => event.stopPropagation()}>
                        {name}
                      </a>
                      {task && <div className="muted run-task-preview">{task}</div>}
                    </td>
                    {!external && <td><div className="row">
                      <ProviderBadge mode={r.provider_mode} />
                      {r.parent_run_id && <a href={`#/runs/${r.parent_run_id}`} onClick={(event) => event.stopPropagation()}>Parent run</a>}
                    </div></td>}
                    <td>
                      {external && <div className="muted">{timing.label}</div>}
                      <time dateTime={timing.date}>{fmtTime(timing.date)}</time>
                    </td>
                    <td>{timing.elapsed ?? "—"}</td>
                    <td>{r.span_count}</td>
                    <td className="muted" style={{ maxWidth: 280 }}>{r.error ? `${r.error.node_id ? r.error.node_id + ": " : ""}${r.error.message || r.error.type}`.slice(0, 120) : ""}</td>
                    {external && <td>
                      <button className="small danger" aria-label={`Delete ${name}`} onClick={(event) => {
                        event.stopPropagation();
                        setFeedback("");
                        setDeleteError(null);
                        setTraceToDelete({ id: r.id, name, task });
                      }}><Icon name="trash" size={14} /> Delete</button>
                    </td>}
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      {external && traceToDelete && (
        <Modal title="Delete trace?" onClose={() => { if (!deleting) setTraceToDelete(null); }}
          footer={<>
            <button autoFocus disabled={deleting} onClick={() => setTraceToDelete(null)}>Cancel</button>
            <button className="danger" disabled={deleting} onClick={deleteTrace}>{deleting ? "Deleting…" : "Delete trace"}</button>
          </>}>
          <p>Delete <strong>{traceToDelete.name}</strong> and its saved step marks, trace flow, analysis, and repair proposals?</p>
          {traceToDelete.task && <p className="muted">{traceToDelete.task}</p>}
          <ErrorBox error={deleteError} />
        </Modal>
      )}
    </div>
  );
}
