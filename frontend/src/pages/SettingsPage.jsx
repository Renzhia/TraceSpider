import React, { useEffect, useState } from "react";
import { api, meta } from "../api.js";
import { Badge, ErrorBox, Field, Icon } from "../components/ui.jsx";

export default function SettingsPage() {
  const [info, setInfo] = useState(null);
  const [form, setForm] = useState({ base_url: "", default_model: "" });
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);
  useEffect(() => { meta(true).then((m) => { setInfo(m); setForm({ base_url: m.provider.base_url, default_model: m.provider.default_model }); }).catch(setError); }, []);
  const save = async () => {
    setError(null); setSaved(false);
    try { const m = await api("/api/settings/provider", { method: "PUT", body: form }); setInfo(m); setSaved(true); } catch (e) { setError(e); }
  };
  if (!info) return <div className="page">{error ? <ErrorBox error={error} /> : <p role="status">Loading settings…</p>}</div>;
  return (
    <div className="page" style={{ maxWidth: 760 }}>
      <div className="page-head"><h1>Settings</h1></div>
      <div className="card card-pad" style={{ marginBottom: 14 }}>
        <h3 style={{ marginTop: 0 }}>Workflow model (OpenAI-compatible)</h3>
        <p className="muted">For failure attribution and repair suggestions, run <code>tracespider configure</code> in your terminal.</p>
        <div className="row" style={{ marginBottom: 12 }}>
          API key {info.provider.openai_key_configured ? <Badge tone="real">Configured</Badge> : <Badge tone="det">Missing</Badge>}
        </div>
        {!info.provider.openai_key_configured && <p className="muted">Set <code>OPENAI_API_KEY</code> in the server environment to use a model provider.</p>}
        <Field label="Base URL"><input value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} /></Field>
        <Field label="Default model"><input value={form.default_model} onChange={(e) => setForm({ ...form, default_model: e.target.value })} /></Field>
        <ErrorBox error={error} />
        <div className="row"><button className="primary" onClick={save}><Icon name="save" /> Save</button>{saved && <span className="muted" role="status">Saved.</span>}</div>
      </div>
      <div className="card card-pad">
        <h3 style={{ marginTop: 0 }}>Trace collection</h3>
        <Field label="OTLP/HTTP endpoint">
          <input readOnly value={info.otlp_endpoint} onFocus={(e) => e.target.select()} />
        </Field>
        {info.recovered_runs.length > 0 && (
          <p className="muted">{info.recovered_runs.length} interrupted {info.recovered_runs.length === 1 ? "run can" : "runs can"} be resumed from <a href="#/runs">Runs</a>.</p>
        )}
      </div>
    </div>
  );
}
