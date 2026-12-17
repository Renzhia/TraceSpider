import React, { useEffect, useState } from "react";
import { api, meta } from "../api.js";
import { Badge, ErrorBox, Field, Icon } from "../components/ui.jsx";

function AnalysisModel({ onSaved }) {
  const [saved, setSaved] = useState(null);
  const [form, setForm] = useState(null);
  const [busy, setBusy] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState(null);
  function load(data) {
    setSaved(data);
    setForm({ base_url: data.base_url, model_name: data.model_name, api_key: "" });
  }
  useEffect(() => { api("/api/settings/analysis").then(load).catch(setError); }, []);
  if (!form) return error ? <ErrorBox error={error} /> : <p role="status">Loading model…</p>;
  const changedURL = form.base_url.trim().replace(/\/+$/, "").replace(/\/chat\/completions$/, "") !== saved.base_url;
  const needsKey = !saved.key_configured || changedURL;
  const dirty = form.api_key || changedURL || form.model_name !== saved.model_name;
  function edit(field) {
    return (e) => {
      setError(null);
      setStatus("");
      setForm({ ...form, [field]: e.target.value });
    };
  }
  async function submit(test) {
    setBusy(test ? "test" : "save");
    setError(null);
    setStatus("");
    try {
      if (test) {
        await api("/api/settings/analysis/test", { method: "POST" });
        setStatus("Connection successful.");
      } else {
        load(await api("/api/settings/analysis", { method: "PUT", body: form }));
        onSaved(await meta(true));
        setStatus("Saved. Ready for the next analysis.");
      }
    } catch (e) { setError(e); }
    finally { setBusy(""); }
  }
  return (
    <form className="card card-pad" style={{ marginBottom: 14 }}
      onSubmit={(e) => { e.preventDefault(); submit(false); }}>
      <div className="row">
        <h3 style={{ margin: 0 }}>Analysis model</h3>
        <Badge tone={saved.key_configured ? "real" : "det"}>{saved.key_configured ? "Key saved" : "Setup needed"}</Badge>
      </div>
      <p className="muted">Used for diagnosis and repairs. Localization and LongTraj use this model by default.</p>
      <Field label="API base URL" hint="OpenAI-compatible. You can also paste the full /chat/completions URL.">
        <input required type="url" disabled={!!busy} value={form.base_url} onChange={edit("base_url")} spellCheck={false} />
      </Field>
      <Field label="Model">
        <input required value={form.model_name} disabled={!!busy} onChange={edit("model_name")} spellCheck={false} />
      </Field>
      <Field label="API key" hint={saved.custom_config ? "Saved locally in the file selected by LONGTRAJ_CONFIG." : "Saved locally in config.json. Keep this file private."}>
        <input required={needsKey} type="password" autoComplete="new-password" disabled={!!busy}
          value={form.api_key} onChange={edit("api_key")}
          placeholder={needsKey ? "Enter your API key" : "Leave blank to keep the saved key"} />
      </Field>
      <ErrorBox error={error} />
      <div className="row">
        <button type="submit" className="primary" disabled={!!busy || !dirty}><Icon name="save" /> {busy === "save" ? "Saving…" : "Save model"}</button>
        <button type="button" disabled={!!busy || !saved.key_configured || !!dirty} onClick={() => submit(true)}>
          {busy === "test" ? "Testing…" : "Test connection"}
        </button>
        {status && <span className="muted" role="status">{status}</span>}
      </div>
      <div className="field-hint" style={{ marginTop: 8 }}>Testing sends a short message without trace data. Provider charges may apply.</div>
    </form>
  );
}

export default function SettingsPage({ onProviderSaved }) {
  const [info, setInfo] = useState(null);
  const [form, setForm] = useState({ base_url: "", default_model: "", localization: { use_shared_provider: false, model: "" } });
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);
  useEffect(() => {
    meta(true).then((m) => {
      setInfo(m);
      setForm({ base_url: m.provider.base_url, default_model: m.provider.default_model,
        localization: { use_shared_provider: m.localization.use_shared_provider, model: m.localization.model } });
    }).catch(setError);
  }, []);
  const setLocalization = (change) => {
    setSaved(false);
    setForm((previous) => ({ ...previous, localization: { ...previous.localization, ...change } }));
  };
  const save = async () => {
    setError(null); setSaved(false);
    try {
      const updated = await api("/api/settings/provider", { method: "PUT", body: form });
      setInfo(updated);
      setSaved(true);
      onProviderSaved?.(updated);
    } catch (e) { setError(e); }
  };
  if (!info) return <div className="page">{error ? <ErrorBox error={error} /> : <p role="status">Loading settings…</p>}</div>;
  return (
    <div className="page" style={{ maxWidth: 760 }}>
      <div className="page-head"><h1>Settings</h1></div>
      <AnalysisModel onSaved={(m) => { setInfo(m); onProviderSaved?.(m); }} />
      <div className="card card-pad" style={{ marginBottom: 14 }}>
        <h3 style={{ marginTop: 0 }}>Workflow model (OpenAI-compatible)</h3>
        <p className="muted">Used by workflows and OpenAI executors launched here.</p>
        <div className="row" style={{ marginBottom: 12 }}>
          API key {info.provider.openai_key_configured ? <Badge tone="real">Configured</Badge> : <Badge tone="det">Missing</Badge>}
        </div>
        {!info.provider.openai_key_configured && <p className="muted">Set <code>OPENAI_API_KEY</code> in the server environment to use a model provider.</p>}
        <Field label="Base URL"><input value={form.base_url} onChange={(e) => setForm({ ...form, base_url: e.target.value })} /></Field>
        <Field label="Default model">
          <input value={form.default_model} onChange={(e) => setForm({ ...form, default_model: e.target.value })} />
        </Field>
        <h3>Localization model</h3>
        <label className="check" style={{ marginBottom: 12 }}>
          <input type="checkbox" checked={form.localization.use_shared_provider}
            onChange={(e) => setLocalization({ use_shared_provider: e.target.checked })} />
          Use the connected executor model
        </label>
        {form.localization.use_shared_provider ? (
          <p className="muted" style={{ marginTop: 0 }}>
            Localization uses the default model and provider above. Executors started independently keep their own settings.
          </p>
        ) : (
          <Field label="Localizer model" hint="Leave blank to use the analysis model. An override uses the same URL and API key.">
            <input value={form.localization.model} placeholder={info.localization.configured_model || "Server default"}
              onChange={(e) => setLocalization({ model: e.target.value })} />
          </Field>
        )}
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
