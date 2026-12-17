import React, { useEffect, useState } from "react";
import { api, meta } from "../api.js";
import { Badge, ErrorBox, Field, Icon } from "../components/ui.jsx";

function AnalysisModel({ onSaved, hasLocalizationOverride }) {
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
        setStatus("Analysis model saved.");
      }
    } catch (e) { setError(e); }
    finally { setBusy(""); }
  }
  return (
    <form className="card card-pad settings-analysis"
      onSubmit={(e) => { e.preventDefault(); submit(false); }}>
      <div className="row">
        <Icon name="llm" size={19} /><h2>Analysis model</h2>
        <Badge tone={saved.key_configured ? "real" : "det"}>{saved.key_configured ? "Key saved" : "Setup needed"}</Badge>
      </div>
      <p className="muted">{hasLocalizationOverride
        ? "Used for diagnosis and repair suggestions. Localization has its own setting below."
        : "One model for failure attribution, Trace Flow, diagnosis and repair suggestions."}</p>
      <Field label="API base URL" hint="OpenAI-compatible. A full /chat/completions URL also works.">
        <input required type="url" disabled={!!busy} value={form.base_url} onChange={edit("base_url")} spellCheck={false} />
      </Field>
      <Field label="Model">
        <input required maxLength={256} value={form.model_name} disabled={!!busy} onChange={edit("model_name")} spellCheck={false} />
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
      <div className="field-hint" style={{ marginTop: 8 }}>Testing sends one short message without trace data. Charges may apply.</div>
    </form>
  );
}

function Option({ icon, title, value, children }) {
  return (
    <details className="settings-option">
      <summary>
        <Icon name={icon} size={18} />
        <strong>{title}</strong>
        <span className="settings-value" title={value}>{value}</span>
        <Icon name="back" />
      </summary>
      <div className="settings-body">{children}</div>
    </details>
  );
}

function ProviderForm({ label, body, dirty, disabled, onSaved, children }) {
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);
  async function save(event) {
    event.preventDefault();
    if (busy || disabled || !dirty) return;
    setBusy(true);
    setError(null);
    try {
      onSaved(await api("/api/settings/provider", { method: "PUT", body }));
      setSaved(true);
    } catch (e) { setError(e); }
    finally { setBusy(false); }
  }
  return (
    <form onSubmit={save} onChange={() => { setSaved(false); setError(null); }}>
      <fieldset disabled={busy}>
        {children}
        <ErrorBox error={error} />
        <div className="row">
          <button type="submit" disabled={!dirty || disabled}>{busy ? "Saving…" : label}</button>
          {saved && !dirty && <span className="muted" role="status">Saved.</span>}
        </div>
      </fieldset>
    </form>
  );
}

function Localization({ info, onSaved }) {
  const { provider, localization } = info;
  const current = localization.use_shared_provider ? "workflow" : localization.model ? "custom" : "analysis";
  const [mode, setMode] = useState(current);
  const [model, setModel] = useState(localization.model);
  const missing = mode === "workflow" && !provider.openai_key_configured;
  const choice = { use_shared_provider: mode === "workflow", model: mode === "analysis" ? "" : model.trim() };
  const dirty = current !== mode || (mode === "custom" && choice.model !== localization.model);
  const summary = current === "workflow" ? "Workflow · " + provider.default_model
    : current === "custom" ? localization.model : "Same as analysis";
  return (
    <Option title="Localization model" icon="radar" value={summary}>
      <ProviderForm label="Save localization" body={{ localization: choice }} dirty={dirty}
        disabled={missing || (mode === "custom" && !choice.model)} onSaved={onSaved}>
        <Field label="Use for root cause localization and Trace Flow">
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="analysis">Same as analysis</option>
            <option value="custom">Another model from the same provider</option>
            <option value="workflow">Use workflow model</option>
          </select>
        </Field>
        {mode === "custom" && (
          <Field label="Localization model name" hint="Uses the saved analysis URL and API key.">
            <input required maxLength={120} value={model} spellCheck={false} onChange={(e) => setModel(e.target.value)} />
          </Field>
        )}
        {mode === "workflow" && <p className="muted">
          {missing ? "Set OPENAI_API_KEY on the server before using the workflow model."
            : <>Uses <strong>{provider.default_model}</strong> at {provider.base_url} with the workflow key.</>}
        </p>}
      </ProviderForm>
    </Option>
  );
}

function Workflow({ provider, onSaved }) {
  const [url, setUrl] = useState(provider.base_url);
  const [model, setModel] = useState(provider.default_model);
  const dirty = url.trim() !== provider.base_url || model.trim() !== provider.default_model;
  return (
    <Option title="Workflow model" icon="workflow"
      value={provider.openai_key_configured ? provider.default_model : "Not configured"}>
      <ProviderForm label="Save workflow" dirty={dirty} disabled={!url.trim() || !model.trim()}
        body={{ base_url: url.trim(), default_model: model.trim() }} onSaved={onSaved}>
        <p className="muted">For workflows and OpenAI executors started by TraceSpider. Independently started agents keep their own settings.</p>
        <Field label="Workflow API base URL" hint={provider.openai_key_configured
          ? "Requests to this URL use OPENAI_API_KEY from the server."
          : "Set OPENAI_API_KEY on the server to enable this provider."}>
          <input type="url" required maxLength={300} value={url} onChange={(e) => setUrl(e.target.value)} />
        </Field>
        <Field label="Workflow model name">
          <input required maxLength={120} value={model} onChange={(e) => setModel(e.target.value)} />
        </Field>
      </ProviderForm>
    </Option>
  );
}

export default function SettingsPage({ onProviderSaved }) {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { meta(true).then(setInfo).catch(setError); }, []);
  function update(next) {
    setInfo(next);
    onProviderSaved?.(next);
  }
  if (!info) return <div className="page">{error ? <ErrorBox error={error} /> : <p role="status">Loading settings…</p>}</div>;
  return (
    <div className="page settings-page">
      <div className="page-head"><h1>Settings</h1></div>
      <AnalysisModel onSaved={update} hasLocalizationOverride={info.localization.use_shared_provider || !!info.localization.model} />
      <h2>Optional settings</h2>
      <div className="card">
        <Localization info={info} onSaved={update} />
        <Workflow provider={info.provider} onSaved={update} />
        <Option title="Trace collection" icon="plug" value="OTLP / HTTP">
          <Field label="OTLP/HTTP endpoint" hint="Send traces from your agent to this address.">
            <input readOnly value={info.otlp_endpoint} onFocus={(e) => e.target.select()} />
          </Field>
        </Option>
      </div>
      {info.recovered_runs.length > 0 && (
        <p className="muted">{info.recovered_runs.length} interrupted {info.recovered_runs.length === 1 ? "run can" : "runs can"} be resumed from <a href="#/runs">Runs</a>.</p>
      )}
    </div>
  );
}
