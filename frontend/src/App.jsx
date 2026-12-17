import React, { useEffect, useRef, useState } from "react";
import { meta } from "./api.js";
import WorkflowsPage from "./pages/WorkflowsPage.jsx";
import EditorPage from "./pages/EditorPage.jsx";
import RunsPage from "./pages/RunsPage.jsx";
import RunDetailPage from "./pages/RunDetailPage.jsx";
import HarnessPage from "./pages/HarnessPage.jsx";
import IntegrationsPage from "./pages/IntegrationsPage.jsx";
import ConnectedPage from "./pages/ConnectedPage.jsx";
import SettingsPage from "./pages/SettingsPage.jsx";
import { Icon } from "./components/ui.jsx";

function useHashRoute() {
  const [hash, setHash] = useState(window.location.hash || `#/${DEFAULT_SECTION}`);
  useEffect(() => {
    const onChange = () => setHash(window.location.hash || `#/${DEFAULT_SECTION}`);
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return hash.replace(/^#/, "").split("?")[0].split("/").filter(Boolean);
}

// The product focuses on bringing in external agents (Connected agents) and external traces. Building workflows in the
// Studio (Workflows, Runs) and the Integrations test launcher stay available but are hidden from the sidebar; open
// them by URL (#/workflows, #/runs, #/integrations) or show them with localStorage "studio.showHidden" = "1".
const NAV = [
  { key: "workflows", label: "Workflows", icon: "flow", hidden: true },
  { key: "runs", label: "Runs", icon: "play", hidden: true },
  { key: "connected", label: "Connected agents", icon: "branch" },
  { key: "traces", label: "External traces", icon: "radar" },
  { key: "integrations", label: "Integrations", icon: "plug", hidden: true },
  { key: "settings", label: "Settings", icon: "gear" },
];
const DEFAULT_SECTION = "traces";

function showHidden() {
  try { return window.localStorage.getItem("studio.showHidden") === "1"; } catch { return false; }
}

function SidebarInfo({ info }) {
  const status = info ? "online" : info === null ? "offline" : "checking";
  const localization = info?.localization;
  const shared = localization?.use_shared_provider;
  const model = shared ? info.provider.default_model : localization?.model || localization?.configured_model;
  const mode = shared ? "Workflow" : localization?.model ? "Custom" : "Analysis";
  return (
    <div className="sidebar-info">
      <div className={"sidebar-status is-" + status} role="status">
        <span className="sidebar-status-dot" aria-hidden="true" />
        {status === "online" ? "Studio online" : status === "offline" ? "Server unavailable" : "Checking connection…"}
      </div>
      <a className="sidebar-model" href="#/settings" title={model ? `${model} · ${mode}` : undefined}>
        <span>Localization</span>
        <span className="sidebar-model-selection">
          <strong>{model || (info ? "Unconfigured" : "—")}</strong>
          {model && <span>{mode}</span>}
        </span>
      </a>
    </div>
  );
}

export default function App() {
  const parts = useHashRoute();
  const [sidebarInfo, setSidebarInfo] = useState(undefined);
  const metaRevision = useRef(0);
  const [runSection, setRunSection] = useState(null);
  useEffect(() => {
    let active = true;
    const refresh = async () => {
      const revision = ++metaRevision.current;
      const info = await meta(true).catch(() => null);
      if (active && revision === metaRevision.current) setSidebarInfo(info);
    };
    const refreshVisible = () => { if (document.visibilityState === "visible") refresh(); };
    refresh();
    const timer = window.setInterval(refreshVisible, 30000);
    document.addEventListener("visibilitychange", refreshVisible);
    return () => {
      active = false;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refreshVisible);
    };
  }, []);
  const updateSidebarInfo = (info) => {
    metaRevision.current += 1;
    setSidebarInfo(info);
  };
  // A run page tells the shell which list it belongs to (Runs, Connected agents or External traces).
  useEffect(() => {
    const onNav = (e) => setRunSection(e.detail);
    window.addEventListener("studio:run-origin", onNav);
    return () => window.removeEventListener("studio:run-origin", onNav);
  }, []);
  const section = parts[0] || DEFAULT_SECTION;

  let page;
  if (section === "workflows" && parts[1]) page = <EditorPage key={parts[1]} workflowId={parts[1]} />;
  else if (section === "workflows") page = <WorkflowsPage />;
  else if (section === "runs" && parts[1]) page = <RunDetailPage key={parts[1]} runId={parts[1]} />;
  else if (section === "runs") page = <RunsPage origin="studio" />;
  else if (section === "harness" && parts[1]) page = <HarnessPage key={parts[1]} runId={parts[1]} />;
  else if (section === "harness") {
    page = (
      <div className="page">
        <h1>Trace Flow</h1>
        <p className="muted">
          Open a run and select “View Trace Flow” to see how control and data move between steps.
        </p>
        <a href="#/traces">Browse external traces</a> · <a href="#/connected">Connected agents</a>
      </div>
    );
  }
  else if (section === "traces") page = <RunsPage origin="external" />;
  else if (section === "connected") page = <ConnectedPage />;
  else if (section === "integrations") page = <IntegrationsPage />;
  else if (section === "settings") page = <SettingsPage onProviderSaved={updateSidebarInfo} />;
  else page = <ConnectedPage />;

  const activeKey = section === "runs" && parts[1] ? (runSection || "runs") : section;
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <img src="/favicon.svg" alt="" width="26" height="26" />
          <strong title="源生-溯因">TraceSpider</strong>
        </div>
        <nav>
          {NAV.filter((item) => !item.hidden || showHidden() || item.key === activeKey).map((item) => (
            <a key={item.key} href={`#/${item.key}`} className={activeKey === item.key ? "active" : ""}
              aria-current={activeKey === item.key ? "page" : undefined}>
              <Icon name={item.icon} /> {item.label}
            </a>
          ))}
        </nav>
        <SidebarInfo info={sidebarInfo} />
      </aside>
      <main className="main">{page}</main>
    </div>
  );
}
