import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

export function useTraceInference(runId, enabled, engine = "inference") {
  const path = "/api/runs/" + runId + "/htir/" + engine;
  const [state, setState] = useState(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    if (!enabled || starting) return;
    let active = true;
    let timer;
    let running = false;
    const read = async () => {
      try {
        const result = await api(path);
        if (!active) return;
        setState((current) => result.result && result.result.task_id === current?.result?.task_id
          ? { ...result, result: current.result } : result);
        setError("");
        running = result.task?.status === "running";
      } catch (failure) {
        if (active) setError(failure.message);
      }
      if (active && running) timer = setTimeout(read, 1000);
    };
    read();
    return () => { active = false; clearTimeout(timer); };
  }, [enabled, path, starting]);

  const start = async () => {
    if (starting || state?.task?.status === "running") return;
    setStarting(true);
    setError("");
    try {
      const task = await api(path, { method: "POST" });
      setState((current) => ({ ...current, task }));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setStarting(false);
    }
  };

  const importResult = async (file) => {
    setStarting(true);
    setError("");
    try {
      const imported = await api(path + "/import", {
        method: "POST", body: { filename: file.name, content: await file.text() },
      });
      setState(imported);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setStarting(false);
    }
  };

  return { state, error, starting, start, importResult };
}

export default function TraceInferenceStatus({ inference, longTraj = false }) {
  const { state, error, starting, start, importResult } = inference;
  const upload = useRef(null);
  const { task, result, model, available, unavailable_reason: unavailable, stale } = state || {};
  const running = task?.status === "running";
  const failed = task?.status === "failed";
  const missing = !state && !error;
  const finished = result?.windows?.length || 0;
  const failedWindows = result?.windows?.filter((window) => window.status === "failed") || [];
  const missingRanges = failedWindows.map((window) => `S${window.first_step}–S${window.last_step}`);
  const resultSummary = result && (longTraj
    ? `${result.model} · ${result.origin === "imported" ? "Imported" : result.origin === "localization" ? "From localization" : result.completed_windows + " / " + result.total_windows + " windows analyzed"} · ${result.links.length} links`
    : `${result.model || model || "Model"} · ${finished - failedWindows.length} / ${finished} windows analyzed · ${result.links.length} supported links`);
  return (
    <div className="trace-inference-status">
      <button type="button" className="small" onClick={start} disabled={!available || running || starting}>
        {running ? "Running inference…" : longTraj ? "Run LongTraj" : "Run inference"}
      </button>
      {longTraj && <>
        <button type="button" className="small" onClick={() => upload.current?.click()} disabled={running || starting}>
          Import LongTraj result
        </button>
        <input type="file" hidden ref={upload} accept=".json,application/json" onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) importResult(file);
        }} />
      </>}
      <div className="trace-inference-summary">
        <span role="status">
          {missing ? "Loading inference status…" :
            running ? `${task.model || model || "Model"} · ${task.completed + task.failed} / ${task.total} windows processed` :
            failed ? (task.error || "Inference failed.") :
            result ? resultSummary :
            unavailable || (stale ? "Trace updated. Run inference on the current steps." : "Run inference to scan this trace.")}
        </span>
        {result && failed && <span>Showing the previous result.</span>}
        {missingRanges.length > 0 && <span>Incomplete result · Failed windows {missingRanges.join(", ")}</span>}
        {longTraj && result?.status === "partial" && <span>Incomplete result · {result.total_windows - result.completed_windows} windows failed</span>}
        {error && <span role="alert">{error}</span>}
      </div>
    </div>
  );
}
