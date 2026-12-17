import json

import pytest
from fastapi.testclient import TestClient

from m1_local.studio import analyzer, app as app_module, trace_longtraj
from m1_local.studio.trace_links import trace_steps

BASE = "http://127.0.0.1:8100"


def test_steps_keep_distinct_span_ids_when_numbers_repeat():
    steps = [
        {"step": 7, "span_id": "s-a", "kind": "agent", "agent": "First"},
        {"step": 7, "span_id": "s-b", "kind": "agent", "agent": "Second"},
    ]
    assert [(node["id"], node["step"]) for node in trace_steps(steps, [])] == [("s-a", 7), ("s-b", 7)]


def test_trace_flow_get_reads_steps_without_running_analysis_or_inference(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("reading Trace Flow must not compile analysis or configure inference")

    monkeypatch.setattr(analyzer, "export_artifacts", fail)
    monkeypatch.setattr(trace_longtraj, "_model_settings", fail)
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
        imported = client.post("/api/traces/import", json={"filename": "trace.json", "content": json.dumps({
            "trajectory_id": "trace-steps",
            "history": [
                {"step": 1, "role": "assistant", "name": "Agent", "content": "Read",
                 "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]},
                {"step": 7, "role": "tool", "name": "read", "tool_call_id": "c1", "content": "value"},
            ],
        })})
        assert imported.status_code == 200, imported.text
        run_id = imported.json()["runs"][0]
        path = f"/api/runs/{run_id}"
        response = client.get(path + "/trace-flow")
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        data = response.json()
        assert data["trace_name"] == client.get(path).json()["workflow_name"]
        assert [node["step"] for node in data["steps"]] == [1, 7]
        assert [node["response"] for node in data["steps"]] == ["Read", "value"]
        assert data["links"] == [] and data["has_flow"] is False
        assert client.get(path + "/htir").json() == data
        assert client.get("/api/runs/run_missing/trace-flow").status_code == 404
        monkeypatch.setattr(app_module, "build_steps", lambda spans: [])
        assert client.get(path + "/trace-flow").status_code == 400
