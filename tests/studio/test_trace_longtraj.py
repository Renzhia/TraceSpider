import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from m1_local.studio import app as app_module, trace_inference

BASE = "http://127.0.0.1:8100"


def _trace(client, count):
    roles = ["user", "assistant", "tool", "assistant"]
    history = [{"step": i * 2, "role": roles[i % len(roles)], "name": roles[i % len(roles)],
                "content": f"Recorded step {i}"} for i in range(count)]
    client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
    imported = client.post("/api/traces/import", json={"filename": "longrca.json", "content": json.dumps({
        "question_ID": "longtraj-demo", "history": history,
    })})
    assert imported.status_code == 200, imported.text
    return f"/api/runs/{imported.json()['runs'][0]}/htir"


def _edge(source, target, kind):
    return {"src": source, "dst": target, "kind": kind, "entity": f"{kind} relation",
            "rationale": "Native rationale"}


def _keys(links, graph):
    numbers = {step["id"]: step["step"] for step in graph["steps"]}
    return [(numbers[link["from"]], numbers[link["to"]], link["kind"]) for link in links]


def test_longtraj_import_preserves_types_and_positional_edges_across_restarts(tmp_path):
    roles = ["user", "assistant", "tool", "assistant"]
    metadata = [{"index": i, "role": role, "name": role, "tier": "keep", "text": f"Recorded step {i}"}
                for i, role in enumerate(roles)]
    artifact = {"task_id": "longtraj-demo", "n_steps": 4, "model": "qwen-export",
                "flow": {"anchors": [3], "edges": [_edge(1, 2, "data"), _edge(1, 2, "control"), _edge(0, 3, "data")]},
                "steps": metadata}
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 4)
        before = client.get(path).json()
        response = client.post(path + "/longtraj/import", json={"content": json.dumps(artifact)})
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["origin"] == "imported" and result["edge_count"] == 3
        assert _keys(result["links"], before) == [(2, 4, "data"), (2, 4, "control"), (0, 6, "data")]
        assert result["anchor_ids"] == [before["steps"][3]["id"]]
        assert all(link["reason"] == "Native rationale" for link in result["links"])
        assert client.get(path + "/inference").json()["result"] is None
        assert client.get(path).json() == before
        for broken in ({**artifact, "task_id": "other"},
                       {**artifact, "steps": [{**metadata[0], "text": "Different here!"}, *metadata[1:]]},
                       {**artifact, "flow": {"edges": [_edge(3, 0, "data")]}}):
            assert client.post(path + "/longtraj/import", json={"content": json.dumps(broken)}).status_code == 400
        assert client.get(path + "/longtraj").json()["result"] == result

    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        assert client.get(path + "/longtraj").json()["result"] == result


def test_longtraj_run_uses_native_windows_and_leaves_native_links_unfiltered(tmp_path, monkeypatch):
    pytest.importorskip("longtraj.tracing")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model_name": "test-longtraj"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    calls = []

    class Model:
        model = "test-longtraj"
        usage = {"calls": 2}

        def __init__(self, **kwargs):
            assert kwargs["cache_dir"] == str(tmp_path / "htir-longtraj" / "cache")

        def generate_obj(self, prompt, **kwargs):
            start = int(re.search(r"STEPS TO ANALYSE NOW \(full text, indices (\d+)", prompt)[1])
            calls.append(start)
            assert "TRAJECTORY DIGEST" in prompt
            if start == 20:
                return {}
            return {"edges": [_edge(1, 2, "data"), _edge(0, 3, "control"), _edge(1, 3, "control")]}

    monkeypatch.setattr(trace_inference, "_client_class", lambda: Model)
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 21)
        graph = client.get(path).json()
        endpoint = path + "/longtraj"
        assert client.get(endpoint).json()["result"] is None and calls == []
        assert client.post(endpoint).status_code == 202
        for _ in range(150):
            state = client.get(endpoint).json()
            if state["task"]["status"] != "running":
                break
            time.sleep(.01)
        result = state["result"]
        assert sorted(calls) == [0, 20]
        assert result["status"] == "partial" and result["completed_windows"] == 1
        assert _keys(result["links"], graph) == [(2, 4, "data"), (0, 6, "control"), (2, 6, "control")]
        assert client.get(path + "/inference").json()["result"] is None
