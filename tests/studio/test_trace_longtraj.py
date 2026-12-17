import hashlib
import json
import re
import threading
import time

import pytest
from fastapi.testclient import TestClient

from m1_local.studio import app as app_module, trace_longtraj

BASE = "http://127.0.0.1:8100"


def _trace(client, count, *, episode=False, terminates=False):
    roles = ["user", "assistant", "tool", "assistant"]
    history = [{"step": i * 2, "role": roles[i % len(roles)], "name": roles[i % len(roles)],
                "content": f"Recorded step {i}"} for i in range(count)]
    if episode:
        history[1]["name"] = "DiagnostAgent (-> ActionAgent)"
    if terminates:
        history[-1]["role"] = "exit"
    client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
    imported = client.post("/api/traces/import", json={"filename": "longrca.json", "content": json.dumps({
        "question_ID": "longtraj-demo", "history": history,
    })})
    assert imported.status_code == 200, imported.text
    return f"/api/runs/{imported.json()['runs'][0]}/htir"


def _flow_url(path):
    return path.removesuffix("/htir") + "/trace-flow"


def _edge(source, target, kind):
    return {"src": source, "dst": target, "kind": kind, "entity": f"{kind} relation",
            "rationale": "Native rationale"}


def _keys(links, graph):
    numbers = {step["id"]: step["step"] for step in graph["steps"]}
    return [(numbers[link["from"]], numbers[link["to"]], link["kind"]) for link in links]


def _wait(client, endpoint, status):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(endpoint)
        assert response.status_code == 200, response.text
        state = response.json()
        if status(state) != "running":
            return state
        time.sleep(.02)
    pytest.fail(f"Task did not finish at {endpoint}")


def _start_localize(client, path):
    endpoint = path.removesuffix("/htir") + "/localize"
    response = client.post(endpoint, json={})
    assert response.status_code == 200, response.text
    return f"/api/localize/{response.json()['id']}"


def _localize(client, path):
    return _wait(client, _start_localize(client, path), lambda state: state["status"])


def test_localization_settings_switch_model_and_preserve_independent_choice(tmp_path, monkeypatch):
    integration = pytest.importorskip("m1_local.longtraj.integration")
    llm_module = pytest.importorskip("m1_local.longtraj.llm")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model_name": "legacy-model"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    monkeypatch.setenv("OPENAI_API_KEY", "test-shared-key")
    used = []

    class Client:
        def __init__(self, *, model, base_url, api_key, **kwargs):
            assert base_url == "https://shared.example/v1" and api_key == "test-shared-key"
            assert kwargs["config"] == str(config)
            self.model = model

    class Engine:
        def __init__(self, *, model=None, llm=None, **kwargs):
            assert kwargs["config_path"] == str(config)
            self.model = llm.model if llm else model
            used.append(self.model)

        def locate(self, request, *, include_diagnostics):
            return {"critical_step": 2, "model": self.model, "diagnostics": {"flow": {"edges": [_edge(0, 2, "data")]}}}

    monkeypatch.setattr(integration, "AttributionEngine", Engine)
    monkeypatch.setattr(llm_module, "LLM", Client)
    provider = {"base_url": "https://shared.example/v1", "default_model": "executor-model"}
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 4)
        assert client.get("/api/localize/info").json()["model"] == "legacy-model"
        for shared, expected in [(True, "executor-model"), (False, "localizer-model")]:
            choice = {"use_shared_provider": shared, "model": "localizer-model"}
            saved = client.put("/api/settings/provider", json={**provider, "localization": choice})
            assert saved.is_success and "test-shared-key" not in saved.text
            assert client.get("/api/localize/info").json()["model"] == expected
            assert client.get(path + "/longtraj").json()["model"] == expected
            assert _localize(client, path)["model"] == expected
        assert used == ["executor-model", "localizer-model"]
        assert client.put("/api/settings/provider", json=provider).is_success

    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        assert client.get("/api/meta").json()["localization"]["model"] == "localizer-model"
        assert client.get("/api/localize/info").json()["model"] == "localizer-model"


def test_longtraj_import_preserves_types_and_positional_edges_across_restarts(tmp_path):
    roles = ["user", "assistant", "tool", "assistant"]
    metadata = [{"index": i, "role": role, "name": role, "tier": "keep", "text": f"Recorded step {i}",
                 "raw_chars": len(f"Recorded step {i}")}
                for i, role in enumerate(roles)]
    parallel = {**_edge(1, 2, "data"), "entity": "another data relation", "rationale": "Another reason"}
    artifact = {"task_id": "longtraj-demo", "n_steps": 4, "model": "qwen-export",
                "flow": {"anchors": [3], "edges": [_edge(1, 2, "data"), _edge(1, 2, "control"), parallel, _edge(0, 3, "data")]},
                "steps": metadata}
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 4)
        before = client.get(_flow_url(path)).json()
        run_id = path.split("/")[-2]
        old_path = tmp_path / "htir-experiments" / (hashlib.sha256(run_id.encode()).hexdigest() + ".json")
        old_path.parent.mkdir()
        old_path.write_text('{"links": []}')
        assert client.get(path + "/longtraj").json()["result"] is None
        response = client.post(path + "/longtraj/import", json={"content": json.dumps(artifact)})
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["origin"] == "imported" and result["edge_count"] == 4
        assert _keys(result["links"], before) == [(2, 4, "data"), (2, 4, "control"), (2, 4, "data"), (0, 6, "data")]
        assert result["anchor_ids"] == [before["steps"][3]["id"]]
        assert [link["reason"] for link in result["links"]] == [edge["rationale"] for edge in artifact["flow"]["edges"]]
        assert len({link["id"] for link in result["links"]}) == 4
        assert client.get(path + "/longtraj?summary=true").json()["result"]["edge_count"] == 4
        assert client.get(path + "/inference").json()["result"] == result
        assert client.get(path).json()["links"] == result["links"]
        graph = client.get(_flow_url(path)).json()
        assert graph["steps"] == before["steps"] and graph["links"] == result["links"]
        assert graph["has_flow"]
        assert old_path.read_text() == '{"links": []}'
        for broken in ({**artifact, "task_id": "other"},
                       {**artifact, "steps": [{**metadata[0], "text": "Different here!"}, *metadata[1:]]},
                       {**artifact, "flow": {"edges": [_edge(3, 0, "data")]}}):
            assert client.post(path + "/longtraj/import", json={"content": json.dumps(broken)}).status_code == 400
        assert client.get(path + "/longtraj").json()["result"] == result

    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        assert client.get(path + "/longtraj").json()["result"] == result
        assert client.get(_flow_url(path)).json() == graph


@pytest.fixture
def stub_localizer(tmp_path, monkeypatch):
    integration = pytest.importorskip("m1_local.longtraj.integration")
    specialized = pytest.importorskip("m1_local.longtraj.longrca_specialized")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model_name": "localization-model"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    calls = []

    class Engine:
        llm = object()
        flow = {"anchors": [2], "edges": [_edge(0, 2, "data")]}

        def __init__(self, **kwargs):
            assert kwargs["config_path"] == str(config)

        def locate(self, request, *, include_diagnostics):
            calls.append("main")
            assert include_diagnostics and request["steps"][2]["step"] == "4"
            assert request["steps"][-1]["role"] == "system"
            return {"critical_step": 2, "critical_step_id": "4", "model": "localization-model",
                    "diagnostics": {"flow": self.flow}}

    def locate_episode(trajectory, client):
        calls.append("episode")
        assert trajectory.steps[1].name == "DiagnostAgent (-> ActionAgent)"
        return {"critical_step": 2}

    monkeypatch.setattr(integration, "AttributionEngine", Engine)
    monkeypatch.setattr(specialized, "locate", locate_episode)
    return calls, Engine


@pytest.mark.parametrize("save_graph", [True, False])
def test_generic_localization_publishes_the_graph_it_used(tmp_path, monkeypatch, stub_localizer, save_graph):
    calls, engine = stub_localizer
    if not save_graph:
        engine.flow = None

    class UnexpectedClient:
        def __init__(self, **kwargs):
            pytest.fail("Standalone inference must not start after generic localization")

    monkeypatch.setattr(trace_longtraj, "_client_class", lambda: UnexpectedClient)
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 4, terminates=True)
        graph = client.get(_flow_url(path)).json()
        located = _localize(client, path)
        assert calls == ["main"]
        assert located["status"] == "done"
        assert located["step"] == 4 and located["span_id"] == graph["steps"][2]["id"]
        assert client.get(_flow_url(path)).json()["focus"]["step_id"] == located["span_id"]
        if not save_graph:
            assert located["flow_error"]
            assert client.get(path + "/longtraj").json()["result"] is None
            return
        assert located["flow_error"] is None
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        endpoint = path + "/longtraj"
        state = client.get(endpoint).json()
        assert state["task"] is None
        assert state["result"]["origin"] == "localization"
        assert state["result"]["task_id"] == located["id"]
        assert state["result"]["total_windows"] is None
        assert _keys(state["result"]["links"], graph) == [(0, 4, "data")]
        assert "links" not in client.get(endpoint + "?summary=true").json()["result"]
        assert client.get(path + "/longtraj").json()["result"] == state["result"]


@pytest.mark.parametrize("initial", ["complete", "partial", "missing", "failed"])
def test_episode_localization_reuses_or_starts_inference(tmp_path, monkeypatch, stub_localizer, initial):
    localization_calls, _ = stub_localizer
    calls = []
    release = threading.Event()
    started = threading.Event()

    class Model:
        model = "graph-model"
        usage = {"calls": 1}

        def __init__(self, **kwargs):
            assert kwargs["config"] == str(tmp_path / "htir-longtraj" / "model-config.json")

        def generate_obj(self, prompt, **kwargs):
            calls.append(prompt)
            started.set()
            assert release.wait(5)
            return {} if initial == "failed" and len(calls) == 1 else {"edges": [_edge(1, 2, "control")]}

    monkeypatch.setattr(trace_longtraj, "_client_class", lambda: Model)
    config = tmp_path / "htir-longtraj" / "model-config.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"model_name": "graph-model"}))
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 4, episode=True)
        endpoint = path + "/longtraj"
        if initial in {"complete", "partial"}:
            response = client.post(endpoint + "/import", json={"content": json.dumps({
                "task_id": "longtraj-demo", "n_steps": 4, "model": "imported-model",
                "flow": {"edges": [_edge(0, 2, "data")]},
            })})
            assert response.status_code == 200, response.text
            previous = response.json()["result"]
            if initial == "partial":
                report_path = next(config.parent.glob("[0-9a-f]" * 64 + ".json"))
                report = json.loads(report_path.read_text())
                report.update(status="partial", total_windows=2, completed_windows=1)
                report_path.write_text(json.dumps(report))
        localization = _start_localize(client, path)
        if initial != "complete":
            try:
                assert started.wait(3)
                assert client.get(localization).json()["status"] == "running"
                assert client.get(endpoint + "?summary=true").json()["task"]["status"] == "running"
                assert client.post(endpoint).status_code == 409
            finally:
                release.set()
        located = _wait(client, localization, lambda state: state["status"])
        graph = client.get(_flow_url(path)).json()
        assert located["step"] == 4 and located["span_id"] == graph["steps"][2]["id"]
        assert located["status"] == "done"
        assert localization_calls == ["episode"]
        assert graph["focus"]["step_id"] == located["span_id"]
        state = client.get(endpoint).json()
        if initial == "complete":
            assert located["flow_error"] is None
            assert state["result"] == previous and graph["links"] == previous["links"]
            assert calls == []
            return
        assert len(calls) == 1
        if initial == "failed":
            assert located["flow_error"]
            assert state["task"]["status"] == "failed" and state["result"] is None
            assert graph["has_flow"] is False
            return
        assert located["flow_error"] is None
        assert state["result"]["origin"] == "generated" and state["result"]["model"] == "graph-model"
        assert _keys(graph["links"], graph) == [(2, 4, "control")]


def test_longtraj_run_uses_native_windows_and_leaves_native_links_unfiltered(tmp_path, monkeypatch):
    pytest.importorskip("m1_local.longtraj.tracing")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model_name": "shared-model"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    inference_config = tmp_path / "htir-longtraj" / "model-config.json"
    inference_config.parent.mkdir()
    inference_config.write_text(json.dumps({"model_name": "test-longtraj"}))
    calls = []
    release = threading.Event()

    class Model:
        model = "test-longtraj"
        usage = {"calls": 2}

        def __init__(self, **kwargs):
            assert kwargs["cache_dir"] == str(tmp_path / "htir-longtraj" / "cache")
            assert kwargs["config"] == str(inference_config)

        def generate_obj(self, prompt, **kwargs):
            start = int(re.search(r"STEPS TO ANALYSE NOW \(full text, indices (\d+)", prompt)[1])
            calls.append(start)
            assert "TRAJECTORY DIGEST" in prompt
            assert release.wait(3)
            if start == 20:
                return {}
            return {"edges": [_edge(1, 2, "data"), _edge(0, 3, "control"), _edge(1, 3, "control")]}

    monkeypatch.setattr(trace_longtraj, "_client_class", lambda: Model)
    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url=BASE) as client:
        path = _trace(client, 21)
        graph = client.get(_flow_url(path)).json()
        endpoint = path + "/longtraj"
        ready = client.get(endpoint).json()
        assert ready["model"] == "test-longtraj" and ready["result"] is None and calls == []
        assert client.post(endpoint).status_code == 202
        assert client.post(path + "/longtraj").status_code == 409
        release.set()
        for _ in range(150):
            state = client.get(endpoint).json()
            if state["task"]["status"] != "running":
                break
            time.sleep(.01)
        result = state["result"]
        assert sorted(calls) == [0, 20]
        assert result["status"] == "partial" and result["completed_windows"] == 1
        assert _keys(result["links"], graph) == [(2, 4, "data"), (0, 6, "control"), (2, 6, "control")]
        assert client.get(path + "/longtraj").json()["result"] == result
