import json
import re
import threading
import time

from fastapi.testclient import TestClient

from m1_local.studio import app as app_module, trace_inference
from m1_local.studio.trace_evidence import EvidenceIndex


def test_model_inference_is_opt_in_grounded_and_keeps_the_last_usable_result(tmp_path, monkeypatch):
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model_name": "shared-model"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    release = threading.Event()
    calls = []

    class Model:
        fail = False

        def __init__(self, *, config, cache_dir):
            assert config == str(tmp_path / "model.json")
            assert cache_dir == str(tmp_path / "htir-experiments" / "cache")
            self.model = "shared-model"
            self.usage = {"calls": 3}

        def generate_obj(self, prompt, **kwargs):
            start = int(re.match(r"Find links into positions (\d+)", prompt)[1])
            calls.append(start)
            assert release.wait(3)
            if self.fail or start == 20:
                return {}  # A truncated response is a failed window, not a valid empty graph.
            if start == 40:
                return {"edges": []}
            target, source = re.search(r"^S1: target (E\d+); earlier (E\d+)$", prompt, re.M).groups()
            valid = {"source_ref": source, "target_ref": target, "kind": "data", "entity": "Reuse source",
                     "rationale": "The later action quotes the result.", "target_quote": "Fabricated target excerpt"}
            return {"edges": [valid, {**valid, "target_ref": [target]}, {**valid, "source_ref": target},
                              {**valid, "target_ref": source}, {**valid, "source_ref": "E999"},
                              {**valid, "target_ref": [target, source]}]}

    monkeypatch.setattr(trace_inference, "_client_class", lambda: Model)

    def finished(client, path):
        for _ in range(150):
            state = client.get(path).json()
            if state["task"]["status"] != "running":
                return state
            time.sleep(.01)
        raise AssertionError("Model inference did not finish")

    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url="http://127.0.0.1:8100") as client:
        client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
        history = [{"step": position, "role": "assistant", "name": "Agent",
                    "content": f"Recorded token at position {position}"} for position in range(45)]
        imported = client.post("/api/traces/import", json={"filename": "trace.json", "content": json.dumps({
            "trajectory_id": "inference-demo", "history": history,
        })})
        assert imported.status_code == 200, imported.text
        run = imported.json()["runs"][0]
        graph_path = f"/api/runs/{run}/htir"
        path = graph_path + "/inference"
        baseline = client.get(graph_path).json()
        state = client.get(path).json()
        assert state["available"] and state["result"] is None and not calls
        started = client.post(path)
        assert started.status_code == 202 and started.json()["total"] == 3
        assert client.get(path).json()["task"]["status"] == "running"
        assert client.post(path).status_code == 409
        release.set()
        state = finished(client, path)
        result = state["result"]
        assert state["task"]["status"] == result["status"] == "partial"
        assert sorted(calls) == [0, 20, 40]
        assert [window["status"] for window in result["windows"]] == ["done", "failed", "done"]
        assert result["windows"][0]["rejected"] == {"duplicate": 1, "invalid_pair": 2, "invalid_reference": 2}
        assert result["links"] == []
        link, = result["candidate_links"]
        assert link["confidence"] == "inferred" and link["limitation"]
        assert [item["excerpt"] for item in link["evidence"]] == [
            "Recorded token at position 0", "Recorded token at position 1"]
        assert client.get(graph_path).json() == baseline

        Model.fail = True
        assert client.post(path).status_code == 202
        state = finished(client, path)
        assert state["task"]["status"] == "failed" and state["result"] == result

    with TestClient(app_module.create_app(tmp_path, seed_demo=False), base_url="http://127.0.0.1:8100") as client:
        state = client.get(path).json()
        assert state["task"] is None and state["result"] == result


def test_targeted_evidence_keeps_a_long_range_read_and_the_ordering_inside_a_handoff():
    path = "/app/lib/executor.py"
    receipt = f"Here's the result of running \x60cat -n\x60 on {path}:\n10\tdef collect_tasks(self):\n11\t    return fetch_jobs()"
    action = f"\x60\x60\x60view path={path}\n\x60\x60\x60"
    filler = ("Unrelated context, unrelated context.\n" * 100)
    plan = filler + f"In {path}, resolve delegation BEFORE calling collect_tasks().\n" + filler
    edit = (f"Resolve delegation before calling collect_tasks().\nThis follows the implementation plan.\n"
            f"I will now edit the file.\n\n\x60\x60\x60str_replace path={path}\n"
            "<<<<<< OLD\ndef collect_tasks(self):\n    return fetch_jobs()\n<<<<<< NEW\n"
            "def collect_tasks(self):\n    resolve_delegation()\n    return fetch_jobs()\n\x60\x60\x60")
    steps = [{"span_id": str(i), "step": i, "kind": "agent", "agent": "ActionAgent", "output": filler}
             for i in range(40)]
    steps[1].update(agent="DiagnostAgent (-> ActionAgent)", output=plan)
    steps[3].update(agent="DiagnostAgent", output=action)
    steps[4].update(kind="tool", agent="Computer_terminal", output=receipt)
    steps[6]["output"] = action
    steps[7].update(kind="tool", agent="Computer_terminal", output=receipt)
    steps[8].update(agent="DiagnostAgent", output=action)
    steps[9].update(kind="tool", agent="Computer_terminal", output=receipt)
    steps[32]["output"] = edit
    index = EvidenceIndex(trace_inference._snapshot(steps))
    window = index.window(20, 40)
    refs = {window.excerpts[ref].position: ref for ref in window.sources[32]}
    assert "resolve delegation BEFORE calling collect_tasks" in window.excerpts[refs[1]].text
    assert "def collect_tasks(self):" in window.excerpts[refs[7]].text
    assert 4 not in refs and 9 not in refs
    target = next(ref for ref in window.targets[32] if "def collect_tasks(self):\n    return fetch_jobs()" in window.excerpts[ref].text)
    next_action = next(ref for ref in window.targets[32] if window.excerpts[ref].text.startswith("Resolve delegation"))
    links, rejected = trace_inference._validate(index, window, [
        {"source_ref": refs[31], "target_ref": target, "kind": "data", "entity": "Generic context",
         "rationale": "The previous step provides context."},
        {"source_ref": refs[1], "target_ref": next_action, "kind": "data", "entity": "Delegated order",
         "rationale": "The edit follows the order in the plan."},
        {"source_ref": refs[7], "target_ref": target, "kind": "control", "entity": "Reuse old code",
         "rationale": f"The function from {refs[7]} appears in {target}."},
    ])
    assert rejected == {"redundant_parent": 1}
    assert [(link["from"], link["to"], link["kind"]) for link in links] == [("7", "32", "data"), ("1", "32", "data")]
    assert links[0]["reason"] == "The function from S7 appears in S32."
    assert links[0]["evidence"][0]["excerpt"] in receipt


def test_repeated_reads_are_excluded_from_evidence_candidates():
    command = "\x60\x60\x60view path=/app\n\x60\x60\x60"
    result = "Here's the files and directories up to 2 levels deep in /app, excluding hidden items:\n/app/README"
    steps = [{"span_id": str(i), "step": i, "kind": kind, "output": output} for i, (kind, output) in enumerate([
        ("agent", command), ("tool", result), ("agent", command), ("tool", result),
    ])]
    index = EvidenceIndex(trace_inference._snapshot(steps))
    window = index.window(0, 4)
    assert index.independent_reads(1, 3)
    assert all(window.excerpts[ref].position != 1 for ref in window.sources[3])
    assert any(window.excerpts[ref].position == 2 for ref in window.sources[3])
    source, target = next(iter(window.targets[1])), next(iter(window.targets[3]))
    window.sources[3].add(source)
    links, rejected = trace_inference._validate(index, window, [
        {"source_ref": source, "target_ref": target, "kind": "data", "entity": "Same listing",
         "rationale": "Both steps show the same directory listing."},
    ])
    assert not links and rejected == {"independent_reads": 1}


def test_explicit_failed_test_rerun_is_control_flow():
    original_test = "\x60\x60\x60bash\npytest tests -x\n\x60\x60\x60"
    failure = "FAILED tests/test_task.py::test_edit - KeyError: 'task'"
    rerun = "The test failed. Let me isolate it.\n\x60\x60\x60bash\npytest tests/test_task.py -v\n\x60\x60\x60"
    index = EvidenceIndex(trace_inference._snapshot([
        {"span_id": "initial-test", "step": 166, "kind": "agent", "output": original_test},
        {"span_id": "tool", "step": 167, "kind": "tool", "output": failure},
        {"span_id": "agent", "step": 168, "kind": "agent", "output": rerun},
    ]))
    window = index.window(0, 3)
    target = next(ref for ref in window.targets[2] if "pytest" in window.excerpts[ref].text)
    candidates = {window.excerpts[ref].position: ref for ref in window.sources[2]}
    links, rejected = trace_inference._validate(index, window, [
        {"source_ref": candidates[1], "target_ref": target, "kind": "data",
         "entity": "Rerun the test", "rationale": "The failure led to an isolated rerun."},
        {"source_ref": candidates[0], "target_ref": list(window.targets[2]), "kind": "control",
         "entity": "Rerun the test", "rationale": "The earlier command's failure led to an isolated rerun."},
    ])
    assert len(links) == 1 and sum(rejected.values()) == 1
    assert links[0]["kind"] == "control" and links[0]["from"] == "tool"


def test_saved_edges_are_reviewed_without_rerunning_or_overwriting_the_report(tmp_path, monkeypatch):
    path = "/app/worker.py"
    view = f"```view path={path}\n```"
    receipt = f"Here's the result of running `cat -n` on {path}:\n10\tdef collect_tasks():"
    cat = f"```bash\ncat {path}\n```"
    acknowledgement = "Your thought has been logged."
    steps = [{"step": i, "span_id": str(i), "kind": kind, "agent": "Agent" if kind == "agent" else "Terminal",
              "output": output}
             for i, (kind, output) in enumerate([
                 ("agent", view), ("tool", receipt), ("agent", cat), ("tool", "def collect_tasks():"),
                 ("agent", "Think about the issue."), ("tool", acknowledgement),
                 ("agent", "Think about the report."), ("tool", acknowledgement),
             ])]

    def link(source, target, kind):
        return {"id": f"{source}:{target}:{kind}", "from": str(source), "to": str(target), "kind": kind,
                "relation": "model", "label": "Proposed link", "reason": "Proposed by model", "confidence": "inferred",
                "evidence": [{"step_id": str(i), "field": "output", "excerpt": steps[i]["output"]}
                             for i in (source, target)]}

    records = trace_inference._snapshot(steps)
    invented = link(2, 6, "data")
    invented["evidence"][1]["excerpt"] = "Made-up evidence"
    report = {"run_id": "saved-run", "task_id": "previous-run", "fingerprint": trace_inference._fingerprint(records),
              "links": [link(0, 1, "data"), link(0, 1, "control"), link(1, 3, "data"),
                        link(5, 7, "control"), link(2, 6, "control"), invented]}
    inference = trace_inference.TraceInference(tmp_path)
    inference._save(report)
    monkeypatch.setattr(trace_inference, "_model_settings", lambda: ("", "No API configured"))
    result = inference.status("saved-run", steps)["result"]
    supported, = result["links"]
    assert (supported["from"], supported["to"], supported["kind"]) == ("0", "1", "control")
    assert supported["label"] == "Execute tool action" and "additional_evidence" not in supported
    assert result["candidate_links"] == [link(2, 6, "control")]
    assert json.loads(inference._file("saved-run").read_text()) == report
