"""Repair-proposal bridge (studio/fixer.py, /api/fix*, HarnessFix operator registry).

Two halves under test. The operator card is pure table lookup, so it is tested directly against
HarnessFix's own registry. The model call is exercised in ``dry_run`` — the whole flow minus the LLM:
trajectory export, prompt assembly, normalisation and the stored record.
"""
import pytest
from fastapi.testclient import TestClient

from m1_local.studio import fixer
from m1_local.studio.app import create_app

BASE = "http://127.0.0.1:8100"


def _analysis(**overrides):
    base = {"responsible_step": 3, "mode": "anchored", "anchor_step": 3,
            "headline": "The action parser drops any command that is not inside a fenced block.",
            "explanation": "Step 3 parsed no action from the model output and returned an empty list. "
                           "The action parser only reads fenced blocks, so a bare command is dropped.",
            "affected_component": "format_parsing", "defect_class": "parsing",
            "severity": "high", "confidence": "high", "evidence": [{"step": 3, "what": "empty action list"}]}
    return {**base, **overrides}


def _bound(root="/tmp/agent-tree", mode="swe"):
    """What ``resolve`` returns once someone has recorded a directory for the run."""
    return {"bound": True, "mode": mode, "root": root, "note": "", "because": f"bound by hand to {root}"}


def test_operator_card_covers_every_defect_class():
    """Any class the analysis can name lands on an operator that targets that class — no fallbacks."""
    module, reason = fixer._registry()
    if module is None:
        pytest.skip(f"HarnessFix not available: {reason}")
    for defect in module.DEFECT_CLASSES:
        card = fixer.operator_card(_analysis(defect_class=defect, affected_component="",
                                             headline="", explanation=""),
                                   harness=_bound())
        assert card["family"], defect
        assert defect in module.OPERATOR_REGISTRY[card["family"]].target_defect_classes, defect
        assert card["family"] in card["candidates"], defect
        assert card["allowed_paths"] == module.operator_allowed_paths("swe", card["family"])


def test_unbound_card_gives_the_direction_and_no_files():
    """No bound directory means no claim about files: the operator and its metrics stay, the
    whitelist does not. This is the state every imported trace starts in."""
    card = fixer.operator_card(_analysis(defect_class="parsing", affected_component="format_parsing"))
    assert card["direction_only"] is True and card["harness"]["bound"] is False
    assert card["family"] == "parser" and card["target_metrics"] and card["validation_thresholds"]
    assert card["allowed_paths"] == [] and card["path_note"]
    with pytest.raises(RuntimeError):
        fixer.build_prompt([], "task", _analysis(), card, "", "", 3)


def test_operator_card_is_not_hijacked_by_prose_keywords():
    """HarnessFix's ``recommend_operator_family`` scores keyword hits over the whole record, where a
    stray "memory" / "gate" in the prose wins. The card only feeds it the class and the component, and
    still requires the answer to target that class."""
    module, reason = fixer._registry()
    if module is None:
        pytest.skip(f"HarnessFix not available: {reason}")
    prose = "The memory of the previous attempt was gated away and the artifact was lost."
    card = fixer.operator_card(_analysis(defect_class="other", headline="", explanation=prose),
                               harness=_bound())
    assert card["family"] in card["candidates"]
    assert card["family"] not in {"memory", "gate"}, card["family"]
    # the class the analysis could not name is inferred, and the card says so
    assert card["analysis_defect_class"] == "other"
    assert card["class_source"] == "inferred"
    assert card["confidence"] == "inferred"


def test_bound_card_paths_are_relative_to_that_directory():
    """``swe_allowed_paths`` are relative to whatever checkout the run was bound to."""
    card = fixer.operator_card(_analysis(defect_class="parsing", affected_component="format_parsing"),
                               harness=_bound())
    assert card["allowed_paths"] == ["src/minisweagent/config/benchmarks/swebench.yaml"]
    assert card["path_root"] == "/tmp/agent-tree" and card["direction_only"] is False
    assert card["target_metrics"] and card["validation_thresholds"]
    assert set(card["validation_thresholds"]) == {"delta_min", "max_regressions", "max_cost_ratio"}


def test_build_prompt_states_the_operator_the_whitelist_and_one_change():
    steps = [{"step": n, "kind": "llm", "agent": "A", "output": f"message {n} about src/minisweagent/agents/default.py"}
             for n in range(1, 6)]
    card = fixer.operator_card(_analysis(), harness=_bound())
    prompted = fixer.build_prompt(steps, "task", _analysis(), card, "summary", "htir", 3)
    assert "## Root cause analysis — step 3" in prompted
    assert "## Repair operator — " + card["family"] in prompted
    assert "ALLOWED PATHS" in prompted and f"{card['path_root']}/{card['allowed_paths'][0]}" in prompted
    assert "## Target candidates" in prompted
    assert "'or'" in prompted and "one change" in prompted.lower()
    for key in ("target_file", "target_symbol", "change", "behavior_delta", "verification", "risk_level"):
        assert f'"{key}"' in prompted
    assert "insufficient_evidence" in prompted
    # the anchor is settled here too: a proposal never re-locates
    assert "Do not propose a fix for a different step" in prompted


def test_normalize_keeps_an_out_of_whitelist_path_visible():
    card = fixer.operator_card(_analysis(), harness=_bound())
    out = fixer.normalize({"target_file": "./src/evil.py", "target_symbol": "f", "change": "c",
                           "behavior_delta": "d", "verification": "v", "risk_level": "HIGH"},
                          _analysis(), card, "ana_x")
    assert out["status"] == "ok" and out["outside_allowlist"] is True
    assert out["target_file"] == "src/evil.py"      # kept as-is, not rewritten into the whitelist
    assert out["risk_level"] == "high" and out["anchor_step"] == 3
    assert out["operator"]["family"] == card["family"]

    inside = fixer.normalize({"target_file": card["path_root"] + "/" + card["allowed_paths"][0],
                              "target_symbol": "SwebenchConfig", "change": "c"}, _analysis(), card)
    assert inside["outside_allowlist"] is False and inside["target_file"] == card["allowed_paths"][0]

    # a quote with some directory in front of it is the same file, not an out-of-bounds one
    deeper = fixer.normalize({"target_file": "mini-swe-agent/" + card["allowed_paths"][0],
                              "target_symbol": "SwebenchConfig", "change": "c"}, _analysis(), card)
    assert deeper["outside_allowlist"] is False and deeper["target_file"] == card["allowed_paths"][0]


def test_normalize_reports_insufficient_evidence():
    card = fixer.operator_card(_analysis(), harness=_bound())
    out = fixer.normalize({"insufficient_evidence": True, "why": "the step shows no parse attempt"},
                          _analysis(), card)
    assert out["status"] == "unknown" and "parse attempt" in out["why"]
    assert "target_file" not in out


def test_suggested_root_can_be_overridden(monkeypatch):
    monkeypatch.setenv("HARNESSFIX_SWE_ROOT", "/tmp/agent-tree")
    assert str(fixer.suggested_root()) == "/tmp/agent-tree"


def test_resolve_reports_why_nothing_is_bound(client, tmp_path):
    """An imported run has no binding and says why; a binding to a missing directory does not count."""
    run_id = _run(client)
    state = client.get(f"/api/runs/{run_id}/harness").json()
    assert state["bound"] is False and state["origin"] == "studio" and "not a harness checkout" in state["because"]

    directory = tmp_path / "agent"
    endpoint = f"/api/runs/{run_id}/harness"
    invalid = client.put(endpoint, json={"root": str(directory)})
    assert invalid.status_code == 400 and "not a directory" in invalid.json()["detail"]
    directory.mkdir()
    bound = client.put(endpoint, json={"root": str(directory)}).json()
    assert bound["bound"] is True and bound["mode"] == "swe"
    directory.rmdir()
    stale = client.get(endpoint).json()
    assert stale["bound"] is False and "does not exist" in stale["because"]

    cleared = client.put(f"/api/runs/{run_id}/harness", json={"root": ""}).json()
    assert cleared["bound"] is False


# --------------------------------------------------------------------------- endpoints

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path, port=8100), base_url=BASE) as c:
        c.headers["x-studio-csrf"] = c.get("/api/meta").json()["csrf_token"]
        yield c


def _wait(client, path, task_id, timeout=40):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        task = client.get(f"{path}/{task_id}").json()
        if task["status"] != "running":
            return task
        time.sleep(0.1)
    raise AssertionError(f"task {task_id} did not finish")


def _wait_run(client, run_id, timeout=30):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] in {"completed", "failed", "paused", "cancelled"} and not run["active"]:
            return run
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} did not finish")


def _run(client):
    run_id = client.post("/api/workflows/wf_research_review/runs",
                         json={"inputs": {"topic": "loops", "audience": "devs"},
                               "provider_override": "deterministic"}).json()["id"]
    _wait_run(client, run_id)
    return run_id


def _bind(client, run_id):
    """Record a checkout for the run, the way a reader does in the panel. Skips without one."""
    root = fixer.suggested_root()
    if not root.is_dir():
        pytest.skip(f"no mini-swe-agent checkout at {root}")
    state = client.put(f"/api/runs/{run_id}/harness", json={"root": str(root)}).json()
    assert state["bound"] is True, state
    return state


def test_fix_needs_an_analysis_first(client):
    ok, reason = fixer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    run_id = _run(client)
    _bind(client, run_id)
    response = client.post(f"/api/runs/{run_id}/fix", json={"dry_run": True})
    assert response.status_code == 400
    assert "analysis" in response.json()["detail"]


def test_fix_refuses_without_a_bound_directory(client, monkeypatch, tmp_path):
    """No binding: the panel may name the operator, never a file. The POST says so instead of guessing
    at a path that belongs to some other checkout."""
    config = tmp_path / "offline.json"
    config.write_text('{"model_name":"offline","api_key":"","base_url":"http://127.0.0.1:1/v1"}')
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    ok, reason = fixer.available()
    if not ok:
        pytest.skip(reason)
    run_id = _run(client)
    analysis = _wait(client, "/api/analyze",
                     client.post(f"/api/runs/{run_id}/analyze", json={"dry_run": True}).json()["id"])
    assert analysis["status"] == "done", analysis.get("error")

    card = client.get(f"/api/runs/{run_id}/fix").json()
    assert card["harness"]["bound"] is False and card["operator"]["direction_only"] is True
    assert card["operator"]["family"] and card["operator"]["allowed_paths"] == []

    response = client.post(f"/api/runs/{run_id}/fix", json={"dry_run": True})
    assert response.status_code == 409
    assert "direction" in response.json()["detail"]


def test_fix_reads_direction_and_proposals_for_the_requested_analysis(client):
    run_id = _run(client)
    store = client.app.state.store
    first_direction = "Require explicit task constraints in every delegation."
    second_direction = "The harness should inspect Task.get_play() before adding a traversal."
    store.save_analysis(run_id, "ana_first", _analysis(
        explanation=f"The handoff omitted task constraints. The child acted on the reduced task. {first_direction}",
    ))
    store.save_analysis(run_id, "ana_second", _analysis(explanation=second_direction))
    store.save_fix(run_id, "fix_first", {"analysis_task_id": "ana_first", "target_file": "handoff.py"})
    store.save_fix(run_id, "fix_second", {"analysis_task_id": "ana_second", "target_file": "task.py"})

    url = f"/api/runs/{run_id}/fix"
    first = client.get(url, params={"analysis_task_id": "ana_first"}).json()
    assert first["analysis_task_id"] == "ana_first" and first["repair_direction"] == first_direction
    assert [record["task_id"] for record in first["records"]] == ["fix_first"]
    second = client.get(url, params={"analysis_task_id": "ana_second"}).json()
    assert second["repair_direction"] == second_direction
    assert [record["task_id"] for record in second["records"]] == ["fix_second"]
    assert len(client.get(url).json()["records"]) == 2
    assert client.get(url, params={"analysis_task_id": "ana_missing"}).status_code == 404
    assert fixer.repair_direction({"agent_design_issue": "The runner must preserve constraints."})
    assert fixer.repair_direction({"root_cause": "The runner dropped constraints."}) == ""


def test_fix_dry_run_writes_a_proposal_with_the_operator(client):
    ok, reason = fixer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    run_id = _run(client)
    _bind(client, run_id)
    analysis = _wait(client, "/api/analyze",
                     client.post(f"/api/runs/{run_id}/analyze", json={"dry_run": True}).json()["id"])
    assert analysis["status"] == "done", analysis.get("error")
    step = analysis["step"]

    # the card is already there before any model call: it comes from the operator table
    card_now = client.get(f"/api/runs/{run_id}/fix").json()
    assert card_now["operator"]["family"] and card_now["records"] == []
    assert card_now["operator"]["allowed_paths"] and card_now["harness"]["bound"] is True
    assert card_now["analysis_step"] == step

    started = client.post(f"/api/runs/{run_id}/fix", json={"dry_run": True, "step": step})
    assert started.status_code == 200, started.text
    task = _wait(client, "/api/fix", started.json()["id"])
    assert task["status"] == "done", task.get("error")
    assert task["proposal"]["status"] == "ok"
    assert task["proposal"]["anchor_step"] == step
    assert task["proposal"]["analysis_task_id"] == analysis["id"]
    assert task["operator"]["family"] == card_now["operator"]["family"]

    history = client.get(f"/api/runs/{run_id}/fix").json()
    assert len(history["records"]) == 1
    assert history["records"][0]["result"]["operator"]["family"] == task["operator"]["family"]
    # a proposal is not a new localisation: no third flag appears on the run
    marks = [m for s in client.get(f"/api/runs/{run_id}/steps").json() for m in (s.get("marks") or [])]
    assert not any(m["source"].startswith("fix") for m in marks)


def test_fix_cannot_move_off_the_analysed_step(client):
    ok, reason = fixer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    run_id = _run(client)
    _bind(client, run_id)
    analysis = _wait(client, "/api/analyze",
                     client.post(f"/api/runs/{run_id}/analyze", json={"dry_run": True}).json()["id"])
    other = 1 if analysis["step"] != 1 else 2
    response = client.post(f"/api/runs/{run_id}/fix", json={"dry_run": True, "step": other})
    assert response.status_code == 400
    assert "does not re-locate" in response.json()["detail"]


def test_fix_info_and_unknown_ids(client):
    info = client.get("/api/fix/info").json()
    assert "operators_available" in info and info["modes"] == ["swe", "gaia", "appworld"]
    root = fixer.suggested_root()
    assert info["suggested_root"] == (str(root) if root.is_dir() else "")
    assert "mode" not in info
    assert info["families"] >= 1 and info["defect_classes"] == 9   # /api/fix/info is not read as a task id
    assert client.get("/api/fix/fix_nothing").status_code == 404
    assert client.get("/api/runs/run_missing/fix").status_code == 404
    assert client.get("/api/runs/run_missing/harness").status_code == 404
