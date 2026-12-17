"""Root-cause analysis bridge (studio/analyzer.py, /api/analyze*, HarnessFix analysis export).

The division of labour under test: the localiser decides *which* step is the root cause, this
bridge explains *why*. The model call is exercised in dry_run (the whole flow minus the LLM):
trajectory export, HTIR compilation via HarnessFix, the anchored step bookkeeping and the stored
record.
"""
from pathlib import Path

import json
import pytest
from fastapi.testclient import TestClient

from m1_local.studio import analyzer, localizer
from m1_local.studio.app import create_app

BASE = "http://127.0.0.1:8100"


def test_parse_commands_finds_fenced_blocks_and_tags_only_once():
    text = "THOUGHT: look around\n```bash\nls -la\n```\nprose with ```py\nx=1\n``` and <bash_code>echo hi</bash_code>"
    commands = [c["command"] for c in analyzer._parse_commands(text)]
    assert commands == ["ls -la", "x=1", "echo hi"]
    assert analyzer._parse_commands("no code at all") == []


def test_step_actions_read_declared_tool_calls_instead_of_guessing_from_prose():
    """An imported trajectory names the tool it called; a fenced-block regex could never recover
    ``read_graph_file`` from the rendered line, so the declared call is the action."""
    step = {"step": 3, "role": "assistant", "agent": "节点一",
            "output": '[tool-call] read_graph_file {"path": "README.md"}',
            "tool_calls": [{"name": "read_graph_file", "arguments": '{"path": "README.md"}'}]}
    actions = analyzer._step_actions(step, analyzer._message_text(step))
    assert actions == [{"command": 'read_graph_file {"path": "README.md"}', "tool": "read_graph_file"}]
    # a step with neither declared calls nor fenced text carries no action, which the HTIR records as such
    assert analyzer._step_actions({"step": 4, "role": "assistant", "output": "我先读一下文件"}, "我先读一下文件") == []


def test_build_trajectory_keeps_declared_tool_calls_on_the_assistant_message():
    steps = [
        {"step": 1, "role": "user", "output": "把 TODO 汇总到 docs/TODO.md"},
        {"step": 2, "role": "assistant", "agent": "汇总", "output": '[tool-call] write_graph_file {"path": "docs/TODO.md"}',
         "tool_calls": [{"name": "write_graph_file", "arguments": '{"path": "docs/TODO.md"}'}]},
        {"step": 3, "role": "tool", "agent": "write_graph_file", "output": "[tool-result] ok\nwrote 12 lines"},
    ]
    traj = analyzer.build_trajectory(steps, "把 TODO 汇总到 docs/TODO.md", "run_imported")
    assert [m["role"] for m in traj["messages"]] == ["system", "user", "user", "assistant", "user"]
    assert traj["messages"][3]["extra"]["actions"] == [
        {"command": 'write_graph_file {"path": "docs/TODO.md"}', "tool": "write_graph_file"}]
    # the observation is the next user turn, as in a mini-swe-agent trajectory
    assert traj["messages"][4]["content"] == "[tool-result] ok\nwrote 12 lines"


def test_steps_excerpt_keeps_a_tool_call_well_formed_when_it_clips():
    """A JSON object cut mid-string reads as an empty or malformed payload; the excerpt has to clip
    values, not the object."""
    long_summary = "长" * 400
    step = {"step": 9, "role": "assistant", "agent": "节点二",
            "output": '[tool-call] deliver_graph_node {"summary": "' + long_summary + '"}',
            "tool_calls": [{"name": "deliver_graph_node",
                            "arguments": json.dumps({"summary": long_summary, "checks": ["a", "b", "c", "d"]})}]}
    line = analyzer._steps_excerpt([step])
    args = json.loads(line.split("deliver_graph_node ", 1)[1])          # closed, so it parses
    assert args["summary"].endswith("…(240 more chars)")
    assert args["checks"][:3] == ["a", "b", "c"] and args["checks"][-1].startswith("…(1 more")
    # a record without declared calls still renders its text, as before
    assert "我先读一下文件" in analyzer._steps_excerpt([{"step": 3, "output": "我先读一下文件"}])


def test_analysis_includes_workflow_inputs_and_structured_node_outputs():
    class WorkflowStore:
        def spans(self, run_id):
            return []

        def get_run(self, run_id):
            return {"input": {"question": "How can I get my money back?"}}

    task = analyzer.task_description(WorkflowStore(), "run_support")
    steps = [
        {"step": 1, "kind": "agent", "agent": "classify", "output": {"category": "general"}},
        {"step": 2, "kind": "tool", "agent": "lookup", "input": {"category": "general", "checkpoint_in": "opaque"},
         "output": {"facts": ["Support hours"]}},
    ]
    localization = localizer.build_request(steps, task, "run_support")
    assert localization["task_description"] == task
    assert [step["content"] for step in localization["steps"]] == [
        '{"category": "general"}', '{"facts": ["Support hours"]}',
    ]
    workflow = localizer.build_request(
        steps, task, "run_support", workflow=True,
        workflow_fields=[{"path": "category", "description": "Classifier result", "value": "general"},
                         {"path": "source", "description": "Knowledge-base source"}],
        checkpoint_states={"opaque": {"category": "billing", "source": "general_kb", "unlisted": "skip"}},
    )
    assert workflow["meta"] == {
        "trajectory_kind": "workflow",
        "workflow_fields": [{"path": "category", "description": "Classifier result"},
                            {"path": "source", "description": "Knowledge-base source"}],
    }
    assert [step["role"] for step in workflow["steps"]] == ["assistant", "tool"]
    assert json.loads(workflow["steps"][1]["content"]) == {
        "input": {"category": "general", "source": "general_kb"}, "output": {"facts": ["Support hours"]},
    }
    prompt = analyzer.build_prompt(steps, task, "generated shell summary", "generated shell events", [], workflow=True)
    assert '"question": "How can I get my money back?"' in prompt
    assert '"responsible_step"' in prompt
    assert 'step 1 [agent] classify: {"category": "general"}' in prompt
    assert 'step 2 [tool] lookup: {"facts": ["Support hours"]}' in prompt
    assert "generated shell" not in prompt
    older_response = {"root_cause_chain": [{"step": 2, "what": "Read the general knowledge base"}]}
    assert analyzer.normalize(older_response, steps, hints=[])["responsible_step"] == 2


def test_build_trajectory_maps_steps_to_mini_swe_format():
    steps = [
        {"step": 1, "kind": "llm", "agent": "Researcher", "output": "plan\n```bash\necho hi\n```"},
        {"step": 2, "kind": "tool", "agent": "Researcher", "output": "hi"},
        {"step": 3, "kind": "tool", "agent": "Researcher", "output": "boom", "status": "error"},
    ]
    traj = analyzer.build_trajectory(steps, "do the task", "run_x", "failed")
    roles = [m["role"] for m in traj["messages"]]
    assert roles == ["system", "user", "assistant", "user", "user"]
    assert traj["messages"][2]["extra"]["actions"] == [{"command": "echo hi"}]
    assert traj["messages"][4]["extra"]["returncode"] == 1
    assert traj["info"]["exit_status"] == "failed"
    assert traj["info"]["model_stats"]["api_calls"] == 1


def test_normalize_clamps_to_schema_and_real_steps():
    steps = [{"step": n, "kind": "llm", "output": "x"} for n in range(1, 5)]
    raw = {"responsible_step": 99, "headline": "The parser kept the whole line.",
           "explanation": "It read the line and kept it.",
           "affected_component": "System Prompt", "defect_class": "context-loss",
           "root_cause_chain": [{"step": 2, "what": "w"}, {"step": 77, "what": "bad"}]}
    out = analyzer.normalize(raw, steps, hints=[{"step": 3, "source": "located", "note": ""}])
    assert out["responsible_step"] == 3                      # outside answer -> the marked step
    assert out["affected_component"] == "system_prompt" and out["defect_class"] == "context"
    assert [e["step"] for e in out["evidence"]] == [3, 2]    # 77 dropped
    # A model that volunteers a level anyway must not get one into the record.
    assert not {"severity", "confidence"} & set(out)
    assert out["hint_steps"] == [3]
    assert out["mode"] == "free" and out["anchor_step"] is None      # no anchor was given
    # three things out of the model: the sentence, the paragraph, the chain
    assert out["headline"] == "The parser kept the whole line."
    assert set(out) >= {"headline", "explanation"}
    # the four prose fields HarnessFix uses for its repair operators, and the two blocks they were
    # merged from, are not in the record
    assert not {"failure_manifestation", "failure_reason", "agent_design_issue",
                "step_failure", "root_cause"} & set(out)


def test_normalize_pins_the_answer_to_the_anchor():
    """The localisation is the premise: whatever step the model names, the answer stays on the anchor."""
    steps = [{"step": n, "kind": "llm", "output": "x"} for n in range(1, 6)]
    raw = {"responsible_step": 5, "headline": "h", "explanation": "e",
           "affected_component": "testing", "defect_class": "verification",
           "root_cause_chain": [{"step": 5, "what": "the submission"}, {"step": 4, "what": "the check"}]}
    out = analyzer.normalize(raw, steps, hints=[{"step": 2, "source": "located", "note": ""}], anchor=2)
    assert out["responsible_step"] == 2 and out["anchor_step"] == 2
    assert out["mode"] == "anchored"
    assert "harnessfix_step" not in out
    # the model's own chain survives as context, and the answer step is always represented
    assert [e["step"] for e in out["evidence"]] == [2, 5, 4]

    # an anchor outside the run is not an anchor: the analysis falls back to free mode
    stray = analyzer.normalize(raw, steps, hints=[], anchor=99)
    assert stray["anchor_step"] is None and stray["mode"] == "free"
    assert stray["responsible_step"] == 5


def test_normalize_splices_the_pre_merge_fields_back_together():
    """Answers and records from before the merge carry two blocks, or HarnessFix's four fields; they
    must still render as one paragraph instead of showing up empty."""
    steps = [{"step": n, "kind": "llm", "output": "x"} for n in range(1, 5)]
    out = analyzer.normalize({"step_failure": "what happened", "root_cause": "why the system allowed it",
                              "failure_manifestation": "a symptom", "agent_design_issue": "the design"},
                             steps, [], anchor=2)
    assert out["explanation"] == "what happened\n\nwhy the system allowed it"
    assert "failure_manifestation" not in out

    # the oldest shape has no ``root_cause`` at all
    oldest = analyzer.normalize({"step_failure": "", "failure_reason": "how it unfolds",
                                 "agent_design_issue": "the design"}, steps, [], anchor=2)
    assert oldest["explanation"] == "how it unfolds\n\nthe design"


def test_derived_fills_the_headline_on_rows_written_before_the_merge():
    """The diagnoses table has rows from three schemas. Reading one must not produce an empty card."""
    old = {"responsible_step": 12, "step_failure": "Step 12 wrote the changelog. It used Chinese.",
           "root_cause": "The prompt never bound the deliverable language. So the model chose its own.",
           "evidence": [{"step": 12, "what": "wrote"}]}
    filled = analyzer.derived(old)
    # the old ``root_cause`` opened on the system, which is the closest thing to a conclusion
    assert filled["headline"] == "The prompt never bound the deliverable language."
    assert filled["explanation"].startswith("Step 12 wrote the changelog.")
    assert filled["responsible_step"] == 12 and filled["evidence"] == old["evidence"]

    # a record that already has both is passed through untouched
    current = {"headline": "h", "explanation": "e"}
    assert analyzer.derived(current) == current

    # nothing to say at all: no crash, no invented sentence
    assert analyzer.derived({})["headline"] == ""


def test_normalize_accepts_the_pre_rollback_step_key():
    """Answers cached from the hypothesis era carry ``harnessfix_step``; free mode still reads them."""
    steps = [{"step": n, "kind": "llm", "output": "x"} for n in range(1, 5)]
    out = analyzer.normalize({"harnessfix_step": 3, "failure_reason": "r"}, steps, [], anchor=None)
    assert out["responsible_step"] == 3 and out["mode"] == "free"
    assert out["explanation"] == "r"


def test_build_prompt_states_the_anchor_as_settled():
    steps = [{"step": n, "kind": "llm", "agent": "A", "output": f"message {n}"} for n in range(1, 7)]
    hints = [{"step": 3, "source": "located", "note": ""}]
    prompted = analyzer.build_prompt(steps, "task", "summary", "htir", hints, anchor=3)
    assert "## Anchor — step 3, the step to explain" in prompted
    assert "was marked by 'located'" in prompted
    assert "do not re-locate it" in prompted
    assert "message 3" in prompted and "[before] step 2" in prompted and "[after] step 4" in prompted
    assert "Suspected step" not in prompted and "hypothesis" not in prompted.lower()
    # one sentence of conclusion + one paragraph, not the paper's four fields
    assert '"headline"' in prompted and '"explanation"' in prompted
    assert '"step_failure"' not in prompted and "failure_manifestation" not in prompted \
        and "failure_reason" not in prompted

    free = analyzer.build_prompt(steps, "task", "summary", "htir", hints)
    assert "## Anchor" not in free and "The root-cause step" not in free
    # the free-mode instruction lives in the system prompt, not in the per-run evidence
    system = " ".join(analyzer.SYSTEM.split())     # the constant is wrapped; match against one line
    assert "name the step that best explains the failure" in system
    # and the guardrails against the failure modes seen in real output
    assert "Length is not a defect" in system
    assert "say which part is uncertain" in system
    # the three that keep the merged paragraph from turning into narration: the first sentence stays
    # on the analysed step, the rest moves to the harness, and one conclusion is not an either/or
    assert "its subject is that step or its agent" in system
    assert "Do not restate the headline" in " ".join(prompted.split())
    assert "no 'or'" in prompted
    assert "you have not decided" in system
    # a headline that names nothing is the failure mode this field exists to avoid
    assert "names nothing" in system


def test_build_prompt_keeps_output_instructions_when_evidence_exceeds_budget():
    steps = [{"step": 49, "kind": "llm", "agent": "A", "output": "anchor evidence"}]
    prompt = analyzer.build_prompt(steps, "task", "x" * analyzer.MAX_PROMPT_CHARS, "", [], anchor=49)
    assert len(prompt) == analyzer.MAX_PROMPT_CHARS
    assert "anchor evidence" in prompt
    assert "aiming for 50-65 words" in prompt
    assert "Aim for 5-8 words per entry" in prompt
    assert prompt.endswith("keep the causal link clear.")


def test_anchor_step_prefers_an_explicit_request():
    marks = [{"step": 5, "source": "located", "note": ""}, {"step": 9, "source": "prediction", "note": ""}]
    assert analyzer.anchor_step(marks) == 5
    assert analyzer.anchor_step(marks, requested=7) == 7      # a reader picked that row
    assert analyzer.anchor_step([], requested=None) is None   # no prior: free analysis


def test_normalize_folds_harnessfix_component_names():
    """HarnessFix's paper vocabulary (file_editing, tool interface) must land in this bridge's set
    rather than degrading to "other"."""
    steps = [{"step": 1, "kind": "llm", "output": "x"}]
    for value, expected in (("tool interface", "tool_use"), ("file_editing", "tool_use"),
                            ("orchestration", "main_loop"),
                            ("system prompt design", "system_prompt"), ("nonsense", "other")):
        out = analyzer.normalize({"responsible_step": 1, "affected_component": value,
                                  "failure_reason": "r"}, steps, [])
        assert out["affected_component"] == expected, value


def test_attribution_hint_only_reads_localisation_sources():
    marks = [{"step": 5, "source": "located", "note": "first line\nsecond"},
             {"step": 7, "source": "prediction", "note": "ignored"},
             {"step": 9, "source": "critical", "note": ""}]
    hints = analyzer.attribution_hint(marks)
    assert [(h["step"], h["source"]) for h in hints] == [(5, "located"), (9, "critical")]
    assert hints[0]["note"] == "first line"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path, port=8100), base_url=BASE) as c:
        c.headers["x-studio-csrf"] = c.get("/api/meta").json()["csrf_token"]
        yield c


def _wait_for_analysis(client, task_id, timeout=30):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        task = client.get(f"/api/analyze/{task_id}").json()
        if task["status"] != "running":
            return task
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


def _wait(client, run_id, timeout=30):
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
    _wait(client, run_id)
    return run_id


def test_analyze_endpoints_dry_run(client):
    ok, reason = analyzer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    run_id = _run(client)
    steps = client.get(f"/api/runs/{run_id}/steps").json()
    assert steps, "the seeded workflow should produce steps"

    info = client.get("/api/analyze/info").json()
    assert info["available"] is True and info["default_source"] == "diagnosed"
    assert info["modes"] == ["anchored", "free"]

    started = client.post(f"/api/runs/{run_id}/analyze", json={"dry_run": True})
    assert started.status_code == 200
    task = _wait_for_analysis(client, started.json()["id"])
    assert task["status"] == "done", task.get("error")

    # the analysis writes its own mark on the step it explained, and the full JSON is stored
    marks = client.get(f"/api/runs/{run_id}/steps").json()
    flagged = [m for s in marks for m in (s.get("marks") or []) if m["source"] == "diagnosed"]
    assert len(flagged) == 1 and flagged[0]["step"] == task["step"]
    assert "Root cause analysis" in flagged[0]["note"]

    history = client.get(f"/api/runs/{run_id}/analyze").json()
    assert len(history["records"]) == 1
    assert history["records"][0]["result"]["responsible_step"] == task["step"]
    assert Path(task["artifacts"]["htir_path"]).is_file()
    assert Path(task["artifacts"]["traj_path"]).is_file()

    # a second analysis supersedes the bridge's own mark instead of leaving two flags
    again = client.post(f"/api/runs/{run_id}/analyze", json={"dry_run": True}).json()
    _wait_for_analysis(client, again["id"])
    marks = client.get(f"/api/runs/{run_id}/steps").json()
    flagged = [m for s in marks for m in (s.get("marks") or []) if m["source"] == "diagnosed"]
    assert len(flagged) == 1


def test_analysis_anchors_to_the_attribution_mark_and_keeps_both_flags(client):
    """End-to-end: the attribution mark decides the step, the analysis explains it, and the answer is
    pinned there — the two marks live side by side because they say different things."""
    ok, reason = analyzer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    run_id = _run(client)
    steps = client.get(f"/api/runs/{run_id}/steps").json()
    located = steps[1]["step"] if len(steps) > 1 else steps[0]["step"]

    marked = client.put(f"/api/runs/{run_id}/marks",
                        json={"step": located, "source": "located", "note": "attribution said so"})
    assert marked.status_code == 200

    task = _wait_for_analysis(client, client.post(f"/api/runs/{run_id}/analyze",
                                                 json={"dry_run": True}).json()["id"])
    assert task["status"] == "done", task.get("error")
    assert task["mode"] == "anchored" and task["anchor"] == located
    assert task["step"] == located
    assert task["analysis"]["mode"] == "anchored" and task["analysis"]["anchor_step"] == located
    assert task["analysis"]["responsible_step"] == located
    # The note is a pointer, not a second copy of the result: step and component only.
    assert task["note"].startswith(f"Root cause analysis · step {located}")
    assert f"component {task['analysis']['affected_component']}" in task["note"]
    assert "confidence" not in task["note"] and "severity" not in task["note"]

    # the attribution flag is a different method's mark and survives the analysis
    marks = [m for s in client.get(f"/api/runs/{run_id}/steps").json() for m in (s.get("marks") or [])]
    assert any(m["source"] == "located" and m["step"] == located for m in marks)
    assert len([m for m in marks if m["source"] == "diagnosed"]) == 1

    # an explicit step wins over the mark: a reader can ask about another row while keeping the flag
    other = steps[-1]["step"]
    chosen = _wait_for_analysis(client, client.post(f"/api/runs/{run_id}/analyze",
                                                   json={"dry_run": True, "step": other}).json()["id"])
    assert chosen["status"] == "done", chosen.get("error")
    assert chosen["mode"] == "anchored" and chosen["analysis"]["anchor_step"] == other
    marks = [m for s in client.get(f"/api/runs/{run_id}/steps").json() for m in (s.get("marks") or [])]
    assert any(m["source"] == "located" and m["step"] == located for m in marks)
    assert len([m for m in marks if m["source"] == "diagnosed"]) == 1

    # anchor=false with no step is the prior-free analysis
    free = _wait_for_analysis(client, client.post(f"/api/runs/{run_id}/analyze",
                                                 json={"dry_run": True, "anchor": False}).json()["id"])
    assert free["status"] == "done" and free["mode"] == "free"
    assert free["analysis"]["anchor_step"] is None


def test_analyze_history_lists_records(client):
    ok, reason = analyzer.available()
    if not ok:
        pytest.skip(f"HarnessFix / model config not available: {reason}")
    unknown = client.get("/api/runs/run_missing/analyze")
    assert unknown.status_code == 404
    assert client.get("/api/analyze/ana_nothing").status_code == 404
