import json

import pytest
from fastapi.testclient import TestClient

from m1_local.studio import analyzer, app as app_module
from m1_local.studio.trace_links import project_trace_links

BASE = "http://127.0.0.1:8100"


def step(number, kind, output=None, *, span_id=None, **fields):
    return {"step": number, "span_id": span_id or f"span-{number}", "kind": kind, "output": output, **fields}


def action(name, arguments, thought=""):
    return f"<think>{thought}</think>\n\x60\x60\x60{name} {arguments}\n\x60\x60\x60"


def edges(graph):
    steps = {node["id"]: node["step"] for node in graph["steps"]}
    return {(steps[edge["from"]], steps[edge["to"]], edge["kind"]): edge for edge in graph["links"]}


def test_longrca_shows_explicit_handoff_and_data_reuse_between_consecutive_steps():
    steps = [
        step(49, "agent", "Delegate task", agent="DiagnostAgent (-> ActionAgent)"),
        step(50, "agent", action("view", "path=/dev_env/playbook/task.py"), agent="ActionAgent"),
        step(51, "tool", "Cannot stat file: '/dev_env/playbook/task.py'"),
        step(52, "agent", action("bash", 'find / -name "task.py"'), agent="ActionAgent"),
        step(53, "tool", "/app/lib/ansible/playbook/task.py"),
        step(54, "agent", action("view", "path=/app", "Good, the correct path is /app."), agent="ActionAgent"),
    ]
    graph = project_trace_links(steps, [], analysis={"responsible_step": 49, "headline": "Handoff"})
    links = edges(graph)
    assert set(links) == {(49, 50, "control"), (53, 54, "data")}
    assert links[49, 50, "control"]["confidence"] == "recorded"
    assert graph["focus"] == {"step_id": "span-49", "step": 49, "headline": "Handoff"}
    reused = links[53, 54, "data"]
    assert reused["confidence"] == "inferred"
    assert reused["limitation"]
    assert reused["evidence"] == [
        {"step_id": "span-53", "field": "output", "excerpt": "/app/lib/ansible/playbook/task.py"},
        {"step_id": "span-54", "field": "output", "excerpt": "view path=/app"},
    ]


def test_delegation_with_an_intervening_step_is_visible():
    steps = [
        step(49, "agent", "Delegate task", agent="DiagnostAgent (-> ActionAgent)"),
        step(50, "context", "Handoff recorded"),
        step(51, "agent", "Start the requested work", agent="ActionAgent"),
    ]
    links = edges(project_trace_links(steps, []))
    assert set(links) == {(49, 51, "control")}
    assert links[49, 51, "control"]["confidence"] == "recorded"


def test_tool_ids_ground_data_reuse_across_intervening_steps():
    steps = [
        step(10, "llm", {"tool_calls": [{"id": "c1", "name": "read"}]}),
        *[step(number, "context") for number in range(11, 60)],
        step(60, "tool", "contents"),
        *[step(number, "context") for number in range(61, 110)],
        step(110, "llm", "follow-up", input={"messages": [{"role": "tool", "tool_call_id": "c1", "content": "contents"}]}),
        step(111, "llm", "another follow-up", input={"messages": [{"role": "tool", "tool_call_id": "c1", "content": "contents"}]}),
    ]
    spans = [
        {"id": "span-60", "attributes": {"tool_call_id": "c1", "code.file.path": "workflow.py", "code.line.number": 17}},
        {"id": "span-110", "parent_span_id": "agent"},
        {"id": "span-111", "parent_span_id": "agent"},
    ]
    links = edges(project_trace_links(steps, spans))
    assert set(links) == {(60, 110, "data")}
    assert links[60, 110, "data"]["implementation_anchor"]["line"] == 17
    assert links[60, 110, "data"]["confidence"] == "recorded"
    duplicate_tool = step(115, "tool", "unrelated result")
    assert edges(project_trace_links([*steps, duplicate_tool], [
        *spans, {"id": "span-115", "attributes": {"tool_call_id": "c1"}},
    ])) == {}


def test_a_discovered_path_links_to_the_first_matching_view_across_steps():
    path = "/app/playbook/task.py"
    search = [
        step(19, "agent", action("view", f"path={path}"), agent="DiagnostAgent"),
        step(52, "agent", action("bash", 'find / -name "task.py"'), agent="ActionAgent"),
        step(53, "tool", path),
    ]
    views = [
        step(56, "agent", action("view", f"path={path}"), agent="ActionAgent"),
        step(245, "agent", action("view", f"path={path} view_range=[510, 530]"), agent="ActionAgent"),
    ]
    links = edges(project_trace_links([*search, step(55, "tool", "Directory listing"), *views], []))
    path_links = [link for link in links.values() if link["relation"] == "discovered-path"]
    assert path_links == [links[53, 56, "data"]]
    assert path_links[0]["confidence"] == "inferred"
    assert path_links[0]["evidence"][0]["excerpt"] == path
    assert path_links[0]["evidence"][1]["excerpt"] == f"view path={path}"

    distant = edges(project_trace_links([
        *search, *[step(number, "tool", "Unrelated output") for number in range(54, 101)],
        {**views[0], "step": 120},
    ], []))
    assert distant[53, 120, "data"]["relation"] == "discovered-path"

    competing = edges(project_trace_links([*search, step(55, "tool", path), *views], []))
    assert not any(link["kind"] == "data" for link in competing.values())


def test_routing_links_require_an_explicit_target_in_the_same_scope():
    route = step(4, "route", {"next_node_id": "submit"})
    steps = [route, step(5, "agent"), step(120, "agent")]
    spans = [{"id": "span-4", "parent_span_id": "run"}, {"id": "span-120", "parent_span_id": "run", "node_id": "submit"}]
    links = edges(project_trace_links(steps, spans))
    assert set(links) == {(4, 120, "control")}
    assert links[4, 120, "control"]["relation"] == "routing"
    route["output"] = {"next": "submit", "source": "the node that ran next"}
    assert project_trace_links(steps, spans)["links"] == []


def test_workflow_branch_uses_the_recorded_decision_at_each_visit():
    steps = [step(1, "llm", span_id="review-llm"), step(2, "context"), step(3, "llm", span_id="revise-llm")]
    spans = [
        {"id": "run", "kind": "workflow"},
        {"id": "a", "node_id": "review", "parent_span_id": "run", "status": "ok"},
        {"id": "review-llm", "parent_span_id": "a"},
        {"id": "b", "node_id": "route", "kind": "condition", "parent_span_id": "run", "status": "ok",
         "output": {"branch": "true"}},
        {"id": "c", "node_id": "revise", "parent_span_id": "run", "status": "ok"},
        {"id": "revise-llm", "parent_span_id": "c"},
    ]
    workflow = {"nodes": [{"id": name} for name in ("review", "route", "revise", "final")], "edges": [
        {"source": "review", "target": "route"},
        {"source": "route", "target": "revise", "branch": "true"},
        {"source": "route", "target": "final", "branch": "false"},
    ]}
    links = edges(project_trace_links(steps, spans, workflow=workflow))
    assert links[1, 3, "control"]["condition"] == "route = true"
    spans[3]["output"]["branch"] = "false"
    assert not project_trace_links(steps, spans, workflow=workflow)["links"]


def test_terminal_protocol_identifies_the_source_of_a_discovered_path():
    steps = [
        step(1, "agent", action("bash", ""), agent="ActionAgent"),
        step(2, "tool", "Thought logged.", agent="Computer_terminal", source="dataset"),
        step(3, "agent", action("bash", "grep -rn symbol /app"), agent="ActionAgent"),
        step(4, "tool", "/app/src.py:4:symbol = 3\n/app/other.py:1:symbol = 4",
             agent="Computer_terminal", source="dataset"),
        step(8, "agent", action("view", "path=/app/src.py"), agent="ActionAgent"),
    ]
    links = edges(project_trace_links(steps, []))
    assert set(links) == {(4, 8, "data")}
    assert links[4, 8, "data"]["evidence"][0]["excerpt"] == "/app/src.py:4:symbol = 3"


def test_literal_code_reuse_requires_a_contiguous_excerpt_from_the_same_file():
    file = "/app/src.py"
    listing = f"Here's the result of running `cat -n` on {file}:\n"
    steps = [
        step(1, "agent", action("view", f"path={file}"), agent="ActionAgent"),
        step(2, "tool", listing + "    5\t    def handle_request(self, request):\n    6\t        return request.execute()"),
        step(3, "agent", action("str_replace", f"path={file}\n<<<<<< OLD\ndef handle_request(self, request):\n"
                               "        return request.execute()\n<<<<<< NEW\nreturn replacement"), agent="ActionAgent"),
    ]
    links = edges(project_trace_links(steps, []))
    assert links[2, 3, "data"]["relation"] == "copied-code"
    steps[1]["output"] = steps[1]["output"].replace("    6\t", "    9\t")
    assert (2, 3, "data") not in edges(project_trace_links(steps, []))


def test_longrca_grounds_delegated_edits_and_receipts():
    path = "/app/basic.py"
    plan = f"Modify {path}:\n\x60\x60\x60python\nif version and date:\n    raise AssertionError()\n\x60\x60\x60"
    handoff = f'\x60\x60\x60python\ndelegate_to_action(\n    plan="""{plan}""",\n)\n\x60\x60\x60'
    edit = action("str_replace", f"path={path}\n<<<<<< OLD\nif version:\n    record(version)\n"
                                  "<<<<<< NEW\nif version and date:\n    raise AssertionError()")
    receipt = f"The file {path} has been edited.\n729\tif version and date:\n730\t    raise AssertionError()"
    steps = [step(42, "agent", handoff, agent="DiagnostAgent (-> ActionAgent)", source="dataset"),
             step(43, "agent", "I will inspect the file", agent="ActionAgent", source="dataset"),
             step(49, "agent", edit, agent="ActionAgent", source="dataset"),
             step(50, "tool", receipt, agent="Computer_terminal", source="dataset")]
    graph = project_trace_links(steps, [])
    links = edges(graph)
    assert links[42, 43, "control"]["relation"] == "delegation"
    assert graph["evidence_links"] == [links[42, 43, "control"], links[49, 50, "control"]]
    for pair, relation in [((42, 49, "data"), "delegated-edit"), ((49, 50, "control"), "confirmed-edit")]:
        assert links[pair]["relation"] == relation and links[pair]["confidence"] == "inferred"
        assert all("if version and date:" in evidence["excerpt"] for evidence in links[pair]["evidence"])

    for unrelated_receipt in ("OK", receipt.replace(path, "/elsewhere/basic.py"), receipt.replace("and date", "or date")):
        changed = [*steps[:-1], {**steps[-1], "output": unrelated_receipt}]
        assert (49, 50, "control") not in edges(project_trace_links(changed, []))
    for ambiguous_plan in (plan.replace(path, "/elsewhere/basic.py"), plan + "\n" + plan):
        changed = [{**steps[0], "output": handoff.replace(plan, ambiguous_plan)}, *steps[1:]]
        assert (42, 49, "data") not in edges(project_trace_links(changed, []))


def test_longrca_links_a_confirmed_write_to_a_numbered_read_of_the_same_added_code():
    path = "/app/task.py"
    change = "def get_play(self):"
    edit = action("str_replace", f"path={path}\n<<<<<< OLD\ndef read(self):\n<<<<<< NEW\n{change}")
    confirm = f"The file {path} has been edited.\n    512\t{change}"
    read = action("bash", f'grep -n "get_play" {path}')

    def agent(number, output):
        return step(number, "agent", output, agent="ActionAgent", source="dataset")

    def terminal(number, output, **fields):
        return step(number, "tool", output, agent="Computer_terminal", source="dataset", **fields)

    prefix = [agent(90, edit), terminal(91, confirm)]
    suffix = [agent(172, read), terminal(173, f"512:{change}")]
    graph = project_trace_links(prefix + suffix, [])
    link = edges(graph)[91, 173, "data"]
    assert link["relation"] == "read-written-code"
    assert link in graph["evidence_links"]
    assert [item["step_id"] for item in link["evidence"]] == ["span-91", "span-172", "span-173"]

    alternatives = [
        prefix + [agent(172, read.replace(path, "/other/task.py")), suffix[1]],
        prefix + [suffix[0], terminal(173, f"513:{change}")],
        prefix + [suffix[0], terminal(173, f"512:{change}", status="error")],
        [prefix[0], terminal(91, "OK")] + suffix,
        [prefix[0], terminal(91, confirm, status="cancelled")] + suffix,
        prefix + [agent(93, action("bash", f"cp /other/task.py {path}")), terminal(94, "")] + suffix,
        prefix + [agent(93, action("insert", f"path={path}\nline = 1")), terminal(94, "OK")] + suffix,
    ]
    for records in alternatives:
        assert (91, 173, "data") not in edges(project_trace_links(records, []))


@pytest.mark.parametrize(("attempt", "error", "correction", "unrelated"), [
    (action("view", "path=/old/lib/task.py"),
     "Cannot stat file: [Errno 2] No such file or directory: '/old/lib/task.py'",
     action("bash", 'find / -name "task.py" -path "*/lib/*" 2>/dev/null | head -5', "Let me check the correct path."),
     action("bash", 'find / -name "other.py"', "Let me check the correct path.")),
    (action("bash", "python -m pytest tests/ -q 2>&1 | head -5"),
     "/venv/bin/python: No module named pytest",
     action("bash", "pip install pytest 2>&1 | tail -5"),
     action("bash", "pip install pytest-cov")),
    (action("bash", 'cd /app && find test -name "*.py" -exec grep -l thing {}'),
     "find: missing argument to `-exec'",
     action("bash", 'cd /app && find test -name "*.py" | head', "Let me try again."),
     action("bash", 'cd /app && find test -name "*.py" | head', "Continue the independent file inventory.")),
])
def test_longrca_links_a_failed_action_and_its_specific_correction(attempt, error, correction, unrelated):
    steps = [
        step(50, "agent", attempt, agent="ActionAgent", source="dataset"),
        step(51, "tool", error, agent="Computer_terminal", source="dataset", status="ok"),
        step(52, "agent", correction, agent="ActionAgent", source="dataset"),
    ]
    graph = project_trace_links(steps, [])
    links = edges(graph)
    assert links[(50, 51, "control")]["relation"] == "failed-tool-execution"
    assert links[(51, 52, "control")]["relation"] == "recover-after-error"
    assert links[(51, 52, "control")]["evidence"][0]["excerpt"] == error
    assert graph["evidence_links"] == [links[(50, 51, "control")], links[(51, 52, "control")]]

    for target in ({**steps[2], "output": unrelated}, {**steps[2], "agent": "AnotherAgent"}):
        assert (51, 52, "control") not in edges(project_trace_links([*steps[:2], target], []))
    spans = [{"id": row["span_id"], "parent_span_id": str(row["step"])} for row in steps]
    assert project_trace_links(steps, spans)["evidence_links"] == []


def test_longrca_does_not_link_an_error_from_a_different_file_or_unexecuted_command():
    steps = [
        step(1, "agent", action("view", "path=/old/lib/unrelated.py"), agent="Agent", source="dataset"),
        step(2, "tool", "Cannot stat file: [Errno 2] No such file or directory: '/old/lib/task.py'",
             agent="Computer_terminal", source="dataset"),
        step(3, "agent", action("bash", 'echo "python -m pytest"'), agent="Agent", source="dataset"),
        step(4, "tool", "python: No module named pytest", agent="Computer_terminal", source="dataset"),
        step(5, "agent", action("bash", "pip install pytest"), agent="Agent", source="dataset"),
    ]
    assert project_trace_links(steps, [])["evidence_links"] == []


def test_tool_round_has_both_recorded_result_and_continuation_links():
    steps = [
        step(1, "llm", {"tool_calls": [{"id": "call-id", "name": "read"}]}),
        step(2, "tool", "result"),
        step(3, "llm", input={"messages": [{"role": "tool", "tool_call_id": "call-id", "content": "result"}]}),
    ]
    spans = [
        {"id": "span-1", "parent_span_id": "agent", "attributes": {"round": 0}},
        {"id": "span-2", "parent_span_id": "agent", "attributes": {"tool_call_id": "call-id"}},
        {"id": "span-3", "parent_span_id": "agent", "attributes": {"round": 1}},
    ]
    links = edges(project_trace_links(steps, spans))
    assert set(links) == {(2, 3, "control"), (2, 3, "data")}
    assert links[2, 3, "control"]["relation"] == "tool-continuation"
    assert links[2, 3, "data"]["relation"] == "tool-context"
    spans[2]["attributes"].pop("round")
    assert (2, 3, "control") not in edges(project_trace_links(steps, spans))


def test_text_reuse_requires_a_unique_source():
    output = "A specific diagnostic output with enough text to identify it."
    tool = step(1, "tool", output)
    reader = step(3, "llm", input=f"Relevant tool result: {output}")
    assert (1, 3, "data") in edges(project_trace_links([tool, reader], []))
    duplicate = step(2, "tool", output)
    assert project_trace_links([tool, duplicate, reader], [])["links"] == []


def test_duplicate_numbers_and_unlinked_steps_preserve_span_identity():
    steps = [
        step(7, "agent", "Delegating", agent="A (-> B)", span_id="s-a"),
        step(7, "agent", "I am unrelated", agent="C", span_id="s-c"),
        step(8, "agent", action("view", "path=/app"), agent="B"),
        step(9, "tool", "/other/app/run.py"),
        step(10, "agent", action("view", "path=/other/app"), agent="B"),
    ]
    result = project_trace_links(steps, [])
    assert [(node["id"], node["step"]) for node in result["steps"][:2]] == [("s-a", 7), ("s-c", 7)]
    assert result["links"] == [] and result["focus"] is None


@pytest.fixture
def client(tmp_path):
    with TestClient(app_module.create_app(tmp_path), base_url=BASE) as client:
        client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
        yield client


def test_public_htir_reads_imported_steps_without_compiling(client, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("the public HTIR endpoint called the analysis compiler")

    monkeypatch.setattr(analyzer, "export_artifacts", fail)
    imported = client.post("/api/traces/import", json={"filename": "trace.json", "content": json.dumps({
        "trajectory_id": "tracelinks-ids",
        "history": [
            {"step": 1, "role": "assistant", "name": "Agent", "content": "Read",
             "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]},
            {"step": 7, "role": "tool", "name": "read", "tool_call_id": "c1", "content": "value"},
        ],
    })})
    assert imported.status_code == 200, imported.text
    run_id = imported.json()["runs"][0]
    response = client.get(f"/api/runs/{run_id}/htir")
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    data = response.json()
    assert set(data) == {"steps", "links", "focus", "trace_name", "evidence_links"}
    assert data["evidence_links"] == []
    assert data["trace_name"] == client.get(f"/api/runs/{run_id}").json()["workflow_name"]
    assert [node["step"] for node in data["steps"]] == [1, 7]
    assert data["links"] == []
    assert client.get("/api/runs/run_missing/htir").status_code == 404
    monkeypatch.setattr(app_module, "build_steps", lambda spans: [])
    assert client.get(f"/api/runs/{run_id}/htir").status_code == 400


def test_retail_trajectory_import_extracts_field_reuse_without_a_full_model_request(client):
    def assistant(call_id, name, arguments):
        return {"role": "assistant", "content": None,
                "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}]}

    def tool(call_id, name, content):
        return {"role": "tool", "name": name, "tool_call_id": call_id, "content": content}

    row = {"task_id": 0, "trial": 0, "traj": [
        assistant("c1", "find_user", {}),
        tool("c1", "find_user", "user_41862"),
        {"role": "user", "content": "Please check the order."},
        assistant("c2", "get_user_details", {"user_id": "user_41862"}),
        tool("c2", "get_user_details", '{"user_id":"user_41862","orders":["#W123456"]}'),
        assistant("c3", "get_order_details", {"order_id": "#W123456", "user_id": "user_41862"}),
        tool("c3", "get_order_details", '{"order_id":"#W123456"}'),
    ]}
    imported = client.post("/api/traces/import", json={"filename": "gpt-4o-retail.json", "content": json.dumps(row)})
    assert imported.is_success, imported.text
    run_id = imported.json()["runs"][0]
    response = client.get(f"/api/runs/{run_id}/htir")
    assert response.is_success, response.text
    graph = response.json()
    links = edges(graph)
    assert set(links) == {(1, 3, "data"), (1, 5, "data"), (4, 5, "data")}
    assert links[4, 5, "data"]["confidence"] == "inferred"
    assert json.loads(links[4, 5, "data"]["evidence"][1]["excerpt"]) == {"get_order_details[0].order_id": "#W123456"}
    assert graph["steps"][5]["request"] == ""


def test_argument_provenance_skips_ambiguous_sources_and_common_values():
    consumer = step(3, "llm", {"tool_calls": [{"name": "fetch", "arguments": {"order_id": "#W123456", "limit": 10}}]})
    steps = [step(1, "tool", {"orders": ["#W123456"], "count": 10}),
             step(2, "tool", {"orders": ["#W123456"]}), consumer]
    assert not project_trace_links(steps, [])["links"]
    links = edges(project_trace_links([steps[0], consumer], []))
    assert json.loads(links[1, 3, "data"]["evidence"][1]["excerpt"]) == {"fetch[0].order_id": "#W123456"}


def test_native_swe_trace_projects_context_parser_and_guardrail_evidence(client):
    def assistant(content, *commands):
        return {"role": "assistant", "content": content, "extra": {"actions": [{"command": cmd} for cmd in commands]}}

    def observation(content, returncode=0, **extra):
        return {"role": "user", "content": content, "extra": {"raw_output": content, "returncode": returncode, **extra}}

    marker = "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"
    messages = [
        {"role": "system", "content": "Inspect relevant source files and run focused verification before submitting a patch."},
        {"role": "user", "content": "Update the workflow to keep pending items visible when the repository is reloaded."},
        assistant("I will inspect the relevant file and then run the workflow's existing test suite.",
                  "cat workflow.py", "python -m pytest"),
        observation("The source file loads pending workflow items in order of their creation time."),
        observation("All focused verification checks completed without reporting a failing test."),
        assistant("I will submit the change using the harness's explicit submission marker.", marker),
        observation("Submission rejected by HarnessFix guardrail. The patch must have a valid header.",
                    returncode=2, guardrail="invalid_submission"),
        {"role": "user", "content": "Keep the focused tests as part of the final verification."},
        assistant("I will retry with a valid patch header and retain the existing verification result.", marker),
        {"role": "exit", "content": "Accepted", "extra": {"exit_status": "Submitted"}},
    ]
    calls = [
        {"call_index": ordinal, "source_ref": f"traj.messages[{position}]",
         "request_messages": [{key: value for key, value in message.items() if key != "extra"}
                              for message in messages[:position]]}
        for ordinal, position in enumerate((2, 5, 8), start=1)
    ]
    original = {"trajectory_format": "mini-swe-agent-1.1", "messages": messages, "model_calls": calls}
    imported = client.post("/api/traces/import", json={"filename": "native-swe.json", "content": json.dumps(original)})
    assert imported.is_success, imported.text
    run_id = imported.json()["runs"][0]
    response = client.get(f"/api/runs/{run_id}/htir")
    assert response.is_success, response.text
    graph = response.json()
    links = edges(graph)
    assert links[0, 2, "data"]["label"] == "Reuse task context"
    assert links[2, 5, "data"]["label"] == "Reuse agent response"
    assert links[4, 5, "data"]["label"] == "Reuse tool output"
    assert (0, 5, "data") not in links
    assert links[2, 3, "control"]["relation"] == "parsed-execution"
    assert links[2, 4, "control"]["label"] == "Run verification"
    assert links[6, 8, "control"]["condition"] == "Harness rejection: invalid_submission"
    assert links[6, 8, "data"]["label"] == "Reuse tool output"
    assert links[8, 9, "control"]["relation"] == "submit"
    assert {pair for pair in links if pair[2] == "control"} == {
        (2, 3, "control"), (2, 4, "control"), (5, 6, "control"), (6, 8, "control"), (8, 9, "control"),
    }
    assert graph["steps"][6]["status"] == "error"

    # An incomplete batch, missing retry request, or exit without a submission status leaves insufficient evidence.
    messages[4] = {"role": "user", "content": "All focused verification checks completed successfully."}
    messages[9] = {"role": "exit", "content": "Successful-looking text"}
    calls[2].pop("request_messages")
    imported = client.post("/api/traces/import", json={"filename": "incomplete-swe.json", "content": json.dumps(original)})
    assert imported.is_success, imported.text
    incomplete = client.get(f"/api/runs/{imported.json()['runs'][0]}/htir")
    incomplete_edges = edges(incomplete.json())
    assert (2, 3, "control") not in incomplete_edges
    assert (2, 4, "control") not in incomplete_edges
    assert (6, 8, "control") not in incomplete_edges
    assert (8, 9, "control") not in incomplete_edges


def test_parsed_execution_requires_consistent_tool_identity():
    steps = [
        step(1, "agent", {"tool_calls": [{"id": "actual", "name": "read"}]}),
        step(2, "agent"),
        step(3, "tool", "result"),
    ]
    spans = [
        {"id": "span-2", "attributes": {"message.parsed_commands": ["cat another.txt"]}},
        {"id": "span-3", "attributes": {"tool_call_id": "actual", "message.shell_observation": True}},
    ]
    assert project_trace_links(steps, spans)["links"] == []


def test_multiple_data_reasons_share_one_arrow_but_keep_their_evidence():
    source_value = "#W123456"
    steps = [
        step(1, "tool", {"order_id": source_value}),
        step(2, "llm", {"tool_calls": [{"name": "details", "arguments": {"order_id": source_value}}]},
             input={"messages": [{"role": "tool", "tool_call_id": "call-1", "content": source_value}]}),
    ]
    graph = project_trace_links(steps, [{"id": "span-1", "attributes": {"tool_call_id": "call-1"}}])
    assert len(graph["links"]) == 1
    link = graph["links"][0]
    assert link["relation"] == "tool-context" and link["confidence"] == "recorded"
    assert [detail["relation"] for detail in link["additional_evidence"]] == ["tool-argument"]
    assert json.loads(link["additional_evidence"][0]["evidence"][1]["excerpt"]) == {"details[0].order_id": source_value}


def test_context_reuse_aligns_exported_request_to_a_unique_assistant_response(client):
    task = {"role": "user", "content": "Find the last three orders and use their totals to calculate the share for each roommate."}
    answer = {"role": "assistant", "content": "I will first look up the orders."}
    trace = {"messages": [task, answer], "model_calls": [
        {"source_ref": "official_logs/lm_calls.jsonl:1", "request_messages": [task], "response_message": answer},
    ]}
    imported = client.post("/api/traces/import", json={"filename": "context.json", "content": json.dumps(trace)})
    assert imported.is_success
    graph = client.get(f"/api/runs/{imported.json()['runs'][0]}/htir").json()
    assert edges(graph)[0, 1, "data"]["label"] == "Reuse task context"

    trace["messages"].append(answer)
    imported = client.post("/api/traces/import", json={"filename": "ambiguous-context.json", "content": json.dumps(trace)})
    assert imported.is_success
    graph = client.get(f"/api/runs/{imported.json()['runs'][0]}/htir").json()
    assert graph["links"] == []


def test_import_preserves_tool_result_at_the_end_of_a_long_request(client):
    result = {"role": "tool", "tool_call_id": "c1", "content": "tool output"}
    answer = {"role": "assistant", "content": "Continue based on the tool output."}
    trace = {
        "trajectory_format": "mini-swe-agent-1.1",
        "messages": [result, answer],
        "model_calls": [{"source_ref": "traj.messages[1]", "request_messages": [
            {"role": "system", "content": "x" * 21000}, result,
        ]}],
    }
    imported = client.post("/api/traces/import", json={"filename": "long-request.json", "content": json.dumps(trace)})
    assert imported.is_success
    run_id = imported.json()["runs"][0]
    response = client.get(f"/api/runs/{run_id}/htir")
    assert response.is_success
    link = edges(response.json())[0, 1, "data"]
    assert link["relation"] == "tool-context"
    assert link["confidence"] == "inferred"
    assert "reconstructed" in link["limitation"]
    assert json.loads(link["evidence"][-1]["excerpt"])["tool_call_id"] == "c1"
