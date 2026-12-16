"""The original mini-swe-agent mount (examples/third_party/mini_swe_agent_studio.py), driven offline.

A scripted model + a fake environment, the checkout's real ``DefaultAgent`` loop and submission
protocol. No network, no shell — the contract under test is the LangGraph adapter's: the opening
messages are the checkout's own templates, the step limit survives the per-node agent recreation,
and submission is detected from a command's *output* the way ``LocalEnvironment`` does it.

``OpenAIToolCallModel`` is tested separately against a stub ``openai`` client, because that is the
only substituted piece: the bash tool call must come out of ``parse_toolcall_actions`` unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESSFIX = ROOT.parent / "HarnessFix"
ORIGINAL_AGENT = HARNESSFIX / "task_agent" / "mini-swe-agent"

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"
PATCH = "--- a/src/x.py\n+++ b/src/x.py\n"


def load_module():
    if not (ORIGINAL_AGENT / "src" / "minisweagent" / "agents" / "default.py").is_file():
        pytest.skip(f"mini-swe-agent not found at {ORIGINAL_AGENT}")
    spec = importlib.util.spec_from_file_location(
        "mini_swe_agent_studio", ROOT / "examples" / "third_party" / "mini_swe_agent_studio.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["mini_swe_agent_studio"] = module  # LangGraph resolves type hints through sys.modules
    spec.loader.exec_module(module)
    module.add_paths(module.resolve_agent_home(None))
    return module


class ScriptedModel:
    """Answers with fixed commands in order; same message shape the tool-call model returns."""

    def __init__(self, commands: list[str]) -> None:
        self.commands = commands
        self.calls = 0
        self.seen: list[list[dict]] = []
        self.config = None

    def query(self, messages, **kwargs):
        self.seen.append([dict(m) for m in messages])
        command = self.commands[min(self.calls, len(self.commands) - 1)]
        self.calls += 1
        call = {"id": f"call_{self.calls}", "type": "function",
                "function": {"name": "bash", "arguments": '{"command": "%s"}' % command}}
        return {"role": "assistant", "content": "THOUGHT: go", "tool_calls": [call],
                "extra": {"actions": [{"command": command, "tool_call_id": call["id"]}], "cost": 0.0}}

    def format_message(self, **kwargs):
        message = {"role": kwargs.get("role", "user"), "content": kwargs.get("content", "")}
        if kwargs.get("extra"):
            message["extra"] = kwargs["extra"]
        return message

    def format_observation_messages(self, message, outputs, template_vars=None):
        actions = message.get("extra", {}).get("actions", [])
        return [{"role": "tool", "content": o.get("output", ""), "tool_call_id": a.get("tool_call_id", "")}
                for a, o in zip(actions, outputs)]

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


class FakeEnvironment:
    """Records commands; raises Submitted exactly where LocalEnvironment would — the sentinel is
    the first line of the command's *output*, never of the command itself."""

    def __init__(self) -> None:
        self.commands: list[str] = []
        self.config = None

    def execute(self, action, cwd="", *, timeout=None):
        command = action.get("command", "")
        self.commands.append(command)
        if command.strip().startswith("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"):
            from minisweagent.exceptions import Submitted

            raise Submitted({"role": "exit", "content": PATCH,
                             "extra": {"exit_status": "Submitted", "submission": PATCH}})
        return {"output": f"ran: {command}", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


def build(module, model, env, step_limit):
    from langgraph.checkpoint.memory import InMemorySaver

    builder = module.TaskAgentGraph(model, env, {
        "system_template": "SYSTEM of the original agent",
        "instance_template": "TASK: {{task}}",
        "step_limit": step_limit, "cost_limit": 99.0,
    })
    builder.checkpointer = InMemorySaver()
    return builder.build()


def start_and_settle(module, graph, task):
    import asyncio
    from studio_executor import StudioExecutor

    async def main():
        executor = StudioExecutor(graph, name="mini-test",
                                  input_fields=[{"name": "task", "label": "Task", "default": "t"}],
                                  make_input=lambda i: {"messages": [], "task": i.get("task") or task,
                                                        "n_calls": 0, "exit_status": "", "submission": ""},
                                  output=module.summarize,
                                  fork_fields=[], registry_path=None)
        run_id = await executor.start({"task": task})
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline:
            run = await executor.run(run_id)
            if run["status"] not in {"queued", "running", "pausing"}:
                return run
            await asyncio.sleep(0.02)
        raise AssertionError("run did not settle")

    return asyncio.run(main())


def test_agent_runs_commands_and_submits_the_patch():
    module = load_module()
    model = ScriptedModel(["ls", SUBMIT])
    env = FakeEnvironment()
    run = start_and_settle(module, build(module, model, env, step_limit=10), "fix the bug")

    assert run["status"] == "completed"
    assert run["output"]["exit_status"] == "Submitted"
    assert run["output"]["submitted"] is True and run["output"]["submission"] == PATCH
    assert env.commands == ["ls", SUBMIT]
    # the dialogue opens with the checkout's own templates (system, then instance with {{task}})
    first = model.seen[0]
    assert [m["role"] for m in first] == ["system", "user"]
    assert first[0]["content"] == "SYSTEM of the original agent"
    assert first[1]["content"] == "TASK: fix the bug"


def test_step_limit_survives_agent_recreation_and_terminates_cleanly():
    module = load_module()
    model = ScriptedModel(["ls"])                     # same command forever
    env = FakeEnvironment()
    run = start_and_settle(module, build(module, model, env, step_limit=3), "loop")

    assert model.calls == 3                           # DefaultAgent checks the limit before querying
    assert run["status"] == "completed" and run["output"]["exit_status"] == "LimitsExceeded"
    assert run["output"]["submitted"] is False


class _StubFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name, self.arguments = name, arguments


class _StubToolCall:
    def __init__(self, name: str, arguments: str, call_id: str) -> None:
        self.id, self.type, self.function = call_id, "function", _StubFunction(name, arguments)


class _StubMessage:
    def __init__(self, content: str, tool_calls: list) -> None:
        self.content, self.tool_calls = content, tool_calls

    def model_dump(self) -> dict:
        return {"role": "assistant", "content": self.content,
                "tool_calls": [{"id": c.id, "type": c.type,
                                "function": {"name": c.function.name, "arguments": c.function.arguments}}
                               for c in self.tool_calls]}


def _stub_client(tool_calls, captured: dict):
    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)

            class _Choice:
                message = _StubMessage("", tool_calls)
                finish_reason = "tool_calls"

            class _Response:
                choices = [_Choice()]
                model, created, usage = "stub-model", 0, None

            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        def __init__(self, **kwargs):
            self.chat = _Chat()

    return _Client


def test_tool_call_model_sends_the_bash_tool_and_parses_the_command(monkeypatch):
    """The substituted transport must not change the dialogue: same tool schema, same parsing."""
    import openai

    module = load_module()
    captured: dict = {}
    monkeypatch.setattr(openai, "OpenAI",
                        _stub_client([_StubToolCall("bash", '{"command": "ls -la"}', "c1")], captured))
    model = module.OpenAIToolCallModel(
        {"model_name": "stub", "base_url": "", "api_key": "x", "extra_body": {},
         "temperature": 0.0, "timeout": 10},
        observation_template="<output>{{output.output}}</output>", format_error_template="{{ error }}")

    message = model.query([{"role": "user", "content": "do it"}])
    assert message["extra"]["actions"] == [{"command": "ls -la", "tool_call_id": "c1"}]
    tool = captured["tools"][0]
    assert tool["function"]["name"] == "bash" and tool["function"]["parameters"]["required"] == ["command"]
    assert captured["tool_choice"] == "required"


def test_tool_call_model_raises_format_error_without_tool_calls(monkeypatch):
    import openai
    from minisweagent.exceptions import FormatError

    module = load_module()
    monkeypatch.setattr(openai, "OpenAI", _stub_client([], {}))
    model = module.OpenAIToolCallModel(
        {"model_name": "stub", "base_url": "", "api_key": "x", "extra_body": {},
         "temperature": 0.0, "timeout": 10},
        observation_template="", format_error_template="bad format: {{ error }}")

    with pytest.raises(FormatError):
        model.query([{"role": "user", "content": "do it"}])
