"""Expose the *original* mini-swe-agent task agent to TraceSpider.

The subject of this lab is the coding agent itself — the runs that get attributed and diagnosed are
produced by mini-swe-agent as it shipped, *before* HarnessFix's repairs. This script mounts exactly
that checkout (``task_agent/mini-swe-agent``) so TraceSpider can run it, pause it, fork it and replay it:

    .venv/bin/python examples/third_party/mini_swe_agent_studio.py --port 8032 --cwd /path/to/repo

Then: TraceSpider -> Connected agents -> Connect executor -> "Any LangGraph agent",
URL http://127.0.0.1:8032 and the printed token.

What is imported, unchanged: ``DefaultAgent``, the ``swebench.yaml`` prompts/limits, the bash tool
schema, ``parse_toolcall_actions``, the observation template, and the submission protocol
(``COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`` as the first line of a command's *output*). One LangGraph
node is one agent step, so every model call lands on its own checkpoint.

The one deliberate substitution: the model transport. The checkout talks to models through litellm,
which is not installed in the TraceSpider environment; ``OpenAIToolCallModel`` speaks the same tool-calling
dialogue over the ``openai`` SDK (same ``bash`` tool, same action parsing, same observation
rendering), reading endpoint and credentials from TraceSpider's ``config.json``.

Which checkout matters. ``--agent-home`` defaults to the pre-improvement copy; pointing it at
``HarnessFix/task_agent/final/swe`` runs the repaired harness instead. A trajectory records the
config it ran with, so a run's origin is never in doubt — and neither version is silently swapped
for the other.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
STUDIO_ROOT = HERE.parents[2]
DEFAULT_AGENT_HOME = STUDIO_ROOT.parent / "HarnessFix" / "task_agent" / "mini-swe-agent"


def resolve_agent_home(cli_value: str | None) -> Path:
    """The mini-swe-agent checkout to mount. Defaults to the original, pre-improvement copy."""
    home = Path(cli_value or os.environ.get("MINISWE_AGENT_HOME") or DEFAULT_AGENT_HOME).expanduser()
    if not (home / "src" / "minisweagent" / "agents" / "default.py").is_file():
        raise SystemExit(f"mini-swe-agent not found at {home} — pass --agent-home or set MINISWE_AGENT_HOME")
    return home.resolve()


def add_paths(home: Path) -> None:
    path = str(home / "src")
    if path not in sys.path:
        sys.path.insert(0, path)
    os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")


def load_model_settings(config_path: Path) -> dict[str, Any]:
    """Model endpoint from TraceSpider's own config.json — the same file every other analysis reads."""
    raw = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if isinstance(raw.get("llm"), dict):
        raw = {**raw, **raw["llm"]}
    return {
        "model_name": raw.get("model_name") or raw.get("model") or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "base_url": raw.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        "api_key": raw.get("api_key") or os.environ.get("OPENAI_API_KEY") or "EMPTY",
        "extra_body": raw.get("extra_body") or {},
        "temperature": float(raw.get("temperature", 0.0)),
        "timeout": int(raw.get("timeout", 300)),
    }


class OpenAIToolCallModel:
    """``minisweagent.models.litellm_model.LitellmModel`` on the ``openai`` SDK.

    Implements mini-swe-agent's ``Model`` protocol. The dialogue is the checkout's own: ``BASH_TOOL``
    is sent as the only tool, ``parse_toolcall_actions`` extracts commands (and raises FormatError,
    which ``DefaultAgent`` turns into a retry message), and observations are rendered with the
    config's ``observation_template``.
    """

    def __init__(self, settings: dict[str, Any], *, observation_template: str,
                 format_error_template: str, tool_choice: str = "required") -> None:
        self.settings = settings
        self.observation_template = observation_template
        self.format_error_template = format_error_template
        self.tool_choice = tool_choice

    def _client(self, client_factory):
        return client_factory(base_url=self.settings["base_url"], api_key=self.settings["api_key"],
                              timeout=self.settings["timeout"], max_retries=2)

    def query(self, messages: list[dict[str, Any]], **kwargs) -> dict:
        from openai import OpenAI
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions

        prepared: list[dict[str, Any]] = []
        for message in messages:
            item: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
            if message.get("tool_calls"):
                item["tool_calls"] = message["tool_calls"]
            if message.get("tool_call_id"):
                item["tool_call_id"] = message["tool_call_id"]
            prepared.append(item)
        client = self._client(OpenAI)
        response = client.chat.completions.create(
            model=self.settings["model_name"], messages=prepared, tools=[BASH_TOOL],
            tool_choice=self.tool_choice, temperature=self.settings["temperature"],
            extra_body=self.settings["extra_body"] or None)
        choice = response.choices[0]
        # FormatError propagates on purpose: DefaultAgent adds the retry message and continues.
        actions = parse_toolcall_actions(choice.message.tool_calls or [],
                                        format_error_template=self.format_error_template)
        usage = getattr(response, "usage", None)
        message = choice.message.model_dump()
        message["extra"] = {"actions": actions, "cost": 0.0, "timestamp": getattr(response, "created", None),
                            "usage": (usage.model_dump() if usage else {}),
                            "response": {"model": response.model, "finish_reason": choice.finish_reason}}
        return message

    def format_message(self, **kwargs) -> dict:
        message = {"role": kwargs.get("role", "user"), "content": kwargs.get("content", "")}
        if kwargs.get("extra"):
            message["extra"] = kwargs["extra"]
        return message

    def format_observation_messages(self, message: dict, outputs: list[dict],
                                     template_vars: dict | None = None) -> list[dict]:
        from minisweagent.models.utils.actions_toolcall import format_toolcall_observation_messages

        return format_toolcall_observation_messages(
            actions=message.get("extra", {}).get("actions", []), outputs=outputs,
            observation_template=self.observation_template, template_vars=template_vars)

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {"model_name": self.settings["model_name"]}

    def serialize(self) -> dict:
        return {"info": {"config": {
            "model": {"model_name": self.settings["model_name"]},
            "model_type": f"{type(self).__module__}.{type(self).__name__}"}}}


class TaskAgentGraph:
    """One LangGraph node = one ``DefaultAgent`` step (query + execute + observation).

    State is the agent's own message list (plain LastValue channels, so a fork may replace them
    wholesale), the task text, and the terminal exit/submission. ``n_calls`` travels through the
    state because the agent is rebuilt per node — without it the step limit would never fire.
    """

    def __init__(self, model: Any, env: Any, agent_config: dict[str, Any]) -> None:
        self.model = model
        self.env = env
        self.agent_config = agent_config
        self.checkpointer: Any = None  # set by build_executor() before build()

    def _new_agent(self):
        from minisweagent.agents.default import DefaultAgent

        return DefaultAgent(self.model, self.env, **self.agent_config)

    def build(self):
        from langgraph.graph import END, START, StateGraph
        from typing import TypedDict

        class State(TypedDict, total=False):
            messages: list
            task: str
            n_calls: int
            exit_status: str
            submission: str

        def step_node(state: dict) -> dict:
            from minisweagent.exceptions import InterruptAgentFlow

            agent = self._new_agent()
            agent.messages = list(state.get("messages") or [])
            agent.n_calls = int(state.get("n_calls") or 0)
            agent.extra_template_vars = {"task": state.get("task") or ""}
            if not agent.messages:
                # Same opening as DefaultAgent.run(): system + instance templates, nothing else.
                agent.add_messages(
                    agent.model.format_message(
                        role="system", content=agent._render_template(agent.config.system_template)),
                    agent.model.format_message(
                        role="user", content=agent._render_template(agent.config.instance_template)))
            else:
                try:
                    agent.step()
                except InterruptAgentFlow as exc:      # FormatError / LimitsExceeded / Submitted
                    agent.add_messages(*exc.messages)
                agent.config.output_path = None        # never write from a fork/replay
            messages = agent.messages
            last = messages[-1] if messages else {}
            extra = last.get("extra") or {}
            result: dict[str, Any] = {"messages": messages, "n_calls": agent.n_calls}
            if last.get("role") == "exit":
                result["exit_status"] = str(extra.get("exit_status") or last.get("content") or "")
                result["submission"] = str(extra.get("submission") or "")
            return result

        def finished(state: dict) -> str:
            messages = state.get("messages") or []
            return END if (messages and messages[-1].get("role") == "exit") else "agent_step"

        builder = StateGraph(State)
        builder.add_node("agent_step", step_node)
        builder.add_edge(START, "agent_step")
        builder.add_conditional_edges("agent_step", finished, {"agent_step": "agent_step", END: END})
        return builder.compile(checkpointer=self.checkpointer)


def build_environment(args, config: dict[str, Any]):
    """The checkout's environment, as configured — local unless ``--env docker`` asks for the
    benchmark's container."""
    settings = config.get("environment", {}) or {}
    env_vars = dict(settings.get("env", {}) or {})
    timeout = int(args.timeout or settings.get("timeout", 60))
    if args.env == "docker":
        from minisweagent.environments.docker import DockerEnvironment

        return DockerEnvironment(image=args.image, cwd=settings.get("cwd", "/testbed"), env=env_vars,
                                 timeout=timeout, interpreter=settings.get("interpreter", ["bash", "-lc"]))
    from minisweagent.environments.local import LocalEnvironment

    cwd = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd()
    if not cwd.is_dir():
        raise SystemExit(f"--cwd {cwd} is not a directory")
    return LocalEnvironment(cwd=str(cwd), env=env_vars, timeout=timeout)


def summarize(values: dict[str, Any]) -> dict[str, Any]:
    """The run's output: how it ended, how many model calls it took, and the submitted patch."""
    submission = str(values.get("submission") or "")
    return {"exit_status": values.get("exit_status"), "api_calls": values.get("n_calls"),
            "submitted": bool(submission), "submission": submission[:6000]}


async def build_executor(args, home: Path) -> Any:
    import yaml
    from studio_executor import ForkField, StudioExecutor

    add_paths(home)
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load((home / "src" / "minisweagent" / "config" / "benchmarks" / "swebench.yaml").read_text())
    model_settings = load_model_settings(Path(args.config))
    model = OpenAIToolCallModel(
        model_settings,
        observation_template=config["model"]["observation_template"],
        format_error_template=config["model"]["format_error_template"],
        tool_choice=config["model"].get("model_kwargs", {}).get("tool_choice", "required"),
    )
    env = build_environment(args, config)
    agent_config = {
        "system_template": config["agent"]["system_template"],
        "instance_template": config["agent"]["instance_template"],
        "step_limit": int(args.step_limit or config["agent"].get("step_limit", 0)),
        "cost_limit": float(config["agent"].get("cost_limit", 3.0)),
    }

    saver = AsyncSqliteSaver(aiosqlite.connect(str(data_dir / "checkpoints.sqlite")))
    await saver.setup()

    graph_builder = TaskAgentGraph(model, env, agent_config)
    graph_builder.checkpointer = saver
    graph = graph_builder.build()

    def make_input(inputs: dict[str, str]) -> dict[str, Any]:
        task = (inputs.get("task") or "").strip() or args.default_task
        return {"messages": [], "task": task, "n_calls": 0, "exit_status": "", "submission": ""}

    executor = StudioExecutor(
        graph,
        name=f"mini-swe-agent task agent ({model_settings['model_name']})",
        provider_mode="openai",
        input_fields=[
            {"name": "task", "label": "Task / problem statement",
             "default": "",
             "description": "The issue the agent has to fix. The checkout's own instance_template "
                            "wraps it in <pr_description>."},
        ],
        make_input=make_input,
        output=summarize,
        fork_fields=[
            ForkField("messages", "json",
                      "The agent's full message list. Edit any model message, command or observation "
                      "and fork to continue the task from there."),
        ],
        node_types={"agent_step": "agent"},
        registry_path=data_dir / "runs.sqlite",
        notes=[
            f"Third-party code: mini-swe-agent task agent, unmodified ({home}). "
            f"DefaultAgent + swebench.yaml; model {model_settings['model_name']} over {model_settings['base_url']} "
            f"(litellm replaced by a thin openai client).",
            f"Environment: {args.env}"
            + (f" (cwd {Path(args.cwd).expanduser().resolve()})" if args.env == "local" and args.cwd else "")
            + f"; step limit {agent_config['step_limit'] or 'unlimited'}, cost limit {agent_config['cost_limit']}.",
            "Submission is detected the way the checkout detects it: a command whose output starts with "
            "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT — the rest of that output becomes the submission (the patch).",
        ],
    )
    executor.saver_connection = saver.conn
    return executor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8032)
    parser.add_argument("--agent-home", default=None,
                        help="mini-swe-agent checkout (default: the sibling HarnessFix pre-improvement copy)")
    parser.add_argument("--config", default=str(STUDIO_ROOT / "config.json"),
                        help="TraceSpider model config (base_url / api_key / model_name)")
    parser.add_argument("--data-dir", default=str(STUDIO_ROOT / "data" / "third_party" / "mini-swe-agent"))
    parser.add_argument("--env", choices=["local", "docker"], default="local",
                        help="local shell (default) or the benchmark's docker image")
    parser.add_argument("--cwd", default="", help="working directory for the local environment")
    parser.add_argument("--image", default="", help="docker image (with --env docker)")
    parser.add_argument("--timeout", type=int, default=0, help="per-command timeout (0 = the config's)")
    parser.add_argument("--step-limit", type=int, default=0, help="0 = the config's own limit")
    parser.add_argument("--default-task", default="Describe the change you want in this repository.",
                        help="used when the run starts with an empty task field")
    args = parser.parse_args()

    home = resolve_agent_home(args.agent_home)
    if args.env == "docker" and not args.image:
        raise SystemExit("--env docker needs --image")

    from studio_executor import serve

    serve(asyncio.run(build_executor(args, home)), port=args.port)


if __name__ == "__main__":
    main()
