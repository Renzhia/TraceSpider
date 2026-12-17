"""Describe the original steps and focus shown in Trace Flow."""
from __future__ import annotations

import json
import posixpath
import re
from collections import defaultdict
from typing import Any, TypedDict

Record = dict[str, Any]
_TOOL_KINDS = {"tool", "retriever", "embedding", "reranker"}
_HANDOFF = re.compile(r"^(.+?)\s+\(->\s*([^)]+)\)$")
_ABSOLUTE_PATH = re.compile(r"/(?:[\w.~-]+/)*[\w.~-]+")
_ACTION = re.compile(r"^\x60{3}(view|bash|sh|str_replace|create|insert)(?=[ \t\n])[ \t]*\n?(.*?)^\x60{3}[ \t]*$", re.M | re.S)
_VIEW = re.compile(r"path=(/[^\s\x60]+)(?=\s|$)")
_FIND_NAME = re.compile(r"""^find\s+.*?\s-name\s+['"]?([\w.-]+)(?=['"\s]|$)""", re.S)
_PREVIEW_SIZE = 320


class TraceStep(TypedDict):
    id: str
    step: int
    role: str
    label: str
    agent: str
    status: str | None
    request: str
    response: str
    span_id: str


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _excerpt(value: Any) -> str:
    text = _text(value).strip()
    return text if len(text) <= _PREVIEW_SIZE else text[:_PREVIEW_SIZE - 1] + "…"


def _json(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


def _messages(request: Any) -> list[Record]:
    request = _json(request)
    if isinstance(request, dict):
        request = request.get("messages", [])
    return [item for item in request if isinstance(item, dict)] if isinstance(request, list) else []


def _declared_calls(step: Record, span: Record) -> list[Record]:
    output = step.get("output")
    calls = output.get("tool_calls") if isinstance(output, dict) else None
    attrs = span.get("attributes") or {}
    calls = calls or step.get("tool_calls") or _json(attrs.get("message.tool_calls"))
    if isinstance(calls, list) and calls:
        return [item for item in calls if isinstance(item, dict)]
    for message in _messages(attrs.get("gen_ai.output.messages")):
        if isinstance(parts := message.get("parts"), list):
            calls = [part for part in parts if isinstance(part, dict) and part.get("type") == "tool_call"]
            if calls:
                return calls
    flattened: dict[str, Record] = defaultdict(dict)
    for key, value in attrs.items():
        match = re.fullmatch(r"llm\.output_messages\.\d+\.message\.tool_calls\.(\d+)\.tool_call\.(id|function.name|function.arguments)", key)
        if match:
            flattened[match[1]][match[2].removeprefix("function.")] = value
    return list(flattened.values())


def _function(call: Record) -> Record:
    function = call.get("function")
    return function if isinstance(function, dict) else call


def _role(step: Record) -> str:
    kind = step.get("kind") or "other"
    if kind in _TOOL_KINDS:
        return "tool"
    if kind in {"agent", "llm"} or step.get("role") == "assistant":
        return "agent"
    if kind == "chain" and step.get("source") == "dataset":
        return "exit" if step.get("role") == "exit" else "context"
    return kind


def _action(step: Record) -> tuple[str, str] | None:
    # LongRCA stores a fenced action after the thought. Restrict the fallback to a
    # single explicit action in the recorded response, never to Markdown in a plan.
    output = _text(step.get("output")).rsplit("</think>", 1)[-1]
    matches = _ACTION.findall(output)
    if len(matches) != 1:
        return None
    name, arguments = matches[0]
    return (name, arguments.strip()) if arguments.strip() else None


def _returned_path(step: Record) -> str | None:
    output = _text(step.get("output")).strip()
    return output if _ABSOLUTE_PATH.fullmatch(output) else None


def _label(step: Record, role: str, action: tuple[str, str] | None, handoff: re.Match | None, calls: list[Record]) -> str:
    output = step.get("output")
    path = _returned_path(step) if role == "tool" else None
    if handoff:
        return "Delegate to " + handoff[2]
    if path:
        return "Find " + posixpath.basename(path)
    if role == "tool" and (step.get("error") or _text(output).startswith("Cannot stat file:")):
        return "Tool error"
    if role == "tool":
        if _text(output).startswith("Here's the files and directories"):
            return "List directory"
        name = step.get("agent")
        return str(name) if name and name != "Computer_terminal" else "Tool result"
    if calls and (name := _function(calls[0]).get("name")):
        return "Call " + str(name)
    if action:
        name, argument = action
        view = _VIEW.match(argument) if name in {"view", "str_replace", "create", "insert"} else None
        if view:
            path = view[1].rstrip("/")
            verb = {"view": "View", "str_replace": "Edit", "create": "Create", "insert": "Edit"}[name]
            return verb + " " + (posixpath.basename(path) if path.count("/") > 1 else path or "/")
        find = _FIND_NAME.match(argument)
        if find:
            return "Search for " + find[1]
        return "Run " + argument.split()[0]
    return {"context": "Task context", "route": "Routing decision", "exit": "Run exit"}.get(
        role, step.get("agent") or step.get("name") or "Execution step"
    )


def trace_focus(steps: list[Record], marks: list[Record], analysis: Record) -> Record | None:
    number = analysis.get("responsible_step")
    match = next((step for step in steps if step["step"] == number), None)
    if match is not None:
        return {"step_id": match["span_id"], "step": number, "headline": analysis.get("headline") or ""}
    marks = sorted((mark for mark in marks if mark.get("source") in {"located", "critical", "diagnosed", "longtraj"}),
                   key=lambda mark: mark.get("created_at") or "", reverse=True)
    for mark in marks:
        match = next((step for step in steps if step["step"] == mark["step"]), None)
        if match is not None:
            return {"step_id": match["span_id"], "step": match["step"], "headline": ""}
    return None


def trace_steps(steps: list[Record], spans: list[Record]) -> list[TraceStep]:
    span_by_id = {span["id"]: span for span in spans}
    nodes: list[TraceStep] = []
    for step in steps:
        span_id = step["span_id"]
        role = _role(step)
        agent = str(step.get("agent") or "")
        action = _action(step) if role == "agent" else None
        handoff = _HANDOFF.fullmatch(agent) if role == "agent" else None
        calls = _declared_calls(step, span_by_id.get(span_id, {})) if role == "agent" else []
        nodes.append({"id": span_id, "span_id": span_id, "step": step["step"], "role": role,
                      "label": _label(step, role, action, handoff, calls), "agent": agent,
                      "status": step.get("status"), "request": _excerpt(step.get("input")),
                      "response": _excerpt(step.get("output"))})
    return nodes
