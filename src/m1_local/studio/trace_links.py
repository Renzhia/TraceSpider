"""Build the public HTIR graph directly from recorded execution steps."""
from __future__ import annotations

import ast
import json
import posixpath
import re
import shlex
from collections import defaultdict
from difflib import SequenceMatcher
from fnmatch import fnmatchcase
from typing import Any, Literal, NamedTuple, NotRequired, TypedDict

Record = dict[str, Any]
NumberedLines = dict[int, tuple[str, str]]
_TOOL_KINDS = {"tool", "retriever", "embedding", "reranker"}
_HANDOFF = re.compile(r"^(.+?)\s+\(->\s*([^)]+)\)$")
_ABSOLUTE_PATH = re.compile(r"/(?:[\w.~-]+/)*[\w.~-]+")
_ACTION = re.compile(r"^\x60{3}(view|bash|sh|str_replace|create|insert)(?=[ \t\n])[ \t]*\n?(.*?)^\x60{3}[ \t]*$", re.M | re.S)
_VIEW = re.compile(r"path=(/[^\s\x60]+)(?=\s|$)")
_FIND_NAME = re.compile(r"""^find\s+.*?\s-name\s+['"]?([\w.-]+)(?=['"\s]|$)""", re.S)
_FIND_PATH = re.compile(r"""\s-path\s+['"]([^'"]+)['"]""")
_MISSING_VIEW_FILE = re.compile(
    r"""^Cannot stat file: (?:\[Errno 2\] No such file or directory: )?['"](/[^'"]+)['"]\s*$""")
_MISSING_MODULE = re.compile(r"^(?:[^\n:]+/)?python(?:\d+(?:\.\d+)*)?: No module named ([\w.]+)\s*$")
_SHELL_ERROR = re.compile(r"^(\w+): (?:missing argument|unrecognized option|invalid option)\b", re.I)
_RETRY_ACTION = re.compile(r"\b(?:try again|retry|correct the command|fix the command)\b", re.I)
_PATH_CORRECTION = re.compile(r"\b(?:correct|actual|right)\s+(?:file\s+)?(?:path|location)\b", re.I)
_PYTHON = re.compile(r"python(?:\d+(?:\.\d+)*)?")
_SEARCH = re.compile(r"^(?:find|grep|rg)\s")
_SEARCH_HIT = re.compile(r"^(/(?:[\w.~-]+/)*[\w.~-]+)(?::\d+:|$)")
_OLD_CODE = re.compile(r"^<{4,}[ \t]*OLD[ \t]*\n(.*?)^<{4,}[ \t]*NEW[ \t]*$", re.M | re.S)
_DELEGATE_CALL = re.compile(r"^\x60{3}python[ \t]*\n(delegate_to_action\(.*?^\)[ \t]*)\n\x60{3}[ \t]*$", re.M | re.S)
_CODE_BLOCK = re.compile(r"^\x60{3}(?:python)?[ \t]*\n(.*?)^\x60{3}[ \t]*$", re.M | re.S)
_NUMBERED_LINE = re.compile(r"^[ \t]*(\d+)\t(.*)$")
_GREP_LINE = re.compile(r"^(\d+):(.*)$")
_IDENTITY_FIELD = re.compile(r"(?:^|[_.])(?:id|ids|uuid|path|paths|url|urls|uri|email)$", re.I)
_IDENTIFIER = re.compile(r"(?:#[A-Za-z0-9-]{5,}|(?=[\w-]*[A-Za-z])(?=[\w-]*\d)[\w-]{8,})")
_PREVIEW_SIZE = 320
_CONTEXT_PROBE_SIZE = 240
_SUBMISSION_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_TRACE_EVIDENCE_RELATIONS = {
    "delegation", "confirmed-edit", "read-written-code", "failed-tool-execution", "recover-after-error",
}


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


class AdditionalEvidence(TypedDict):
    relation: str
    label: str
    reason: str
    confidence: Literal["recorded", "inferred"]
    evidence: list[Record]
    condition: NotRequired[str]
    reuse: NotRequired[str]
    limitation: NotRequired[str]
    implementation_anchor: NotRequired[Record]


TraceLink = TypedDict("TraceLink", {
    "id": str,
    "from": str,
    "to": str,
    "kind": Literal["control", "data"],
    "relation": str,
    "label": str,
    "reason": str,
    "confidence": Literal["recorded", "inferred"],
    "evidence": list[Record],
    "condition": NotRequired[str],
    "reuse": NotRequired[str],
    "limitation": NotRequired[str],
    "implementation_anchor": NotRequired[Record],
    "additional_evidence": NotRequired[list[AdditionalEvidence]],
})


class TraceProjection(TypedDict):
    steps: list[TraceStep]
    links: list[TraceLink]
    focus: Record | None
    evidence_links: list[TraceLink]


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _excerpt(value: Any) -> str:
    text = _text(value).strip()
    return text if len(text) <= _PREVIEW_SIZE else text[:_PREVIEW_SIZE - 1] + "…"


def _normalized(value: Any) -> str:
    return " ".join(_text(value).split())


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


def _request_texts(request: Any) -> list[str]:
    messages = _messages(request)
    if not messages:
        return [_normalized(request)] if request else []
    texts = []
    for message in messages:
        # ID-bearing responses use the identity rule, even if no source with that ID was found.
        if message.get("role") in {"tool", "function"} and message.get("tool_call_id"):
            continue
        if isinstance(parts := message.get("parts"), list):
            texts.extend(_normalized(part["content"]) for part in parts
                         if isinstance(part, dict) and part.get("type") == "text" and part.get("content"))
        elif content := message.get("content"):
            texts.append(_normalized(content))
    return texts


def _context_probe(step: Record, role: str) -> tuple[str, str] | None:
    field = "input" if role == "context" else "output"
    text = step.get(field)
    if role == "agent" and isinstance(text, dict):
        text = text.get("content")
    probe = _normalized(text)
    if role not in {"context", "tool", "agent"} or len(probe) < (28 if role == "tool" else 40):
        return None
    if len(probe) > _CONTEXT_PROBE_SIZE:
        prefix, _, remainder = probe[:_CONTEXT_PROBE_SIZE].rpartition(" ")
        probe = prefix if len(prefix) >= 40 and remainder else probe[:_CONTEXT_PROBE_SIZE]
    return field, probe


def _call_id(record: Record) -> str | None:
    value = record.get("tool_call_id") or record.get("gen_ai.tool.call.id") or record.get("id")
    return str(value) if value else None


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


def _arguments(calls: list[Record]) -> dict:
    return {f"{function['name']}[{index}]": _json(function["arguments"])
            for index, call in enumerate(calls) if (function := _function(call)).get("name") and "arguments" in function}


def _result_messages(request: Any, span: Record) -> list[Record]:
    attrs = span.get("attributes") or {}
    messages = _messages(request) or _messages(attrs.get("gen_ai.input.messages"))
    results = []
    for message in messages:
        if message.get("role") in {"tool", "function"} and message.get("tool_call_id"):
            results.append(message)
        if isinstance(parts := message.get("parts"), list):
            results.extend(part for part in parts if isinstance(part, dict) and part.get("type") == "tool_call_response")
    for key, value in attrs.items():
        if key.endswith(".message.tool_call_id") and key.startswith("llm.input_messages."):
            prefix = key.removesuffix(".tool_call_id")
            if attrs.get(prefix + ".role") == "tool":
                results.append({"role": "tool", "tool_call_id": value, "content": attrs.get(prefix + ".content")})
    return results


def _values(value: Any, path: str = ""):
    """Yield typed scalar values with their JSON field paths."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _values(child, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _values(child, f"{path}[{index}]")
    elif isinstance(value, (str, int)) and not isinstance(value, bool):
        yield path, value


def _identity_field(field: str) -> bool:
    field = re.sub(r"\[\d+\]", "", field)
    return bool(_IDENTITY_FIELD.search(re.sub(r"(?<=[a-z])(?=[A-Z])", "_", field)))


def _reusable_value(field: str, value: str | int) -> bool:
    if isinstance(value, int):
        return value >= 1000 and _identity_field(field)
    if not value or len(value) > 500 or value != value.strip():
        return False
    if _ABSOLUTE_PATH.fullmatch(value) or _IDENTIFIER.fullmatch(value) or re.fullmatch(r"https?://\S+", value):
        return True
    return _identity_field(field) and len(value) >= 6 and any(char.isdigit() or char in "@_-" for char in value)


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


def _anchor(span: Record) -> Record | None:
    attrs = span.get("attributes") or {}
    path = attrs.get("code.file.path") or attrs.get("code.filepath")
    if not isinstance(path, str) or not path:
        return None
    return {"path": path, "line": attrs.get("code.line.number") or attrs.get("code.lineno"),
            "symbol": attrs.get("code.function.name") or attrs.get("code.function"),
            "span_id": span["id"]}


def _evidence(step: Record, field: str, excerpt: Any) -> Record:
    return {"step_id": step["span_id"], "field": field, "excerpt": _excerpt(excerpt)}


def _path_reuse(source: Record, destination: Record, action: tuple[str, str] | None) -> str | None:
    if not action or action[0] != "view":
        return None
    view = _VIEW.match(action[1])
    found = _returned_path(source)
    if not view or not found:
        return None
    path = view[1]
    if not _ABSOLUTE_PATH.fullmatch(path) or not (path == found or found.startswith(path + "/")):
        return None
    # An explicit acknowledgement distinguishes reuse from a coincidentally shared directory.
    acknowledgement = r"\b(?:correct path is|path is|found it under)\s+\x60?" + re.escape(path) + r"(?=[\s.,\x60]|$)"
    return path if re.search(acknowledgement, _text(destination.get("output")), re.I) else None


def _dispatch_evidence(action: tuple[str, str] | None, result: Record) -> str | None:
    if not action:
        return None
    name, arguments = action
    output = _text(result.get("output"))
    if name == "view" and (view := _VIEW.match(arguments)):
        path = view[1]
        match = re.search(r"(?<![\w./~-])" + re.escape(path) + r"(?=[\s:'\"\x60/]|$)", output)
        if match:
            line_start = output.rfind("\n", 0, match.start()) + 1
            return output[line_start:].splitlines()[0]
    elif name in {"bash", "sh"} and f"\x60{arguments}\x60" in output:
        return arguments
    if name in {"bash", "sh"} and (find := _FIND_NAME.match(arguments)) and (path := _returned_path(result)):
        pattern = _FIND_PATH.search(arguments)
        if not pattern and re.search(r"\s-path(?:\s|$)", arguments):
            return None
        if posixpath.basename(path) == find[1] and (not pattern or fnmatchcase(path, pattern[1])):
            return path
    return None


def _shell_invocation(action: tuple[str, str] | None) -> list[str]:
    if not action or action[0] not in {"bash", "sh"}:
        return []
    lexer = shlex.shlex(action[1], posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return []
    if len(words) >= 3 and words[0] == "cd" and words[2] == "&&":
        words = words[3:]
    while words and re.match(r"^[A-Za-z_]\w*=", words[0]):
        words = words[1:]
    stop = next((i for i, word in enumerate(words) if word and all(ch in "|&;<>" for ch in word)), len(words))
    return words[:stop]


class _ToolFailure(NamedTuple):
    kind: Literal["missing-file", "missing-module", "command-options"]
    subject: str
    excerpt: str


def _failed_action(action: tuple[str, str], output: str) -> _ToolFailure | None:
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
    if action[0] == "view" and (view := _VIEW.match(action[1])) and (error := _MISSING_VIEW_FILE.fullmatch(first_line)):
        if view[1] == error[1]:
            return _ToolFailure("missing-file", error[1], first_line)
    option_error = _SHELL_ERROR.match(first_line)
    module_error = _MISSING_MODULE.fullmatch(first_line)
    if not option_error and not module_error:
        return None
    if not (words := _shell_invocation(action)):
        return None
    program = posixpath.basename(words[0])
    if option_error and program == option_error[1]:
        return _ToolFailure("command-options", program, first_line)
    if module_error and _PYTHON.fullmatch(program) and words[1:3] == ["-m", module_error[1]]:
        return _ToolFailure("missing-module", module_error[1], first_line)
    return None


def _corrects_failed_action(failure: _ToolFailure, before: tuple[str, str],
                            after: tuple[str, str], explanation: str) -> str | None:
    kind, subject, _ = failure
    words = _shell_invocation(after)
    if not words:
        return None
    program = posixpath.basename(words[0])
    if kind == "command-options":
        if before != after and program == subject and _RETRY_ACTION.search(explanation):
            return "The agent explicitly retries the same command with changed arguments."
    elif kind == "missing-file":
        names = [name for flag, name in zip(words, words[1:]) if flag == "-name"]
        paths = [path for flag, path in zip(words, words[1:]) if flag == "-path"]
        if (program == "find" and names == [posixpath.basename(subject)] and _PATH_CORRECTION.search(explanation)
                and (not paths or any(fnmatchcase(subject, pattern) for pattern in paths))):
            return "After the file lookup failed, the agent explicitly searches for the same file at another path."
    elif kind == "missing-module":
        args = words[1:] if re.fullmatch(r"pip(?:\d+(?:\.\d+)*)?", program) else []
        if _PYTHON.fullmatch(program) and words[1:3] == ["-m", "pip"]:
            args = words[3:]
        if args[:2] == ["install", subject]:
            return "The next command attempts to install the exact dependency named in the error."
    return None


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


def _tool_span_id(span: Record) -> str | None:
    attrs = span.get("attributes") or {}
    value = attrs.get("tool_call_id") or attrs.get("gen_ai.tool.call.id") or attrs.get("codex.call_id")
    return str(value) if value else None


def _recorded_route(step: Record) -> str | None:
    output = step.get("output")
    if not isinstance(output, dict) or output.get("source") == "the node that ran next":
        return None
    target = output.get("next_node_id") or output.get("next")
    return target if isinstance(target, str) and target else None


def _unique_in_scope(candidates, position: int, parents: list[str | None]) -> int | None:
    if len(candidates) == 1:
        return next(iter(candidates))
    parent = parents[position]
    local = [index for index in candidates if parent and parents[index] == parent]
    return local[0] if len(local) == 1 else None


def _search_paths(action: tuple[str, str], output: Any) -> dict[str, str]:
    name, command = action
    if name not in {"bash", "sh"} or not _SEARCH.match(command):
        return {}
    hits = {}
    for line in _text(output).splitlines():
        match = _SEARCH_HIT.match(line.strip())
        if match and match[1] not in command:
            hits.setdefault(match[1], line)
    return hits


def _copied_code(lines: list[tuple[int, str]], needle: list[str]) -> str | None:
    for start, (line_number, content) in enumerate(lines):
        if content.strip() != needle[0]:
            continue
        block = lines[start:start + len(needle)]
        if (len(block) == len(needle) and all(number == line_number + offset for offset, (number, _) in enumerate(block))
                and [text.strip() for _, text in block] == needle):
            return "\n".join(f"{number}\t{text}" for number, text in block)
    return None


def _delegated_plan(output: Any) -> str:
    calls = _DELEGATE_CALL.findall(_text(output).rsplit("</think>", 1)[-1])
    if len(calls) != 1:
        return ""
    try:
        call = ast.parse(calls[0], mode="eval").body
    except (SyntaxError, RecursionError, ValueError):
        return ""
    if isinstance(call, ast.Call):
        for keyword in call.keywords:
            if keyword.arg == "plan" and isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
                return keyword.value.value
    return ""


def _planned_edit(plan: str, path: str, before: list[str], after: list[str]) -> tuple[str, str] | None:
    paths = list(_ABSOLUTE_PATH.finditer(plan))
    mentions = [index for index, match in enumerate(paths) if match[0] == path]
    if len(mentions) != 1:
        return None
    index = mentions[0]
    end = paths[index + 1].start() if index + 1 < len(paths) else len(plan)
    section = plan[paths[index].end():end]
    matches = []
    for block in _CODE_BLOCK.findall(section):
        lines = [line.strip() for line in block.strip().splitlines()]
        for start, _, size in SequenceMatcher(None, lines, after, autojunk=False).get_matching_blocks():
            copied = tuple(lines[start:start + size])
            if any(len(line) >= 12 and line not in before and after.count(line) == 1 for line in copied):
                matches.append(copied)
    if len(matches) != 1:
        return None
    excerpt = "\n".join(matches[0])
    return f"{path}\n{excerpt}", f"str_replace path={path}\nNEW\n{excerpt}"


def _edit_receipt(step: Record, path: str, before: list[str], after: list[str]) -> tuple[str, str] | None:
    output = _text(step.get("output"))
    if (step.get("error") or step.get("status") in {"error", "cancelled"}
            or not output.startswith(f"The file {path} has been edited.")):
        return None
    numbered = [(int(line[1]), line[2]) for text in output.splitlines() if (line := _NUMBERED_LINE.match(text))]
    if not (matched := _copied_code(numbered, after)):
        return None
    change = next((index for index, line in enumerate(after) if line and line not in before), None)
    if change is None:
        return None
    return "\n".join(after[change:]), output.splitlines()[0] + "\n" + "\n".join(matched.splitlines()[change:])


def _numbered_file_read(action: tuple[str, str], output: str) -> tuple[str, NumberedLines] | None:
    verb, arguments = action
    if verb == "view":
        match = _VIEW.match(arguments)
        if not match or f"Here's the result of running `cat -n` on {match[1]}:" not in output:
            return None
        path, row = match[1], _NUMBERED_LINE
    elif verb in {"bash", "sh"}:
        # Accept a single-file numbered read with a known output format.
        if any(char in arguments for char in "`$\n|&;<>"):
            return None
        try:
            words = shlex.split(arguments)
        except ValueError:
            return None
        if not words or not _ABSOLUTE_PATH.fullmatch(words[-1]):
            return None
        path = words[-1]
        if len(words) == 3 and words[:2] == ["cat", "-n"]:
            row = _NUMBERED_LINE
        elif (len(words) == 4 and words[0] == "grep" and words[1] in {"-n", "-Fn", "-nF"}
              and words[2] and not words[2].startswith("-")):
            row = _GREP_LINE
        else:
            return None
    else:
        return None
    return path, {int(match[1]): (match[2].strip(), line) for line in output.splitlines() if (match := row.match(line))}


def _same_scope(source: int, target: int, parents: list[str | None], owners: list[str]) -> bool:
    return (not parents[source] or not parents[target] or parents[source] == parents[target]) and (
        not owners[source] or not owners[target] or owners[source] == owners[target])


def _workflow_transitions(steps: list[Record], spans: list[Record], workflow: Record):
    """Project the executed workflow edges onto the numbered steps of their node invocations."""
    by_id = {span["id"]: span for span in spans}
    executions: dict[str, list[Record]] = defaultdict(list)
    node_ids = {node["id"] for node in workflow.get("nodes", [])}
    for span in spans:
        parent = by_id.get(span.get("parent_span_id"))
        if parent and parent.get("kind") == "workflow" and span.get("node_id") in node_ids:
            executions[parent["id"]].append(span)
    execution_ids = {span["id"] for sequence in executions.values() for span in sequence}
    steps_by_execution: dict[str, list[Record]] = defaultdict(list)
    for step in steps:
        current = by_id.get(step["span_id"])
        visited = set()
        while current and current["id"] not in visited:
            if current["id"] in execution_ids:
                steps_by_execution[current["id"]].append(step)
                break
            visited.add(current["id"])
            current = by_id.get(current.get("parent_span_id"))

    edges = {(edge["source"], edge["target"], edge.get("branch")) for edge in workflow.get("edges", [])}
    positions = {step["span_id"]: index for index, step in enumerate(steps)}
    for sequence in executions.values():
        start = None
        decisions = []
        for source, target in zip(sequence, sequence[1:]):
            if source_steps := steps_by_execution.get(source["id"]):
                start = source_steps[-1]
                decisions = []
            if start is None:
                continue
            output = source.get("output")
            branch = output.get("branch") if source.get("kind") == "condition" and isinstance(output, dict) else None
            if (source.get("status") != "ok" or (source["node_id"], target["node_id"], branch) not in edges
                    or source.get("kind") == "condition" and branch not in {"true", "false"}):
                start = None
                continue
            decision = {"source": source["node_id"], "target": target["node_id"]}
            if branch is not None:
                decision.update(branch=branch, loop_guard=output.get("loop_guard", False))
            decisions.append(decision)
            if target_steps := steps_by_execution.get(target["id"]):
                end = target_steps[0]
                if positions[start["span_id"]] < positions[end["span_id"]]:
                    yield start, end, decisions


def _parsed_shell_dispatches(attrs: list[Record], parents: list[str | None]) -> dict[int, tuple[int, str]]:
    """Pair recorded parser actions with the native harness's results or accepted submission."""
    dispatches = {}
    for position, attributes in enumerate(attrs):
        commands = _json(attributes.get("message.parsed_commands"))
        if not isinstance(commands, list) or not all(isinstance(command, str) for command in commands):
            continue
        observations = []
        for index in range(position + 1, len(attrs)):
            if parents[position] != parents[index] or not attrs[index].get("message.shell_observation"):
                break
            observations.append(index)
        if len(observations) == len(commands):
            dispatches.update({index: (position, command) for index, command in zip(observations, commands)})
        elif len(commands) == 1 and not observations and position + 1 < len(attrs):
            result = position + 1
            if (parents[position] == parents[result] and attrs[result].get("message.exit_status") == "Submitted"
                    and _SUBMISSION_MARKER in commands[0]):
                dispatches[result] = (position, commands[0])
    return dispatches


def _shell_action_label(command: str) -> str:
    try:
        words = shlex.split(command, comments=True)
    except ValueError:
        return "Execute parsed action"
    if not words:
        return "Execute parsed action"
    program = posixpath.basename(words[0])
    if program in {"pytest", "tox", "nose", "runtests.py"} or (
            program.startswith("python") and words[1:3] in (["-m", "pytest"], ["-m", "unittest"], ["-m", "py_compile"])):
        return "Run verification"
    return "Execute parsed action"


def _group_links(links: list[TraceLink]) -> list[TraceLink]:
    """A single arrow per pair and family, with each contributing relationship inspectable."""
    groups: dict[tuple[str, str, str], list[TraceLink]] = defaultdict(list)
    for link in links:
        groups[link["from"], link["to"], link["kind"]].append(link)
    grouped = []
    for group in groups.values():
        primary = next((link for link in group if link["confidence"] == "recorded"), group[0])
        secondary = [{key: value for key, value in link.items() if key not in {"id", "from", "to", "kind"}}
                     for link in group if link is not primary]
        grouped.append({**primary, "additional_evidence": secondary} if secondary else primary)
    return grouped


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


def project_trace_links(steps: list[Record], spans: list[Record], *,
                        marks: list[Record] | None = None, analysis: Record | None = None,
                        workflow: Record | None = None) -> TraceProjection:
    span_by_id = {span["id"]: span for span in spans}
    links: dict[tuple[str, str, str], TraceLink] = {}
    nodes: list[TraceStep] = []
    declarations: dict[str, dict[int, Record]] = defaultdict(dict)
    tool_results: dict[str, list[int]] = defaultdict(list)
    routes: dict[tuple[str | None, str], list[int]] = defaultdict(list)
    rounds: dict[tuple[str, int], list[int]] = defaultdict(list)
    step_spans = [span_by_id.get(step["span_id"], {}) for step in steps]
    attrs = [span.get("attributes") or {} for span in step_spans]
    roles = [_role(step) for step in steps]
    parents = [span.get("parent_span_id") for span in step_spans]
    owners = [str(step.get("agent") or "") if role == "agent" else "" for step, role in zip(steps, roles)]
    actions = [_action(step) if role == "agent" else None for step, role in zip(steps, roles)]
    calls = [_declared_calls(step, span) if role == "agent" else []
             for step, span, role in zip(steps, step_spans, roles)]
    arguments = [_arguments(declared) for declared in calls]
    for position, step in enumerate(steps):
        span, role = step_spans[position], roles[position]
        if role == "agent":
            for call in calls[position]:
                if call_id := _call_id(call):
                    declarations[call_id][position] = call
            round_number = (span.get("attributes") or {}).get("round")
            if parents[position] and isinstance(round_number, int):
                rounds[parents[position], round_number].append(position)
        elif role == "tool" and (call_id := _tool_span_id(span)):
            tool_results[call_id].append(position)
        for name in {span.get("node_id"), step.get("name")}:
            if name:
                routes[(span.get("parent_span_id"), name)].append(position)

    dispatches: dict[int, tuple[int, str, Record]] = {}
    dispatched_by: dict[int, dict[str, int]] = defaultdict(dict)
    for call_id, results in tool_results.items():
        for result in results:
            source = _unique_in_scope(declarations[call_id], result, parents)
            if (source is not None and source < result
                    and _unique_in_scope(results, source, parents) == result):
                dispatches[result] = (source, call_id, declarations[call_id][source])
                dispatched_by[source][call_id] = result
                owners[result] = owners[source]

    parsed_dispatches = {}
    for result, (source, command) in _parsed_shell_dispatches(attrs, parents).items():
        if _tool_span_id(step_spans[result]):
            dispatch = dispatches.get(result)
            if dispatch is None or dispatch[0] != source:
                continue
        parsed_dispatches[result] = (source, command)
        owners[result] = owners[source]

    seen_context: dict[tuple[str | None, str], set[int]] = defaultdict(set)
    seen_copies: dict[tuple[str | None, str], set[int]] = defaultdict(set)
    context_probes: dict[str, list[tuple[int, str]]] = defaultdict(list)
    awaiting_retry: dict[str | None, int] = {}
    returned_paths: dict[str, dict[int, str]] = defaultdict(dict)
    discovered_paths: set[tuple[int, str]] = set()
    used_discoveries: set[tuple[int, str]] = set()
    file_views: dict[str, dict[int, list[tuple[int, str]]]] = defaultdict(dict)
    value_sources: dict[str | int, dict[int, str]] = defaultdict(dict)
    prior_agent = None

    def add(source: Record, target: Record, kind: Literal["control", "data"], relation: str, label: str, reason: str,
            evidence: list[Record], *, confidence: Literal["recorded", "inferred"] = "recorded", **details: Any) -> None:
        start, end = source["span_id"], target["span_id"]
        key = (start, end, relation)
        if start == end or key in links:
            return
        link: TraceLink = {"id": ":".join(key), "from": start, "to": end, "kind": kind, "relation": relation,
                "label": label, "reason": reason, "confidence": confidence, "evidence": evidence, **details}
        anchor = _anchor(span_by_id.get(end, {})) or _anchor(span_by_id.get(start, {}))
        if anchor:
            link["implementation_anchor"] = anchor
        links[key] = link

    for position, step in enumerate(steps):
        span, role = step_spans[position], roles[position]
        agent = str(step.get("agent") or "")
        handoff = _HANDOFF.fullmatch(agent) if role == "agent" else None
        action = actions[position]
        attributes = attrs[position]
        prior = steps[position - 1] if position else None
        input_results = {}
        nodes.append({"id": step["span_id"], "step": step["step"], "role": role,
                      "label": _label(step, role, action, handoff, calls[position]), "agent": agent,
                      "status": step.get("status"), "request": _excerpt(step.get("input")),
                      "response": _excerpt(step.get("output")), "span_id": step["span_id"]})

        if role in {"route", "condition"} and (route := _recorded_route(step)):
            later = [index for index in routes[span.get("parent_span_id"), route] if index > position]
            if len(later) == 1:
                target = steps[later[0]]
                add(step, target, "control", "routing", "Route execution",
                    "The recorded routing decision names this later execution step.",
                    [_evidence(step, "output", step["output"]), _evidence(target, "metadata", route)],
                    condition=f"Selected target: {route}")

        if role == "agent":
            previous_handoff = _HANDOFF.fullmatch(owners[prior_agent]) if prior_agent is not None else None
            if previous_handoff and previous_handoff[2].strip() == agent and parents[prior_agent] == parents[position]:
                source = steps[prior_agent]
                add(source, step, "control", "delegation", "Delegate execution",
                    "The handoff names the recipient, and the next agent record is from that recipient.",
                    [_evidence(source, "agent", source["agent"]), _evidence(step, "agent", agent)],
                    condition=f"Recipient: {agent}")

            request = step.get("input") or attributes.get("gen_ai.input.messages")
            scope = (parents[position] or step["span_id"], agent)
            messages = _result_messages(request, span)
            for message in messages:
                call = _call_id(message)
                if not call:
                    continue
                result = _unique_in_scope(tool_results[call], position, parents)
                if result is None or result >= position:
                    continue
                input_results[result] = message
                if result in seen_context[scope]:
                    continue
                source = steps[result]
                reconstructed = bool(attributes.get("message.request_source"))
                add(source, step, "data", "tool-context", "Read tool result",
                    "The tool result in the request has the same call ID as the source record.",
                    [_evidence(source, "metadata", f"tool_call_id={call}"),
                     _evidence(source, "output", source.get("output")),
                     _evidence(step, "input", {"tool_call_id": call, **message})],
                    confidence="inferred" if reconstructed else "recorded",
                    reuse="Matched by tool call ID",
                    **({"limitation": "This request was reconstructed from the exported mini-SWE chat history."}
                       if reconstructed else {}))
            if messages or _messages(request):
                seen_context[scope] = set(input_results)

            round_number = (span.get("attributes") or {}).get("round")
            if isinstance(round_number, int) and round_number > 0 and parents[position]:
                callers = rounds[parents[position], round_number - 1]
                if len(callers) == 1:
                    preceding = dispatched_by[callers[0]]
                else:
                    preceding = {}
                if (preceding and len(preceding) == len(calls[callers[0]])
                        and all(index in input_results for index in preceding.values())):
                    for call_id, index in preceding.items():
                        source = steps[index]
                        add(source, step, "control", "tool-continuation", "Continue after tools",
                            "The next recorded model round received the results from the preceding tool calls.",
                            [_evidence(source, "metadata", f"tool_call_id={call_id}"),
                             _evidence(step, "input", input_results[index])],
                            condition=f"Round {round_number + 1} received the tool results for round {round_number}")

            copies = {}
            if request:
                request_texts = _request_texts(request)
                matches = {text: sources for text, sources in context_probes.items()
                           if any(text in request_text for request_text in request_texts)}
                for text, candidates in matches.items():
                    if len(candidates) != 1 or any(text != other and text in other for other in matches):
                        continue
                    index, field = candidates[0]
                    copies[index] = text
                    if index in input_results or index in seen_copies[scope]:
                        continue
                    source = steps[index]
                    if attrs[index].get("message.interrupt_type"):
                        title = "Read harness feedback"
                    else:
                        title = {"context": "Reuse task context", "agent": "Reuse agent response"}.get(roles[index], "Reuse tool output")
                    add(source, step, "data", "copied-output", title,
                        "An identifying excerpt from this earlier step appears in the exported model request.",
                        [_evidence(source, field, text), _evidence(step, "input", text)],
                        confidence="inferred", reuse="Text excerpt matched after whitespace normalization",
                        **({"limitation": "mini-SWE exports the request from its recorded chat history."}
                           if attributes.get("message.request_source") else {}))
                seen_copies[scope] = set(copies)
            elif (not messages and prior and roles[position - 1] == "tool"
                  and _same_scope(position - 1, position, parents, owners)
                  and (path := _path_reuse(prior, step, action))):
                returned = _returned_path(prior)
                add(prior, step, "data", "path-reuse", f"Reuse {path}",
                    "The agent acknowledges the returned path and uses it in a view action.",
                    [_evidence(prior, "output", prior["output"]), _evidence(step, "output", f"view {action[1]}")],
                    confidence="inferred", reuse="Path match" if path == returned else "Directory extracted from returned path",
                    limitation="The full destination model request is unavailable. Evidence comes from the later action.")

            if (guard := awaiting_retry.pop(parents[position], None)) is not None and (guard in copies or guard in input_results):
                condition = attrs[guard].get("message.guardrail") or attrs[guard].get("message.interrupt_type")
                message = input_results.get(guard, copies.get(guard))
                add(steps[guard], step, "control", "retry-after-guard", "Retry after rejection",
                    "The harness recorded an action or submission rejection and supplied its feedback to the next model call.",
                    [_evidence(steps[guard], "metadata", condition), _evidence(step, "input", message)],
                    confidence="recorded" if guard in input_results and not attributes.get("message.request_source") else "inferred",
                    condition=f"Harness rejection: {condition}")

            view = _VIEW.match(action[1]) if action and action[0] in {"view", "str_replace", "insert"} else None
            if view:
                path = view[1]
                candidates = {index: excerpt for index, excerpt in returned_paths[path].items()
                              if _same_scope(index, position, parents, owners)}
                if len(candidates) == 1:
                    index, excerpt = next(iter(candidates.items()))
                    discovery = (index, path)
                    if discovery in discovered_paths and discovery not in used_discoveries:
                        source = steps[index]
                        if (source["span_id"], step["span_id"], "path-reuse") not in links and index not in input_results:
                            add(source, step, "data", "discovered-path", "Reuse discovered path",
                                "An earlier file search returned the exact path used by this action.",
                                [_evidence(source, "output", excerpt), _evidence(step, "output", " ".join(action))],
                                confidence="inferred", reuse="Exact path in the tool result and later action")
                        used_discoveries.add(discovery)
                if action[0] == "str_replace" and (old := _OLD_CODE.search(action[1])):
                    lines = [line.strip() for line in old[1].strip().splitlines()]
                    if len(lines) >= 2 and sum(map(len, lines)) >= 40:
                        matches = {index: excerpt for index, code in file_views[path].items()
                                   if _same_scope(index, position, parents, owners)
                                   and (excerpt := _copied_code(code, lines))}
                        if len(matches) == 1:
                            index, excerpt = next(iter(matches.items()))
                            add(steps[index], step, "data", "copied-code", "Reuse file excerpt",
                                "The edit's OLD block matches a previously read excerpt of the same file.",
                                [_evidence(steps[index], "output", excerpt), _evidence(step, "output", old[1])],
                                confidence="inferred", reuse="Same file and matching code lines")
            prior_agent = position

        consumed = arguments[position] if role == "agent" else step.get("input") if role == "tool" and position not in dispatches else None
        provenance: dict[int, dict[str, dict[str, str | int]]] = defaultdict(lambda: {"output": {}, "argument": {}})
        for field, value in _values(_json(consumed)):
            if not _reusable_value(field, value):
                continue
            candidates = {index: key for index, key in value_sources[value].items() if index in input_results}
            if not candidates:
                candidates = {index: key for index, key in value_sources[value].items()
                              if _same_scope(index, position, parents, owners)}
            if len(candidates) == 1:
                index, key = next(iter(candidates.items()))
                provenance[index]["output"][key or "value"] = value
                provenance[index]["argument"][field or "value"] = value
        for index, matches in provenance.items():
            source = steps[index]
            add(source, step, "data", "tool-argument", "Reuse result in arguments",
                "A value in this tool call's arguments exactly matches an earlier tool result field.",
                [_evidence(source, "output", matches["output"]),
                 _evidence(step, "output" if role == "agent" else "input", matches["argument"])],
                confidence="inferred", reuse="Exact value in the result and later call arguments")

        if role == "exit" and position in parsed_dispatches:
            source_index, command = parsed_dispatches[position]
            add(steps[source_index], step, "control", "submit", "Accept submission",
                "The parsed submission action led to the harness's recorded Submitted exit.",
                [_evidence(steps[source_index], "metadata", command), _evidence(step, "metadata", {"exit_status": "Submitted"})],
                condition="Exit status: Submitted")

        if role == "tool":
            call = _tool_span_id(span)
            caller_arguments = step.get("input")
            if position in dispatches:
                # A tool call ID pairs the action with its result for provenance.
                _, _, declaration = dispatches[position]
                caller_arguments = caller_arguments or _function(declaration).get("arguments")
            if position in parsed_dispatches:
                source_index, command = parsed_dispatches[position]
                returncode = attributes.get("message.returncode")
                evidence = [_evidence(steps[source_index], "metadata", command), _evidence(step, "output", step.get("output"))]
                if call:
                    evidence.append(_evidence(step, "metadata", f"tool_call_id={call}"))
                add(steps[source_index], step, "control", "parsed-execution", _shell_action_label(command),
                    "The recorded parser action was dispatched and the harness logged the matching shell observation.",
                    evidence, confidence="recorded" if call else "inferred",
                    **({"condition": f"Shell exit code: {returncode}"} if returncode is not None else {}))
            elif not call and prior and actions[position - 1] and not _HANDOFF.fullmatch(owners[position - 1]):
                prior_action = actions[position - 1]
                matched = _dispatch_evidence(prior_action, step)
                longrca_result = (step.get("source") == "dataset" and step.get("agent") == "Computer_terminal"
                                  and parents[position - 1] == parents[position])
                if matched or longrca_result:
                    # Associate the output with its producer for file and path reuse.
                    owners[position] = owners[position - 1]
                    verb = prior_action[0]
                    if not step.get("error") and step.get("status") != "error":
                        for path, excerpt in _search_paths(prior_action, step.get("output")).items():
                            returned_paths[path][position] = excerpt
                            discovered_paths.add((position, path))
                        if file := _VIEW.match(prior_action[1]):
                            output = _text(step.get("output"))
                            path = file[1]
                            if verb == "view" and f"Here's the result of running `cat -n` on {path}:" in output:
                                file_views[path][position] = [
                                    (int(line[1]), line[2]) for text in output.splitlines()
                                    if (line := _NUMBERED_LINE.match(text))
                                ]
                            elif verb in {"str_replace", "insert", "create"} and output.startswith(
                                    (f"The file {path} has been edited", f"The file {path} has been created")):
                                file_views[path].clear()
            if path := _returned_path(step):
                returned_paths[path].setdefault(position, path)
            output = step.get("output")
            if not step.get("error") and step.get("status") not in {"error", "cancelled"}:
                echoed = {value for _, value in _values(_json(caller_arguments))}
                for field, value in _values(_json(output)):
                    if value not in echoed and _reusable_value(field, value):
                        value_sources[value].setdefault(position, field)

        if attributes.get("message.guardrail") == "invalid_submission" or attributes.get("message.interrupt_type") == "FormatError":
            awaiting_retry[parents[position]] = position
        if probe := _context_probe(step, role):
            field, text = probe
            context_probes[text].append((position, field))

    if workflow:
        for source, target, decisions in _workflow_transitions(steps, spans, workflow):
            conditions = [f"{decision['source']} = {decision['branch']}"
                          for decision in decisions if "branch" in decision]
            add(source, target, "control", "workflow-transition",
                "Follow workflow branch" if conditions else "Continue workflow",
                "The recorded node executions follow the workflow edges, including the recorded branch if present.",
                [_evidence(source, "metadata", decisions), _evidence(target, "metadata", decisions[-1]["target"])],
                **({"condition": ", ".join(conditions)} if conditions else {}))

    # Append these protocol-specific inferences after the existing evidence so the primary edge stays stable.
    active_plans: dict[str | None, tuple[int, str, str]] = {}
    handoffs: dict[str | None, int] = {}
    writes: dict[str | None, dict[str, tuple[int, NumberedLines]]] = defaultdict(dict)
    for position, (step, role, action) in enumerate(zip(steps, roles, actions)):
        if role != "agent" or step.get("source") != "dataset":
            continue
        parent, owner = parents[position], owners[position]
        if _HANDOFF.fullmatch(owner):
            active_plans.pop(parent, None)
            handoffs[parent] = position
        elif parent in handoffs:
            source = handoffs.pop(parent)
            handoff = _HANDOFF.fullmatch(owners[source])
            if handoff[2].strip() == owner and (plan := _delegated_plan(steps[source].get("output"))):
                active_plans[parent] = (source, owner, plan)
        if parent in active_plans and active_plans[parent][1] != owner:
            active_plans.pop(parent)
        if not action or _HANDOFF.fullmatch(owner):
            continue
        result = position + 1
        receipt = (steps[result] if result < len(steps) and roles[result] == "tool" and parents[result] == parent
                and steps[result].get("source") == "dataset" and steps[result].get("agent") == "Computer_terminal"
                and not calls[position] and not _tool_span_id(step_spans[result]) else None)
        if receipt and receipt.get("status") != "cancelled":
            failure = _failed_action(action, _text(receipt.get("output")))
            if failure:
                error = _evidence(receipt, "output", failure.excerpt)
                add(step, receipt, "control", "failed-tool-execution", "Tool action failed",
                    "The terminal error identifies the operation attempted by this command.",
                    [_evidence(step, "output", " ".join(action)), error], confidence="inferred")
                next_position = result + 1
                if (owner and next_position < len(steps) and parents[next_position] == parent and owners[next_position] == owner
                        and steps[next_position].get("source") == "dataset" and (correction := actions[next_position])):
                    following = steps[next_position]
                    explanation = _text(following.get("output")).partition("`" * 3 + correction[0])[0].strip()
                    reason = _corrects_failed_action(failure, action, correction, explanation)
                    if reason:
                        action_text = " ".join(correction)
                        acknowledge = _PATH_CORRECTION if failure.kind == "missing-file" else _RETRY_ACTION
                        if failure.kind != "missing-module" and (phrase := acknowledge.search(explanation)):
                            context = _normalized(explanation[max(0, phrase.start() - 40):phrase.end() + 52])
                            action_text = "\n\n".join((context, action_text))
                        add(receipt, following, "control", "recover-after-error", "Recover after tool error", reason,
                            [error, _evidence(following, "output", action_text)], confidence="inferred")
        verb, arguments = action
        written_files = writes[parent]
        if verb in {"str_replace", "insert", "create"}:
            path_match = _VIEW.match(arguments)
            if not path_match:
                continue
            path = path_match[1]
            written_files.pop(path, None)
            if verb != "str_replace" or not (old := _OLD_CODE.search(arguments)):
                continue
            before = [line.strip() for line in old[1].strip().splitlines()]
            after = [line.strip() for line in arguments[old.end():].strip().splitlines()]
            if not after:
                continue
            if parent in active_plans:
                source, _, plan = active_plans[parent]
                if (match := _planned_edit(plan, path, before, after)):
                    add(steps[source], step, "data", "delegated-edit", "Reuse delegated code",
                        "The recipient's edit contains code from the delegated plan for the same file.",
                        [_evidence(steps[source], "output", match[0]), _evidence(step, "output", match[1])],
                        confidence="inferred", reuse="Same path and matching code in the NEW block",
                        limitation="The visible plan and edit ground reuse. The recipient's model request is unavailable here.")
            if receipt and (match := _edit_receipt(receipt, path, before, after)):
                add(step, receipt, "control", "confirmed-edit", "Apply confirmed edit",
                    "The terminal confirms this edit and reports its new code in the same file.",
                    [_evidence(step, "output", f"str_replace path={path}\nNEW\n{match[0]}"),
                     _evidence(receipt, "output", match[1])],
                    confidence="inferred", condition="The edit receipt matches the file and the NEW block")
                added = {line for line in after if len(line) >= 18 and line not in before and after.count(line) == 1}
                lines = {int(row[1]): (row[2].strip(), line) for line in match[1].splitlines()
                         if (row := _NUMBERED_LINE.match(line)) and row[2].strip() in added}
                if lines:
                    written_files[path] = (result, lines)
            continue
        if not written_files:
            continue
        if receipt and not receipt.get("error") and receipt.get("status") not in {"error", "cancelled"}:
            read = _numbered_file_read(action, _text(receipt.get("output")))
            if read:
                path, observed = read
                if path in written_files:
                    source, written = written_files[path]
                    matched = [number for number, (code, _) in observed.items()
                               if number in written and written[number][0] == code]
                    if matched:
                        add(steps[source], receipt, "data", "read-written-code", "Read back edited code",
                            "The later read returns new code from the last confirmed edit to the same file.",
                            [_evidence(steps[source], "output", f"The file {path} has been edited.\n"
                                      + "\n".join(written[number][1] for number in matched)),
                             _evidence(step, "output", arguments),
                             _evidence(receipt, "output", "\n".join(observed[number][1] for number in matched))],
                            confidence="inferred", reuse="Same file, line numbers, and newly written code")
                continue
        if verb in {"bash", "sh"}:
            # An unrecognized command addressing a tracked file may have modified it.
            files = {posixpath.basename(word) for word in re.findall(r"[\w./-]+", arguments)}
            for path in list(written_files):
                if posixpath.basename(path) in files:
                    written_files.pop(path)

    evidence_links = [link for link in links.values() if link["relation"] in _TRACE_EVIDENCE_RELATIONS]
    return {"steps": nodes, "links": _group_links(list(links.values())),
            "focus": trace_focus(steps, marks or [], analysis or {}), "evidence_links": _group_links(evidence_links)}
