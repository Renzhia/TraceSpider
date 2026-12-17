"""Root-cause analysis over a run's steps (HarnessFix failure-analysis bridge).

The localiser answers *which* step is the root cause; this module answers *why*. It reassembles the
run as a mini-swe-agent trajectory, compiles the same HTIR HarnessFix's pipeline uses, and makes one
model call for three things: a one-sentence headline, one paragraph of explanation, and the evidence
chain. HarnessFix models the same argument as four fields because its repair operators consume them
one by one; here the reader is a person, so it is one paragraph with a fixed internal order —
what the step decided, what the harness lacked, why the failure follows — and the one-sentence
conclusion is lifted out of it because that is the only line that fits on a card.

Only the deterministic half of HarnessFix is imported (``htir``, ``print_htir_compact``,
``extract_traj_summary`` — pure stdlib); the repair half and its bash exploration agent are not, so
one call replaces a shell session. The model comes from the same ``config.json`` the localiser uses.

The localisation is the **premise, not a hypothesis**: when the run carries a mark, the prompt says
so and ``normalize()`` pins the answer to that step, so the two methods never disagree about *where*.
Without a mark it degrades to a free analysis that names its own step.

Stored identifiers keep their old spelling (table ``diagnoses``, mark source ``diagnosed``) so
existing rows need no migration; the UI maps both to "root cause analysis".
"""
from __future__ import annotations

import importlib
import io
import json
import os
import re
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from . import localizer
from .localizer import MAX_NOTE, MAX_TASK_TEXT, _message_text
from .tasks import Registry

ROOT = Path(__file__).resolve().parents[3]
# Directory names stay as they were: they hold artefacts and LLM caches already on disk.
ARTIFACT_DIR = Path(os.environ.get("ANALYZE_ARTIFACTS") or os.environ.get("DIAGNOSE_ARTIFACTS")
                    or (ROOT / "data" / "diagnose"))
CACHE_DIR = Path(os.environ.get("ANALYZE_CACHE") or os.environ.get("DIAGNOSE_CACHE")
                 or (ROOT / "data" / "diagnose-cache"))
SOURCE = "diagnosed"                       # stored mark id, kept as-is for historical rows (UI maps the label)
HINT_SOURCES = ("located", "critical")     # localisation marks that decide the step to explain
MODE_ANCHORED = "anchored"                 # a mark exists: explain that step, do not re-locate
MODE_FREE = "free"                         # no mark at all: the analysis names its own step
_TASKS = Registry("ana_", "an analysis")
task_registry = _TASKS
TASKS = _TASKS.tasks
view = _TASKS.view
recent = _TASKS.recent

MAX_SUMMARY_CHARS = 24_000                 # evidence budgets: the trajectory summary and the HTIR
MAX_HTIR_CHARS = 16_000                    # projection are clipped independently, like the agent's
MAX_STEPS_CHARS = 20_000                   # own --char-limit flags in the bash pipeline
MAX_FOCUS_CHARS = 6_000                    # the anchored step gets its own, larger quota
MAX_PROMPT_CHARS = 90_000                  # overall prompt cap (longtraj's own cap is 120k)
HTIR_STEP_LIMIT = 14                       # compact-HTIR steps shown, mirrors print_htir_compact --step-limit
FOCUS_CONTEXT = 2                          # neighbour steps shown on each side of the focus step


# --------------------------------------------------------------------------- configuration

def harnessfix_home() -> Path:
    """Optional checkout used only to suggest a mini-swe-agent source directory."""
    return Path(os.environ.get("HARNESSFIX_HOME") or (ROOT.parent / "HarnessFix"))


def harnessfix_import(module: str = "htir"):
    """Load the bundled analysis modules without modifying the Python search path."""
    try:
        loaded = importlib.import_module(f"..harnessfix.{module}", __package__)
        return loaded, ""
    except Exception as exc:
        return None, f"harnessfix.{module} is not importable: {type(exc).__name__}: {exc}"


_import_harnessfix = harnessfix_import  # historical name, kept for the call sites below


def available() -> tuple[bool, str]:
    """Can the analysis run here: HarnessFix's deterministic parts + a model config + an LLM client."""
    module, reason = _import_harnessfix()
    if module is None:
        return False, reason
    try:
        from ..longtraj.llm import LLM  # noqa: F401
    except Exception as exc:
        return False, f"longtraj.llm is not importable: {type(exc).__name__}: {exc}"
    path = localizer.config_path()
    if not path.is_file():
        return False, "Connect an analysis model in Settings."
    return True, ""


def describe() -> dict[str, Any]:
    ok, reason = available()
    return {"available": ok, "reason": reason,
            "model": localizer._config_value("model_name") or localizer._config_value("model"),
            "max_tokens": localizer._config_value("max_tokens"),
            "default_source": default_source(), "hint_sources": list(HINT_SOURCES),
            "anchor_sources": list(HINT_SOURCES), "modes": [MODE_ANCHORED, MODE_FREE],
            "harnessfix_home": str(harnessfix_home()),
            "config": str(localizer.config_path()), "config_present": localizer.config_path().is_file()}


def default_source() -> str:
    return os.environ.get("ANALYZE_SOURCE") or os.environ.get("DIAGNOSE_SOURCE") or SOURCE


# The task statement is the same evidence the localiser extracts; one shared implementation.
task_description = localizer.task_description


# --------------------------------------------------------------------------- trajectory assembly

_FENCE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
_TAG = re.compile(r"<(?:mswea_bash_command|bash_code)>\s*(.*?)\s*</(?:mswea_bash_command|bash_code)>", re.DOTALL)


def _parse_commands(text: str) -> list[dict[str, str]]:
    """Commands an agent message carries, for the HTIR's tool-call events: fenced blocks and the
    mini-swe-agent style tags. Pure prose messages carry no action, which the HTIR records as such."""
    commands: list[str] = []
    for pattern in (_FENCE, _TAG):
        commands.extend(match.group(1).strip("\r\n") for match in pattern.finditer(text or ""))
    seen: set[str] = set()
    return [{"command": c} for c in commands if c and not (c in seen or seen.add(c))]


def _step_actions(step: dict[str, Any], text: str) -> list[dict[str, str]]:
    """What one agent message did, as the HTIR's tool-call events.

    A step that declares its ``tool_calls`` is read, not guessed: an imported trajectory knows the
    tool and its arguments, and a tool name is not something a regular expression can recover from
    the rendered text. Records without it (a live run's own spans, the research datasets) fall back
    to the harnesses' text conventions through ``_parse_commands``.
    """
    actions = [{"command": f"{call['name']} {call.get('arguments') or ''}".strip(), "tool": call["name"]}
               for call in (step.get("tool_calls") or [])
               if isinstance(call, dict) and isinstance(call.get("name"), str) and call["name"]]
    actions.extend(_parse_commands(text))
    seen: set[str] = set()
    return [a for a in actions if a["command"] and not (a["command"] in seen or seen.add(a["command"]))]


def _step_kind(step: dict[str, Any]) -> str:
    if step.get("role") == "assistant" or step.get("kind") in {"llm", "agent"}:
        return "assistant"
    return "user"


def build_trajectory(steps: list[dict[str, Any]], task_description: str, run_id: str,
                     run_status: str = "failed") -> dict[str, Any]:
    """Reassemble the Studio's steps as a mini-swe-agent-1.1-shaped trajectory — the format
    HarnessFix's ``compile_swe_htir`` and ``extract_traj_summary`` consume.

    Assistant steps keep their actions in ``extra.actions`` so the HTIR sees tool calls, file
    edits, verification and submission attempts exactly like in a real mini-swe-agent trace.
    """
    agents = sorted({s.get("agent") or "agent" for s in steps if _step_kind(s) == "assistant"})
    messages: list[dict[str, Any]] = [
        {"role": "system",
         "content": f"You are an autonomous agent. Agents in this trajectory: {', '.join(agents) or 'unknown'}. "
                    "Respond with your reasoning followed by exactly one action in a fenced code block."},
        {"role": "user", "content": task_description[:MAX_TASK_TEXT]},
    ]
    for step in steps:
        text = _message_text(step)[:MAX_TASK_TEXT]
        if _step_kind(step) == "assistant":
            messages.append({"role": "assistant", "content": text, "extra": {"actions": _step_actions(step, text)}})
        else:
            extra = {}
            if step.get("status") == "error":
                extra = {"returncode": 1, "exception_info": "step reported an error"}
            messages.append({"role": "user", "content": text, "extra": extra})
    api_calls = sum(1 for s in steps if _step_kind(s) == "assistant")
    return {"info": {"exit_status": run_status, "submission": "",
                      "model_stats": {"api_calls": api_calls, "instance_cost": 0.0}},
            "messages": messages, "model_calls": [], "trajectory_format": "mini-swe-agent-1.1",
            "_studio_run_id": run_id}


def export_artifacts(run_id: str, steps: list[dict[str, Any]], task_description: str,
                     run_status: str = "failed") -> dict[str, Any]:
    """Write the trajectory + HTIR bundle for one run under ``data/diagnose/<run_id>/``.

    These are the same artifacts HarnessFix's own pipeline reads in a shell (``extract_traj_summary``,
    ``print_htir_compact``, ...), so an analysis produced here can be re-checked with the original
    tooling — or by hand — against exactly the evidence the model saw.
    """
    htir_module, reason = _import_harnessfix()
    if htir_module is None:
        raise RuntimeError(reason)
    out = ARTIFACT_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    trajectory = build_trajectory(steps, task_description, run_id, run_status)
    traj_path = out / "trajectory.json"
    traj_path.write_text(json.dumps(trajectory, ensure_ascii=False, indent=1), encoding="utf-8")
    bundle = htir_module.compile_swe_htir(
        instance_id=run_id,
        failure_category="unresolved",          # category focuses SWE prompts; the generic bridge keeps the default
        paths={"traj_path": str(traj_path), "report_path": "", "test_output_path": ""},
        task_description=task_description[:MAX_TASK_TEXT],
    )
    htir_path = out / "htir.json"
    htir_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"dir": str(out), "traj_path": str(traj_path), "htir_path": str(htir_path)}


# --------------------------------------------------------------------------- evidence

def _trajectory_summary(traj_path: Path) -> str:
    """The same bounded summary the analysis agent produces with ``extract_traj_summary.py``."""
    from ..harnessfix.extract_traj_summary import main as summarize
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        summarize(str(traj_path), full=False, char_limit=MAX_SUMMARY_CHARS)
    text = buffer.getvalue()
    return text[:MAX_SUMMARY_CHARS - 80] + "\n... [trajectory summary truncated]\n" \
        if len(text) > MAX_SUMMARY_CHARS else text


def _htir_projection(htir_path: Path, step_limit: int | None = None) -> str:
    """The same bounded HTIR projection the analysis agent produces with ``print_htir_compact.py``.
    ``step_limit`` narrows it for callers that only need the anchor neighbourhood."""
    from ..harnessfix.print_htir_compact import build_compact_bundle
    from ..harnessfix.print_htir_compact import _clip
    bundle = json.loads(htir_path.read_text(encoding="utf-8", errors="replace"))
    text = json.dumps(_clip(build_compact_bundle(bundle, step_limit or HTIR_STEP_LIMIT)), ensure_ascii=False, indent=1)
    return text[:MAX_HTIR_CHARS - 80] + "\n... [compact HTIR output truncated]\n" \
        if len(text) > MAX_HTIR_CHARS else text


def _collapse(value: Any, limit: int) -> Any:
    """Shorten one argument value while keeping the JSON around it well formed."""
    if isinstance(value, str):
        return value if len(value) <= limit else f"{value[:limit]}…({len(value) - limit} more chars)"
    if isinstance(value, list):
        head = [_collapse(v, limit) for v in value[:3]]
        return head + ([f"…({len(value) - 3} more items)"] if len(value) > 3 else [])
    if isinstance(value, dict):
        return {k: _collapse(v, limit) for k, v in value.items()}
    return value


def _call_line(call: dict[str, Any], limit: int = 160) -> str:
    """One tool call as a line whose shape survives clipping.

    A JSON object cut at an arbitrary offset reads as a malformed — even empty — payload: an
    analysis already blamed a step for "submitting an empty argument string" that was only the
    600-character excerpt ending mid-object. So long values are collapsed with their size instead,
    and the object stays closed.
    """
    name = str(call.get("name") or "tool")
    text = str(call.get("arguments") or "")
    try:
        args = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return f"{name} {text[:limit]}…({max(0, len(text) - limit)} more chars)" if len(text) > limit else f"{name} {text}"
    return f"{name} " + json.dumps(_collapse(args, limit), ensure_ascii=False)


def _steps_excerpt(steps: list[dict[str, Any]], head: int = 6, tail: int = 10) -> str:
    """Head + tail of the run's own steps with their Studio numbers, so the analysis's causal chain
    can quote steps the reader can click. Mirrors select_head_tail."""
    def render(step: dict[str, Any]) -> str:
        calls = step.get("tool_calls") or []
        text = " ; ".join(_call_line(c) for c in calls) if calls else _message_text(step)[:600].replace("\n", " ")
        return f"  step {step['step']} [{step.get('kind') or '?'}] {step.get('agent') or ''}: {text}".rstrip()
    if len(steps) <= head + tail:
        return "\n".join(render(s) for s in steps)
    omitted = len(steps) - head - tail
    return "\n".join([*(render(s) for s in steps[:head]),
                      f"  ... {omitted} intermediate steps omitted ...",
                      *(render(s) for s in steps[-tail:])])


def attribution_hint(marks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Localisation marks as returned by the localiser: the input to the anchored-step choice."""
    return [{"step": int(m["step"]), "source": m["source"], "note": (m.get("note") or "").split("\n")[0][:200]}
            for m in marks if m.get("source") in HINT_SOURCES]


def anchor_step(marks: list[dict[str, Any]], requested: int | None = None) -> int | None:
    """The step this analysis has to explain: an explicit request wins (a script named it),
    otherwise the first localisation mark. ``None`` means no anchor — the analysis then has to find
    the step itself (``mode="free"``)."""
    if requested is not None:
        return int(requested)
    hints = attribution_hint(marks)
    return int(hints[0]["step"]) if hints else None


def _full_text(step: dict[str, Any]) -> str:
    """Everything a step carries: the message body first, then its reasoning and its input.
    ``_message_text`` only returns one of them, which is too thin to judge a step."""
    body = _message_text(step)
    parts = [body]
    think = step.get("think")
    if isinstance(think, str) and think.strip() and think.strip() not in body:
        parts.append("REASONING: " + think)
    raw_input = step.get("input")
    if isinstance(raw_input, str) and raw_input.strip() and raw_input.strip() not in body:
        parts.append("INPUT: " + raw_input)
    return "\n".join(p for p in parts if p)


def _focus_block(steps: list[dict[str, Any]], step_no: int) -> str:
    """One step in full, plus its immediate neighbours: a single step cannot be judged without the
    decision that produced it and the observation it received."""
    index = next((i for i, s in enumerate(steps) if int(s["step"]) == step_no), None)
    if index is None:
        return f"  step {step_no}: (not part of this run)"
    lines: list[str] = []
    for step in steps[max(0, index - FOCUS_CONTEXT):index]:
        lines.append(f"  [before] step {step['step']} [{step.get('kind') or '?'}] "
                     f"{_message_text(step)[:400]}".rstrip())
    focus = steps[index]
    lines.append(f"  >>> step {focus['step']} [{focus.get('kind') or '?'}] "
                 f"agent={focus.get('agent') or '?'} status={focus.get('status') or '?'}\n"
                 f"{_full_text(focus)[:MAX_FOCUS_CHARS]}")
    for step in steps[index + 1:index + 1 + FOCUS_CONTEXT]:
        lines.append(f"  [after] step {step['step']} [{step.get('kind') or '?'}] "
                     f"{_message_text(step)[:400]}".rstrip())
    return "\n".join(lines)


# --------------------------------------------------------------------------- prompt

SYSTEM = """You are an expert agent-system analyst explaining why one step of an LLM-agent
trajectory is wrong, in the style of the HarnessFix failure-analysis method: ground every claim in
the evidence, name the specific design decision or code path of the agent system that let this
happen, and say what a better design would look like.

Evidence formats:
- TRAJECTORY SUMMARY: exit status, every command the agent ran, loop detection, its thoughts per step.
- HTIR PROJECTION: a compact harness-trace intermediate representation (steps, tool calls,
  verification and submission events, causal edges) built from the same trajectory.
- STEPS: the run's own numbered steps; step numbers here are the ones the reader will see.
- ANCHOR, when present: the step another localisation method identified as the root cause, quoted
  in full with its neighbours. It is the premise of this analysis, not a question.

When an ANCHOR is given the localisation is settled: do not re-locate and do not argue for a
different step as the answer. Explain that step — what it received, what it decided, and why that
decision is wrong. Other steps may appear in the causal chain as upstream causes or downstream
consequences, but the answer stays on the anchor step.

Without an ANCHOR, analyse the run as a whole and name the step that best explains the failure.

The answer is three things: `headline` (one sentence), `explanation` (one paragraph) and
`root_cause_chain` (the evidence). They do different jobs and must not repeat each other.

`headline` is the conclusion on its own: a reader who sees only this line must know what broke and
which part of the harness carries it. `explanation` earns it, in this order — what the step under
analysis received and decided, and the concrete defect in that decision; the design decision, missing
check or serialisation that made that wrong decision the natural one; why the failure follows from it,
not merely that it could; and the one property the system should have had instead. Hard rules:
- `headline` is a claim, not a topic. Name the component, field, message or code path that carries the
  defect; "the agent failed to follow the instructions" names nothing. It must be possible to refute
  the headline with the explanation and the chain underneath it.
- `explanation` opens on the step, then moves to the system. Sentence one: its subject is that step or
  its agent — never a later step doing something. From sentence two on, the subject is the harness. If
  the step only delegated, it did not run a command, and saying it did moves another step's behaviour
  into this one.
- Do not restate the headline in the explanation, and do not narrate the trajectory. A paragraph that
  only retells the step has failed; the sentences that matter are the ones about what the harness lacked.
- Keep the explanation to about 50-65 words. Give the step, the missing safeguard and its consequence,
  and the needed guarantee in three short sentences. Use only the context needed to connect them.
- Do not conclude that something failed because the run took more steps, ran more tests, or retried.
  Length is not a defect; only a wrong decision, state or message is.
- The defect must be the one that produced this failure, not one it could have produced. If the
  evidence shows the step did the right thing, the defect is where the harness accepted a wrong
  result as correct — never "it might have broken the rule, but here it complied by chance".
- Do not hedge in the headline: no "may", "might", "possibly", "could". If the evidence does not show
  the whole mechanism, say which part is uncertain — in the explanation, in that sentence — not as a
  softer headline.
- The explanation closes with one property the system should have, never two: if the sentence puts two
  designs on either side of "or", you have not decided. Do not name files or write a patch — that
  belongs to the repair stage."""

WORKFLOW_SYSTEM = (
    "You analyze agent workflow failures using the recorded task and node outputs. "
    "Each numbered line is a real executed node. Execution success indicates that the node ran. "
    "Trace the undesired final result backward through the decisions and information it depended on. "
    "Fault localization is to the earliest wrong decision supported by the evidence. A later review "
    "or final-output check can be a contributing failure. Prefer identifying a wrong category, route, "
    "state value, or tool result upstream when that caused later nodes to lack the information needed "
    "to solve the task. Cite actual steps and use only available evidence. "
    "When an ANCHOR is given, explain that step without relocating it."
)


def build_prompt(steps: list[dict[str, Any]], task_description: str, summary: str,
                 htir_text: str, hints: list[dict[str, Any]],
                 anchor: int | None = None, *, workflow: bool = False) -> str:
    """The analysis prompt. With an anchor it shows that step in full and asks why it failed;
    without one it asks the model to find the step itself."""
    parts = [f"## Task\n{task_description[:MAX_TASK_TEXT] or '(no task description recorded)'}"]
    if workflow:
        parts.append(f"## Steps\n{_steps_excerpt(steps)}")
    else:
        parts.append(f"## Trajectory summary\n{summary or '(empty)'}")
        parts.append(f"## HTIR projection\n{htir_text or '(empty)'}")
        parts.append(f"## Steps ({len(steps)} total)\n{_steps_excerpt(steps)}")
    instructions = []
    if anchor is not None:
        source = next((h["source"] for h in hints if int(h["step"]) == int(anchor)), "")
        instructions.append(f"## Anchor — step {anchor}, the step to explain\n{_focus_block(steps, anchor)}")
        instructions.append("## The root-cause step\nStep " + str(anchor)
                     + (f" was marked by '{source}'" if source else " was chosen for this analysis")
                     + ". The localisation is given: explain why this step is the failure,"
                       " do not re-locate it.")
    instructions.append("""## Your analysis

Return ONLY a JSON object with exactly these fields:

{
  "responsible_step": <int: the run's step number for the decision explained, or the given anchor>,
  "headline": "<one sentence, ≤25 words: what the harness lacks or does wrong, naming the component,
                field, message or code path that carries it. Standalone — a reader who sees only this
                line must know what broke and where. No 'The agent failed to', no may/might/possibly,
                no 'or'>",
  "explanation": "<one compact paragraph of three short sentences, aiming for 50-65 words. Keep it
                  under 70 words unless an essential causal detail needs more room. Sentence 1 gives
                  the step's decision and concrete defect, with only the input needed to understand it.
                  Sentence 2 names the harness mechanism or missing check and directly connects it to
                  the observed failure. Sentence 3 gives one property the system should have instead.
                  No file names, no patch, no 'or'. Do not restate the headline, do not narrate later
                  steps. Before returning, shorten any repeated context or examples>",
  "affected_component": "<main_loop | system_prompt | tool_use | testing | format_parsing | error_handling | other>",
  "defect_class": "<termination | tool_affordance | parsing | verification | protocol | context | orchestration | state_mutation | other>",
  "root_cause_chain": [{"step": <int>, "what": "<one action phrase, usually 5-8 words>"}]
}

`root_cause_chain` carries the evidence: 2-4 steps on the causal path from the step under analysis to
the failure, first entry being that step. Use the run's step numbers from STEPS or ANCHOR in execution
order. Start each `what` with a verb and keep only the action or outcome that advances the chain.
The UI shows the step number separately. Aim for 5-8 words per entry and use up to 10 when needed to
keep the causal link clear.""")
    suffix = "\n\n" + "\n\n".join(instructions)
    return "\n\n".join(parts)[:MAX_PROMPT_CHARS - len(suffix)] + suffix


# --------------------------------------------------------------------------- result handling

_ALLOWED_COMPONENTS = {"main_loop", "system_prompt", "tool_use", "testing", "format_parsing",
                       "error_handling", "other"}
_ALLOWED_DEFECTS = {"termination", "tool_affordance", "parsing", "verification", "protocol",
                    "context", "orchestration", "state_mutation", "other"}

# ``severity`` and ``confidence`` used to be asked for here and are deliberately gone. Both were a
# bare judgement with no checkable criterion, and the confidence in particular was measured not to
# carry signal: on the 188 stored predictions the location stage's self-reported score clustered at
# 0.85/0.90/0.95 and the most confident group was right 50% of the time against 42% for the least.
# A number that cannot be falsified is not evidence, so the analysis no longer emits one.

# HarnessFix's paper schema and general agent vocabulary name a few components differently; fold the
# common ones into this bridge's set instead of losing the answer to "other".
_CHOICE_ALIASES = {
    "tool_interface": "tool_use", "tool_call": "tool_use", "tool_calls": "tool_use",
    "file_editing": "tool_use", "file_edit": "tool_use", "environment": "tool_use",
    "prompt": "system_prompt", "instructions": "system_prompt",
    "tests": "testing", "test": "testing", "verification_gap": "verification",
    "protocol_compliance": "protocol", "state": "state_mutation",
    "orchestration": "main_loop",       # HarnessFix's orchestration layer lives in the main loop
}


def _norm_choice(value: Any, allowed: set[str]) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in allowed:
        return text
    for candidate in allowed:                      # tolerate prefixes like "system_prompt_design"
        if text.startswith(candidate):
            return candidate
    alias = _CHOICE_ALIASES.get(text)
    return alias if alias in allowed else "other"


def normalize(result: dict[str, Any], steps: list[dict[str, Any]],
              hints: list[dict[str, Any]], anchor: int | None = None) -> dict[str, Any]:
    """Clamp the model's answer to the schema and the run's own step numbers.

    With an anchor the answer is pinned to it: the localisation decides *which* step, so this
    analysis never moves it — only the explanation, the classification and the evidence chain come
    from the model. Free mode (no anchor) takes the model's own step, falling back to a mark,
    the first step in the model's causal chain, or the run's first step.
    """
    valid = {int(s["step"]) for s in steps}
    evidence = []
    for item in result.get("root_cause_chain") or result.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        try:
            ev_step = int(item.get("step"))
        except (TypeError, ValueError):
            continue
        if ev_step in valid:
            evidence.append({"step": ev_step, "what": str(item.get("what") or "")[:300]})
    anchor_no = int(anchor) if anchor is not None and int(anchor) in valid else None
    if anchor_no is not None:
        step = anchor_no
    else:
        step = None
        for value in (result.get("responsible_step"), result.get("harnessfix_step")):
            # Older prompts used harnessfix_step or supplied only the causal chain.
            try:
                candidate = int(value)
            except (TypeError, ValueError):
                continue
            if candidate in valid:
                step = candidate
                break
        if step is None:
            if hints and int(hints[0]["step"]) in valid:
                step = int(hints[0]["step"])
            elif evidence:
                step = evidence[0]["step"]
            else:
                step = min(valid)
    if not any(e["step"] == step for e in evidence):
        evidence.insert(0, {"step": step, "what": "the step under analysis"})
    return {
        "responsible_step": step,
        "anchor_step": anchor_no,
        "mode": MODE_ANCHORED if anchor_no is not None else MODE_FREE,
        "headline": str(result.get("headline") or "").strip()[:300],
        "explanation": _explanation(result)[:4000],
        "affected_component": _norm_choice(result.get("affected_component"), _ALLOWED_COMPONENTS),
        "defect_class": _norm_choice(result.get("defect_class"), _ALLOWED_DEFECTS),
        "evidence": evidence[:8],
        "hint_steps": [int(h["step"]) for h in hints],
    }


def _explanation(result: dict[str, Any]) -> str:
    """The one paragraph. Answers cached before the merge (and records already in the ``diagnoses``
    table) carry two blocks, ``step_failure`` + ``root_cause``, or HarnessFix's four fields; splice
    them back together so an old row still reads as one argument."""
    merged = str(result.get("explanation") or "").strip()
    if merged:
        return merged
    halves = [str(result.get(key) or "").strip() for key in ("step_failure", "root_cause")]
    if not any(halves):
        halves = [str(result.get(key) or "").strip()
                  for key in ("failure_reason", "agent_design_issue")]
    return "\n\n".join(half for half in halves if half)


def _first_sentence(text: str, limit: int = 200) -> str:
    text = " ".join(str(text or "").split())
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    head = match.group(1) if match else text
    if len(head) <= limit:
        return head
    # Cut on a word boundary: a legacy headline that ends mid-word ("structur…") reads as a bug.
    cut = head[:limit - 1].rsplit(" ", 1)[0] if " " in head[:limit - 1] else head[:limit - 1]
    return cut.rstrip(" ,;:") + "…"


def derived(result: dict[str, Any]) -> dict[str, Any]:
    """Fill ``headline`` / ``explanation`` on records written before the merge.

    Read-time only: the row in ``diagnoses`` is returned untouched everywhere else, so this is the
    one place that knows how to read an old record. Both readers of an analysis (the run page and
    ``/verdict``) go through it, otherwise a run analysed last month renders as an empty card.
    """
    explanation = str(result.get("explanation") or "").strip() or _explanation(result)
    headline = str(result.get("headline") or "").strip()
    if not headline:
        # The old prompt opened ``root_cause`` with a statement about the system, which is the
        # closest thing an old row has to a headline. ``step_failure`` opens on the step ("Step 21
        # received …") and reads as narration, so it is only the second choice.
        lead = str(result.get("root_cause") or "").strip() or explanation
        headline = _first_sentence(lead)
    return {**result, "headline": headline, "explanation": explanation}


def _note(result: dict[str, Any]) -> str:
    """The mark's note: the step, the component, and the one line that says what is wrong. The rest
    of the analysis lives in the diagnoses table — a note is a pointer, not a second copy of the
    result. Everything here is a key ``normalize`` always writes, so nothing needs a guard."""
    head = " · ".join(["Root cause analysis", f"step {result['responsible_step']}",
                       f"component {result['affected_component']}"])
    body = str(result.get("headline") or "")
    return (head + "\n\n" + body)[:MAX_NOTE]


# --------------------------------------------------------------------------- running

def _run_task(task: dict[str, Any], store: Any, run_id: str, steps: list[dict[str, Any]],
              task_text: str, run_status: str, dry_run: bool, anchor: int | None) -> None:
    try:
        from ..longtraj.llm import LLM
        started = time.time()
        artifacts = export_artifacts(run_id, steps, task_text, run_status)
        hints = attribution_hint(store.step_marks(run_id))
        workflow = (store.get_run(run_id) or {}).get("origin") == "connected"
        summary = "" if workflow else _trajectory_summary(Path(artifacts["traj_path"]))
        projection = "" if workflow else _htir_projection(Path(artifacts["htir_path"]))
        prompt = build_prompt(steps, task_text, summary, projection, hints, anchor, workflow=workflow)
        if dry_run:
            result = normalize({"responsible_step": anchor, "headline": "dry run",
                                "explanation": "dry run",
                                "affected_component": "other", "defect_class": "other",
                                "root_cause_chain": []}, steps, hints, anchor)
            usage: dict[str, Any] = {"dry_run": True}
        else:
            llm = LLM(config=str(localizer.config_path()), cache_dir=str(CACHE_DIR))
            raw = llm.generate_obj(prompt, max_tokens=int(localizer._config_value("max_tokens") or 2048),
                                   system=WORKFLOW_SYSTEM if workflow else SYSTEM)
            # Guard on the paragraph, not on the headline: a model that returned only a headline
            # would still pass, and the page would have nothing under it.
            if not isinstance(raw, dict) or not _explanation(raw):
                raise ValueError("the model returned no usable analysis JSON")
            usage = dict(getattr(llm, "usage", {}) or {})
            result = normalize(raw, steps, hints, anchor)
        note = _note(result)
        # One flag per analysis: a re-run supersedes this module's earlier mark. The localisation
        # mark is a different method and is left untouched, so the run keeps both.
        for mark in store.step_marks(run_id):
            if mark.get("source") == task["source"]:
                store.delete_step_mark(run_id, int(mark["step"]), mark["source"])
        store.set_step_mark(run_id, result["responsible_step"], task["source"], note)
        store.save_analysis(run_id, task["id"], result)
        _TASKS.update(task, status="done", step=result["responsible_step"], analysis=result,
                      artifacts=artifacts, usage=usage, note=note,
                      duration_s=round(time.time() - started, 1), finished=time.time(),
                      mark={"run_id": run_id, "step": result["responsible_step"],
                            "source": task["source"], "note": note})
    except Exception as exc:
        _TASKS.update(task, status="failed", error=f"{type(exc).__name__}: {exc}"[:1000],
                      finished=time.time())


def start(store: Any, run_id: str, steps: list[dict[str, Any]], task_text: str, run_status: str = "failed",
          *, source: str | None = None, dry_run: bool = False,
          anchor: bool = True, step: int | None = None) -> dict[str, Any]:
    """Start the root-cause analysis on one run. ``anchor`` explains the step the localisation
    named (the default chaining); ``step`` names that step explicitly. ``anchor=False`` with no
    step is a free analysis with no prior at all."""
    ok, reason = available()
    if not ok:
        raise RuntimeError(reason)
    target = anchor_step(store.step_marks(run_id), step) if (anchor or step is not None) else None
    if target is not None and int(target) not in {int(s["step"]) for s in steps}:
        raise RuntimeError(f"step {target} is not part of this run")
    task = _TASKS.start(
        run_id, model=localizer._config_value("model_name") or localizer._config_value("model"),
        source=(source or default_source()).strip() or SOURCE, steps=len(steps), anchor=target,
        mode=MODE_ANCHORED if target is not None else MODE_FREE,
        hints=attribution_hint(store.step_marks(run_id)), dry_run=dry_run,
        step=None, analysis=None, artifacts=None, usage={}, note=None,
    )
    threading.Thread(target=_run_task, args=(task, store, run_id, steps, task_text, run_status, dry_run, target),
                     name=f"analyze-{task['id']}", daemon=True).start()
    return view(task["id"])
