"""Root-cause localisation over a run's steps (LongTraj attribution bridge).

The run's numbered steps go to LongTraj's ``AttributionEngine``; the step it names is written to
``step_marks`` as ⚑ located, so it renders next to the dataset's own annotation.

Two routes exist inside the tool, chosen by the trajectory's structure: a trajectory with the exact
``DiagnostAgent (-> ActionAgent)`` handoff is an episode-first problem and takes the LongRCA route,
everything else the main pipeline. The routing is asked for explicitly — the bundled
``integration.run`` would otherwise answer every LongRCA trajectory with the generic pipeline — and
the route taken is reported back.

LongTraj is bundled. Live localization requires a model configuration. The model
call happens on a worker thread; the request only starts the task.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .tasks import Registry

if TYPE_CHECKING:
    from .trace_longtraj import LongTrajInference as TraceInference

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
MAX_TASK_TEXT = 20000          # per-message cap: one pathological message must not blow up the prompt
MAX_NOTE = 1500                # step_marks.note is capped at 2000 by the API
HANDOFF_NAME = "DiagnostAgent (-> ActionAgent)"      # the structure the LongRCA route is defined on
ROUTE_LONGRCA = "longrca_episode"
ROUTE_MAIN = "longtraj_main"
_TASKS = Registry("loc_", "a localisation")
task_registry = _TASKS
TASKS = _TASKS.tasks           # kept module-level: the task list is part of this bridge's surface
view = _TASKS.view
recent = _TASKS.recent


# --------------------------------------------------------------------------- configuration

def config_path() -> Path:
    """LongTraj's own config (base_url / api_key / model_name); $LONGTRAJ_CONFIG overrides."""
    return Path(os.environ.get("LONGTRAJ_CONFIG") or (ROOT / "config.json"))


def _config_value(key: str) -> str:
    """Read one scalar from the shared analysis configuration."""
    try:
        with open(config_path(), encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw.get("llm"), dict):
            raw = {**raw, **raw["llm"]}
        value = raw.get(key)
        return str(value) if isinstance(value, (str, int, float)) and str(value).strip() else ""
    except Exception:
        return ""


def default_profile() -> str:
    """The recorded pipeline profile. It is a prompt/compression recipe, not a model choice, so it belongs in the
    config file next to the model: `"profile": "generic" | "sp_qwen_clean" | ...`."""
    return (os.environ.get("LONGTRAJ_PROFILE") or _config_value("profile") or "generic").strip()


def default_source() -> str:
    """The name of the mark this bridge writes. It is what the step flags read as `⚑ <source>`; a neutral word, since
    the analysis names a candidate step rather than an error."""
    return os.environ.get("LONGTRAJ_SOURCE", "located")


LEGACY_SOURCES = ("longtraj", "critical", "located")   # earlier names of this bridge's own mark


def _cache_dir() -> Path:
    return Path(os.environ.get("LONGTRAJ_CACHE") or (ROOT / "data" / "longtraj-cache"))


def _trace_dir() -> Path:
    return Path(os.environ.get("LONGTRAJ_TRACES") or (ROOT / "data" / "longtraj-traces"))


def configured_model() -> str:
    return _config_value("model_name") or _config_value("model")


def available(model_options: dict[str, str] | None = None) -> tuple[bool, str]:
    """Is the localisation tool importable, and if not, why not."""
    try:
        from ..longtraj.integration import AttributionEngine  # noqa: F401
    except Exception as exc:  # ImportError, or a broken install
        return False, f"longtraj is not importable: {type(exc).__name__}: {exc}"
    if model_options and "base_url" in model_options:
        return (True, "") if model_options.get("api_key") else (False, "Set OPENAI_API_KEY on the shared provider.")
    path = config_path()
    if not path.is_file():
        return False, "Connect an analysis model in Settings."
    return True, ""


def describe(model_options: dict[str, str] | None = None) -> dict[str, Any]:
    """Report availability and the effective Settings choice."""
    ok, reason = available(model_options)
    return {"available": ok, "reason": reason,
            "profile": default_profile(), "model": (model_options or {}).get("model") or configured_model(),
            "max_tokens": _config_value("max_tokens"),
            "default_source": default_source(),
            "requires_handoff": HANDOFF_NAME, "route_longrca": ROUTE_LONGRCA, "route_main": ROUTE_MAIN,
            "config": str(config_path()), "config_present": config_path().is_file()}


# --------------------------------------------------------------------------- request building

def _message_text(step: dict[str, Any]) -> str:
    """Use recorded message text or serialize a workflow node's structured output."""
    for key in ("output", "input"):
        value = step.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for key in ("output", "input"):
        value = step.get(key)
        if isinstance(value, dict):
            for inner in ("content", "value", "text", "message"):
                if isinstance(value.get(inner), str) and value[inner].strip():
                    return value[inner]
    output = step.get("output")
    if isinstance(output, (dict, list)) and output:
        return json.dumps(output, ensure_ascii=False)
    return ""


def _workflow_evidence(step: dict[str, Any], fields: list[str],
                       checkpoint_states: dict[str, dict[str, Any]]) -> str:
    evidence = {}
    for field in ("output", "input", "error"):
        value = step.get(field)
        if field == "input" and isinstance(value, dict):
            checkpoint_id = value.get("checkpoint_in")
            state = checkpoint_states.get(checkpoint_id, {}) if isinstance(checkpoint_id, str) else {}
            value = {key: state[key] for key in fields if key in state} | {
                key: entry for key, entry in value.items() if key != "checkpoint_in"
            }
        if value not in (None, "", {}, []):
            evidence[field] = value
    return json.dumps(evidence, ensure_ascii=False) if evidence else ""


def build_request(steps: list[dict[str, Any]], task_description: str, task_id: str,
                  *, workflow: bool = False,
                  workflow_fields: list[dict[str, Any]] | None = None,
                  checkpoint_states: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """A task description plus an ordered message list; step ids are the Studio's own step numbers.

    ``name`` must stay the agent label verbatim: the LongRCA route finds episode boundaries by exact
    name match, so a display name would hide every handoff and demote the run to the generic pipeline.
    """
    fields = [field["path"] for field in workflow_fields or [] if field.get("path")]
    history = []
    for step in steps:
        kind = step.get("kind")
        if workflow:
            text = _workflow_evidence(step, fields, checkpoint_states or {})
            default_role = "tool" if kind in {"tool", "retriever", "embedding", "reranker"} else "assistant"
        else:
            text = _message_text(step)
            default_role = "assistant" if kind in {"llm", "agent"} else "user"
        history.append({
            "step": str(step["step"]),
            # Keep exported exit records at their original positions as non-attributable context.
            "role": "system" if step.get("role") == "exit" else step.get("role") or default_role,
            "name": step.get("agent") or "",
            "content": text[:MAX_TASK_TEXT],
        })
    request = {"task_id": task_id, "task_description": task_description[:MAX_TASK_TEXT], "steps": history}
    if workflow:
        request["meta"] = {"trajectory_kind": "workflow"}
        if workflow_fields:
            request["meta"]["workflow_fields"] = [
                {"path": field["path"], "description": field.get("description") or ""}
                for field in workflow_fields if field.get("path")
            ]
    return request


def handoff_steps(steps: list[dict[str, Any]]) -> list[int]:
    """Steps the LongRCA route can start an episode at; empty means the run takes the main pipeline."""
    return [int(s["step"]) for s in steps if (s.get("agent") or "") == HANDOFF_NAME]


def route_for(steps: list[dict[str, Any]]) -> str:
    return ROUTE_LONGRCA if handoff_steps(steps) else ROUTE_MAIN


def task_description(store: Any, run_id: str) -> str:
    """The task statement the trajectory started with.

    Never the dataset's ``mistake_reason`` / ``mistake_step``: those are the ground truth, and feeding
    them in would turn the measurement into a lookup.
    """
    for span in store.spans(run_id):
        if span.get("parent_span_id") is not None:
            continue
        attrs = span.get("attributes") or {}
        for key in ("input.value", "dataset.task", "task"):
            value = attrs.get(key)
            if isinstance(value, str) and value.strip():
                return value
    for span in store.spans(run_id):
        attrs = span.get("attributes") or {}
        if attrs.get("dataset.step") == 0:
            value = span.get("output") or span.get("input")
            if isinstance(value, str):
                return value
    run_input = (store.get_run(run_id) or {}).get("input")
    if isinstance(run_input, str):
        return run_input
    if isinstance(run_input, (dict, list)) and run_input:
        return json.dumps(run_input, ensure_ascii=False)
    return ""


# --------------------------------------------------------------------------- running

def _note(step: Any) -> str:
    """The localisation on one line: which step, and nothing else.

    It used to carry the model's self-reported confidence, the model name, the LongRCA episode index
    and the token count. The confidence is gone because it was measured not to carry signal — on the
    188 stored predictions it clustered at 0.85/0.90/0.95 and the most confident group was right 50%
    of the time against 42% for the least confident. The rest is run metadata that says nothing about
    the answer. The model's ``reason`` stays in the task record: it is a scratchpad that argues with
    itself and gets truncated mid-sentence."""
    return f"Root cause step {int(step)}"[:MAX_NOTE]


def _locate(engine: Any, request: dict[str, Any]) -> tuple[dict[str, Any], str, Any]:
    """Run one trajectory; return its result, the route that answered it, and the chosen step's external id."""
    from ..longtraj.integration import prepare_trajectory
    from ..longtraj.longrca_specialized import is_longrca_trajectory, locate as locate_episode

    prepared = prepare_trajectory(request)
    if is_longrca_trajectory(prepared.trajectory):
        # The recorded episode method, on the engine's own client so the prompt cache and usage are shared.
        raw = locate_episode(prepared.trajectory, engine.llm)
        index = raw.get("critical_step")
        valid = isinstance(index, int) and 0 <= index < len(prepared.external_step_ids)
        return raw, ROUTE_LONGRCA, (prepared.external_step_ids[index] if valid else None)
    result = engine.locate(request, include_diagnostics=True)
    return result, ROUTE_MAIN, result.get("critical_step_id")


def _run_task(task: dict[str, Any], store: Any, run_id: str, steps: list[dict[str, Any]],
              request: dict[str, Any], dry_run: bool, trace_inference: TraceInference | None,
              model_options: dict[str, str]) -> None:
    try:
        from ..longtraj.integration import AttributionEngine
        path = config_path()
        engine_options: dict[str, Any] = {"model": model_options["model"]} if "model" in model_options else {}
        if "base_url" in model_options:
            from ..longtraj.llm import LLM

            engine_options = {"llm": LLM(config=str(path) if path.is_file() else None,
                                         cache_dir=str(_cache_dir()), dry_run=dry_run, **model_options)}
        engine = AttributionEngine(profile=task["profile"], config_path=str(path), cache_dir=str(_cache_dir()),
                                   trace_dir=str(_trace_dir()), dry_run=dry_run, **engine_options)
        started = time.time()
        result, route, step_id = _locate(engine, request)
        index = result.get("critical_step")
        if index is None or not (0 <= int(index) < len(steps)):
            raise ValueError(f"localiser returned no usable step (critical_step={index!r})")
        index = int(index)
        # The external id is what we handed in (our own step number), so it survives any reordering; the positional
        # index is only the fallback.
        by_id = {str(s["step"]): int(s["step"]) for s in steps}
        step_no = by_id[str(step_id)] if step_id is not None and str(step_id) in by_id else int(steps[index]["step"])
        note = _note(step_no)
        # One flag per method: a re-run supersedes this bridge's earlier answer instead of leaving a second flag on
        # the step it used to name.
        for mark in store.step_marks(run_id):
            if mark.get("source") in LEGACY_SOURCES:
                store.delete_step_mark(run_id, int(mark["step"]), mark["source"])
        store.set_step_mark(run_id, step_no, task["source"], note)
        diag = result.get("diagnostics") or {}
        flow_error = None
        if trace_inference is not None and not dry_run:
            try:
                if route == ROUTE_MAIN:
                    trace_inference.save_localization(task, steps, diag.get("flow"), result.get("model") or task["model"])
                else:
                    trace_inference.ensure(run_id, steps, model_options=model_options)
            except Exception as exc:
                logger.warning("Could not prepare Trace Flow for localization %s (%s)", task["id"], type(exc).__name__)
                flow_error = "Trace Flow is unavailable."
        _TASKS.update(task, status="done", step=step_no, index=index, span_id=steps[index].get("span_id"),
                      flow_error=flow_error,
                      step_id=str(step_id) if step_id is not None else None,
                      route=route, error_type=result.get("error_type"),
                      episode=diag.get("episode"), handoffs=diag.get("handoff_steps") or [],
                      usage=result.get("usage") or {}, reason=(result.get("reason") or "")[:MAX_NOTE],
                      duration_s=round(time.time() - started, 1), finished=time.time(),
                      mark={"run_id": run_id, "step": step_no, "source": task["source"], "note": note})
    except Exception as exc:  # surface it to the caller instead of dying on the worker thread
        message = f"{type(exc).__name__}: {exc}"
        if type(exc).__name__ in {"AttributionInputError", "InputError"}:
            found = handoff_steps(steps)
            message = (f"the localiser rejected this trajectory ({len(found)} '{HANDOFF_NAME}' handoff step(s) "
                       f"found) — {exc}")
        _TASKS.update(task, status="failed", error=message[:1000], finished=time.time())


def start(store: Any, run_id: str, steps: list[dict[str, Any]], task_text: str, *,
          source: str | None = None, dry_run: bool = False,
          trace_inference: TraceInference | None = None,
          model_options: dict[str, str] | None = None,
          checkpoint_states: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    model_options = model_options or {}
    ok, reason = available(model_options)
    if not ok:
        raise RuntimeError(reason)
    route = route_for(steps)
    run = store.get_run(run_id) or {}
    workflow = route == ROUTE_MAIN and run.get("origin") == "connected"
    task = _TASKS.start(
        run_id, profile=default_profile(), source=(source or default_source()).strip() or "located",
        model=model_options.get("model") or configured_model(), steps=len(steps),
        route=route, handoffs=handoff_steps(steps), dry_run=dry_run,
        step=None, index=None, error_type=None, episode=None,
        usage={}, reason="", mark=None,
    )
    request = build_request(steps, task_text, run_id, workflow=workflow,
                            workflow_fields=(run.get("capabilities") or {}).get("fork_fields"),
                            checkpoint_states=checkpoint_states)
    threading.Thread(target=_run_task, args=(task, store, run_id, steps, request, dry_run, trace_inference, model_options),
                     name=f"localize-{task['id']}", daemon=True).start()
    return view(task["id"])
