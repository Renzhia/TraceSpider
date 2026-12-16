"""Root-cause localisation over a run's steps (LongTraj attribution bridge).

The run's numbered steps go to LongTraj's ``AttributionEngine``; the step it names is written to
``step_marks`` as ⚑ located, so it renders next to the dataset's own annotation.

Two routes exist inside the tool, chosen by the trajectory's structure: a trajectory with the exact
``DiagnostAgent (-> ActionAgent)`` handoff is an episode-first problem and takes the LongRCA route,
everything else the main pipeline. The routing is asked for explicitly — the installed
``integration.run`` would otherwise answer every LongRCA trajectory with the generic pipeline — and
the route taken is reported back.

LongTraj is optional: without it the Studio still runs and the endpoint says why it cannot. The model
call happens on a worker thread; the request only starts the task.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from .tasks import Registry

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
    """One scalar out of the model config file, so run settings live in config.json rather than in the UI."""
    try:
        import json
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


def available() -> tuple[bool, str]:
    """Is the localisation tool importable, and if not, why not."""
    try:
        from longtraj.integration import AttributionEngine  # noqa: F401
    except Exception as exc:  # ImportError, or a broken install
        return False, f"longtraj is not importable: {type(exc).__name__}: {exc}"
    path = config_path()
    if not path.is_file():
        return False, f"no model config for the localiser at {path} (set LONGTRAJ_CONFIG)"
    return True, ""


def describe() -> dict[str, Any]:
    """What the UI needs: whether it can run and the run settings in force.

    No selectable lists: model and profile come from the config file, so every trajectory is
    analysed under the same settings and two results stay comparable.
    """
    ok, reason = available()
    return {"available": ok, "reason": reason,
            "profile": default_profile(), "model": _config_value("model_name") or _config_value("model"),
            "max_tokens": _config_value("max_tokens"),
            "default_source": default_source(),
            "requires_handoff": HANDOFF_NAME, "route_longrca": ROUTE_LONGRCA, "route_main": ROUTE_MAIN,
            "config": str(config_path()), "config_present": config_path().is_file()}


# --------------------------------------------------------------------------- request building

def _message_text(step: dict[str, Any]) -> str:
    """The message body of a step. Imported dataset steps keep the text in `output` (and nothing in `input`)."""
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
    return ""


def build_request(steps: list[dict[str, Any]], task_description: str, task_id: str) -> dict[str, Any]:
    """A task description plus an ordered message list; step ids are the Studio's own step numbers.

    ``name`` must stay the agent label verbatim: the LongRCA route finds episode boundaries by exact
    name match, so a display name would hide every handoff and demote the run to the generic pipeline.
    """
    history = []
    for step in steps:
        text = _message_text(step)[:MAX_TASK_TEXT]
        history.append({
            "step": str(step["step"]),
            "role": step.get("role") or ("assistant" if step.get("kind") in {"llm", "agent"} else "user"),
            "name": step.get("agent") or "",
            "content": text,
        })
    return {"task_id": task_id, "task_description": task_description[:MAX_TASK_TEXT], "steps": history}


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
    from longtraj.integration import prepare_trajectory
    from longtraj.longrca_specialized import is_longrca_trajectory, locate as locate_episode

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
              request: dict[str, Any], dry_run: bool) -> None:
    try:
        from longtraj.integration import AttributionEngine
        engine = AttributionEngine(profile=task["profile"], config_path=str(config_path()),
                                   cache_dir=str(_cache_dir()), trace_dir=str(_trace_dir()), dry_run=dry_run)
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
        _TASKS.update(task, status="done", step=step_no, index=index,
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
          source: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """The profile and the model are read from the config file, not passed in: one setting per deployment."""
    ok, reason = available()
    if not ok:
        raise RuntimeError(reason)
    task = _TASKS.start(
        run_id, profile=default_profile(), source=(source or default_source()).strip() or "located",
        model=_config_value("model_name") or _config_value("model"), steps=len(steps),
        route=route_for(steps), handoffs=handoff_steps(steps), dry_run=dry_run,
        step=None, index=None, error_type=None, episode=None,
        usage={}, reason="", mark=None,
    )
    request = build_request(steps, task_text, run_id)
    threading.Thread(target=_run_task, args=(task, store, run_id, steps, request, dry_run),
                     name=f"localize-{task['id']}", daemon=True).start()
    return view(task["id"])
