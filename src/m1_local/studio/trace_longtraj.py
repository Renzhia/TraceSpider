"""Run LongTraj's native edge extractor and adapt its output for Studio."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from . import localizer
from .tasks import Registry
from .trace_links import Record, _excerpt, _role as _trace_role, _text

_ROLES = {"agent": "assistant", "tool": "tool"}
_TRUNCATED = re.compile(r"\n… \[truncated, (\d+) more characters\]$")
_WINDOW_SIZE = 20
_WORKERS = 4


def _client_class():
    from ..longtraj.llm import LLM

    return LLM


def _model_settings(config: Path | None, options: dict[str, str]) -> tuple[str, str | None]:
    if "base_url" in options and not options.get("api_key"):
        return options["model"], "Set OPENAI_API_KEY on the shared provider."
    if config is not None and not config.is_file():
        return "", "Connect an analysis model in Settings."
    try:
        from ..longtraj.config import load_config

        _client_class()
        settings = load_config(str(config)) if config is not None else {}
    except ImportError:
        return "", "Bundled LongTraj could not load. Check the TraceSpider installation."
    except (OSError, ValueError):
        return "", "The model inference configuration could not be read."
    return options.get("model") or str(settings.get("model") or ""), None


def _snapshot(steps: list[Record]) -> list[Record]:
    return [{"span_id": step["span_id"], "step": step["step"],
             "agent": step.get("agent") or step.get("kind", ""),
             **{field: _text(step.get(field)) for field in ("input", "output")}, "role": _trace_role(step)} for step in steps]


def _fingerprint(records: list[Record]) -> str:
    # Existing reports fingerprint these fields and remain usable when the trace has not changed.
    fields = ("span_id", "step", "agent", "input", "output")
    saved_fields = [{field: record[field] for field in fields} for record in records]
    return hashlib.sha256(json.dumps(saved_fields, ensure_ascii=False).encode()).hexdigest()


def _role(record: Record) -> str:
    return _ROLES.get(record["role"], "system" if record["agent"] == "system" else "user")


def _body(record: Record) -> str:
    return record["output"] or record["input"]


def _trajectory(run_id: str, records: list[Record]):
    from ..longtraj.schema import Step, Trajectory

    steps = [Step(index=i, role=_role(row), content=_body(row), name=row["agent"])
             for i, row in enumerate(records)]
    task = next((step.content for step in steps if step.role == "user"), "")
    return Trajectory(task_id=run_id, source="studio", subset="", task_description=task[:4000], steps=steps)


def _artifact_flow(artifact: Any, task_id: str, records: list[Record]) -> Record:
    if not isinstance(artifact, dict) or artifact.get("task_id") != task_id:
        raise ValueError("This result belongs to a different trajectory.")
    count = len(records)
    if artifact.get("n_steps") != count:
        raise ValueError("The number of steps in the result does not match this trace.")
    metadata = artifact.get("steps")
    if metadata is not None:
        if not isinstance(metadata, list) or len(metadata) != count:
            raise ValueError("The report step index does not match this trace.")
        for i, (item, record) in enumerate(zip(metadata, records)):
            content = _body(record)
            truncated = _TRUNCATED.search(content)
            length = truncated.start() + int(truncated[1]) if truncated else len(content)
            if (not isinstance(item, dict) or item.get("index") != i or item.get("role") != _role(record)
                    or item.get("name") != record["agent"] or item.get("raw_chars", length) != length):
                raise ValueError(f"The report step at position {i} does not match this trace.")
            if item.get("tier") == "keep":
                text = item.get("text")
                if not isinstance(text, str) or (not text.startswith(content[:truncated.start()]) if truncated
                                                else text != content):
                    raise ValueError(f"The report step text at position {i} does not match this trace.")
    flow = artifact.get("flow")
    return _validate_flow(flow, count)


def _validate_flow(flow: Any, count: int) -> Record:
    if not isinstance(flow, dict) or not isinstance(flow.get("edges"), list):
        raise ValueError("The file does not contain a flow.edges array.")
    for edge in flow["edges"]:
        if (not isinstance(edge, dict) or type(edge.get("src")) is not int or type(edge.get("dst")) is not int
                or not 0 <= edge["src"] < edge["dst"] < count or edge.get("kind") not in ("data", "control")
                or not all(isinstance(edge.get(key, ""), str) for key in ("entity", "rationale"))):
            raise ValueError("The result contains an invalid model edge.")
    return flow


def _links(records: list[Record], edges: list[Record]) -> list[Record]:
    projected: list[Record] = []
    for position, edge in enumerate(edges):
        source, target = records[edge["src"]], records[edge["dst"]]
        entity, rationale = edge.get("entity", ""), edge.get("rationale", "")
        stamp = (position, edge["src"], edge["dst"], edge["kind"])
        relation = "longtraj-" + hashlib.sha256(repr(stamp).encode()).hexdigest()[:16]
        projected.append({
            "id": f"{source['span_id']}:{target['span_id']}:{relation}",
            "from": source["span_id"], "to": target["span_id"], "kind": edge["kind"],
            "relation": relation, "label": entity or ("Data flow" if edge["kind"] == "data" else "Control flow"),
            "reason": rationale, "confidence": "inferred",
            "evidence": [{"step_id": row["span_id"], "field": "output" if row["output"] else "input",
                          "excerpt": _excerpt(_body(row))} for row in (source, target)],
        })
    return projected


class _WindowProgress:
    """Observe native window calls while leaving their prompts and edges intact."""

    def __init__(self, llm: Any, task: Record, tasks: Registry):
        self.llm, self.task, self.tasks = llm, task, tasks
        self.completed = self.failed = 0
        self.lock = threading.Lock()

    def generate_obj(self, prompt: str, **kwargs) -> Record:
        try:
            answer = self.llm.generate_obj(prompt, **kwargs)
        except Exception:
            answer = {}
        valid = isinstance(answer, dict) and isinstance(answer.get("edges"), list)
        with self.lock:
            self.completed += int(valid)
            self.failed += int(not valid)
            self.tasks.update(self.task, completed=self.completed, failed=self.failed)
        return answer if valid else {}


class LongTrajInference:
    """Persist model results with LongTraj's original edges."""

    def __init__(self, directory: Path, *, model_options: Callable[[], dict[str, str]] | None = None):
        self.directory = directory
        self.tasks = Registry("lt_", "Model inference")
        self._model_options = model_options or dict
        self._lock = threading.Lock()
        self._finished = threading.Condition(self._lock)

    def _file(self, run_id: str) -> Path:
        return self.directory / (hashlib.sha256(run_id.encode()).hexdigest() + ".json")

    @contextmanager
    def remove_saved_result(self, run_id: str) -> Iterator[None]:
        """Stage the saved graph and restore it if deleting the trace fails."""
        path = self._file(run_id)
        # Older workspaces may still contain a separate report for the same trace.
        legacy = self.directory.parent / "htir-experiments" / path.name
        with ExitStack() as cleanup:
            for report in (path, legacy):
                if report.is_file():
                    cleanup.enter_context(self._stage_report(report))
            yield

    @staticmethod
    @contextmanager
    def _stage_report(path: Path) -> Iterator[None]:
        with TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as folder:
            staged = path.replace(Path(folder) / path.name)
            try:
                yield
            except BaseException:
                staged.replace(path)
                raise

    def _config_path(self, options: dict[str, str]) -> Path | None:
        override = self.directory / "model-config.json"
        config = localizer.config_path()
        if not options and override.is_file():
            return override
        return None if "base_url" in options and not config.is_file() else config

    def _save(self, result: Record) -> None:
        path = self._file(result["run_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _load(self, run_id: str) -> Record | None:
        try:
            return json.loads(self._file(run_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def read(self, run_id: str, steps: list[Record]) -> Record | None:
        """Read the saved graph for this exact step snapshot without loading a model."""
        result = self._load(run_id)
        if result is None:
            return None
        records = _snapshot(steps)
        if result["fingerprint"] != _fingerprint(records):
            return None
        return self._present_result(result, records)

    def status(self, run_id: str, steps: list[Record], *, summary: bool = False) -> Record:
        options = self._model_options()
        model, unavailable = _model_settings(self._config_path(options), options)
        with self._lock:
            recent = self.tasks.recent(run_id)
            result = self._load(run_id)
        records = _snapshot(steps) if result or recent else []
        revision = _fingerprint(records)
        stale = bool(result and result["fingerprint"] != revision)
        task = recent[0] if recent else None
        if task and task["status"] != "running":
            newer_localization = (result and not stale and result["origin"] == "localization"
                                  and result["saved_at"] >= task["started"])
            if newer_localization or task.get("fingerprint", revision) != revision:
                task = None
        return {"available": unavailable is None, "unavailable_reason": unavailable, "model": model,
                "task": task,
                "result": self._present_result(result, records, summary=summary) if result and not stale else None,
                "stale": stale}

    def start(self, run_id: str, steps: list[Record]) -> Record:
        with self._lock:
            return self._start(run_id, _snapshot(steps), self._model_options())

    def ensure(self, run_id: str, steps: list[Record], *, model_options: dict[str, str]) -> None:
        """Finish preparing the graph before returning a localization result to the UI."""
        records = _snapshot(steps)
        revision = _fingerprint(records)
        with self._finished:
            while True:
                saved = self._load(run_id)
                if saved and saved["fingerprint"] == revision and saved["status"] == "done":
                    return
                active = next((task for task in self.tasks.recent(run_id) if task["status"] == "running"), None)
                task = active or self._start(run_id, records, model_options)
                self._finished.wait_for(lambda: self.tasks.view(task["id"])["status"] != "running")
                if task["fingerprint"] == revision:
                    saved = self._load(run_id)
                    if saved and saved["fingerprint"] == revision and saved["status"] == "done":
                        return
                    raise RuntimeError("Trace Flow could not be completed.")

    def save_localization(self, task: Record, steps: list[Record], flow: Any, model: str) -> None:
        """Publish the graph returned by this localization, including a valid empty graph."""
        records = _snapshot(steps)
        flow = _validate_flow(flow, len(records))
        with self._lock:
            self._save({"run_id": task["run_id"], "task_id": task["id"], "model": model,
                        "status": "done", "origin": "localization", "fingerprint": _fingerprint(records),
                        "flow": flow, "saved_at": time.time(), "total_windows": None, "completed_windows": None,
                        "duration_s": round(time.time() - task["started"], 1)})

    def _start(self, run_id: str, records: list[Record], options: dict[str, str]) -> Record:
        config = self._config_path(options)
        model, unavailable = _model_settings(config, options)
        if unavailable:
            raise ValueError(unavailable)
        if len(records) < 2:
            raise ValueError("At least two steps are required to infer relationships.")
        total = (len(records) + _WINDOW_SIZE - 1) // _WINDOW_SIZE
        task = self.tasks.start(run_id, model=model, fingerprint=_fingerprint(records),
                                total=total, completed=0, failed=0)
        threading.Thread(target=self._run, args=(task, records, config, options), daemon=True).start()
        return self.tasks.view(task["id"])

    @staticmethod
    def _present_result(result: Record, records: list[Record], *, summary: bool = False) -> Record:
        flow = result["flow"]
        report = {key: value for key, value in result.items() if key != "flow"}
        report["edge_count"] = len(flow["edges"])
        if summary:
            return report
        anchors = flow.get("anchors") or []
        return {**report, "links": _links(records, flow["edges"]),
                "anchor_ids": [records[i]["span_id"] for i in anchors
                               if type(i) is int and 0 <= i < len(records)] if isinstance(anchors, list) else []}

    def import_result(self, run_id: str, task_id: str, steps: list[Record], content: str) -> Record:
        records = _snapshot(steps)
        artifact = json.loads(content.lstrip("\ufeff"))
        flow = _artifact_flow(artifact, task_id, records)
        model = str(artifact.get("model") or "Imported model")
        with self._lock:
            task = self.tasks.start(run_id, model=model, fingerprint=_fingerprint(records),
                                    total=0, completed=0, failed=0)
            try:
                self._save(self._report(task, flow, model, "imported", "done"))
            except Exception:
                self.tasks.update(task, status="failed", error="Could not save the model result.", finished=time.time())
                raise
            self.tasks.update(task, status="done", finished=time.time())
        return self.status(run_id, steps)

    @staticmethod
    def _report(task: Record, flow: Record, model: str, origin: str, status: str) -> Record:
        return {"run_id": task["run_id"], "task_id": task["id"],
                "model": model, "status": status, "origin": origin,
                "fingerprint": task["fingerprint"], "flow": flow, "saved_at": time.time(),
                "total_windows": task["total"], "completed_windows": task["completed"],
                "duration_s": round(time.time() - task["started"], 1)}

    def _run(self, task: Record, records: list[Record], config: Path | None, options: dict[str, str]) -> None:
        try:
            from ..longtraj.schema import FlowGraph
            from ..longtraj.tracing import build_forward

            llm = _client_class()(config=str(config) if config is not None else None,
                                  cache_dir=str(self.directory / "cache"), **options)
            progress = _WindowProgress(llm, task, self.tasks)
            graph = build_forward(_trajectory(task["run_id"], records), progress, FlowGraph(),
                                  window=_WINDOW_SIZE, workers=_WORKERS)
            failed = task["total"] - progress.completed
            status = ("partial" if failed else "done") if progress.completed else "failed"
            with self._lock:
                saved = self._load(task["run_id"])
                same_trace = saved and saved["fingerprint"] == task["fingerprint"]
                if saved and saved.get("saved_at", 0) >= task["started"]:
                    self.tasks.update(task, status="superseded", finished=time.time())
                    return
                if progress.completed and not (status == "partial" and same_trace and saved["status"] == "done"):
                    result = self._report(task, graph.to_dict(), llm.model, "generated", status)
                    self._save({**result, "usage": dict(llm.usage)})
                self.tasks.update(task, status=status, failed=failed,
                                  error="Every inference window failed." if status == "failed" else None,
                                  finished=time.time())
        except Exception as exc:
            self.tasks.update(task, status="failed", error=f"Model inference could not finish ({type(exc).__name__}).",
                              finished=time.time())
        finally:
            with self._finished:
                self._finished.notify_all()
