"""Run LongTraj's native edge extractor and adapt its output for Studio."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from . import localizer, trace_inference
from .tasks import Registry
from .trace_links import Record, TraceLink, _evidence, _group_links

_ROLES = {"agent": "assistant", "tool": "tool"}
_TRUNCATED = re.compile(r"\n… \[truncated, (\d+) more characters\]$")
_WORKERS = 4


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
        raise ValueError("This LongTraj result belongs to a different trajectory.")
    count = len(records)
    if artifact.get("n_steps") != count:
        raise ValueError("The number of steps in the LongTraj result does not match this trace.")
    metadata = artifact.get("steps")
    if metadata is not None:
        if not isinstance(metadata, list) or len(metadata) != count:
            raise ValueError("The LongTraj step index does not match this trace.")
        for i, (item, record) in enumerate(zip(metadata, records)):
            content = _body(record)
            truncated = _TRUNCATED.search(content)
            length = truncated.start() + int(truncated[1]) if truncated else len(content)
            if (not isinstance(item, dict) or item.get("index") != i or item.get("role") != _role(record)
                    or item.get("name") != record["agent"] or item.get("raw_chars", length) != length):
                raise ValueError(f"The LongTraj step at position {i} does not match this trace.")
            if item.get("tier") == "keep":
                text = item.get("text")
                if not isinstance(text, str) or (not text.startswith(content[:truncated.start()]) if truncated
                                                else text != content):
                    raise ValueError(f"The LongTraj step text at position {i} does not match this trace.")
    flow = artifact.get("flow")
    if not isinstance(flow, dict) or not isinstance(flow.get("edges"), list):
        raise ValueError("The file does not contain a LongTraj flow.edges array.")
    for edge in flow["edges"]:
        if (not isinstance(edge, dict) or type(edge.get("src")) is not int or type(edge.get("dst")) is not int
                or not 0 <= edge["src"] < edge["dst"] < count or edge.get("kind") not in ("data", "control")
                or not all(isinstance(edge.get(key, ""), str) for key in ("entity", "rationale"))):
            raise ValueError("The result contains an invalid LongTraj edge.")
    return flow


def _links(records: list[Record], edges: list[Record]) -> list[TraceLink]:
    projected: list[TraceLink] = []
    for position, edge in enumerate(edges):
        source, target = records[edge["src"]], records[edge["dst"]]
        entity, rationale = edge.get("entity", ""), edge.get("rationale", "")
        stamp = (position, edge["src"], edge["dst"], edge["kind"])
        relation = "longtraj-" + hashlib.sha256(repr(stamp).encode()).hexdigest()[:16]
        projected.append({
            "id": f"{source['span_id']}:{target['span_id']}:{relation}",
            "from": source["span_id"], "to": target["span_id"], "kind": edge["kind"],
            "relation": relation, "label": entity or ("Data reuse" if edge["kind"] == "data" else "Control flow"),
            "reason": rationale, "confidence": "inferred",
            "evidence": [_evidence(row, "output" if row["output"] else "input", _body(row))
                         for row in (source, target)],
        })
    return _group_links(projected)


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


class LongTrajInference(trace_inference.TraceInference):
    """An independent result store; LongTraj alone supplies edge types and parents."""

    def __init__(self, directory: Path):
        super().__init__(directory)
        self.tasks = Registry("lt_", "LongTraj inference")

    def _present_result(self, result: Record, records: list[Record], steps: list[Record],
                        spans: list[Record] | None) -> Record:
        flow = result["flow"]
        anchors = flow.get("anchors") or []
        return {**{key: value for key, value in result.items() if key != "flow"},
                "links": _links(records, flow["edges"]), "edge_count": len(flow["edges"]),
                "anchor_ids": [records[i]["span_id"] for i in anchors
                               if type(i) is int and 0 <= i < len(records)] if isinstance(anchors, list) else []}

    def import_result(self, run_id: str, task_id: str, steps: list[Record], content: str) -> Record:
        records = trace_inference._snapshot(steps)
        artifact = json.loads(content.lstrip("\ufeff"))
        flow = _artifact_flow(artifact, task_id, records)
        model = str(artifact.get("model") or "LongTraj")
        task = self.tasks.start(run_id, model=model, total=0, completed=0, failed=0)
        result = self._report(task, records, flow, model, "imported", "done")
        try:
            self._save(result)
        except Exception:
            self.tasks.update(task, status="failed", error="Could not save the LongTraj result.", finished=time.time())
            raise
        self.tasks.update(task, status="done", finished=time.time())
        return self.status(run_id, steps)

    @staticmethod
    def _report(task: Record, records: list[Record], flow: Record, model: str, origin: str, status: str) -> Record:
        return {"run_id": task["run_id"], "task_id": task["id"],
                "model": model, "status": status, "origin": origin,
                "fingerprint": trace_inference._fingerprint(records), "flow": flow,
                "total_windows": task["total"], "completed_windows": task["completed"],
                "duration_s": round(time.time() - task["started"], 1)}

    def _run(self, task: Record, records: list[Record]) -> None:
        try:
            from ..longtraj.schema import FlowGraph
            from ..longtraj.tracing import build_forward

            llm = trace_inference._client_class()(config=str(localizer.config_path()), cache_dir=str(self.directory / "cache"))
            progress = _WindowProgress(llm, task, self.tasks)
            graph = build_forward(_trajectory(task["run_id"], records), progress, FlowGraph(),
                                  window=trace_inference.WINDOW_SIZE, workers=_WORKERS)
            failed = task["total"] - progress.completed
            status = ("partial" if failed else "done") if progress.completed else "failed"
            if progress.completed:
                result = self._report(task, records, graph.to_dict(), llm.model, "generated", status)
                self._save({**result, "usage": dict(llm.usage)})
            self.tasks.update(task, status=status, failed=failed,
                              error="Every LongTraj window failed." if status == "failed" else None, finished=time.time())
        except Exception as exc:
            self.tasks.update(task, status="failed", error=f"LongTraj could not finish ({type(exc).__name__}).",
                              finished=time.time())
