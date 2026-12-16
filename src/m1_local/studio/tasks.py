"""In-memory task registry for the background bridges (localiser, analyzer).

Both bridges run their model calls on a worker thread: the HTTP request registers a task and
returns it, the UI polls ``view``. The registry only lives as long as the process — what must
survive a restart (a completed analysis) is written to the database by the bridge itself.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any

_LOCK = threading.Lock()


class Registry:
    """Tasks of one kind, keyed by id, with one live task per run."""

    def __init__(self, prefix: str, what: str) -> None:
        self.prefix = prefix          # task id prefix: "loc_" / "ana_"
        self.what = what              # used in the "already running" message
        self.tasks: dict[str, dict[str, Any]] = {}

    def start(self, run_id: str, **fields: Any) -> dict[str, Any]:
        with _LOCK:
            for other in self.tasks.values():
                if other["run_id"] == run_id and other["status"] == "running":
                    raise RuntimeError(f"{self.what} is already running for this run ({other['id']})")
            task: dict[str, Any] = {
                "id": self.prefix + uuid.uuid4().hex[:10], "run_id": run_id, "status": "running",
                "started": time.time(), "finished": None, "error": None, **fields,
            }
            self.tasks[task["id"]] = task
            return task

    def update(self, task: dict[str, Any], **fields: Any) -> None:
        with _LOCK:
            task.update(**fields)

    def view(self, task_id: str) -> dict[str, Any]:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError(task_id)
        out = dict(task)
        if out["status"] == "running":
            out["elapsed_s"] = round(time.time() - out["started"], 1)
        return out

    def recent(self, run_id: str) -> list[dict[str, Any]]:
        tasks = sorted(self.tasks.values(), key=lambda t: t["started"], reverse=True)
        return [self.view(t["id"]) for t in tasks if t["run_id"] == run_id]

    def has_running(self, run_id: str) -> bool:
        with _LOCK:
            return any(task["run_id"] == run_id and task["status"] == "running" for task in self.tasks.values())

    def forget_run(self, run_id: str) -> None:
        with _LOCK:
            for task_id in [task_id for task_id, task in self.tasks.items() if task["run_id"] == run_id]:
                del self.tasks[task_id]
