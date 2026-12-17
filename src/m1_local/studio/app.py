"""TraceSpider HTTP API + static frontend."""
from __future__ import annotations

import json

import os
import secrets
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ..build_info import capture_build_info
from . import analyzer
from . import checkpoint_fork
from . import fixer
from . import localizer, model_settings
from . import trace_links
from .trace_inference import TraceInference
from .trace_longtraj import LongTrajInference
from .connected import ConnectedService, connector_error_status
from .connectors import CONNECTOR_KINDS, PROTOCOL_VERSION, ConnectorConflict, ConnectorError, ConnectorNotFound
from ..features import AGENTS_HINT, agents_available
from .integrations import INTEGRATIONS, Launcher
from .otlp import OTLPError, decode_request, ingest, ingest_file
from .runtime_support import TOOLS, ProviderConfig
from .schema import WorkflowDefinition
from .seeds import seed
from .steps import build_steps, label_steps, span_roles
from .converters import trajectory_run_id
from .store import StudioStore

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "web" / "studio"
NODE_KINDS = {"start", "agent", "tool", "condition", "output", "gate", "node"}


class WorkflowBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    definition: dict[str, Any]


class RunBody(BaseModel):
    inputs: dict[str, str] = Field(default_factory=dict)
    provider_override: Literal["openai", "deterministic"] | None = None
    breakpoints: list[str] = Field(default_factory=list)


class ForkBody(BaseModel):
    checkpoint_id: str = Field(min_length=1, max_length=200)
    changes: dict[str, Any] = Field(default_factory=dict)


class ReplayBody(BaseModel):
    checkpoint_id: str = Field(min_length=1, max_length=200)


class LocalizationSettings(BaseModel):
    use_shared_provider: bool = False
    model: str = Field(default="", max_length=120)


class ProviderSettings(BaseModel):
    base_url: str = Field(default="", max_length=300)
    default_model: str = Field(default="", max_length=120)
    localization: LocalizationSettings | None = None


class LaunchBody(BaseModel):
    params: dict[str, str] = Field(default_factory=dict)


class ConnectorBody(BaseModel):
    kind: Literal["m1_legacy", "studio_executor"] = "m1_legacy"
    name: str = Field(default="", max_length=120)
    mode: Literal["attach", "launch"]
    base_url: str | None = Field(default=None, max_length=200)
    port: int | None = None
    model: Literal["rule_based", "openai"] = "rule_based"
    provider_mode: Literal["openai", "deterministic", "unknown"] = "unknown"
    token: str | None = Field(default=None, max_length=200)


class ConnectedRunBody(BaseModel):
    inputs: dict[str, str] = Field(default_factory=dict)


def tree_order(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Depth-first order: each span before its children, siblings by start time.

    Spans are stored in arrival order. OTLP exporters send a span when it ends, so children of an external trace
    arrive before their parent; listing them in arrival order put leaves above the agent that called them."""
    ids = {s["id"] for s in spans}
    children: dict[str | None, list[dict[str, Any]]] = {}
    for position, span in enumerate(spans):
        parent = span.get("parent_span_id") if span.get("parent_span_id") in ids else None
        children.setdefault(parent, []).append({**span, "_pos": position})
    ordered: list[dict[str, Any]] = []
    stack = sorted(children.get(None, []), key=lambda s: (s.get("start_time") or "", s["_pos"]), reverse=True)
    while stack:
        span = stack.pop()
        ordered.append({k: v for k, v in span.items() if k != "_pos"})
        stack += sorted(children.get(span["id"], []), key=lambda s: (s.get("start_time") or "", s["_pos"]), reverse=True)
    return ordered


class TraceFileBody(BaseModel):
    filename: str = Field(default="", max_length=300)
    content: str
    encoding: str = Field(default="text", pattern="^(text|base64)$")  # base64 for binary files (Parquet)


class StepMarkBody(BaseModel):
    step: int
    source: str = Field(default="localization", min_length=1, max_length=60)
    note: str = Field(default="", max_length=2000)


class MarksImportBody(BaseModel):
    # [{"question_ID" | "run_id": ..., "step": 25, "source"?: "localization", "note"?: "..."}]
    items: list[dict[str, Any]]
    source: str = Field(default="localization", min_length=1, max_length=60)
    dataset: str = Field(default="longrca", max_length=60)


class LocalizeBody(BaseModel):
    """Options for running the localisation tool over one run's steps.

    The model and the pipeline profile are run settings, not per-request choices: they live in the config file.
    """
    source: str = Field(default="", max_length=60)    # empty -> the localiser's default mark source
    dry_run: bool = False                             # pipeline-only test, no model calls


class AnalyzeBody(BaseModel):
    """Options for running the root-cause analysis over one run's steps.

    Same run-settings policy as the localiser: the model comes from the config file, the request
    only picks what to explain. ``anchor`` explains the step the localisation named; ``step`` names
    that step explicitly (API/scripting only — the UI has no button for it); ``anchor=False`` with
    no step is a free analysis with no prior.
    """
    source: str = Field(default="", max_length=60)
    dry_run: bool = False
    anchor: bool = True
    step: int | None = Field(default=None, ge=1)


class FixBody(BaseModel):
    """Options for writing one repair proposal.

    The proposal follows the stored analysis, so there is no source to choose and no step to pick:
    ``step`` exists only so a script can name the analysis record it means, and a mismatch is an
    error rather than a quiet re-location.
    """
    dry_run: bool = False
    step: int | None = Field(default=None, ge=1)
    analysis_task_id: str = Field(default="", max_length=60)


class HarnessBody(BaseModel):
    """The code directory a proposal for this run may edit.

    ``root`` is the checkout; an empty string clears the binding (back to direction only). Nothing is
    inferred from the trace: an imported or connected run has no local agent process, so the person
    who knows where the code lives is the one who types it.
    """
    root: str = Field(default="", max_length=500)
    mode: str = Field(default="swe", max_length=20)
    note: str = Field(default="", max_length=300)


class ImportBody(BaseModel):
    remote_run_id: str = Field(min_length=1, max_length=200)


def node_catalog() -> list[dict[str, Any]]:
    return [
        {"type": "start", "label": "Start", "description": "Workflow inputs.", "fields": ["inputs"]},
        {"type": "agent", "label": "Agent", "description": "LLM agent with optional tool loop.",
         "fields": ["role", "system_prompt", "prompt", "provider", "model", "temperature", "max_tokens", "tools",
                    "max_tool_rounds", "mock_response", "mock_tool_calls"]},
        {"type": "tool", "label": "Tool", "description": "Run a built-in tool with templated arguments.", "fields": ["tool", "arguments"]},
        {"type": "condition", "label": "Condition", "description": "Route on a comparison (true/false edges).",
         "fields": ["left", "op", "right", "max_true_visits"]},
        {"type": "output", "label": "Output", "description": "Final templated result.", "fields": ["template"]},
    ]


def create_app(data_dir: Path | None = None, *, port: int = 8100, seed_demo: bool = True) -> FastAPI:
    data_dir = data_dir or Path(os.environ.get("STUDIO_DATA_DIR") or ROOT / "data" / "studio")
    store = StudioStore(data_dir / "studio.sqlite")
    engine = None
    if agents_available():
        from .engine import StudioEngine
        engine = StudioEngine(store, data_dir / "checkpoints.sqlite")

    def require_engine():
        if engine is None:
            raise HTTPException(503, AGENTS_HINT)
        return engine

    launcher = Launcher(store, f"http://127.0.0.1:{port}/v1/traces")
    connected = ConnectedService(store, studio_port=port, data_root=data_dir / "connected")

    def localization_options() -> dict[str, str]:
        saved = store.get_settings().get("provider") or {}
        choice = saved.get("localization") or {}
        if choice.get("use_shared_provider"):
            provider = ProviderConfig.from_env(saved)
            return {"model": provider.default_model, "base_url": provider.base_url, "api_key": provider.api_key or ""}
        return {"model": choice["model"]} if choice.get("model") else {}

    trace_inference = TraceInference(data_dir / "htir-experiments")
    longtraj_inference = LongTrajInference(data_dir / "htir-longtraj", model_options=localization_options)
    token = secrets.token_urlsafe(32)
    build = capture_build_info("studio")
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.recovered = await engine.startup() if engine else []
        if seed_demo and engine:
            seed(store)
        await connected.startup()
        yield
        await connected.shutdown()
        if engine:
            await engine.shutdown()
        store.close()

    app = FastAPI(title="TraceSpider | 源生-溯因", lifespan=lifespan)
    app.state.store, app.state.engine, app.state.launcher, app.state.connected = store, engine, launcher, connected

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        if request.headers.get("host") not in hosts:
            return JSONResponse({"detail": "Invalid Host"}, status_code=400)
        origin = request.headers.get("origin")
        if origin and origin not in {"http://" + h for h in hosts}:
            return JSONResponse({"detail": "Invalid Origin"}, status_code=403)
        path = request.url.path
        if path == "/v1/traces":
            client = request.client.host if request.client else ""
            if client not in {"127.0.0.1", "::1", "testclient"}:
                return JSONResponse({"detail": "OTLP ingest accepts loopback clients only"}, status_code=403)
        elif request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.headers.get("x-studio-csrf") != token:
            return JSONResponse({"detail": "CSRF token missing or invalid"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers.setdefault("Content-Security-Policy",
                                    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        return response

    def bad(exc: Exception, status: int = 422) -> HTTPException:
        return HTTPException(status, str(exc))

    # ------------------------------------------------------------------ meta
    @app.get("/api/meta")
    async def meta() -> dict[str, Any]:
        settings = store.get_settings().get("provider") or {}
        cfg = ProviderConfig.from_env(settings)
        choice = settings.get("localization") or {}
        return {"local_execution": engine is not None, "csrf_token": token, "build": build, "recovered_runs": getattr(app.state, "recovered", []),
                "provider": {"openai_key_configured": bool(cfg.api_key), "base_url": cfg.base_url, "default_model": cfg.default_model},
                "localization": {"use_shared_provider": choice.get("use_shared_provider", False),
                                 "model": choice.get("model", ""), "configured_model": localizer.configured_model()},
                "otlp_endpoint": f"http://127.0.0.1:{port}/v1/traces"}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "build": build}

    @app.get("/api/catalog")
    async def catalog() -> dict[str, Any]:
        return {"nodes": node_catalog(), "tools": [{"name": k, "description": v["description"], "parameters": v["parameters"]} for k, v in TOOLS.items()],
                "condition_ops": ["equals", "not_equals", "contains", "not_contains", "greater_than", "less_than", "is_true"]}

    @app.get("/api/settings/analysis")
    async def analysis_settings() -> JSONResponse:
        with model_settings.safe_errors():
            return JSONResponse(model_settings.describe(), headers={"Cache-Control": "no-store"})

    @app.put("/api/settings/analysis")
    async def save_analysis_settings(request: Request) -> dict[str, Any]:
        # Framework validation errors can echo request input, including credentials.
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(422, "Invalid model settings.") from None
        if not isinstance(payload, dict) or not all(isinstance(v, str) for v in payload.values()):
            raise HTTPException(422, "Invalid model settings.")
        with model_settings.safe_errors():
            return model_settings.save(payload)

    @app.post("/api/settings/analysis/test")
    async def test_analysis_settings() -> dict[str, bool]:
        with model_settings.safe_errors():
            await model_settings.test_connection()
        return {"ok": True}

    @app.put("/api/settings/provider")
    async def set_provider(body: ProviderSettings) -> dict[str, Any]:
        base_url = body.base_url.strip()
        if base_url and not base_url.startswith(("http://", "https://")):
            raise HTTPException(422, "base_url must start with http:// or https://")
        saved = store.get_settings().get("provider") or {}
        provider = {**saved, "base_url": base_url, "default_model": body.default_model.strip()}
        if body.localization is not None:
            provider["localization"] = {"use_shared_provider": body.localization.use_shared_provider,
                                        "model": body.localization.model.strip()}
        store.set_setting("provider", provider)
        return await meta()

    # ------------------------------------------------------------- workflows
    @app.get("/api/workflows")
    async def workflows() -> list[dict[str, Any]]:
        return store.list_workflows()

    @app.post("/api/workflows/validate")
    async def validate(body: dict[str, Any]) -> dict[str, Any]:
        try:
            WorkflowDefinition.model_validate(body)
        except ValidationError as exc:
            return {"valid": False, "errors": [e["msg"] for e in exc.errors()]}
        return {"valid": True, "errors": []}

    def _validated(body: WorkflowBody) -> dict[str, Any]:
        try:
            return WorkflowDefinition.model_validate(body.definition).model_dump()
        except ValidationError as exc:
            raise HTTPException(422, {"message": "invalid workflow", "errors": [e["msg"] for e in exc.errors()]}) from exc

    @app.post("/api/workflows", status_code=201)
    async def create_workflow(body: WorkflowBody) -> dict[str, Any]:
        return store.save_workflow(None, body.name, body.description, _validated(body))

    @app.get("/api/workflows/{workflow_id}")
    async def get_workflow(workflow_id: str) -> dict[str, Any]:
        wf = store.get_workflow(workflow_id)
        if wf is None:
            raise HTTPException(404, "workflow not found")
        return wf

    @app.put("/api/workflows/{workflow_id}")
    async def update_workflow(workflow_id: str, body: WorkflowBody) -> dict[str, Any]:
        if store.get_workflow(workflow_id) is None:
            raise HTTPException(404, "workflow not found")
        return store.save_workflow(workflow_id, body.name, body.description, _validated(body))

    @app.delete("/api/workflows/{workflow_id}")
    async def delete_workflow(workflow_id: str) -> dict[str, Any]:
        if not store.delete_workflow(workflow_id):
            raise HTTPException(404, "workflow not found")
        return {"deleted": workflow_id, "note": "historical runs keep their own definition snapshot"}

    @app.post("/api/workflows/{workflow_id}/runs", status_code=202)
    async def run_workflow(workflow_id: str, body: RunBody) -> dict[str, Any]:
        wf = store.get_workflow(workflow_id)
        if wf is None:
            raise HTTPException(404, "workflow not found")
        node_ids = {n["id"] for n in wf["definition"]["nodes"]}
        unknown = [b for b in body.breakpoints if b not in node_ids]
        if unknown:
            raise HTTPException(422, f"unknown breakpoint nodes: {unknown}")
        try:
            return await require_engine().start_run(wf, body.inputs, breakpoints=body.breakpoints, provider_override=body.provider_override)
        except (ValidationError, ValueError) as exc:
            raise bad(exc) from exc

    # ------------------------------------------------------------------ runs
    @app.get("/api/runs")
    async def runs(workflow_id: str | None = None, origin: Literal["studio", "external", "connected"] | None = None,
                   limit: int = Query(200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return store.list_runs(workflow_id=workflow_id, origin=origin, limit=limit)

    def _run(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        return run

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        run = _run(run_id)
        if run["origin"] == "connected" and not connected.is_polling(run_id):
            try:  # cheap re-sync so a run viewed after a restart reflects the executor's current state
                run = await connected.sync(run_id)
            except (ConnectorError, ConnectorNotFound) as exc:
                run = {**run, "connector_unavailable": str(exc)}
        if run["origin"] == "external":
            run["synthetic_timing"] = store.has_synthetic_timing(run_id)
        parent = store.get_run(run["parent_run_id"]) if run.get("parent_run_id") else None
        return {**run, "active": (engine is not None and engine.is_active(run_id)) or connected.is_polling(run_id), "children": store.children(run_id),
                "parent": {"id": parent["id"], "status": parent["status"]} if parent else None}

    @app.get("/api/runs/{run_id}/spans")
    async def spans(run_id: str) -> list[dict[str, Any]]:
        _run(run_id)
        return tree_order(store.spans(run_id))

    def _steps_with_marks(run_id: str) -> list[dict[str, Any]]:
        spans = tree_order(store.spans(run_id))
        steps = build_steps(spans)
        labels = label_steps(spans)
        marks: dict[int, list[dict[str, Any]]] = {}
        for m in store.step_marks(run_id):
            marks.setdefault(m["step"], []).append(m)
        for st in steps:
            st["labels"] = labels.get(st["step"], [])
            st["marks"] = marks.get(st["step"], [])
        return steps

    @app.get("/api/runs/{run_id}/steps")
    async def steps(run_id: str) -> list[dict[str, Any]]:
        """The run as numbered message-level steps (see studio/steps.py), with dataset labels and marks."""
        _run(run_id)
        return _steps_with_marks(run_id)

    @app.get("/api/runs/{run_id}/marks")
    async def list_marks(run_id: str) -> list[dict[str, Any]]:
        _run(run_id)
        return store.step_marks(run_id)

    @app.put("/api/runs/{run_id}/marks")
    async def put_mark(run_id: str, body: StepMarkBody) -> dict[str, Any]:
        """Mark a step, e.g. the failure step a localisation method chose (`source`), with an optional note."""
        _run(run_id)
        if body.step not in {st["step"] for st in build_steps(tree_order(store.spans(run_id)))}:
            raise HTTPException(400, f"step {body.step} is not a step of this run")
        return store.set_step_mark(run_id, body.step, body.source, body.note)

    @app.delete("/api/runs/{run_id}/marks")
    async def delete_mark(run_id: str, step: int, source: str = "localization") -> dict[str, Any]:
        _run(run_id)
        if not store.delete_step_mark(run_id, step, source):
            raise HTTPException(404, "no such mark")
        return {"deleted": True}

    @app.get("/api/runs/{run_id}/verdict")
    async def run_verdict(run_id: str) -> dict[str, Any]:
        """This run's conclusion in one payload: which step, which component, and why.

        Deliberately read-only and separate from the run page: the platform that sent the trace
        shows a one-line verdict and expands it on demand, so it needs the conclusion without
        parsing a full analysis record — and without depending on how the page is laid out.

        Seven keys, and each one is either a fact or prose the reader can check:

        * ``step`` — null means nothing was located yet; a number with empty prose means located but
          not analysed. That encodes ``located``/``analyzed`` without asking the caller to trust two
          booleans that can drift out of sync with it.
        * ``step_failure`` / ``root_cause`` — the headline and the explanation. The names are frozen
          for the platform that consumes this endpoint and predate the merge of the two blocks; what
          they carry now is one sentence and one paragraph, in that order.
        * ``chain`` — the evidence steps the analysis walked.
        * ``component`` — which part of the harness to look at.

        What is NOT here, and will not be added back: ``confidence`` and ``severity``. Both were the
        model's own word with no checkable criterion. The location stage's self-reported score was
        measured not to carry signal — on 188 stored predictions it clustered at 0.85/0.90/0.95 and
        the most confident group was right 50% of the time against 42% for the least confident — and
        a severity judgement whose confidence is uninformative is not separable from "I guessed".
        ``defect_class`` and ``mode`` stay in the analysis record for the repair planner, but they are
        internal vocabulary, not something to put in front of a reader.
        """
        _run(run_id)
        analyses = store.analyses(run_id)
        located = next((mark for mark in store.step_marks(run_id) if mark.get("source") == "located"), None)
        latest = (analyses[-1] if analyses else {}) or {}
        stored = latest.get("result") or {}
        result = analyzer.derived(stored)
        # Keyed on the stored record, not on ``result``: ``derived`` always returns a non-empty dict,
        # so testing it would make a never-analysed run lose its located step.
        step = result.get("responsible_step") if stored else (located or {}).get("step")
        return {
            "run": run_id,
            "step": step,
            "component": result.get("affected_component"),
            "step_failure": result.get("headline") or "",
            "root_cause": result.get("explanation") or "",
            "chain": [{"step": item.get("step"), "what": item.get("what")} for item in (result.get("evidence") or [])[:4]],
            "url": f"/#/runs/{run_id}",
        }

    # ------------------------------------------------------ localisation tool (LongRCA bridge)
    @app.get("/api/localize/info")
    async def localize_info() -> dict[str, Any]:
        """Whether the localisation tool can run here, plus its default profile / mark source."""
        return localizer.describe(localization_options())

    @app.post("/api/runs/{run_id}/localize")
    async def localize_run(run_id: str, body: LocalizeBody) -> dict[str, Any]:
        """Start the localisation tool on this run's steps. Returns a task; poll /api/localize/{task_id}.

        The tool reads the same steps the Steps tab shows, so the step it names is a step number of this run.
        """
        run = _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        if not steps:
            raise HTTPException(400, "this run has no steps to localise")
        checkpoints = {}
        caps = run.get("capabilities") or {}
        if (run["origin"] == "connected" and caps.get("checkpoint") and caps.get("fork_fields")
                and localizer.route_for(steps) == localizer.ROUTE_MAIN and not body.dry_run):
            try:
                checkpoints = {item["checkpoint_id"]: item["state"] for item in await connected.checkpoints(run_id)}
            except (ConnectorError, ConnectorNotFound):
                pass  # The mirrored trace still provides enough input to run localization offline.
        try:
            return localizer.start(store, run_id, steps, localizer.task_description(store, run_id),
                                   source=body.source or None, dry_run=body.dry_run, trace_inference=longtraj_inference,
                                   model_options=localization_options(), checkpoint_states=checkpoints)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/localize/{task_id}")
    async def localize_task(task_id: str) -> dict[str, Any]:
        try:
            return localizer.view(task_id)
        except KeyError:
            raise HTTPException(404, "no such localisation task") from None

    @app.get("/api/runs/{run_id}/localize")
    async def localize_recent(run_id: str) -> list[dict[str, Any]]:
        _run(run_id)
        return localizer.recent(run_id)

    # ------------------------------------------------- root-cause analysis (HarnessFix bridge)
    @app.get("/api/analyze/info")
    async def analyze_info() -> dict[str, Any]:
        """Whether the HarnessFix analysis bridge can run here, plus its model / mark source."""
        return analyzer.describe()

    @app.post("/api/runs/{run_id}/analyze")
    async def analyze_run(run_id: str, body: AnalyzeBody) -> dict[str, Any]:
        """Start the root-cause analysis on this run's steps. Returns a task; poll /api/analyze/{task_id}.

        Chained after the localisation: the located/critical mark decides *which* step, and this
        explains why that step is the root cause. Both marks stay on the run. Without a mark (or
        with ``anchor=false``) it analyses the run freely and names its own step.
        """
        run = _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        if not steps:
            raise HTTPException(400, "this run has no steps to analyze")
        try:
            return analyzer.start(store, run_id, steps, analyzer.task_description(store, run_id),
                                  run_status=run.get("status") or "failed",
                                  source=body.source or None, dry_run=body.dry_run,
                                  anchor=body.anchor, step=body.step)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/analyze/{task_id}")
    async def analyze_task(task_id: str) -> dict[str, Any]:
        try:
            task = analyzer.view(task_id)
        except KeyError:
            raise HTTPException(404, "no such analysis task") from None
        # The page polls this while the task runs and reads ``task.analysis`` when it is done.
        if task.get("analysis"):
            task["analysis"] = analyzer.derived(task["analysis"])
        return task

    @app.get("/api/runs/{run_id}/analyze")
    async def analyze_recent(run_id: str) -> dict[str, Any]:
        """In-flight + finished tasks of this session, plus the stored analysis records (which
        survive restarts) — the panel rehydrates from the newest record on page load."""
        _run(run_id)
        # Rows written before the merge have two blocks; ``derived`` folds them into the shape the
        # page reads now, so an old run does not render as an empty card.
        records = [{**record, "result": analyzer.derived(record.get("result") or {})}
                   for record in store.analyses(run_id)]
        return {"tasks": analyzer.recent(run_id), "records": records}

    # ------------------------------------------------------ repair proposal (HarnessFix bridge)
    @app.get("/api/fix/info")
    async def fix_info() -> dict[str, Any]:
        """Whether the operator table (always) and a model (for the proposal) are available here."""
        return fixer.describe()

    @app.get("/api/runs/{run_id}/harness")
    async def harness_state(run_id: str) -> dict[str, Any]:
        """Whether a code directory is bound to this run, and why not when it is not."""
        return fixer.resolve(store, _run(run_id))

    @app.put("/api/runs/{run_id}/harness")
    async def bind_harness(run_id: str, body: HarnessBody) -> dict[str, Any]:
        """Record (or clear) the directory a proposal may read and name files from."""
        _run(run_id)
        if not body.root.strip():
            store.clear_harness(run_id)
        else:
            root = Path(body.root.strip()).expanduser()
            if not root.is_dir():
                raise HTTPException(400, f"not a directory: {root}")
            store.set_harness(run_id, body.mode, str(root.resolve()), body.note)
        return fixer.resolve(store, _run(run_id))

    @app.get("/api/runs/{run_id}/fix")
    async def fix_recent(run_id: str, step: int | None = Query(default=None),
                         analysis_task_id: str | None = Query(default=None, max_length=60)) -> dict[str, Any]:
        """Read the repair direction and stored proposals for an analysis."""
        run = _run(run_id)
        harness = fixer.resolve(store, run)
        records = store.analyses(run_id)
        record = records[-1] if records else None
        proposals = store.fixes(run_id)
        if analysis_task_id is not None:
            record = next((item for item in records if item["task_id"] == analysis_task_id), None)
            if record is None:
                raise HTTPException(404, "Root cause analysis not found for this run.")
            proposals = [item for item in proposals if item["result"].get("analysis_task_id") == analysis_task_id]
        elif step is not None:
            record = next((item for item in reversed(records)
                           if item["result"].get("responsible_step") == step), record)
        analysis = record["result"] if record else None
        card = None
        reason = ""
        if analysis is not None:
            try:
                card = fixer.operator_card(analysis, harness=harness)
            except RuntimeError as exc:     # HarnessFix missing: the panel still shows the proposals
                reason = str(exc)
        return {"tasks": fixer.recent(run_id), "records": proposals, "operator": card,
                "operator_reason": reason, "harness": harness,
                "repair_direction": fixer.repair_direction(analysis) if analysis else "",
                "analysis_task_id": record["task_id"] if record else None,
                "analysis_step": (analysis or {}).get("responsible_step")}

    @app.post("/api/runs/{run_id}/fix")
    async def fix_run(run_id: str, body: FixBody) -> dict[str, Any]:
        """Write one repair proposal for the analysed step. Returns a task; poll /api/fix/{task_id}."""
        run = _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        if not steps:
            raise HTTPException(400, "this run has no steps to repair")
        harness = fixer.resolve(store, run)
        if not harness["bound"]:
            # Not a bug to work around: without a directory there is no file to name, nothing to read
            # for symbols and nothing to verify against, so the card's direction is the whole answer.
            raise HTTPException(409, f"{harness['because']} — only the direction is available")
        try:
            return fixer.start(store, run_id, steps, analyzer.task_description(store, run_id),
                               run_status=run.get("status") or "failed",
                               analysis_task_id=body.analysis_task_id, step=body.step,
                               dry_run=body.dry_run, harness=harness)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/fix/{task_id}")
    async def fix_task(task_id: str) -> dict[str, Any]:
        try:
            return fixer.view(task_id)
        except KeyError:
            raise HTTPException(404, "no such fix task") from None

    # ----------------------------------------------------------------- Trace Flow
    @app.get("/api/runs/{run_id}/htir")
    async def run_htir(run_id: str) -> JSONResponse:
        """Evidence-linked execution steps from the run's recorded spans."""
        run = _run(run_id)
        spans = tree_order(store.spans(run_id))
        steps = build_steps(spans)
        if not steps:
            raise HTTPException(400, "this run has no steps to project")
        analyses = store.analyses(run_id)
        latest = (analyses[-1] if analyses else {}) or {}
        data = trace_links.project_trace_links(
            steps, spans, marks=store.step_marks(run_id),
            analysis=analyzer.derived(latest.get("result") or {}),
            workflow=run.get("definition") if run["origin"] == "studio" else None,
        )
        trace_name = run["workflow_name"] or run["integration"] or run_id
        return JSONResponse(content={**data, "trace_name": trace_name}, headers={"Cache-Control": "no-store"})

    @app.get("/api/runs/{run_id}/trace-flow")
    async def run_trace_flow(run_id: str) -> JSONResponse:
        """Read the saved relationships and their original execution steps."""
        run = _run(run_id)
        spans = tree_order(store.spans(run_id))
        steps = build_steps(spans)
        if not steps:
            raise HTTPException(400, "this run has no steps to project")
        result = longtraj_inference.read(run_id, steps)
        analyses = store.analyses(run_id)
        latest = (analyses[-1] if analyses else {}) or {}
        data = {
            "trace_name": run["workflow_name"] or run["integration"] or run_id,
            "steps": trace_links.trace_steps(steps, spans),
            "links": result["links"] if result else [],
            "anchor_ids": result["anchor_ids"] if result else [],
            "has_flow": result is not None,
            "focus": trace_links.trace_focus(steps, store.step_marks(run_id), analyzer.derived(latest.get("result") or {})),
        }
        return JSONResponse(content=data, headers={"Cache-Control": "no-store"})

    @app.get("/api/runs/{run_id}/htir/inference")
    async def htir_inference_status(run_id: str) -> JSONResponse:
        _run(run_id)
        spans = tree_order(store.spans(run_id))
        return JSONResponse(content=trace_inference.status(run_id, build_steps(spans), spans),
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/runs/{run_id}/htir/inference", status_code=202)
    async def start_htir_inference(run_id: str) -> dict[str, Any]:
        _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        try:
            return trace_inference.start(run_id, steps)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc


    @app.get("/api/runs/{run_id}/htir/longtraj")
    async def htir_longtraj_status(run_id: str, summary: bool = False) -> JSONResponse:
        _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        return JSONResponse(content=longtraj_inference.status(run_id, steps, summary=summary), headers={"Cache-Control": "no-store"})

    @app.post("/api/runs/{run_id}/htir/longtraj", status_code=202)
    async def start_htir_longtraj(run_id: str) -> dict[str, Any]:
        _run(run_id)
        steps = build_steps(tree_order(store.spans(run_id)))
        try:
            return longtraj_inference.start(run_id, steps)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/runs/{run_id}/htir/inference/import", include_in_schema=False)
    @app.post("/api/runs/{run_id}/htir/longtraj/import")
    async def import_htir_longtraj(run_id: str, body: TraceFileBody) -> dict[str, Any]:
        _run(run_id)
        spans = tree_order(store.spans(run_id))
        task_id = next((tag for span in spans if (tag := (span.get("attributes") or {}).get("dataset.question_ID"))),
                       run_id)
        try:
            return longtraj_inference.import_result(run_id, task_id, build_steps(spans), body.content)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc


    @app.post("/api/marks/import")
    async def import_marks(body: MarksImportBody) -> dict[str, Any]:
        """Attach many localisation results at once: items name a run by `run_id` or by the dataset's `question_ID`."""
        applied, missing = [], []
        for item in body.items:
            run_id = item.get("run_id") or (trajectory_run_id(str(item["question_ID"]), body.dataset) if item.get("question_ID") else None)
            try:
                step = int(item.get("step"))
            except (TypeError, ValueError):
                missing.append({"item": item, "reason": "step is not an integer"})
                continue
            if not run_id or store.get_run(run_id) is None:
                missing.append({"item": item, "reason": "trajectory not imported"})
                continue
            store.set_step_mark(run_id, step, str(item.get("source") or body.source), str(item.get("note") or ""))
            applied.append({"run_id": run_id, "step": step})
        return {"applied": applied, "missing": missing}

    @app.get("/api/runs/{run_id}/step-map")
    async def step_map(run_id: str) -> dict[str, Any]:
        """Every span of the run and its relation to the steps (step, duplicate, part, container, plumbing)."""
        _run(run_id)
        spans = tree_order(store.spans(run_id))
        steps = build_steps(spans)
        return {"spans": len(spans), "steps": len(steps), "roles": span_roles(spans, steps)}

    @app.get("/api/runs/{run_id}/checkpoints")
    async def checkpoints(run_id: str) -> dict[str, Any]:
        run = _run(run_id)
        if run["origin"] == "connected":
            items = await _control(lambda: connected.checkpoints(run_id))
            return {"supported": True, "connected": True, "items": items,
                    "note": "Read live from the agent's own checkpoint store. Fork edits are limited to the fields the agent declares."}
        if run["origin"] != "studio":
            return {"supported": False, "reason": "External runs are trace-only: the source process exposes no checkpoints or control interface.", "items": []}
        if engine is None:
            return {"supported": False, "items": [], "reason": AGENTS_HINT}
        return {"supported": True, "items": await engine.checkpoints(run_id)}

    @app.post("/api/runs/{run_id}/checkpoints/suggest-fork")
    async def suggest_checkpoint_fork(run_id: str, analysis_task_id: str = Query(min_length=1, max_length=120)) -> dict[str, Any]:
        run = _run(run_id)
        if run["origin"] == "external" or not (run.get("capabilities") or {}).get("fork"):
            raise HTTPException(409, "This run does not support checkpoint forks.")
        record = next((record for record in store.analyses(run_id) if record["task_id"] == analysis_task_id), None)
        if record is None:
            raise HTTPException(404, "Root cause analysis not found for this run.")
        analysis = analyzer.derived(record["result"])
        spans = tree_order(store.spans(run_id))
        matches = [step for step in build_steps(spans) if step["step"] == analysis.get("responsible_step")]
        if len(matches) != 1:
            raise HTTPException(409, "The root cause step could not be matched to a single recorded step.")
        data = await checkpoints(run_id)
        checkpoint = checkpoint_fork.find_checkpoint(matches[0], spans, data["items"])
        if checkpoint is None:
            raise HTTPException(409, "No editable checkpoint was found at or immediately before the root cause step.")
        try:
            response = await run_in_threadpool(checkpoint_fork.model_response, analysis, matches[0], checkpoint,
                                               cache_dir=str(analyzer.CACHE_DIR))
            changes, reason = checkpoint_fork.validate_suggestion(response, checkpoint)
            if changes and run["origin"] == "connected":
                connected.client(run["integration"]).validate_changes(checkpoint["editable"], changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, "Could not generate a checkpoint edit. Check the analysis model configuration.") from exc
        return {"checkpoint": {key: checkpoint[key] for key in ("checkpoint_id", "after_node", "next", "editable")}
                | {"after_label": checkpoint.get("after_label")}, "changes": changes, "reason": reason}

    async def _control(call) -> Any:
        try:
            return await call()
        except (ConnectorError, ConnectorNotFound, ConnectorConflict) as exc:
            raise HTTPException(connector_error_status(exc), str(exc).strip("'")) from exc
        except KeyError as exc:
            raise HTTPException(404, str(exc).strip("'")) from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    def _is_connected(run_id: str) -> bool:
        return _run(run_id)["origin"] == "connected"

    @app.post("/api/runs/{run_id}/pause", status_code=202)
    async def pause(run_id: str) -> dict[str, Any]:
        if _is_connected(run_id):
            return await _control(lambda: connected.pause(run_id))

        async def call():
            require_engine().request_pause(run_id)
            return {"status": "pause_requested", "note": "takes effect before the next node starts"}
        return await _control(call)

    @app.post("/api/runs/{run_id}/resume", status_code=202)
    async def resume(run_id: str) -> dict[str, Any]:
        if _is_connected(run_id):
            return await _control(lambda: connected.resume(run_id))
        return await _control(lambda: require_engine().resume(run_id))

    @app.post("/api/runs/{run_id}/cancel", status_code=202)
    async def cancel(run_id: str) -> dict[str, Any]:
        if _is_connected(run_id):
            raise HTTPException(409, "the connected executor has no cancel operation; use Pause")

        async def call():
            await require_engine().cancel(run_id)
            return store.get_run(run_id)
        return await _control(call)

    @app.post("/api/runs/{run_id}/fork", status_code=202)
    async def fork(run_id: str, body: ForkBody) -> dict[str, Any]:
        if _is_connected(run_id):
            return await _control(lambda: connected.fork(run_id, body.checkpoint_id, body.changes, relation="fork"))
        return await _control(lambda: require_engine().fork(run_id, body.checkpoint_id, body.changes, relation="fork"))

    @app.post("/api/runs/{run_id}/replay", status_code=202)
    async def replay(run_id: str, body: ReplayBody) -> dict[str, Any]:
        if _is_connected(run_id):
            return await _control(lambda: connected.fork(run_id, body.checkpoint_id, {}, relation="replay"))
        return await _control(lambda: require_engine().fork(run_id, body.checkpoint_id, {}, relation="replay"))

    @app.get("/api/runs/{a}/compare/{b}")
    async def compare(a: str, b: str) -> dict[str, Any]:
        result = {}
        for key, run_id in (("a", a), ("b", b)):
            run = _run(run_id)
            nodes: dict[str, Any] = {}
            path = []
            all_spans = store.spans(run_id)
            roots = {s["id"] for s in all_spans if s["kind"] == "workflow"}
            for span in all_spans:
                # Node spans hang directly under the workflow span; llm/tool children share node_id but are not executions.
                if (span["kind"] in NODE_KINDS and span["node_id"] and span["parent_span_id"] in roots
                        and span["status"] in {"ok", "error"}):
                    nodes[span["node_id"]] = {"status": span["status"], "output": span["output"], "error": span["error"]}
                    path.append(span["node_id"])
            result[key] = {"id": run_id, "status": run["status"], "relation": run.get("relation"), "parent_run_id": run.get("parent_run_id"),
                           "inherited": (run.get("inherited") or {}).get("nodes", []),
                           "fork_changes": run.get("fork_changes"), "output": run.get("output"), "executed_path": path, "nodes": nodes}
        ids = sorted(set(result["a"]["nodes"]) | set(result["b"]["nodes"]))
        diff = []
        for i in ids:
            in_a, in_b = i in result["a"]["nodes"], i in result["b"]["nodes"]
            inherited = (not in_a and i in result["a"]["inherited"]) or (not in_b and i in result["b"]["inherited"])
            same = result["a"]["nodes"].get(i, {}).get("output") == result["b"]["nodes"].get(i, {}).get("output")
            diff.append({"node_id": i, "in_a": in_a, "in_b": in_b,
                         "verdict": "inherited" if inherited else ("same" if same else "differs"), "same": same and not inherited})
        result["diff"] = diff
        result["note"] = "Executed path lists node spans recorded in each run; fork runs only record nodes executed after their source checkpoint."
        return result

    # ----------------------------------------------------- external / OTLP
    @app.post("/v1/traces")
    async def otlp(request: Request) -> JSONResponse:
        body = await request.body()
        if len(body) > 8 * 1024 * 1024:
            return JSONResponse({"detail": "payload too large"}, status_code=413)
        try:
            result = ingest(store, decode_request(body, request.headers.get("content-type", "")))
        except OTLPError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        if result["rejected"] and not result["accepted"] and not result["duplicates"]:
            return JSONResponse({"detail": "no valid spans", **result}, status_code=400)
        return JSONResponse(result)

    @app.post("/api/traces/import")
    async def import_traces(body: TraceFileBody) -> dict[str, Any]:
        """Import a trace file (OTLP JSON / JSON Lines) uploaded from the External traces page."""
        if len(body.content) > 200 * 1024 * 1024:
            raise HTTPException(413, "file too large (limit 150 MB)")
        content: str | bytes = body.content
        if body.encoding == "base64":
            import base64
            import binascii

            try:
                content = base64.b64decode(body.content, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(400, "content is not valid base64") from exc
        try:
            result = ingest_file(store, content, body.filename)
        except OTLPError as exc:
            raise HTTPException(400, str(exc)) from exc
        if result["rejected"] and not result["accepted"] and not result["duplicates"]:
            raise HTTPException(400, f"no valid spans: {result['rejected'][0]}")
        return {**result, "filename": body.filename}

    @app.delete("/api/traces/{run_id}", status_code=204)
    async def delete_trace(run_id: str) -> None:
        run = _run(run_id)
        if run["origin"] != "external":
            raise HTTPException(409, "Only external traces can be deleted here.")
        registries = (localizer.task_registry, analyzer.task_registry, fixer.task_registry,
                      trace_inference.tasks, longtraj_inference.tasks)
        if any(registry.has_running(run_id) for registry in registries):
            raise HTTPException(409, "Wait for the trace analysis to finish, then try deleting again.")
        with ExitStack() as reports:
            reports.enter_context(trace_inference.remove_saved_result(run_id))
            reports.enter_context(longtraj_inference.remove_saved_result(run_id))
            if not store.delete_external_run(run_id):
                raise HTTPException(404, "trace not found")
        for registry in registries:
            registry.forget_run(run_id)

    @app.get("/api/integrations")
    async def integrations() -> list[dict[str, Any]]:
        return [{**v, "kind": "executable+trace"} for v in INTEGRATIONS.values()] + [{
            "id": "otlp", "name": "Any OpenTelemetry agent (trace-only)", "kind": "trace",
            "description": "Export OTLP/HTTP (protobuf or JSON) spans to the endpoint below. Runs appear under Traces as read-only.",
            "endpoint": f"http://127.0.0.1:{port}/v1/traces",
            "capabilities": {"trace": True, "execute": False, "checkpoint": False, "pause_resume": False, "fork": False, "replay": False}}]

    @app.post("/api/integrations/{integration_id}/launch", status_code=202)
    async def launch(integration_id: str, body: LaunchBody) -> dict[str, Any]:
        require_engine()
        try:
            return await launcher.launch(integration_id, body.params)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    # ------------------------------------------------- connected executors
    @app.get("/api/connector-kinds")
    async def connector_kinds() -> dict[str, Any]:
        return {"protocol": PROTOCOL_VERSION, "kinds": list(CONNECTOR_KINDS.values())}

    @app.get("/api/connectors")
    async def connectors() -> list[dict[str, Any]]:
        return await connected.list_status()

    @app.post("/api/connectors", status_code=201)
    async def create_connector(body: ConnectorBody) -> dict[str, Any]:
        try:
            record = connected.create_connector(kind=body.kind, name=body.name, mode=body.mode, base_url=body.base_url,
                                                port=body.port, model=body.model, provider_mode=body.provider_mode,
                                                token=body.token)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return await connected.status(record["id"])

    @app.get("/api/connectors/{connector_id}")
    async def connector(connector_id: str) -> dict[str, Any]:
        return await _control(lambda: connected.status(connector_id))

    @app.delete("/api/connectors/{connector_id}")
    async def delete_connector(connector_id: str) -> dict[str, Any]:
        await _control(lambda: connected.delete_connector(connector_id))
        return {"deleted": connector_id, "note": "mirrored runs stay in the Studio; the agent's own data is untouched"}

    @app.post("/api/connectors/{connector_id}/start", status_code=202)
    async def start_connector(connector_id: str) -> dict[str, Any]:
        require_engine()
        return await _control(lambda: connected.start_process(connector_id))

    @app.post("/api/connectors/{connector_id}/stop", status_code=202)
    async def stop_connector(connector_id: str) -> dict[str, Any]:
        return await _control(lambda: connected.stop_process(connector_id))

    @app.get("/api/connectors/{connector_id}/describe")
    async def describe_connector(connector_id: str) -> dict[str, Any]:
        return await _control(lambda: connected.describe(connector_id, refresh=True))

    @app.get("/api/connectors/{connector_id}/remote-runs")
    async def remote_runs(connector_id: str) -> list[dict[str, Any]]:
        return await _control(lambda: connected.remote_runs(connector_id))

    @app.post("/api/connectors/{connector_id}/runs", status_code=202)
    async def start_connected_run(connector_id: str, body: ConnectedRunBody) -> dict[str, Any]:
        return await _control(lambda: connected.start_run(connector_id, body.inputs))

    @app.post("/api/connectors/{connector_id}/import", status_code=201)
    async def import_connected_run(connector_id: str, body: ImportBody) -> dict[str, Any]:
        return await _control(lambda: connected.import_run(connector_id, body.remote_run_id))

    @app.get("/api/launches/{launch_id}")
    async def launch_status(launch_id: str) -> dict[str, Any]:
        try:
            return launcher.get(launch_id)
        except KeyError as exc:
            raise HTTPException(404, "launch not found") from exc

    # -------------------------------------------------------------- frontend
    if (WEB / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str):
        if full_path.startswith(("api/", "v1/")):
            raise HTTPException(404, "not found")
        candidate = (WEB / full_path).resolve()
        if full_path and candidate.is_file() and WEB.resolve() in candidate.parents:
            return FileResponse(candidate)
        index = WEB / "index.html"
        if not index.is_file():
            return JSONResponse({"detail": "frontend not built; run: cd frontend && npm install && npm run build"}, status_code=503)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app
