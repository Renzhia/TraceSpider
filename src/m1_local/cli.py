from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .config import Settings


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


async def _async_main(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.command == "doctor":
        from .doctor import run_doctor
        report = await run_doctor(settings, online=args.online)
        _json(report)
        return 0 if all(item["status"] in {"PASS", "NOT RUN", "BLOCKED"} for item in report["checks"]) else 1

    from .runtime import AgentRuntime
    runtime = AgentRuntime(settings)
    await runtime.startup()
    try:
        if args.command == "run":
            run_id = await runtime.create_run(args.task, allowed_files=args.allow_file)
            _json(await runtime.current_state(run_id))
        elif args.command == "history":
            _json(await runtime.history(args.run_id))
        elif args.command == "resume":
            await runtime.resume(args.run_id)
            _json(await runtime.current_state(args.run_id))
        elif args.command == "replay":
            new_run = await runtime.replay(args.run_id, args.checkpoint_id)
            _json(await runtime.current_state(new_run))
        elif args.command == "fork":
            changes = json.loads(args.changes)
            new_run = await runtime.fork(args.run_id, args.checkpoint_id, changes)
            _json(await runtime.current_state(new_run))
        elif args.command == "dataset":
            from .dataset import run_jsonl
            results = await run_jsonl(runtime, Path(args.path).resolve(), limit=args.limit)
            _json(results)
        else:
            raise ValueError(f"unsupported command: {args.command}")
    finally:
        await runtime.shutdown()
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="tracespider")
    sub = result.add_subparsers(dest="command", required=True)
    sub.add_parser("configure", help="Set up the shared model for localization, analysis and repair")
    doctor = sub.add_parser("doctor", help="Run offline checks; --online adds exactly 3 model calls")
    doctor.add_argument("--online", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("task")
    run.add_argument("--allow-file", action="append", default=[])
    history = sub.add_parser("history")
    history.add_argument("run_id")
    resume = sub.add_parser("resume")
    resume.add_argument("run_id")
    replay = sub.add_parser("replay")
    replay.add_argument("run_id")
    replay.add_argument("checkpoint_id")
    fork = sub.add_parser("fork")
    fork.add_argument("run_id")
    fork.add_argument("checkpoint_id")
    fork.add_argument("--changes", default="{}", help='JSON; only plan and worker_instruction are allowed')
    dataset = sub.add_parser("dataset")
    dataset.add_argument("path")
    dataset.add_argument("--limit", type=int, required=True, help="Explicit cost-control limit")
    serve = sub.add_parser("serve")
    studio = sub.add_parser("studio", help="TraceSpider: workflow builder, execution, traces, replay/fork")
    studio.add_argument("--port", type=int, default=8100)
    studio.add_argument("--data-dir", type=Path, default=None, help="Defaults to data/studio")
    studio.add_argument("--demo", action="store_true",
                        help="Open the Ansible handoff example in data/studio-demo/")
    observe = sub.add_parser("observe", help="No-Key local historical observation; execution APIs disabled")
    observe.add_argument("--phoenix-url", default="http://127.0.0.1:6006")
    observe.add_argument("--port", type=int, default=8000)
    observe.add_argument("--store", type=Path, default=None, help="Dedicated import journal directory")
    observe.add_argument("--catalog", type=Path, default=None, help="Operator-owned JSON allowlist; data files remain under data/external")
    return result


def _demo_data_dir(target: Path | None) -> Path:
    """Load the trace and its saved LongTraj edges once, respecting later deletions."""
    from .studio.app import tree_order
    from .studio.converters import trajectory_run_id
    from .studio.otlp import ingest_file
    from .studio.steps import build_steps
    from .studio.store import StudioStore
    from .studio.trace_longtraj import LongTrajInference

    root = Path(__file__).resolve().parents[2]
    target = target or root / "data" / "studio-demo"
    sample = root / "demo-data" / "ansible-016.json"
    store = StudioStore(target / "studio.sqlite")
    try:
        if store.get_settings().get("demo_ansible_016_loaded"):
            return target
        payload = sample.read_bytes()
        task_id = json.loads(payload)["question_ID"]
        run_id = trajectory_run_id(task_id)
        # Preserve existing user imports, including any newer graph or marks.
        if store.get_run(run_id) is None:
            report = sample.with_name("ansible-016-flow.json").read_text(encoding="utf-8")
            ingest_file(store, payload, sample.name)
            try:
                steps = build_steps(tree_order(store.spans(run_id)))
                LongTrajInference(target / "htir-longtraj").import_result(run_id, task_id, steps, report)
            except Exception:
                store.delete_external_run(run_id)
                raise
        store.set_setting("demo_ansible_016_loaded", True)
    finally:
        store.close()
    return target


def _configure() -> None:
    import os
    from getpass import getpass
    from urllib.parse import urlsplit
    from .studio.localizer import config_path

    path = config_path()
    if path.exists():
        raise SystemExit(f"Existing configuration kept. Edit {path} to change models.")
    base = input("API base URL [https://api.openai.com/v1]: ").strip() or "https://api.openai.com/v1"
    base = base.rstrip("/").removesuffix("/chat/completions")
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.query or url.fragment:
        raise SystemExit("Enter an HTTP(S) API base URL without credentials or query parameters.")
    model = input("Model [gpt-5.1]: ").strip() or "gpt-5.1"
    key = getpass("API key (hidden): ").strip()
    if not key:
        raise SystemExit("No key entered. No file written.")
    config = {"base_url": base, "model_name": model, "api_key": key}
    with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        json.dump(config, out, indent=2)
    print("Configuration saved. Start with tracespider studio --demo")


def main() -> None:
    args = parser().parse_args()
    if args.command == "configure":
        return _configure()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    from .features import agents_available, AGENTS_HINT
    if args.command not in {"studio", "observe", "doctor"} and not agents_available():
        raise SystemExit(AGENTS_HINT)
    if args.command == "observe":
        from importlib.util import find_spec
        if not find_spec("phoenix"):
            raise SystemExit("Use uv run --extra phoenix tracespider observe")
        import uvicorn
        from .observation_api import create_observation_app
        uvicorn.run(create_observation_app(endpoint=args.phoenix_url, directory=args.store, port=args.port, catalog_path=args.catalog),
                    host="127.0.0.1", port=args.port, workers=1, reload=False, loop="asyncio")
        return
    if args.command == "studio":
        import uvicorn
        from .studio.app import create_app as create_studio_app
        data_dir = args.data_dir
        if args.demo:
            data_dir = _demo_data_dir(data_dir)
            print(f"Open the demo at http://127.0.0.1:{args.port}/#/traces", flush=True)
        uvicorn.run(create_studio_app(data_dir, port=args.port), host="127.0.0.1", port=args.port,
                    workers=1, reload=False, loop="asyncio", access_log=False)
        return
    if args.command == "serve":
        import uvicorn
        settings = Settings()
        uvicorn.run("m1_local.api:create_app", factory=True, host=settings.app_host, port=settings.app_port, workers=1, reload=False, loop="asyncio")
        return
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()

