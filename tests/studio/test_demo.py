from m1_local.cli import _demo_data_dir
from m1_local.studio.store import StudioStore


def test_demo_imports_once(tmp_path):
    for _ in range(2):
        assert _demo_data_dir(tmp_path) == tmp_path
        store = StudioStore(tmp_path / "studio.sqlite")
        try:
            runs = store.list_runs()
            assert len(runs) == 1
            assert "shipping-threshold" in runs[0]["workflow_name"]
        finally:
            store.close()


def test_configure_bundled_engines(tmp_path, monkeypatch, capsys):
    import json
    import pytest
    from m1_local.cli import _configure
    from m1_local.studio import analyzer, fixer, localizer
    from m1_local.longtraj.integration import AttributionEngine

    config = tmp_path / "model.json"
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    monkeypatch.setenv("HARNESSFIX_HOME", str(tmp_path / "absent"))
    answers = iter(["http://localhost:9999/v1/chat/completions", "demo-model"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("getpass.getpass", lambda _: "fixture-key")
    _configure()
    assert "fixture-key" not in capsys.readouterr().out
    assert json.loads(config.read_text())["base_url"] == "http://localhost:9999/v1"
    with pytest.raises(SystemExit, match="Existing configuration"):
        _configure()
    for engine in (localizer, analyzer, fixer):
        assert engine.available() == (True, "")
    engine = AttributionEngine(config_path=str(config), dry_run=True, cache_dir=str(tmp_path))
    assert engine.llm.model == "demo-model"
    assert analyzer.harnessfix_import()[0].__name__ == "m1_local.harnessfix.htir"


def test_bundled_routes_preserve_external_step_ids(tmp_path):
    from m1_local.longtraj.integration import AttributionEngine
    from m1_local.studio.localizer import _locate

    engine = AttributionEngine(dry_run=True, cache_dir=str(tmp_path))
    steps = [{"step": str(n), "role": "assistant", "name": "Agent", "content": "Check the total"}
             for n in (11, 22, 33)]
    request = {"task_id": "example", "task_description": "Check shipping", "steps": steps}
    _, route, step = _locate(engine, request)
    assert route == "longtraj_main" and step in {"11", "22", "33"}
    steps[1]["name"] = "DiagnostAgent (-> ActionAgent)"
    _, route, step = _locate(engine, request)
    assert (route, step) == ("longrca_episode", "22")
