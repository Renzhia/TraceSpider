"""Exercise the default installation without starting an agent or calling a provider."""
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from m1_local.studio import analyzer, app


def test_analysis_without_agent_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "agents_available", lambda: False)
    monkeypatch.setattr(analyzer, "ARTIFACT_DIR", tmp_path / "artifacts")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_name": "offline", "api_key": "fixture",
                                  "base_url": "http://127.0.0.1:1/v1"}))
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    monkeypatch.setenv("LONGTRAJ_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LONGTRAJ_TRACES", str(tmp_path / "traces"))
    sample = Path(__file__).resolve().parents[2] / "demo-data" / "shipping.json"
    with TestClient(app.create_app(tmp_path), base_url="http://127.0.0.1:8100") as client:
        meta = client.get("/api/meta").json()
        assert not meta["local_execution"]
        assert not (tmp_path / "checkpoints.sqlite").exists()
        client.headers["x-studio-csrf"] = meta["csrf_token"]
        unavailable = client.post("/api/connectors/example/start")
        assert unavailable.status_code == 503 and "--extra agents" in unavailable.text
        response = client.post("/api/traces/import", json={"filename": sample.name,
                                                          "content": sample.read_text()})
        run = "/api/runs/" + response.json()["runs"][0]
        assert client.get(run).json()["active"] is False
        assert len(client.get(run + "/steps").json()) == 5

        def complete(operation):
            started = client.post(f"{run}/{operation}", json={"dry_run": True})
            assert started.status_code == 200, started.text
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                job = client.get(f"/api/{operation}/{started.json()['id']}").json()
                if job["status"] != "running":
                    assert job["status"] == "done", job
                    return job
                time.sleep(.02)
            raise AssertionError(f"Timeout during {operation}")

        step = complete("localize")["step"]
        assert complete("analyze")["step"] == step
        assert client.get(run + "/fix").json()["operator"]["direction_only"]
        source = tmp_path / "agent"
        source.mkdir()
        assert client.put(run + "/harness", json={"root": str(source)}).json()["bound"]
        proposal = complete("fix")["proposal"]
        assert proposal["status"] == "ok" and proposal["anchor_step"] == step
