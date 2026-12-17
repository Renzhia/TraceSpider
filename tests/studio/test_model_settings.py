import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from m1_local.longtraj.config import load_config
from m1_local.studio import app, analyzer, fixer, localizer

API = "/api/settings/analysis"
MODEL = {"base_url": "https://provider.test/v1/chat/completions/", "model_name": "demo", "api_key": "fixture-only"}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    config = tmp_path / "custom.json"
    monkeypatch.setenv("LONGTRAJ_CONFIG", str(config))
    monkeypatch.setattr(app, "agents_available", lambda: False)
    with TestClient(app.create_app(tmp_path), base_url="http://127.0.0.1:8100") as client:
        assert client.put(API, json=MODEL).status_code == 403
        client.headers["x-studio-csrf"] = client.get("/api/meta").json()["csrf_token"]
        yield client, config


def test_settings_roundtrip(settings):
    client, config = settings
    assert not client.get(API).json()["key_configured"]
    result = client.put(API, json=MODEL)
    assert result.status_code == 200 and result.json()["key_configured"]
    assert result.json()["base_url"] == "https://provider.test/v1"
    assert MODEL["api_key"] not in result.text + client.get(API).text + client.get("/api/meta").text
    if os.name != "nt":
        assert config.stat().st_mode & 0o777 == 0o600
    assert client.put(API, json={**MODEL, "model_name": "updated", "api_key": ""}).status_code == 200
    assert load_config(str(config))["api_key"] == MODEL["api_key"]
    for engine in (localizer, analyzer, fixer):
        assert engine.describe()["model"] == "updated"
    assert client.get("/api/localize/info").json()["model"] == "updated"


def test_nested_settings_and_replacement(settings):
    client, config = settings
    config.write_text(json.dumps({"llm": {"token": "old", "model": "old", "timeout": 33},
                                  "temperature": 0.3, "openai_api_key": "old"}))
    assert client.get(API).json()["key_configured"]
    assert client.put(API, json=MODEL).status_code == 200
    assert "old" not in config.read_text()
    saved = load_config(str(config))
    assert (saved["model"], saved["timeout"], saved["temperature"]) == ("demo", 33, 0.3)


def test_reject_invalid_edits(settings):
    client, config = settings
    assert client.put(API, json=MODEL).status_code == 200
    before = config.read_bytes()
    for edit in ({"base_url": "https://new.test/v1", "api_key": ""}, {"model_name": ""},
                 {"base_url": "https://name:password@provider.test"}, {"api_key": [MODEL["api_key"]]},
                 {"base_url": "https://provider.test/?key=secret"}):
        result = client.put(API, json={**MODEL, **edit})
        assert result.status_code == 422 and MODEL["api_key"] not in result.text
        assert config.read_bytes() == before
    config.write_text("broken")
    assert client.put(API, json=MODEL).status_code == 422
    assert config.read_text() == "broken"


def test_probe_only_uses_saved_provider(settings, monkeypatch):
    client, _ = settings
    assert client.post(API + "/test").status_code == 422
    assert client.put(API, json=MODEL).status_code == 200
    status = 200

    async def post(self, url, *, headers, json):
        assert url == "https://provider.test/v1/chat/completions"
        assert headers["Authorization"] == "Bearer " + MODEL["api_key"]
        assert json == {"model": "demo", "messages": [{"role": "user", "content": "Reply OK."}]}
        return httpx.Response(status, json={"choices": [{"message": {"content": MODEL["api_key"]}}]})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    assert client.post(API + "/test").json() == {"ok": True}
    status = 401
    result = client.post(API + "/test")
    assert result.status_code == 422 and "401" in result.text and MODEL["api_key"] not in result.text


def test_localization_and_workflow_save_independently(settings, monkeypatch):
    client, config = settings
    monkeypatch.setenv("OPENAI_API_KEY", "workflow-fixture")
    assert client.put(API, json=MODEL).is_success
    original = config.read_bytes()
    endpoint = "/api/settings/provider"
    choice = {"use_shared_provider": False, "model": "loc-only"}
    assert client.put(endpoint, json={"localization": choice}).is_success
    assert client.app.state.store.get_settings()["provider"] == {"localization": choice}
    assert client.get("/api/localize/info").json()["model"] == "loc-only"
    workflow = {"default_model": "runner", "base_url": "https://runner.test/v1"}
    response = client.put(endpoint, json=workflow)
    assert response.json()["localization"]["model"] == "loc-only"
    assert client.get("/api/localize/info").json()["model"] == "loc-only"
    for shared, name in [(True, "runner"), (False, "demo")]:
        response = client.put(endpoint, json={"localization": {"use_shared_provider": shared}})
        assert response.json()["provider"] == {**workflow, "openai_key_configured": True}
        assert "workflow-fixture" not in response.text
        assert client.get("/api/localize/info").json()["model"] == name
    assert config.read_bytes() == original
