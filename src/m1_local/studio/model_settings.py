"""Edit the shared LongTraj configuration without exposing stored credentials."""
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException

from ..longtraj.config import _ALIASES, normalize_config
from .localizer import config_path

DEFAULT_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-5.1"


def base_url(value: str) -> str:
    value = value.strip().rstrip("/").removesuffix("/chat/completions")
    try:
        url = urlsplit(value)
        if (url.scheme in ("http", "https") and url.hostname and url.port != 0
                and url.username is None and not url.query and not url.fragment
                and not any(c.isspace() or c in "\\?#" for c in value)):
            return value
    except ValueError:
        pass
    raise ValueError("Enter an HTTP(S) API base URL without credentials or query parameters.")


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("llm", {}), dict):
            return data
    except ValueError:
        pass
    raise ValueError("Invalid model configuration. Check the JSON file before editing settings.")


def _values(data: dict) -> dict:
    cfg = normalize_config(data)
    values = {"base_url": cfg.get("base_url", DEFAULT_URL), "model_name": cfg.get("model", DEFAULT_MODEL),
              "api_key": cfg.get("api_key", "")}
    if not all(isinstance(v, str) for v in values.values()):
        raise ValueError("The base URL, model and API key must be strings.")
    return values


@contextmanager
def safe_errors():
    try:
        yield
    except (OSError, UnicodeError):
        raise HTTPException(422, "Check the model configuration file and its permissions.") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


def describe() -> dict:
    values = _values(_read(config_path()))
    return {"base_url": base_url(values["base_url"]), "model_name": values["model_name"],
            "key_configured": bool(values["api_key"]), "custom_config": bool(os.getenv("LONGTRAJ_CONFIG"))}


def save(payload: dict) -> dict:
    path = config_path().resolve()
    if path.name == "config.example.json":
        raise ValueError("Choose a private configuration file instead of config.example.json.")
    data = _read(path)
    previous = _values(data)
    url = base_url(payload.get("base_url", ""))
    model = payload.get("model_name", "").strip()
    key = payload.get("api_key", "").strip()
    if not model or len(model) > 256 or not model.isprintable():
        raise ValueError("Enter a model name.")
    if not key:
        if url != base_url(previous["base_url"]):
            raise ValueError("Enter an API key for the new base URL.")
        key = previous["api_key"]
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Enter a valid API key.")
    # Replace all aliases together so a nested or legacy setting cannot override the edit.
    aliases = set(_ALIASES["model"] + _ALIASES["base_url"] + _ALIASES["api_key"])
    for section in (data, data.get("llm", {})):
        for name in list(section):
            if name.lower() in aliases:
                del section[name]
    data.get("llm", data).update(base_url=url, model_name=model, api_key=key)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with out:
            json.dump(data, out, indent=2, ensure_ascii=False)
            out.write("\n")
        os.replace(out.name, path)
    finally:
        Path(out.name).unlink(missing_ok=True)
    return describe()


async def test_connection() -> None:
    values = _values(_read(config_path()))
    if not values["api_key"]:
        raise ValueError("Save your API key first.")
    url = base_url(values["base_url"]) + "/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
            response = await client.post(url, headers={"Authorization": "Bearer " + values["api_key"]},
                                         json={"model": values["model_name"],
                                               "messages": [{"role": "user", "content": "Reply OK."}]})
        if not response.is_success:
            raise ValueError(f"Provider returned HTTP {response.status_code}. Check the URL, key and model.")
        try:
            if response.json()["choices"][0]["message"]["content"]:
                return
        except (ValueError, KeyError, TypeError, IndexError):
            pass
        raise ValueError("No chat response received. Check the model and API base URL.")
    except httpx.HTTPError:
        raise ValueError("Could not reach the provider. Check the API base URL and network.") from None
