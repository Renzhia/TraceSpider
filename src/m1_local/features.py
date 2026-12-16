"""Optional runtime capabilities. Checking a feature never starts its runtime."""
from importlib.util import find_spec


def agents_available() -> bool:
    return all(find_spec(name) is not None for name in (
        "langgraph", "aiosqlite", "langchain_openai", "openinference",
    )) and find_spec("langgraph.checkpoint.sqlite") is not None


AGENTS_HINT = "Local execution requires the agents extra. Restart with uv run --extra agents tracespider studio."
