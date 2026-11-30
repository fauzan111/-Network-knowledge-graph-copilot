"""End-to-end agent test: needs Neo4j and Ollama with the model pulled; skips cleanly otherwise."""

from __future__ import annotations

import httpx
import pytest

from netkg import graph as G
from netkg.copilot import DEFAULT_MODEL, OLLAMA_URL


def _ollama_ready() -> bool:
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
        return any(m["name"].startswith(DEFAULT_MODEL.split(":")[0]) for m in tags.get("models", []))
    except Exception:  # noqa: BLE001
        return False


pytestmark = [
    pytest.mark.llm,
    pytest.mark.neo4j,
    pytest.mark.skipif(not G.neo4j_available(), reason="Neo4j not reachable"),
    pytest.mark.skipif(not _ollama_ready(), reason="Ollama / model not available"),
]


def test_agent_answers_one_question():
    from netkg.agent import ToolAgent
    from netkg.copilot import LLM

    agent = ToolAgent(llm=LLM())
    a = agent.answer("Which hosts can reach db1 on tcp/5432?")
    assert a.citations and a.citations[0].startswith("tool:")
    assert [e.lower() for e in a.entities] == ["web1"]
    assert agent.llm.usage.calls >= 2


def test_agent_unit_defaults():
    from netkg.agent import ToolAgent

    assert ToolAgent.name == "agent"
