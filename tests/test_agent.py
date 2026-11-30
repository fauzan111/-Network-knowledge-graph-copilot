"""Agent tests: scripted fake chat model (no Ollama) plus one end-to-end test that skips when services are down."""

from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import AIMessage

from netkg import graph as G
from netkg.agent import ToolAgent, answer
from netkg.copilot import DEFAULT_MODEL, LLM, OLLAMA_URL

FINAL = json.dumps({"entities": ["x"], "boolean": None, "text": "done", "abstained": False})


class FakeChat:
    """Plays a script. The tool-bound variant pops scripted replies; the plain model gives the final answer."""

    def __init__(self, script: list[AIMessage], final: str = FINAL) -> None:
        self.script, self.final, self.seen = list(script), final, []

    def bind_tools(self, tools):
        outer = self

        class Bound:
            def invoke(self, messages):
                outer.seen.append(messages)
                return outer.script.pop(0) if outer.script else outer.script_default()
        return Bound()

    def script_default(self) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": "no_such_tool", "args": {}, "id": "d"}])

    def invoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content=self.final)


def _agent(script, max_steps=8, final=FINAL) -> tuple[ToolAgent, FakeChat]:
    llm = LLM()
    fake = FakeChat(script, final)
    llm.chat_model = fake
    return ToolAgent(llm=llm, max_steps=max_steps), fake


def _call(name, args, i="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": i}])


@pytest.mark.parametrize("max_steps", [2, 12])
def test_step_limit_forces_parseable_answer(max_steps):
    agent, _ = _agent([], max_steps=max_steps)  # the model never stops calling tools
    a = agent.answer("anything")
    assert a.entities == ["x"] and a.text == "done"
    assert len(a.citations) == max_steps
    assert agent.llm.usage.calls == max_steps + 1


def test_tool_errors_go_back_to_the_model_as_text():
    script = [_call("no_such_tool", {}, "a"), _call("paths", {"src": "only-src"}, "b"),
              AIMessage(content=FINAL)]
    agent, fake = _agent(script)
    a = agent.answer("q")
    assert a.entities == ["x"] and len(a.citations) == 2
    tool_texts = [m.content for m in fake.seen[-1] if m.type == "tool"]
    assert len(tool_texts) == 2 and all('"error"' in t for t in tool_texts)
    assert "unknown tool" in tool_texts[0] and "invalid arguments" in tool_texts[1]


def test_citations_format_and_default_llm():
    agent, _ = _agent([_call("no_such_tool", {"k": 1}), AIMessage(content=FINAL)])
    a = agent.answer("q")
    assert a.citations == ['tool:no_such_tool({"k": 1})']
    assert ToolAgent.name == "agent" and isinstance(ToolAgent().llm, LLM)


def test_module_answer_resets_usage(monkeypatch):
    import netkg.agent as mod

    agent, _ = _agent([AIMessage(content=FINAL)])
    agent.llm.usage.calls = 99
    monkeypatch.setattr(mod, "_default", agent)
    answer("q")
    assert agent.llm.usage.calls == 1


def test_correlate_alarms_gets_alarms_from_question(monkeypatch):
    import netkg.tools as T

    seen = {}
    monkeypatch.setattr(T, "run_tool", lambda name, args: seen.update(args) or {"entities": []})
    agent, _ = _agent([_call("correlate_alarms", {}), AIMessage(content=FINAL)])
    agent.answer("- 2026-01-01T00:00:00Z interface-down on r1:eth1")
    assert seen["alarms"][0]["device"] == "r1"


def _ollama_ready() -> bool:
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
        return any(m["name"].startswith(DEFAULT_MODEL.split(":")[0]) for m in tags.get("models", []))
    except (httpx.HTTPError, ValueError, KeyError):
        return False


@pytest.mark.llm
@pytest.mark.neo4j
@pytest.mark.skipif(not G.neo4j_available(), reason="Neo4j not reachable")
@pytest.mark.skipif(not _ollama_ready(), reason="Ollama / model not available")
def test_agent_end_to_end():
    agent = ToolAgent(llm=LLM())
    a = agent.answer("Which hosts can reach db1 on tcp/5432?")
    assert a.citations and a.citations[0].startswith("tool:")
    assert [e.lower() for e in a.entities] == ["web1"]
