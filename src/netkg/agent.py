"""LangGraph tool agent: the flagship system (PLAN.md, system 3).

A ReAct loop over the deterministic tools in ``netkg.tools``: the model picks a tool, the tools node
runs it against the graph, and the loop ends with a JSON answer parsed by ``copilot.parse_answer``.
It reads only Neo4j through the tools; never the benchmark or Batfish.

    python -m netkg.agent "What breaks if core2 fails?"
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from netkg import tools as T
from netkg.copilot import ANSWER_FORMAT, LLM, Answer, parse_answer
from netkg.graph import SCHEMA_TEXT

MAX_RESULT_CHARS = 5000

SYSTEM_PROMPT = f"""\
You are a network operations copilot for one real network (6 OSPF routers, 6 hosts). You answer ONLY from
tool results. Never guess and never use outside knowledge about this network.

Network model: routers branch, core1, core2, dc, guest, hq; hosts hang off a gateway router. OSPF
cost 10 per link, so equal-length routes are ECMP (all of them are used). Hosts protect themselves
with iptables rules (first match wins, default DROP).

Which tool to use
- lookup(entity): properties/neighbours/services/firewall rules of a router, host, interface or zone.
- paths(src, dst): all OSPF shortest paths between two hosts.
- reachability(src, dst, service): is a flow allowed, and which firewall rule decides it.
- who_can_reach(dst, service) / what_can_reach_from(src): lists of allowed flows.
- blast_radius(fail_nodes, fail_links, scope): what breaks when routers/links fail. scope="service" for
  TCP service flows, "icmp" for ping connectivity, "business" for business services (ids), "all".
  Several failures at once go in ONE call. Link failures: "core1:eth4 <-> dc:eth1" or "core1-dc".
- correlate_alarms(): root cause for alarms. Call it with no arguments when the question lists alarms (they
  are extracted for you); the answer is its "best" element list. Links are written 'devA:ifA <-> devB:ifB'.
- cypher(query): read-only Cypher for anything else (counts, policies, zones). Schema below.
Prefer the specialised tools over cypher. If a tool returns an error, read it and retry with fixed arguments.
The tools' "entities" lists are already in canonical form: copy them into your answer exactly.
If the tools cannot answer the question (information not in the graph), set abstained=true.

{ANSWER_FORMAT}

{SCHEMA_TEXT}"""


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


def _clip(obj: Any) -> str:
    s = json.dumps(obj, default=str)
    return s if len(s) <= MAX_RESULT_CHARS else s[:MAX_RESULT_CHARS] + "...(truncated)"


def build_tools() -> list[StructuredTool]:
    out = []
    for name, (model, _fn, desc) in T.TOOL_SPECS.items():
        out.append(StructuredTool.from_function(func=lambda **kw: "", name=name, description=desc,
                                                args_schema=model))
    return out


@dataclass
class ToolAgent:
    name = "agent"
    llm: LLM = field(default_factory=LLM)
    max_steps: int = 8
    trace: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.bound = self.llm.chat_model.bind_tools(build_tools())
        self._alarms: list[dict[str, Any]] = []
        self._citations: list[str] = []
        self.graph = self._build()

    # ---- graph ----------------------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        g.add_node("model", self._model)
        g.add_node("tools", self._tools)
        g.set_entry_point("model")
        g.add_conditional_edges("model", self._route, {"tools": "tools", "end": END})
        g.add_edge("tools", "model")
        return g.compile()

    def _model(self, state: State) -> dict[str, Any]:
        steps = state["steps"]
        if steps >= self.max_steps:
            msgs = [*state["messages"], HumanMessage(
                "Step limit reached. Using only the tool results above, reply now with the final JSON "
                "answer (abstain if they are insufficient).")]
            msg = self.llm.invoke(msgs)
        else:
            msg = self.llm.invoke(state["messages"], model=self.bound)
        return {"messages": [msg], "steps": steps + 1}

    @staticmethod
    def _route(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) and state["steps"] <= 8 + 1 else "end"

    def _tools(self, state: State) -> dict[str, Any]:
        last: AIMessage = state["messages"][-1]  # type: ignore[assignment]
        out = []
        for call in last.tool_calls:
            name, args = call["name"], dict(call.get("args") or {})
            if name == "correlate_alarms" and not args.get("alarms") and not args.get("text") and self._alarms:
                args["alarms"] = [{k: a.get(k) for k in ("type", "device", "interface", "service")}
                                  for a in self._alarms]
            result = T.run_tool(name, args)
            cite = f"tool:{name}({json.dumps(call.get('args') or {}, sort_keys=True)})"
            self._citations.append(cite)
            self.trace.append(f"{cite}\n  -> {_clip(result)[:600]}")
            out.append(ToolMessage(content=_clip(result), tool_call_id=call["id"], name=name))
        return {"messages": out}

    # ---- public ---------------------------------------------------------------------------
    def answer(self, question: str, scenario: dict[str, Any] | None = None) -> Answer:
        self.trace, self._citations = [], []
        self._alarms = T.parse_alarms(question) or list((scenario or {}).get("alarms") or [])
        msgs = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
        final = self.graph.invoke({"messages": msgs, "steps": 0}, {"recursion_limit": 4 * self.max_steps + 10})
        text = final["messages"][-1].content
        if isinstance(text, list):
            text = " ".join(str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in text)
        self.trace.append(f"final: {text}")
        return parse_answer(text, citations=list(self._citations))


_default: ToolAgent | None = None


def answer(question: str, scenario: dict[str, Any] | None = None) -> Answer:
    global _default
    if _default is None:
        _default = ToolAgent()
    _default.llm.reset()
    return _default.answer(question, scenario)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m netkg.agent "question"')
    agent = ToolAgent()
    a = agent.answer(" ".join(sys.argv[1:]))
    print("\n".join(agent.trace))
    print(json.dumps(a.model_dump(), indent=2))
    print(agent.llm.usage.as_dict())


if __name__ == "__main__":
    main()
