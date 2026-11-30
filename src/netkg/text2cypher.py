"""Text-to-Cypher (GraphRAG) system: the LLM writes one read-only Cypher query, Neo4j runs it, the
LLM turns the rows into the shared ``Answer`` (contract 4).

Pipeline: generate Cypher (schema + few-shot + canonical-string guidance) -> guard (write clauses
rejected, run in a read transaction with timeout and row limit) -> repair on error/rejection/empty
result (up to ``max_retries``) -> answer from the rows. ``citations`` holds ``cypher:<final query>``.

Honest limitation, hypothetical failures ("what breaks if core2 fails?"): the graph is a snapshot and
plain text-to-Cypher has no failure simulation. The model is told to approximate in Cypher: a flow
is lost if its ``VIA`` paths *all* pass through the failed router (every-path rule in SCHEMA_TEXT),
a router/link failure leaves alternative ECMP paths alone, and hosts attached only to the failed
router are cut off. This ignores re-convergence onto routes that did not exist in the snapshot, so
it can over- or under-report. Graph algorithms (reachability after removal) are the agent's job.

Alarm root cause: alarms are listed in the question; the model queries the topology for the common
neighbour or link of the alarmed elements.

CLI: ``python -m netkg.text2cypher "question"``.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import Driver
from neo4j.exceptions import Neo4jError

from netkg.copilot import ANSWER_FORMAT, DOMAIN_NOTES, LLM, Answer, parse_answer
from netkg.graph import EXAMPLE_QUERIES, SCHEMA_TEXT, get_driver
from netkg.readonly import ROW_LIMIT, check_read_only, run_read_only

__all__ = ["Text2Cypher", "answer", "check_read_only", "extract_cypher", "run_read_only"]

EXTRA_EXAMPLES: list[tuple[str, str]] = [
    ("Which routers are on every forward path of the flow $flow?",
     ("MATCH (f:Flow {id: $flow})-[v:VIA]->(r:Router) "
      "WITH f, r, count(DISTINCT v.path) AS np WHERE np = f.n_paths RETURN r.name AS router ORDER BY router")),
    ("Which allowed flows lose connectivity if router $router fails? (every path passes through it)",
     ("MATCH (f:Flow {allowed: true})-[v:VIA]->(:Router {name: $router}) "
      "WITH f, count(DISTINCT v.path) AS np WHERE np = f.n_paths RETURN f.id AS flow ORDER BY flow")),
    ("Which interfaces does router $router have?",
     "MATCH (:Router {name: $router})-[:HAS_INTERFACE]->(i:Interface) RETURN i.id AS interface ORDER BY interface"),
    ("How many firewall rules does host $host have?",
     "MATCH (:Host {name: $host})-[:PROTECTED_BY]->(r:FirewallRule {kind: 'rule'}) RETURN count(r) AS n"),
    ("Is the flow $flow allowed?",
     "MATCH (f:Flow {id: $flow}) RETURN f.allowed AS allowed"),
    ("Alarms are on the interfaces in $interfaces. Which routers own them, and which routers face them?",
     ("MATCH (i:Interface)<-[:HAS_INTERFACE]-(r:Router) WHERE i.id IN $interfaces "
      "OPTIONAL MATCH (i)-[:CONNECTED_TO]-(:Interface)<-[:HAS_INTERFACE]-(n:Router) "
      "RETURN i.id AS interface, r.name AS owner, collect(DISTINCT n.name) AS neighbours")),
]
# Values that make every extra example return rows (tests only; the prompt shows the $parameters).
EXTRA_BINDINGS: dict[str, Any] = {"interfaces": ["core1:eth2", "dc:eth1"]}

GUIDANCE = """\
How to answer
- In the examples, $name stands for a value: write the actual value from the question in your query
  (never leave a $parameter in it).
- Output exactly ONE read-only Cypher query in a ```cypher code block. Never write (no CREATE, MERGE,
  DELETE, SET, REMOVE, DROP, LOAD CSV, CALL). Use RETURN with readable aliases and ORDER BY.
- Use only labels, relationship types and properties in the schema.
- Return the strings the answer needs: names, flow ids, interface ids 'dev:if', a link as
  'devA:ifA <-> devB:ifB' (ends sorted), bare IPs (no /mask).
- The graph is a snapshot with no failure simulation. For "what breaks if X fails" approximate with
  the every-path rule: flows whose VIA paths all pass through X. It ignores reroutes, so be explicit.
- Alarm root cause: query the topology for the router or link that explains all alarmed elements.
- If the question cannot be answered from this graph at all, reply with the single line:
  UNANSWERABLE: <reason>"""

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:cypher|neo4j|cql)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_UNANSWERABLE = re.compile(r"^\s*UNANSWERABLE\b[:\s-]*(.*)", re.IGNORECASE | re.DOTALL)
_STARTS = ("MATCH", "OPTIONAL", "WITH", "UNWIND", "RETURN", "CALL", "USE", "EXPLAIN", "PROFILE")


def extract_cypher(text: str) -> str:
    """Cypher from a model reply: strips think tags, takes the first code fence, drops chatter."""
    text = _THINK.sub("", text or "").strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    else:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.strip().upper().startswith(_STARTS):
                text = "\n".join(lines[i:]).strip()
                break
    return text.strip().rstrip(";").strip()


def _few_shot() -> str:
    return "\n".join(f"// {q}\n{c}\n" for q, c in [*EXAMPLE_QUERIES, *EXTRA_EXAMPLES])


SYSTEM_PROMPT = f"{SCHEMA_TEXT}\n{DOMAIN_NOTES}\n\nMore examples\n{_few_shot()}\n{GUIDANCE}"


class Text2Cypher:
    name = "text2cypher"

    def __init__(self, llm: LLM | None = None, max_retries: int = 2, driver: Driver | None = None) -> None:
        self.llm = llm or LLM()
        self.max_retries = max_retries
        self._driver = driver
        self.last: dict[str, Any] = {}

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            self._driver = get_driver()
        return self._driver

    def _ask(self, messages: list[Any]) -> str:
        return str(self.llm.invoke(messages).content)

    def generate(self, question: str, scenario: dict[str, Any] | None = None
                 ) -> tuple[str, list[dict[str, Any]], int, str | None]:
        """Returns (cypher, rows, retries, unanswerable_reason)."""
        alarms = (scenario or {}).get("alarms") or []
        extra = f"\nActive alarms: {json.dumps(alarms)}" if alarms else ""
        messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT),
                               HumanMessage(content=f"Question: {question}{extra}\nCypher:")]
        cypher, rows, retries, prev = "", [], 0, None
        for attempt in range(self.max_retries + 1):
            reply = self._ask(messages)
            m = _UNANSWERABLE.match(_THINK.sub("", reply))
            if m:
                return "", [], retries, m.group(1).strip() or "not answerable from the graph"
            cypher = extract_cypher(reply)
            problem: str | None = None
            try:
                rows = run_read_only(self.driver, cypher)
                if rows or attempt == self.max_retries:
                    return cypher, rows, retries, None
                problem = ("The query returned no rows. Check names, property values and directions "
                           "(match CONNECTED_TO undirected); if an empty result is truly correct, "
                           "repeat the same query.")
                if cypher == prev:      # the model insists the empty result is right
                    return cypher, rows, retries, None
            except PermissionError as e:
                problem = f"Rejected: {e}."
            except Neo4jError as e:
                problem = f"Neo4j error: {e.message if hasattr(e, 'message') else e}"
            prev = cypher
            if attempt == self.max_retries:
                return cypher, [], retries, None
            retries += 1
            messages += [HumanMessage(content=f"(previous reply)\n{cypher}"),
                         HumanMessage(content=f"{problem}\nWrite a corrected single read-only query.")]
        return cypher, rows, retries, None

    def answer(self, question: str, scenario: dict[str, Any] | None = None) -> Answer:
        cypher, rows, retries, unanswerable = self.generate(question, scenario)
        self.last = {"cypher": cypher, "rows": rows, "retries": retries}
        if unanswerable is not None:
            return Answer(text=f"Cannot be answered from the graph: {unanswerable}", abstained=True, parse_ok=True)
        cites = [f"cypher:{cypher}"] if cypher else []
        shown = json.dumps(rows[:ROW_LIMIT], default=str)[:12000]
        prompt = (f"Question: {question}\n\nCypher query run on the network graph:\n{cypher}\n\n"
                  f"Result rows ({len(rows)}; [] means no rows or the query failed):\n{shown}\n\n"
                  "Answer the question using only these rows. If the rows are empty and the question needs "
                  "data, say you cannot tell (abstained true) unless an empty list is itself the answer.\n"
                  f"{ANSWER_FORMAT}")
        reply = self._ask([SystemMessage(content="You answer network questions from graph query results."),
                           HumanMessage(content=prompt)])
        return parse_answer(_THINK.sub("", reply), cites)


_default: Text2Cypher | None = None


def answer(question: str, scenario: dict[str, Any] | None = None) -> Answer:
    global _default
    if _default is None:
        _default = Text2Cypher()
    _default.llm.reset()
    return _default.answer(question, scenario)


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        sys.exit('usage: python -m netkg.text2cypher "question"')
    system = Text2Cypher()
    ans = system.answer(" ".join(args))
    print("Cypher:", system.last["cypher"])
    print("Rows:", json.dumps(system.last["rows"], default=str)[:2000])
    print("Retries:", system.last["retries"], "Usage:", system.llm.usage.as_dict())
    print(ans.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
