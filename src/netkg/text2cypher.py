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
from itertools import islice
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import Driver
from neo4j.exceptions import Neo4jError

from netkg.copilot import ANSWER_FORMAT, LLM, Answer, parse_answer
from netkg.graph import EXAMPLE_QUERIES, SCHEMA_TEXT, get_driver

QUERY_TIMEOUT_S = 15.0
ROW_LIMIT = 200

FORBIDDEN = {"CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "FOREACH", "LOAD", "CALL",
             "GRANT", "DENY", "REVOKE", "ALTER", "RENAME", "START", "STOP", "TERMINATE"}

EXTRA_EXAMPLES: list[tuple[str, str]] = [
    ("Which routers are on every forward path of the flow 'guest-pc -> web1 tcp/443'?",
     ("MATCH (f:Flow {id: 'guest-pc -> web1 tcp/443'})-[v:VIA]->(r:Router) "
     "WITH f, r, count(DISTINCT v.path) AS np WHERE np = f.n_paths RETURN r.name AS router ORDER BY router")),
    ("What breaks if router core2 fails? (allowed flows whose every path passes through core2)",
     ("MATCH (f:Flow {allowed: true})-[v:VIA]->(:Router {name: 'core2'}) "
     "WITH f, count(DISTINCT v.path) AS np WHERE np = f.n_paths RETURN f.id AS flow ORDER BY flow")),
    ("Which links connect two routers?",
     ("MATCH (a:Interface)-[:CONNECTED_TO]-(b:Interface) WHERE a.id < b.id AND a.kind = 'p2p' "
     "RETURN a.id + ' <-> ' + b.id AS link ORDER BY link")),
    ("How many firewall rules does db1 have?",
     "MATCH (:Host {name: 'db1'})-[:PROTECTED_BY]->(r:FirewallRule {kind: 'rule'}) RETURN count(r) AS n"),
    ("Is the flow 'hq-pc -> db1 icmp' allowed?",
     "MATCH (f:Flow {id: 'hq-pc -> db1 icmp'}) RETURN f.allowed AS allowed"),
    ("Alarms are on interfaces core1:eth2 and dc:eth1. Which router do they share?",
     ("MATCH (i:Interface)<-[:HAS_INTERFACE]-(r:Router) WHERE i.id IN ['core1:eth2', 'dc:eth1'] "
     "OPTIONAL MATCH (i)-[:CONNECTED_TO]-(:Interface)<-[:HAS_INTERFACE]-(n:Router) "
     "RETURN i.id AS interface, r.name AS owner, collect(DISTINCT n.name) AS neighbours")),
]

GUIDANCE = """\
Rules
- Output exactly ONE read-only Cypher query in a ```cypher code block. Never write (no CREATE, MERGE,
  DELETE, SET, REMOVE, DROP, LOAD CSV, CALL). Use RETURN with readable aliases and ORDER BY.
- Use only labels, relationship types and properties in the schema. Names are lower case
  ('core1', 'hq-pc', 'db1'). Flow ids look like 'hq-pc -> web1 tcp/443'; services are 'tcp/443', 'icmp'.
- Return canonical strings the answer needs: host/router names, flow ids, interface ids 'dev:if',
  a link as 'devA:ifA <-> devB:ifB' (ends sorted), bare IPs (no /mask) for addresses.
- Hypothetical failures (a router or link goes down): the graph is a snapshot with no simulation.
  Approximate: flows that lose connectivity are those whose every path uses the failed router
  (see the every-path rule), also restrict to allowed: true. A host whose only gateway is the failed
  router is cut off.
- Alarm root cause: find the router or link that explains all the alarmed elements (common
  neighbour or shared link) and return it.
- If the question cannot be answered from this graph at all (e.g. CPU load, bandwidth, vendors,
  future events), reply with the single line: UNANSWERABLE: <reason>"""

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:cypher|neo4j|cql)?[ \t]*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_UNANSWERABLE = re.compile(r"^\s*UNANSWERABLE\b[:\s-]*(.*)", re.IGNORECASE | re.DOTALL)
_STRING = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_SUBQUERY = re.compile(r"\bCALL\s*(?:\([^)]*\))?\s*\{", re.IGNORECASE)
_PROPERTY = re.compile(r"\.\s*[A-Za-z_]\w*")
_STARTS = ("MATCH", "OPTIONAL", "WITH", "UNWIND", "RETURN", "CALL", "CREATE", "MERGE", "DELETE", "DETACH",
           "SET", "REMOVE", "DROP", "LOAD", "USE", "EXPLAIN", "PROFILE")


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


def check_read_only(cypher: str) -> str | None:
    """None if the query is a single read-only statement, else the reason it is refused."""
    if not cypher.strip():
        return "empty query"
    code = _COMMENT.sub(" ", cypher)
    code = _STRING.sub("''", code)          # literals and `quoted identifiers` cannot hold clauses
    code = _PROPERTY.sub(" ", code)          # n.created / n.set are property names, not clauses
    code = _SUBQUERY.sub(" ", code)          # CALL { ... } / CALL (x) { ... } is a read subquery
    if ";" in code.strip().rstrip(";"):
        return "multiple statements are not allowed"
    for word in re.findall(r"[A-Za-z_]\w*", code):
        if word.upper() in FORBIDDEN:
            return f"forbidden clause {word.upper()}: only read-only queries are allowed"
    if not re.search(r"\bRETURN\b", code, re.IGNORECASE):
        return "query has no RETURN"
    return None


def _plain(v: Any) -> Any:
    if hasattr(v, "items") and hasattr(v, "labels"):       # Node
        return {"labels": sorted(v.labels), **dict(v.items())}
    if hasattr(v, "items") and hasattr(v, "type"):         # Relationship
        return {"type": v.type, **dict(v.items())}
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def run_read_only(driver: Driver, cypher: str, timeout: float = QUERY_TIMEOUT_S,
                  limit: int = ROW_LIMIT) -> list[dict[str, Any]]:
    """Guard, then run in a read transaction with a timeout and at most ``limit`` rows.

    Raises ``PermissionError`` for a refused query and ``Neo4jError`` for server-side errors."""
    reason = check_read_only(cypher)
    if reason:
        raise PermissionError(reason)

    def work(tx: Any) -> list[dict[str, Any]]:
        return [{k: _plain(v) for k, v in rec.items()} for rec in islice(tx.run(cypher, timeout=timeout), limit)]

    with driver.session(default_access_mode="r") as session:
        return session.execute_read(work)


def _few_shot() -> str:
    return "\n".join(f"// {q}\n{c}\n" for q, c in [*EXAMPLE_QUERIES, *EXTRA_EXAMPLES])


SYSTEM_PROMPT = f"{SCHEMA_TEXT}\nMore examples\n{_few_shot()}\n{GUIDANCE}"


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
            return Answer(text=f"Cannot be answered from the graph: {unanswerable}", abstained=True)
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
