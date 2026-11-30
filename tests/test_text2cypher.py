"""Text-to-Cypher: pure guard/extraction tests, read-only Neo4j tests, one end-to-end LLM test."""

from __future__ import annotations

import pytest

from netkg import graph as G
from netkg import text2cypher as T

WRITES = [
    "CREATE (n:Router {name: 'x'}) RETURN n",
    "MATCH (n) MERGE (m:Host {name: 'x'}) RETURN m",
    "MATCH (n:Router) DELETE n RETURN 1",
    "MATCH (n:Router) DETACH DELETE n",
    "MATCH (n:Router) SET n.name = 'x' RETURN n",
    "MATCH (n:Router) REMOVE n.name RETURN n",
    "DROP CONSTRAINT router_name",
    "LOAD CSV FROM 'file:///x.csv' AS r RETURN r",
    "CALL dbms.security.listUsers() YIELD username RETURN username",
    "CALL apoc.periodic.iterate('MATCH (n) RETURN n', 'DELETE n', {}) YIELD batches RETURN batches",
    "match (n:Router) set n.x = 1 return n",
    "MATCH (n) RETURN n; MATCH (m) DELETE m",
    "MATCH (n:Router) FOREACH (x IN [1] | SET n.y = x) RETURN n",
]
READS = [
    "MATCH (n:Router) RETURN n.name",
    "MATCH (a:Alarm) WHERE a.created > 5 RETURN a.created AS created",
    "MATCH (f:Flow) WHERE f.id = 'DELETE me' RETURN f.id",
    "MATCH (f:Flow {id: \"a; CREATE (x)\"}) RETURN f",
    "MATCH (n:Router) RETURN n.name // SET x\nORDER BY n.name",
    "MATCH (n:Router) RETURN n.set AS reset, n.merge AS merged",
    "MATCH (n:Router) RETURN n.name AS `delete`",
    "MATCH (n:Router) RETURN n.name;",
    "MATCH (n) CALL (n) { MATCH (n)-[:OSPF_ADJ]->(m) RETURN count(m) AS c } RETURN n.name, c",
]


@pytest.mark.parametrize("cypher", WRITES)
def test_guard_rejects_writes(cypher):
    assert T.check_read_only(cypher) is not None


@pytest.mark.parametrize("cypher", READS)
def test_guard_accepts_reads(cypher):
    assert T.check_read_only(cypher) is None


def test_guard_rejects_empty_and_returnless():
    assert T.check_read_only("  ")
    assert T.check_read_only("MATCH (n:Router)")


def test_extract_cypher_variants():
    q = "MATCH (r:Router) RETURN r.name"
    assert T.extract_cypher(f"```cypher\n{q};\n```") == q
    assert T.extract_cypher(f"<think>use ```MATCH``` hmm</think>\nHere:\n```\n{q}\n```\nDone") == q
    assert T.extract_cypher(f"Sure, here it is.\n{q}") == q
    assert T.extract_cypher(q) == q
    assert T.extract_cypher("") == ""


class FakeLLM:
    """Scripted replies; mimics LLM.invoke without Ollama."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

        class U:
            def as_dict(self_):
                return {}
        self.usage = U()

    def invoke(self, messages, model=None):
        self.calls += 1

        class M:
            content = self.replies.pop(0)
        return M()


class FakeDriver:
    def __init__(self, results):
        self.results = list(results)

    def session(self, **_):
        outer = self

        class S:
            def __enter__(self_):
                return self_

            def __exit__(self_, *a):
                return False

            def execute_read(self_, work):
                r = outer.results.pop(0)
                if isinstance(r, Exception):
                    raise r
                return r
        return S()


def test_unanswerable_abstains_without_query():
    t = T.Text2Cypher(llm=FakeLLM(["UNANSWERABLE: no CPU data"]), driver=FakeDriver([]))
    a = t.answer("What is the CPU load of core1?")
    assert a.abstained and not a.citations


def test_repair_loop_feeds_back_rejection_then_answers():
    good = "MATCH (r:Router) RETURN r.name AS router"
    llm = FakeLLM(["```cypher\nMATCH (n) DELETE n\n```", f"```cypher\n{good}\n```",
                   '{"entities": ["core1"], "boolean": null, "text": "core1", "abstained": false}'])
    t = T.Text2Cypher(llm=llm, driver=FakeDriver([[{"router": "core1"}]]))
    a = t.answer("Which routers exist?")
    assert t.last["retries"] == 1 and a.entities == ["core1"] and a.citations == [f"cypher:{good}"]


def test_retries_are_bounded():
    bad = "```cypher\nMATCH (n) SET n.x = 1 RETURN n\n```"
    llm = FakeLLM([bad, bad, bad, '{"entities": [], "abstained": true, "text": "?"}'])
    t = T.Text2Cypher(llm=llm, driver=FakeDriver([]), max_retries=2)
    a = t.answer("x")
    assert t.last["retries"] == 2 and llm.calls == 4 and a.abstained


neo4j = pytest.mark.skipif(not G.neo4j_available(), reason="Neo4j not reachable")


@pytest.fixture(scope="module")
def driver():
    with G.get_driver() as d:
        yield d


@pytest.mark.neo4j
@neo4j
@pytest.mark.parametrize("question,cypher", G.EXAMPLE_QUERIES + T.EXTRA_EXAMPLES)
def test_example_queries_run_through_executor(driver, question, cypher):
    assert T.check_read_only(cypher) is None
    assert T.run_read_only(driver, cypher) is not None


@pytest.mark.neo4j
@neo4j
def test_write_query_refused_and_graph_unchanged(driver):
    before = driver.execute_query("MATCH (n) RETURN count(n) AS c")[0][0]["c"]
    with pytest.raises(PermissionError):
        T.run_read_only(driver, "CREATE (:Router {name: 'evil'}) RETURN 1")
    after = driver.execute_query("MATCH (n) RETURN count(n) AS c")[0][0]["c"]
    assert before == after


@pytest.mark.neo4j
@neo4j
def test_row_limit(driver):
    rows = T.run_read_only(driver, "MATCH (f:Flow) RETURN f.id AS id", limit=3)
    assert len(rows) == 3


def _ollama_up() -> bool:
    try:
        import httpx

        from netkg.copilot import OLLAMA_URL
        models = {m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3).json()["models"]}
        from netkg.copilot import DEFAULT_MODEL
        return DEFAULT_MODEL in models
    except Exception:  # noqa: BLE001 - any failure means "skip"
        return False


@pytest.mark.llm
@pytest.mark.neo4j
@pytest.mark.skipif(not (G.neo4j_available() and _ollama_up()), reason="Neo4j or Ollama not available")
def test_end_to_end_answer():
    t = T.Text2Cypher()
    a = t.answer("Which routers are OSPF neighbours of core1?")
    assert a.citations and a.citations[0].startswith("cypher:")
    assert "core2" in " ".join(a.entities + [a.text]).lower()
