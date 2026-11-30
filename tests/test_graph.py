"""Graph load: needs the Neo4j container and a generated data/facts.json."""

from __future__ import annotations

import pytest

from netkg import graph as G

pytestmark = [
    pytest.mark.neo4j,
    pytest.mark.skipif(not G.neo4j_available(), reason="Neo4j not reachable"),
    pytest.mark.skipif(not G.FACTS_PATH.exists(), reason="run `python -m netkg.facts` first"),
]


@pytest.fixture(scope="module")
def driver():
    with G.get_driver() as d:
        G.load_graph(G.load_facts(), d)
        yield d


def scalar(driver, cypher: str):
    records, _, _ = driver.execute_query(cypher)
    return records[0][0]


def test_node_counts(driver):
    assert scalar(driver, "MATCH (n:Router) RETURN count(n)") == 6
    assert scalar(driver, "MATCH (n:Host) RETURN count(n)") == 6


def test_connected_to_counts(driver):
    assert scalar(driver, "MATCH (:Router)-[:HAS_INTERFACE]->(:Interface)-[c:CONNECTED_TO]-"
                          "(:Interface)<-[:HAS_INTERFACE]-(:Router) RETURN count(DISTINCT c)") == 8
    assert scalar(driver, "MATCH (:Router)-[:HAS_INTERFACE]->(:Interface)-[c:CONNECTED_TO]-"
                          "(:Interface)<-[:HAS_INTERFACE]-(:Host) RETURN count(DISTINCT c)") == 6


def test_every_flow_has_src_and_dst(driver):
    assert scalar(driver, "MATCH (f:Flow) RETURN count(f)") > 0
    assert scalar(driver, "MATCH (f:Flow) WHERE NOT (f)-[:SRC]->(:Host) OR NOT (f)-[:DST]->(:Host) "
                          "RETURN count(f)") == 0
    assert scalar(driver, "MATCH (f:Flow {id: 'hq-pc -> web1 tcp/443'}) RETURN f.allowed") is True


def test_routes_resolve(driver):
    assert scalar(driver, "MATCH (:Router)-[r:ROUTE]->(:Router) RETURN count(r)") > 0
    assert scalar(driver, "MATCH (:Router)-[r:ROUTE]->(:Subnet) RETURN count(r)") > 0


def test_reload_is_idempotent_and_keeps_doc_and_alarm(driver):
    driver.execute_query("MERGE (:Doc {id: 'keep-doc'}) MERGE (:Alarm {id: 'keep-alarm'})")
    before = (scalar(driver, "MATCH (n) RETURN count(n)"), scalar(driver, "MATCH ()-[r]->() RETURN count(r)"))
    G.load_graph(G.load_facts(), driver)
    after = (scalar(driver, "MATCH (n) RETURN count(n)"), scalar(driver, "MATCH ()-[r]->() RETURN count(r)"))
    assert before == after
    assert scalar(driver, "MATCH (n) WHERE n.id IN ['keep-doc', 'keep-alarm'] RETURN count(n)") == 2
    G.wipe_graph(driver, alarms=True)
    assert scalar(driver, "MATCH (n:Alarm {id: 'keep-alarm'}) RETURN count(n)") == 0
    driver.execute_query("MATCH (d:Doc {id: 'keep-doc'}) DELETE d")
    G.load_graph(G.load_facts(), driver)


def test_ecmp_flow_has_both_core_paths(driver):
    rows, _, _ = driver.execute_query(
        "MATCH (f:Flow)-[v:VIA]->(r:Router) WHERE f.n_paths > 1 AND f.id STARTS WITH 'hq-pc -> db1' "
        "RETURN DISTINCT r.name AS r")
    assert {"core1", "core2"} <= {x["r"] for x in rows}
    assert scalar(driver, "MATCH (f:Flow) WHERE f.n_paths > 1 RETURN count(f)") > 0


def test_firewall_rule_kind(driver):
    assert scalar(driver, "MATCH (:Host {name: 'web1'})-[:PROTECTED_BY]->(r:FirewallRule {kind: 'rule'}) "
                          "RETURN count(r)") == 5
    assert scalar(driver, "MATCH (:Host {name: 'web1'})-[:PROTECTED_BY]->(r:FirewallRule {kind: 'policy'}) "
                          "RETURN count(r)") == 1


def test_constraints_exist(driver):
    records, _, _ = driver.execute_query("SHOW CONSTRAINTS YIELD labelsOrTypes RETURN labelsOrTypes")
    labels = {r[0][0] for r in records}
    assert set(G.CONSTRAINTS) <= labels


@pytest.mark.parametrize("question,cypher", G.EXAMPLE_QUERIES, ids=[q for q, _ in G.EXAMPLE_QUERIES])
def test_example_queries_return_rows(driver, question, cypher):
    records, _, _ = driver.execute_query(cypher)
    assert records, question
    assert cypher in G.SCHEMA_TEXT


def test_schema_text_names_match_facts():
    """The names listed for the LLMs must be exactly the ones in the network."""
    facts = G.load_facts()
    text = G.SCHEMA_TEXT
    for key, field in [("routers", "routers"), ("hosts", "hosts"), ("zones", "zones")]:
        line = next(ln for ln in text.splitlines() if ln.strip().startswith(f"{field}:"))
        listed = [x.strip() for x in line.split(":", 1)[1].split(",")]
        assert listed == sorted(x["name"] for x in facts[key]), key
