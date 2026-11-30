"""Tool tests: pure unit tests plus checks against the live graph (and data/facts.json)."""

from __future__ import annotations

import json

import pytest

from netkg import graph as G
from netkg import tools as T

needs_graph = [
    pytest.mark.neo4j,
    pytest.mark.skipif(not G.neo4j_available(), reason="Neo4j not reachable"),
    pytest.mark.skipif(not G.FACTS_PATH.exists(), reason="run `python -m netkg.facts` first"),
]


# ---- pure unit tests -------------------------------------------------------------------------
def test_parse_alarms():
    text = ("- 2026-11-29T03:14:31Z ospf-neighbor-down on core1:eth3\n"
            "- 2026-11-29T03:14:05Z interface-down on core2:eth3\n"
            "- 2026-11-29T04:05:49Z service-probe-failed on web1 service=hq-web-https\n"
            "Identify the failed element on the left.")
    got = T.parse_alarms(text)
    assert [(a["type"], a["device"], a["interface"], a["service"]) for a in got] == [
        ("ospf-neighbor-down", "core1", "eth3", None),
        ("interface-down", "core2", "eth3", None),
        ("service-probe-failed", "web1", None, "hq-web-https"),
    ]


@pytest.mark.parametrize("query", [
    "MATCH (n) DETACH DELETE n", "CREATE (:Router {name:'x'})", "MATCH (n) SET n.x = 1 RETURN n",
    "MERGE (r:Router {name:'a'}) RETURN r", "MATCH (n) REMOVE n.name RETURN n", "CALL db.labels()",
    "LOAD CSV FROM 'file:///x' AS r RETURN r", "MATCH (n) RETURN n; MATCH (m) RETURN m",
])
def test_cypher_guard_refuses_writes(query):
    with pytest.raises(T.ToolError):
        T.check_read_only(query)


def test_cypher_guard_ignores_keywords_in_strings():
    T.check_read_only("MATCH (f:FirewallRule) WHERE f.line CONTAINS 'SET' RETURN f.id LIMIT 3")


def test_run_tool_reports_errors():
    assert "error" in T.run_tool("nope", {})
    assert "error" in T.run_tool("paths", {"src": "hq-pc"})  # missing arg
    assert "error" in T.run_tool("cypher", {"query": "MATCH (n) DELETE n"})


def test_norm_service():
    assert T.norm_service("443") == "tcp/443"
    assert T.norm_service("SSH") == "tcp/22"
    with pytest.raises(T.ToolError):
        T.norm_service("bogus")


# ---- live graph ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model():
    return T.get_model()


@pytest.mark.parametrize("_", [None])
class TestLive:
    pytestmark = needs_graph

    def test_paths_ecmp(self, _):
        r = T.paths("hq-pc", "db1")
        assert sorted(r["paths"]) == ["hq-pc -> hq -> core1 -> dc -> db1", "hq-pc -> hq -> core2 -> dc -> db1"]
        assert r["ospf_cost"] == 20

    def test_blast_dc_breaks_everything_to_web1_db1(self, _):
        r = T.blast_radius(["dc"], [], "all")
        flows = [f for f in T.get_model().flows.values() if f["allowed"] and f["dst"] in ("web1", "db1")]
        assert flows and {f"{f['src']} -> {f['dst']} {f['service']}" for f in flows} <= set(r["entities"])
        assert set(r["hosts_unreachable"]) == {"web1", "db1"}

    def test_blast_core1_ecmp_keeps_services(self, _):
        r = T.blast_radius(["core1"], [], "service")
        assert r["entities"] == [] and r["routers_isolated"] == []

    def test_blast_guest_uplink_isolates_guest(self, _):
        r = T.blast_radius([], ["core2:eth5 <-> guest:eth1"], "icmp")
        assert r["routers_isolated"] == ["guest"] and "guest-pc" in r["hosts_unreachable"]
        assert T.blast_radius([], ["core2-guest"], "icmp")["entities"] == r["entities"]

    def test_blast_double_core_failure_business(self, _):
        r = T.blast_radius(["core1", "core2"], [], "business")
        assert r["entities"]  # dc is cut off from hq

    def test_correlate_dead_router_ranks_first(self, _):
        alarms = [{"type": t, "device": d, "interface": "eth3"}
                  for d in ("core1", "core2") for t in ("interface-down", "ospf-neighbor-down")]
        r = T.correlate_alarms(alarms)
        assert r["best"] == ["branch"] and r["exact"]

    def test_correlate_dead_link(self, _):
        alarms = [{"type": t, "device": d, "interface": i}
                  for d, i in (("core1", "eth2"), ("hq", "eth1")) for t in ("interface-down", "ospf-neighbor-down")]
        assert T.correlate_alarms(alarms)["best"] == ["core1:eth2 <-> hq:eth1"]

    def test_correlate_probe_only_blames_host(self, _):
        r = T.correlate_alarms([{"type": "service-probe-failed", "device": "web1", "service": "hq-web-https"}])
        assert r["best"] == ["web1"]

    def test_correlate_text_input(self, _):
        txt = "- t1 interface-down on core2:eth5\n- t2 ospf-neighbor-down on core2:eth5"
        assert T.correlate_alarms(text=txt)["best"] == ["guest"]

    def test_cypher_read_and_write_refused(self, _):
        r = T.cypher("MATCH (r:Router) RETURN r.name AS n ORDER BY n")
        assert [x["n"] for x in r["rows"]] == ["branch", "core1", "core2", "dc", "guest", "hq"]
        with pytest.raises(T.ToolError):
            T.cypher("MATCH (n) DETACH DELETE n")

    def test_reachability_decided_by_rule(self, _):
        r = T.reachability("hq-pc", "web1", "tcp/443")
        assert r["allowed"] and r["decided_by"]["rule_index"] == 3
        r = T.reachability("guest-pc", "db1", "tcp/5432")
        assert not r["allowed"] and r["decided_by"]["action"] == "DROP"

    def test_who_can_reach(self, _):
        assert T.who_can_reach("db1", "tcp/5432")["entities"] == ["web1"]

    def test_lookup(self, _):
        assert T.lookup("dc")["type"] == "router"
        assert T.lookup("dc:eth1")["connected_to"] in ("core1:eth4",)
        assert T.lookup("datacenter")["hosts"] == ["db1", "web1"]
        with pytest.raises(T.ToolError):
            T.lookup("nonexistent")

    def test_firewall_eval_matches_facts_reachability(self, _):
        """Firewall evaluation + routing agree with Batfish-derived allowed flags in facts.json."""
        facts = json.loads(G.FACTS_PATH.read_text())
        m = T.get_model()
        for r in facts["reachability"]:
            svc = r["service"]
            ev = T._eval_flow(m, r["src_host"], r["dst_host"], svc)["allowed"]
            assert ev == r["allowed"], r

    def test_paths_match_facts(self, _):
        facts = json.loads(G.FACTS_PATH.read_text())
        for r in facts["reachability"]:
            got = sorted(T.paths(r["src_host"], r["dst_host"])["paths"])
            want = sorted(" -> ".join(p) for p in (r.get("paths") or [r["path"]]))
            assert got == want, r
