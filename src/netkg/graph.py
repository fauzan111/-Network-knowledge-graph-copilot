"""Load ``facts.json`` into Neo4j following the contract-2 graph schema.

The graph is derived data: it can always be rebuilt from the facts, so ``load_graph`` wipes and
rebuilds by default instead of attempting incremental updates.  All writes are parameterized
``UNWIND`` batches (no string-built Cypher), constraints are created first so every ``MERGE``
is index-backed.
"""

from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTS_PATH = REPO_ROOT / "data" / "facts.json"

# label -> unique property.  Doc is created by the RAG module; Alarm by alarm ingestion.
CONSTRAINTS: dict[str, str] = {
    "Router": "name", "Host": "name", "Interface": "id", "Subnet": "cidr", "Zone": "name",
    "Service": "id", "FirewallRule": "id", "Policy": "id", "BusinessService": "name",
    "Flow": "id", "Alarm": "id",
}

# Few-shot patterns, verified against the loaded graph by tests/test_graph.py (run with EXAMPLE_BINDINGS).
# They use $parameters instead of real names, so no example is a worked solution to a benchmark
# question (tests/test_contamination.py enforces that no example hard-codes a network name).
EXAMPLE_QUERIES: list[tuple[str, str]] = [
    ("Who can reach host $host on service $service?",
     ("MATCH (f:Flow {service: $service, allowed: true})-[:DST]->(:Host {name: $host}) "
      "MATCH (f)-[:SRC]->(s:Host) RETURN s.name AS host ORDER BY host")),
    ("Which routers appear on any forward path of the flow $flow?",
     "MATCH (:Flow {id: $flow})-[:VIA]->(r:Router) RETURN DISTINCT r.name AS router ORDER BY router"),
    ("Which routers are OSPF neighbours of router $router?",
     ("MATCH (:Router {name: $router})-[:OSPF_ADJ {status: 'ESTABLISHED'}]->(n:Router) "
      "RETURN n.name AS router ORDER BY router")),
    ("Which firewall rules protect host $host, in order?",
     ("MATCH (:Host {name: $host})-[:PROTECTED_BY]->(r:FirewallRule) "
      "RETURN r.index AS idx, r.kind AS kind, r.action AS action, r.src AS src, r.proto AS proto, "
      "r.dport AS dport ORDER BY idx")),
    ("Which policies constrain host $host?",
     "MATCH (p:Policy)-[:CONSTRAINS]->(:Host {name: $host}) RETURN p.id AS id, p.kind AS kind ORDER BY id"),
    ("Which hosts are in zone $zone, counting zones nested inside it?",
     ("MATCH (h:Host)-[:HAS_INTERFACE]->(:Interface)-[:IN_SUBNET]->(:Subnet)-[:PART_OF]->(:Zone {name: $zone}) "
      "RETURN DISTINCT h.name AS host ORDER BY host")),
]
# One binding that makes every example return rows (tests only; prompts show the $parameters).
EXAMPLE_BINDINGS: dict[str, str] = {
    "host": "db1", "service": "tcp/5432", "flow": "hq-pc -> db1 tcp/5432", "router": "core1", "zone": "datacenter",
}

SCHEMA_TEXT = """\
Graph schema (Neo4j, Cypher). Names are unique per label.

Nodes
  (:Router {name, loopback, router_id})
  (:Host {name, address, gateway, zone, firewall})
      zone = the host's most specific zone only. Zones nest (e.g. web and db are inside datacenter,
      everything is inside internal): to find the hosts in a zone, go through
      HAS_INTERFACE/IN_SUBNET/PART_OF, not Host.zone
  (:Interface {id: "device:if", name, device, address, kind: p2p|lan|loopback|host, zone, ospf_cost, ospf_passive})
  (:Subnet {cidr})  (:Zone {name, cidr})  (:Service {id: "host:proto/port", proto, port})
  (:FirewallRule {id: "host#index", host, index, kind: rule|policy, action: ACCEPT|DROP, src, dst, proto, dport, sport, line})
      evaluated by ascending index; the last entry of a host has kind='policy' (its chain default,
      src 0.0.0.0/0). To count a host's rules, count only kind='rule'.
  (:Policy {id, kind: deny|only|require, description, ports})
  (:BusinessService {id, name, ports})
  (:Flow {id: "<src> -> <dst> <service>", src, dst, service: "tcp/443"|"icmp", allowed, n_paths})
      allowed = request and reply both accepted by Batfish; a Flow exists for every host pair and service
  (:Alarm {id, type, severity, ts})

Relationships
  (Router|Host)-[:HAS_INTERFACE]->(Interface)
  (Interface)-[:CONNECTED_TO]->(Interface)     one per physical link; match it undirected
  (Interface)-[:IN_SUBNET]->(Subnet)-[:PART_OF]->(Zone)     a subnet is PART_OF every zone containing it
  (Host)-[:RUNS]->(Service)
  (Host)-[:PROTECTED_BY]->(FirewallRule)
  (Router)-[:OSPF_ADJ {status, interface, peer_interface}]->(Router)     both directions exist
  (Router)-[:ROUTE {network, protocol, metric, next_hop_ip, interface}]->(Router|Subnet)
      next-hop router, or the connected subnet for connected routes
  (Policy)-[:CONSTRAINS {role: from|to}]->(Zone|Host)
  (BusinessService)-[:FROM]->(Host), (BusinessService)-[:TO]->(Host)
  (Flow)-[:SRC]->(Host), (Flow)-[:DST]->(Host), (Flow)-[:VIA {path, hop}]->(Router)
      VIA lists the routers on the forward path(s). With ECMP a flow has several paths: `path` numbers
      them (0, 1, ...) and `hop` is the position in that path (the source host is 0). A router is on
      "any" path if a VIA to it exists; it is on "every" path if its VIA `path` values cover all the
      flow's paths: count(DISTINCT v.path) = max over the flow's VIA of path + 1.
  (Alarm)-[:ON]->(Router|Interface|Host)

Example questions and Cypher ($name marks a value taken from the question: write the actual
value as a literal in your query)
""" + "\n".join(f"  // {q}\n  {c}\n" for q, c in EXAMPLE_QUERIES)


def get_driver() -> Driver:
    """Driver from the git-ignored .env (explicit path so it works from any cwd)."""
    load_dotenv(REPO_ROOT / ".env")
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    )


def neo4j_available() -> bool:
    """True if the configured Neo4j accepts connections (lets tests skip instead of fail)."""
    try:
        with get_driver() as d:
            d.verify_connectivity()
        return True
    except (Neo4jError, DriverError, OSError, KeyError):
        return False


def load_facts(path: Path = FACTS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text())


def _run(driver: Driver, cypher: str, **params: Any) -> None:
    driver.execute_query(cypher, parameters_=params)


def create_constraints(driver: Driver) -> None:
    for label, prop in CONSTRAINTS.items():
        _run(driver, f"CREATE CONSTRAINT {label.lower()}_{prop} IF NOT EXISTS "
                     f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE")


def wipe_graph(driver: Driver, alarms: bool = False) -> None:
    """Delete the facts graph but keep Doc nodes (expensive to re-embed) and, by default, Alarm
    nodes (live alarms must survive a reload).  Alarm relationships to rebuilt nodes are lost."""
    keep = ["Doc"] + ([] if alarms else ["Alarm"])
    _run(driver, "MATCH (n) WHERE none(l IN labels(n) WHERE l IN $keep) DETACH DELETE n", keep=keep)


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def load_graph(facts: dict[str, Any], driver: Driver, wipe: bool = True) -> None:
    """Build the graph from facts, first deleting the previous graph unless ``wipe`` is False."""
    create_constraints(driver)
    if wipe:
        wipe_graph(driver)

    ifaces = facts["interfaces"]
    router_names = {r["name"] for r in facts["routers"]}

    _run(driver, "UNWIND $rows AS r MERGE (n:Router {name: r.name}) SET n += r",
         rows=[_clean(r) for r in facts["routers"]])
    _run(driver, "UNWIND $rows AS r MERGE (n:Host {name: r.name}) SET n += r",
         rows=[_clean({k: v for k, v in h.items() if k != "services"}) for h in facts["hosts"]])
    _run(driver, "UNWIND $rows AS r MERGE (n:Zone {name: r.name}) SET n.cidr = r.cidr", rows=facts["zones"])

    rows = [{"id": f"{i['device']}:{i['name']}", "props": _clean({k: i[k] for k in (
        "name", "device", "address", "kind", "zone", "ospf_cost", "ospf_passive")}), "owner": i["device"],
        "cidr": i["network"], "is_router": i["device"] in router_names} for i in ifaces]
    _run(driver, """
        UNWIND $rows AS r
        MERGE (i:Interface {id: r.id}) SET i += r.props
        WITH r, i
        CALL (r, i) {
            WITH r, i WHERE r.is_router MATCH (o:Router {name: r.owner}) MERGE (o)-[:HAS_INTERFACE]->(i)
        }
        CALL (r, i) {
            WITH r, i WHERE NOT r.is_router MATCH (o:Host {name: r.owner}) MERGE (o)-[:HAS_INTERFACE]->(i)
        }
        MERGE (s:Subnet {cidr: r.cidr})
        MERGE (i)-[:IN_SUBNET]->(s)""", rows=rows)

    # A subnet belongs to every zone that contains it (zones nest: web is inside datacenter).
    zone_nets = {z["name"]: ipaddress.ip_network(z["cidr"]) for z in facts["zones"]}
    part_of = [{"cidr": c, "zone": z} for c in sorted({i["network"] for i in ifaces})
               for z, n in zone_nets.items() if ipaddress.ip_network(c).subnet_of(n)]
    _run(driver, "UNWIND $rows AS r MATCH (s:Subnet {cidr: r.cidr}), (z:Zone {name: r.zone}) "
                 "MERGE (s)-[:PART_OF]->(z)", rows=part_of)

    _run(driver, """
        UNWIND $rows AS r
        MATCH (a:Interface {id: r.a}), (b:Interface {id: r.b}) MERGE (a)-[:CONNECTED_TO]->(b)""",
         rows=[{"a": f"{x['a_device']}:{x['a_interface']}", "b": f"{x['b_device']}:{x['b_interface']}"}
               for x in facts["links"]])

    _run(driver, "UNWIND $rows AS r MATCH (h:Host {name: r.host}) "
                 "MERGE (s:Service {id: r.id}) SET s.proto = r.proto, s.port = r.port MERGE (h)-[:RUNS]->(s)",
         rows=[{"host": h["name"], "id": f"{h['name']}:{s['proto']}/{s['port']}", **s}
               for h in facts["hosts"] for s in h["services"]])

    _run(driver, "UNWIND $rows AS r MATCH (h:Host {name: r.host}) "
                 "MERGE (f:FirewallRule {id: r.id}) SET f += r.props MERGE (h)-[:PROTECTED_BY]->(f)",
         rows=[{"host": r["host"], "id": f"{r['host']}#{r['index']}", "props": _clean(r)}
               for r in facts["firewall_rules"]])

    _load_routing(driver, facts, router_names)
    _load_policies(driver, facts)
    _load_flows(driver, facts, router_names)
    verify_graph(driver, facts)


def _load_routing(driver: Driver, facts: dict[str, Any], router_names: set[str]) -> None:
    _run(driver, "UNWIND $rows AS r MATCH (a:Router {name: r.router}), (b:Router {name: r.peer_router}) "
                 "MERGE (a)-[o:OSPF_ADJ {interface: r.interface}]->(b) "
                 "SET o.status = r.status, o.peer_interface = r.peer_interface", rows=facts["ospf_sessions"])

    owner = {ipaddress.ip_interface(i["address"]).ip.compressed: i["device"] for i in facts["interfaces"]
             if i["device"] in router_names}
    via_router, connected = [], []
    for r in facts["routes"]:
        props = {"network": r["network"], "protocol": r["protocol"], "metric": r["metric"],
                 "next_hop_ip": r["next_hop_ip"], "interface": r["next_hop_interface"]}
        nh = owner.get(r["next_hop_ip"] or "")
        if nh:
            via_router.append({"router": r["router"], "target": nh, "props": _clean(props)})
        elif r["next_hop_ip"] is None:
            connected.append({"router": r["router"], "target": r["network"], "props": _clean(props)})
    # CREATE, not MERGE: ECMP gives several routes to the same network via the same router pair.
    _run(driver, "UNWIND $rows AS r MATCH (a:Router {name: r.router}), (b:Router {name: r.target}) "
                 "CREATE (a)-[x:ROUTE]->(b) SET x = r.props", rows=via_router)
    _run(driver, "UNWIND $rows AS r MATCH (a:Router {name: r.router}), (b:Subnet {cidr: r.target}) "
                 "CREATE (a)-[x:ROUTE]->(b) SET x = r.props", rows=connected)


def _load_policies(driver: Driver, facts: dict[str, Any]) -> None:
    _run(driver, "UNWIND $rows AS r MERGE (p:Policy {id: r.id}) "
                 "SET p.kind = r.kind, p.description = r.description, p.ports = r.ports",
         rows=facts["policies"])
    links = [{"id": p["id"], "name": n, "role": role}
             for p in facts["policies"] for role, names in (("from", p["from"]), ("to", p["to"])) for n in names]
    _run(driver, """
        UNWIND $rows AS r
        MATCH (p:Policy {id: r.id}) MATCH (t) WHERE (t:Zone OR t:Host) AND t.name = r.name
        MERGE (p)-[c:CONSTRAINS]->(t) SET c.role = r.role""", rows=links)
    _run(driver, """
        UNWIND $rows AS r
        MERGE (b:BusinessService {name: r.name}) SET b.id = r.id, b.ports = r.ports
        WITH b, r MATCH (s:Host {name: r.src}), (d:Host {name: r.dst})
        MERGE (b)-[:FROM]->(s) MERGE (b)-[:TO]->(d)""", rows=facts["business_services"])


def _load_flows(driver: Driver, facts: dict[str, Any], router_names: set[str]) -> None:
    flows, via = [], []
    for r in facts["reachability"]:
        fid = f"{r['src_host']} -> {r['dst_host']} {r['service']}"
        paths = r.get("paths") or ([r["path"]] if r["path"] else [])
        flows.append({"id": fid, "src": r["src_host"], "dst": r["dst_host"], "service": r["service"],
                      "allowed": r["allowed"], "n_paths": len(paths)})
        via += [{"id": fid, "router": d, "path": i, "hop": n}
                for i, p in enumerate(paths) for n, d in enumerate(p) if d in router_names]
    _run(driver, """
        UNWIND $rows AS r
        MERGE (f:Flow {id: r.id})
        SET f.src = r.src, f.dst = r.dst, f.service = r.service, f.allowed = r.allowed,
            f.n_paths = r.n_paths
        WITH f, r MATCH (s:Host {name: r.src}), (d:Host {name: r.dst})
        MERGE (f)-[:SRC]->(s) MERGE (f)-[:DST]->(d)""", rows=flows)
    _run(driver, "UNWIND $rows AS r MATCH (f:Flow {id: r.id}), (x:Router {name: r.router}) "
                 "MERGE (f)-[v:VIA {path: r.path, hop: r.hop}]->(x)", rows=via)


def expected_counts(facts: dict[str, Any]) -> dict[str, int]:
    """What the graph must contain, derived independently from the facts (label or rel type -> count)."""
    router_names = {r["name"] for r in facts["routers"]}
    owner = {ipaddress.ip_interface(i["address"]).ip.compressed for i in facts["interfaces"]
             if i["device"] in router_names}
    hops = 0
    for r in facts["reachability"]:
        paths = r.get("paths") or ([r["path"]] if r["path"] else [])
        hops += sum(d in router_names for p in paths for d in p)
    return {
        "Router": len(facts["routers"]), "Host": len(facts["hosts"]), "Interface": len(facts["interfaces"]),
        "Zone": len(facts["zones"]), "FirewallRule": len(facts["firewall_rules"]),
        "Policy": len(facts["policies"]), "BusinessService": len(facts["business_services"]),
        "Flow": len(facts["reachability"]), "CONNECTED_TO": len(facts["links"]),
        "OSPF_ADJ": len(facts["ospf_sessions"]), "VIA": hops, "SRC": len(facts["reachability"]),
        "DST": len(facts["reachability"]), "FROM": len(facts["business_services"]),
        "TO": len(facts["business_services"]),
        "ROUTE": sum(1 for r in facts["routes"] if r["next_hop_ip"] in owner or r["next_hop_ip"] is None),
    }


def verify_graph(driver: Driver, facts: dict[str, Any]) -> None:
    """Fail loudly if any batch silently dropped rows (a MATCH that finds nothing writes nothing)."""
    nodes, rels = counts(driver)
    actual = {**nodes, **rels}
    bad = [f"{k}: expected {v}, got {actual.get(k, 0)}" for k, v in expected_counts(facts).items()
           if actual.get(k, 0) != v]
    if bad:
        raise RuntimeError("graph load does not match facts: " + "; ".join(bad))


def counts(driver: Driver) -> tuple[dict[str, int], dict[str, int]]:
    """Node counts by label and relationship counts by type."""
    nodes, _, _ = driver.execute_query("MATCH (n) RETURN labels(n)[0] AS k, count(*) AS c ORDER BY k")
    rels, _, _ = driver.execute_query("MATCH ()-[r]->() RETURN type(r) AS k, count(*) AS c ORDER BY k")
    return {r["k"]: r["c"] for r in nodes}, {r["k"]: r["c"] for r in rels}


def main() -> None:
    with get_driver() as driver:
        load_graph(load_facts(), driver)
        nodes, rels = counts(driver)
    print("nodes:", json.dumps(nodes))
    print("relationships:", json.dumps(rels))


if __name__ == "__main__":
    main()
