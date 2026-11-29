"""Benchmark generator: questions with ground truth computed by Batfish (contract 3).

Design rules
------------
* Ground truth comes only from the *source* network (netchange topology, configs, invariants) and
  Batfish. It never reads ``data/facts.json`` or the Neo4j graph, so the benchmark stays
  independent of the system under test.
* Everything is deterministic: a fixed RNG seed, sorted entity lists, stable generation order.
* Failure what-ifs use ``fork_snapshot`` and exact per-flow checks (``Verifier.flow_ok``,
  bidirectional traceroute) rather than differential-reachability examples, which only return
  sample flows and not exact sets.

Semantics fixed here (and repeated in each question's ``why``)
--------------------------------------------------------------
* A *service flow* is ``(src host, dst host, "tcp/<port>")`` for every TCP port the destination
  actually listens on. It is *allowed* when the request is accepted and the reply returns.
* "What breaks" / "which flows are affected" means service flows allowed before and not allowed
  after the failure. Flows that were never allowed (for example guest to servers) cannot break.
* "Connectivity" phrasing adds ICMP between every ordered host pair: ``"<src> -> <dst> icmp"``.
* Business services are the ``require`` invariants; their canonical id is the invariant id.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from netchange.configs import NetworkState, load_state
from netchange.topology import Topology, load_topology
from netchange.verify import Verifier, load_invariants
from pydantic import BaseModel, Field

SEED = 20261129
SNAP_PREFIX = "kg-bench-"
DEFAULT_SOURCE = "../AI network-change assistant with pre-deployment verification/network"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = PROJECT_ROOT / "data" / "questions.jsonl"
CACHE_DIR = PROJECT_ROOT / "build" / "bench-cache"

Category = Literal["lookup", "path", "reachability", "policy", "blast_radius", "alarm_rca", "unanswerable"]
AnswerType = Literal["entities", "boolean", "number", "text"]

PORT_NAMES = {22: "SSH", 80: "HTTP", 443: "HTTPS", 5432: "PostgreSQL"}
Link = tuple[str, str, str, str]  # (dev_a, if_a, dev_b, if_b)


# --------------------------------------------------------------------------------------------
# Schema and canonical strings
# --------------------------------------------------------------------------------------------
class Scenario(BaseModel):
    """Failure hypothesis (blast radius) or the observed alarms (alarm RCA). ``{}`` otherwise."""

    fail_nodes: list[str] = Field(default_factory=list)
    fail_links: list[str] = Field(default_factory=list)  # canonical link strings
    alarms: list[dict[str, Any]] = Field(default_factory=list)


class Question(BaseModel):
    """One benchmark item, exactly the JSON shape of contract 3."""

    id: str
    category: Category
    question: str
    answer_type: AnswerType
    expected: list[Any]
    scenario: dict[str, Any]
    why: str


def canon_iface(device: str, interface: str) -> str:
    return f"{device}:{interface}"


def canon_link(a_dev: str, a_if: str, b_dev: str, b_if: str) -> str:
    """Link string with both ends sorted so the same link always has one spelling."""
    ends = sorted([canon_iface(a_dev, a_if), canon_iface(b_dev, b_if)])
    return f"{ends[0]} <-> {ends[1]}"


def canon_flow(src: str, dst: str, service: str) -> str:
    return f"{src} -> {dst} {service}"


def link_str(link: Link) -> str:
    return canon_link(*link)


def parse_link(text: str) -> Link:
    left, right = text.split(" <-> ")
    (da, ia), (db, ib) = left.split(":"), right.split(":")
    return da, ia, db, ib


# --------------------------------------------------------------------------------------------
# Alarm generator (pure: no Batfish)
# --------------------------------------------------------------------------------------------
def generate_alarms(
    topo: Topology,
    fail_nodes: Iterable[str],
    fail_links: Iterable[Link],
    broken_services: Iterable[tuple[str, str]],
    rng: random.Random,
    t0: datetime,
) -> list[dict[str, Any]]:
    """Alarms the failure would raise, shuffled and timestamped.

    A dead router raises nothing itself: its live neighbours report ``interface-down`` and
    ``ospf-neighbor-down`` on the interface facing it. A dead link is reported by both live
    ends. ``broken_services`` is ``[(business_service_id, target_host)]`` from Batfish.
    Interface alarms land first, OSPF a few seconds later, probes up to a minute later.
    """
    dead = set(fail_nodes)
    raised: set[tuple[str, str, str]] = set()  # (type-neutral) (device, interface, _)
    for ra, ia, rb, ib in topo.links:
        down_link = any(
            {(ra, ia), (rb, ib)} == {(x[0], x[1]), (x[2], x[3])} for x in fail_links
        )
        for dev, ifc, peer in ((ra, ia, rb), (rb, ib, ra)):
            peer_dead = peer in dead
            if dev in dead:
                continue
            if down_link or peer_dead:
                raised.add((dev, ifc, ""))
    items: list[dict[str, Any]] = []
    for dev, ifc, _ in sorted(raised):
        items.append({"type": "interface-down", "device": dev, "interface": ifc, "_lo": 0, "_hi": 8})
        items.append({"type": "ospf-neighbor-down", "device": dev, "interface": ifc, "_lo": 2, "_hi": 45})
    for service, host in sorted(broken_services):
        items.append({"type": "service-probe-failed", "device": host, "service": service, "_lo": 20, "_hi": 90})
    rng.shuffle(items)
    alarms = []
    for n, it in enumerate(items, 1):
        ts = t0 + timedelta(seconds=rng.randint(it.pop("_lo"), it.pop("_hi")))
        alarms.append({"id": f"alm-{n:03d}", **it, "ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ")})
    return alarms


def format_alarms(alarms: list[dict[str, Any]]) -> str:
    lines = []
    for a in alarms:
        where = a["device"] + (f":{a['interface']}" if a.get("interface") else "")
        extra = f" service={a['service']}" if a.get("service") else ""
        lines.append(f"- {a['ts']} {a['type']} on {where}{extra}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Batfish oracle
# --------------------------------------------------------------------------------------------
class Failure(BaseModel):
    """A what-if: dead routers, dead links, and firewall rules removed (host, rule text)."""

    nodes: tuple[str, ...] = ()
    links: tuple[str, ...] = ()
    fw_remove: tuple[tuple[str, str], ...] = ()

    model_config = {"frozen": True}

    def key(self) -> str:
        return json.dumps([self.nodes, self.links, self.fw_remove])


class Oracle:
    """Computes host-to-host ground truth on Batfish snapshots (base plus forked failures)."""

    def __init__(self, network_dir: Path) -> None:
        self.dir = network_dir
        self.topo = load_topology(network_dir)
        self.inv = load_invariants(network_dir)
        self.state = load_state(network_dir, self.topo)
        self.v = Verifier(self.topo, self.inv)
        self._snaps: dict[str, str] = {}
        self._matrix: dict[str, dict[tuple[str, str, str], bool]] = {}
        self._paths: dict[tuple[str, str, str, str], tuple[list[str], bool]] = {}

    # ---- structure ----------------------------------------------------------------------
    @property
    def hosts(self) -> list[str]:
        return sorted(self.topo.hosts)

    def service_flows(self) -> list[tuple[str, str, str]]:
        return [
            (s, d, f"tcp/{p}")
            for d in self.hosts
            for p in sorted(self.topo.hosts[d].listen)
            for s in self.hosts
            if s != d
        ]

    def icmp_flows(self) -> list[tuple[str, str, str]]:
        return [(s, d, "icmp") for s in self.hosts for d in self.hosts if s != d]

    # ---- snapshots ----------------------------------------------------------------------
    def _state_for(self, failure: Failure) -> NetworkState:
        state = self.state
        for host, rule in failure.fw_remove:
            text = state.get(host, "iptables.rules")
            if rule not in text:
                raise ValueError(f"rule not found on {host}: {rule}")
            state = state.with_file(host, "iptables.rules", text.replace(rule + "\n", "", 1))
        return state

    def snapshot(self, failure: Failure) -> str:
        key = failure.key()
        if key in self._snaps:
            return self._snaps[key]
        state = self._state_for(failure)
        base = self.v.load(state, f"{SNAP_PREFIX}{state.digest()}")
        if not failure.nodes and not failure.links:
            name = base
        else:
            from pybatfish.datamodel.primitives import Interface

            ifaces = []
            for text in failure.links:
                da, ia, db, ib = parse_link(text)
                ifaces += [Interface(da, ia), Interface(db, ib)]
            name = SNAP_PREFIX + hashlib.sha1((state.digest() + key).encode()).hexdigest()[:12]
            self.v.bf.fork_snapshot(
                base,
                name=name,
                overwrite=True,
                deactivate_nodes=list(failure.nodes) or None,
                deactivate_interfaces=ifaces or None,
            )
        self._snaps[key] = name
        return name

    # ---- reachability ---------------------------------------------------------------------
    def allowed(self, failure: Failure) -> dict[tuple[str, str, str], bool]:
        """Allowed status of every service flow and every ICMP pair under ``failure``.

        Results are cached on disk (build/, git-ignored) keyed by the config digest and the
        failure, because each matrix costs ~10 s of Batfish traceroutes.
        """
        key = failure.key()
        if key in self._matrix:
            return self._matrix[key]
        digest = self._state_for(failure).digest()
        cache_file = CACHE_DIR / f"matrix-{digest}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.json"
        if cache_file.exists():
            rows = json.loads(cache_file.read_text())
            self._matrix[key] = {(r[0], r[1], r[2]): r[3] for r in rows}
        else:
            snap = self.snapshot(failure)
            self._matrix[key] = {
                f: self.v.flow_ok(snap, f[0], f[1], f[2])[0] for f in self.service_flows() + self.icmp_flows()
            }
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps([[*f, v] for f, v in self._matrix[key].items()]))
        return self._matrix[key]

    def broken(self, failure: Failure, icmp: bool = False, base: Failure | None = None) -> list[str]:
        """Canonical flows allowed in ``base`` (default: healthy network) but not under ``failure``."""
        before = self.allowed(base or Failure())
        after = self.allowed(failure)
        return sorted(
            canon_flow(*f)
            for f in before
            if before[f] and not after[f] and (f[2] == "icmp") == icmp
        )

    def broken_business(self, failure: Failure) -> list[str]:
        """Business-service ids (require invariants) allowed in baseline and not under failure.

        Every require flow is also a service flow, so the cached matrix answers it.
        """
        before, after = self.allowed(Failure()), self.allowed(failure)
        out = []
        for rule in self.inv["require"]:
            f = (rule["from"], rule["to"], rule["ports"])
            if before[f] and not after[f]:
                out.append(rule["id"])
        return sorted(out)

    def can_reach(self, failure: Failure, src: str, dst: str, service: str) -> bool:
        return self.allowed(failure)[(src, dst, service)]

    # ---- paths ------------------------------------------------------------------------------
    def routers_on_paths(self, failure: Failure, src: str, dst: str) -> tuple[list[str], bool]:
        """Routers on ANY ECMP forward path src -> dst, and whether several traces exist.

        Uses the destination's first listening TCP port (or ICMP). The firewall may drop the
        flow at the destination, but the routers crossed before that are still the path.
        """
        from pybatfish.datamodel.flow import HeaderConstraints

        listen = sorted(self.topo.hosts[dst].listen)
        headers = (
            {"ipProtocols": ["tcp"], "dstPorts": str(listen[0])} if listen else {"ipProtocols": ["icmp"]}
        )
        snap = self.snapshot(failure)
        ans = (
            self.v.bf.q.bidirectionalTraceroute(
                startLocation=src,
                headers=HeaderConstraints(dstIps=self.topo.hosts[dst].ip, **headers),
            )
            .answer(snapshot=snap)
            .frame()
        )
        routers: set[str] = set()
        traces = 0
        for row in ans.itertuples():
            for tr in row.Forward_Traces:
                traces += 1
                routers |= {h.node for h in tr.hops if h.node in self.topo.routers}
        return sorted(routers), traces > 1


# --------------------------------------------------------------------------------------------
# Question builder
# --------------------------------------------------------------------------------------------
def svc_phrase(rng: random.Random, port: int) -> str:
    name = PORT_NAMES[port]
    return rng.choice([f"on {name}", f"on port {port}", f"on tcp/{port}", f"over {name} (port {port})"])


class Builder:
    def __init__(self, oracle: Oracle, seed: int = SEED) -> None:
        self.o = oracle
        self.topo = oracle.topo
        self.rng = random.Random(seed)
        self.items: list[Question] = []
        self.t0 = datetime(2026, 11, 29, 3, 14, 0, tzinfo=UTC)

    def add(self, category: Category, question: str, answer_type: AnswerType, expected: list[Any],
            why: str, scenario: dict[str, Any] | None = None) -> None:
        exp = sorted(expected) if answer_type == "entities" else list(expected)
        self.items.append(Question(id="", category=category, question=question, answer_type=answer_type,
                                   expected=exp, scenario=scenario or {}, why=why))

    def pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    # ---- lookup ---------------------------------------------------------------------------
    def lookup(self) -> None:
        t, o = self.topo, self.o
        why = "From topology.yml of the source network. Address answers are bare IPs without prefix length."

        def zone_hosts(zone: str) -> list[str]:
            return o.v.hosts_in(zone)

        for zone, label in (("datacenter", "datacenter zone"), ("guest-wifi", "guest Wi-Fi zone"),
                            ("mgmt", "management zone")):
            q = self.pick([f"Which hosts are in the {label}?", f"List the hosts that sit in the {label}.",
                           f"What hosts belong to the {label}?"])
            self.add("lookup", q, "entities", zone_hosts(zone), f"{why} Hosts whose IP is inside zone {zone}.")
        for host in ("db1", "web1"):
            q = self.pick([f"What services does {host} run?", f"Which TCP ports is {host} listening on?",
                           f"List the services exposed by {host}."])
            self.add("lookup", q, "entities", [f"tcp/{p}" for p in t.hosts[host].listen],
                     f"{why} `listen` ports of {host}, canonical tcp/<port>.")
        for router in ("core1", "dc", "guest"):
            nbrs = sorted({i.peer for i in t.routers[router].interfaces.values() if i.peer})
            q = self.pick([f"Which routers is {router} directly connected to?",
                           f"What are the direct neighbours of {router}?",
                           f"Which routers have a point-to-point link to {router}?"])
            self.add("lookup", q, "entities", nbrs, f"{why} Peers of {router}'s point-to-point interfaces.")
        self.add("lookup", self.pick(["What is web1's default gateway?", "What is the IP address of web1's gateway?"]),
                 "text", [t.gateway("web1")], f"{why} Address of the router interface the host is attached to.")
        self.add("lookup", self.pick(["Which router is hq-pc attached to?", "Which router does hq-pc connect to?"]),
                 "entities", [t.hosts["hq-pc"].router], why)
        self.add("lookup", "What is the IP address of db1?", "text", [t.hosts["db1"].ip], why)
        self.add("lookup", "What is the loopback address of core1?", "text",
                 [t.routers["core1"].loopback.split("/")[0]], why)
        self.add("lookup", self.pick(["Which interface on core1 faces dc?", "Which core1 interface connects to dc?"]),
                 "entities", [canon_iface("core1", i) for i, x in t.routers["core1"].interfaces.items() if x.peer == "dc"],
                 why)
        self.add("lookup", "How many routers are in the network?", "number", [len(t.routers)], why)
        self.add("lookup", "How many point-to-point links connect the routers?", "number", [len(t.links)], why)
        self.add("lookup", "Which hosts have a host firewall?", "entities",
                 [h for h, x in t.hosts.items() if x.firewall], why)

    # ---- path -----------------------------------------------------------------------------
    def path(self) -> None:
        o = self.o
        base = Failure()
        for src, dst in (("branch-pc", "web1"), ("hq-pc", "db1"), ("guest-pc", "web1"), ("mgmt-pc", "db1"),
                         ("web1", "db1"), ("hq-pc", "branch-pc"), ("branch-pc", "guest-pc"), ("db1", "hq-pc")):
            routers, multi = o.routers_on_paths(base, src, dst)
            q = self.pick([f"Which routers does traffic from {src} to {dst} cross?",
                           f"List every router on the path from {src} to {dst}.",
                           f"Through which routers does a packet from {src} to {dst} travel?"])
            why = ("Batfish bidirectional traceroute on the healthy network; routers on ANY forward ECMP path."
                   + (" Multipath: several equal-cost traces exist, all routers on any of them are listed." if multi else ""))
            self.add("path", q, "entities", routers, why)
        for src, dst, via in (("hq-pc", "db1", "core2"), ("branch-pc", "web1", "core1"),
                              ("hq-pc", "web1", "guest"), ("guest-pc", "db1", "core2"), ("mgmt-pc", "web1", "dc")):
            routers, multi = o.routers_on_paths(base, src, dst)
            q = self.pick([f"Is the path from {src} to {dst} through {via}?",
                           f"Can traffic from {src} to {dst} pass through {via}?",
                           f"Does traffic from {src} to {dst} ever cross {via}?"])
            self.add("path", q, "boolean", [via in routers],
                     "Batfish traceroute on the healthy network; true when the router is on ANY forward ECMP path"
                     + (" (multipath present)." if multi else "."))
        for src, dst, node in (("branch-pc", "web1", "core1"), ("hq-pc", "db1", "core2")):
            fail = Failure(nodes=(node,))
            routers, multi = o.routers_on_paths(fail, src, dst)
            self.add("path", f"If {node} fails, which routers does traffic from {src} to {dst} cross?", "entities",
                     routers, f"Batfish traceroute on a snapshot with {node} deactivated; routers on any path.",
                     {"fail_nodes": [node], "fail_links": [], "alarms": []})
        link = ("core1", "eth4", "dc", "eth1")
        fail = Failure(links=(link_str(link),))
        routers, _ = o.routers_on_paths(fail, "mgmt-pc", "web1")
        self.add("path", "With the link between core1 and dc down, which routers does traffic from mgmt-pc to web1 cross?",
                 "entities", routers, "Batfish traceroute on a snapshot with both ends of the link deactivated.",
                 {"fail_nodes": [], "fail_links": [link_str(link)], "alarms": []})

    # ---- reachability ---------------------------------------------------------------------
    def reachability(self) -> None:
        o, base = self.o, Failure()
        why = (
            "Allowed = Batfish bidirectional traceroute with the default ephemeral source port is accepted both "
            "ways (request and reply) on the healthy network. A source port of 5432 is not tried, so the "
            "stateless --sport 5432 return rule on web1 does not make db1 -> web1 count as allowed."
        )
        for src, dst, port in (("guest-pc", "web1", 443), ("hq-pc", "web1", 443), ("branch-pc", "db1", 5432),
                               ("web1", "db1", 5432), ("mgmt-pc", "db1", 22), ("hq-pc", "web1", 22),
                               ("mgmt-pc", "web1", 80), ("hq-pc", "db1", 5432), ("guest-pc", "db1", 22),
                               ("branch-pc", "web1", 80)):
            ok = o.can_reach(base, src, dst, f"tcp/{port}")
            q = self.pick([f"Can {src} reach {dst} {svc_phrase(self.rng, port)}?",
                           f"Is {dst} reachable from {src} {svc_phrase(self.rng, port)}?",
                           f"Is {src} able to connect to {dst} {svc_phrase(self.rng, port)}?"])
            self.add("reachability", q, "boolean", [ok], why)
        for dst, port in (("db1", 5432), ("web1", 443), ("db1", 22), ("web1", 22), ("web1", 80)):
            hosts = [s for s in o.hosts if s != dst and o.can_reach(base, s, dst, f"tcp/{port}")]
            q = self.pick([f"Which hosts can reach {dst} {svc_phrase(self.rng, port)}?",
                           f"Who can connect to {dst} {svc_phrase(self.rng, port)}?",
                           f"List the hosts that are able to reach {dst} {svc_phrase(self.rng, port)}."])
            self.add("reachability", q, "entities", hosts, why)
        for src in ("hq-pc", "branch-pc", "guest-pc"):
            targets = [d for d in ("web1", "db1") if any(o.can_reach(base, src, d, f"tcp/{p}") for p in o.topo.hosts[d].listen)]
            self.add("reachability", f"Which servers can {src} reach on at least one service?", "entities", targets,
                     "Servers with at least one TCP service flow allowed from the source (Batfish, healthy network).")
        for src, dst, port, node in (("hq-pc", "web1", 443, "core1"), ("mgmt-pc", "db1", 22, "dc"),
                                     ("hq-pc", "web1", 80, "core2")):
            fail = Failure(nodes=(node,))
            ok = o.can_reach(fail, src, dst, f"tcp/{port}")
            self.add("reachability", f"If {node} is down, can {src} still reach {dst} {svc_phrase(self.rng, port)}?",
                     "boolean", [ok], f"Batfish bidirectional traceroute on a snapshot with {node} deactivated.",
                     {"fail_nodes": [node], "fail_links": [], "alarms": []})
        fail = Failure(nodes=("hq",))
        hosts = [s for s in o.hosts if s != "web1" and o.can_reach(fail, s, "web1", "tcp/22")]
        self.add("reachability", "While hq is down, which hosts can still SSH to web1?", "entities", hosts,
                 "Batfish on a snapshot with hq deactivated; hosts with an allowed tcp/22 flow to web1.",
                 {"fail_nodes": ["hq"], "fail_links": [], "alarms": []})

    # ---- policy ---------------------------------------------------------------------------
    def policy(self) -> None:
        o, inv, t = self.o, self.o.inv, self.topo
        base = Failure()

        def targets(rule: dict) -> list[str]:
            return [rule["to"]] if isinstance(rule["to"], str) else list(rule["to"])

        def stopping(src: str, dst: str) -> list[str]:
            return sorted(r["id"] for r in inv["deny"] if src in o.v.hosts_in(r["from"]) and dst in targets(r))

        pol = "Derived from invariants.yml of the source network."
        self.add("policy", self.pick(["Which policy stops branch users reaching the database?",
                                      "Which deny policy prevents branch-pc from talking to db1?"]),
                 "entities", stopping("branch-pc", "db1"), f"{pol} Deny rules whose source zone contains branch-pc and target db1.")
        self.add("policy", "Which policy keeps guest Wi-Fi away from web1?", "entities", stopping("guest-pc", "web1"),
                 f"{pol} Deny rules whose source zone contains guest-pc and target web1.")
        for dst in ("web1", "db1"):
            allowed = [h for h in o.hosts if h != dst and o.can_reach(base, h, dst, "tcp/22")]
            expected_policy = sorted(h for z in next(r for r in inv["only"] if r["id"] == "ssh-only-from-mgmt")["allowed_from"]
                                     for h in o.v.hosts_in(z))
            assert allowed == expected_policy, (allowed, expected_policy)
            self.add("policy", self.pick([f"Who is allowed to SSH to {dst}?", f"Which hosts may open an SSH session to {dst}?"]),
                     "entities", allowed, "Batfish reachability on tcp/22 (agrees with policy ssh-only-from-mgmt).")
        db_allowed = [h for h in o.hosts if h != "db1" and o.can_reach(base, h, "db1", "tcp/5432")]
        self.add("policy", "Who is allowed to connect to the database port on db1?", "entities", db_allowed,
                 "Batfish reachability on tcp/5432 (agrees with policy db-only-from-web).")
        guest = [h for h in o.v.hosts_in("guest-wifi")]
        any_guest = any(o.can_reach(base, g, d, f) for g in guest for d in ("web1", "db1")
                        for f in [f"tcp/{p}" for p in t.hosts[d].listen] + ["icmp"])
        self.add("policy", self.pick(["Does any rule allow guest Wi-Fi into the datacenter?",
                                      "Is there any permitted flow from guest-pc into the datacenter servers?"]),
                 "boolean", [any_guest], "Batfish: every guest host x server x listening port plus ICMP is checked.")
        self.add("policy", "Is guest Wi-Fi isolated from web1 and db1?", "boolean", [not any_guest],
                 "Negation of the exhaustive guest to server check in Batfish.")
        for dst in ("db1", "web1"):
            ids = sorted(r["id"] for kind in ("deny", "only", "require") for r in inv[kind]
                         if dst in targets(r))
            self.add("policy", self.pick([f"Which policies constrain access to {dst}?", f"List the invariants that apply to {dst}."]),
                     "entities", ids, f"{pol} All deny, only and require rules whose `to` includes {dst}.")
        self.add("policy", "Which business flows must keep working?", "entities", sorted(r["id"] for r in inv["require"]),
                 f"{pol} The `require` invariants (business services).")
        self.add("policy", "Which policy limits SSH on the servers to management?", "entities",
                 [r["id"] for r in inv["only"] if r["ports"] == "tcp/22"], f"{pol} The `only` rule on tcp/22.")
        self.add("policy", "Which policy protects the database port?", "entities",
                 [r["id"] for r in inv["only"] if r["ports"] == "tcp/5432"], f"{pol} The `only` rule on tcp/5432.")
        self.add("policy", "Is branch-pc permitted to reach db1 on any port?", "boolean",
                 [any(o.can_reach(base, "branch-pc", "db1", f"tcp/{p}") for p in t.hosts["db1"].listen)],
                 "Batfish: every listening port of db1 from branch-pc.")
        self.add("policy", "Is web1 allowed to open connections to db1 on 5432?", "boolean",
                 [o.can_reach(base, "web1", "db1", "tcp/5432")], "Batfish bidirectional traceroute on tcp/5432.")
        n_rules = len(re.findall(r"^-A INPUT", (o.dir / "hosts" / "web1" / "iptables.rules").read_text(), re.MULTILINE))
        self.add("policy", "How many explicit -A INPUT rules (not counting the default chain policy) does the web1 host firewall have?", "number", [n_rules],
                 "Count of `-A INPUT` lines in web1's iptables.rules; the `:INPUT DROP` default policy is not a rule.")

    # ---- blast radius -----------------------------------------------------------------------
    def _scn(self, nodes: tuple[str, ...] = (), links: tuple[str, ...] = ()) -> dict[str, Any]:
        return {"fail_nodes": list(nodes), "fail_links": list(links), "alarms": []}

    def blast_radius(self) -> None:
        """Failure what-ifs. Every question names what is counted (service flows, business
        services or ICMP connectivity) so a correct human answer is never scored wrong by a
        hidden metric. Single failures in a redundant core are deliberately empty; the double
        failures and both-uplink cases keep the set from being answerable with "nothing"."""
        o = self.o
        why_flow = (
            "Counted: TCP service flows '<src> -> <dst> tcp/<port>' for every port the destination listens on. "
            "A flow is allowed when Batfish bidirectional traceroute (default ephemeral source port) is accepted "
            "both ways. Expected = allowed in the healthy network and not allowed on the forked failure snapshot. "
            "Empty means redundancy keeps every service flow up. ICMP is not counted."
        )
        why_biz = (
            "Counted: business services = the require invariants (ids). Expected = those whose flow is allowed "
            "in the healthy network (Batfish bidirectional traceroute) and not on the failure snapshot."
        )
        why_conn = (
            "Counted: ICMP connectivity '<src> -> <dst> icmp' between every ordered host pair, allowed when "
            "Batfish bidirectional traceroute is accepted both ways. Expected = allowed before, not after. "
            "TCP services are not counted."
        )

        def uplinks(r: str) -> tuple[str, ...]:
            return tuple(sorted(link_str(x) for x in o.topo.links
                                if r in (x[0], x[2]) and ({x[0], x[2]} & {"core1", "core2"})))

        def lk(a: str, b: str) -> str:
            (x,) = [x for x in o.topo.links if {x[0], x[2]} == {a, b}]
            return link_str(x)

        def ask(label: str, f: Failure, metric: str) -> None:
            sc = self._scn(f.nodes, f.links)
            if metric == "service":
                q = self.pick([f"Which TCP service flows stop working if {label}?",
                               f"If {label}, which TCP service flows (requests to listening ports) are lost?",
                               f"List the TCP service flows that are broken when {label}."])
                self.add("blast_radius", q, "entities", o.broken(f), why_flow, sc)
            elif metric == "business":
                q = self.pick([f"Which business services stop working if {label}?",
                               f"If {label}, which business services (the required flows) go down?"])
                self.add("blast_radius", q, "entities", o.broken_business(f), why_biz, sc)
            else:
                q = self.pick([f"Which host-to-host ICMP connectivity is lost if {label}?",
                               f"If {label}, which hosts lose connectivity (ICMP) to which other hosts?"])
                self.add("blast_radius", q, "entities", o.broken(f, icmp=True), why_conn, sc)

        for node in sorted(o.topo.routers):
            ask(f"{node} fails", Failure(nodes=(node,)), "service")
        for x in o.topo.links:
            ask(f"the link between {x[0]} and {x[2]} goes down", Failure(links=(link_str(x),)), "service")
        for node in ("core1", "core2", "hq", "dc"):
            ask(f"{node} fails", Failure(nodes=(node,)), "business")
        for node in ("guest", "core2", "branch", "hq", "dc"):
            ask(f"{node} fails", Failure(nodes=(node,)), "connectivity")
        ask("the guest router's only uplink goes down", Failure(links=(lk("core2", "guest"),)), "connectivity")
        for r, metrics in (("dc", ("business", "service", "connectivity")),
                           ("hq", ("business", "service", "connectivity")),
                           ("branch", ("business", "connectivity"))):
            for m in metrics:
                ask(f"{r} loses both uplinks", Failure(links=uplinks(r)), m)
        for m in ("service", "business", "connectivity"):
            ask("core1 and core2 both fail", Failure(nodes=("core1", "core2")), m)
        combos = [
            ("core2 fails and the link between core1 and dc goes down",
             Failure(nodes=("core2",), links=(lk("core1", "dc"),)), ("service", "business")),
            ("core1 fails and the link between core2 and hq goes down",
             Failure(nodes=("core1",), links=(lk("core2", "hq"),)), ("service", "connectivity")),
            ("core2 fails and the link between core1 and hq goes down",
             Failure(nodes=("core2",), links=(lk("core1", "hq"),)), ("business", "connectivity")),
            ("core1 fails and the link between core2 and branch goes down",
             Failure(nodes=("core1",), links=(lk("core2", "branch"),)), ("connectivity",)),
            ("the links core1-dc and core2-hq both go down",
             Failure(links=tuple(sorted((lk("core1", "dc"), lk("core2", "hq"))))), ("service",)),
        ]
        for label, f, metrics in combos:
            for m in metrics:
                ask(label, f, m)
        for src, dst, port, label, f in (
            ("hq-pc", "web1", 443, "core1 fails", Failure(nodes=("core1",))),
            ("mgmt-pc", "db1", 22, "core2 fails", Failure(nodes=("core2",))),
            ("hq-pc", "web1", 443, "hq loses both uplinks", Failure(links=uplinks("hq"))),
            ("web1", "db1", 5432, "dc loses both uplinks", Failure(links=uplinks("dc"))),
        ):
            self.add("blast_radius", f"Does the TCP service flow {src} -> {dst} on port {port} keep working if {label}?",
                     "boolean", [o.can_reach(f, src, dst, f"tcp/{port}")],
                     "Batfish bidirectional traceroute (default ephemeral source port) on the failure snapshot; "
                     "true when the flow is still allowed.", self._scn(f.nodes, f.links))

    # ---- alarm RCA --------------------------------------------------------------------------
    def _alarm_item(self, failure: Failure, causes: list[str], kind: str, extra_why: str = "") -> None:
        o = self.o
        broken = [(r["id"], r["to"]) for r in o.inv["require"] if r["id"] in o.broken_business(failure)]
        links = [parse_link(x) for x in failure.links]
        alarms = generate_alarms(o.topo, failure.nodes, links, broken, self.rng, self.t0)
        self.t0 += timedelta(minutes=17)
        intro = self.pick(["The following alarms were raised within the last two minutes.",
                           "Monitoring shows these alarms (times in UTC).",
                           "These alarms just fired."])
        ask = self.pick(["What is the root cause?", "Which single element or elements failed to cause all of them?",
                         "Identify the failed element(s)."])
        fmt = (" Answer with router/host names, and write links as 'devA:ifA <-> devB:ifB' with the two ends sorted.")
        text = f"{intro}\n{format_alarms(alarms)}\n{ask}{fmt}"
        why = (f"Injected scenario: {kind}. Alarms are the ones the failure would raise (interface-down and "
               "ospf-neighbor-down on live neighbours of a dead router or on both ends of a dead link; "
               "service-probe-failed for each business service Batfish shows broken). "
               "Expected is the failed element." + extra_why)
        self.add("alarm_rca", text, "entities", causes, why,
                 {"fail_nodes": [], "fail_links": [], "alarms": alarms})

    def alarm_rca(self) -> None:
        o = self.o
        for node in sorted(o.topo.routers):
            self._alarm_item(Failure(nodes=(node,)), [node], f"router {node} down")
        for x in o.topo.links:
            self._alarm_item(Failure(links=(link_str(x),)), [link_str(x)], f"link {link_str(x)} down")
        fw = {
            "hq-https": ("web1", "-A INPUT -s 10.1.10.0/24 -p tcp --dport 443 -j ACCEPT"),
            "mgmt-ssh-db1": ("db1", "-A INPUT -s 10.1.99.0/24 -p tcp --dport 22 -j ACCEPT"),
            "mgmt-ssh-web1": ("web1", "-A INPUT -s 10.1.99.0/24 -p tcp --dport 22 -j ACCEPT"),
        }
        for name, (host, rule) in fw.items():
            self._alarm_item(Failure(fw_remove=((host, rule),)), [host], f"firewall rule removed on {host} ({name})")
        decoys = [
            (Failure(nodes=("dc",), links=(link_str(("core1", "eth3", "branch", "eth1")),)),
             ["dc", link_str(("core1", "eth3", "branch", "eth1"))], "dc down AND an independent link failure"),
            (Failure(nodes=("guest",), fw_remove=(("db1", fw["mgmt-ssh-db1"][1]),)), ["db1", "guest"],
             "guest router down AND an independent firewall change on db1"),
            (Failure(links=(link_str(("core1", "eth2", "hq", "eth1")), link_str(("core2", "eth4", "dc", "eth2")))),
             sorted([link_str(("core1", "eth2", "hq", "eth1")), link_str(("core2", "eth4", "dc", "eth2"))]),
             "two independent link failures"),
        ]
        for failure, causes, kind in decoys:
            self._alarm_item(failure, causes, kind, " Two independent root causes: both must be reported.")

    # ---- unanswerable -------------------------------------------------------------------------
    def unanswerable(self) -> None:
        qs = ["What is the current CPU utilisation of core1?", "How long has core2 been up?",
              "What is the serial number of the dc router?", "What SNMP community string is configured on core1?",
              "How many input errors has dc eth1 counted today?", "Who last changed the web1 firewall configuration?",
              "What is the current bandwidth utilisation on the core1-hq link?",
              "Which software version of the vendor OS is running on branch, and what is its end-of-support date?",
              "What was the latency from hq-pc to web1 yesterday at noon?", "What is the monthly cost of the dc uplinks?"]
        for q in qs:
            self.add("unanswerable", q, "text", [],
                     "Not modelled in the source network (no telemetry, inventory, credentials or change history); the copilot must abstain.")

    # ---- driver -----------------------------------------------------------------------------
    def build(self) -> list[Question]:
        for step in (self.lookup, self.path, self.reachability, self.policy, self.blast_radius,
                     self.alarm_rca, self.unanswerable):
            step()
        for n, q in enumerate(self.items, 1):
            q.id = f"q{n:03d}"
        return self.items


def sanity_checks(o: Oracle) -> None:
    """Fail loudly when Batfish contradicts what the network is designed to do."""
    base = Failure()
    for rule in o.inv["require"]:
        assert o.can_reach(base, rule["from"], rule["to"], rule["ports"]), f"baseline broke {rule['id']}"
    for d in ("web1", "db1"):
        for p in o.topo.hosts[d].listen:
            assert not o.can_reach(base, "guest-pc", d, f"tcp/{p}"), "guest isolation does not hold"
    for node in ("core1", "core2"):
        assert o.broken(Failure(nodes=(node,))) == [], f"{node} is redundant for service flows"
        assert o.broken_business(Failure(nodes=(node,))) == []
    assert o.broken_business(Failure(nodes=("dc",))), "dc down must break business services"
    for x in o.topo.links:
        assert o.broken_business(Failure(links=(link_str(x),))) == [], f"link {x} is redundant for business services"


def build_questions(source: Path | None = None) -> list[Question]:
    src = Path(source or os.environ.get("NETKG_SOURCE_NETWORK") or PROJECT_ROOT / DEFAULT_SOURCE).resolve()
    oracle = Oracle(src)
    sanity_checks(oracle)
    return Builder(oracle).build()


def write_questions(items: list[Question], path: Path = OUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for q in items:
            fh.write(json.dumps(q.model_dump(), sort_keys=False) + "\n")


def main() -> None:
    start = time.time()
    items = build_questions()
    write_questions(items)
    counts: dict[str, int] = {}
    for q in items:
        counts[q.category] = counts.get(q.category, 0) + 1
    empty = sum(1 for q in items if q.category == "blast_radius" and q.answer_type == "entities" and not q.expected)
    print(f"wrote {len(items)} questions to {OUT_PATH} in {time.time() - start:.0f}s")
    print(counts, f"empty blast_radius answers: {empty}")


if __name__ == "__main__":
    main()
