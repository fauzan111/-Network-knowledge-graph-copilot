"""Typed, deterministic network tools over the Neo4j knowledge graph (no LLM in here).

A ``NetworkModel`` is loaded once from Neo4j (read-only) and cached.  It holds a networkx graph of
routers and hosts with OSPF costs, the Flow nodes (healthy-network reachability), firewall rules,
services, policies and business services.  Every tool takes validated arguments and returns a
compact JSON-serialisable dict that uses the canonical strings of ``copilot.ANSWER_FORMAT``.

Nothing here writes to Neo4j, reads the benchmark, or calls Batfish: failure what-ifs and alarm
correlation are recomputed from the graph itself.
"""

from __future__ import annotations

import ipaddress
import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from netkg.graph import get_driver

MAX_ROWS = 50
_WRITE_WORDS = re.compile(
    r"\b(create|merge|delete|detach|set|remove|drop|foreach|load|call|apoc|grant|deny|revoke|alter|"
    r"start|stop|terminate|use)\b", re.IGNORECASE)
_STRINGS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`[^`]*`")
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_ALIASES = {"ssh": "tcp/22", "http": "tcp/80", "https": "tcp/443", "postgres": "tcp/5432",
            "postgresql": "tcp/5432", "ping": "icmp"}


class ToolError(ValueError):
    """Raised for bad tool input; the message is shown to the model so it can retry."""


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Link:
    a_dev: str
    a_if: str
    b_dev: str
    b_if: str

    @property
    def canon(self) -> str:
        a, b = sorted((f"{self.a_dev}:{self.a_if}", f"{self.b_dev}:{self.b_if}"))
        return f"{a} <-> {b}"


@dataclass
class NetworkModel:
    routers: dict[str, dict[str, Any]]
    hosts: dict[str, dict[str, Any]]
    ifaces: dict[str, dict[str, Any]]
    links: list[Link]                      # router-router links
    host_links: list[Link]                 # router-host links (a = router)
    zones: dict[str, str]
    services: dict[str, list[str]]         # host -> ["tcp/22", ...]
    fw: dict[str, list[dict[str, Any]]]    # host -> rules in index order
    flows: dict[str, dict[str, Any]]       # id -> {src, dst, service, allowed, via}
    policies: list[dict[str, Any]]
    business: list[dict[str, Any]]
    gateway: dict[str, str] = field(default_factory=dict)  # host -> router
    rgraph: nx.DiGraph = field(default_factory=nx.DiGraph)  # routers only, weight = egress ospf cost

    # ---- topology -------------------------------------------------------------------------
    def graph_without(self, nodes: frozenset[str] = frozenset(), links: frozenset[str] = frozenset()) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(r for r in self.routers if r not in nodes)
        for lk in self.links:
            if lk.canon in links or lk.a_dev in nodes or lk.b_dev in nodes:
                continue
            g.add_edge(lk.a_dev, lk.b_dev, weight=self._cost(lk.a_dev, lk.a_if))
            g.add_edge(lk.b_dev, lk.a_dev, weight=self._cost(lk.b_dev, lk.b_if))
        return g

    def _cost(self, dev: str, ifname: str) -> int:
        return int(self.ifaces.get(f"{dev}:{ifname}", {}).get("ospf_cost") or 10)

    def router_paths(self, g: nx.DiGraph, a: str, b: str) -> list[list[str]]:
        if a not in g or b not in g:
            return []
        if a == b:
            return [[a]]
        try:
            return [list(p) for p in nx.all_shortest_paths(g, a, b, weight="weight")]
        except nx.NetworkXNoPath:
            return []

    def host_paths(self, src: str, dst: str, g: nx.DiGraph | None = None) -> list[list[str]]:
        g = g if g is not None else self.rgraph
        return [[src, *p, dst] for p in self.router_paths(g, self.gateway[src], self.gateway[dst])]

    def path_cost(self, g: nx.DiGraph, rpath: list[str]) -> int:
        return sum(g[u][v]["weight"] for u, v in itertools.pairwise(rpath))

    # ---- helpers --------------------------------------------------------------------------
    def host_ip(self, host: str) -> ipaddress.IPv4Address:
        return ipaddress.ip_interface(self.hosts[host]["address"]).ip

    def resolve_device(self, name: str, kinds: tuple[str, ...] = ("router", "host")) -> str:
        n = (name or "").strip()
        pools = {"router": self.routers, "host": self.hosts}
        for k in kinds:
            for cand in pools[k]:
                if cand.lower() == n.lower():
                    return cand
        allowed = [c for k in kinds for c in pools[k]]
        raise ToolError(f"unknown {'/'.join(kinds)} {name!r}; valid names: {sorted(allowed)}")

    def resolve_links(self, specs: list[str]) -> frozenset[str]:
        out = set()
        for s in specs:
            out.add(self._resolve_link(s))
        return frozenset(out)

    def _resolve_link(self, spec: str) -> str:
        ends = re.findall(r"([\w-]+):(eth\d+|lo)", spec)
        if len(ends) == 2:
            want = {f"{d}:{i}" for d, i in ends}
            for lk in self.links:
                if {f"{lk.a_dev}:{lk.a_if}", f"{lk.b_dev}:{lk.b_if}"} == want:
                    return lk.canon
        names = [r for r in self.routers if re.search(rf"(?<!\w){re.escape(r)}(?!\w)", spec)]
        if len(names) == 2:
            hit = [lk for lk in self.links if {lk.a_dev, lk.b_dev} == set(names)]
            if len(hit) == 1:
                return hit[0].canon
        raise ToolError(f"cannot identify link {spec!r}; use 'devA:ifA <-> devB:ifB'. Valid links: "
                        f"{[lk.canon for lk in self.links]}")

    def flow_service_kind(self, f: dict[str, Any]) -> str:
        if f["service"] == "icmp":
            return "icmp"
        return "service" if f["service"] in self.services.get(f["dst"], []) else "other"

    def isolated(self, g: nx.DiGraph) -> tuple[list[str], list[str]]:
        """Routers outside the largest surviving component, and hosts that lost their network."""
        if not g.number_of_nodes():
            return [], sorted(self.hosts)
        comps = sorted(nx.weakly_connected_components(g), key=lambda c: (-len(c), sorted(c)))
        main = comps[0]
        iso = sorted(n for n in g if n not in main)
        dead_hosts = sorted(h for h, gw in self.gateway.items() if gw not in main)
        return iso, dead_hosts


def _load() -> NetworkModel:
    with get_driver() as drv:
        def rows(q: str, **p: Any) -> list[dict[str, Any]]:
            recs, _, _ = drv.execute_query(q, parameters_=p, routing_="r")
            return [dict(r) for r in recs]

        routers = {r["name"]: r for r in rows("MATCH (n:Router) RETURN n.name AS name, n.loopback AS loopback")}
        hosts = {h["name"]: h for h in rows(
            "MATCH (n:Host) RETURN n.name AS name, n.address AS address, n.gateway AS gateway, "
            "n.zone AS zone, n.firewall AS firewall")}
        ifaces = {i["id"]: i for i in rows(
            "MATCH (i:Interface) RETURN i.id AS id, i.name AS name, i.device AS device, i.address AS address, "
            "i.kind AS kind, i.zone AS zone, i.ospf_cost AS ospf_cost")}
        links, host_links = [], []
        for r in rows("MATCH (a:Interface)-[:CONNECTED_TO]->(b:Interface) RETURN a.id AS a, b.id AS b"):
            (ad, ai), (bd, bi) = r["a"].split(":", 1), r["b"].split(":", 1)
            if ad in routers and bd in routers:
                links.append(Link(ad, ai, bd, bi))
            elif ad in routers:
                host_links.append(Link(ad, ai, bd, bi))
            elif bd in routers:
                host_links.append(Link(bd, bi, ad, ai))
        zones = {z["name"]: z["cidr"] for z in rows("MATCH (z:Zone) RETURN z.name AS name, z.cidr AS cidr")}
        services: dict[str, list[str]] = {h: [] for h in hosts}
        for s in rows("MATCH (h:Host)-[:RUNS]->(s:Service) RETURN h.name AS h, s.proto AS p, s.port AS port "
                      "ORDER BY h, port"):
            services[s["h"]].append(f"{s['p']}/{s['port']}")
        fw: dict[str, list[dict[str, Any]]] = {h: [] for h in hosts}
        for r in rows("MATCH (h:Host)-[:PROTECTED_BY]->(f:FirewallRule) RETURN h.name AS h, f{.*} AS f "
                      "ORDER BY h, f.index"):
            fw[r["h"]].append(r["f"])
        flows = {}
        for f in rows("MATCH (f:Flow) RETURN f.id AS id, f.src AS src, f.dst AS dst, f.service AS service, "
                      "f.allowed AS allowed"):
            flows[f["id"]] = f
        policies = rows("MATCH (p:Policy) OPTIONAL MATCH (p)-[c:CONSTRAINS]->(t) RETURN p.id AS id, "
                        "p.kind AS kind, p.description AS description, p.ports AS ports, "
                        "collect([c.role, t.name]) AS targets ORDER BY id")
        business = rows("MATCH (b:BusinessService)-[:FROM]->(s:Host), (b)-[:TO]->(d:Host) RETURN b.id AS id, "
                        "b.name AS name, b.ports AS ports, s.name AS src, d.name AS dst ORDER BY id")
    m = NetworkModel(routers, hosts, ifaces, links, host_links, zones, services, fw, flows, policies, business)
    for lk in host_links:
        m.gateway[lk.b_dev] = lk.a_dev
    m.rgraph = m.graph_without()
    return m


@lru_cache(maxsize=1)
def get_model() -> NetworkModel:
    return _load()


def reset_model() -> None:
    get_model.cache_clear()


# --------------------------------------------------------------------------------------------
# Service / firewall helpers
# --------------------------------------------------------------------------------------------
def norm_service(service: str) -> str:
    s = (service or "").strip().lower().replace(" ", "")
    s = _ALIASES.get(s, s)
    if s.isdigit():
        s = f"tcp/{s}"
    if s.replace(":", "/").startswith(("tcp/", "udp/")):
        s = s.replace(":", "/")
    if s != "icmp" and not re.fullmatch(r"(tcp|udp)/\d+", s):
        raise ToolError(f"bad service {service!r}; use 'tcp/443', 'udp/53' or 'icmp'")
    return s


def _rule_matches(rule: dict[str, Any], src_ip: ipaddress.IPv4Address, proto: str,
                  dport: int | None, sport: int | None) -> bool:
    if ipaddress.ip_address(src_ip) not in ipaddress.ip_network(rule["src"] or "0.0.0.0/0", strict=False):
        return False
    if rule.get("proto") not in (None, "any", proto):
        return False
    if rule.get("dport") is not None and rule["dport"] != dport:
        return False
    # The probe uses an ephemeral source port, so a rule pinned to a source port never matches it.
    return not (rule.get("sport") is not None and rule["sport"] != sport)


def firewall_decision(m: NetworkModel, host: str, src_ip: ipaddress.IPv4Address, proto: str,
                      dport: int | None, sport: int | None = None) -> dict[str, Any]:
    """First matching rule of ``host``'s INPUT chain (index order). No firewall means accept."""
    for rule in m.fw.get(host, []):
        if _rule_matches(rule, src_ip, proto, dport, sport):
            return {"host": host, "action": rule["action"], "rule_index": rule["index"], "rule": rule.get("line")}
    return {"host": host, "action": "ACCEPT", "rule_index": None, "rule": "no host firewall"}


def _eval_flow(m: NetworkModel, src: str, dst: str, service: str) -> dict[str, Any]:
    proto, _, port = service.partition("/")
    p = int(port) if port else None
    req = firewall_decision(m, dst, m.host_ip(src), "icmp" if service == "icmp" else proto, p, None)
    if service == "icmp":
        rep = firewall_decision(m, src, m.host_ip(dst), "icmp", None, None)
    else:
        if service not in m.services.get(dst, []):
            req = {**req, "note": f"{dst} does not listen on {service}"}
        rep = firewall_decision(m, src, m.host_ip(dst), proto, None, p)
    return {"request": req, "reply": rep, "allowed": req["action"] == "ACCEPT" and rep["action"] == "ACCEPT"}


# --------------------------------------------------------------------------------------------
# Tool argument models
# --------------------------------------------------------------------------------------------
class LookupArgs(BaseModel):
    entity: str = Field(description="router, host, interface ('dc:eth1'), zone or service name")


class CypherArgs(BaseModel):
    query: str = Field(description="read-only Cypher; use LIMIT; writes are refused")


class PathsArgs(BaseModel):
    src: str = Field(description="source host, e.g. 'hq-pc' (a router name is also accepted)")
    dst: str = Field(description="destination host, e.g. 'db1'")


class ReachArgs(BaseModel):
    src: str = Field(description="source host")
    dst: str = Field(description="destination host")
    service: str = Field(default="icmp", description="'tcp/443', 'tcp/22', 'icmp', ...")


class WhoArgs(BaseModel):
    dst: str = Field(description="destination host")
    service: str = Field(default="icmp", description="'tcp/5432', 'icmp', ...")


class FromArgs(BaseModel):
    src: str = Field(description="source host")
    service: str | None = Field(default=None, description="optional filter, e.g. 'tcp/22'")


class BlastArgs(BaseModel):
    fail_nodes: list[str] = Field(default_factory=list, description="routers that fail, e.g. ['core1']")
    fail_links: list[str] = Field(default_factory=list,
                                  description="links that fail: 'core1:eth4 <-> dc:eth1' or 'core1-dc'")
    scope: Literal["service", "icmp", "business", "all"] = Field(
        default="service", description="service = TCP flows to ports the destination listens on; icmp = ping "
        "connectivity; business = business services; all = every flow")


class AlarmItem(BaseModel):
    type: str = Field(description="interface-down | ospf-neighbor-down | service-probe-failed")
    device: str
    interface: str | None = None
    service: str | None = None


class CorrelateArgs(BaseModel):
    alarms: list[AlarmItem] = Field(default_factory=list, description="structured alarms")
    text: str | None = Field(default=None, description="or the raw alarm lines; they are parsed for you")


class ParseArgs(BaseModel):
    text: str = Field(description="text containing lines like '<ts> interface-down on core1:eth3'")


# --------------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------------
def lookup(entity: str) -> dict[str, Any]:
    """Properties and neighbours of a router, host, interface or zone."""
    m = get_model()
    e = entity.strip()
    for r in m.routers:
        if r.lower() == e.lower():
            nbrs = [{"interface": lk.a_if if lk.a_dev == r else lk.b_if,
                     "peer": lk.b_dev if lk.a_dev == r else lk.a_dev,
                     "peer_interface": lk.b_if if lk.a_dev == r else lk.a_if,
                     "ospf_cost": m._cost(r, lk.a_if if lk.a_dev == r else lk.b_if)}
                    for lk in m.links if r in (lk.a_dev, lk.b_dev)]
            hl = [{"interface": lk.a_if, "host": lk.b_dev} for lk in m.host_links if lk.a_dev == r]
            ifs = sorted(i["id"] + " " + str(i["address"]) for i in m.ifaces.values() if i["device"] == r)
            return {"type": "router", "name": r, "loopback": m.routers[r]["loopback"], "interfaces": ifs,
                    "router_neighbours": sorted(nbrs, key=lambda x: x["interface"]),
                    "attached_hosts": hl}
    for h in m.hosts:
        if h.lower() == e.lower():
            props = m.hosts[h]
            return {"type": "host", "name": h, "address": props["address"], "gateway_ip": props["gateway"],
                    "gateway_router": m.gateway.get(h), "zone": props["zone"], "services": m.services[h],
                    "has_firewall": bool(props["firewall"]),
                    "firewall_rules": [f"{r['index']}: {r['line']}" for r in m.fw[h]],
                    "business_services": [b["id"] for b in m.business if h in (b["src"], b["dst"])]}
    if e in m.ifaces or e.replace(" ", ":") in m.ifaces:
        i = m.ifaces[e if e in m.ifaces else e.replace(" ", ":")]
        peer = None
        for lk in m.links + m.host_links:
            if f"{lk.a_dev}:{lk.a_if}" == i["id"]:
                peer = f"{lk.b_dev}:{lk.b_if}"
            elif f"{lk.b_dev}:{lk.b_if}" == i["id"]:
                peer = f"{lk.a_dev}:{lk.a_if}"
        return {"type": "interface", **{k: v for k, v in i.items() if v is not None}, "connected_to": peer}
    for z, cidr in m.zones.items():
        if z.lower() == e.lower():
            net = ipaddress.ip_network(cidr)
            hs = sorted(h for h in m.hosts if m.host_ip(h) in net)
            return {"type": "zone", "name": z, "cidr": cidr, "hosts": hs,
                    "policies": [p["id"] for p in m.policies if any(t[1] == z for t in p["targets"])]}
    for p in m.policies:
        if p["id"] == e:
            return {"type": "policy", **p}
    raise ToolError(f"no router, host, interface or zone named {entity!r}. Routers {sorted(m.routers)}; "
                    f"hosts {sorted(m.hosts)}; zones {sorted(m.zones)}")


def _strip(q: str) -> str:
    return _STRINGS.sub("''", _COMMENTS.sub(" ", q))


def check_read_only(query: str) -> None:
    q = _strip(query)
    if ";" in q.strip().rstrip(";"):
        raise ToolError("only one Cypher statement is allowed")
    hit = _WRITE_WORDS.search(q)
    if hit:
        raise ToolError(f"read-only Cypher only: the keyword {hit.group(0).upper()!r} is not allowed")
    if not re.search(r"\b(match|return|with|unwind|optional)\b", q, re.IGNORECASE):
        raise ToolError("query must be a MATCH ... RETURN statement")


def cypher(query: str) -> dict[str, Any]:
    """Run guarded read-only Cypher in a read transaction; at most 50 rows."""
    check_read_only(query)
    with get_driver() as drv, drv.session(default_access_mode="READ") as s:
        try:
            def work(tx):
                res = tx.run(query.strip().rstrip(";"))
                rows = [dict(r) for r in itertools.islice(res, MAX_ROWS + 1)]
                return res.keys(), rows
            keys, rows = s.execute_read(work)
        except Exception as exc:
            raise ToolError(f"Cypher error: {str(exc)[:400]}") from exc
    truncated = len(rows) > MAX_ROWS
    return {"columns": list(keys), "rows": _jsonable(rows[:MAX_ROWS]), "n_rows": min(len(rows), MAX_ROWS),
            "truncated": truncated}


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, "items"):
        return {k: _jsonable(v) for k, v in x.items()}
    return str(x)


def paths(src: str, dst: str) -> dict[str, Any]:
    """All OSPF shortest (ECMP) paths src -> dst, with total cost."""
    m = get_model()
    s, d = m.resolve_device(src), m.resolve_device(dst)
    gw = m.gateway
    sr = gw.get(s, s)
    dr = gw.get(d, d)
    rps = m.router_paths(m.rgraph, sr, dr)
    full = [([s] if s in gw else []) + p + ([d] if d in gw else []) for p in rps]
    return {"src": s, "dst": d, "n_paths": len(full), "paths": [" -> ".join(p) for p in full],
            "ospf_cost": m.path_cost(m.rgraph, rps[0]) if rps else None,
            "routers_on_any_path": sorted({r for p in rps for r in p}),
            "routers_on_every_path": sorted(set.intersection(*[set(p) for p in rps])) if rps else []}


def reachability(src: str, dst: str, service: str = "icmp") -> dict[str, Any]:
    """Is src -> dst on service allowed? Includes the paths and the deciding firewall rule."""
    m = get_model()
    s, d, svc = m.resolve_device(src, ("host",)), m.resolve_device(dst, ("host",)), norm_service(service)
    fid = f"{s} -> {d} {svc}"
    ev = _eval_flow(m, s, d, svc)
    ps = m.host_paths(s, d)
    flow = m.flows.get(fid)
    allowed = flow["allowed"] if flow is not None else (ev["allowed"] and bool(ps))
    out: dict[str, Any] = {"flow": fid, "allowed": bool(allowed),
                           "source": "graph Flow node" if flow is not None else "computed (no Flow node)",
                           "paths": [" -> ".join(p) for p in ps]}
    if not ps:
        out["decided_by"] = "no route"
    elif ev["request"]["action"] != "ACCEPT":
        out["decided_by"] = {**ev["request"], "direction": "request, dropped at the destination host"}
    elif ev["reply"]["action"] != "ACCEPT":
        out["decided_by"] = {**ev["reply"], "direction": "reply, dropped at the source host"}
    else:
        out["decided_by"] = {**ev["request"], "direction": "request accepted"}
    return out


def who_can_reach(dst: str, service: str = "icmp") -> dict[str, Any]:
    """Hosts allowed to reach dst on service."""
    m = get_model()
    d, svc = m.resolve_device(dst, ("host",)), norm_service(service)
    srcs = sorted(f["src"] for f in m.flows.values() if f["dst"] == d and f["service"] == svc and f["allowed"])
    blocked = sorted(f["src"] for f in m.flows.values() if f["dst"] == d and f["service"] == svc
                     and not f["allowed"])
    return {"dst": d, "service": svc, "entities": srcs, "blocked": blocked}


def what_can_reach_from(src: str, service: str | None = None) -> dict[str, Any]:
    """Allowed flows that originate at src (optionally one service)."""
    m = get_model()
    s = m.resolve_device(src, ("host",))
    svc = norm_service(service) if service else None
    ents = sorted(fid for fid, f in m.flows.items() if f["src"] == s and f["allowed"]
                  and (svc is None or f["service"] == svc))
    return {"src": s, "entities": ents, "n": len(ents)}


def _flow_broken(m: NetworkModel, f: dict[str, Any], g: nx.DiGraph, nodes: frozenset[str]) -> bool:
    if m.gateway[f["src"]] in nodes or m.gateway[f["dst"]] in nodes:
        return True
    return not m.router_paths(g, m.gateway[f["src"]], m.gateway[f["dst"]])


def broken_business_ids(m: NetworkModel, nodes: frozenset[str], links: frozenset[str]) -> list[dict[str, Any]]:
    g = m.graph_without(nodes, links)
    out = []
    for b in m.business:
        f = m.flows.get(f"{b['src']} -> {b['dst']} {b['ports']}")
        if f and f["allowed"] and _flow_broken(m, f, g, nodes):
            out.append(b)
    return out


def blast_radius(fail_nodes: list[str] | None = None, fail_links: list[str] | None = None,
                 scope: str = "service") -> dict[str, Any]:
    """What breaks if routers/links fail: flows with no surviving path, business services, isolation."""
    m = get_model()
    nodes = frozenset(m.resolve_device(n, ("router",)) for n in (fail_nodes or []))
    links = m.resolve_links(fail_links or [])
    g = m.graph_without(nodes, links)
    broken_all = sorted(fid for fid, f in m.flows.items() if f["allowed"] and _flow_broken(m, f, g, nodes))
    kinds = {fid: m.flow_service_kind(m.flows[fid]) for fid in broken_all}
    biz = broken_business_ids(m, nodes, links)
    if scope == "business":
        ents = sorted(b["id"] for b in biz)
    elif scope == "all":
        ents = broken_all
    else:
        ents = [fid for fid in broken_all if kinds[fid] == scope]
    iso, dead_hosts = m.isolated(g)
    return {"failed_routers": sorted(nodes), "failed_links": sorted(links), "scope": scope,
            "entities": ents, "n_broken": len(ents),
            "affected_business_services": [{"id": b["id"], "name": b["name"]} for b in biz],
            "hosts_unreachable": dead_hosts, "routers_isolated": iso,
            "note": "flows are recomputed with OSPF shortest paths on the surviving graph; ECMP keeps a flow "
                    "alive while any path survives" + ("" if ents else "; nothing in this scope breaks")}


# ---- alarms -------------------------------------------------------------------------------
_ALARM = re.compile(
    r"(?:(?P<ts>\d{4}-\d\d-\d\d[T ][\d:]+Z?)\s+)?(?P<type>[a-z]+(?:-[a-z]+)+)\s+on\s+"
    r"(?P<dev>[\w-]+)(?::(?P<if>\w+))?(?:\s+service=(?P<svc>[\w.-]+))?")
_ALARM_TYPES = {"interface-down", "ospf-neighbor-down", "service-probe-failed"}


def parse_alarms(text: str) -> list[dict[str, Any]]:
    """Alarm lines '<ts> <type> on <dev>[:<if>] [service=<id>]' -> [{type, device, interface, service, ts}]."""
    out = []
    for mt in _ALARM.finditer(text or ""):
        if mt["type"] not in _ALARM_TYPES:
            continue
        out.append({"type": mt["type"], "device": mt["dev"], "interface": mt["if"],
                    "service": mt["svc"], "ts": mt["ts"]})
    return out


def _predict(m: NetworkModel, nodes: frozenset[str], links: frozenset[str]) -> set[tuple[str, str, str]]:
    """Alarms a failure of these routers/links would raise, derived from the topology.

    A failed router is silent; each live router-router neighbour reports interface-down and
    ospf-neighbor-down on the interface facing it. A failed link is reported by both live ends.
    A business service whose flow breaks makes its destination host report service-probe-failed.
    """
    pred: set[tuple[str, str, str]] = set()
    for lk in m.links:
        down = lk.canon in links
        for dev, ifc, peer in ((lk.a_dev, lk.a_if, lk.b_dev), (lk.b_dev, lk.b_if, lk.a_dev)):
            if dev in nodes:
                continue
            if down or peer in nodes:
                pred.add(("interface-down", dev, ifc))
                pred.add(("ospf-neighbor-down", dev, ifc))
    for b in broken_business_ids(m, nodes, links):
        pred.add(("service-probe-failed", b["dst"], b["id"]))
    return pred


def correlate_alarms(alarms: list[dict[str, Any]] | None = None, text: str | None = None) -> dict[str, Any]:
    """Minimal failed router/link set explaining the alarms, ranked best-first."""
    m = get_model()
    items = [a if isinstance(a, dict) else a.model_dump() for a in (alarms or [])]
    if text:
        items += parse_alarms(text)
    if not items:
        raise ToolError("no alarms given; pass alarms=[{type, device, interface}] or the raw alarm text")
    obs: set[tuple[str, str, str]] = set()
    for a in items:
        t, dev = a["type"], a["device"]
        if t == "service-probe-failed":
            obs.add((t, dev, a.get("service") or "*"))
        else:
            if not a.get("interface"):
                raise ToolError(f"alarm {t} on {dev} needs an interface")
            obs.add((t, dev, a["interface"]))
    probe_hosts = sorted({d for t, d, _ in obs if t == "service-probe-failed" and d in m.hosts})
    elements: list[tuple[str, str]] = ([("router", r) for r in sorted(m.routers)]
                                       + [("link", lk.canon) for lk in m.links]
                                       + [("host", h) for h in probe_hosts])
    # Alarmed interfaces must exist.
    bad = [f"{d}:{i}" for t, d, i in obs if t != "service-probe-failed" and f"{d}:{i}" not in m.ifaces]
    if bad:
        raise ToolError(f"unknown interfaces in alarms: {bad}")

    def probe_match(o: tuple[str, str, str], pred: set[tuple[str, str, str]]) -> bool:
        return o in pred or (o[2] == "*" and any(p[0] == o[0] and p[1] == o[1] for p in pred))

    cands = []
    for size in (1, 2, 3):
        for combo in itertools.combinations(elements, size):
            nodes = frozenset(n for k, n in combo if k == "router")
            lks = frozenset(n for k, n in combo if k == "link")
            hosts = {n for k, n in combo if k == "host"}
            pred = _predict(m, nodes, lks)
            missed = sorted(o for o in obs if not probe_match(o, pred) and
                            not (o[0] == "service-probe-failed" and o[1] in hosts))
            unfired = sorted(p for p in pred if p not in obs and ("service-probe-failed", p[1], "*") not in obs)
            cands.append((len(missed), len(unfired), size, combo, missed, unfired))
    cands.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
    # Drop supersets of an already perfect candidate (not minimal).
    ranked, perfect = [], []
    for c in cands:
        elems = {e for e in c[3]}
        if c[0] == 0 and any(p <= elems and p != elems for p in perfect):
            continue
        if c[0] == 0 and c[1] == 0:
            perfect.append(elems)
        ranked.append(c)
        if len(ranked) >= 5:
            break
    total = len(obs)
    out = []
    for n_missed, n_unfired, size, combo, missed, unfired in ranked:
        out.append({"elements": [n for _, n in combo], "kinds": [k for k, _ in combo],
                    "explains": f"{total - n_missed}/{total}", "unexplained_alarms": [list(x) for x in missed],
                    "predicted_but_not_fired": [list(x) for x in unfired]})
    best = out[0]
    return {"n_alarms": total, "best": best["elements"], "entities": best["elements"],
            "exact": best["explains"] == f"{total}/{total}" and not best["predicted_but_not_fired"],
            "candidates": out,
            "note": "a failed router raises interface-down + ospf-neighbor-down on each live neighbour's "
                    "interface facing it; a failed link raises them on both ends; a host named as a cause "
                    "means probe failures not explained by any network failure (host/firewall fault)"}


def parse_alarms_tool(text: str) -> dict[str, Any]:
    return {"alarms": parse_alarms(text)}


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------
TOOL_SPECS: dict[str, tuple[type[BaseModel], Callable[..., dict[str, Any]], str]] = {
    "lookup": (LookupArgs, lookup, ("Properties and neighbours of a router, host, interface (dev:if), or "
               "zone: addresses, zone, services, firewall rules, links, OSPF costs.")),
    "cypher": (CypherArgs, cypher, ("Run a read-only Cypher query on the graph (max 50 rows). Use for ad-hoc "
               "questions the other tools do not cover. Writes are refused.")),
    "paths": (PathsArgs, paths, ("All OSPF shortest paths (ECMP) from a source host to a destination host by "
              "cost, via the gateway routers.")),
    "reachability": (ReachArgs, reachability, ("Is the flow src -> dst on a service allowed? Returns the paths "
                     "and the firewall rule that decides it.")),
    "who_can_reach": (WhoArgs, who_can_reach, ("Which hosts can reach a destination host on a service.")),
    "what_can_reach_from": (FromArgs, what_can_reach_from, ("Which flows (destinations and services) a source "
                            "host can use.")),
    "blast_radius": (BlastArgs, blast_radius, ("What breaks when routers and/or links fail: recomputes OSPF "
                     "and lists broken flows in a scope, affected business services, unreachable hosts and "
                     "isolated routers.")),
    "correlate_alarms": (CorrelateArgs, correlate_alarms, ("Root-cause analysis: the minimal failed routers/"
                         "links (or host) that explain a set of alarms, ranked best-first. Pass the alarms "
                         "or the raw alarm text; with no arguments it uses the alarms found in the question.")),
    "parse_alarms": (ParseArgs, parse_alarms_tool,
                     "Extract alarm records from text lines like '<ts> interface-down on core1:eth3'."),
}


def run_tool(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Validate ``args`` against the tool's Pydantic model and run it. Errors come back as {'error': ...}."""
    if name not in TOOL_SPECS:
        return {"error": f"unknown tool {name!r}; tools: {sorted(TOOL_SPECS)}"}
    model, fn, _ = TOOL_SPECS[name]
    try:
        parsed = model(**(args or {}))
        kwargs = {k: getattr(parsed, k) for k in model.model_fields}
        return fn(**kwargs)
    except ValidationError as exc:
        return {"error": "invalid arguments: " + "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())}
    except ToolError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
