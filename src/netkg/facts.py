"""Build ``data/facts.json``: the single, deterministic fact base the graph and benchmark share.

Static structure (routers, links, zones, firewall rules, policies) is read from project 4's
network directory.  Dynamic behaviour (routes, OSPF sessions, host-to-host reachability) comes
from Batfish, so the facts describe what the network *does*, not just what the configs say.
Every list is sorted so a re-run on unchanged input produces a byte-identical file.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NETWORK = REPO_ROOT.parent / "AI network-change assistant with pre-deployment verification" / "network"
FACTS_PATH = REPO_ROOT / "data" / "facts.json"
SNAPSHOT_PREFIX = "kg-facts-"
BATFISH_HOST = "localhost"
BATFISH_PORT = 9996
DEFAULT_OSPF_COST = 10

# Readable names for the `require` invariants; unknown ids fall back to a title-cased id.
BUSINESS_NAMES = {
    "hq-web-http": "HQ web access (HTTP)",
    "hq-web-https": "HQ web access (HTTPS)",
    "web-db": "Web tier to database (PostgreSQL)",
    "mgmt-ssh-web1": "Management SSH to web server",
    "mgmt-ssh-db1": "Management SSH to database",
}


def network_dir_from_env() -> Path:
    """Source network directory, overridable so the graph can be built from another lab."""
    return Path(os.environ.get("NETKG_SOURCE_NETWORK", DEFAULT_NETWORK))


def batfish_available(host: str = BATFISH_HOST, port: int = BATFISH_PORT) -> bool:
    """Cheap TCP probe, so tests can skip instead of hanging when Batfish is down."""
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


# ---- pure parsing helpers -----------------------------------------------------------------------


def smallest_zone(address: str, zones: dict[str, str]) -> str | None:
    """Most specific zone containing ``address`` (zones overlap: 'datacenter' contains 'web')."""
    ip = ipaddress.ip_interface(address).ip
    best: tuple[int, str] | None = None
    for name, cidr in zones.items():
        net = ipaddress.ip_network(cidr)
        if ip in net and (best is None or net.prefixlen > best[0] or (net.prefixlen == best[0] and name < best[1])):
            best = (net.prefixlen, name)
    return best[1] if best else None


_POLICY_RE = re.compile(r"^:(\w+)\s+(ACCEPT|DROP)")
_OPTION_RE = re.compile(r"(-s|-d|-p|--sport|--dport|-j)\s+(\S+)")


def parse_iptables(host: str, text: str) -> list[dict[str, Any]]:
    """Parse the restricted INPUT-chain dialect into ordered rules.

    The final pseudo-rule carries the chain policy (src 0.0.0.0/0), because a default DROP is
    part of the answer to "why is this blocked?" and must be citable like any other rule.
    """
    rules: list[dict[str, Any]] = []
    policy: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if m := _POLICY_RE.match(line):
            if m.group(1) == "INPUT":
                policy = m.group(2)
            continue
        if not line.startswith("-A INPUT"):
            continue
        opts = dict(_OPTION_RE.findall(line))
        rules.append({
            "host": host,
            "index": len(rules),
            "action": opts.get("-j", "ACCEPT"),
            "src": opts.get("-s", "0.0.0.0/0"),
            "dst": opts.get("-d", "0.0.0.0/0"),
            "proto": opts.get("-p", "any"),
            "dport": int(opts["--dport"]) if "--dport" in opts else None,
            "sport": int(opts["--sport"]) if "--sport" in opts else None,
            "line": line, "kind": "rule",
        })
    if policy is not None:
        rules.append({
            "host": host, "index": len(rules), "action": policy, "src": "0.0.0.0/0", "dst": "0.0.0.0/0",
            "proto": "any", "dport": None, "sport": None, "line": f"policy INPUT {policy}", "kind": "policy",
        })
    return rules


def parse_frr_interfaces(text: str) -> dict[str, dict[str, Any]]:
    """Per-interface ``ip ospf cost`` / ``ip ospf passive`` overrides found in frr.conf."""
    out: dict[str, dict[str, Any]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if m := re.match(r"interface (\S+)", raw):
            current = m.group(1)
            out.setdefault(current, {})
        elif current and (m := re.match(r"ip ospf cost (\d+)", line)):
            out[current]["cost"] = int(m.group(1))
        elif current and line == "ip ospf passive":
            out[current]["passive"] = True
        elif raw and not raw[0].isspace() and not raw.startswith("interface"):
            current = None
    return out


def parse_next_hop(text: str) -> tuple[str | None, str | None]:
    """Batfish next-hop strings: 'interface eth1 ip 10.0.0.1', 'interface lo', 'ip 10.0.0.1'."""
    iface = re.search(r"interface (\S+)", text)
    ip = re.search(r"ip (\d+\.\d+\.\d+\.\d+)", text)
    return (ip.group(1) if ip else None, iface.group(1) if iface else None)


def split_bf_interface(text: str) -> tuple[str, str]:
    """'core2[eth1]' -> ('core2', 'eth1')."""
    m = re.match(r"(.+?)\[(.+)\]", str(text))
    if not m:
        raise ValueError(f"unexpected Batfish interface {text!r}")
    return m.group(1), m.group(2)


def build_static(network_dir: Path, ospf: dict[tuple[str, str], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Everything derivable without Batfish.  ``ospf`` (from Batfish) supplies cost/passive defaults."""
    from netchange.topology import load_topology

    topo = load_topology(network_dir)
    ospf = ospf or {}
    zones = dict(topo.zones)

    routers = [{"name": n, "loopback": r.loopback, "router_id": r.router_id} for n, r in topo.routers.items()]
    interfaces: list[dict[str, Any]] = []
    host_of_lan = {(h.router, h.router_if): n for n, h in topo.hosts.items()}
    for rname, r in topo.routers.items():
        frr = parse_frr_interfaces((network_dir / "routers" / rname / "frr.conf").read_text())
        interfaces.append({
            "device": rname, "name": "lo", "address": r.loopback,
            "network": str(ipaddress.ip_interface(r.loopback).network), "kind": "loopback",
            "peer_device": None, "peer_interface": None, "zone": None, "ospf_cost": None, "ospf_passive": False,
        })
        for ifname, i in r.interfaces.items():
            bf = ospf.get((rname, ifname), {})
            cfg = frr.get(ifname, {})
            if i.peer:
                peer_dev, peer_if = i.peer, _peer_if(topo, rname, ifname)
            else:
                peer_dev, peer_if = host_of_lan.get((rname, ifname)), "eth1"
            interfaces.append({
                "device": rname, "name": ifname, "address": i.address, "network": str(i.iface.network),
                "kind": "lan" if i.is_lan else "p2p", "peer_device": peer_dev, "peer_interface": peer_if,
                "zone": smallest_zone(i.address, zones) if i.is_lan else None,
                "ospf_cost": cfg.get("cost", bf.get("cost", DEFAULT_OSPF_COST)),
                "ospf_passive": bool(cfg.get("passive", bf.get("passive", False))),
            })
    for hname, h in topo.hosts.items():
        interfaces.append({
            "device": hname, "name": "eth1", "address": h.address,
            "network": str(ipaddress.ip_interface(h.address).network), "kind": "host",
            "peer_device": h.router, "peer_interface": h.router_if,
            "zone": smallest_zone(h.address, zones), "ospf_cost": None, "ospf_passive": False,
        })

    links = [
        {"a_device": a, "a_interface": ai, "b_device": b, "b_interface": bi,
         "network": str(topo.routers[a].interfaces[ai].iface.network)}
        for a, ai, b, bi in topo.links
    ]
    links += [
        {"a_device": h.router, "a_interface": h.router_if, "b_device": n, "b_interface": "eth1",
         "network": str(ipaddress.ip_interface(h.address).network)}
        for n, h in topo.hosts.items()
    ]

    hosts = [{
        "name": n, "address": h.address, "gateway": topo.gateway(n), "router": h.router,
        "zone": smallest_zone(h.address, zones),
        "services": [{"proto": "tcp", "port": p} for p in sorted(h.listen)], "firewall": h.firewall,
    } for n, h in topo.hosts.items()]

    rules: list[dict[str, Any]] = []
    for n, h in topo.hosts.items():
        if h.firewall:
            rules += parse_iptables(n, (network_dir / "hosts" / n / "iptables.rules").read_text())

    policies, services = build_policies(network_dir)
    return {
        "routers": sorted(routers, key=lambda x: x["name"]),
        "interfaces": sorted(interfaces, key=lambda x: (x["device"], x["name"])),
        "links": sorted(links, key=lambda x: (x["a_device"], x["a_interface"], x["b_device"])),
        "hosts": sorted(hosts, key=lambda x: x["name"]),
        "zones": [{"name": n, "cidr": c} for n, c in sorted(zones.items())],
        "firewall_rules": sorted(rules, key=lambda x: (x["host"], x["index"])),
        "policies": policies,
        "business_services": services,
    }


def _peer_if(topo, router: str, ifname: str) -> str:
    """Interface name on the far side of a point-to-point link."""
    for a, ai, b, bi in topo.links:
        if (a, ai) == (router, ifname):
            return bi
        if (b, bi) == (router, ifname):
            return ai
    raise KeyError(f"{router}:{ifname} is not on a p2p link")


def _as_list(x: Any) -> list[str]:
    return [x] if isinstance(x, str) else list(x)


def build_policies(network_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Policies and named business services from invariants.yml.

    ``from``/``to`` are always lists of zone or host names; for ``only`` rules ``from`` is the
    allow-list (``allowed_from``).  The ``routing`` section is control-plane health, not an
    access policy, so it is skipped.
    """
    inv = yaml.safe_load((network_dir / "invariants.yml").read_text())
    policies: list[dict[str, Any]] = []
    services: list[dict[str, Any]] = []
    for r in inv.get("deny", []):
        policies.append({"id": r["id"], "kind": "deny", "description": r.get("why", ""),
                         "from": _as_list(r["from"]), "to": _as_list(r["to"]), "ports": r.get("ports", "any")})
    for r in inv.get("only", []):
        policies.append({"id": r["id"], "kind": "only", "description": r.get("why", ""),
                         "from": _as_list(r["allowed_from"]), "to": _as_list(r["to"]), "ports": r["ports"]})
    for r in inv.get("require", []):
        name = BUSINESS_NAMES.get(r["id"], r["id"].replace("-", " ").capitalize())
        policies.append({"id": r["id"], "kind": "require", "description": f"{name} must keep working",
                         "from": [r["from"]], "to": [r["to"]], "ports": r["ports"]})
        services.append({"id": r["id"], "name": name, "src": r["from"], "dst": r["to"], "ports": r["ports"]})
    return sorted(policies, key=lambda p: (p["kind"], p["id"])), sorted(services, key=lambda s: s["name"])


# ---- Batfish-derived facts ----------------------------------------------------------------------


def _frame(bf, question, snap: str):
    return question.answer(snapshot=snap).frame()


def collect_batfish(network_dir: Path, static: dict[str, Any]) -> dict[str, Any]:
    """Routes, OSPF sessions and reachability from one Batfish snapshot (one upload, many queries)."""
    from netchange.configs import load_state
    from netchange.topology import load_topology
    from netchange.verify import Verifier, load_invariants
    from pybatfish.datamodel.flow import HeaderConstraints

    topo = load_topology(network_dir)
    state = load_state(network_dir, topo)
    ver = Verifier(topo, load_invariants(network_dir), host=BATFISH_HOST)
    snap = ver.load(state, f"{SNAPSHOT_PREFIX}{state.digest()}")
    bf = ver.bf

    ospf_cfg: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _frame(bf, bf.q.ospfInterfaceConfiguration(), snap).itertuples():
        dev, ifname = split_bf_interface(row.Interface)
        ospf_cfg[(dev, ifname)] = {"cost": int(row.OSPF_Cost), "passive": bool(row.OSPF_Passive)}

    routes = []
    router_names = set(topo.routers)
    for row in _frame(bf, bf.q.routes(), snap).itertuples():
        # Hosts have routes too, and 'local' entries are the device's own /32s; neither is a hop.
        if row.Node not in router_names or str(row.Protocol) == "local":
            continue
        nh_ip, nh_if = parse_next_hop(str(row.Next_Hop))
        routes.append({"router": row.Node, "network": str(row.Network), "next_hop_ip": nh_ip,
                       "next_hop_interface": nh_if, "protocol": str(row.Protocol), "metric": int(row.Metric)})
    routes.sort(key=lambda r: (r["router"], ipaddress.ip_network(r["network"]), r["next_hop_ip"] or "", r["next_hop_interface"] or ""))

    sessions = []
    for row in _frame(bf, bf.q.ospfSessionCompatibility(), snap).itertuples():
        dev, ifname = split_bf_interface(row.Interface)
        if not row.Remote_Interface:
            continue
        peer, peer_if = split_bf_interface(row.Remote_Interface)
        sessions.append({"router": dev, "interface": ifname, "peer_router": peer,
                         "peer_interface": peer_if, "status": str(row.Session_Status)})
    sessions.sort(key=lambda s: (s["router"], s["interface"]))

    hosts = {h["name"]: h for h in static["hosts"]}
    reach: list[dict[str, Any]] = []
    for dst, dh in hosts.items():
        specs = [f"{s['proto']}/{s['port']}" for s in dh["services"]] + ["icmp"]
        for src in hosts:
            if src == dst:
                continue
            for spec in specs:
                hdr = _headers(spec, dh["address"])
                ans = _frame(bf, bf.q.bidirectionalTraceroute(startLocation=src, headers=HeaderConstraints(**hdr)), snap)
                reach.append(_reach_row(src, dst, spec, ans))
    reach.sort(key=lambda r: (r["src_host"], r["dst_host"], r["service"]))
    return {"ospf_cfg": ospf_cfg, "routes": routes, "ospf_sessions": sessions, "reachability": reach}


def _headers(spec: str, address: str) -> dict[str, Any]:
    dst = str(ipaddress.ip_interface(address).ip)
    if spec == "icmp":
        return {"dstIps": dst, "ipProtocols": ["icmp"]}
    proto, port = spec.split("/")
    return {"dstIps": dst, "ipProtocols": [proto], "dstPorts": port}


def _reach_row(src: str, dst: str, spec: str, ans) -> dict[str, Any]:
    """Allowed iff every forward and reverse trace is ACCEPTED: stateless host firewalls
    need the reply to be permitted too, exactly as in netchange's ``flow_ok``.

    Under ECMP Batfish returns several forward traces; ``paths`` keeps every distinct device
    path (first-seen order, deterministic) and ``path`` is ``paths[0]``, kept for consumers
    that only want one example path.
    """
    allowed = not ans.empty
    paths: list[list[str]] = []
    for row in ans.itertuples():
        fwd, rev = row.Forward_Traces, row.Reverse_Traces
        for t in fwd:
            p = [h.node for h in t.hops]
            if p and p not in paths:
                paths.append(p)
        if any(t.disposition != "ACCEPTED" for t in fwd) or not rev or any(t.disposition != "ACCEPTED" for t in rev):
            allowed = False
    return {"src_host": src, "dst_host": dst, "service": spec, "allowed": allowed,
            "path": paths[0] if paths else [], "paths": paths}


def build_facts(network_dir: str | Path | None = None) -> dict[str, Any]:
    """Assemble the full contract-1 fact dictionary (needs Batfish for routes/reachability)."""
    nd = Path(network_dir) if network_dir else network_dir_from_env()
    bf = collect_batfish(nd, build_static(nd))
    facts = build_static(nd, bf["ospf_cfg"])
    facts["routes"] = bf["routes"]
    facts["ospf_sessions"] = bf["ospf_sessions"]
    facts["reachability"] = bf["reachability"]
    return facts


def main() -> None:
    facts = build_facts()
    FACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FACTS_PATH.write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")
    print(f"wrote {FACTS_PATH}")
    for key, value in facts.items():
        print(f"  {key}: {len(value)}")
    allowed = sum(r["allowed"] for r in facts["reachability"])
    print(f"  reachability allowed: {allowed}/{len(facts['reachability'])}")


if __name__ == "__main__":
    main()
