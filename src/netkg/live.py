"""Live fault injection and alarm collection on the project 4 Containerlab lab.

Inject a fault (router down, link down, host firewall block), poll the lab the way a monitoring system
would (interface oper state, OSPF neighbours, business-service probes), and turn what changed into
alarms in the format the copilot understands. Nothing here reads the benchmark or Batfish.

    from netkg import live
    base = live.baseline(); f = live.inject("link-down", "core1-dc")
    alarms = live.collect_alarms(base); live.restore(f)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import yaml
from netchange.lab import Lab, Probe, sh
from netchange.topology import Topology, load_topology

from netkg.facts import DEFAULT_NETWORK, REPO_ROOT

STATE_PATH = REPO_ROOT / "build" / "live_faults.json"
KINDS = ("router-down", "link-down", "firewall-block")
_SEVERITY = {"interface-down": "major", "ospf-neighbor-down": "major", "service-probe-failed": "critical"}


@dataclass
class Fault:
    kind: str       # "router-down" | "link-down" | "firewall-block"
    target: str     # router | "<a>-<b>" | "<host>:<port>"
    detail: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _topo() -> Topology:
    return load_topology(DEFAULT_NETWORK)


@lru_cache(maxsize=1)
def _lab() -> Lab:
    return Lab(_topo(), REPO_ROOT / "build" / "lab")


@lru_cache(maxsize=1)
def _require() -> list[dict[str, Any]]:
    inv = yaml.safe_load((DEFAULT_NETWORK / "invariants.yml").read_text())
    return list(inv.get("require", []))


def _link_name(a: str, b: str) -> str:
    return "-".join(sorted((a, b)))


def _build_targets() -> dict[str, list[str]]:
    t = _topo()
    hosts = [f"{h}:{p}" for h, x in t.hosts.items() if x.firewall for p in x.listen]
    return {"router-down": sorted(t.routers),
            "link-down": sorted(_link_name(a, b) for a, _, b, _ in t.links),
            "firewall-block": hosts}


FAULT_TARGETS: dict[str, list[str]] = _build_targets()


def _p2p_ifaces() -> dict[str, list[str]]:
    return {r: [i for i, x in rt.interfaces.items() if x.peer] for r, rt in _topo().routers.items()}


# --------------------------------------------------------------------------------------------
# Availability and snapshots
# --------------------------------------------------------------------------------------------
def lab_available() -> bool:
    """True when every lab container is running. Fast (one docker ps), never raises."""
    try:
        names = set(sh(["docker", "ps", "--format", "{{.Names}}"], check=False, timeout=8).split())
        lab = _lab()
        return all(lab.node(n) in names for n in [*_topo().routers, *_topo().hosts])
    except Exception:  # noqa: BLE001 - docker missing, daemon down, timeout
        return False


def _poll_router(r: str) -> dict[str, Any]:
    """Oper state of the router-router interfaces and the Full OSPF neighbours, or silent=True."""
    ifs = _p2p_ifaces()[r]
    cmd = ("for i in " + " ".join(ifs) + "; do echo \"$i $(cat /sys/class/net/$i/operstate 2>/dev/null)\"; done;"
           " echo ---; if pidof ospfd >/dev/null; then vtysh -c 'show ip ospf neighbor json'; else echo SILENT; fi")
    try:
        out = _lab().exec(r, cmd, timeout=15)
    except Exception:  # noqa: BLE001 - container unreachable counts as silent
        return {"silent": True, "ifaces": {}, "ospf": []}
    head, _, tail = out.partition("---")
    states = dict(line.split(None, 1) if " " in line.strip() else (line.strip(), "")
                  for line in head.strip().splitlines())
    if tail.strip() == "SILENT":
        return {"silent": True, "ifaces": {}, "ospf": []}
    full: list[str] = []
    try:
        for nbrs in json.loads(tail or "{}").get("neighbors", {}).values():
            full += [n["ifaceName"].split(":")[0] for n in nbrs if str(n.get("nbrState", "")).startswith("Full")]
    except (json.JSONDecodeError, KeyError):
        pass
    return {"silent": False, "ifaces": {i: s.strip() for i, s in states.items()}, "ospf": sorted(set(full))}


def _poll_services() -> dict[str, bool]:
    reqs = _require()
    probes = [Probe(r["from"], r["to"], r["ports"], "open") for r in reqs]
    done = _lab().run_probes(probes)
    return {r["id"]: p.ok for r, p in zip(reqs, done)}


def _snapshot() -> dict[str, Any]:
    routers = list(_topo().routers)
    with ThreadPoolExecutor(len(routers) + 1) as ex:
        svc = ex.submit(_poll_services)
        polled = dict(zip(routers, ex.map(_poll_router, routers)))
        services = svc.result()
    return {"routers": polled, "services": services}


def baseline() -> dict:
    """Healthy snapshot: oper state of each router-router interface, Full OSPF neighbours, service probes."""
    s = _snapshot()
    ifaces = {f"{r}:{i}": st for r, p in s["routers"].items() for i, st in p["ifaces"].items()}
    ospf = sorted(f"{r}:{i}" for r, p in s["routers"].items() for i in p["ospf"])
    return {"ts": _now(), "ifaces": ifaces, "ospf": ospf, "services": s["services"],
            "silent": sorted(r for r, p in s["routers"].items() if p["silent"])}


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------------
# Fault state file
# --------------------------------------------------------------------------------------------
def _load_state() -> list[dict]:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return []


def _save_state(items: list[dict]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(items, indent=1))


def _forget(f: Fault) -> None:
    _save_state([x for x in _load_state() if (x["kind"], x["target"]) != (f.kind, f.target)])


# --------------------------------------------------------------------------------------------
# Inject / restore
# --------------------------------------------------------------------------------------------
def _link_ends(target: str) -> tuple[str, str, str, str]:
    for a, ia, b, ib in _topo().links:
        if _link_name(a, b) == target:
            return a, ia, b, ib
    raise ValueError(f"unknown link {target!r}; valid: {FAULT_TARGETS['link-down']}")


def inject(kind: str, target: str) -> Fault:
    """Break the lab. router-down: all interfaces down + FRR stopped; link-down: one end down;
    firewall-block: iptables DROP on top of INPUT for tcp/<port> of a server."""
    if kind not in KINDS:
        raise ValueError(f"unknown fault kind {kind!r}; valid: {list(KINDS)}")
    if target not in FAULT_TARGETS[kind]:
        raise ValueError(f"invalid target {target!r} for {kind}; valid: {FAULT_TARGETS[kind]}")
    lab = _lab()
    if kind == "router-down":
        ifs = list(_topo().routers[target].interfaces)
        detail: dict[str, Any] = {"interfaces": ifs}
        # Record first: if anything below fails, restore_all can still undo it.
        _record(Fault(kind, target, detail))
        lab.exec(target, "pkill -STOP watchfrr; pkill ospfd; pkill zebra; pkill mgmtd; pkill staticd; "
                         + "; ".join(f"ip link set {i} down" for i in ifs) + "; true", check=False)
    elif kind == "link-down":
        a, ia, b, ib = _link_ends(target)
        detail = {"router": a, "interface": ia, "peer": b, "peer_interface": ib}
        _record(Fault(kind, target, detail))
        lab.exec(a, f"ip link set {ia} down")
    else:
        host, _, port = target.partition(":")
        detail = {"host": host, "port": int(port)}
        _record(Fault(kind, target, detail))
        lab.exec(host, f"iptables -I INPUT 1 -p tcp --dport {port} -j DROP")
    return Fault(kind, target, detail)


def _record(f: Fault) -> None:
    items = [x for x in _load_state() if (x["kind"], x["target"]) != (f.kind, f.target)]
    _save_state(items + [asdict(f)])


def restore(fault: Fault, wait: bool = True) -> None:
    """Undo exactly that fault. Waits for OSPF to be Full again unless wait=False."""
    lab = _lab()
    if fault.kind == "router-down":
        r = fault.target
        ifs = " ".join(_topo().routers[r].interfaces)
        # watchfrr is only paused (killing it ends the container, and veths do not survive that);
        # resuming it makes it restart the daemons that were killed.
        lab.exec(r, f"for i in {ifs}; do ip link set $i up; done; pkill -CONT watchfrr; "
                    "for n in $(seq 1 40); do pidof ospfd >/dev/null && pidof zebra >/dev/null && break; "
                    "sleep 1; done; true", check=False, timeout=90)
    elif fault.kind == "link-down":
        a, ia, _, _ = _link_ends(fault.target)
        lab.exec(a, f"ip link set {ia} up")
    elif fault.kind == "firewall-block":
        host, _, port = fault.target.partition(":")
        # -D fails once the rule is gone, so loop until no copy is left (idempotent).
        lab.exec(host, f"while iptables -D INPUT -p tcp --dport {port} -j DROP 2>/dev/null; do :; done; true",
                 check=False)
    else:
        raise ValueError(f"unknown fault kind {fault.kind!r}")
    _forget(fault)
    if wait and fault.kind != "firewall-block":
        lab.wait_converged(timeout=90)


def restore_all() -> None:
    """Undo every fault this module injected (from the state file), then wait for OSPF."""
    items = _load_state()
    errors = []
    for x in items:
        try:
            restore(Fault(x["kind"], x["target"], x.get("detail", {})), wait=False)
        except Exception as exc:  # noqa: BLE001 - keep restoring the rest
            errors.append(f"{x['kind']} {x['target']}: {exc}")
    if items:
        _lab().wait_converged(timeout=90)
    if errors:
        raise RuntimeError("restore_all could not undo: " + "; ".join(errors))


# --------------------------------------------------------------------------------------------
# Alarms
# --------------------------------------------------------------------------------------------
def _diff(base: dict, snap: dict) -> set[tuple[str, str, str, str]]:
    """(type, device, interface, service) keys that differ from the baseline. Silent routers raise none."""
    keys: set[tuple[str, str, str, str]] = set()
    for r, p in snap["routers"].items():
        if p["silent"]:
            continue
        for i, st in p["ifaces"].items():
            if base["ifaces"].get(f"{r}:{i}") == "up" and st != "up":
                keys.add(("interface-down", r, i, ""))
        for key in base["ospf"]:
            dev, _, ifc = key.partition(":")
            if dev == r and ifc not in p["ospf"]:
                keys.add(("ospf-neighbor-down", r, ifc, ""))
    for req in _require():
        if base["services"].get(req["id"]) and not snap["services"].get(req["id"], True):
            keys.add(("service-probe-failed", req["to"], "", req["id"]))
    return keys


def collect_alarms(base: dict, settle_s: float = 45) -> list[dict]:
    """Poll the lab until the alarm set has been stable for a while, or settle_s runs out.

    Each alarm's ts is when it was first seen. Returns [] if nothing differs from the baseline.
    """
    t0 = time.monotonic()
    first_seen: dict[tuple, str] = {}
    last_change = t0
    stable_for = 8.0
    while True:
        keys = _diff(base, _snapshot())
        now = time.monotonic()
        if keys != set(first_seen):
            last_change = now
        for k in keys:
            first_seen.setdefault(k, _now())
        for k in set(first_seen) - keys:   # cleared again (flapping): drop it
            del first_seen[k]
        if (first_seen and now - last_change >= stable_for) or now - t0 >= settle_s:
            break
        time.sleep(1.5)
    ordered = sorted(first_seen.items(), key=lambda kv: (kv[1], kv[0]))
    alarms = []
    for n, ((typ, dev, ifc, svc), ts) in enumerate(ordered, 1):
        a: dict[str, Any] = {"id": f"alm-{n:03d}", "type": typ, "device": dev}
        if ifc:
            a["interface"] = ifc
        if svc:
            a["service"] = svc
        a.update(ts=ts, severity=_SEVERITY[typ])
        alarms.append(a)
    return alarms


def format_alarms(alarms: list[dict]) -> str:
    """One line per alarm: '- <ts> <type> on <dev>[:<if>] [service=<id>]'."""
    lines = []
    for a in alarms:
        where = a["device"] + (f":{a['interface']}" if a.get("interface") else "")
        extra = f" service={a['service']}" if a.get("service") else ""
        lines.append(f"- {a['ts']} {a['type']} on {where}{extra}")
    return "\n".join(lines)


def incident_question(alarms: list[dict]) -> str:
    """Question text in the style the agent was benchmarked on (alarm root cause)."""
    return ("These alarms just fired.\n" + format_alarms(alarms) + "\n"
            "What is the root cause? Answer with router/host names, and write links as "
            "'devA:ifA <-> devB:ifB' with the two ends sorted.")
