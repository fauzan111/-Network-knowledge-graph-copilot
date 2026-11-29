"""Checks on the generated benchmark file and on the pure helpers (no Batfish needed)."""

from __future__ import annotations

import json
import random
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from netchange.topology import Topology

from netkg.bench import (
    Question,
    canon_flow,
    canon_iface,
    canon_link,
    format_alarms,
    generate_alarms,
    parse_link,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "questions.jsonl"
CATEGORIES = {"lookup", "path", "reachability", "policy", "blast_radius", "alarm_rca", "unanswerable"}
FLOW_RE = re.compile(r"^[\w-]+ -> [\w-]+ (tcp|udp)/\d+$|^[\w-]+ -> [\w-]+ icmp$")
LINK_RE = re.compile(r"^[\w-]+:eth\d+ <-> [\w-]+:eth\d+$")


def tiny_topology() -> Topology:
    """core1 - r1, core1 - r2, r1 - r2 triangle; no hosts."""
    return Topology.model_validate({
        "name": "t",
        "zones": {},
        "hosts": {},
        "routers": {
            "core1": {"loopback": "10.0.0.1/32", "interfaces": {
                "eth1": {"address": "10.255.0.0/31", "peer": "r1"},
                "eth2": {"address": "10.255.0.2/31", "peer": "r2"}}},
            "r1": {"loopback": "10.0.0.2/32", "interfaces": {
                "eth1": {"address": "10.255.0.1/31", "peer": "core1"},
                "eth2": {"address": "10.255.0.4/31", "peer": "r2"}}},
            "r2": {"loopback": "10.0.0.3/32", "interfaces": {
                "eth1": {"address": "10.255.0.3/31", "peer": "core1"},
                "eth2": {"address": "10.255.0.5/31", "peer": "r1"}}},
        },
    })


T0 = datetime(2026, 11, 29, 3, 14, tzinfo=UTC)


def pairs(alarms: list[dict], typ: str) -> set[tuple[str, str]]:
    return {(a["device"], a["interface"]) for a in alarms if a["type"] == typ}


def test_canonical_formats() -> None:
    assert canon_iface("dc", "eth1") == "dc:eth1"
    assert canon_flow("a", "b", "tcp/443") == "a -> b tcp/443"
    assert canon_link("dc", "eth1", "core1", "eth4") == "core1:eth4 <-> dc:eth1"
    assert parse_link("core1:eth4 <-> dc:eth1") == ("core1", "eth4", "dc", "eth1")


def test_link_down_alarms() -> None:
    alarms = generate_alarms(tiny_topology(), [], [("core1", "eth1", "r1", "eth1")], [], random.Random(1), T0)
    assert pairs(alarms, "interface-down") == {("core1", "eth1"), ("r1", "eth1")}
    assert pairs(alarms, "ospf-neighbor-down") == {("core1", "eth1"), ("r1", "eth1")}
    assert len({a["id"] for a in alarms}) == len(alarms)


def test_router_down_alarms_only_on_neighbours() -> None:
    alarms = generate_alarms(tiny_topology(), ["core1"], [], [("svc", "r1")], random.Random(1), T0)
    assert pairs(alarms, "interface-down") == {("r1", "eth1"), ("r2", "eth1")}
    assert pairs(alarms, "ospf-neighbor-down") == {("r1", "eth1"), ("r2", "eth1")}
    assert not any(a["device"] == "core1" for a in alarms)
    probes = [a for a in alarms if a["type"] == "service-probe-failed"]
    assert probes[0]["service"] == "svc" and probes[0]["device"] == "r1"
    assert "service=svc" in format_alarms(alarms)


def test_alarms_deterministic() -> None:
    a = generate_alarms(tiny_topology(), ["r1"], [], [], random.Random(5), T0)
    b = generate_alarms(tiny_topology(), ["r1"], [], [], random.Random(5), T0)
    assert a == b


@pytest.fixture(scope="module")
def items() -> list[dict]:
    if not DATA.exists():
        pytest.skip("data/questions.jsonl not generated")
    return [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]


def test_schema_and_ids(items: list[dict]) -> None:
    qs = [Question.model_validate(i) for i in items]
    assert len({q.id for q in qs}) == len(qs)
    assert {q.category for q in qs} == CATEGORIES
    assert 100 <= len(qs) <= 140


def test_category_counts(items: list[dict]) -> None:
    minimum = {"lookup": 12, "path": 12, "reachability": 15, "policy": 12, "blast_radius": 20,
               "alarm_rca": 16, "unanswerable": 8}
    for cat, n in minimum.items():
        assert sum(i["category"] == cat for i in items) >= n, cat


def test_boolean_and_unanswerable(items: list[dict]) -> None:
    for i in items:
        if i["answer_type"] == "boolean":
            assert len(i["expected"]) == 1 and isinstance(i["expected"][0], bool)
        if i["category"] == "unanswerable":
            assert i["expected"] == [] and i["answer_type"] == "text"


def test_blast_radius_formats_and_empties(items: list[dict]) -> None:
    blast = [i for i in items if i["category"] == "blast_radius" and i["answer_type"] == "entities"]
    assert sum(not i["expected"] for i in blast) >= 3
    for i in blast:
        assert i["scenario"]["fail_nodes"] or i["scenario"]["fail_links"]
        for e in i["expected"]:
            assert FLOW_RE.match(e) or re.match(r"^[\w-]+$", e), e


def test_alarm_questions(items: list[dict]) -> None:
    rca = [i for i in items if i["category"] == "alarm_rca"]
    for i in rca:
        alarms = i["scenario"]["alarms"]
        assert alarms
        for a in alarms:
            assert {"id", "type", "device", "ts"} <= set(a)
            assert a["ts"] in i["question"] and a["type"] in i["question"]
        for e in i["expected"]:
            assert LINK_RE.match(e) or re.match(r"^[\w-]+$", e), e
    assert any(len(i["expected"]) == 2 for i in rca)
