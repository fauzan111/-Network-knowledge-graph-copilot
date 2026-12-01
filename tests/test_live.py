"""Live fault injection tests. Unit tests are pure; `lab` tests need the project 4 Containerlab lab up."""

from __future__ import annotations

import pytest

from netkg import live
from netkg import tools as T

ALARMS = [
    {"id": "alm-001", "type": "interface-down", "device": "core1", "interface": "eth4",
     "ts": "2026-12-01T10:00:01Z", "severity": "major"},
    {"id": "alm-002", "type": "ospf-neighbor-down", "device": "core1", "interface": "eth4",
     "ts": "2026-12-01T10:00:02Z", "severity": "major"},
    {"id": "alm-003", "type": "service-probe-failed", "device": "web1", "service": "hq-web-https",
     "ts": "2026-12-01T10:00:09Z", "severity": "critical"},
]


# ---- pure unit tests -------------------------------------------------------------------------
def test_format_alarms():
    assert live.format_alarms(ALARMS).splitlines() == [
        "- 2026-12-01T10:00:01Z interface-down on core1:eth4",
        "- 2026-12-01T10:00:02Z ospf-neighbor-down on core1:eth4",
        "- 2026-12-01T10:00:09Z service-probe-failed on web1 service=hq-web-https",
    ]
    assert live.format_alarms([]) == ""


def test_incident_question_round_trips_through_parse_alarms():
    q = live.incident_question(ALARMS)
    got = T.parse_alarms(q)
    assert [(a["type"], a["device"], a["interface"], a["service"], a["ts"]) for a in got] == [
        (a["type"], a["device"], a.get("interface"), a.get("service"), a["ts"]) for a in ALARMS]
    assert "root cause" in q


def test_fault_targets_from_topology():
    t = live.FAULT_TARGETS
    assert set(t) == {"router-down", "link-down", "firewall-block"}
    assert set(t["router-down"]) == {"core1", "core2", "hq", "branch", "dc", "guest"}
    assert "core1-dc" in t["link-down"] and "dc-core1" not in t["link-down"]
    assert len(t["link-down"]) == 8
    assert "web1:443" in t["firewall-block"] and "db1:5432" in t["firewall-block"]
    assert not any(x.startswith(("hq-pc", "mgmt-pc")) for x in t["firewall-block"])  # no host firewall


def test_inject_rejects_bad_input():
    with pytest.raises(ValueError):
        live.inject("meteor-strike", "core1")
    with pytest.raises(ValueError):
        live.inject("link-down", "core1-guest")
    with pytest.raises(ValueError):
        live.inject("firewall-block", "web1:9999")


def test_lab_available_never_raises():
    assert isinstance(live.lab_available(), bool)


# ---- lab tests -------------------------------------------------------------------------------
needs_lab = pytest.mark.skipif(not live.lab_available(), reason="lab is down (make lab-up)")


def _link_canon(name: str) -> str:
    for a, ia, b, ib in live._topo().links:
        if live._link_name(a, b) == name:
            x, y = sorted((f"{a}:{ia}", f"{b}:{ib}"))
            return f"{x} <-> {y}"
    raise KeyError(name)


def _expected(kind: str, target: str) -> str:
    if kind == "link-down":
        return _link_canon(target)
    return target.split(":")[0]


@pytest.fixture
def lab_guard():
    live.restore_all()
    yield
    live.restore_all()


def _assert_baseline(base: dict) -> None:
    live._lab().wait_converged(timeout=90)
    now = live.baseline()
    assert now["ifaces"] == base["ifaces"]
    assert now["ospf"] == base["ospf"]
    assert now["services"] == base["services"] and all(base["services"].values())
    assert all(f == w for f, w in live._lab().ospf_full().values())


@pytest.mark.parametrize("kind,target", [
    ("router-down", "core1"), ("router-down", "guest"),
    ("link-down", "core1-dc"), ("link-down", "branch-core2"),
    ("firewall-block", "web1:443"), ("firewall-block", "db1:5432"),
])
@pytest.mark.lab
@needs_lab
def test_fault_cycle(lab_guard, kind, target):
    base = live.baseline()
    assert all(base["services"].values()), "lab is not healthy at the start"
    fault = live.inject(kind, target)
    try:
        alarms = live.collect_alarms(base, settle_s=60)
        assert alarms, "the fault raised no alarms"
        assert all(a["type"] in T._ALARM_TYPES and a["ts"].endswith("Z") for a in alarms)
        if kind == "router-down":   # a dead router is silent
            assert all(a["device"] != target for a in alarms if a["type"] != "service-probe-failed")
        if kind == "firewall-block":
            assert {a["type"] for a in alarms} == {"service-probe-failed"}
        res = T.correlate_alarms(alarms=alarms)
        assert res["best"] == [_expected(kind, target)], (live.format_alarms(alarms), res["candidates"][:2])
    finally:
        live.restore(fault)
    _assert_baseline(base)
    assert live._load_state() == []
