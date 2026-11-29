"""Facts: pure-python parsing tests plus Batfish-backed checks (skipped when Batfish is down)."""

from __future__ import annotations

import pytest

from netkg import facts as F

NETWORK = F.network_dir_from_env()
needs_batfish = pytest.mark.skipif(not F.batfish_available(), reason="Batfish not reachable on localhost:9996")

IPT = """*filter
:INPUT DROP [0:0]
:FORWARD ACCEPT [0:0]
-A INPUT -s 10.1.99.0/24 -p icmp -j ACCEPT
-A INPUT -s 10.3.20.0/24 -p tcp --sport 5432 -j ACCEPT
-A INPUT -p tcp --dport 443 -d 10.3.10.10/32 -j DROP
COMMIT
"""


def test_parse_iptables_rules_and_policy():
    rules = F.parse_iptables("web1", IPT)
    assert [r["index"] for r in rules] == [0, 1, 2, 3]
    assert rules[0]["proto"] == "icmp" and rules[0]["src"] == "10.1.99.0/24" and rules[0]["dport"] is None
    assert rules[1]["sport"] == 5432 and rules[1]["dport"] is None
    assert rules[2]["action"] == "DROP" and rules[2]["dst"] == "10.3.10.10/32" and rules[2]["dport"] == 443
    assert [r["kind"] for r in rules] == ["rule", "rule", "rule", "policy"]
    assert rules[3]["action"] == "DROP" and rules[3]["src"] == "0.0.0.0/0" and rules[3]["line"].startswith("policy")


def test_parse_iptables_without_policy_has_no_pseudo_rule():
    assert len(F.parse_iptables("h", "-A INPUT -p tcp --dport 22 -j ACCEPT\n")) == 1


def test_smallest_zone_prefers_most_specific():
    zones = {"web": "10.3.10.0/24", "datacenter": "10.3.0.0/16", "internal": "10.0.0.0/8"}
    assert F.smallest_zone("10.3.10.10/24", zones) == "web"
    assert F.smallest_zone("10.3.99.1/24", zones) == "datacenter"
    assert F.smallest_zone("192.168.1.1/24", zones) is None


def test_parse_next_hop_and_bf_interface():
    assert F.parse_next_hop("interface eth1 ip 10.255.0.6") == ("10.255.0.6", "eth1")
    assert F.parse_next_hop("interface lo") == (None, "lo")
    assert F.split_bf_interface("core2[eth1]") == ("core2", "eth1")


def test_parse_frr_interfaces():
    text = "interface eth1\n ip ospf cost 50\n ip ospf passive\n!\ninterface eth2\n ip ospf area 0\n!\n"
    assert F.parse_frr_interfaces(text) == {"eth1": {"cost": 50, "passive": True}, "eth2": {}}


@pytest.fixture(scope="module")
def static():
    return F.build_static(NETWORK)


@pytest.mark.skipif(not NETWORK.exists(), reason="project 4 network directory not found")
class TestStatic:
    def test_links(self, static):
        links = static["links"]
        assert len(links) == 14
        host_links = [x for x in links if x["b_interface"] == "eth1" and x["b_device"] in {h["name"] for h in static["hosts"]}]
        assert len(host_links) == 6
        assert len({frozenset([(x["a_device"], x["a_interface"]), (x["b_device"], x["b_interface"])]) for x in links}) == 14

    def test_interfaces_and_zones(self, static):
        by_id = {f"{i['device']}:{i['name']}": i for i in static["interfaces"]}
        assert by_id["web1:eth1"]["zone"] == "web" and by_id["web1:eth1"]["kind"] == "host"
        assert by_id["core1:eth1"]["zone"] is None and by_id["core1:eth1"]["peer_interface"] == "eth1"
        assert by_id["core1:lo"]["kind"] == "loopback" and by_id["dc:eth3"]["peer_device"] == "web1"

    def test_firewall_and_policies(self, static):
        web = [r for r in static["firewall_rules"] if r["host"] == "web1"]
        assert web[-1]["action"] == "DROP" and web[-1]["index"] == len(web) - 1
        assert {p["kind"] for p in static["policies"]} == {"deny", "only", "require"}
        assert any(s["name"] == "HQ web access (HTTPS)" and s["id"] == "hq-web-https" for s in static["business_services"])


@needs_batfish
@pytest.mark.skipif(not NETWORK.exists(), reason="project 4 network directory not found")
def test_build_facts_against_batfish():
    facts = F.build_facts(NETWORK)
    assert len(facts["reachability"]) == 55
    flows = {(r["src_host"], r["dst_host"], r["service"]): r for r in facts["reachability"]}
    assert flows[("hq-pc", "web1", "tcp/443")]["allowed"]
    assert not flows[("guest-pc", "web1", "tcp/443")]["allowed"]
    assert flows[("hq-pc", "web1", "tcp/443")]["path"][0] == "hq-pc"
    assert len(facts["ospf_sessions"]) == 16 and facts["routes"]


@needs_batfish
@pytest.mark.skipif(not NETWORK.exists(), reason="project 4 network directory not found")
def test_build_facts_deterministic_and_ecmp():
    a, b = F.build_facts(NETWORK), F.build_facts(NETWORK)
    assert a == b
    row = next(r for r in a["reachability"] if (r["src_host"], r["dst_host"], r["service"]) == ("hq-pc", "db1", "icmp"))
    assert row["path"] == row["paths"][0]
    mids = {d for p in row["paths"] for d in p}
    assert len(row["paths"]) > 1 and {"core1", "core2"} <= mids
