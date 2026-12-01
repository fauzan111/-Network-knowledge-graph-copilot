"""UI helper tests (no Streamlit) plus one AppTest smoke test."""

from __future__ import annotations

import pandas as pd
import pytest

from netkg import app_helpers as H


def test_system_label():
    assert H.system_label("agent__qwen3.5-9b") == "Tool agent"
    assert H.system_label("text_rag__x") == "Text RAG"
    assert H.system_label("weird") == "weird"


def test_accuracy_table_and_floor():
    summary = H.load_summary()
    assert summary
    floor = H.floor_from_questions()
    t = H.accuracy_table(summary, floor)
    assert H.FLOOR in t.columns and "Tool agent" in t.columns
    assert t.index[0] == "overall"
    assert ((t.dropna() >= 0) & (t.dropna() <= 1)).all().all()
    long = H.long_accuracy(t)
    assert set(long.columns) == {"category", "system", "accuracy"}
    assert "overall" not in set(long["category"])
    dom, rng = H.color_scale(list(t.columns))
    assert len(dom) == len(rng) == len(set(rng))


def test_cost_table():
    c = H.cost_table(H.load_summary())
    assert "Tokens / question" in c.index and c.shape[1] == 3


def _frame():
    return H.results_frame(H.load_records(), H.load_questions())


def test_results_frame_and_filters():
    df = _frame()
    assert len(df) == 3 * 146
    assert df["question"].str.len().gt(0).all()
    wrong = H.filter_results(df, correctness="wrong")
    right = H.filter_results(df, correctness="correct")
    assert len(wrong) + len(right) == len(df)
    one = H.filter_results(df, "policy", "Tool agent", "all")
    assert set(one["category"]) == {"policy"} and set(one["system"]) == {"Tool agent"}
    assert len(H.filter_results(df)) == len(df)


def test_format_answer():
    assert H.format_answer({"abstained": True}) == "(abstained)"
    assert H.format_answer({"boolean": False}) == "no"
    assert H.format_answer({"entities": ["a", "b"]}) == "a, b"
    assert H.format_answer({}) == "(empty)"


def test_topology_dot_and_frames():
    from netkg.graph import load_facts
    facts = load_facts()
    dot = H.topology_dot(facts)
    assert dot.startswith("graph network {") and dot.rstrip().endswith("}")
    for r in facts["routers"]:
        assert f'"{r["name"]}"' in dot
    assert dot.count(" -- ") == len(facts["links"])
    assert H.ROLE_COLORS["core router"] in dot and H.ROLE_COLORS["firewalled host"] in dot
    assert len(H.zones_frame(facts)) == len(facts["zones"])
    assert len(H.services_frame(facts)) == len(facts["business_services"])
    assert {"from", "to"} <= set(H.policies_frame(facts).columns)


def test_alarms_and_diagnosis():
    df = H.alarms_frame([{"id": "1", "type": "interface-down", "device": "core1", "ts": 1.0,
                          "severity": "major"}])
    assert df.loc[0, "device"] == "core1" and pd.isna(df.loc[0, "interface"])
    link = {"router": "dc", "interface": "eth1", "peer": "core1", "peer_interface": "eth4"}
    assert H.expected_element("link-down", "core1-dc", link) == "core1:eth4 <-> dc:eth1"
    assert H.diagnosis_matches(["dc:eth1 <-> core1:eth4"], "link-down", "core1-dc", link)
    assert not H.diagnosis_matches(["core1", "dc"], "link-down", "core1-dc", link)  # names both ends only
    assert H.diagnosis_matches(["core2"], "router-down", "core2", {"interfaces": []})
    assert not H.diagnosis_matches(["core2", "core1"], "router-down", "core2", {"interfaces": []})
    assert H.diagnosis_matches(["web1"], "firewall-block", "web1:443", {"host": "web1", "port": 443})


def test_usage_line():
    assert H.usage_line(2.0, {"calls": 2, "input_tokens": 1000, "output_tokens": 5}) == (
        "2.0 s, 2 LLM calls, 1,005 tokens")


def test_app_smoke():
    apptest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = apptest.from_file(str(H.ROOT / "streamlit_app.py"), default_timeout=90)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
