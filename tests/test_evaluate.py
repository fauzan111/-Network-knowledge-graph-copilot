import json

import pytest

from netkg.copilot import Answer
from netkg.evaluate import expected_bool, load_questions, norm, prf, score, summarize


@pytest.mark.parametrize(("a", "b"), [
    ("core1", " Core1 "),
    ("hq-pc -> web1 tcp/443", "hq-pc->web1  tcp/443"),
    ("core1:eth1 <-> core2:eth1", "core2:eth1 <-> core1:eth1"),
    ("10.3.20.10", "10.3.20.10/24"),
    ("5", 5),
    ("5", "5.0"),
])
def test_norm_equivalences(a, b):
    assert norm(a) == norm(b)


def test_norm_keeps_distinct_values_distinct():
    assert norm("hq-pc -> web1 tcp/443") != norm("hq-pc -> web1 tcp/80")
    assert norm("core1") != norm("core10")


def test_prf():
    assert prf([], []) == (1.0, 1.0, 1.0)
    assert prf(["a", "b"], ["a"]) == (1.0, 0.5, pytest.approx(2 / 3))
    assert prf([], ["a"])[2] == 0.0
    assert prf(["a"], [])[2] == 0.0


Q_ENT = {"category": "path", "answer_type": "entities", "expected": ["core1", "dc"]}
Q_BOOL = {"category": "reachability", "answer_type": "boolean", "expected": [False]}
Q_UNANS = {"category": "unanswerable", "answer_type": "text", "expected": []}
Q_NUM = {"category": "lookup", "answer_type": "number", "expected": [6]}


def test_score_entities_exact_and_partial():
    assert score(Q_ENT, Answer(entities=["DC", "core1"]))["correct"]
    s = score(Q_ENT, Answer(entities=["core1"]))
    assert not s["correct"] and s["recall"] == 0.5


def test_score_boolean_none_is_wrong():
    assert score(Q_BOOL, Answer(boolean=False))["correct"]
    assert not score(Q_BOOL, Answer(boolean=None))["correct"]


def test_score_abstention():
    assert score(Q_UNANS, Answer(abstained=True))["correct"]
    assert score(Q_UNANS, Answer(text="80%"))["hallucinated"]
    assert score(Q_ENT, Answer(entities=["core1", "dc"], abstained=True))["false_abstain"]


def test_score_number_in_text_only():
    assert score(Q_NUM, Answer(text="There are 6 routers."))["correct"]
    assert not score(Q_NUM, Answer(text="There are 16 routers."))["correct"]


def test_summarize_counts():
    recs = [{"category": "path", "correct": True, "f1": 1.0, "latency_s": 1.0, "calls": 1,
             "input_tokens": 10, "output_tokens": 5},
            {"category": "unanswerable", "correct": False, "hallucinated": True, "latency_s": 3.0,
             "calls": 2, "input_tokens": 20, "output_tokens": 5}]
    s = summarize(recs)
    assert s["overall"]["accuracy"] == 0.5 and s["overall"]["hallucinated"] == 1
    assert s["path"]["mean_f1"] == 1.0 and s["unanswerable"]["mean_f1"] is None


def test_every_benchmark_expected_scores_perfectly():
    """The scorer must give full marks to the ground truth itself, in every answer type."""
    for q in load_questions():
        if q["category"] == "unanswerable":
            a = Answer(abstained=True)
        elif q["answer_type"] == "boolean":
            a = Answer(boolean=q["expected"][0])
            assert not score(q, Answer(boolean=not q["expected"][0]))["correct"], q["id"]
        else:
            a = Answer(entities=[json.dumps(x) if not isinstance(x, str | int) else str(x) for x in q["expected"]])
        assert score(q, a)["correct"], q["id"]


def test_expected_bool_reads_list_form():
    assert expected_bool({"expected": [False]}) is False
    assert expected_bool({"expected": [True]}) is True
    with pytest.raises(ValueError):
        expected_bool({"id": "x", "expected": [True, False]})


def test_domain_notes_names_match_facts():
    """The names every system is told must be exactly the ones in the network."""
    from netkg.copilot import DOMAIN_NOTES
    from netkg.graph import load_facts

    facts = load_facts()
    for key in ("routers", "hosts", "zones"):
        line = next(ln for ln in DOMAIN_NOTES.splitlines() if ln.strip().startswith(f"{key}:"))
        listed = [x.strip() for x in line.split(":", 1)[1].split(",")]
        assert listed == sorted(x["name"] for x in facts[key]), key


def test_parse_answer_flags_format_errors():
    from netkg.copilot import parse_answer

    assert parse_answer('{"entities": [], "boolean": null, "text": "", "abstained": false}').parse_ok
    assert not parse_answer("I think it is core1.").parse_ok


def test_crash_and_format_error_are_never_correct():
    """Reviewer finding: an empty-expected question used to score correct for a crash or bad JSON."""
    q_empty = {"category": "blast_radius", "answer_type": "entities", "expected": []}
    assert score(q_empty, Answer())["correct"]  # a real, well-formed "nothing breaks" answer
    assert not score(q_empty, Answer(), error="RuntimeError: boom")["correct"]
    s = score(q_empty, Answer(parse_ok=False))
    assert not s["correct"] and s["format_error"]
    u = score(Q_UNANS, Answer(abstained=True), error="boom")
    assert not u["correct"] and "hallucinated" not in u


@pytest.mark.parametrize(("text", "ok"), [
    ("There are 6 routers.", True),
    ("6.", True),
    ("13 routers, not 6 links", False),
    ("between 5 and 6 or 7", False),
    ("Router core1 has 6 neighbours", True),
])
def test_number_in_text_is_strict(text, ok):
    assert score(Q_NUM, Answer(text=text))["correct"] is ok


def test_subnet_does_not_match_host_address():
    q_host = {"category": "lookup", "answer_type": "text", "expected": ["10.3.20.10"]}
    q_net = {"category": "lookup", "answer_type": "entities", "expected": ["10.3.0.0/16"]}
    assert score(q_host, Answer(entities=["10.3.20.10/24"]))["correct"]
    assert not score(q_net, Answer(entities=["10.3.0.0/24"]))["correct"]
    assert score(q_net, Answer(entities=["10.3.0.0/16"]))["correct"]
    assert not score(q_host, Answer(text="10.3.20.10 or 10.3.20.11"))["correct"]


def test_always_empty_floor_matches_empty_share():
    from netkg.evaluate import always_empty_baseline

    floor = always_empty_baseline(load_questions())
    assert 0.25 <= floor["blast_radius"] <= 0.40
    assert floor["unanswerable"] == 0.0
