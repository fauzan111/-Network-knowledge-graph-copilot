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
