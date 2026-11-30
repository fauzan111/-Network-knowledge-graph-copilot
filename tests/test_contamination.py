"""No worked solutions to benchmark questions inside the systems' prompts or tool descriptions.

Reviewer finding (M3): a text2cypher few-shot example returned exactly one question's expected answer,
and a link-format example in the agent prompt was another question's answer. These tests keep every
prompt example away from the benchmark answers. (Tests may read questions.jsonl; systems may not.)
"""

import json
import re
from pathlib import Path

import pytest

from netkg.graph import EXAMPLE_QUERIES

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [json.loads(x) for x in (ROOT / "data" / "questions.jsonl").read_text().splitlines() if x.strip()]
SYSTEM_SOURCES = ["copilot.py", "graph.py", "rag_text.py", "text2cypher.py", "tools.py", "agent.py"]


def _canon(x) -> str:
    s = re.sub(r"\s+", " ", str(x).strip()).lower()
    if "<->" in s:
        s = " <-> ".join(sorted(p.strip() for p in s.split("<->")))
    return s


ANSWER_SETS = {frozenset(_canon(e) for e in q["expected"]): q["id"]
               for q in QUESTIONS if q["category"] != "unanswerable" and q["answer_type"] != "boolean"
               and q["expected"]}


def _all_examples() -> list[tuple[str, str]]:
    examples = list(EXAMPLE_QUERIES)
    try:
        from netkg import text2cypher
        examples += list(getattr(text2cypher, "EXTRA_EXAMPLES", []))
    except ImportError:
        pass
    return examples


FACTS = json.loads((ROOT / "data" / "facts.json").read_text())
NAMES = {x["name"] for k in ("routers", "hosts", "zones") for x in FACTS[k]}
_STRING = re.compile(r"'([^']*)'|\"([^\"]*)\"")


@pytest.mark.parametrize(("question", "cypher"), _all_examples())
def test_few_shot_examples_name_no_network_element(question, cypher):
    """Examples teach query patterns with $parameters; a hard-coded router, host, zone, flow or link
    turns an example into a copyable worked solution (as happened with 7 examples in M3)."""
    for m in _STRING.finditer(cypher):
        lit = m.group(1) if m.group(1) is not None else m.group(2)
        tokens = set(re.split(r"[\s:>-]+|<->|->", lit)) | {lit}
        assert not (tokens & NAMES), f"example {question!r} hard-codes {lit!r}; use a $parameter"
    named = [n for n in NAMES if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", question)]
    assert not named, f"example question {question!r} names {named}; use a $parameter"


def test_no_link_or_flow_literal_is_a_single_answer():
    singles = {next(iter(s)): qid for s, qid in ANSWER_SETS.items() if len(s) == 1}
    literal = re.compile(r"[\w.-]+:[\w.-]+\s*<->\s*[\w.-]+:[\w.-]+|[\w-]+ -> [\w-]+ (?:tcp/\d+|udp/\d+|icmp)")
    for name in SYSTEM_SOURCES:
        path = ROOT / "src" / "netkg" / name
        if not path.exists():
            continue
        for m in literal.finditer(path.read_text()):
            assert _canon(m.group(0)) not in singles, (
                f"{name}: literal {m.group(0)!r} is the whole answer of {singles.get(_canon(m.group(0)))}")
