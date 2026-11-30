"""Text RAG: unit tests for chunking/fact sheets need no services; marked tests skip if down."""

from __future__ import annotations

import pytest
from httpx import ConnectError
from ollama import ResponseError

from netkg import rag_text as R
from netkg.graph import FACTS_PATH, load_facts, neo4j_available

needs_facts = pytest.mark.skipif(not FACTS_PATH.exists(), reason="run `python -m netkg.facts` first")


@pytest.fixture(scope="module")
def facts():
    return load_facts()


@pytest.fixture(scope="module")
def corpus(facts):
    return R.build_corpus(facts)


@needs_facts
def test_ids_unique_stable_and_budgeted(facts, corpus):
    ids = [c.id for c in corpus]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in R.build_corpus(facts)]
    assert all(R.est_tokens(c.text) <= R.MAX_TOKENS for c in corpus)
    assert {c.source for c in corpus} == {"runbook", "config", "facts"}
    assert any(i.startswith("facts:router:core1#routes") for i in ids)
    assert any(i.startswith("runbook:03-security-policy#") for i in ids)


def test_pack_splits_oversized_block():
    pieces = R._pack(["x" * 10000])
    assert len(pieces) > 1 and all(R.est_tokens(p) <= R.MAX_TOKENS for p in pieces)


@needs_facts
def test_core1_sheet_lists_ospf_neighbours(corpus):
    text = next(c.text for c in corpus if c.id == "facts:router:core1#ospf")
    for n in ("core2", "hq", "branch", "dc"):
        assert f"OSPF neighbour {n}" in text


@needs_facts
def test_web1_rules_in_order(facts, corpus):
    text = next(c.text for c in corpus if c.id == "facts:host:web1#firewall")
    lines = [r["line"] for r in sorted((r for r in facts["firewall_rules"] if r["host"] == "web1"),
                                        key=lambda r: r["index"])]
    positions = [text.index(ln) for ln in lines]
    assert positions == sorted(positions)


@needs_facts
def test_reachability_sheet_covers_every_flow(facts, corpus):
    text = "\n".join(c.text for c in corpus if c.id.startswith("facts:reach:"))
    assert text.count("ALLOWED") + text.count("DENIED") == len(facts["reachability"])


@pytest.fixture(scope="module")
def driver():
    if not neo4j_available():
        pytest.skip("Neo4j not reachable")
    from netkg.graph import get_driver
    with get_driver() as d:
        try:
            R.build_index(d)
        except (ResponseError, ConnectError, OSError) as e:  # Ollama down
            pytest.skip(f"embedding unavailable: {e}")
        yield d


@pytest.mark.neo4j
@needs_facts
def test_index_builds_and_is_idempotent(driver, corpus):
    stats = R.build_index(driver)
    assert stats["embedded"] == 0 and stats["deleted"] == 0
    recs, _, _ = driver.execute_query("MATCH (d:Doc) RETURN count(d) AS n")
    assert recs[0]["n"] == len(corpus)


@pytest.mark.neo4j
@needs_facts
def test_retrieval_finds_web1_chunk(driver):
    docs = R.retrieve(driver, "firewall rules on web1", k=5)
    assert docs and any("web1" in d["id"] for d in docs)


@pytest.mark.llm
@pytest.mark.neo4j
@needs_facts
def test_end_to_end_answer(driver):
    rag = R.TextRAG(driver=driver)
    ans = rag.answer("Which routers are OSPF neighbours of core1?")
    assert ans.citations
    assert ans.text or ans.entities
