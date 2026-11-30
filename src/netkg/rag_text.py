"""Text RAG baseline: chunk runbooks, native configs and generated fact sheets, embed them into
Neo4j ``(:Doc)`` nodes and answer from the top-k chunks.

Corpus = what a real ops team would have as documents.  It is built from ``runbooks/*.md``, the
project 4 native configs (FRR, iptables, topology.yml, invariants.yml) and plain-text fact sheets
generated from ``data/facts.json`` (the same data the graph is built from).  It never reads the
benchmark questions and never calls Batfish.

CLI: ``python -m netkg.rag_text index`` and ``python -m netkg.rag_text ask "question"``.
"""

from __future__ import annotations

import hashlib
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import OllamaEmbeddings
from neo4j import Driver

from netkg.copilot import ANSWER_FORMAT, DOMAIN_NOTES, EMBED_MODEL, LLM, OLLAMA_URL, Answer, parse_answer
from netkg.graph import FACTS_PATH, REPO_ROOT, get_driver, load_facts

RUNBOOK_DIR = REPO_ROOT / "runbooks"
NETWORK_DIR = (REPO_ROOT.parent / "AI network-change assistant with pre-deployment verification" / "network")
INDEX_NAME = "doc_embeddings"
EMBED_DIM = 1024
MAX_TOKENS = 600     # hard budget per chunk (estimated)
TARGET_TOKENS = 450  # packing target


def est_tokens(text: str) -> int:
    """Cheap, conservative token estimate (configs and IPs tokenize poorly: ~3 chars/token)."""
    return -(-len(text) // 3)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str  # runbook | config | facts
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def _pack(blocks: list[str], limit: int = TARGET_TOKENS) -> list[str]:
    """Greedily join blocks (separated by newlines) into pieces under ``limit`` tokens.
    A single oversized block is split on line, then hard-split on characters."""
    pieces: list[str] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            pieces.append("\n".join(cur))
            cur.clear()

    for blk in blocks:
        if est_tokens(blk) > MAX_TOKENS - 40:
            flush()
            lines = blk.split("\n")
            if len(lines) == 1:
                step = (MAX_TOKENS - 60) * 3
                lines = [blk[i:i + step] for i in range(0, len(blk), step)]
            blocks_in = lines
        else:
            blocks_in = [blk]
        for b in blocks_in:
            if cur and est_tokens("\n".join(cur + [b])) > limit:
                flush()
            cur.append(b)
    flush()
    return pieces


def _make(prefix: str, source: str, header: str, pieces: list[str]) -> list[Chunk]:
    """Chunk ids: ``prefix`` when one piece, else ``prefix.1``, ``prefix.2``... ; text gets a header."""
    out = []
    for i, p in enumerate(pieces, 1):
        cid = prefix if len(pieces) == 1 else f"{prefix}.{i}"
        out.append(Chunk(cid, source, f"[{cid}] {header}\n{p}"))
    return out


# --------------------------------------------------------------------------- runbooks


def chunk_runbook(name: str, text: str) -> list[Chunk]:
    """Split by markdown heading; the document title is repeated in each chunk header."""
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), name)
    sections: list[list[str]] = [[]]
    for ln in text.splitlines():
        if ln.startswith("## ") and sections[-1]:
            sections.append([])
        sections[-1].append(ln)
    chunks: list[Chunk] = []
    for n, sec in enumerate(sections, 1):
        body = "\n".join(sec).strip()
        if not body:
            continue
        paras = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
        sec_head = next((ln.lstrip("# ").strip() for ln in sec if ln.startswith("#")), title)
        chunks += _make(f"runbook:{name}#{n}", "runbook", f"Runbook '{title}' / {sec_head}", _pack(paras))
    return chunks


# --------------------------------------------------------------------------- configs


def chunk_frr(router: str, text: str) -> list[Chunk]:
    """FRR config: stanzas are separated by ``!`` lines; small stanzas are packed together."""
    stanzas, cur = [], []
    for ln in text.splitlines():
        if ln.strip() == "!":
            if cur:
                stanzas.append("\n".join(cur))
            cur = []
        else:
            cur.append(ln)
    if cur:
        stanzas.append("\n".join(cur))
    return _make(f"config:frr:{router}", "config", f"FRR running config of router {router} (frr.conf)",
                 _pack(stanzas))


def chunk_plain(prefix: str, header: str, text: str, source: str = "config") -> list[Chunk]:
    """Generic file: blank-line separated blocks, else single lines."""
    blocks = [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
    return _make(prefix, source, header, _pack(blocks))


def chunk_yaml_top(prefix: str, header: str, text: str) -> list[Chunk]:
    """YAML: split on top-level keys, then on list items inside oversized sections."""
    secs: list[list[str]] = [[]]
    for ln in text.splitlines():
        if ln and not ln[0].isspace() and not ln.startswith(("#", "-")) and secs[-1]:
            secs.append([])
        secs[-1].append(ln)
    blocks: list[str] = []
    for sec in secs:
        body = "\n".join(sec).rstrip()
        if est_tokens(body) <= TARGET_TOKENS:
            blocks.append(body)
            continue
        key, rest = sec[0], sec[1:]
        items: list[list[str]] = []
        for ln in rest:
            if re.match(r"^\s{0,2}-\s", ln) or not items:
                items.append([])
            items[-1].append(ln)
        blocks += ["\n".join([key] + it) for it in items]
    # drop file-header comments and trivial one-line blocks (e.g. ``name: acme``)
    blocks = ["\n".join(ln for ln in b.splitlines() if not ln.lstrip().startswith("#")).strip()
              for b in blocks]
    blocks = [b for b in blocks if len(b.splitlines()) > 1]
    return _make(prefix, "config", header, _pack(blocks))


def config_chunks(network_dir: Path = NETWORK_DIR) -> list[Chunk]:
    out: list[Chunk] = []
    for f in sorted(network_dir.glob("routers/*/frr.conf")):
        out += chunk_frr(f.parent.name, f.read_text())
    for f in sorted(network_dir.glob("hosts/*/iptables.rules")):
        out += chunk_plain(f"config:iptables:{f.parent.name}", f"iptables rules of host {f.parent.name}",
                           f.read_text())
    for fname, key, hdr in [("topology.yml", "config:topology", "Lab topology (topology.yml): nodes and links"),
                            ("invariants.yml", "config:invariants", "Policy invariants (invariants.yml)")]:
        p = network_dir / fname
        if p.exists():
            out += chunk_yaml_top(key, hdr, p.read_text())
    return out


# --------------------------------------------------------------------------- fact sheets


def _router_sheets(f: dict[str, Any]) -> list[Chunk]:
    out: list[Chunk] = []
    for r in f["routers"]:
        n = r["name"]
        ifs = [i for i in f["interfaces"] if i["device"] == n]
        lines = [f"Router {n}: loopback {r['loopback']}, OSPF router-id {r['router_id']}."]
        out += _make(f"facts:router:{n}#summary", "facts", f"Fact sheet, router {n}", lines)
        rows = []
        for i in ifs:
            peer = f", connected to {i['peer_device']}:{i['peer_interface']}" if i.get("peer_device") else ""
            zone = f", zone {i['zone']}" if i.get("zone") else ""
            ospf = "passive" if i.get("ospf_passive") else "active"
            rows.append(f"{n}:{i['name']} address {i['address']} network {i['network']} kind {i['kind']}"
                        f"{peer}{zone}, OSPF cost {i['ospf_cost']} ({ospf})")
        out += _make(f"facts:router:{n}#interfaces", "facts", f"Fact sheet, interfaces of router {n}",
                     _pack(rows))
        sess = [s for s in f["ospf_sessions"] if s["router"] == n]
        rows = [f"{n} OSPF neighbour {s['peer_router']} via {n}:{s['interface']} "
                f"(peer {s['peer_router']}:{s['peer_interface']}) state {s['status']}" for s in sess]
        head = f"Router {n} has {len(sess)} OSPF neighbours: " + ", ".join(s["peer_router"] for s in sess)
        out += _make(f"facts:router:{n}#ospf", "facts", f"Fact sheet, OSPF neighbours of router {n}",
                     _pack([head] + rows))
        rows = [f"{n}: {x['network']} via {x['next_hop_ip'] or 'connected'} dev {x['next_hop_interface']} "
                f"proto {x['protocol']} metric {x['metric']}"
                for x in sorted((x for x in f["routes"] if x["router"] == n), key=lambda x: x["network"])]
        out += _make(f"facts:router:{n}#routes", "facts", f"Fact sheet, routing table of router {n}",
                     _pack(rows))
    return out


def _host_sheets(f: dict[str, Any]) -> list[Chunk]:
    out: list[Chunk] = []
    for h in f["hosts"]:
        n = h["name"]
        svc = ", ".join(f"{s['proto']}/{s['port']}" for s in h["services"]) or "none"
        fw = "yes" if h["firewall"] else "no"
        intro = (f"Host {n}: address {h['address']}, zone {h['zone']}, default gateway {h['gateway']} "
                 f"(router {h['router']}). Listening services: {svc}. Host firewall: {fw}.")
        lines = [intro]
        bs = [b for b in f["business_services"] if n in (b["src"], b["dst"])]
        for b in bs:
            lines.append(f"Business service {b['id']} ('{b['name']}'): {b['src']} -> {b['dst']} {b['ports']}.")
        out += _make(f"facts:host:{n}#summary", "facts", f"Fact sheet, host {n}", _pack(lines))
        rules = sorted((r for r in f["firewall_rules"] if r["host"] == n), key=lambda r: r["index"])
        if rules:
            rows = [f"{n} firewall rule {r['index']} (evaluated in this order): {r['line']}" for r in rules]
            out += _make(f"facts:host:{n}#firewall", "facts",
                         f"Fact sheet, firewall rules of host {n} in order (first match wins)", _pack(rows))
    return out


def _policy_sheets(f: dict[str, Any]) -> list[Chunk]:
    rows = [f"Business service {b['id']}: name '{b['name']}', source {b['src']}, destination {b['dst']}, "
            f"ports {b['ports']}" for b in f["business_services"]]
    out = _make("facts:business-services#all", "facts", "Fact sheet, business services", _pack(rows))
    rows = [f"Zone {z['name']}: {z['cidr']}" for z in f["zones"]]
    out += _make("facts:zones#all", "facts", "Fact sheet, address zones", _pack(rows))
    rows = [f"Policy {p['id']} ({p['kind']}): {p['description']} from {p['from']} to {p['to']} "
            f"ports {p['ports']}" for p in f["policies"]]
    out += _make("facts:policies#all", "facts", "Fact sheet, policies", _pack(rows))
    rows = [f"Link {x['a_device']}:{x['a_interface']} <-> {x['b_device']}:{x['b_interface']} "
            f"network {x['network']}" for x in f["links"]]
    out += _make("facts:links#all", "facts", "Fact sheet, physical links", _pack(rows))
    return out


def _reachability_sheets(f: dict[str, Any]) -> list[Chunk]:
    out: list[Chunk] = []
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in f["reachability"]:
        by_src.setdefault(r["src_host"], []).append(r)
    for src, flows in sorted(by_src.items()):
        rows = []
        for r in sorted(flows, key=lambda r: (r["dst_host"], r["service"])):
            paths = r.get("paths") or ([r["path"]] if r.get("path") else [])
            ptxt = " | ".join(" > ".join(p) for p in paths) or "no path"
            rows.append(f"{r['src_host']} -> {r['dst_host']} {r['service']}: "
                        f"{'ALLOWED' if r['allowed'] else 'DENIED'}; forward path(s): {ptxt}")
        out += _make(f"facts:reach:{src}", "facts",
                     f"Reachability sheet, flows from {src} (exported flow table)", _pack(rows))
    return out


def fact_chunks(facts: dict[str, Any]) -> list[Chunk]:
    return _router_sheets(facts) + _host_sheets(facts) + _policy_sheets(facts) + _reachability_sheets(facts)


def runbook_chunks(directory: Path = RUNBOOK_DIR) -> list[Chunk]:
    out: list[Chunk] = []
    for f in sorted(directory.glob("*.md")):
        out += chunk_runbook(f.stem, f.read_text())
    return out


def build_corpus(facts: dict[str, Any] | None = None) -> list[Chunk]:
    chunks = runbook_chunks() + config_chunks() + fact_chunks(facts or load_facts(FACTS_PATH))
    ids = [c.id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids")
    return chunks


# --------------------------------------------------------------------------- index


def embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


def build_index(driver: Driver, chunks: list[Chunk] | None = None, emb: OllamaEmbeddings | None = None,
                ) -> dict[str, int]:
    """Idempotent: embeds only new/changed chunks, deletes stale Doc ids, touches only :Doc nodes."""
    chunks = chunks if chunks is not None else build_corpus()
    driver.execute_query("CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Doc) REQUIRE d.id IS UNIQUE")
    driver.execute_query(
        f"CREATE VECTOR INDEX {INDEX_NAME} IF NOT EXISTS FOR (d:Doc) ON d.embedding "
        f"OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBED_DIM}, `vector.similarity_function`: 'cosine'}}}}")
    recs, _, _ = driver.execute_query(
        "MATCH (d:Doc) RETURN d.id AS id, d.hash AS hash, d.embed_model AS model, "
        "d.embedding IS NOT NULL AS has")
    have = {r["id"]: (r["hash"], r["model"], r["has"]) for r in recs}
    want = {c.id for c in chunks}
    stale = [i for i in have if i not in want]
    if stale:
        driver.execute_query("MATCH (d:Doc) WHERE d.id IN $ids DETACH DELETE d", ids=stale)
    todo = [c for c in chunks if have.get(c.id) != (c.hash, EMBED_MODEL, True)]
    if todo:
        emb = emb or embedder()
        vectors: list[list[float]] = []
        for i in range(0, len(todo), 16):
            vectors += emb.embed_documents([c.text for c in todo[i:i + 16]])
        rows = [{"id": c.id, "source": c.source, "text": c.text, "hash": c.hash, "embedding": v}
                for c, v in zip(todo, vectors, strict=True)]
        driver.execute_query(
            "UNWIND $rows AS r MERGE (d:Doc {id: r.id}) "
            f"SET d.source = r.source, d.text = r.text, d.hash = r.hash, d.embed_model = '{EMBED_MODEL}', "
            "d.embedding = r.embedding", rows=rows)
    return {"chunks": len(chunks), "embedded": len(todo), "deleted": len(stale)}


def retrieve(driver: Driver, question: str, k: int = 8, emb: OllamaEmbeddings | None = None,
             llm: LLM | None = None) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    vec = (emb or embedder()).embed_query(question)
    if llm is not None:
        llm.record_embed(time.perf_counter() - t0)
    recs, _, _ = driver.execute_query(
        "CALL db.index.vector.queryNodes($index, $k, $vec) YIELD node, score "
        "RETURN node.id AS id, node.source AS source, node.text AS text, score ORDER BY score DESC",
        index=INDEX_NAME, k=k, vec=vec)
    return [dict(r) for r in recs]


# --------------------------------------------------------------------------- answering

SYSTEM = """\
You are a network operations assistant. Answer ONLY from the document excerpts provided: runbooks,
device configs and exported fact sheets of one network. Do not use outside knowledge about this
network. If the question describes a hypothetical failure (a device or link going down) or lists
alarms that fired, you must still reason about it from the documents (topology, links, OSPF
neighbours, routing tables, forward paths, firewall rules). If the excerpts do not contain enough
information to answer, set abstained to true instead of guessing.

Examples of the output format (generic, unrelated to this network):
Q: Which hosts are in zone lab? -> {"entities": ["pc1", "pc2"], "boolean": null, "text": "pc1 and pc2.", "abstained": false}
Q: Is tcp/22 on srv1 open from pc1? -> {"entities": [], "boolean": true, "text": "Rule 2 accepts it.", "abstained": false}

""" + DOMAIN_NOTES + "\n\n" + ANSWER_FORMAT


class TextRAG:
    name = "text_rag"

    def __init__(self, llm: LLM | None = None, k: int = 8, driver: Driver | None = None) -> None:
        self.llm = llm or LLM()
        self.k = k
        self._driver = driver
        self._emb: OllamaEmbeddings | None = None

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            self._driver = get_driver()
        return self._driver

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        self._emb = self._emb or embedder()
        return retrieve(self.driver, question, self.k, self._emb, self.llm)

    def answer(self, question: str, scenario: dict[str, Any] | None = None) -> Answer:
        # The scenario is already written into the question text; only the question is used.
        docs = self.retrieve(question)
        context = "\n\n".join(d["text"] for d in docs)
        msgs = [SystemMessage(content=SYSTEM),
                HumanMessage(content=f"Document excerpts:\n\n{context}\n\nQuestion: {question}")]
        reply = self.llm.invoke(msgs)
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        ans = parse_answer(content, citations=[d["id"] for d in docs])
        return ans


_default: TextRAG | None = None


def answer(question: str, scenario: dict[str, Any] | None = None) -> Answer:
    global _default
    if _default is None:
        _default = TextRAG()
    _default.llm.reset()
    return _default.answer(question, scenario)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("index", "ask"):
        print('usage: python -m netkg.rag_text index | ask "question"')
        return 2
    if argv[0] == "index":
        t0 = time.perf_counter()
        with get_driver() as d:
            stats = build_index(d)
        print(f"{stats} in {time.perf_counter() - t0:.1f}s")
        return 0
    rag = TextRAG()
    ans = rag.answer(" ".join(argv[1:]))
    print(ans.model_dump_json(indent=2))
    print(rag.llm.usage.as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
