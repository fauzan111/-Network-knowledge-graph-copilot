# Network knowledge-graph copilot

An operations copilot that answers questions about a real network, such as *"What breaks if dc loses both
uplinks?"* or *"These alarms fired: what failed?"*. The network is stored as a **knowledge graph in
Neo4j**. A **local LLM agent** answers by querying that graph and calling typed network tools.

Every answer is scored against **ground truth computed by Batfish**, never by the copilot's own graph.
The benchmark compares three ways of building the copilot on the same 146 questions, using the same
local model (`qwen3.5:9b` through Ollama, no paid API):

| System | How it answers |
|---|---|
| **Text RAG** | embeds the runbooks, router and firewall configs, and fact sheets in a Neo4j vector index; retrieves 8 chunks; the LLM answers from them |
| **Text-to-Cypher** (GraphRAG) | the LLM writes one read-only Cypher query over the graph schema, repairs it on errors, then answers from the rows |
| **Tool agent** | a LangGraph agent with typed tools over the graph: paths, reachability (with the deciding firewall rule), failure blast radius, alarm correlation, read-only Cypher |

```mermaid
flowchart LR
    N["project 4 network<br/>FRR/OSPF configs · iptables · invariants"] --> F["facts.json<br/>(+ Batfish routes, OSPF, flows)"]
    F --> G[("Neo4j<br/>knowledge graph + vector index")]
    N --> B["Batfish what-ifs<br/>fail routers / links"] --> Q["146 questions<br/>with ground truth"]
    G --> S1[Text RAG] & S2[Text-to-Cypher] & S3[Tool agent]
    Q -->|question only| S1 & S2 & S3
    S1 & S2 & S3 -->|Answer| E["evaluate<br/>vs Batfish ground truth"]
```

## Results

All 146 questions; the model is `qwen3.5:9b` run locally; per-question records are in [`docs/eval/`](docs/eval/).
Accuracy is an exact match: the full set of entities, the right yes/no, or abstaining on an unanswerable
question. The **always-empty floor** is the score of a system that answers every question with nothing.

| Category (questions) | **Tool agent** | Text-to-Cypher | Text RAG | Always-empty floor |
|---|---|---|---|---|
| **Overall (146)** | **88%** | 47% | 52% | 13% |
| Lookup (16) | 75% | 69% | 75% | 0% |
| Path (16) | 75% | 56% | 69% | 0% |
| Reachability (22) | **100%** | 68% | 86% | 14% |
| Policy (15) | 60% | 67% | **80%** | 0% |
| **Blast radius (47)**: what breaks after a failure | **91%** | 13% | 13% | 34% |
| **Alarm root cause (20)** | **100%** | 40% | 30% | 0% |
| Unanswerable (10): must say "I don't know" | 100% | 100% | 100% | 0% |

| Cost per question | Tool agent | Text-to-Cypher | Text RAG |
|---|---|---|---|
| Latency p50 / p95 | 6.7 s / 21.9 s | 19.7 s / 129 s | 7.5 s / 19.8 s |
| LLM calls | 2.2 | 2.6 | 1.0 |
| Tokens | 8,152 | 5,502 | 2,571 |
| Hallucinated answers to unanswerable questions | 0 | 0 | 0 |
| Refused to answer an answerable question | 0 | 34 | 4 |

### What the numbers say

1. **On simple questions the three approaches are about even.** Lookups, paths and policies need one or
   two facts, and text RAG finds them in the fact sheets. RAG is actually best on policy questions.
2. **Multi-hop questions need graph structure and tools.** On failure and alarm questions (67 of the 146),
   the tool agent is right on 63, text-to-Cypher on 14, and text RAG on 7.
3. **Without tools, the systems do worse than answering "nothing".** On blast radius, text-to-Cypher and
   text RAG score 13%, below the 34% always-empty floor. They don't just miss failures: they report
   failures that do not happen. A graph snapshot cannot simulate a failure (OSPF reroutes around it),
   and neither can text retrieval.
4. **The reasoning lives in the tools, not in the model.** Run directly with no LLM, the agent's
   `blast_radius` and `correlate_alarms` tools agree with Batfish on 67/67 failure questions. The
   9B model's job is to pick the tool and its arguments, which it does correctly most of the time.
5. **Text-to-Cypher gives up too easily.** It refused 34 answerable questions, mostly after its queries
   returned empty results. The 9B model often writes Cypher that is valid but answers a different question.

### Where the tool agent still fails (18 of 146)

| Cause | Questions | Example |
|---|---|---|
| Right answer in the prose, structured answer left empty | 5 | "db1 is listening on TCP ports 22 and 5432", with `entities: []` |
| Wrong failure model chosen by the LLM | 4 | read "dc loses both uplinks" as "dc fails", so web1 → db1 (both behind dc) counted as broken |
| Tool gaps | 4 | `paths` cannot take a failure ("if core1 fails, which routers...?"); a long tool result was cut off before the model saw all 12 flows |
| Wrong query, or an ambiguous question | 5 | a count returned as a list of names; business-service ids confused with flows |

These are reported as measured. The tool gaps (failure-aware `paths`, no truncation of entity lists) are
the planned v2 fixes; any re-run after them will be reported separately, not merged into these numbers.

## How the benchmark is kept honest

- **Ground truth from Batfish:** bidirectional traceroutes for every host pair and service, and forked
  snapshots for every failure scenario (single and double router failures, link failures, both uplinks of a
  router). The copilot's graph is never used to grade itself.
- **No leakage:** the systems never read `questions.jsonl`, never import the benchmark code, and never
  call Batfish at question time. An independent reviewer agent checked imports, data paths and prompts.
- **No worked solutions in the prompts:** example queries use `$parameters` instead of real router or host
  names. [`tests/test_contamination.py`](tests/test_contamination.py) fails if any example hard-codes a
  network element, or if any link or flow string in the code equals a benchmark answer.
- **Same knowledge for every system:** one shared description of the network goes into all three prompts
  (names, ECMP, gateways, firewall rule order, alarm semantics).
- **Strict scoring:** a crash or an unreadable reply is always wrong, including on questions whose correct
  answer is empty. Numbers given only in prose count only if the text states exactly one number.
- **Read-only by construction:** model-written Cypher goes through a single-pass guard (string literals and
  comments cannot hide a write clause) and then runs in a read transaction with a server-side timeout.

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and the sibling
[project 4](../AI%20network-change%20assistant%20with%20pre-deployment%20verification) checkout
(its `netchange` package and Batfish service provide the network and the ground truth).

```bash
cp .env.example .env            # set NEO4J_PASSWORD
make setup models up            # venv, Ollama models, Neo4j
.venv/bin/python -m netkg.facts                 # network + Batfish -> data/facts.json (committed)
.venv/bin/python -m netkg.graph                 # facts -> Neo4j
.venv/bin/python -m netkg.rag_text index        # embed documents for text RAG
make test                                        # 152 tests

.venv/bin/python -m netkg.agent "What breaks if core2 fails?"
make eval SYSTEM=agent                           # resumable; results in runs/
make report
```

Don't run the tests during an evaluation: the graph tests reload the database.

## Layout

```
src/netkg/
  facts.py      network + Batfish -> facts.json        graph.py     facts -> Neo4j, schema text
  bench.py      146 questions with Batfish ground truth
  copilot.py    shared Answer contract, local LLM with usage accounting, shared domain notes
  readonly.py   read-only Cypher guard + executor
  rag_text.py   text RAG                                text2cypher.py   text-to-Cypher
  tools.py      typed network tools                     agent.py         LangGraph tool agent
  evaluate.py   scoring and report
data/         facts.json, questions.jsonl
runbooks/     8 operations runbooks (text RAG corpus)
docs/eval/    per-question results and summary
```

## Status

M0–M4 done with `qwen3.5:9b`. Next: a Streamlit copilot with live alarms from the project 4 lab (break a
link, ask the copilot what happened). Future work: the same benchmark with a second local model
(`make eval SYSTEM=agent MODEL=<model>`); the evaluator, reports and README table already support it.
