# Project 7: Network knowledge-graph copilot

## Goal

An operations copilot that answers questions about a **real network**. It stores the network as a
knowledge graph in Neo4j and answers with a local LLM agent that queries the graph and calls
network tools. Example questions:
- *"What breaks if core2 fails?"*
- *"Who can reach db1 on 5432?"*
- *"These alarms fired: do they share one root cause?"*

Every answer is scored against **ground truth computed by Batfish**, not by the copilot's own graph.
The benchmark compares three approaches on the same questions:

| System | How it answers |
|---|---|
| **Text RAG** | embeds config files, runbooks and fact sheets; retrieves chunks; the LLM answers from them |
| **Text-to-Cypher (GraphRAG)** | the LLM writes a Cypher query over the graph schema; the result grounds the answer |
| **Tool agent** | a LangGraph agent with typed tools (graph query, path, reachability, blast radius, alarm correlation) |

**Hypothesis:** multi-hop questions (blast radius, alarm root cause, reachability through policy)
need graph structure and tools, so text RAG will fail on them. The benchmark measures by how much.

**Who this speaks to:** the Fastweb + Vodafone GenAI internship (RAG, agents, LangChain/LangGraph,
graph and vector databases), TIM, Nokia, Selector, Cisco, ServiceNow.

**No paid API:** the LLM is `qwen3.5:9b` through Ollama, the embeddings `qwen3-embedding:0.6b`,
and the second model for comparison is `gemma4:12b`.

## Data source: project 4's network (reused, not copied)

[`netchange`](../AI%20network-change%20assistant%20with%20pre-deployment%20verification) is installed as an editable dependency:
- `network/topology.yml`: 6 FRR/OSPF routers, 6 hosts, 8 point-to-point links, 8 zones;
- `routers/*/frr.conf` and `hosts/*/iptables.rules`: native configs;
- `invariants.yml`: the policy;
- a running Batfish service (`localhost:9996`) for routes, OSPF sessions, L3 edges, reachability and **failure what-ifs** (`fork_snapshot(deactivate_nodes / deactivate_interfaces)` + `differentialReachability`);
- the live Containerlab lab (`clab-acme-*`) for optional live alarm collection.

## Contracts between modules

These are fixed so the modules can be built in parallel.

### 1. Facts: `data/facts.json` (built by `netkg.facts`)

A JSON object with these keys:
- `routers`: `[{name, loopback, router_id}]`
- `interfaces`: `[{device, name, address, network, kind: "p2p"|"lan"|"loopback"|"host", peer_device, peer_interface, zone, ospf_cost, ospf_passive}]`
- `links`: `[{a_device, a_interface, b_device, b_interface, network}]`. Router-router and router-host links, each listed once.
- `hosts`: `[{name, address, gateway, router, zone, services: [{proto, port}], firewall: bool}]`
- `zones`: `[{name, cidr}]`
- `firewall_rules`: `[{host, index, action, src, dst, proto, dport, sport, line}]`, in file order.
- `routes`: `[{router, network, next_hop_ip, next_hop_interface, protocol, metric}]` (from Batfish)
- `ospf_sessions`: `[{router, interface, peer_router, peer_interface, status}]` (from Batfish)
- `policies`: `[{id, kind: "deny"|"only"|"require", description, from, to, ports}]` (from invariants.yml)
- `business_services`: `[{name, src, dst, ports}]`, the `require` flows given readable names, e.g. "HQ web access".
- `reachability`: `[{src_host, dst_host, service: "tcp/443"|"icmp"..., allowed: bool, path: [device, ...]}]`. Batfish bidirectional traceroute over every host pair × (dst services + icmp).

### 2. Graph schema (built by `netkg.graph`)

```
(:Router {name, loopback})-[:HAS_INTERFACE]->(:Interface {id:"dev:if", name, address, kind, ospf_cost})
(:Host {name, address})-[:HAS_INTERFACE]->(:Interface)
(:Interface)-[:CONNECTED_TO]-(:Interface)          // one relationship per physical link
(:Interface)-[:IN_SUBNET]->(:Subnet {cidr})
(:Subnet)-[:PART_OF]->(:Zone {name, cidr})
(:Host)-[:RUNS]->(:Service {id:"host:proto/port", proto, port})
(:Host)-[:PROTECTED_BY]->(:FirewallRule {id, index, action, src, proto, dport, sport})
(:Router)-[:OSPF_ADJ {status}]->(:Router)
(:Router)-[:ROUTE {network, protocol, metric}]->(:Router|:Subnet)     // next hop
(:Policy {id, kind, description})-[:CONSTRAINS]->(:Zone|:Host)
(:BusinessService {name, ports})-[:FROM]->(:Host), -[:TO]->(:Host)
(:Flow {id, service, allowed})-[:SRC]->(:Host), -[:DST]->(:Host), -[:VIA {hop}]->(:Router)
(:Alarm {id, type, severity, ts})-[:ON]->(:Router|:Interface|:Host)
(:Doc {id, source, text, embedding})                   // vector index "doc_embeddings" (text RAG)
```

Uniqueness constraints apply on every `name` or `id`. A schema description string goes into the prompts.

### 3. Benchmark: `data/questions.jsonl` (built by `netkg.bench`)

One JSON object per line:

```json
{"id": "q001", "category": "lookup|path|reachability|policy|blast_radius|alarm_rca|unanswerable",
 "question": "What breaks if core2 fails?",
 "answer_type": "entities|boolean|number|text",
 "expected": ["guest-pc -> web1 tcp/443", "..."],
 "scenario": {"fail_nodes": ["core2"], "fail_links": [], "alarms": []},
 "why": "how the ground truth was computed"}
```

- **Ground truth comes from Batfish and the topology**, never from the copilot's graph.
- Entity answers are canonical strings: host and router names, `"<src> -> <dst> <service>"` for flows, `"<dev>:<if>"` for interfaces.
- Alarm root-cause questions are made from injected failure scenarios. A scenario becomes the alarms it would raise (interface or OSPF neighbour down on the neighbours, failing service probes), and the expected answer is the failed element.

### 4. Copilot interface (all three systems)

```python
class Answer(BaseModel):
    entities: list[str]      # canonical strings, empty if not applicable
    boolean: bool | None
    text: str                # human answer
    citations: list[str]     # graph node ids / doc ids / tool calls used
    abstained: bool          # "I don't know" for unanswerable questions

def answer(question: str, scenario: dict | None) -> Answer
```

### 5. Scoring (`netkg.evaluate`)

- Entities: set precision, recall and F1.
- Boolean: accuracy.
- Unanswerable: abstention rate. Answering one of these anyway counts as a hallucination.
- Per category and per system: latency, number of LLM calls and tokens (from Ollama).

## Milestones

| # | Milestone | Output |
|---|---|---|
| **M0** | Setup | env, Neo4j (compose), Ollama models, this plan ✅ |
| **M1** | Facts + graph | `netkg.facts` (project 4 + Batfish → facts.json), `netkg.graph` (facts → Neo4j, constraints, schema text), tests |
| **M2** | Benchmark | `netkg.bench`: about 120 questions in 7 categories with Batfish ground truth; runbooks (`runbooks/*.md`) for text RAG |
| **M3** | Three systems | `netkg.rag_text`, `netkg.text2cypher`, `netkg.agent` (LangGraph + tools), sharing the `Answer` contract |
| **M4** | Evaluation | `netkg.evaluate`: per-system and per-category scores, latency and tokens; results in README; second model (gemma4:12b) |
| **M5** | App + live alarms | Streamlit copilot UI; live alarm ingestion from the project 4 lab (inject a fault, collect FRR/OSPF events and probe failures, then ask the copilot) |
| **M6** | Docs + demo | README, FINDINGS, demo GIF, LinkedIn (IT/EN) |

## How the work is split (agents)

- **Builder agents** each own one module and its tests, working only to the contracts above.
- **A reviewer agent** reads every module afterwards for correctness against the contracts, ground-truth leakage (the copilot must never read `questions.jsonl` or Batfish answers at question time), and test quality.
- The main session integrates, runs end-to-end and makes the final commits. No Claude co-author lines in commits.

## Risks

| Risk | Mitigation |
|---|---|
| A 9B local model is weaker at tool use and Cypher than frontier models | typed tools with strict Pydantic schemas; schema and few-shot examples in the prompt; report it honestly and compare with gemma4:12b |
| Ground-truth leakage (copilot answers from benchmark data) | the copilot reads only Neo4j and its tools; the reviewer checks imports and data paths |
| Small network → trivial questions | multi-hop categories (blast radius, alarm root cause) come from failure what-ifs; text RAG is the honest baseline |
| Speed on a laptop | cache embeddings; benchmark runs unattended in the background |
