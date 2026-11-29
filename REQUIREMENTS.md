# Requirements

No paid API: every model runs locally.

| Need | Version (tested) | Why |
|---|---|---|
| macOS on Apple Silicon, 24 GB RAM | M5 | local LLM (about 7 GB) + Neo4j + project 4 lab |
| Python | 3.12 | everything |
| [uv](https://docs.astral.sh/uv/) | recent | environment |
| Docker Desktop | 29.x | Neo4j 5.26 (`compose.yaml`), project 4 lab + Batfish |
| [Ollama](https://ollama.com) | 0.40 (`brew install ollama && brew services start ollama`) | local LLM + embeddings |
| LLM | `qwen3.5:9b` (6.6 GB, tools + thinking) | copilot |
| Second LLM (comparison) | `gemma4:12b` (7.7 GB) | M4 |
| Embeddings | `qwen3-embedding:0.6b` (639 MB) | text RAG vector index |
| Project 4 repo next to this folder | `../AI network-change assistant with pre-deployment verification` | topology, configs, policy, Batfish verifier, lab driver (editable dependency) |
| Batfish (from project 4) | `batfish/allinone`, `localhost:9996` | facts + ground truth |
| Python packages | `pyproject.toml`: neo4j 6.4, langgraph 1.2, langchain-core 1.8, langchain-ollama 1.2, pydantic, pandas, networkx; extras `app` (fastapi, streamlit) and `dev` (pytest, ruff) | |

```bash
cp .env.example .env            # set a local Neo4j password
make setup models up            # venv, Ollama models, Neo4j
```
