PY ?= .venv/bin/python
export PATH := /Applications/Docker.app/Contents/Resources/bin:$(PATH)

.PHONY: setup models up down test lint eval report app

setup:   ## environment (installs project 4 as an editable dependency)
	uv venv --python 3.12 && uv pip install -e ".[app,dev]"

models:  ## local models through Ollama
	ollama pull qwen3.5:9b && ollama pull qwen3-embedding:0.6b

up:      ## Neo4j
	docker compose --env-file .env up -d

down:
	docker compose down

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

SYSTEM ?= agent
MODEL ?= qwen3.5:9b

eval:    ## benchmark one system (resumable): make eval SYSTEM=text_rag MODEL=gemma4:12b
	$(PY) -m netkg.evaluate run --system $(SYSTEM) --model $(MODEL)

report:
	$(PY) -m netkg.evaluate report

app:     ## Streamlit UI
	$(PY) -m streamlit run streamlit_app.py
