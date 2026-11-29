PY ?= .venv/bin/python
export PATH := /Applications/Docker.app/Contents/Resources/bin:$(PATH)

.PHONY: setup models up down test lint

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
	$(PY) -m ruff check src scripts tests
