"""Shared contract for the three answering systems (PLAN.md, contract 4).

Every system exposes ``answer(question, scenario) -> Answer`` and must answer only from
Neo4j, its own documents and its own tools: never from ``data/questions.jsonl`` or Batfish.

``LLM`` wraps a local Ollama chat model and records calls, tokens and latency per question,
so ``netkg.evaluate`` can compare systems on cost as well as accuracy.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

DEFAULT_MODEL = os.environ.get("NETKG_LLM", "qwen3.5:9b")
EMBED_MODEL = os.environ.get("NETKG_EMBED", "qwen3-embedding:0.6b")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

ANSWER_FORMAT = """\
Reply with one JSON object and nothing else:
{"entities": [...], "boolean": true|false|null, "text": "...", "abstained": true|false}
- entities: canonical strings when the question asks for a list or a value, else [].
  hosts and routers by name (e.g. "db1", "core2"); flows as "<src> -> <dst> <service>"
  (e.g. "hq-pc -> web1 tcp/443", "branch-pc -> db1 icmp"); interfaces as "dev:if";
  links as "devA:ifA <-> devB:ifB" with the two ends sorted; addresses as bare IPs; numbers as digits.
- boolean: true/false for yes/no questions, else null.
- text: a short human answer.
- abstained: true if the available information cannot answer the question. Never guess."""


class Answer(BaseModel):
    entities: list[str] = Field(default_factory=list)
    boolean: bool | None = None
    text: str = ""
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False


class System(Protocol):
    name: str
    llm: LLM

    def answer(self, question: str, scenario: dict[str, Any] | None = None) -> Answer: ...


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "llm_seconds": round(self.llm_seconds, 3)}


@dataclass
class LLM:
    """Local chat model with usage accounting. Call ``reset()`` before each question."""

    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    think: bool = False
    num_ctx: int = 16384
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        self.chat_model = ChatOllama(model=self.model, base_url=OLLAMA_URL, temperature=self.temperature,
                                     reasoning=self.think, num_ctx=self.num_ctx, seed=0)

    def reset(self) -> None:
        self.usage = Usage()

    def record(self, msg: AIMessage, seconds: float) -> None:
        meta = getattr(msg, "usage_metadata", None) or {}
        self.usage.calls += 1
        self.usage.input_tokens += int(meta.get("input_tokens", 0))
        self.usage.output_tokens += int(meta.get("output_tokens", 0))
        self.usage.llm_seconds += seconds

    def invoke(self, messages: list[BaseMessage], model: Any = None) -> AIMessage:
        """Invoke ``model`` (default: the plain chat model; pass a ``bind_tools`` result for tool use)."""
        t0 = time.perf_counter()
        msg = (model or self.chat_model).invoke(messages)
        self.record(msg, time.perf_counter() - t0)
        return msg


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in a model reply (tolerates code fences, think tags and chatter)."""
    text = _THINK.sub("", text or "")
    candidates = _FENCE.findall(text) + [text]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    esc = (ch == "\\") and not esc
                    if ch == '"' and not esc:
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start:i + 1])
                        except json.JSONDecodeError:
                            break
                        if isinstance(obj, dict):
                            return obj
                        break
            start = cand.find("{", start + 1)
    return None


def parse_answer(text: str, citations: list[str] | None = None) -> Answer:
    """Model reply -> Answer. Unparseable replies keep the raw text and no entities."""
    obj = extract_json(text)
    if obj is None:
        return Answer(text=(text or "").strip()[:2000], citations=citations or [])
    ents = obj.get("entities") or []
    if not isinstance(ents, list):
        ents = [ents]
    boolean = obj.get("boolean")
    if isinstance(boolean, str):
        boolean = {"true": True, "yes": True, "false": False, "no": False}.get(boolean.strip().lower())
    return Answer(
        entities=[str(e).strip() for e in ents if str(e).strip()],
        boolean=boolean if isinstance(boolean, bool) else None,
        text=str(obj.get("text") or ""),
        citations=citations or [],
        abstained=bool(obj.get("abstained", False)),
    )
