"""Score the answering systems on the benchmark (PLAN.md, contract 5).

    python -m netkg.evaluate run --system agent [--model qwen3.5:9b] [--limit N] [--category blast_radius]
    python -m netkg.evaluate report            # tables from every runs/*.jsonl

Runs are resumable: one JSON line per answered question in ``runs/<system>__<model>.jsonl``;
questions already in the file are skipped. The evaluator is the only module that reads
``data/questions.jsonl``; systems receive the question text and the scenario, never ``expected``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from netkg.copilot import DEFAULT_MODEL, LLM, Answer

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data" / "questions.jsonl"
RUNS = ROOT / "runs"

SYSTEMS = {
    "text_rag": "netkg.rag_text:TextRAG",
    "text2cypher": "netkg.text2cypher:Text2Cypher",
    "agent": "netkg.agent:ToolAgent",
}
CATEGORIES = ["lookup", "path", "reachability", "policy", "blast_radius", "alarm_rca", "unanswerable"]


# ---------------------------------------------------------------- normalisation and scoring
_WS = re.compile(r"\s+")
_FLOW = re.compile(r"^(\S+)\s*->\s*(\S+)\s+(\S+)$")
_LINK = re.compile(r"^(\S+)\s*<->\s*(\S+)$")
_PREFIX = re.compile(r"^(\d+\.\d+\.\d+\.\d+)/\d+$")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]*\d)")
_IPV4 = re.compile(r"\b\d+\.\d+\.\d+\.\d+(?:/\d+)?\b")


def norm(value: Any, keep_prefix: bool = False) -> str:
    """Canonical form for comparison: case, spacing, link end order, number and IP formatting.

    A host address written with its mask ("10.3.20.10/24") matches the bare IP, unless the expected
    answer is itself a network (``keep_prefix``), so a subnet never matches a host address."""
    s = _WS.sub(" ", str(value).strip().strip("'\"`").strip()).lower().rstrip(".")
    if m := _LINK.match(s):
        a, b = sorted([m.group(1), m.group(2)])
        return f"{a} <-> {b}"
    if m := _FLOW.match(s):
        return f"{m.group(1)} -> {m.group(2)} {m.group(3)}"
    if (m := _PREFIX.match(s)) and not keep_prefix:
        return m.group(1)
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s


def prf(expected: list[Any], predicted: list[Any]) -> tuple[float, float, float]:
    keep = any(_PREFIX.match(str(x).strip()) for x in expected)
    e, p = {norm(x, keep) for x in expected}, {norm(x, keep) for x in predicted}
    if not e and not p:
        return 1.0, 1.0, 1.0
    tp = len(e & p)
    precision = tp / len(p) if p else (1.0 if not e else 0.0)
    recall = tp / len(e) if e else (1.0 if not p else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def expected_bool(q: dict[str, Any]) -> bool:
    """Boolean ground truth is stored as a one-element list, e.g. ``[false]``."""
    e = q["expected"]
    if isinstance(e, list):
        if len(e) != 1 or not isinstance(e[0], bool):
            raise ValueError(f"{q.get('id')}: boolean expected must be [true] or [false], got {e!r}")
        return e[0]
    return bool(e)


def _value_in_text(expected: Any, text: str) -> bool:
    """Single-value answer given only in prose: accept only if the text states exactly one value of
    that kind (one number, or one IP) and it is the expected one. "13 routers, not 3" is not 3."""
    want = norm(expected)
    if _IPV4.fullmatch(str(expected).strip()):
        found = {norm(x) for x in _IPV4.findall(text)}
    elif re.fullmatch(r"-?\d+(?:\.\d+)?", want):
        found = {norm(x) for x in _NUMBER.findall(_IPV4.sub(" ", text))}
    else:
        found = {norm(text)}
    return found == {want}


def score(q: dict[str, Any], a: Answer, error: str | None = None) -> dict[str, Any]:
    """Per-question score. ``correct`` is exact: full set match, right boolean, or right abstention.

    A crash or a reply with no usable JSON is always wrong (never "correct by being empty"), and is
    counted as an error / format error rather than as a hallucination."""
    if error:
        return {"correct": False, "f1": 0.0} if q["category"] != "unanswerable" else {"correct": False}
    if not a.parse_ok:
        base = {"correct": False, "format_error": True}
        return base if q["category"] == "unanswerable" else {**base, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if q["category"] == "unanswerable":
        return {"correct": a.abstained, "hallucinated": not a.abstained}
    if a.abstained:
        return {"correct": False, "false_abstain": True, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    if q["answer_type"] == "boolean":
        return {"correct": a.boolean is not None and a.boolean == expected_bool(q)}
    p, r, f1 = prf(q["expected"], a.entities)
    if q["answer_type"] in ("number", "text") and len(q["expected"]) == 1 and not a.entities:
        p = r = f1 = 1.0 if _value_in_text(q["expected"][0], a.text) else 0.0
    return {"correct": f1 == 1.0, "precision": p, "recall": r, "f1": f1}


def always_empty_baseline(questions: list[dict[str, Any]]) -> dict[str, float]:
    """Accuracy of a system that answers every question with nothing (no entities, no boolean,
    no abstention): the floor every real system must beat, per category."""
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for q in questions:
        ok = score(q, Answer())["correct"]
        by_cat[q["category"]].append(ok)
        by_cat["overall"].append(ok)
    return {c: sum(v) / len(v) for c, v in by_cat.items()}


# ---------------------------------------------------------------- running
def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def make_system(name: str, model: str):
    module, cls = SYSTEMS[name].split(":")
    return getattr(importlib.import_module(module), cls)(llm=LLM(model=model))


def run_path(system: str, model: str) -> Path:
    return RUNS / f"{system}__{model.replace(':', '-').replace('/', '-')}.jsonl"


def run(system: str, model: str = DEFAULT_MODEL, limit: int | None = None,
        categories: list[str] | None = None, ids: list[str] | None = None) -> Path:
    out = run_path(system, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [q for q in load_questions() if q["id"] not in done
            and (not categories or q["category"] in categories) and (not ids or q["id"] in ids)]
    todo = todo[:limit] if limit else todo
    sys_ = make_system(system, model)
    print(f"{system} / {model}: {len(todo)} to run, {len(done)} already in {out.name}")
    for i, q in enumerate(todo, 1):
        sys_.llm.reset()
        t0 = time.perf_counter()
        try:
            a, error = sys_.answer(q["question"], q.get("scenario") or None), None
        except Exception as exc:  # noqa: BLE001 - a crash is a wrong answer, not a stopped run
            a, error = Answer(text=""), f"{type(exc).__name__}: {exc}"[:500]
        rec = {
            "id": q["id"], "category": q["category"], "answer_type": q["answer_type"],
            "system": system, "model": model, "expected": q["expected"],
            "answer": a.model_dump(), "error": error, "latency_s": round(time.perf_counter() - t0, 3),
            **sys_.llm.usage.as_dict(), **score(q, a, error),
        }
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i}/{len(todo)}] {q['id']} {q['category']:<13} {'OK ' if rec['correct'] else 'BAD'} "
              f"{rec['latency_s']:.1f}s {rec['calls']} calls" + (f"  {error}" if error else ""))
    return out


# ---------------------------------------------------------------- reporting
def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        f1s = [r["f1"] for r in rs if "f1" in r]
        lat = sorted(r["latency_s"] for r in rs)
        return {
            "n": len(rs),
            "accuracy": sum(r["correct"] for r in rs) / len(rs),
            "mean_f1": statistics.fmean(f1s) if f1s else None,
            "latency_p50": statistics.median(lat),
            "latency_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
            "llm_calls": statistics.fmean(r["calls"] for r in rs),
            "tokens": statistics.fmean(r["input_tokens"] + r["output_tokens"] for r in rs),
            "errors": sum(1 for r in rs if r.get("error")),
            "format_errors": sum(1 for r in rs if r.get("format_error")),
            "hallucinated": sum(1 for r in rs if r.get("hallucinated")),
            "false_abstain": sum(1 for r in rs if r.get("false_abstain")),
        }

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    return {"overall": agg(records), **{c: agg(by_cat[c]) for c in CATEGORIES if by_cat[c]}}


def report(runs_dir: Path = RUNS) -> str:
    summaries = {}
    for path in sorted(runs_dir.glob("*.jsonl")):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if records:
            summaries[path.stem] = summarize(records)
    if not summaries:
        return "no runs yet"
    (runs_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    names = list(summaries)
    floor = always_empty_baseline(load_questions())
    lines = ["| category | " + " | ".join(names) + " | always-empty floor |", "|---" * (len(names) + 2) + "|"]
    for cat in ["overall", *CATEGORIES]:
        cells = []
        for n in names:
            s = summaries[n].get(cat)
            cells.append("–" if not s else f"{s['accuracy']:.0%} ({s['n']})"
                         + (f", F1 {s['mean_f1']:.2f}" if s["mean_f1"] is not None else ""))
        lines.append(f"| {cat} | " + " | ".join(cells) + f" | {floor.get(cat, 0):.0%} |")
    lines += ["", "| cost | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for key, fmt in [("latency_p50", "{:.1f} s"), ("latency_p95", "{:.1f} s"), ("llm_calls", "{:.1f}"),
                     ("tokens", "{:.0f}"), ("hallucinated", "{}"), ("false_abstain", "{}"), ("errors", "{}"),
                     ("format_errors", "{}")]:
        lines.append(f"| {key} | " + " | ".join(fmt.format(summaries[n]["overall"][key]) for n in names) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(prog="netkg.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--limit", type=int)
    r.add_argument("--category", action="append", choices=CATEGORIES)
    r.add_argument("--id", action="append")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.system, args.model, args.limit, args.category, args.id)
    print(report())


if __name__ == "__main__":
    main()
