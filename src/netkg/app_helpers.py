"""Data loading and formatting helpers for ``streamlit_app.py`` (no Streamlit import: unit-testable)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from netkg.evaluate import CATEGORIES, QUESTIONS, always_empty_baseline

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "docs" / "eval"
FACTS = ROOT / "data" / "facts.json"

SYSTEM_LABELS = {"agent": "Tool agent", "text2cypher": "Text-to-Cypher", "text_rag": "Text RAG"}
FLOOR = "Always-empty floor"
# One colour per system, used by every chart and badge.
SYSTEM_COLORS = {"Tool agent": "#2563eb", "Text-to-Cypher": "#d97706", "Text RAG": "#059669",
                 FLOOR: "#9ca3af"}
ROLE_COLORS = {"core router": "#2563eb", "edge router": "#60a5fa", "host": "#34d399",
               "firewalled host": "#f59e0b"}

EXAMPLES = [
    "Which routers are directly connected to core1?",
    "Can hq-pc reach web1 over HTTPS?",
    "What breaks if core2 fails?",
    "Which hosts can open a connection to db1?",
    "List the paths from branch-pc to web1.",
    "Which business services depend on the dc router?",
]


def system_label(key: str) -> str:
    """'agent__qwen3.5-9b' -> 'Tool agent'; unknown names are returned as they are."""
    return SYSTEM_LABELS.get(key.split("__")[0], key)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def load_summary(eval_dir: Path = EVAL_DIR) -> dict[str, Any]:
    return load_json(eval_dir / "summary.json") or {}


def load_records(eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    """All per-question records of every run, with a ``system_label`` field added."""
    out: list[dict[str, Any]] = []
    for path in sorted(eval_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                rec["system_label"] = system_label(rec.get("system") or path.stem)
                out.append(rec)
    return out


def load_questions(path: Path = QUESTIONS) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {q["id"]: q for q in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def accuracy_table(summary: dict[str, Any], floor: dict[str, float] | None = None) -> pd.DataFrame:
    """Rows = categories (+ overall), columns = systems (+ floor), values = accuracy in [0, 1]."""
    cats = ["overall", *CATEGORIES]
    data: dict[str, list[float | None]] = {}
    for key, s in summary.items():
        data[system_label(key)] = [s[c]["accuracy"] if c in s else None for c in cats]
    if floor is not None:
        data[FLOOR] = [floor.get(c) for c in cats]
    return pd.DataFrame(data, index=cats)


def floor_from_questions(path: Path = QUESTIONS) -> dict[str, float]:
    qs = list(load_questions(path).values())
    return always_empty_baseline(qs) if qs else {}


def long_accuracy(table: pd.DataFrame) -> pd.DataFrame:
    """Accuracy table in long form (category, system, accuracy), without the 'overall' row."""
    t = table.drop(index="overall", errors="ignore").rename_axis("category").reset_index()
    return t.melt(id_vars="category", var_name="system", value_name="accuracy").dropna()


def color_scale(systems: list[str]) -> tuple[list[str], list[str]]:
    """(domain, range) for a chart, so each system keeps its colour."""
    return systems, [SYSTEM_COLORS.get(s, "#6b7280") for s in systems]


COST_ROWS = [("latency_p50", "Latency p50 (s)"), ("latency_p95", "Latency p95 (s)"),
             ("llm_calls", "LLM calls / question"), ("tokens", "Tokens / question"),
             ("hallucinated", "Hallucinated (unanswerable)"), ("false_abstain", "False abstentions"),
             ("errors", "Errors"), ("format_errors", "Format errors")]


def cost_table(summary: dict[str, Any]) -> pd.DataFrame:
    cols = {system_label(k): [s["overall"][key] for key, _ in COST_ROWS] for k, s in summary.items()}
    return pd.DataFrame(cols, index=[label for _, label in COST_ROWS])


def results_frame(records: list[dict[str, Any]], questions: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per (question, system): text, expected and given answers, correctness."""
    rows = []
    for r in records:
        a = r.get("answer") or {}
        q = questions.get(r["id"], {})
        rows.append({
            "id": r["id"], "category": r["category"], "system": r["system_label"],
            "question": q.get("question", ""), "answer_type": r.get("answer_type", ""),
            "expected": format_value(r.get("expected")),
            "got": format_answer(a), "text": a.get("text", ""), "correct": bool(r.get("correct")),
            "latency_s": r.get("latency_s"), "error": r.get("error") or "",
        })
    return pd.DataFrame(rows, columns=["id", "category", "system", "question", "answer_type", "expected",
                                       "got", "text", "correct", "latency_s", "error"])


def format_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(map(str, v)) if v else "(empty)"
    return str(v)


def format_answer(a: dict[str, Any]) -> str:
    """Compact rendering of an Answer dict: abstention, boolean or entities."""
    if a.get("abstained"):
        return "(abstained)"
    if a.get("boolean") is not None:
        return "yes" if a["boolean"] else "no"
    if a.get("entities"):
        return ", ".join(map(str, a["entities"]))
    return "(empty)"


def filter_results(df: pd.DataFrame, category: str = "all", system: str = "all",
                   correctness: str = "all") -> pd.DataFrame:
    """Filter by category, system label and 'correct' / 'wrong' ('all' keeps everything)."""
    out = df
    if category != "all":
        out = out[out["category"] == category]
    if system != "all":
        out = out[out["system"] == system]
    if correctness == "correct":
        out = out[out["correct"]]
    elif correctness == "wrong":
        out = out[~out["correct"]]
    return out


# ---------------------------------------------------------------- network
def host_role(host: dict[str, Any]) -> str:
    return "firewalled host" if host.get("firewall") else "host"


def router_role(name: str) -> str:
    return "core router" if name.startswith("core") else "edge router"


def topology_dot(facts: dict[str, Any]) -> str:
    """Graphviz DOT of routers, hosts and links, coloured by role."""
    lines = ["graph network {", '  graph [layout=neato, overlap=false, splines=true, bgcolor="transparent"];',
             '  node [style=filled, fontname="Helvetica", fontsize=11, fontcolor="#111827", color="#374151"];',
             '  edge [color="#6b7280", fontname="Helvetica", fontsize=8];']
    for r in facts.get("routers", []):
        role = router_role(r["name"])
        lines.append(f'  "{r["name"]}" [shape=box, fillcolor="{ROLE_COLORS[role]}", '
                     f'tooltip="{role} {r.get("loopback", "")}"];')
    for h in facts.get("hosts", []):
        role = host_role(h)
        lines.append(f'  "{h["name"]}" [shape=ellipse, fillcolor="{ROLE_COLORS[role]}", '
                     f'tooltip="{h.get("zone", "")} {h.get("address", "")}"];')
    for lk in facts.get("links", []):
        lines.append(f'  "{lk["a_device"]}" -- "{lk["b_device"]}" '
                     f'[taillabel="{lk["a_interface"]}", headlabel="{lk["b_interface"]}"];')
    lines.append("}")
    return "\n".join(lines)


def zones_frame(facts: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(facts.get("zones", []), columns=["name", "cidr"])


def services_frame(facts: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(facts.get("business_services", []), columns=["id", "name", "src", "dst", "ports"])


def policies_frame(facts: dict[str, Any]) -> pd.DataFrame:
    rows = [{**p, "from": ", ".join(p.get("from", [])), "to": ", ".join(p.get("to", []))}
            for p in facts.get("policies", [])]
    return pd.DataFrame(rows, columns=["id", "kind", "from", "to", "ports", "description"])


# ---------------------------------------------------------------- answers
def citation_kind(system: str) -> str:
    return {"agent": "Tool trace", "text2cypher": "Cypher query", "text_rag": "Retrieved documents"}.get(
        system, "Citations")


def usage_line(latency_s: float, usage: dict[str, Any]) -> str:
    toks = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return f"{latency_s:.1f} s, {usage.get('calls', 0)} LLM calls, {toks:,} tokens"


def alarms_frame(alarms: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["severity", "type", "device", "interface", "ts", "id"]
    df = pd.DataFrame(alarms)
    for c in cols:
        if c not in df:
            df[c] = None
    return df[cols]


def expected_element(kind: str, target: str, detail: dict) -> str:
    """The canonical element the copilot should name for an injected fault (ground truth)."""
    if kind == "link-down":
        ends = sorted([f"{detail['router']}:{detail['interface']}", f"{detail['peer']}:{detail['peer_interface']}"])
        return f"{ends[0]} <-> {ends[1]}"
    if kind == "firewall-block":
        return detail.get("host") or target.split(":")[0]
    return target  # router-down


def diagnosis_matches(answer_entities: list[str], kind: str, target: str, detail: dict) -> bool:
    """Exact check: the diagnosis names exactly the injected element (same scoring as the benchmark)."""
    from netkg.evaluate import norm

    return {norm(e) for e in answer_entities} == {norm(expected_element(kind, target, detail))}

