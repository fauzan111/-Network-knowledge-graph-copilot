# ruff: noqa: BLE001  (a UI must show service failures, never crash on them)
"""Network knowledge-graph copilot: Streamlit UI.

    make app        (streamlit run streamlit_app.py)
"""

from __future__ import annotations

import time
import urllib.request
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from netkg import app_helpers as H

st.set_page_config(page_title="Network knowledge-graph copilot", page_icon=":material/hub:", layout="wide")

OLLAMA_TAGS = "http://localhost:11434/api/tags"


# ---------------------------------------------------------------- service checks
def ollama_available() -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_TAGS, timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def neo4j_up() -> bool:
    try:
        from netkg.graph import neo4j_available
        return bool(neo4j_available())
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def get_system(name: str):
    """One instance per system, so the LLM client, driver and embedder are built once."""
    if name == "agent":
        from netkg.agent import ToolAgent
        return ToolAgent()
    if name == "text2cypher":
        from netkg.text2cypher import Text2Cypher
        return Text2Cypher()
    from netkg.rag_text import TextRAG
    return TextRAG()


@st.cache_data(show_spinner=False)
def cached_facts() -> dict[str, Any]:
    from netkg.graph import load_facts
    return load_facts()


@st.cache_data(show_spinner=False)
def cached_eval():
    summary = H.load_summary()
    questions = H.load_questions()
    df = H.results_frame(H.load_records(), questions)
    floor = H.floor_from_questions()
    return summary, df, floor


def run_question(system_key: str, question: str):
    """Returns (answer, system, seconds); raises on service failure."""
    system = get_system(system_key)
    system.llm.reset()
    t0 = time.perf_counter()
    ans = system.answer(question)
    return ans, system, time.perf_counter() - t0


def render_answer(ans, system, key: str, seconds: float) -> None:
    head = st.columns([6, 1])
    head[0].markdown(f"#### {H.SYSTEM_LABELS[key]}")
    if ans.abstained:
        head[1].badge("Abstained", color="orange", icon=":material/block:")
    st.markdown(ans.text or "_(no text)_")
    if not ans.parse_ok:
        st.warning("The model's reply had no usable JSON answer; the raw reply is shown above.")
    if ans.boolean is not None:
        st.badge("Yes" if ans.boolean else "No", color="green" if ans.boolean else "red")
    if ans.entities:
        st.caption("Entities")
        st.markdown(" ".join(f":blue-badge[{e}]" for e in ans.entities))
    m = st.columns(3)
    usage = system.llm.usage
    m[0].metric("Latency", f"{seconds:.1f} s")
    m[1].metric("LLM calls", usage.calls)
    m[2].metric("Tokens", f"{usage.input_tokens + usage.output_tokens:,}")
    label = H.citation_kind(key)
    with st.expander(f"{label} ({len(ans.citations)})"):
        if key == "agent" and getattr(system, "trace", None):
            for step in system.trace:
                st.code(step, language="text", wrap_lines=True)
        elif key == "text2cypher":
            for c in ans.citations:
                st.code(c.removeprefix("cypher:"), language="cypher", wrap_lines=True)
        elif ans.citations:
            st.write(ans.citations)
        else:
            st.caption("No citations.")


# ---------------------------------------------------------------- tab 1
def tab_ask() -> None:
    n4j, oll = neo4j_up(), ollama_available()
    if not n4j:
        st.error("Neo4j is not reachable. Start it with `make up`, then load the graph with "
                 "`python -m netkg.graph`.")
    if not oll:
        st.error("Ollama is not reachable on localhost:11434. Start it and pull models with `make models`.")
    ready = n4j and oll

    left, right = st.columns([1, 3])
    key = left.radio("System", list(H.SYSTEM_LABELS), format_func=H.SYSTEM_LABELS.get, key="system")
    left.caption({"agent": "LangGraph ReAct loop over deterministic graph tools.",
                  "text2cypher": "The model writes one read-only Cypher query, with retries.",
                  "text_rag": "Vector retrieval over text chunks of the network facts."}[key])

    with right:
        st.caption("Examples")
        cols = st.columns(3)
        for i, ex in enumerate(H.EXAMPLES):
            if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
                st.session_state["question"] = ex
        question = st.text_area("Question", key="question", height=80,
                                placeholder="Ask about routing, reachability, policies or failures...")
        go = st.button("Ask", type="primary", disabled=not ready or not question.strip())

        if go:
            try:
                with st.spinner(f"{H.SYSTEM_LABELS[key]} is working..."):
                    st.session_state["last"] = (key, *run_question(key, question.strip()))
            except Exception as exc:  # service went away mid-question, bad model name, ...
                st.session_state.pop("last", None)
                st.error(f"The question failed: {type(exc).__name__}: {exc}")
        last = st.session_state.get("last")
        if last:
            k, ans, system, secs = last
            st.divider()
            render_answer(ans, system, k, secs)


# ---------------------------------------------------------------- tab 2
def tab_live() -> None:
    try:
        from netkg import live
        lab_ok = live.lab_available()
    except Exception:
        live, lab_ok = None, False
    if live is None or not lab_ok:
        st.info("The live incident demo needs the project 4 lab (containerlab network, alarms).")
        st.markdown("1. In project 4 run `make lab-up`.\n2. Reload this page.\n\n"
                    "You can then inject a fault, watch alarms arrive, and let the copilot diagnose it.")
        return

    ss = st.session_state
    fault = ss.get("fault")
    c1, c2, c3 = st.columns([2, 3, 2])
    kind = c1.selectbox("Fault kind", list(live.FAULT_TARGETS), disabled=fault is not None)
    target = c2.selectbox("Target", live.FAULT_TARGETS[kind], disabled=fault is not None)
    c3.write("")
    if c3.button("Inject fault", type="primary", disabled=fault is not None or not neo4j_up()):
        try:
            with st.spinner("Taking baseline and injecting the fault..."):
                base = live.baseline()
                ss["fault"] = live.inject(kind, target)
                ss["base"] = base
                for k in ("alarms", "diagnosis"):
                    ss.pop(k, None)
            st.rerun()
        except Exception as exc:
            st.error(f"Injection failed: {exc}")

    fault = ss.get("fault")
    if fault is not None:
        st.warning(f"Fault active: **{fault.kind}** on **{fault.target}**. {fault.detail}")
        if "alarms" not in ss:
            try:
                with st.spinner("Collecting alarms (up to about 45 s)..."):
                    ss["alarms"] = live.collect_alarms(ss["base"], settle_s=45)
            except Exception as exc:
                st.error(f"Alarm collection failed: {exc}")
                ss["alarms"] = []

    alarms = ss.get("alarms")
    if alarms is not None:
        st.subheader(f"Alarms ({len(alarms)})")
        if alarms:
            st.dataframe(H.alarms_frame(alarms), hide_index=True, width="stretch")
        else:
            st.caption("No alarms were raised.")
        ready = bool(alarms) and neo4j_up() and ollama_available()
        if st.button("Ask the copilot", type="primary", disabled=not ready):
            try:
                with st.spinner("The tool agent is diagnosing..."):
                    ans, system, secs = run_question("agent", live.incident_question(alarms))
                ss["diagnosis"] = (ans, system, secs)
            except Exception as exc:
                st.error(f"The diagnosis failed: {type(exc).__name__}: {exc}")
        if not ready:
            st.caption("The copilot needs alarms, Neo4j and Ollama.")

    diag = ss.get("diagnosis")
    if diag and fault is not None:
        ans, system, secs = diag
        ok = H.diagnosis_matches(ans.entities, fault.kind, fault.target, fault.detail)
        a, b = st.columns(2)
        with a:
            st.markdown("#### Copilot diagnosis")
            render_answer(ans, system, "agent", secs)
        with b:
            st.markdown("#### Injected ground truth")
            st.markdown(f"**{fault.kind}** on **{fault.target}**")
            st.badge("Match" if ok else "No match", color="green" if ok else "red")
            truth = H.expected_element(fault.kind, fault.target, fault.detail)
            st.caption(f"Match means the diagnosis names exactly the injected element: {truth}")

    st.divider()
    r1, r2, _ = st.columns([1, 1, 3])
    if r1.button("Restore network", disabled=fault is None, type="secondary"):
        try:
            with st.spinner("Restoring..."):
                live.restore(fault)
            for k in ("fault", "base", "alarms", "diagnosis"):
                ss.pop(k, None)
            st.rerun()
        except Exception as exc:
            st.error(f"Restore failed: {exc}")
    if r2.button("Restore all", help="Undo every fault, even ones from earlier sessions."):
        try:
            with st.spinner("Restoring everything..."):
                live.restore_all()
            for k in ("fault", "base", "alarms", "diagnosis"):
                ss.pop(k, None)
            st.rerun()
        except Exception as exc:
            st.error(f"Restore all failed: {exc}")


# ---------------------------------------------------------------- tab 3
def tab_results() -> None:
    summary, df, floor = cached_eval()
    if not summary:
        st.info("No results in docs/eval yet. Run `make eval` then `make report`.")
        return
    table = H.accuracy_table(summary, floor)
    st.subheader("Accuracy by category")
    st.dataframe(table.style.format("{:.0%}", na_rep="-"), width="stretch")

    long = H.long_accuracy(table)
    domain, rng = H.color_scale(list(table.columns))
    chart = (alt.Chart(long).mark_bar().encode(
        x=alt.X("category:N", title=None, sort=list(table.index[1:]), axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("system:N", sort=domain),
        y=alt.Y("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("system:N", scale=alt.Scale(domain=domain, range=rng), sort=domain,
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["category", "system", alt.Tooltip("accuracy:Q", format=".0%")],
    ).properties(height=320))
    st.altair_chart(chart, width="stretch")

    st.subheader("Cost (per question, overall)")
    st.dataframe(H.cost_table(summary).style.format("{:,.1f}"), width="stretch")

    st.subheader("Question browser")
    f = st.columns(3)
    cat = f[0].selectbox("Category", ["all", *sorted(df["category"].unique())])
    sysf = f[1].selectbox("System", ["all", *sorted(df["system"].unique())])
    cor = f[2].selectbox("Result", ["all", "correct", "wrong"])
    view = H.filter_results(df, cat, sysf, cor)
    st.caption(f"{len(view)} of {len(df)} results")
    for _, r in view.head(60).iterrows():
        mark = ":green[correct]" if r["correct"] else ":red[wrong]"
        with st.expander(f"{r['id']} · {r['system']} · {r['category']} · {mark} · {r['question'][:90]}"):
            st.markdown(f"**Question** {r['question']}")
            a, b = st.columns(2)
            a.markdown(f"**Expected**\n\n{r['expected']}")
            b.markdown(f"**Answer** ({r['latency_s']:.1f} s)\n\n{r['got']}\n\n{r['text']}")
            if r["error"]:
                st.error(r["error"])
    if len(view) > 60:
        st.caption("Showing the first 60. Narrow the filters to see the rest.")


# ---------------------------------------------------------------- tab 4
def tab_network() -> None:
    try:
        facts = cached_facts()
    except Exception as exc:
        st.error(f"Could not read data/facts.json: {exc}")
        return
    st.subheader("Topology")
    st.graphviz_chart(H.topology_dot(facts), width="stretch")
    st.markdown(" ".join(f":{c}-badge[{r}]" for r, c in
                         [("core router", "blue"), ("edge router", "blue"), ("host", "green"),
                          ("firewalled host", "orange")]))
    a, b = st.columns(2)
    a.subheader("Zones")
    a.dataframe(H.zones_frame(facts), hide_index=True, width="stretch")
    b.subheader("Business services")
    b.dataframe(H.services_frame(facts), hide_index=True, width="stretch")
    st.subheader("Policies")
    st.dataframe(H.policies_frame(facts), hide_index=True, width="stretch")

    st.subheader("Graph contents")
    if not neo4j_up():
        st.info("Neo4j is down, so graph counts are unavailable (`make up`).")
        return
    try:
        from netkg.graph import counts, get_driver
        with get_driver() as driver:
            nodes, rels = counts(driver)
        n, r = st.columns(2)
        n.dataframe(pd.DataFrame({"nodes": nodes}), width="stretch")
        r.dataframe(pd.DataFrame({"relationships": rels}), width="stretch")
    except Exception as exc:
        st.error(f"Could not read graph counts: {exc}")


# ---------------------------------------------------------------- page
st.title("Network knowledge-graph copilot")
st.caption("Three ways to answer questions about one network, from a Neo4j knowledge graph: a tool-calling "
           "agent, text-to-Cypher and text RAG. All run locally on Ollama, and a 146-question benchmark "
           "scored against Batfish compares them.")

t1, t2, t3, t4 = st.tabs(["Ask the copilot", "Live incident", "Benchmark results", "Network"])
with t1:
    tab_ask()
with t2:
    tab_live()
with t3:
    tab_results()
with t4:
    tab_network()
