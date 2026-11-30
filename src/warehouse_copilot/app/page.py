"""The Streamlit page: chat with tool-call panel, fleet risk table, eval results.

Three ways to run the agent, so the page works for anyone who opens the repo:
- Replay: plays back recorded model turns and re-runs the tools for real. No key.
- Rule baseline: keyword rules, one tool call, clearly not an LLM. No key.
- Claude (or OpenAI): the real agent, when an API key is set in the environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from warehouse_copilot.agent import make_client, run
from warehouse_copilot.agent.providers.replay import ReplayClient
from warehouse_copilot.agent.runlog import DEFAULT_LOG, log_run, summary
from warehouse_copilot.data import Store
from warehouse_copilot.tools import TOOLS, ToolContext

RECORDINGS = [Path("recordings/demo.jsonl"), Path("recordings/demo_baseline.jsonl")]
RESULTS = Path("evals/results")

MODES = {
    "Replay (no key)": "replay",
    "Rule baseline (no key, not an LLM)": "baseline",
    "Claude": "claude",
    "OpenAI": "openai",
}


@st.cache_resource
def context(data_dir: str) -> ToolContext:
    return ToolContext(Store(data_dir))


def available_modes() -> dict[str, str]:
    modes = dict(MODES)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        modes.pop("Claude")
    if not (os.environ.get("OPENAI_API_KEY") and os.environ.get("WOC_OPENAI_MODEL")):
        modes.pop("OpenAI")
    if not any(p.exists() for p in RECORDINGS):
        modes.pop("Replay (no key)")
    return modes


def replay_file() -> Path:
    return next(p for p in RECORDINGS if p.exists())


def show_trace(result) -> None:
    calls = result.tool_calls
    label = f"{len(calls)} tool call{'s' if len(calls) != 1 else ''}"
    with st.expander(label, expanded=False):
        for c in calls:
            status = "error" if c["error"] else "ok"
            st.markdown(f"**{c['name']}** · {status} · {c['latency_s'] * 1000:.0f} ms")
            st.code(json.dumps(c["arguments"], ensure_ascii=False, indent=1), language="json")
            st.json(c["result"], expanded=False)
    u = result.usage
    cost = "n/a" if result.cost_usd is None else f"${result.cost_usd:.4f}"
    st.caption(
        f"{result.provider} / {result.model} · in {u.input_tokens} + cached "
        f"{u.cache_read_tokens}, out {u.output_tokens} tokens · {cost} · {result.latency_s:.1f} s"
    )


def ask_tab(ctx: ToolContext, mode: str) -> None:
    history = st.session_state.setdefault("history", [])
    for item in history:
        with st.chat_message("user"):
            st.write(item.question)
        with st.chat_message("assistant"):
            st.write(item.answer)
            if item.tool_drift:
                st.warning("A tool returned something other than the recording. Re-record it.")
            show_trace(item)

    question = None
    if mode == "replay":
        client = ReplayClient(replay_file())
        st.caption(f"Recorded questions from {replay_file().name} ({client.model}).")
        pick = st.selectbox("Recorded question", client.questions, index=None)
        if st.button("Ask", disabled=pick is None):
            question = pick
    else:
        question = st.chat_input("Ask about throughput, faults, asset health or a procedure")
    if not question:
        return
    client = make_client(mode, ctx, replay_file() if mode == "replay" else None)
    with st.spinner("Working..."):
        result = run(question, client, ctx)
    log_run(result, DEFAULT_LOG)
    history.append(result)
    st.rerun()


def risk_tab(ctx: ToolContext) -> None:
    st.caption(
        "Chance of a fault in the next 24 hours, from the LightGBM model. "
        "Station overload builds up in 2 to 4 hours, so it is not caught here."
    )
    out = TOOLS["asset_risk"].run(ctx, {"top_n": 37})
    if "error" in out:
        st.error(out["error"])
        return
    df = pd.DataFrame(out["assets"])
    st.write(f"As of {out['as_of_local']}, alert threshold {out['alert_threshold']}.")
    st.dataframe(
        df,
        hide_index=True,
        column_config={"risk": st.column_config.ProgressColumn("risk", min_value=0, max_value=1)},
    )


def eval_tab() -> None:
    files = sorted(RESULTS.glob("*.json")) if RESULTS.exists() else []
    if not files:
        st.info("No eval results yet. Run `make eval`.")
        return
    rows = []
    for f in files:
        rep = json.loads(f.read_text(encoding="utf-8"))
        s = rep["summary"]
        rows.append(
            {
                "run": f.stem,
                "model": rep["model"],
                "correct %": s["accuracy_pct"],
                "right tool %": s["right_tool_pct"],
                "tool calls/q": s["mean_tool_calls"],
                "cost $": s["cost_usd"],
                "p50 s": s["latency_p50_s"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    pick = st.selectbox("Details", [r["run"] for r in rows])
    rep = json.loads((RESULTS / f"{pick}.json").read_text(encoding="utf-8"))
    st.bar_chart(pd.Series(rep["summary"]["by_category"], name="correct %"))
    misses = [r for r in rep["results"] if not r["correct"]]
    if misses:
        table = pd.DataFrame(misses)[["id", "question", "expected", "got", "tools"]]
        table["expected"] = table["expected"].map(
            lambda v: ", ".join(map(str, v)) if isinstance(v, list) else str(v)
        )
        table["tools"] = table["tools"].map(", ".join)
        st.dataframe(table, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Warehouse Ops Copilot", layout="wide")
    st.title("Warehouse Ops Copilot")
    st.caption("An LLM agent over synthetic AMR and conveyor data. All data is synthetic.")
    try:
        ctx = context(os.environ.get("WOC_DATA", "data/generated"))
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    modes = available_modes()
    with st.sidebar:
        label = st.radio("Agent", list(modes))
        st.caption(f"Data until {ctx.now:%Y-%m-%d %H:%M} JST")
        if "Claude" not in modes:
            st.caption("Set ANTHROPIC_API_KEY to use the Claude agent.")
        s = summary(DEFAULT_LOG)
        if s["runs"]:
            st.caption(
                f"This machine: {s['runs']} runs, ${s['cost_usd']:.4f}, "
                f"p50 {s['latency_p50_s']:.1f} s"
            )
        if st.button("Clear chat"):
            st.session_state["history"] = []
    ask, risk, evals = st.tabs(["Ask", "Fleet risk", "Eval results"])
    with ask:
        ask_tab(ctx, modes[label])
    with risk:
        risk_tab(ctx)
    with evals:
        eval_tab()
