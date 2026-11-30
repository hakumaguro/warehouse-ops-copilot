"""The Streamlit page, driven headless with Streamlit's AppTest."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from warehouse_copilot.agent import run
from warehouse_copilot.agent.providers.baseline import BaselineClient
from warehouse_copilot.agent.providers.replay import save
from warehouse_copilot.data import Store
from warehouse_copilot.evals.cli import main as eval_main
from warehouse_copilot.generator import GeneratorConfig, generate, write
from warehouse_copilot.tools import ToolContext

APP = str(Path(__file__).resolve().parents[1] / "app.py")
RECORDED = "Which conveyor ran hottest on 2026-11-20?"


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("app")
    data = root / "data/generated"
    write(generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1)), data)
    store = Store(data)
    ctx = ToolContext(store)
    save(root / "recordings/demo_baseline.jsonl", run(RECORDED, BaselineClient(ctx.last_day), ctx))
    store.close()
    eval_main(["build", "--data", str(data), "--out", str(root / "evals/golden.json")])
    eval_main(
        [
            "run",
            "--data",
            str(data),
            "--golden",
            str(root / "evals/golden.json"),
            "--out",
            str(root / "evals/results/baseline.json"),
        ]
    )
    return root


@pytest.fixture
def app(workdir, monkeypatch):
    monkeypatch.chdir(workdir)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("WOC_DATA", raising=False)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_page_loads_with_keyless_modes_only(app) -> None:
    assert app.title[0].value == "Warehouse Ops Copilot"
    options = app.sidebar.radio[0].options
    assert options == ["Replay (no key)", "Rule baseline (no key, not an LLM)"]
    assert any("ANTHROPIC_API_KEY" in c.value for c in app.sidebar.caption)


def test_baseline_chat_shows_answer_trace_and_logs_the_run(app, workdir) -> None:
    app.sidebar.radio[0].set_value("Rule baseline (no key, not an LLM)").run()
    app.chat_input[0].set_value("CV_JAM procedure").run()
    assert not app.exception
    texts = " ".join(str(m.value) for m in app.markdown)
    assert "CV_JAM" in texts and "get_procedure" in texts
    log = (workdir / "logs/runs.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(log[-1])
    assert row["provider"] == "baseline" and row["tool_calls"] == ["get_procedure"]


def test_replay_mode_replays_a_recorded_question(app) -> None:
    app.selectbox[0].set_value(RECORDED).run()
    next(b for b in app.button if b.label == "Ask").click().run()
    assert not app.exception
    assert any("max_temp_c" in str(m.value) for m in app.markdown)
    assert any("replay / rules" in c.value for c in app.caption)


def test_risk_and_eval_tabs_render(app) -> None:
    frames = [df.value for df in app.dataframe]
    risk = next(f for f in frames if "risk" in f.columns)
    assert len(risk) == 37 and risk["risk"].between(0, 1).all()
    assert any("correct %" in f.columns for f in frames)


def test_missing_dataset_shows_a_clear_error(workdir, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(workdir)
    monkeypatch.setenv("WOC_DATA", str(tmp_path / "nope"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert "woc-generate" in at.error[0].value
