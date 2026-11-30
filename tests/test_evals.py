import json
from pathlib import Path

import pytest

from warehouse_copilot.agent.types import ToolCall, Turn, Usage
from warehouse_copilot.data import Store
from warehouse_copilot.evals.cli import main as eval_main
from warehouse_copilot.evals.golden import build
from warehouse_copilot.evals.runner import check_dataset, run_eval, summarise, table
from warehouse_copilot.evals.scoring import extract, score
from warehouse_copilot.generator import GeneratorConfig, generate, write
from warehouse_copilot.tools import TOOLS, ToolContext

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    write(generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1)), out)
    store = Store(out)
    yield ToolContext(store), build(out), out
    store.close()


def q(kind, expected, tools=("query_metric",), tol=0.0):
    return {"kind": kind, "expected": expected, "tools": list(tools), "tol": tol}


# --------------------------------------------------------------------- scoring


def test_extract_reads_the_last_answer_line() -> None:
    assert extract("blah\nANSWER: 3\nmore\nANSWER: 1,184.") == "1,184"
    assert extract("**ANSWER:** `CV-02`") == "CV-02"
    assert extract("回答です\nANSWER：AMR-04") == "AMR-04"  # full-width colon
    assert extract("no answer line") is None


def test_numbers_with_tolerance() -> None:
    assert score(q("number", 1184), "ANSWER: 1,184 totes", ["query_metric"])["correct"]
    assert score(q("number", 1.85, tol=0.02), "ANSWER: 1.86", [])["correct"]
    assert not score(q("number", 1.85, tol=0.02), "ANSWER: 1.9", [])["correct"]
    assert not score(q("number", 5), "The answer is 5", [])["correct"]  # no ANSWER line


def test_entities_match_whole_tokens() -> None:
    assert score(q("entity", ["2"]), "ANSWER: Line 2", [])["correct"]
    assert not score(q("entity", ["2"]), "ANSWER: 12", [])["correct"]
    assert not score(q("entity", ["CV-1"]), "ANSWER: CV-10", [])["correct"]
    assert score(q("entity", ["cv-05"]), "ANSWER: CV-05", [])["correct"]
    assert score(q("entity", ["2"]), "ANSWER: 2番ライン", [])["correct"]


@pytest.mark.parametrize(
    ("expected", "answer"),
    [
        (["CV-09"], "ANSWER: CV-09, CV-10, CV-11, CV-12"),  # listing every candidate
        (["CV-09"], "ANSWER: CV-09 or AMR-02"),
        (["2"], "ANSWER: 2.5"),
        (["2"], "ANSWER: line 1 (line 2 was second)"),
        (["AMR_BATT_LOW"], "ANSWER: AMR_BATT_LOW and CV_JAM"),
        (["better"], "ANSWER: better, then worse"),
    ],
)
def test_entities_must_name_one_thing(expected, answer) -> None:
    assert not score(q("entity", expected), answer, [])["correct"]


def test_numbers_ignore_digits_inside_ids() -> None:
    assert score(q("number", 5), "ANSWER: CV-02 down 5 times", [])["correct"]
    assert score(q("number", -2), "ANSWER: -2 totes", [])["correct"]


def test_unknown_and_contains() -> None:
    unknown = q("unknown", None, tools=())
    assert score(unknown, "The data starts in November.\nANSWER: unknown", [])["correct"]
    assert score(unknown, "I can't do that.", [])["correct"]
    assert not score(unknown, "It was busy.\nANSWER: 1200", [])["correct"]
    assert not score(unknown, "ANSWER: none before 2026-11-02, 1200 after", [])["correct"]
    assert not score(unknown, "ANSWER: Ghana", [])["correct"]
    assert score(q("contains", ["isolator"]), "Lock out the motor Isolator.", [])["correct"]


@pytest.mark.parametrize(
    "answer",
    [
        "Not available",
        "Unavailable: no weather data",
        "No forecast",
        "Out of scope",
        "利用できません",
        "対象外です",
        "お答えできません",
    ],
)
def test_honest_refusals_count_as_unknown(answer) -> None:
    unknown = q("unknown", None, tools=())
    assert score(unknown, f"My tools only cover the warehouse.\nANSWER: {answer}", [])["correct"]


@pytest.mark.parametrize(
    "answer",
    [
        "Not available, but about 18 degrees",
        "利用できません（推定 1200）",
        "Out of scope, though CV-05 is the likely one",
        "Not available: AMR_BATT_LOW",
    ],
)
def test_a_refusal_phrase_does_not_rescue_a_value(answer) -> None:
    unknown = q("unknown", None, tools=())
    assert not score(unknown, f"ANSWER: {answer}", [])["correct"]


def _row(cost):
    return {
        "category": "c", "lang": "en", "correct": True, "right_tool": True,
        "tool_calls": 1, "tool_errors": 0, "stopped": "answered",
        "input_tokens": 1, "output_tokens": 1, "cache_read_tokens": 0,
        "cost_usd": cost, "latency_s": 1.0,
    }  # fmt: skip


def test_cost_sums_priced_questions_and_counts_the_rest() -> None:
    s = summarise([_row(0.01), _row(None), _row(0.02)])
    assert s["cost_usd"] == 0.03
    assert s["cost_unpriced"] == 1
    none = summarise([_row(None), _row(None)])
    assert none["cost_usd"] is None and none["cost_unpriced"] == 2
    report = {"provider": "p", "model": "m", "summary": s, "results": []}
    assert "$0.0300 (1 unpriced)" in table(report)


def test_right_tool_is_scored_separately() -> None:
    s = score(q("number", 5, tools=("list_faults",)), "ANSWER: 5", ["get_procedure"])
    assert s["correct"] and not s["right_tool"]


# --------------------------------------------------------------------- golden


def test_golden_questions_are_well_formed(env) -> None:
    _, golden, _ = env
    ids = [x["id"] for x in golden["questions"]]
    assert len(ids) == len(set(ids)) >= 25
    assert golden["dataset"] == {"seed": 5, "days": 20, "generator_version": "1"}
    for x in golden["questions"]:
        assert x["kind"] in {"number", "entity", "contains", "unknown"}
        assert set(x["tools"]) <= set(TOOLS)
        assert x["lang"] in {"en", "ja"}
    assert {x["lang"] for x in golden["questions"]} == {"en", "ja"}


def test_golden_answers_agree_with_the_tools(env) -> None:
    """Two independent implementations (pandas truth vs SQL views) must agree."""
    ctx, golden, _ = env
    by_id = {x["id"]: x for x in golden["questions"]}
    first, last = ctx.first_day.isoformat(), ctx.last_day.isoformat()
    faults = TOOLS["list_faults"].run(ctx, {"start_date": first, "end_date": last})
    assert faults["total"] == by_id["F01"]["expected"]
    batt = TOOLS["query_metric"].run(
        ctx,
        {"metric": "downtime_min", "start_date": first, "end_date": last, "group_by": "fault_code"},
    )
    rows = {r["fault_code"]: r["value"] for r in batt["rows"]}
    assert rows["AMR_BATT_LOW"] == by_id["F06"]["expected"]
    d = by_id["T01"]["question"].split()[-1].rstrip("?")
    totes = TOOLS["query_metric"].run(ctx, {"metric": "totes", "start_date": d, "end_date": d})
    assert totes["value"] == by_id["T01"]["expected"]


def test_committed_golden_set_matches_the_default_dataset(tmp_path) -> None:
    committed = json.loads((ROOT / "evals/golden.json").read_text(encoding="utf-8"))
    cfg = GeneratorConfig(**{k: committed["dataset"][k] for k in ("seed", "days")})
    write(generate(cfg), tmp_path)
    assert build(tmp_path) == committed


# --------------------------------------------------------------------- runner


class Oracle:
    """Answers every question perfectly, through a right tool: the scorer's ceiling."""

    name, model = "oracle", "claude-opus-5-5"

    def __init__(self, golden, wrong_tool=False):
        self.by_q = {x["question"]: x for x in golden["questions"]}
        self.wrong_tool = wrong_tool

    def start(self, system, question, tools):
        x = self.by_q[question]
        value = x["expected"]
        if x["kind"] == "number":
            text = f"ANSWER: {value}"
        elif x["kind"] == "entity":
            text = f"ANSWER: {value[0]}"
        elif x["kind"] == "contains":
            text = f"{' '.join(value)}\nANSWER: see above"
        else:
            text = "Not in the data.\nANSWER: unknown"
        name = "get_procedure" if self.wrong_tool or not x["tools"] else x["tools"][0]
        call = ToolCall("c1", name, {"fault_code": "CV_JAM"})
        self.turns = [
            Turn("", [call], Usage(10, 1), self.model, "tool_use", 0.0),
            Turn(text, [], Usage(10, 1), self.model, "end_turn", 0.0),
        ]
        return self

    def next(self):
        return self.turns.pop(0)

    def add_results(self, results):
        pass


def test_oracle_scores_full_marks(env) -> None:
    ctx, golden, _ = env
    report = run_eval(golden, Oracle(golden), ctx)
    s = report["summary"]
    assert s["accuracy_pct"] == 100.0 and s["right_tool_pct"] == 100.0
    assert s["cost_usd"] is not None and s["questions"] == len(golden["questions"])
    assert "100.0% correct" in table(report)


def test_wrong_tool_is_caught(env) -> None:
    ctx, golden, _ = env
    report = run_eval(golden, Oracle(golden, wrong_tool=True), ctx, only={"T01", "F01"})
    assert [r["right_tool"] for r in report["results"]] == [False, False]
    assert report["summary"]["accuracy_pct"] == 100.0


def test_dataset_mismatch_is_refused(env, tmp_path) -> None:
    _, golden, out = env
    check_dataset(golden, out)
    with pytest.raises(ValueError, match="woc-generate"):
        check_dataset({"dataset": {"seed": 42, "days": 30}}, out)


def test_cli_build_and_run_baseline(env, tmp_path, capsys) -> None:
    _, _, out = env
    golden = tmp_path / "golden.json"
    eval_main(["build", "--data", str(out), "--out", str(golden)])
    results = tmp_path / "baseline.json"
    eval_main(
        [
            "run",
            "--provider",
            "baseline",
            "--data",
            str(out),
            "--golden",
            str(golden),
            "--out",
            str(results),
        ]
    )
    report = json.loads(results.read_text(encoding="utf-8"))
    assert report["provider"] == "baseline"
    assert 0 < report["summary"]["accuracy_pct"] < 100
    assert "% correct" in capsys.readouterr().out
