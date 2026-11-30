"""Agent loop and provider adapters, tested offline.

The Claude and OpenAI adapters get fake SDK clients that return canned
responses shaped like the real SDK objects, so these tests run with no network
and no API key, and they check the exact messages each adapter sends back.
"""

import json
from types import SimpleNamespace as NS

import pytest

from warehouse_copilot.agent import make_client, run
from warehouse_copilot.agent.cli import main as chat_main
from warehouse_copilot.agent.loop import MAX_RESULT_CHARS
from warehouse_copilot.agent.pricing import cost_usd
from warehouse_copilot.agent.providers.baseline import BaselineClient, Router
from warehouse_copilot.agent.providers.claude import FALLBACK_BETA, ClaudeClient
from warehouse_copilot.agent.providers.openai import OpenAIClient
from warehouse_copilot.agent.providers.replay import ReplayClient, save
from warehouse_copilot.agent.types import ToolCall, Turn, Usage
from warehouse_copilot.data import Store
from warehouse_copilot.generator import GeneratorConfig, generate, write
from warehouse_copilot.tools import ToolContext


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    ds = generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1))
    write(ds, out)
    store = Store(out)
    yield ToolContext(store), ds, out
    store.close()


class Scripted:
    """An LLMClient that plays back a fixed list of turns."""

    name = "scripted"
    model = "claude-opus-5-5"

    def __init__(self, turns):
        self.turns, self.results = list(turns), []

    def start(self, system, question, tools):
        self.system, self.tools = system, tools
        return self

    def next(self):
        return self.turns.pop(0)

    def add_results(self, results):
        self.results.append(results)


def turn(text="", calls=(), stop="end_turn"):
    return Turn(text, list(calls), Usage(1000, 100), "claude-opus-5-5", stop, 0.1)


# ------------------------------------------------------------------- the loop


def test_loop_runs_tools_and_stops_on_text(env) -> None:
    ctx, _, _ = env
    client = Scripted(
        [
            turn(calls=[ToolCall("c1", "query_metric", {"metric": "totes", "group_by": "none"})]),
            turn("Plenty of totes.\nANSWER: 1"),
        ]
    )
    r = run("How many totes?", client, ctx)
    assert r.stopped == "answered"
    assert r.answer.endswith("ANSWER: 1")
    assert [c["name"] for c in r.tool_calls] == ["query_metric"]
    assert r.tool_calls[0]["error"] is None
    assert r.usage.input_tokens == 2000
    assert r.cost_usd == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    assert "2026-11-21" in client.system  # the dataset's 'now' is in the prompt
    assert {t["name"] for t in client.tools} == {
        "query_metric",
        "compare_periods",
        "list_faults",
        "asset_risk",
        "get_procedure",
    }


def test_bad_calls_come_back_as_errors_not_exceptions(env) -> None:
    ctx, _, _ = env
    client = Scripted(
        [
            turn(
                calls=[
                    ToolCall("c1", "drop_tables", {}),
                    ToolCall("c2", "query_metric", {"metric": "totes; DROP TABLE tasks"}),
                    ToolCall("c3", "list_faults", "{not json"),
                ]
            ),
            turn("Sorry.\nANSWER: unknown"),
        ]
    )
    r = run("break it", client, ctx)
    errors = [c["error"] for c in r.tool_calls]
    assert "unknown tool 'drop_tables'" in errors[0]
    assert "invalid arguments" in errors[1]
    assert "JSON" in errors[2]
    sent = client.results[0]
    assert [x.call_id for x in sent] == ["c1", "c2", "c3"]
    assert all(x.is_error for x in sent)


def test_step_limit_stops_a_model_that_never_answers(env) -> None:
    ctx, _, _ = env
    loop_call = ToolCall("c", "get_procedure", {"fault_code": "CV_JAM"})
    client = Scripted([turn(calls=[loop_call]) for _ in range(3)])
    r = run("loop forever", client, ctx, max_steps=3)
    assert r.stopped == "max_steps"
    assert "3 steps" in r.answer
    assert len(r.tool_calls) == 3


def test_large_results_are_truncated(env, monkeypatch) -> None:
    ctx, _, _ = env
    monkeypatch.setattr("warehouse_copilot.agent.loop.MAX_RESULT_CHARS", 200)
    client = Scripted(
        [
            turn(calls=[ToolCall("c", "list_faults", {})]),
            turn("ok"),
        ]
    )
    run("faults", client, ctx)
    content = client.results[0][0].content
    assert len(content) < 260 and content.endswith("[truncated; narrow the query]")
    assert MAX_RESULT_CHARS == 12_000


def test_eval_mode_adds_the_answer_rule(env) -> None:
    ctx, _, _ = env
    client = Scripted([turn("x")])
    run("q", client, ctx, eval_mode=True)
    assert "ANSWER:" in client.system


# ------------------------------------------------------------- Claude adapter


def _claude_response(content, stop, model="claude-opus-5-5"):
    return NS(
        content=content,
        stop_reason=stop,
        model=model,
        usage=NS(
            input_tokens=50,
            output_tokens=30,
            cache_read_input_tokens=900,
            cache_creation_input_tokens=0,
        ),
    )


class FakeAnthropic:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kwargs):
        # Copy the messages: the session keeps appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def test_claude_adapter_wire_format(env) -> None:
    ctx, _, _ = env
    thinking = NS(type="thinking", thinking="...", signature="sig")
    tool_use = NS(
        type="tool_use", id="toolu_1", name="get_procedure", input={"fault_code": "CV_JAM"}
    )
    fake = FakeAnthropic(
        [
            _claude_response([thinking, tool_use], "tool_use"),
            _claude_response(
                [NS(type="text", text="Stop the line first.\nANSWER: ok")], "end_turn"
            ),
        ]
    )
    client = ClaudeClient(model="claude-opus-5-5", effort="low", client=fake)
    r = run("How do I clear a jam?", client, ctx)

    first = fake.calls[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert first["output_config"] == {"effort": "low"}
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["tools"][0].keys() == {"name", "description", "input_schema"}

    second = fake.calls[1]["messages"]
    assert second[1] == {"role": "assistant", "content": [thinking, tool_use]}  # unchanged
    result_msg = second[2]
    assert result_msg["role"] == "user"
    block = result_msg["content"][0]
    assert block["type"] == "tool_result" and block["tool_use_id"] == "toolu_1"
    assert block["is_error"] is False and "CV_JAM" in block["content"]

    assert r.answer == "Stop the line first.\nANSWER: ok"
    assert r.usage.cache_read_tokens == 1800
    assert r.cost_usd == pytest.approx((100 * 4 + 60 * 20 + 1800 * 0.2) / 1e6)


def test_claude_refusal_ends_the_run(env) -> None:
    ctx, _, _ = env
    fake = FakeAnthropic([_claude_response([], "refusal")])
    r = run("something bad", ClaudeClient(client=fake), ctx)
    assert r.stopped == "refusal"
    assert r.tool_calls == []


def test_claude_model_comes_from_env(monkeypatch) -> None:
    monkeypatch.setenv("WOC_MODEL", "claude-sonnet-5-5")
    assert ClaudeClient(client=object()).model == "claude-sonnet-5-5"
    monkeypatch.delenv("WOC_MODEL")
    assert ClaudeClient(client=object()).model == "claude-opus-5-5"


# ------------------------------------------------------------- OpenAI adapter


class FakeOpenAI:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def _openai_response(content=None, tool_calls=None, finish="stop"):
    return NS(
        model="some-openai-model",
        choices=[NS(message=NS(content=content, tool_calls=tool_calls), finish_reason=finish)],
        usage=NS(
            prompt_tokens=100,
            completion_tokens=20,
            prompt_tokens_details=NS(cached_tokens=60),
        ),
    )


def test_openai_adapter_wire_format(env) -> None:
    ctx, _, _ = env
    call = NS(
        id="call_1",
        function=NS(name="list_faults", arguments=json.dumps({"fault_code": "CV_JAM"})),
    )
    bad = NS(id="call_2", function=NS(name="list_faults", arguments='{"oops": 1}'))
    fake = FakeOpenAI(
        [
            _openai_response(tool_calls=[call, bad], finish="tool_calls"),
            _openai_response(content="One jam.\nANSWER: 1"),
        ]
    )
    r = run("jams?", OpenAIClient(model="some-openai-model", client=fake), ctx)
    msgs = fake.calls[1]["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "list_faults"
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2"]
    assert tool_msgs[1]["content"].startswith("ERROR: ")
    assert fake.calls[0]["tools"][0]["type"] == "function"
    assert r.answer.endswith("ANSWER: 1")
    assert r.usage.input_tokens == 80 and r.usage.cache_read_tokens == 120
    assert r.cost_usd is None  # no price for a model we don't list


def test_openai_needs_a_model_name(monkeypatch) -> None:
    monkeypatch.delenv("WOC_OPENAI_MODEL", raising=False)
    with pytest.raises(ValueError, match="WOC_OPENAI_MODEL"):
        OpenAIClient(client=object())


# ------------------------------------------------------- baseline and replay


def test_baseline_router_dates_and_routes(env) -> None:
    ctx, _, _ = env
    router = Router(ctx.last_day)
    assert router.dates("totes yesterday") == ("2026-11-20", "2026-11-20")
    assert router.dates("faults since 2026-11-10") == ("2026-11-10", "2026-11-21")
    assert router.dates("11月12日から11月14日") == ("2026-11-12", "2026-11-14")
    assert router.route("CV_JAMの対処手順は？") == (
        "get_procedure",
        {"fault_code": "CV_JAM", "lang": "ja"},
    )
    assert router.route("what is the meaning of life") is None


def test_baseline_end_to_end(env) -> None:
    ctx, ds, _ = env
    r = run("List faults from 2026-11-02 to 2026-11-21", BaselineClient(ctx.last_day), ctx)
    assert r.answer.endswith(f"ANSWER: {len(ds.labels)}")
    assert r.model == "rules" and r.cost_usd is None


def test_record_and_replay_round_trip(env, tmp_path) -> None:
    ctx, _, _ = env
    q = "Which conveyor ran hottest on 2026-11-20?"
    live = run(q, BaselineClient(ctx.last_day), ctx)
    path = tmp_path / "rec.jsonl"
    save(path, live)
    replay = ReplayClient(path)
    assert replay.questions == [q]
    again = run(q, replay, ctx)
    assert again.answer == live.answer
    assert [c["result"] for c in again.tool_calls] == [c["result"] for c in live.tool_calls]
    assert not again.tool_drift
    with pytest.raises(KeyError, match="no recording"):
        run("never recorded", replay, ctx)


def test_replay_flags_tool_drift(env, tmp_path) -> None:
    ctx, _, _ = env
    q = "Which conveyor ran hottest on 2026-11-20?"
    path = tmp_path / "rec.jsonl"
    save(path, run(q, BaselineClient(ctx.last_day), ctx))
    row = json.loads(path.read_text())
    row["tool_results"] = ['{"stale": true}']  # what an older version of the tool returned
    path.write_text(json.dumps(row) + "\n")
    assert run(q, ReplayClient(path), ctx).tool_drift


def test_max_tokens_is_not_an_answer(env) -> None:
    ctx, _, _ = env
    r = run("q", Scripted([turn("The hottest conveyor was", stop="max_tokens")]), ctx)
    assert r.stopped == "max_tokens"


def test_openai_refusal_is_mapped(env) -> None:
    ctx, _, _ = env
    resp = _openai_response(content=None, finish="stop")
    resp.choices[0].message.refusal = "I can't help with that."
    r = run("q", OpenAIClient(model="m", client=FakeOpenAI([resp])), ctx)
    assert r.stopped == "refusal" and r.answer == "I can't help with that."


def test_make_client_and_cli(env, capsys) -> None:
    ctx, _, out = env
    with pytest.raises(ValueError, match="unknown provider"):
        make_client("gemini", ctx)
    chat_main(["--provider", "baseline", "--data", str(out), "--trace", "CV_SENSOR procedure"])
    printed = capsys.readouterr().out
    assert "get_procedure" in printed and "baseline/rules" in printed


def test_pricing() -> None:
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000, cache_write_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", u) == pytest.approx(4 + 20 + 5)
    assert cost_usd("claude-sonnet-5-5", Usage(cache_read_tokens=1_000_000)) == 0.10
    assert cost_usd("unknown-model", u) is None


def test_replay_labels_the_run_with_its_main_model(tmp_path) -> None:
    # One reply from a refusal fallback model must not relabel the whole run.
    path = tmp_path / "rec.jsonl"
    rows = [("a", "claude-opus-5-5"), ("b", "claude-opus-5-5"), ("c", "fallback-model")]
    path.write_text(
        "".join(
            json.dumps({"question": q, "provider": "claude", "model": m, "turns": []}) + "\n"
            for q, m in rows
        ),
        "utf-8",
    )
    client = ReplayClient(path)
    client.start("", "c", [])
    assert client.model == "claude-opus-5-5"
