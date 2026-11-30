import pytest

from warehouse_copilot.data import Store
from warehouse_copilot.generator import GeneratorConfig, generate, write
from warehouse_copilot.tools import TOOLS, ToolContext


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    ds = generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1))
    write(ds, out)
    store = Store(out)
    yield ToolContext(store), ds
    store.close()


def call(ctx, name, **kwargs):
    return TOOLS[name].run(ctx, kwargs)


ALL = {"start_date": "2026-11-02", "end_date": "2026-11-21"}


def test_five_tools_with_flat_schemas() -> None:
    assert set(TOOLS) == {
        "query_metric",
        "compare_periods",
        "list_faults",
        "asset_risk",
        "get_procedure",
    }
    for tool in TOOLS.values():
        schema = tool.json_schema()
        assert schema["type"] == "object"
        assert "$defs" not in schema  # keeps provider schemas simple
        assert schema.get("additionalProperties") is False


def test_totes_total_and_grouping_agree(env) -> None:
    ctx, ds = env
    total = call(ctx, "query_metric", metric="totes", **ALL)["value"]
    assert total == len(ds.tasks)
    by_line = call(ctx, "query_metric", metric="totes", group_by="line", **ALL)["rows"]
    assert sum(r["value"] for r in by_line) == total
    assert {r["line"] for r in by_line} == {1, 2, 3}


def test_default_period_is_last_seven_days(env) -> None:
    ctx, _ = env
    r = call(ctx, "query_metric", metric="totes")
    assert (r["start_date"], r["end_date"]) == ("2026-11-15", "2026-11-21")


def test_downtime_by_code_matches_labels(env) -> None:
    ctx, ds = env
    rows = call(ctx, "query_metric", metric="downtime_min", group_by="fault_code", **ALL)["rows"]
    got = {r["fault_code"]: r["value"] for r in rows}
    want = ds.labels.groupby("fault_code")["downtime_min"].sum().to_dict()
    assert got == {k: float(v) for k, v in want.items()}


def test_compare_periods(env) -> None:
    ctx, _ = env
    r = call(
        ctx,
        "compare_periods",
        metric="totes",
        a_start="2026-11-09",
        a_end="2026-11-15",
        b_start="2026-11-16",
        b_end="2026-11-21",
    )
    assert r["change"] == pytest.approx(r["b"]["value"] - r["a"]["value"])
    assert r["b_vs_a"] == ("better" if r["change"] > 0 else "worse")  # more totes is better


def test_list_faults_matches_labels(env) -> None:
    ctx, ds = env
    r = call(ctx, "list_faults", **ALL)
    assert r["total"] == len(ds.labels)
    assert [f["incident_id"] for f in r["faults"]] == sorted(ds.labels["incident_id"])
    one = call(ctx, "list_faults", fault_code="CV_JAM", **ALL)
    assert all(f["fault_code"] == "CV_JAM" for f in one["faults"])


def test_asset_risk_flags_the_worn_bearing_before_the_jam(env) -> None:
    ctx, ds = env
    jam = ds.labels[ds.labels["failure_mode"] == "bearing_wear"].iloc[0]
    as_of = jam.fault_ts.tz_convert("Asia/Tokyo").floor("h") - __import__("pandas").Timedelta(
        hours=3
    )
    r = call(ctx, "asset_risk", as_of=as_of.strftime("%Y-%m-%dT%H:%M"))
    assert r["assets"][0]["asset_id"] == jam.asset_id
    assert r["assets"][0]["alert"] is True
    single = call(ctx, "asset_risk", asset_id=jam.asset_id, as_of=as_of.strftime("%Y-%m-%dT%H:%M"))
    assert len(single["assets"]) == 1


@pytest.mark.parametrize(
    "code",
    ["CV_JAM", "CV_SENSOR", "CV_OVERCURRENT", "AMR_BATT_LOW", "AMR_OBSTACLE", "ST_CONGESTION"],
)
@pytest.mark.parametrize("lang", ["en", "ja"])
def test_every_procedure_exists(env, code, lang) -> None:
    ctx, _ = env
    r = call(ctx, "get_procedure", fault_code=code, lang=lang)
    assert r["procedure"].startswith(f"# {code}")


@pytest.mark.parametrize(
    ("name", "args", "expect"),
    [
        ("query_metric", {"metric": "totes; DROP TABLE tasks"}, "invalid arguments"),
        ("query_metric", {"metric": "faults", "group_by": "station"}, "cannot be grouped"),
        ("query_metric", {"metric": "totes", "kind": "amr"}, "does not apply"),
        ("list_faults", {"asset_id": "CV-01' OR 1=1 --"}, "invalid arguments"),
        ("get_procedure", {"fault_code": "../../etc/passwd"}, "invalid arguments"),
        (
            "query_metric",
            {"metric": "totes", "start_date": "2025-01-01", "end_date": "2025-01-02"},
            "no data",
        ),
        ("query_metric", {"metric": "totes", "unknown": 1}, "invalid arguments"),
        ("asset_risk", {"as_of": "2030-01-01T00:00"}, "as_of must be"),
    ],
)
def test_bad_input_returns_a_readable_error(env, name, args, expect) -> None:
    ctx, _ = env
    r = TOOLS[name].run(ctx, args)
    assert expect in r["error"]


def test_bad_json_returns_error(env) -> None:
    ctx, _ = env
    assert "not valid JSON" in TOOLS["list_faults"].run(ctx, "{oops")["error"]


def test_out_of_range_dates_are_rejected_not_crashed(env) -> None:
    ctx, _ = env
    r = call(ctx, "query_metric", metric="totes", end_date="0001-01-03")
    assert "date must be between" in r["error"]


def test_a_tool_bug_becomes_an_error_not_a_crash(env, monkeypatch) -> None:
    from dataclasses import replace

    ctx, _ = env

    def boom(_ctx, _args):
        raise ZeroDivisionError("internal detail")

    broken = replace(TOOLS["list_faults"], fn=boom)
    r = broken.run(ctx, {})
    assert r == {"error": "the tool failed (ZeroDivisionError); try other arguments"}
