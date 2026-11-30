import duckdb
import pytest

from warehouse_copilot.data import Store
from warehouse_copilot.generator import GeneratorConfig, generate, write


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    ds = generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1))
    write(ds, out)
    s = Store(out)
    yield s, ds
    s.close()


def test_throughput_view_counts_every_task(store) -> None:
    s, ds = store
    total = s.df("SELECT sum(totes) AS n FROM v_throughput_hourly")["n"].iloc[0]
    assert total == len(ds.tasks)


def test_local_time_is_jst(store) -> None:
    s, ds = store
    first = s.df("SELECT min(end_local) AS t FROM v_tasks")["t"].iloc[0]
    expected = ds.tasks["end_ts"].min().tz_convert("Asia/Tokyo").tz_localize(None)
    assert first == expected


def test_faults_view_matches_ground_truth(store) -> None:
    s, ds = store
    faults = s.df("SELECT * FROM v_faults ORDER BY incident_id")
    labels = ds.labels.sort_values("incident_id")
    assert list(faults["incident_id"]) == list(labels["incident_id"])
    assert list(faults["downtime_min"]) == list(labels["downtime_min"])
    pareto = s.df("SELECT sum(faults) AS n FROM v_fault_pareto")["n"].iloc[0]
    assert pareto == len(labels)


def test_asset_daily_has_one_row_per_asset_day(store) -> None:
    s, _ = store
    df = s.df("SELECT asset_id, date_local, count(*) AS n FROM v_asset_daily GROUP BY ALL")
    assert (df["n"] == 1).all()
    assert df["asset_id"].nunique() == 37


def test_data_end_is_last_minute(store) -> None:
    s, _ = store
    end = s.data_end_local()
    assert (end.hour, end.minute) == (23, 59)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('/etc/hostname')",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "COPY telemetry TO '/tmp/out.csv'",
        "SET allowed_paths = []",
    ],
)
def test_connection_is_locked_down(store, sql) -> None:
    s, _ = store
    with pytest.raises(duckdb.Error):
        s.df(sql)


@pytest.mark.parametrize("target", ["copy_out.csv", "telemetry.parquet", "manifest.json"])
def test_cannot_write_or_read_other_files_in_the_dataset_folder(store, target) -> None:
    s, _ = store
    path = (s.data_dir / target).resolve().as_posix()
    with pytest.raises(duckdb.Error):
        s.df(f"COPY assets TO '{path}' (FORMAT csv)")
    if target == "manifest.json":
        with pytest.raises(duckdb.Error):
            s.df(f"SELECT * FROM read_text('{path}')")


def test_missing_dataset_has_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="woc-generate"):
        Store(tmp_path)
