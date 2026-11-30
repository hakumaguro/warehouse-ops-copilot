# Warehouse Ops Copilot

An LLM agent that answers warehouse operations questions from AMR and conveyor telemetry,
measured on a graded eval set.

> Work in progress (day 2 of 14). The full README with demo, results and architecture lands on day 12.

## What it will be

1. **Generator**: a seeded simulator for a small goods-to-person warehouse
   (20 AMRs, 12 conveyor segments, 5 pick stations, 30 days of 1-minute telemetry and an event log),
   with injected failure modes that have realistic precursors.
2. **Data**: Parquet files queried through fixed DuckDB views.
3. **Model**: a per-asset "fault in the next 24 h" classifier.
4. **Agent**: a hand-written tool-calling loop over five typed, read-only tools.
5. **Evals**: golden questions computed from the ground truth, scored automatically.
6. **App**: a Streamlit page with chat, a fleet risk table and a tool-call panel, plus a replay
   mode that runs without an API key.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install locked dependencies
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format

uv run woc-generate --days 30 --seed 42   # writes data/generated/*.parquet in a few seconds
```

The generator writes `assets`, `telemetry` (one row per asset per minute), `events`
(task start and end), `tasks` and a `manifest.json` holding the exact config and seed,
so any dataset can be regenerated bit for bit.

## Data

All data in this repository is synthetic, produced by the generator in this repo.
None of it comes from any employer, customer or real site.
