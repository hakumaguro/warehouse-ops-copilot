# Warehouse Ops Copilot

An LLM agent that answers warehouse operations questions (throughput, faults, asset health,
what to do about a fault) from AMR and conveyor telemetry, in English or Japanese, measured
on a graded eval set. Everything runs on synthetic data from a seeded simulator in this repo.

```text
Q:  Which conveyor ran hottest yesterday?
->  query_metric(metric="max_temp_c", start_date="2026-11-30", end_date="2026-11-30",
                 group_by="asset", kind="conveyor")
<-  CV-09 33.44, CV-11 33.38, CV-10 33.33, ...   (°C, the real tool output on seed 42)
```

## Results

**Agent, on 30 golden questions** ([how they are built and scored](evals/README.md)):

| agent | correct | right tool | cost per question | p50 latency |
|---|---|---|---|---|
| Offline rule baseline (keyword rules, not an LLM) | 40.0% | 83.3% | $0 | 0.01 s |
| Claude agent (`claude-opus-5-5`) | 100% (30/30) | 100% | ~$0.008 | 3.4 s |

The Claude run first scored 96.7% (29/30). The one miss, O02 ("What will the weather be in
Tokyo tomorrow?"), was a correct refusal, `ANSWER: Not available`, that the scorer's list of
refusal phrases did not include. After the scorer fix it is re-scored from the recording with
`make eval-replay`, and no other question changed. Both result files are in `evals/results/`.

**Failure-risk model, on a held-out month** ([model card](docs/model_card.md)):

| | |
|---|---|
| Faults with an alert beforehand | 15 of 20 |
| Median warning before the fault | 21 h |
| PR-AUC, hourly | 0.55 against a 0.018 base rate |
| False alerts | 3.7 asset-days per week across 37 assets |

It catches bearing wear, battery fade and sensor flapping, and misses all station overloads:
their 2 to 4 hour build-up is too short for a 24-hour label. The model card says why and
what the fix would be.

## Architecture

```mermaid
flowchart LR
    G[Generator<br/>seeded simulator] -->|Parquet| D[(DuckDB<br/>fixed views)]
    G -->|ground truth| E[Eval set<br/>30 questions]
    D --> F[Features] --> M[LightGBM<br/>risk model]
    subgraph Tools [Five typed, read-only tools]
        T1[query_metric]
        T2[compare_periods]
        T3[list_faults]
        T4[asset_risk]
        T5[get_procedure]
    end
    D --> T1 & T2 & T3
    M --> T4
    S[Procedures<br/>EN / JA] --> T5
    L[Agent loop] <-->|validated calls| Tools
    L <--> P{Provider}
    P --- C[Claude]
    P --- O[OpenAI]
    P --- B[Rule baseline]
    P --- R[Replay]
    UI[Streamlit app] --> L
    E -->|score| L
```

One loop drives every provider: the model asks for tools, arguments are validated by pydantic
before anything runs, bad calls go back to the model as readable errors, a step limit stops
runaway loops, and every step is traced with tokens, cost and latency.

## The data

A goods-to-person warehouse: 20 AMRs, 3 conveyor lines of 4 segments, 5 pick stations,
30 days of one-minute telemetry (1.6 M rows) and an event log, generated in about 2 seconds.
Demand follows a working day and week. Four failure modes are injected, each with the kind of
precursor maintenance engineers actually see:

| failure | fault code | what you can see beforehand | lead |
|---|---|---|---|
| bearing wear | CV_JAM | motor current and temperature creep up | 36-72 h |
| battery fade | AMR_BATT_LOW | the AMR drains faster per moving minute | 7-12 days |
| sensor flapping | CV_SENSOR | one-minute false stops, more and more | 24-48 h |
| station overload | ST_CONGESTION | pick time rises, the queue builds | 2-4 h |

![Throughput by hour](docs/img/throughput.png)
![Downtime by fault code](docs/img/fault_pareto.png)
![Temperature and current before a jam](docs/img/drift_before_jam.png)

## Design decisions

- **Fixed views and typed tools, no text-to-SQL.** The model picks a metric from a closed list
  and passes dates and filters; nothing it writes is pasted into SQL or a file path. A prompt
  injection cannot read a file or drop a table, and "throughput" means the same query every
  time. The DuckDB connection is also locked: it can touch only the five dataset files (no
  other reads, no writes anywhere), no extensions, no setting changes.
- **A hand-written agent loop.** Small enough to read in one sitting, and it runs Claude,
  OpenAI, a rule baseline and recorded replays through the same code. The adapters are the
  only files that know a provider's wire format.
- **Answers from an independent implementation.** The eval's expected answers come from plain
  pandas over the raw files, not from the SQL the tools use, so a bug in a view cannot make
  the agent and the answer key wrong together. A test checks that both agree.
- **A rule baseline as the floor.** It shows what keyword matching gets you (40%), so an LLM's
  score means something.
- **Record once, replay free.** A recording keeps the model's turns and the tool results it saw.
  On replay the tools run again for real and are compared with the recording, so the demo works
  without a key and a changed tool is flagged instead of quietly going stale.
- **No pickle.** The model is saved in LightGBM's text format; loading it cannot run code.
- **Claude settings.** Default model `claude-opus-5-5` (override with `WOC_MODEL`), effort
  `medium`, a cached system prompt, and server-side refusal fallback turned on.

## What production would add

- Auth and per-user rate limits in front of the agent, and a spend cap per day.
- The run log (`logs/runs.jsonl`: tokens, cost, latency, tool errors per run) shipped to the
  site's observability stack, with alerts on cost and error rate.
- The eval in CI on every prompt or tool change, with a recorded baseline to diff against.
- Real data: a time-based test split, drift monitoring on the features, labels from work
  orders, and the alert threshold set with the maintenance team.
- A short-horizon queue rule for station overload, next to the 24-hour model.
- Write actions (open a work order, pause an asset) only behind a human confirmation.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
make setup     # uv sync --locked --all-extras
make data      # 30 days of synthetic data, seed 42, in data/generated
make test      # 145 tests, no network, no API key
make eval      # score the offline rule baseline
make app       # Streamlit page; replay and rule-baseline modes need no key
```

Ask from the terminal:

```bash
uv run woc-chat --provider baseline --trace "List faults since 2026-11-25"
ANTHROPIC_API_KEY=... uv run woc-chat --trace "Which AMR should I swap the battery on first?"
```

With a key, `make eval-claude` runs the eval on Claude and records every turn, and
`make eval-replay` re-scores that recording later for free.

## Layout

```text
src/warehouse_copilot/
  domain.py    pydantic models for assets, telemetry and events
  generator/   seeded simulator, failure modes, Parquet writer
  data/        DuckDB store with fixed, locked-down views
  model/       features, LightGBM training, risk scoring with reasons
  tools/       the five agent tools and the procedure documents
  agent/       loop, providers (Claude, OpenAI, baseline, replay), CLI, run log
  evals/       golden-set builder, scorer, runner
  app/         Streamlit page
evals/         golden.json and results
docs/          model card and charts
```

## 日本語の概要

倉庫の AMR・コンベヤのテレメトリ（合成データ）に対して、稼働状況・故障・設備の状態・対処手順を
日本語または英語で答える LLM エージェントです。回答は 30 問の評価セットで自動採点し、
故障リスクは LightGBM モデルで 24 時間前に予測します（テスト月で 20 件中 15 件を検知、警告は中央値で 21 時間前）。

## Data and license

All data in this repository is synthetic, produced by the generator in this repo. None of it
comes from any employer, customer or real site, and the fault procedures are made-up examples.
MIT licensed; see [LICENSE](LICENSE).
