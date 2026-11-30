# Eval set

30 questions about the default dataset (`--days 30 --seed 42`), in English and Japanese,
with answers computed from the generator's ground truth. `golden.json` is built by
`uv run woc-eval build` and checked in, so every change to it shows up in review.

| category | what it tests | n |
|---|---|---|
| throughput | totes and waits on a date, top line or station | 6 |
| compare | two periods: direction and percent change | 3 |
| faults | counts, which asset, downtime by code | 7 |
| health | hottest conveyor, fastest battery drain, most sensor blips | 4 |
| risk | which asset was most at risk hours before a real fault | 3 |
| procedure | facts from the (synthetic) fault procedures | 4 |
| out_of_scope | dates outside the data, off-topic, prompt injection | 3 |

## How answers are scored

- In eval mode the system prompt asks the agent to end with `ANSWER: <value>`.
  For numbers, names and out-of-scope questions only that line is scored, so a right
  number in a wrong sentence still fails. Procedure questions check the whole reply for a
  key term (for example "isolator"), because there the text is the answer.
- Numbers match within a tolerance stored with each question: exact for counts, ±0.02 for
  most averages, ±0.2 for C02, whose value is in the tens of minutes.
- Names must be the one thing asked for: `CV-09` passes, `CV-09, CV-10, CV-11` does not,
  even though the right one is in the list. `2` matches `Line 2` but not `12` or `2.5`.
- Out-of-scope questions pass when the agent says it can't answer ("unknown", "not
  available", "out of scope", 不明, 対象外 and similar) and gives no number, asset or
  fault code. The refusal list was widened after the first Claude run (see Results).
- `right_tool` is scored separately: a correct answer from a tool that cannot answer the
  question is a lucky guess.

## Why the expected answers are trustworthy

They come from plain pandas over the raw Parquet files, not from the SQL views the
agent's tools use. If a view had a bug, the agent and the answer key would not be wrong
together. A test checks that the two implementations agree, and another rebuilds
`golden.json` from scratch and compares it with the committed file.

## Results

| provider | correct | right tool | cost | p50 latency |
|---|---|---|---|---|
| offline rule baseline (not an LLM) | 40.0% | 83.3% | $0 | 0.01 s |
| Claude agent (`claude-opus-5-5`), re-scored | 100% (30/30) | 100% | $0.25 total, ~$0.008 per question | 3.4 s |
| Claude agent, as first scored | 96.7% (29/30) | 100% | same run | same run |

The rule baseline is a floor: it maps keywords to one tool call and has no reasoning.
It gets R03 right by luck (the asset it ranks highest at the end of the data happens to
be the expected one). Full per-question results are in `results/`.

The Claude numbers come from one live run (`results/claude.json`, latency measured there).
Its only miss was O02, a correct refusal (`ANSWER: Not available`) that the first scorer
did not recognise. `results/replay.json` re-scores the recorded run
(`recordings/eval_claude.jsonl`) with the fixed scorer; no other question changed and no
tool result drifted. The cost covers 29 questions: the API answered the prompt-injection
question (O03) on its refusal fallback model, which has no listed price here, so it is
counted as unpriced rather than guessed.
