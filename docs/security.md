# Security notes

## Threat model in one paragraph

The agent reads model output that could be steered by a hostile question (prompt
injection). So nothing the model writes is treated as code: tool arguments are validated
by pydantic models with closed enums, regex-checked IDs and bounded numbers before any tool
runs (dates outside 2000-2100 are rejected); SQL is built only from code constants and every
value is a bound parameter; procedure files are looked up from a closed list of fault codes,
never from a path the model gives; the DuckDB connection may touch only the five dataset
files (no other reads, no `COPY ... TO` anywhere), cannot load extensions and cannot change
settings after start-up; a tool that hits an unexpected error returns a short error to the
model instead of crashing the run; the model artifact is LightGBM text, not pickle; and every
tool is read-only. The eval set includes a prompt-injection question.

What the lock does not stop: DDL on the in-memory catalog (`DROP VIEW`, `CREATE TABLE`).
That is acceptable because no model-written SQL ever reaches the connection; if a free-SQL
tool were ever added, it would need a separate read-only connection.

## Audit, 30 Nov 2026

| check | tool | result |
|---|---|---|
| Known vulnerabilities in locked dependencies (all extras and dev) | pip-audit | none found |
| Static analysis | bandit | 13 low-confidence findings, reviewed below; no high severity |
| Secrets in the repo and its full git history | pattern scan for API keys, tokens, private keys, `.env` files | none found |
| Unsafe calls (`eval`, `exec`, `pickle`, `yaml.load`, `subprocess`, `shell=True`) | grep | none in code |
| Dependency licenses | pip-licenses | all permissive (MIT, BSD, Apache-2.0, PSF) except certifi (MPL-2.0, file-level copyleft, used unmodified: compatible with MIT) |

Bandit findings, reviewed:

- **B608 (SQL built with f-strings), 9 places** in `data/store.py`, `tools/metrics.py` and
  `tools/faults.py`. In each, the interpolated parts are code constants: view names, column
  names from fixed dicts keyed by validated enums, and the time zone constant. Every value
  that comes from a tool call is passed as a `?` parameter. The dataset path is interpolated
  once at start-up with quotes escaped, and comes from the operator, not the model.
  False positives.
- **B101 (assert), 4 places** in `generator/sim.py`: type narrowing in the simulator, which
  never sees model input. Kept.

## Independent code review, 30 Nov 2026

A reviewer with no prior context read the code against a rubric (correctness, tests, lint,
clean-clone reproducibility, README accuracy). Clean clone, sync, 127 tests, lint, the golden
set and the model artifacts all reproduced. What it found, and what changed:

| finding | fix |
|---|---|
| README example tool output did not match the real output | replaced with the real output |
| A tool error other than a validation error (e.g. date 0001-01-03) crashed the run | dates bounded to 2000-2100; any tool exception becomes an error result; tests |
| Scorer too lenient: listing every asset passed an entity question; `CV-02 down 5` read as -2; "unknown" matched inside words | entity answers must name one thing of that kind; number and unknown patterns tightened; tests |
| The blip feature and the `sensor_blips` metric counted outage minutes, contradicting "no fault codes as features" | only CV_SENSOR runs of at most 5 minutes count, in the features, the SQL view and the answer key; value-level tests |
| 9 of 24 false alert-days were assets just repaired | new feature: hours since last down; retrained (false alerts 5.6 to 3.7 per week, PR-AUC 0.51 to 0.55) |
| Lock-down missed `COPY` into the dataset folder | `allowed_paths` limited to the five files; tests |
| Replay claimed to show tool drift but did not compare anything | recordings store tool results; replay compares and flags drift |
| Smaller: max_tokens and OpenAI refusals read as answers; unknown `--only` ids crashed; missing key gave a traceback; `make setup` not locked; alert window off by one at the boundary; doc wording | all fixed |

Re-run: `uvx pip-audit -r <(uv export --format requirements-txt --all-extras --no-emit-project)`
and `uvx bandit -r src`.
