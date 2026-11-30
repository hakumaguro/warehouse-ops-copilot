# Security notes

## Threat model in one paragraph

The agent reads model output that could be steered by a hostile question (prompt
injection). So nothing the model writes is treated as code: tool arguments are validated
by pydantic models with closed enums, regex-checked IDs and bounded numbers before any tool
runs; SQL is built only from code constants and every value is a bound parameter; procedure
files are looked up from a closed list of fault codes, never from a path the model gives;
the DuckDB connection cannot read files outside the dataset, load extensions or change
settings after start-up; the model artifact is LightGBM text, not pickle; and every tool is
read-only. The eval set includes a prompt-injection question.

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

Re-run: `uvx pip-audit -r <(uv export --format requirements-txt --all-extras --no-emit-project)`
and `uvx bandit -r src`.
