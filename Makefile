# Shortcuts. Each target is one uv command, so nothing here is required.
.PHONY: setup data test lint eval eval-claude eval-replay train charts app

setup:
	uv sync --locked --all-extras

data:
	uv run woc-generate --days 30 --seed 42

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

train:
	uv run woc-train

charts:
	uv run python scripts/make_charts.py --data data/generated --out docs/img

# Offline rule baseline: no API key, no cost.
eval: data
	uv run woc-eval run --provider baseline

# Real LLM run (needs ANTHROPIC_API_KEY; costs money). Records turns for replay.
eval-claude: data
	uv run woc-eval run --provider claude --record recordings/eval_claude.jsonl

# Re-score a recorded LLM run with no key and no cost.
eval-replay: data
	uv run woc-eval run --provider replay --replay-file recordings/eval_claude.jsonl \
		--out evals/results/replay.json

# The Streamlit page. Replay and rule-baseline modes need no key.
app: data
	uv run streamlit run app.py
