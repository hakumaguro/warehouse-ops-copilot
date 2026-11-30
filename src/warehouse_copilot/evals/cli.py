"""Build and run the eval set.

uv run woc-eval build                         # evals/golden.json from data/generated
uv run woc-eval run --provider baseline       # score the offline rule baseline
uv run woc-eval run --provider claude --record recordings/eval_claude.jsonl
uv run woc-eval run --provider replay --replay-file recordings/eval_claude.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from warehouse_copilot.agent import PROVIDERS, make_client
from warehouse_copilot.data import Store
from warehouse_copilot.evals.golden import build
from warehouse_copilot.evals.runner import check_dataset, load, run_eval, table
from warehouse_copilot.tools import ToolContext


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Warehouse copilot eval set.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the golden set from a dataset's ground truth")
    b.add_argument("--data", type=Path, default=Path("data/generated"))
    b.add_argument("--out", type=Path, default=Path("evals/golden.json"))
    r = sub.add_parser("run", help="run the agent on the golden set and score it")
    r.add_argument("--provider", choices=PROVIDERS, default="baseline")
    r.add_argument("--data", type=Path, default=Path("data/generated"))
    r.add_argument("--golden", type=Path, default=Path("evals/golden.json"))
    r.add_argument("--out", type=Path, help="results JSON (default evals/results/<provider>.json)")
    r.add_argument("--replay-file", type=Path, default=Path("recordings/eval_claude.jsonl"))
    r.add_argument("--record", type=Path, help="also save each run for replay")
    r.add_argument("--only", nargs="*", help="question ids to run")
    r.add_argument("--max-steps", type=int, default=8)
    args = p.parse_args(argv)

    if args.cmd == "build":
        golden = build(args.data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", "utf-8")
        print(f"{len(golden['questions'])} questions -> {args.out}")
        return

    golden = load(args.golden)
    try:
        check_dataset(golden, args.data)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    if args.only and (unknown := set(args.only) - {q["id"] for q in golden["questions"]}):
        sys.exit(f"error: unknown question ids: {', '.join(sorted(unknown))}")
    ctx = ToolContext(Store(args.data))
    try:
        client = make_client(args.provider, ctx, args.replay_file)
    except Exception as e:  # missing key, missing extra, bad model name
        sys.exit(f"error: {e}")
    report = run_eval(
        golden,
        client,
        ctx,
        max_steps=args.max_steps,
        record=args.record,
        only=set(args.only) if args.only else None,
    )
    out = args.out or Path(f"evals/results/{args.provider}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str) + "\n", "utf-8")
    print(table(report))
    print(f"\nfull results -> {out}")


if __name__ == "__main__":
    main()
