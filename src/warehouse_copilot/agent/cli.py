"""Ask the copilot from the terminal.

uv run woc-chat "Which conveyor ran hottest yesterday?"          # Claude (needs a key)
uv run woc-chat --provider baseline "Totes by line last 7 days"  # no key, rules only
uv run woc-chat                                                  # interactive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from warehouse_copilot.agent import PROVIDERS, make_client, run
from warehouse_copilot.agent.providers.replay import save
from warehouse_copilot.data import Store
from warehouse_copilot.tools import ToolContext


def _print(result, show_trace: bool) -> None:
    if show_trace:
        for e in result.trace:
            if e["kind"] == "tool":
                status = "error" if e["error"] else "ok"
                args = json.dumps(e["arguments"], ensure_ascii=False)
                print(f"  -> {e['name']}({args}) {status} {e['latency_s'] * 1000:.0f} ms")
    print(result.answer)
    u = result.usage
    cost = "n/a" if result.cost_usd is None else f"${result.cost_usd:.4f}"
    print(
        f"[{result.provider}/{result.model} | {len(result.tool_calls)} tool calls | "
        f"in {u.input_tokens} + cached {u.cache_read_tokens}, out {u.output_tokens} tokens | "
        f"{cost} | {result.latency_s:.1f} s]"
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Ask the warehouse ops copilot.")
    p.add_argument("question", nargs="*")
    p.add_argument("--provider", choices=PROVIDERS, default="claude")
    p.add_argument("--data", type=Path, default=Path("data/generated"))
    p.add_argument("--replay-file", type=Path, default=Path("recordings/demo.jsonl"))
    p.add_argument("--record", type=Path, help="append each run to this JSONL recording")
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--trace", action="store_true", help="show tool calls")
    args = p.parse_args(argv)

    ctx = ToolContext(Store(args.data))
    try:
        client = make_client(args.provider, ctx, args.replay_file)
    except (ValueError, ImportError) as e:
        sys.exit(f"error: {e}")

    def ask(q: str) -> None:
        try:
            result = run(q, client, ctx, max_steps=args.max_steps)
        except KeyError as e:
            print(f"error: {e.args[0]}")
            return
        _print(result, args.trace)
        if args.record:
            save(args.record, result)

    if args.question:
        ask(" ".join(args.question))
        return
    print(f"Data until {ctx.now:%Y-%m-%d %H:%M} JST. Ctrl-D to quit.")
    for line in sys.stdin:
        if line.strip():
            ask(line.strip())


if __name__ == "__main__":
    main()
