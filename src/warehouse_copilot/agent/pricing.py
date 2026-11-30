"""USD per million tokens, list prices as of November 2026. Check the provider's pricing page.

Only models we have a published price for are listed. Anything else reports
tokens and no cost, rather than a guessed cost.
"""

from __future__ import annotations

from warehouse_copilot.agent.types import Usage

# model -> (input, output, cache read). Cache writes bill at 1.25x input on Claude.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
}


def cost_usd(model: str, usage: Usage) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    inp, out, cache_read = price
    total = (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + usage.cache_read_tokens * cache_read
        + usage.cache_write_tokens * inp * 1.25
    )
    return round(total / 1_000_000, 6)
