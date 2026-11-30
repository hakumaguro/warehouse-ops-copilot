"""Tool plumbing: typed arguments, one context, errors the model can read.

Every tool is a pydantic model for its arguments plus a plain function. The
agent loop never calls a function with what the LLM sent; it validates first.
A bad argument becomes a short error message that goes back to the model as
the tool result, so the model can correct itself on the next step instead of
the whole run crashing (like returning a 400 with a body, not throwing a 500).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from warehouse_copilot.data import Store


class ToolError(Exception):
    """A problem the model can fix by calling the tool differently."""


MIN_DATE, MAX_DATE = date(2000, 1, 1), date(2100, 12, 31)


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("*")
    @classmethod
    def _sane_dates(cls, v: Any) -> Any:
        # A model can send 0001-01-01; date arithmetic on it would overflow.
        day = v.date() if isinstance(v, datetime) else v
        if isinstance(day, date) and not MIN_DATE <= day <= MAX_DATE:
            raise ValueError(f"date must be between {MIN_DATE} and {MAX_DATE}")
        return v


@dataclass
class ToolContext:
    store: Store
    _cache: dict[str, Any] = field(default_factory=dict)

    @property
    def now(self) -> pd.Timestamp:
        """The dataset's 'now' (local time). Everything relative is relative to this."""
        if "now" not in self._cache:
            self._cache["now"] = self.store.data_end_local()
        return self._cache["now"]

    @property
    def first_day(self) -> date:
        if "first_day" not in self._cache:
            first = self.store.df("SELECT min(timezone('Asia/Tokyo', ts)) AS t FROM telemetry")
            self._cache["first_day"] = pd.Timestamp(first["t"].iloc[0]).date()
        return self._cache["first_day"]

    @property
    def last_day(self) -> date:
        return self.now.date()

    def period(
        self, start: date | None, end: date | None, default_days: int = 7
    ) -> tuple[date, date]:
        end = end or self.last_day
        start = start or end - timedelta(days=default_days - 1)
        if start > end:
            raise ToolError(f"start_date {start} is after end_date {end}")
        if end < self.first_day or start > self.last_day:
            raise ToolError(
                f"no data for {start}..{end}; data covers {self.first_day}..{self.last_day}"
            )
        return max(start, self.first_day), min(end, self.last_day)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[Args]
    fn: Callable[[ToolContext, Any], dict[str, Any]]

    def json_schema(self) -> dict[str, Any]:
        schema = self.args.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return schema

    def run(self, ctx: ToolContext, raw: dict[str, Any] | str | None) -> dict[str, Any]:
        """Validate and run. Never raises for bad input: returns {"error": ...} instead."""
        try:
            data = json.loads(raw) if isinstance(raw, str) else (raw or {})
            args = self.args.model_validate(data)
        except json.JSONDecodeError as e:
            return {"error": f"arguments are not valid JSON: {e.msg}"}
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in e.errors()
            )
            return {"error": f"invalid arguments: {problems}"}
        try:
            return self.fn(ctx, args)
        except ToolError as e:
            return {"error": str(e)}
        except Exception as e:
            # A bug in a tool must not crash the whole run. The model gets a short,
            # generic message; the type is enough for the trace and the run log.
            return {"error": f"the tool failed ({type(e).__name__}); try other arguments"}


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame -> JSON-friendly rows: rounded floats, ISO times, no NaN."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            out[col] = s.dt.strftime("%Y-%m-%d %H:%M")
        elif pd.api.types.is_float_dtype(s):
            out[col] = s.round(2)
    out = out.astype(object).where(out.notna(), None)
    return [
        {k: (v.isoformat() if isinstance(v, date) else v) for k, v in row.items()}
        for row in out.to_dict("records")
    ]
