"""get_procedure: the maintenance procedure for a fault code, in English or Japanese.

The file name is built from two closed lists (fault code, language), never from
free text, so the model cannot ask for "../../etc/passwd".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from warehouse_copilot.tools.base import Args, ToolContext
from warehouse_copilot.tools.faults import FaultCodeArg

SOP_DIR = Path(__file__).parent / "sop"


class GetProcedureArgs(Args):
    fault_code: FaultCodeArg
    lang: Literal["en", "ja"] = "en"


def get_procedure(ctx: ToolContext, a: GetProcedureArgs) -> dict[str, Any]:
    text = (SOP_DIR / f"{a.fault_code}.{a.lang}.md").read_text(encoding="utf-8")
    return {"fault_code": a.fault_code, "lang": a.lang, "procedure": text}
