"""'Remember how you did that': the steps that worked, kept as a how-to memory.

Measured (2026-11-21): after "dim both office lights to 30 percent" worked, the user said "good job,
make sure you remember how you did that". The remember tool saved Somni's reply ("both lights are
now at 30% brightness with a teal hue"): how the lights WERE, not how it was done, and the
conversation log keeps no tool calls, so the sleep could not recover the method either. What the
user meant is the procedure: which tool, with which devices and values. That is known exactly at
the time (the turn's tool calls), so it is written from them here, with no model call.
"""
from __future__ import annotations

import json

WINDOW_S = 15 * 60               # "that" means the last thing it did, a little while ago at most
MAX_STEPS = 6
MAX_VALUE = 80


def _value(v) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, default=str)[:MAX_VALUE]
    return str(v)[:MAX_VALUE]


def step(call) -> str:
    args = {k: v for k, v in (getattr(call, "arguments", None) or {}).items() if v not in (None, "", [], {})}
    inside = ", ".join(f"{k}={_value(v)}" for k, v in args.items())
    return f"{call.name}({inside})"


def worked(calls: list, acting: set[str]) -> list:
    """The calls that changed something and succeeded, in order (looking things up is not the how)."""
    return [c for c in calls if getattr(c, "ok", False) and c.name in acting]


def procedure(request: str, calls: list) -> str:
    """'How to "dim both office lights to 30 percent" (this worked): home_control(...); ...'"""
    steps = [step(c) for c in calls[:MAX_STEPS]]
    more = f" (+{len(calls) - MAX_STEPS} more)" if len(calls) > MAX_STEPS else ""
    request = " ".join(str(request).split())[:160]
    return f'How to "{request}" (this worked, the user approved it): ' + "; then ".join(steps) + more + "."
