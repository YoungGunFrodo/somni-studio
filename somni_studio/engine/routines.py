"""Routines learned from habits (docs/sentient-design.md, W6): a request done the same way many times, with no
correction, runs its tool calls directly, with no model. workspace/habits.py decides what is a routine.

Like the fast path, a routine is never used for a request with a lesson about it in recall, for a "later" request, or
for a risky one; every call runs through the normal tool path with all its checks; and a call that fails ends the
routine honestly (what failed is the answer) instead of guessing. The turn is kept like any tool turn, so a correction
links to it, and the correction demotes the routine.

ROUTINES is set by the workspace while workspace.habits is on; None (the default) means no routines at all.
"""
from __future__ import annotations

import logging

from ..events import EventType
from ..tools.catalog import LATER, CallRecord, ToolContext, risky_request, run_tool
from .agent import AgentResult
from .fast_path import _has_lesson
from .types import Emitter

log = logging.getLogger(__name__)

ROUTINES = None          # callable(question) -> {"request", "calls": [[name, args], ...]} | None


def try_routine(question: str, context: list, ctx: ToolContext | None, emit: Emitter) -> AgentResult | None:
    if ROUTINES is None or ctx is None or _has_lesson(context) or LATER.search(question) or risky_request(question):
        return None
    try:
        routine = ROUTINES(question)
    except Exception:
        log.exception("routine lookup failed")
        return None
    if not routine:
        return None
    records: list[CallRecord] = []
    messages = [{"role": "user", "content": question}]
    for i, (name, args) in enumerate(routine["calls"]):
        cid = f"routine_{i}"
        emit(EventType.TOOL_CALL, call_id=cid, name=name, arguments=args)
        record = run_tool(name, dict(args), ctx)
        emit(EventType.TOOL_RESULT, call_id=cid, name=name, ok=record.ok, summary=record.summary())
        records.append(record)
        messages += [{"role": "assistant", "content": "", "tool_calls": [
                          {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]},
                     {"role": "tool", "tool_call_id": cid, "name": name, "content": record.for_model()}]
        if not record.ok:
            break
    failed = [r for r in records if not r.ok]
    if failed:
        text = f"I tried my usual way, sir, but {failed[0].name} failed: {failed[0].error[:160]}"
    else:
        done = "; ".join(r.summary() for r in records if r.summary())[:240]
        text = f"Done, sir{': ' + done if done else ''}."
    emit(EventType.TOKEN, text=text, replace=True)
    messages.append({"role": "assistant", "content": text})
    log.info("routine: %r ran %d calls (%s)", question[:60], len(records), "failed" if failed else "ok")
    return AgentResult(text, records, messages, [])
