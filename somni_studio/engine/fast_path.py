"""The fast path: plain device commands go straight to Home Assistant, with no model in between.

"Turn off the office lights" does not need a 4B model to think for a minute: Home Assistant's own
assistant matches it against its sentence templates in a few milliseconds, knows the rooms, and
says exactly what it changed. So a request that is

    a command (not a question), for now (not "at 6pm"), one thing (no "and", "then", "if"),
    about devices by name or room (no "it" / "them", which need the conversation), and
    nothing a lesson from the user's corrections is about,

is handed to Home Assistant first. If Home Assistant did it, that is the answer. If it did not
understand ("make it cozy"), nothing has changed and the request goes on to the model as before,
having cost one local HTTP call. This is what lets Somni run on small hardware: the model is only
woken for what needs thinking.

The turn is kept like any tool turn (a home_assist call), so the chat shows it, and a correction
("only one turned on") links to it and becomes a lesson in sleep; a lesson on the topic then sends
that kind of request to the model, which reads the lesson.
"""
from __future__ import annotations

import logging
import re
import time

from ..events import EventType
from ..tools.catalog import HOME, LATER, CallRecord, ToolContext, risky_request
from .agent import AgentResult
from .types import Emitter

log = logging.getLogger(__name__)

MAX_WORDS = 14
# The one word-gated layer left in front of the model (2026-11-26 review). It is a reflex the user switches on
# (tools.fast_path), and Home Assistant's own result is the answer, so nothing it says is unchecked; but the gate
# is words. Replacing it (e.g. Home Assistant first for every short request) can only be measured on the real
# house, which changes real devices: that needs the user, so it stays as it is until then.
ACTION_WORDS = re.compile(r"\b(turn|switch|set|dim|brighten|toggle|start|stop|put|make|open|close|raise|lower|"
                          r"increase|decrease|change|play|pause|resume|activate|run|power|shut|kill|enable|disable|"
                          r"lock|unlock|arm|disarm|launch|watch|mute|unmute|louder|quieter|volume|skip)\b",
                          re.I)
QUESTION_START = re.compile(r"^\s*(is|are|was|were|does|do|did|has|have|what|which|how|who|when|where|why|"
                            r"tell me|can you tell|could you tell|check)\b", re.I)
ON_OFF = re.compile(r"\b(on|off|up|down)\b", re.I)


def asked_to_act(question: str) -> bool:
    """'Turn on the lights', 'lights off', 'can you dim the kitchen?' yes; 'is the fan on?' no."""
    if ACTION_WORDS.search(question):
        return True
    return bool(ON_OFF.search(question)) and not QUESTION_START.search(question)
NOT_SIMPLE = re.compile(
    r"\b(and|then|after|before|if|when|whenever|unless|until|while|but|also|except|"   # more than one thing
    r"it|its|them|they|those|these|that|this|one|ones|again|instead|back|"            # needs the conversation
    r"cozy|cosy|relax\w*|romantic|movie|party|mood|vibe|nicer?|better|enough|"         # needs judgement
    r"remember|why|sleep|news|weather|email|music|play|radio|song)\b", re.I)


def simple_command(question: str) -> bool:
    """'turn off the office lights', 'set the kitchen light to 40%', 'make the office lights blue'."""
    q = question.strip()
    words = re.findall(r"[a-z0-9%']+", q.lower())
    return (0 < len(words) <= MAX_WORDS and asked_to_act(q) and not q.endswith("?")
            and not NOT_SIMPLE.search(q) and not LATER.search(q) and not risky_request(q))


def _has_lesson(context: list) -> bool:
    return any(str(getattr(m, "key", "")).startswith("lesson/") for m in context)


def _reply(out: dict) -> str:
    """Home Assistant's own words, said the Somni way."""
    said = str(out.get("home_assistant_said") or "").strip().rstrip(".!")
    if out.get("failed"):
        done = ", ".join(out.get("changed") or [])
        missed = ", ".join(out["failed"])
        after = out.get("states_after") or {}
        why = ""
        if after and all(s == "unavailable" for s in after.values()):
            why = " Home Assistant shows it as unavailable, so it may be switched off at the wall or off the Wi-Fi."
        elif after and all(s == "off" for s in after.values()):
            why = " It's still off after the command; the bulb or its breaker is worth checking."
        elif after:
            why = f" It still shows as {', '.join(sorted(set(after.values())))}."
        return (f"I'm afraid {missed} didn't respond, sir" + (f"; {done} did." if done else "; nothing changed.")
                + why)
    return f"{said}, sir." if said else "Done, sir."


def try_fast(question: str, context: list, ctx: ToolContext | None, emit: Emitter) -> AgentResult | None:
    """The answer, if Home Assistant did it on its own; None to go on to the model."""
    if ctx is None or not ctx.integration_ready(HOME.id) or not simple_command(question) or _has_lesson(context):
        return None
    from ..integrations import ha_features
    from ..integrations.base import CheckFailed
    clock = time.perf_counter()
    try:
        out = ha_features.assist(ctx.integration_config(HOME.id), question)
    except CheckFailed as exc:
        if ctx.relocate is None or not ctx.relocate(HOME.id):
            log.info("fast path: Home Assistant unreachable (%s); asking the model", exc)
            return None
        try:                                            # it had moved: once more at its new address
            out = ha_features.assist(ctx.integration_config(HOME.id), question)
        except CheckFailed:
            return None
    out = ha_features.confirm(ctx.integration_config(HOME.id), out, question)
    seconds = time.perf_counter() - clock
    done = out.get("result") in ("action_done", "partly done", "failed") and (out.get("changed") or out.get("failed"))
    if not done:
        log.info("fast path: Home Assistant did not take %r (%s, %.2fs); asking the model",
                 question[:60], out.get("result"), seconds)
        return None
    log.info("fast path: %r done by Home Assistant in %.2fs", question[:60], seconds)
    args = {"request": question}
    ok = out.get("result") != "failed"
    record = CallRecord("home_assist", args, ok, out if ok else {}, "" if ok else out.get("note", "it failed"))
    emit(EventType.TOOL_CALL, call_id="fast_0", name="home_assist", arguments=args)
    emit(EventType.TOOL_RESULT, call_id="fast_0", name="home_assist", ok=ok, summary=record.summary())
    text = _reply(out)
    emit(EventType.TOKEN, text=text, replace=True)
    messages = [{"role": "user", "content": question},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "fast_0", "type": "function", "function": {"name": "home_assist", "arguments": args}}]},
                {"role": "tool", "tool_call_id": "fast_0", "name": "home_assist", "content": record.for_model()},
                {"role": "assistant", "content": text}]
    return AgentResult(text, [record], messages, [])
