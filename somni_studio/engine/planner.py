"""Plan first, then do, checked by code (2026-12-02; docs/target-architecture.md, layer 3).

The tool loop (agent.ToolAgent) lets the model take one step at a time and asks the model, after each reply, whether
everything is done; a 4B model stops early and its own check lets it (the user, 12-02: "good multi step reasoning
without stopping early"). Here, after TinyAgent / LLMCompiler (a planner writes every step first, an executor runs
them; github.com/SqueezeAILab/LLMCompiler) and ReWOO (a plan needs explicit ask / cannot steps or it fails on missing
information; arXiv 2305.18323):

1. Look: code looks up the tools for the request (find_tools, as the model would) and reads the house and the
   schedule (home_states, schedule_list), each recorded as the call it is, so the plan is written knowing what can be
   done, what is on and what is scheduled.
2. Plan: the model writes every step at once as JSON, with the exact ids it was shown, plus "ask" (what it must know
   first) and "cannot" (what no tool here does).
3. Do: code runs the steps in order.
4. Check: code reads the house again and checks what each step was for (a light turned off is off); a step that did
   not take is planned again once, with what happened.
5. Say: the model writes the reply from what was really done (the same persona and prompt as the tool loop's answer).

Nothing ends while a step is undone, and "done" is decided by what the house and the schedule show, not by the model.
Off until measured: the setting tools.agent = "planner" (or SOMNI_AGENT=planner) (scripts/exam.py multistep, practice, sets B/C, chat replay).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import time

from ..events import EventType
from ..tools.catalog import BY_NAME, CallRecord, Tool, ToolContext, available_tools, run_tool
from .agent import AgentResult, Step, context_message, system_message
from .types import Emitter

log = logging.getLogger(__name__)

PLAN_TOKENS = 500
REPLANS = 1                        # a step that did not take is planned again this many times
MAX_STEPS = 12
LOOK_TOOLS = ("home_states", "schedule_list")
# What a plan may always use besides what find_tools found for the request: the house and the schedule, which most
# multi-step requests touch together ("on now, off in an hour", "cancel that and remind me of this").
CORE_TOOLS = ("home_control", "reminder", "schedule", "schedule_cancel")
PLAN_PROMPT = """You are Somni, a home assistant. Plan how to do everything the user asked, before doing any of it.

The time now: {now}
The house right now (each device: id, name, state):
{house}
Scheduled now (each job: id, what, when):
{jobs}
Before this (most recent last):
{history}
The user said: {request}
{done}
Tools (name: what it does; its arguments):
{tools}

Reply with JSON only, in this form:
{{"steps": [{{"tool": "<tool name>", "args": {{<arguments>}}}}], "ask": "<a question for the user, or empty>", \
"cannot": "<what none of these tools can do, or empty>"}}

How to plan:
- Every part of the request is a step: two devices are two steps; "on now and off in an hour" is a step now and a
  scheduled step; "cancel X and set Y" is a cancel step and a new step.
- Use the device ids and job ids exactly as shown above.
- Nothing for what is already as the user wants (a light already off) or for a question the lists above answer:
  that goes in the reply.
- If you must know something first (when, which of two, what), put the question in "ask" and leave out only the
  steps that need its answer.
- If part of it cannot be done with these tools, say what in "cannot" and still plan the rest.
- No steps at all when nothing in the house or the schedule needs to change or be looked up."""


def _json_object(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_plan(text: str) -> dict | None:
    """{"steps": [{"tool", "args"}], "ask": str, "cannot": str}, or None if it is not a plan."""
    obj = _json_object(text)
    if obj is None:
        return None
    steps = []
    for s in obj.get("steps") or []:
        if isinstance(s, dict) and isinstance(s.get("tool"), str):
            args = s.get("args") if isinstance(s.get("args"), dict) else {}
            steps.append({"tool": s["tool"].strip(), "args": args})
    return {"steps": steps[:MAX_STEPS], "ask": str(obj.get("ask") or "").strip(),
            "cannot": str(obj.get("cannot") or "").strip()}


def expected(record: CallRecord) -> tuple[str, str] | None:
    """(entity_id, state) a device step was for, checkable in the house afterwards; None if there is nothing to read."""
    if record.name != "home_control" or not record.ok:
        return None
    eid, action = str(record.arguments.get("entity_id", "")), record.arguments.get("action")
    if action == "turn_off":
        return eid, "off"
    if action in ("turn_on", "set") and eid.startswith(("light.", "switch.", "fan.")):
        return eid, "on"
    return None


class PlanAgent:
    """The same interface as agent.ToolAgent: run(question, context, tools, history) -> AgentResult | None."""

    def __init__(self, backend, ctx: ToolContext, emit: Emitter, max_rounds: int = 3) -> None:
        self.backend, self.ctx, self.emit = backend, ctx, emit
        self.corrections: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _call(self, name: str, args: dict, records: list[CallRecord]) -> CallRecord:
        cid = f"call_{len(records)}"
        self.emit(EventType.TOOL_CALL, call_id=cid, name=name, arguments=args)
        record = run_tool(name, args, self.ctx)
        records.append(record)
        self.emit(EventType.TOOL_RESULT, call_id=cid, name=name, ok=record.ok, summary=record.summary())
        return record

    @staticmethod
    def _house_lines(record: CallRecord) -> str:
        rows = (record.result or {}).get("devices") or []
        lines = []
        for r in rows[:60]:
            extra = ", ".join(f"{k} {r[k]}" for k in ("brightness", "temperature", "current_temperature",
                                                       "unit_of_measurement", "media_title") if k in r)
            lines.append(f"- {r.get('entity_id')}: {r.get('name')}, {r.get('state')}" + (f" ({extra})" if extra else ""))
        return "\n".join(lines) or "(nothing)"

    @staticmethod
    def _job_lines(record: CallRecord) -> str:
        rows = (record.result or {}).get("scheduled") or []
        return "\n".join(f"- {r.get('id')}: {r.get('job')}" for r in rows) or "(nothing)"

    @staticmethod
    def _tool_lines(tools: list[Tool]) -> str:
        out = []
        for t in tools:
            if t.name in LOOK_TOOLS:
                continue
            props = t.schema()["function"]["parameters"].get("properties", {})
            args = ", ".join(f"{k}" + (f" ({'/'.join(v['enum'])})" if v.get("enum") else "") for k, v in props.items())
            out.append(f"- {t.name}: {t.description.split('. ')[0].rstrip('.')}. Arguments: {args or 'none'}")
        return "\n".join(out)

    def _plan(self, question: str, history: list[dict], tools: list[Tool], house: str, jobs: str,
              done: str = "") -> dict | None:
        hist = "\n".join(f"{m['role']}: {str(m.get('content', ''))[:200]}" for m in history[-6:]
                         if m.get("role") in ("user", "assistant") and not m.get("tool_calls")) or "(nothing)"
        prompt = PLAN_PROMPT.format(now=dt.datetime.now().strftime("%A %d %B %Y, %H:%M"), house=house, jobs=jobs,
                                    history=hist, request=question, done=done, tools=self._tool_lines(tools))
        try:
            return parse_plan(self.backend.complete([{"role": "user", "content": prompt}], PLAN_TOKENS))
        except Exception as exc:  # noqa: BLE001 - no plan: the caller falls back
            log.warning("planning failed: %s", exc)
            return None

    def _check(self, records: list[CallRecord], tried: list[CallRecord]) -> tuple[list[str], str]:
        """What did not take: each device step read back from the house; failed calls as they failed."""
        missed = [f"{r.name}({json.dumps(r.arguments)}): {r.error}" for r in tried if not r.ok]
        want = [e for e in (expected(r) for r in tried) if e]
        house = ""
        if want or tried:
            after = self._call("home_states", {}, records) if want else None
            if after is not None and after.ok:
                states = {d.get("entity_id"): d.get("state") for d in (after.result or {}).get("devices") or []}
                missed += [f"{eid} should be {s} but is {states.get(eid)}" for eid, s in want
                           if eid in states and states[eid] != s]
                house = self._house_lines(after)
        return missed, house

    # ------------------------------------------------------------------ the turn
    def run(self, question: str, context: list, tools: list[Tool], history: list[dict] = (),
            forced: list[dict] | None = None) -> AgentResult | None:
        started = time.perf_counter()
        records: list[CallRecord] = []
        history = list(history)
        usable = {t.name: t for t in available_tools(self.ctx)}
        found = set()
        if "find_tools" in usable:
            got = self._call("find_tools", {"need": question[:200]}, records)
            found = {row.get("name") for row in (got.result or {}).get("tools") or []}
        names = found | set(CORE_TOOLS) | {t.name for t in tools}
        tools = [usable[n] for n in usable if n in names and n not in ("find_tools", "ask_teacher")]
        allowed = {t.name for t in tools} | set(LOOK_TOOLS)
        look = [self._call(name, {}, records) for name in LOOK_TOOLS if name in usable]
        house = next((self._house_lines(r) for r in look if r.name == "home_states" and r.ok), "(no smart home)")
        jobs = next((self._job_lines(r) for r in look if r.name == "schedule_list" and r.ok), "(nothing)")
        plan = self._plan(question, history, tools, house, jobs)
        if plan is None:
            return None                                   # the tool loop takes the request instead
        asked, cannot = plan["ask"], plan["cannot"]
        done_lines = ""
        for round_no in range(REPLANS + 1):
            tried = []
            for s in plan["steps"]:
                if s["tool"] not in allowed or s["tool"] not in BY_NAME:
                    records.append(CallRecord(s["tool"], s["args"], False, error=f"there is no tool called {s['tool']}"))
                    tried.append(records[-1])
                    continue
                tried.append(self._call(s["tool"], s["args"], records))
            missed, house_after = self._check(records, tried)
            if not missed or round_no == REPLANS:
                if missed:
                    self.corrections.append({"kind": "a step did not take", "wrong": missed})
                break
            done_lines = ("Already done (results):\n" + "\n".join(f"- {r.name}({json.dumps(r.arguments)}): "
                                                                 f"{r.summary()}" for r in tried)
                          + "\nNot done yet:\n" + "\n".join(f"- {m}" for m in missed)
                          + "\nPlan only what is still not done.")
            plan = self._plan(question, history, tools, house_after or house, jobs, done_lines)
            if plan is None:
                break
            asked, cannot = asked or plan["ask"], cannot or plan["cannot"]
        text = self._say(question, context, history, records, asked, cannot, missed)
        log.info("plan turn: %d calls, %.1fs", len(records), time.perf_counter() - started)
        return AgentResult(text, records, self._messages(question, history, records, text), list(self.corrections))

    # ------------------------------------------------------------------ the reply
    def _messages(self, question: str, history: list[dict], records: list[CallRecord], text: str) -> list[dict]:
        """The turn as tool-call messages (what lessons and the chat history read), from the request on."""
        out = [{"role": "user", "content": question}]
        for i, r in enumerate(records):
            cid = f"call_{i}"
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": r.name, "arguments": r.arguments}}]})
            out.append({"role": "tool", "tool_call_id": cid, "name": r.name, "content": r.for_model()})
        return out + [{"role": "assistant", "content": text}]

    def _say(self, question: str, context: list, history: list[dict], records: list[CallRecord], asked: str,
             cannot: str, missed: list[str]) -> str:
        notes = []
        if asked:
            notes.append(f"You still need to ask the user: {asked}")
        if cannot:
            notes.append(f"Tell the user plainly you cannot: {cannot}")
        if missed:
            notes.append("These did not work; say so plainly: " + "; ".join(missed))
        states = self.ctx.mentioned_devices(question)
        now = context_message(context, states, self.ctx.notes())
        messages = [system_message(devices=self.ctx.device_names())] + ([now] if now else []) + history[-6:]
        messages += self._messages(question, [], records, "")[:-1]
        messages.append({"role": "user", "content": "(Now reply to me in one or two sentences, saying only what the "
                         "results above show" + (": " + " ".join(notes) if notes else "") + ")"})
        try:
            step = self.backend.step(messages, [], first=False)
        except Exception as exc:  # noqa: BLE001 - a reply from the results, in plain words
            log.warning("the reply failed: %s", exc)
            step = None
        text = (step.text if isinstance(step, Step) else "") or ""
        if text.strip():
            return text.strip()
        return asked or (f"Sorry, sir: {cannot}." if cannot else "Done, sir.")
