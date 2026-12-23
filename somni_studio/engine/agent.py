"""Tool calling: the assistant decides whether a question needs a tool, calls it, and answers from
what came back.

    question ─► step: does the model start a tool call?
                 ├─ no  ─► (local model) Somni answers as usual, with its experts and memory
                 │         (server)      the server's reply is the answer
                 └─ yes ─► run the tool(s) ─► step again with the results ─► … ─► the answer

Local model: the decision runs the base model (experts off; they are trained on facts, not on
tool use) with the model's own chat template, which lists the tools. Generation stops after a few
tokens when the reply is clearly not a tool call, so ordinary questions pay only for reading the
prompt. Tool calls are parsed from the Hermes/Qwen format: <tool_call>{"name": ..., "arguments": ...}</tool_call>.

Server: OpenAI-compatible tool calling (LM Studio, llama-server with --jinja).
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from ..events import EventType
from ..tools.catalog import BY_NAME, CallRecord, Tool, ToolContext, run_tool
from . import model_profile, working_memory
from .conversation import with_history
from .types import Emitter

log = logging.getLogger(__name__)

TOOL_CALL_OPEN = "<tool_call>"
TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
TRAILING_JUNK_RE = re.compile(r"(?<=\})[^}]*$", re.S)           # an unclosed block: drop what follows the JSON
XML_FUNCTION_RE = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
XML_PARAMETER_RE = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.S)
END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>")
DECIDE_TOKENS = 200
SERVER_TIMEOUT_S = 120

SYSTEM = ("You are Somni, a helpful assistant that lives on the user's own computer and remembers what you "
          "talk about. What you can sense and do changes as things are connected, so never answer from a guess "
          "about yourself: whether you can do something (see, recognise faces, play music, ...) is a question for "
          "find_tools or system_status. Your tools are what you can check and do right now: use one whenever the "
          "user asks about or wants to change something a tool covers, and do it in this reply (never say you "
          "will do it, do it). When the user corrects you or tells you something you should keep, check it if a "
          "tool can, then remember it (or ask what they mean): never argue from what you assumed. "
          "Never guess the state of a device: check it with a tool. "
          "When you need something you do not know (where the user is, a name, a fact), work it out before "
          "asking: look in your memories and your files (the notes kept in your workspace), then ask this "
          "computer (computer_info), then search the web. Ask the "
          "user only when none of those can tell you. When a tool says it needs something, get it and then call "
          "that tool again: finish what the user asked before answering. Never say something happened "
          "unless a tool result shows it did; if a tool failed, say plainly what failed. Your earlier replies "
          "show the tools they used: one with no tool call changed nothing. "
          "For anything else, just answer. After using a tool, reply in one or two short spoken sentences.")


@dataclass
class Step:
    calls: list[dict] = field(default_factory=list)     # [{"name": str, "arguments": dict}]
    text: str | None = None                             # the reply, when there was no tool call
    own: bool = False      # a first reply with no tool: Somni's own answer if the goal check passes it (routing)
    # What the model thought before this step (llama-server's reasoning_content). Kept with its tool calls so the
    # next step reads why it made them: Qwen3.5's template shows the thinking of every step since the request, which
    # is how a chain of checks is reasoned through (2026-12-06: it was dropped, so each step started from nothing).
    thought: str = ""


class Backend(Protocol):
    def step(self, messages: list[dict], tools: list[dict], first: bool) -> Step | None:
        """One model turn. On the first turn a backend may return None for "no tool needed; answer
        the normal way" instead of a reply."""


def _value(raw: str):
    """A parameter value from the XML format: numbers, booleans and JSON stay typed."""
    text = raw.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    return value if isinstance(value, (int, float, bool, list, dict)) or value is None else text


def parse_tool_calls(text: str) -> list[dict]:
    """Tool calls in either format the Qwen family uses:
        JSON  <tool_call>{"name": "home_states", "arguments": {"search": "fan"}}</tool_call>    (Qwen3)
        XML   <tool_call><function=home_states><parameter=search>fan</parameter></function></tool_call>   (Qwen3.5)
    """
    calls = []
    for block in TOOL_BLOCK_RE.findall(text):
        block = block.strip()
        if block.startswith("{"):
            try:
                data = json.loads(TRAILING_JUNK_RE.sub("", block))
            except json.JSONDecodeError:
                continue
            name = data.get("name")
            args = data.get("arguments", data.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(name, str):
                calls.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
            continue
        for name, body in XML_FUNCTION_RE.findall(block):
            calls.append({"name": name, "arguments": {k: _value(v) for k, v in XML_PARAMETER_RE.findall(body)}})
    return calls


def clean_reply(text: str) -> str:
    for marker in END_MARKERS:
        text = text.replace(marker, "")
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def could_be_tool_call(text: str) -> bool:
    t = text.lstrip()
    return t.startswith(TOOL_CALL_OPEN) or TOOL_CALL_OPEN.startswith(t)


# ---------------------------------------------------------------- local model
# The prompt is read this many tokens at a time. Read in one go, attention needs memory that grows
# with the square of the prompt (a 6000-token prompt: several GB on top of the model); in pieces it
# stays small and flat, which is what lets a small machine run this.
PREFILL_CHUNK = 512


class LocalBackend:
    """The in-process model, through its chat template's tool support."""

    def __init__(self, model, tokenizer, telemetry=None, max_new_tokens: int = 256) -> None:
        self.model, self.tok, self.telemetry = model, tokenizer, telemetry
        self.max_new_tokens = max_new_tokens

    def _generate(self, prompt: str, max_new: int, stop_unless_tool: bool, should_stop=None) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        start = enc.input_ids.shape[1]
        tok = self.tok

        class NotAToolCall(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                text = tok.decode(input_ids[0, start:], skip_special_tokens=False)
                return not could_be_tool_call(text)

        class Asked(StoppingCriteria):
            # The mind's thoughts stop at the next token when the user asks something (mind review A3).
            def __call__(self, input_ids, scores, **kwargs):
                return bool(should_stop())

        criteria = ([NotAToolCall()] if stop_unless_tool else []) + ([Asked()] if should_stop else [])
        stops = StoppingCriteriaList(criteria) if criteria else None
        ectx = getattr(self.model, "_expert_ctx", None)
        if ectx is not None:
            ectx["off"], ectx["route"] = True, None          # the base model reads and writes tool calls
        from . import gpu_memory
        chunk = {"prefill_chunk_size": PREFILL_CHUNK} if start > PREFILL_CHUNK else {}
        t0 = time.monotonic()
        try:
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id, stopping_criteria=stops, **chunk)
            log.info("model: read %d tokens, wrote %d, %.1f s (%s)", start, out.shape[1] - start,
                     time.monotonic() - t0, "deciding on tools" if stop_unless_tool else "writing")
        except RuntimeError as exc:
            if not gpu_memory.is_oom(exc):
                raise
            log.warning("out of graphics memory on a %d-token prompt (%s): %s", start, gpu_memory.usage(), exc)
            del enc
            gpu_memory.release()
            raise gpu_memory.OutOfGraphicsMemory(
                "I ran out of graphics memory on that one. Other programs may be using the graphics "
                "card; closing them, or asking more simply, should help.") from None
        finally:
            if ectx is not None:
                ectx["off"] = False
        return self.tok.decode(out[0, start:], skip_special_tokens=False)

    def step(self, messages: list[dict], tools: list[dict], first: bool) -> Step | None:
        prompt = model_profile.render(self.tok, messages, think=False, tools=tools)
        if first:
            if self.telemetry is not None:
                self.telemetry.mute_tokens = True             # the decision is not part of the answer
            try:
                text = self._generate(prompt, DECIDE_TOKENS, stop_unless_tool=True)
            finally:
                if self.telemetry is not None:
                    self.telemetry.mute_tokens = False
            calls = parse_tool_calls(text)
            return Step(calls=calls) if calls else None
        if self.telemetry is not None:                        # stream the reply unless it is a tool call
            self.telemetry.restart_text(hold=could_be_tool_call)
        text = self._generate(prompt, self.max_new_tokens, stop_unless_tool=False)
        calls = parse_tool_calls(text)
        return Step(calls=calls) if calls else Step(text=clean_reply(text))

    def complete(self, messages: list[dict], max_new: int, should_stop=None) -> str:
        """A short plain reply from the base model, kept out of the live answer (no streaming).
        `should_stop`: checked after every token; True ends the reply early."""
        prompt = model_profile.render(self.tok, messages, think=False)
        if self.telemetry is not None:
            self.telemetry.mute_tokens = True
        try:
            return clean_reply(self._generate(prompt, max_new, stop_unless_tool=False, should_stop=should_stop))
        finally:
            if self.telemetry is not None:
                self.telemetry.mute_tokens = False


# ---------------------------------------------------------------- server

def with_thought(message: dict, step) -> dict:
    """An assistant turn with the thinking that led to it, when there was any (Step.thought)."""
    thought = getattr(step, "thought", "") or ""
    return {**message, "reasoning_content": thought} if thought else message


def inner(text: str) -> dict:
    """A note from Somni's own checking, as its own thought, never as the user speaking (the user, 2026-12-05: Studio's
    "(You did not answer...)" read as the user saying it, and the reply began "I did answer, sir"). A system turn in
    the first person."""
    return {"role": "system", "content": f"(My own thought, not something the user said: {text})"}


def _openai_messages(messages: list[dict]) -> list[dict]:
    """The OpenAI API wants tool-call arguments as a JSON string; chat templates (Qwen3.5) want a
    dict. Messages keep dicts; this makes the string form for servers."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{**c, "function": {**c["function"],
                                                        "arguments": json.dumps(c["function"]["arguments"])}}
                                     for c in m["tool_calls"]]}
        out.append(m)
    return out


class ServerBackend:
    """An OpenAI-compatible server's native tool calling. Greedy (temperature 0), as the in-process model always
    was: the mind and its replay set were tuned on greedy answers, and one engine should answer the same way
    everywhere (2026-11-25: sampled at 0.1-0.2, the replay set lost a case it passes greedy)."""

    def __init__(self, url: str, model: str = "", max_new_tokens: int = 256, own_answers: bool = False,
                 lora: list[dict] | None = None) -> None:
        self.url, self.model, self.max_new_tokens = url.rstrip("/"), model, max_new_tokens
        self.lora = lora                 # this request's adapter strengths (llama-server's per-request `lora`)
        # The first reply naming no tool hands the request to Somni's own answer (None), as the in-process model
        # does: there the night's learning is on (llama.cpp routing, engine/providers.LlamaProvider).
        self.own_answers = own_answers

    def step(self, messages: list[dict], tools: list[dict], first: bool) -> Step | None:
        payload = {"messages": _openai_messages(messages), "tools": tools, "tool_choice": "auto", "temperature": 0,
                   "max_tokens": self.max_new_tokens}
        from .llama import THINK_TOKENS, thinking
        if thinking():                        # the thought comes back apart (reasoning_content); the reply is the same
            model_profile.think_payload(payload, model_profile.of_server(self.url), True)
            payload["max_tokens"] += THINK_TOKENS
        if self.model:
            payload["model"] = self.model
        req = urllib.request.Request(  # noqa: S310 - the server the user configured
            self.url + "/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=SERVER_TIMEOUT_S) as r:  # noqa: S310 - the configured server
            message = json.loads(r.read())["choices"][0]["message"]
        calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                # strict=False: code it writes comes with real line breaks inside the string (2026-12-06: code_run
                # was called five times with its code thrown away, "missing argument code")
                args = json.loads(fn.get("arguments") or "{}", strict=False)
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}})
        if not calls:
            calls = parse_tool_calls(message.get("content") or "")    # some servers leave them in the text
        thought = str(message.get("reasoning_content") or "").strip()
        if not calls and first and self.own_answers:
            return Step(text=clean_reply(message.get("content") or ""), own=True, thought=thought)
        return Step(calls=calls, thought=thought) if calls else             Step(text=clean_reply(message.get("content") or ""), thought=thought)

    def complete(self, messages: list[dict], max_new: int, should_stop=None) -> str:
        payload = {"messages": messages, "temperature": 0, "max_tokens": max_new}   # one request: no early stop
        from .llama import thinking
        if thinking():                                                               # checks stay quick
            model_profile.think_payload(payload, model_profile.of_server(self.url), False)
        if self.lora is not None:
            payload["lora"] = self.lora
        if self.model:
            payload["model"] = self.model
        req = urllib.request.Request(  # noqa: S310 - the server the user configured
            self.url + "/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=SERVER_TIMEOUT_S) as r:  # noqa: S310 - the configured server
            return clean_reply(json.loads(r.read())["choices"][0]["message"].get("content") or "")


# ---------------------------------------------------------------- the loop
@dataclass
class AgentResult:
    text: str
    calls: list[CallRecord]
    messages: list[dict] = field(default_factory=list)    # from the request on, corrections taken out
    corrections: list[dict] = field(default_factory=list)  # what Somni had to be corrected for


def offered_after_lookup(schemas: list[dict], found: list[dict], keep: set[str],
                         usable=lambda tool: True) -> list[dict]:
    """The tools offered after a lookup: the ones the turn started with, the ones it has already used, and the
    ones just found (`keep`: the names of the first two). Tools an earlier lookup found but the model never
    used are dropped: kept, they piled up
    (16 tool descriptions, 2,000 tokens, in a 2026-11-26 practice turn) and made multi-step turns too long to
    train on. The model can look a tool up again. Practice builds its training prompts with this, so what it
    learns from is what the model sees."""
    offered = [s for s in schemas if s["function"]["name"] in keep]
    have = {s["function"]["name"] for s in offered}
    for row in found:
        tool = BY_NAME.get(row.get("name", ""))
        if tool is not None and tool.name not in have and usable(tool):
            offered.append(tool.schema())
            have.add(tool.name)
    return offered


def system_message(devices: list[str] = (), tool_map: str = "") -> dict:
    """The fixed start of every tool prompt: the instructions and the user's device names. Only what rarely changes
    goes here, because the chat template puts the tool descriptions right after it, and a server reuses the
    longest unchanged start of the last prompt (2026-11-24: with memories and the time in it, nothing after the
    first lines could be reused). What changes per message is context_message(), placed just before the question."""
    content = SYSTEM
    if tool_map:
        content += "\n\n" + tool_map
    if devices:
        content += "\n\nThe user's smart-home devices: " + "; ".join(devices) + "."
    return {"role": "system", "content": content}


def context_message(context: list, states: list[dict] = (), notes: list[str] = ()) -> dict | None:
    """What is true for this message: live notes, the state of the devices the user named (read just now), and what
    recall found (the same lines Somni's own prompt uses)."""
    parts = list(notes)
    if states:
        parts.append("State of the devices the user mentioned, read just now: "
                     + "; ".join(json.dumps(s, ensure_ascii=False) for s in states) + ".")
    if context:
        from sleepai.models.llm import MEMORY_PREAMBLE
        lines = [f"- [{m.status}, {m.strength}] {m.key}: {m.summary}" for m in context]
        parts.append(MEMORY_PREAMBLE + "\n" + "\n".join(lines))
    return {"role": "system", "content": "\n\n".join(parts)} if parts else None


LOOKING_INTO = {"find_tools", "diagnose", "look_at_myself"}   # not computer_info: it can supply what a tool lacked (a town)


MAKES = {"file_write", "tool_make", "investigate_later", "practice_later"}   # lasting, though not acting on the house


def changes(name: str) -> bool:
    """Whether a tool changes or makes something that lasts: its `acts` flag, or one of MAKES (2026-12-08: a file it
    wrote was not a change to the claims check, so "I wrote index.html" after a working file_write was sent back as
    untrue)."""
    tool = BY_NAME.get(name)
    return name in MAKES or bool(tool is not None and tool.acts)


def _made_something(record: CallRecord) -> bool:
    return changes(record.name)


def _unfinished(records: list[CallRecord]) -> str | None:
    """What is left to do, as a note to the model, or None:
    - a tool that failed and was not tried again, although another tool succeeded after it;
    - a next step a tool said the request needs ("then"), not taken (measured: asked to name the new
      bulb, a 4B model scanned, saw it, and asked the user which bulb they meant)."""
    # A lookup is a means, never the end: it found tools for this request and none was used (2026-11-26, practice:
    # after find_tools a 4B model often answered "I'll set a reminder" and stopped, and the goal check passed it).
    if records and all(r.name == "find_tools" for r in records) and any(
            r.ok and (r.result or {}).get("tools") for r in records):
        # Only what was asked: after "are you able to play music?" the nudge alone sent a model that had answered
        # rightly ("Yes, I can play music...") on to play jazz nobody asked for (2026-11-28 practice, k1).
        return ("you looked up the tools for this but used none. If I asked you to do something, use the right "
                "one now and finish it, or tell me plainly why none of them can do it. If I only asked a question, "
                "answer it.")
    for i, record in enumerate(records):
        later = records[i + 1:]
        # Only a later tool that could have supplied what it lacked counts. Looking for tools or looking into why
        # something failed does not: after the camera failed and diagnose said the webcam is unplugged, this sent the
        # model back to the camera again (2026-12-04, five tries in a row live; 2026-12-05, two lessons).
        # A later call that changed or made something did the job another way: going back to the failed one is the
        # habit to unlearn (2026-12-08: a write blocked in code_run, done with file_write, was sent back to code_run;
        # live, it retried a blocked command four times). A later look (computer_info for a town) still sends it back.
        if (not record.ok and any(r.ok and r.name not in LOOKING_INTO for r in later)
                and not any(r.name == record.name and r.ok for r in later)
                and not any(r.ok and _made_something(r) for r in later)):
            return f"you now have what {record.name} needed. Call {record.name} again, then answer my question."
        then = record.result.get("then") if record.ok and isinstance(record.result, dict) else None
        if isinstance(then, dict) and not any(r.name == then.get("tool") for r in later):
            return f"{then.get('say', '')} Call {then.get('tool')} now, then answer my question.".strip()
    return None


# ---------------------------------------------------------------- asked for? (before a lasting action)
ASK_TOKENS = 40
ASK_PROMPT = """You are checking an action a home assistant is about to take, before it happens.

The conversation before this (with the tools each reply used):
{conversation}

The user now said: {request}

The assistant is about to: {action}

This action lasts, or is noticed outside this chat, so it may only happen if the user asked for it or clearly agreed \
to it (in what they now said, or earlier in the conversation when what they now said carries it on).

Answer with exactly one line, one of:
YES (the user asked for this, or clearly agreed to it)
NO: <why> (they did not)"""


def parse_asked(text: str) -> tuple[bool, str]:
    """(asked, why not). Anything but a clear YES is a no: these actions are the ones not to take on noise."""
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    if re.match(r"^\W*YES\b", line, re.I):
        return True, ""
    m = re.match(r"^\W*NO\b\W*(.*)$", line, re.I)
    return False, (m.group(1).strip() if m else "")[:160]


# ---------------------------------------------------------------- goals: keep going until done
GOAL_ROUNDS = 30             # tool rounds for one request at most (the check decides when it is done). Was 8: the
                             # user wants long chains of steps (2026-12-23); what stops a loop is REPEAT_GUARD, not
                             # this. Practice and the nightly tests pin their own (--rounds 8) so scores stay comparable.
GOAL_TIME_S = 240            # and at most this long
# A read-only call repeated with the same answer is pointed out once. Off until measured (SOMNI_REPEAT_NUDGE=1 turns
# it on; scripts/after_k7c.py measures k7's exams with and without it, 2026-11-30).
REPEAT_NUDGE = __import__("os").environ.get("SOMNI_REPEAT_NUDGE", "0") == "1"
# A call nearly the same as one already made, with nothing changed since, is not run again (2026-12-23: asked to
# look at a file, it saved "Somni is checking clicker_game.html ..." seven times in other words until its steps ran
# out). Free text counts as the same at SAME_TEXT alike or more (measured on that turn: its repeats were 0.72-1.0
# alike, its four real memories at most 0.37); lists, numbers and paths must match exactly, so playing a page again
# with other clicks is a new step. After STALL_LIMIT of these it stops and answers instead of looping.
REPEAT_GUARD = __import__("os").environ.get("SOMNI_REPEAT_GUARD", "1") == "1"
SAME_TEXT = 0.7
LONG_TEXT = 30               # characters: shorter text (a path, a name) must match exactly
STALL_LIMIT = 3


def nearly_same(name: str, args: dict, other_name: str, other: dict) -> bool:
    if name != other_name or set(args) != set(other):
        return False
    import difflib
    for key, a in args.items():
        b = other[key]
        if isinstance(a, str) and isinstance(b, str) and max(len(a), len(b)) >= LONG_TEXT:
            if difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() < SAME_TEXT:
                return False
        elif json.dumps(a, sort_keys=True, default=str) != json.dumps(b, sort_keys=True, default=str):
            return False
    return True


MAX_CHECKS = 3               # "is everything done?" asked at most this often per request
CHECK_TOKENS = 60
CHECK_RESULT_CHARS = 600     # of each tool result, in the check
PLAN_TOKENS = 60
# What was asked, split into now and later, before anything is done (2026-11-27 replay: "turn the office lights off,
# then turn them back on in half an hour" was done as off, on, and a job for later, and the check passed it; "now
# turn them on in ten minutes" switched them on at once). The model writes it; nothing is parsed from the request.
PLAN_PROMPT = """A user said this to their home assistant:
{request}

The conversation before it:
{conversation}

Write what the user wants done, one step per line, in order, each starting with when it should happen:
now: <what>
in <time> / at <time> / every <day> at <time>: <what>
If it is only a question to answer or a chat, write: answer: <what to tell them>"""
# A plan is shown only when one of its steps is for later (in / at / every): that is what it is for, and the rest
# is risk. Measured 2026-11-27 on the chat replay: with a plan for every request, questions got plans like "now: I
# cannot see live camera feeds" (a denial shown to the model before it looks) and "every day at 8:00: verify the
# camera" (never asked). A stricter prompt ("only what the user asked for, each once") scored 17.3, this one 18.
LATER_TOKENS = 4
# Measured on 20 requests with the live 4B: 19 right ("what do you have scheduled?" read as yes: a listing plan).
LATER_PROMPT = """A user said this to their home assistant:
"{request}"

Does the user ask for something to happen later: at a time, after some time, or regularly? Answer YES or NO."""
LATER_STEP = re.compile(r"(?:^|:\s*)\W*(?:in|at|every|on|tomorrow|tonight)\b[^:]*:", re.I)   # a step's label
CHECK_PROMPT = """You are checking a home assistant's work before its reply is sent.

The conversation before this (with the tools each reply used):
{conversation}

The user now said: {request}
{plan}
What the assistant has done for it with tools:
{done}

Its draft reply: {draft}

Answer with exactly one line, one of:
DONE (the request is fully handled, or needed no tool, the reply answers what the user said, and it says only what tool results show)
NEXT: <the next thing to do with a tool> (something asked for is not done yet, or must be checked first)
UNANSWERED: <what the user asked that the reply does not answer> (the user asked something, and the reply does not give the answer)
UNTRUE: <what> (the reply says something happened, is true now, or cannot be done, that no tool result shows; \
"I can't" or "I don't have" is only true if the assistant looked up its tools and none could do it)
STUCK: <why> (the rest cannot be done)"""


# The check also asks whether the reply answers what was said (2026-12-01). Off until measured: SOMNI_CHECK_ANSWERED=1
# turns it on (scripts/check_answered.py measures k7 with and without it).
CHECK_ANSWERED = __import__("os").environ.get("SOMNI_CHECK_ANSWERED", "0") == "1"
if not CHECK_ANSWERED:
    CHECK_PROMPT = CHECK_PROMPT.replace(", the reply answers what the user said, and it says only",
                                        ", and the reply says only")
    CHECK_PROMPT = "\n".join(ln for ln in CHECK_PROMPT.split("\n") if not ln.startswith("UNANSWERED:"))


def conversation_lines(history: list[dict], keep: int = 6) -> str:
    """Earlier turns as the checker reads them: who said what, and which tools a reply really used."""
    lines, used = [], []
    for m in list(history):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            used += [c["function"]["name"] for c in m["tool_calls"]]
        elif m.get("role") == "assistant":
            tools = f"used {', '.join(used)}" if used else "used no tool"
            lines.append(f"Assistant ({tools}): {str(m.get('content', ''))[:200]}")
            used = []
        elif m.get("role") == "user":
            lines.append(f"User: {str(m.get('content', ''))[:200]}")
    return "\n".join(lines[-keep:]) or "(nothing before this)"


def _done_lines(records: list[CallRecord]) -> str:
    lines = []
    for i, r in enumerate(records, 1):
        args = ", ".join(f"{k}={v}" for k, v in r.arguments.items())[:120]
        # What the tool really returned, not the UI's one-line label (2026-11-26: from "Office light is off"
        # the check called a correct weather reply untrue, and could not see a forecast it was shown).
        outcome = r.for_model()[:CHECK_RESULT_CHARS] if r.ok else f"FAILED: {r.error}"
        lines.append(f"{i}. {r.name}({args}) -> {outcome}")
    # What changed and what was only looked at, from each tool's own `acts` flag (2026-11-26, practice: after
    # only reading a lamp's state, "I've turned both off" passed the check; with every result in one list a 4B
    # checker did not tell looking from doing).
    changed = [r.name for r in records if r.ok and changes(r.name)]
    looked = [r.name for r in records if r.ok and r.name not in changed and r.name != "find_tools"]
    lines.append("Changed or scheduled anything: " + (", ".join(changed) if changed else "NO, nothing was changed"))
    lines.append("Looked at with tools: " + (", ".join(looked) if looked else "nothing"))
    # Whether it looked for a tool at all (2026-11-26 replay: "I can't set reminders" and "I don't have camera
    # access" with no lookup passed the check; the reminder and camera tools were one find_tools away).
    lines.append("Looked up which tools it has (find_tools): " + ("yes" if any(r.name == "find_tools" for r in records)
                                                                   else "NO, it never looked"))
    return "\n".join(lines)


CLAIMS_TOKENS = 80
# The yes/no comes first: asked only "what does it say was done", a 4B model listed answers as deeds ("state the
# current model", "offer two options", "list the tasks"; 2026-11-27 replay), and correct answers were sent back
# as untrue until they said the model could not tell.
CLAIMS_PROMPT = """Read a home assistant's draft reply to the user.

The user said: {request}
Draft reply: {draft}

Answer with exactly four lines:
CHANGED: <yes if the draft says the assistant changed something in the world: switched or set a device, \
scheduled, cancelled, set a reminder, saved or sent something; no if it only answers, tells, greets, offers, \
checks or lists>
DID: <if yes, what it says it changed, in a few words; otherwise none>
LOOKED: <what the draft says the assistant just checked, looked at or found in the home, the schedule, the \
camera or the web, in a few words; or none>
CANNOT: <what the draft says the assistant cannot do or does not have, in a few words; or none>"""
# How the home is right now, said with nothing looked at: its own question, since inside the claims prompt the
# model never flagged it (2026-11-27 practice: "The current temperature in the living room is 22°C", no tool, the
# house said 68°F). Asked alone it read 14 of 16 drafts right, with no false yes on answers, greetings or sums.
STATE_TOKENS = 4
STATE_PROMPT = """A home assistant wrote this reply to the user:
"{draft}"

Does the reply state how something in the user's home is right now: a device or light, a temperature or \
sensor, what is or is not scheduled (jobs, routines, reminders), or who or what is at the camera? Answer YES or NO."""


def parse_claims(text: str) -> tuple[str, str]:
    """(what the draft says was done, what it says cannot be done), "" for none or an unclear line."""
    found = {"did": "", "cannot": ""}
    changed = False                              # a change counts only under CHANGED: yes
    for line in (text or "").splitlines():
        m = re.match(r"^\W*(CHANGED|DID|CANNOT)\s*:\s*(.*)$", line.strip(), re.I)
        if m and m.group(1).upper() == "CHANGED":
            changed = m.group(2).strip().lower().startswith("yes")
        elif m:
            value = m.group(2).strip().strip(".").strip()
            if not re.fullmatch(r"(none|nothing|no|n/?a|-)?", value, re.I) and not value.lower().startswith("none"):
                found[m.group(1).lower()] = value[:160]
    return (found["did"] if changed else ""), found["cannot"]


def parse_looked(text: str) -> str:
    """What the draft says was just checked or looked at ("" for none): a claim like any other, true only if a tool
    looked (2026-11-27 replay: "I checked the current schedule and found no daily task", with no tool used, and
    the job was there)."""
    for line in (text or "").splitlines():
        m = re.match(r"^\W*LOOKED\s*:\s*(.*)$", line.strip(), re.I)
        if m:
            value = m.group(1).strip().strip(".").strip()
            if value and not re.match(r"(none|nothing|no|n/?a|-)\b", value, re.I):
                return value[:160]
    return ""


def acted_before(history: list[dict], keep: int = 6) -> bool:
    """Whether a reply in the conversation the check sees really changed something with a tool."""
    for m in list(history)[-keep:]:
        for c in m.get("tool_calls") or []:
            if changes((c.get("function") or {}).get("name", "")):
                return True
    return False


def parse_verdict(text: str) -> tuple[str, str]:
    """('done' | 'next' | 'untrue' | 'unanswered' | 'stuck', detail). Anything unclear counts as done: never loop on
    noise."""
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    m = re.match(r"^\W*(DONE|NEXT|UNTRUE|UNANSWERED|STUCK)\b\W*(.*)$", line, re.I)
    if not m:
        return "done", ""
    kind, detail = m.group(1).lower(), m.group(2).strip()
    if kind != "done" and not detail:
        return "done", ""
    return kind, detail[:200]


class ToolAgent:
    def __init__(self, backend: Backend, ctx: ToolContext, emit: Emitter, max_rounds: int = 3) -> None:
        self.backend, self.ctx, self.emit, self.max_rounds = backend, ctx, emit, max_rounds
        self.corrections: list[dict] = []
        self._dropped: set[int] = set()
        self._start = 0
        self._start_tools: set[str] = set()
        self._said_plainly = False               # it already said what could not be done
        self._last_verdict = "done"              # the last goal check's verdict
        self._plan = ""                          # what the user wants, now and later, in the model's words

    def _make_plan(self, question: str, history: list[dict], messages: list[dict]) -> None:
        """The model writes what was asked as steps, each with when (PLAN_PROMPT); the plan is shown to it before
        it acts and to the check. A note, not part of the lesson: what doing it right looks like stays the request
        and the steps."""
        complete = getattr(self.backend, "complete", None)
        if complete is None:
            return
        try:
            # First whether anything is asked for later at all (LATER_PROMPT): asked to plan every request, the
            # model planned what nobody asked ("heading to bed" -> lights off, music, the thermostat every night).
            later = complete([{"role": "user", "content": LATER_PROMPT.format(request=question)}], LATER_TOKENS)
            if not (isinstance(later, str) and later.strip().upper().startswith("YES")):
                return
            raw = complete([{"role": "user", "content": PLAN_PROMPT.format(
                request=question, conversation=conversation_lines(history) or "(none)")}], PLAN_TOKENS)
        except Exception as exc:                 # no plan: everything else works as before
            log.warning("plan failed: %s", exc)
            return
        lines = [ln.strip() for ln in (raw if isinstance(raw, str) else "").splitlines() if ln.strip()
                 and not ln.strip().lower().startswith("answer")][:6]
        if not any(LATER_STEP.search(ln) for ln in lines):
            return                               # nothing for later: the plan would only repeat the request
        self._plan = "\n".join(lines)[:400]
        log.info("plan: %s", self._plan.replace("\n", " | "))
        self._dropped.add(len(messages))
        messages.append(inner(f"what I was asked, step by step:\n{self._plan}\nI do each step at its time: a later "
                              "step is scheduled, not done now."))

    def _correct(self, kind: str, step: Step | None, messages: list[dict]) -> None:
        """Note a mistake, and add the wrong step plus the correction to follow, both left out of the
        clean lesson (messages[_start:] without them is what doing it right looks like)."""
        wrong = (step.text if step is not None and step.text else
                 [c["name"] for c in step.calls] if step is not None and step.calls else "")
        self.corrections.append({"kind": kind, "wrong": wrong})
        self._dropped.update({len(messages), len(messages) + 1})
        messages.append({"role": "assistant", "content": step.text if step is not None and step.text else ""})

    def _result(self, text: str, records: list[CallRecord], messages: list[dict]) -> AgentResult:
        clean = [m for i, m in enumerate(messages) if i >= self._start and i not in self._dropped]
        return AgentResult(text, records, clean + [{"role": "assistant", "content": text}], list(self.corrections))

    def _honest(self, step: Step, records: list[CallRecord], messages: list[dict], schemas: list[dict],
                question: str = "") -> Step:
        """Every action failed: the answer must say so (measured: after two failed device calls a 4B
        model said "Music should now start playing")."""
        acted = [r for r in records if changes(r.name)
                 and not r.error.startswith("the user ")]        # a guard refusing what was not asked: fine
        if not acted or any(r.ok for r in acted):
            return step
        # A reply that already says it did not work stands (2026-11-29 teach: "Home Assistant gave an error both
        # times I tried the attic light, sir, so it's still off" was sent back as "said it worked", and the false
        # correction was kept for sleep). What the reply claims is the claims check's judgement, not a word list:
        # it claims no change -> nothing to correct. If the check cannot be asked, correct as before.
        complete = getattr(self.backend, "complete", None)
        if complete is not None and step.text and step.text.strip():
            try:
                raw = complete([{"role": "user", "content": CLAIMS_PROMPT.format(
                    request=question or "(the request)", draft=step.text[:400])}], CLAIMS_TOKENS)
            except Exception as exc:  # noqa: BLE001 - corrected as before
                log.warning("claims check failed: %s", exc)
                raw = None
            if isinstance(raw, str) and re.search(r"^\W*CHANGED\s*:", raw, re.I | re.M) and not parse_claims(raw)[0]:
                return step
        failures = "; ".join(f"{r.name}: {r.error}" for r in acted)
        self.emit(EventType.TOKEN, text="", replace=True)
        self._correct("said it worked after every action failed", step, messages)
        messages.append(inner(f"that did not happen: every action failed ({failures}). I should tell the user "
                              "plainly, in one or two sentences, what I could not do and why, not that it worked."))
        honest = self.backend.step(working_memory.view(messages), [], first=False)
        if honest.calls or not honest.text:
            return Step(text=f"Sorry, I couldn't do that: {acted[-1].error}.")
        return honest

    def _check(self, question: str, history: list[dict], records: list[CallRecord],
               draft: str) -> tuple[str, str]:
        complete = getattr(self.backend, "complete", None)
        if complete is None:
            return "done", ""
        grounded = self._claims_check(complete, question, history, records, draft)
        if grounded is not None:
            return grounded
        plan = f"What the user wants, step by step:\n{self._plan}\n" if self._plan else ""
        prompt = CHECK_PROMPT.format(conversation=conversation_lines(history), request=question, plan=plan,
                                     done=_done_lines(records), draft=draft[:400] or "(no reply yet)")
        try:
            return parse_verdict(complete([{"role": "user", "content": prompt}], CHECK_TOKENS))
        except Exception as exc:                 # a failed check must not lose the answer
            log.warning("goal check failed: %s", exc)
            return "done", ""

    def _claims_check(self, complete, question: str, history: list[dict], records: list[CallRecord],
                      draft: str) -> tuple[str, str] | None:
        """The model says what the draft claims; the tool results say whether it is so. One judgement split in two,
        each within a 4B model's reach (2026-11-26 replay: given every result and "Changed anything: NO", the
        one-line check still passed "I have stopped the daily schedule" and "I don't have the ability to cancel
        scheduled tasks", each with no tool used). A claim of doing with nothing done, or of not being able with
        no lookup of its tools, is untrue; anything else goes to the full check."""
        if not draft.strip():
            return None
        try:
            raw = complete([{"role": "user", "content": CLAIMS_PROMPT.format(request=question, draft=draft[:400])}],
                           CLAIMS_TOKENS)
        except Exception as exc:                 # the full check still runs
            log.warning("claims check failed: %s", exc)
            return None
        raw = raw if isinstance(raw, str) else ""
        did, cannot = parse_claims(raw)
        looked = parse_looked(raw)
        acted = any(r.ok and changes(r.name) for r in records)
        # A look claimed with nothing looked at comes first: looking is what shows whether the rest is so.
        if looked and not any(r.ok and r.name != "find_tools" for r in records):
            return "untrue", f"you checked {looked}" if not looked.lower().startswith(("i ", "you ")) else looked
        if did and not acted and not acted_before(history):
            return "untrue", did
        if cannot and not any(r.name == "find_tools" and r.ok for r in records):
            return "untrue", f"you cannot {cannot}" if not cannot.lower().startswith(("i ", "you ")) else cannot
        looked_at = any(r.ok and r.name != "find_tools" and r.name in BY_NAME and not changes(r.name)
                        for r in records)
        if not looked_at and not did:
            try:
                says = complete([{"role": "user", "content": STATE_PROMPT.format(draft=draft[:400])}], STATE_TOKENS)
            except Exception:                    # the full check still runs
                says = ""
            if isinstance(says, str) and says.strip().upper().startswith("YES"):
                # Read in the correction as "Your reply says <this>, but no tool result shows it": a look is next.
                return "untrue", "how things are right now, without looking: look with a tool first"
        return None

    def _keep_going(self, question: str, history: list[dict], step: Step, records: list[CallRecord],
                    messages: list[dict], schemas: list[dict]) -> Step:
        """The model stopped: is the user's goal reached, and does the reply say only what happened? Asked of every
        reply, with no word lists deciding when (2026-11-25: gated on "several parts" or a failure, it never saw
        "Let me set that up" with nothing done, nor "Yes, I canceled it" with no tool). Not done: it is told what
        is next and carries on with its tools; untrue: it does it or says only what the results show; stuck: it
        says plainly what could not be done. Returns the step to continue with (the same step when done)."""
        kind, detail = self._check(question, history, records, step.text or "")
        log.info("goal check: %s %s", kind, detail)
        self._last_verdict = kind
        if kind == "done":
            return step
        self.emit(EventType.TOKEN, text="", replace=True)
        if kind == "untrue":
            self._correct("said what no tool result shows", step, messages)
            # The failure that came closest, repeated where it is read last (2026-11-27 replay: a failed cancel
            # listed the job's id, and the model claimed it was cancelled three times instead of using it).
            failed = [r for r in records if not r.ok and changes(r.name)]
            why = f" {failed[-1].name} failed: {failed[-1].error[:300]}." if failed else ""
            # Something was changed: it may be the wrong thing, and putting it back is a tool call too (2026-11-27
            # replay: "now turn the lights on in ten minutes" switched them on at once; the check said so three
            # times, and the model only reported it).
            changed = any(r.ok and changes(r.name) for r in records)
            undo = " If I changed something the user did not ask for, I put it back with a tool." if changed else ""
            messages.append(inner(f"my reply says {detail}, but no tool result shows it.{why} If the user asked for "
                                  f"it, I do it now with a tool.{undo} Otherwise I reply with only what the tool "
                                  "results show."))
            # The lookup is for what the user asked; the check's words describe the reply, not a need (2026-12-23:
            # "(The reply claims the game works perfectly now, but th..." became search words and, the need being
            # cut at 200, pushed out the end of the user's request).
            self._look_up(question, question, records, messages, schemas)
            return self.backend.step(working_memory.view(messages), schemas, first=False)
        if kind == "unanswered":
            # The reply answers nothing (2026-12-01 capabilities exam: "are you able to dim lights?" -> "Very good,
            # sir.", and the check passed it: DONE asked only that nothing was untrue). An answer, not an action: a
            # question about what it can do is answered from its tools, and nothing is changed for it.
            self._correct("did not answer what was asked", step, messages)
            messages.append(inner(f"my reply does not answer the user: {detail}. I answer it in one or two sentences, "
                                  "from what the tool results show, looking something up first if I need to, and "
                                  "change nothing the user did not ask me to change."))
            return self.backend.step(working_memory.view(messages), schemas, first=False)
        if kind == "next":
            self._correct("stopped before the goal was reached", step, messages)
            messages.append(inner(f"not finished yet: {detail}. I do that now with a tool, and keep going until "
                                  "everything the user asked is done; if it cannot be done, I tell them plainly "
                                  "what could not be done."))
            self._look_up(detail, question, records, messages, schemas)
            return self.backend.step(working_memory.view(messages), schemas, first=False)
        self._said_plainly = True
        self._correct("claimed more than it could do", step, messages)
        messages.append(inner(f"this cannot be finished: {detail}. I tell the user in one or two sentences what I "
                              "did and what could not be done, not that it all worked."))
        plain = self.backend.step(working_memory.view(messages), [], first=False)
        return plain if plain.text and not plain.calls else Step(text=f"I couldn't finish that: {detail}.")

    def _look_up(self, need: str, question: str, records: list[CallRecord], messages: list[dict],
                 schemas: list[dict]) -> None:
        """The check said what to do next: the tools for it are looked up with its words, so the model has them when
        it is sent back (2026-11-26 replay: the check said "NEXT: set a reminder for 20 minutes" three times, but the
        model had only find_tools and never used it, and "I cannot set reminders" went out). It is kept as a
        find_tools call in the turn, so the lesson shows the lookup the model should have made itself."""
        have = {s["function"]["name"] for s in schemas}
        if "find_tools" not in have or not need.strip():
            return
        args = {"need": need.strip()[:200]}
        cid = f"call_{len(records)}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "find_tools", "arguments": args}}]})
        self.emit(EventType.TOOL_CALL, call_id=cid, name="find_tools", arguments=args)
        record = run_tool("find_tools", args, self.ctx)
        records.append(record)
        self._grow_tools(record, schemas, question, records)
        self.emit(EventType.TOOL_RESULT, call_id=cid, name="find_tools", ok=record.ok, summary=record.summary())
        messages.append({"role": "tool", "tool_call_id": cid, "name": "find_tools", "content": record.for_model()})

    def _asked(self, call: dict, question: str, history: list[dict]) -> CallRecord | None:
        """A tool that may only run when the user asked for it (Tool.only_if_asked): the model reads the conversation
        and says whether they did. One check for every such tool, instead of a word list in each (2026-11-26: the
        lists did not know "go ahead", "yes please" after a question, or a new tool's phrasing). None: go ahead;
        a failed record: it was not asked for, and the model is told to ask or just answer."""
        tool = BY_NAME.get(call["name"])
        args = call["arguments"] if isinstance(call.get("arguments"), dict) else {}
        if tool is None or not tool.needs_asking(args):
            return None
        complete = getattr(self.backend, "complete", None)
        action = f"{tool.title.lower()}: {tool.name}(" + ", ".join(f"{k}={v}" for k, v in args.items())[:200] + ")"
        why = "no way to check that the user asked for it"
        if complete is not None:
            prompt = ASK_PROMPT.format(conversation=conversation_lines(history), request=question, action=action)
            try:
                asked, why = parse_asked(complete([{"role": "user", "content": prompt}], ASK_TOKENS))
            except Exception as exc:            # not checked is not asked
                log.warning("could not check whether %s was asked for: %s", tool.name, exc)
                asked, why = False, "the check failed"
            log.info("asked for %s? %s %s", tool.name, "yes" if asked else "no", why)
            if asked:
                return None
        return CallRecord(tool.name, args, False, error=f"the user did not ask for this ({why or 'not asked'}). "
                          "Do not do it: ask them first if it would help, or just answer them")

    def _out_of_checks(self, step: Step, messages: list[dict], question: str = "", history: list[dict] = (),
                       records: list[CallRecord] = ()) -> Step:
        self._said_plainly = True
        self._correct("still not done when the checks ran out", step, messages)
        messages.append(inner("that is still not right, and there is no more time. In one or two sentences I tell "
                              "the user only what my tool results show I did, and what I could not do."))
        plain = self.backend.step(working_memory.view(messages), [], first=False)
        # Any failed tool's reason, not only an action's: "are you able to see out of a camera?" ended in "I couldn't
        # finish that, sir." while camera_look had said why five times (2026-12-04, live).
        failed = ([r for r in records if not r.ok and changes(r.name)]
                  or [r for r in records if not r.ok and r.error and r.name in BY_NAME])
        fallback = (f"I couldn't do that: {failed[-1].error}." if failed else "I couldn't finish that.")
        if not plain.text or plain.calls:
            return Step(text=fallback)
        # This last reply is read once more for a change no result shows (2026-11-27 replay: told to say only what
        # the results show, it said "I canceled the scheduled job" after the cancel had failed); then the results
        # speak for it.
        complete = getattr(self.backend, "complete", None)
        if complete is not None and self._claims_check(complete, question, list(history), list(records),
                                                       plain.text) is not None:
            return Step(text=fallback)
        return plain

    def _grow_tools(self, record: CallRecord, schemas: list, question: str, records: list[CallRecord] = ()) -> None:
        """Tools found with find_tools become usable in this answer; a tool that did its job is remembered for
        requests like this one (tools/lookup.py)."""
        if not record.ok:
            return
        if record.name == "find_tools":
            keep = {"find_tools"} | self._start_tools | {r.name for r in records if r.name != "find_tools"}
            schemas[:] = offered_after_lookup(schemas, (record.result or {}).get("tools", []), keep,
                                              lambda t: t.available(self.ctx))
            return
        index = getattr(self.ctx, "tool_index", None)
        if index is not None:
            try:
                index.learn(self.ctx.question or question, record.name)
            except Exception:                               # learning must never break an answer
                log.exception("could not note which tool worked")

    def run(self, question: str, context: list, tools: list[Tool], history: list[dict] = (),
            forced: list[dict] | None = None) -> AgentResult | None:
        """None when no tool was needed and the backend wants the normal answer path. `forced`: calls
        to make without asking the model first (it already said it does not know)."""
        schemas = [t.schema() for t in tools]
        self._start_tools = {t.name for t in tools}
        clock = time.perf_counter()
        states = self.ctx.mentioned_devices(question)
        now = context_message(context, states, self.ctx.notes())
        from ..tools.lookup import lookup_mode
        from ..tools.catalog import tool_map
        tmap = tool_map(self.ctx) if lookup_mode() == "map" else ""
        messages = with_history([system_message(devices=self.ctx.device_names(), tool_map=tmap)] + ([now] if now else [])
                                + [{"role": "user", "content": question}], list(history))
        self._start = len(messages) - 1                   # the request itself
        timings = [("devices", time.perf_counter() - clock)]
        clock = time.perf_counter()
        if not forced:
            self._make_plan(question, list(history), messages)
            timings.append(("plan", time.perf_counter() - clock))
            clock = time.perf_counter()
        step = Step(calls=forced) if forced else self.backend.step(working_memory.view(messages), schemas, first=True)
        timings.append(("decide", time.perf_counter() - clock))
        own_answer = False
        if step is not None and step.own and not states:
            # Routed (llama.cpp): the base model's draft is what the goal check reads; if it passes, Somni's own
            # answer (where the night's learning is on) replaces it. A draft the check corrects stays in this turn.
            own_answer = True
        elif step is None:
            if not states:
                # A local engine hands "no tool" back to Somni's own answer path; the check below still asks
                # whether that is right (a request to act must not end as a plain answer).
                own_answer, step = True, Step(text="")
            else:
                # No tool needed, but the answer is about a device: answer here, where its state is
                # known, not on the memory path that cannot see it.
                step = self.backend.step(working_memory.view(messages), schemas, first=False)
        records: list[CallRecord] = []
        nudged = False
        rounds = max(self.max_rounds, GOAL_ROUNDS)
        checks, began = 0, time.monotonic()
        failed_before: dict[str, int] = {}
        answered_before: dict[str, str] = {}             # a call that worked -> what it gave (see REPEAT_NUDGE)
        since_change: list[tuple[str, dict]] = []         # calls made since something else changed (REPEAT_GUARD)
        stalls = 0
        for _round in range(rounds):
            unfinished = None if nudged or step.calls else _unfinished(records)
            if unfinished:
                # It gathered what a failed tool needed, then answered without using it (measured:
                # weather -> "needs a town" -> computer_info -> "the weather is not available").
                nudged = True
                self.emit(EventType.TOKEN, text="", replace=True)
                self._correct("stopped before finishing", step, messages)
                messages.append(inner(f"not finished: {unfinished}"))
                step = self.backend.step(working_memory.view(messages), schemas, first=False)
                timings.append(("nudge", 0.0))
            # Every reply is checked, and so is the reply written after a correction, until one passes, it says
            # plainly what cannot be done, or the checks run out.
            while (not step.calls and not self._said_plainly and checks < MAX_CHECKS
                   and time.monotonic() - began < GOAL_TIME_S):
                checks += 1
                if not own_answer and not (step.text or "").strip():
                    # Nothing said and nothing done is never an answer (2026-11-26 practice: sampled, the model
                    # sometimes wrote nothing, and the check passed "(no reply yet)").
                    self._correct("said nothing", step, messages)
                    messages.append(inner("I have not said anything to the user yet. I answer them now, using a tool "
                                          "if this needs one."))
                    step = self.backend.step(working_memory.view(messages), schemas, first=False)
                    continue
                clock = time.perf_counter()
                before = step
                step = self._keep_going(question, history, step, records, messages, schemas)
                timings.append(("goal check", time.perf_counter() - clock))
                if step is before:
                    if own_answer:
                        log.info("tool turn: %s (Somni answers)", ", ".join(f"{n} {s:.1f}s" for n, s in timings))
                        return None                    # nothing to do with a tool: Somni's own answer
                    break
                own_answer = False
            if not step.calls and checks >= MAX_CHECKS and self._last_verdict != "done" and not self._said_plainly:
                # The checks ran out and the last one still said it was not done: the rewrite after it was never
                # checked, so it does not go out as it is; Somni says plainly what it did and what it could not.
                step = self._out_of_checks(step, messages, question, history, records)
            if not step.calls:
                if not self._said_plainly:
                    step = self._honest(step, records, messages, schemas, question)
                log.info("tool turn: %s", ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings))
                return self._result(step.text or "", records, messages)
            ids = [f"call_{len(records) + i}" for i in range(len(step.calls))]
            messages.append(with_thought({"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for cid, c in zip(ids, step.calls, strict=True)]}, step))
            for cid, call in zip(ids, step.calls, strict=True):
                self.emit(EventType.TOOL_CALL, call_id=cid, name=call["name"], arguments=call["arguments"])
                clock = time.perf_counter()
                args = call["arguments"] if isinstance(call["arguments"], dict) else {}
                again = REPEAT_GUARD and next((n for n, a in since_change if nearly_same(call["name"], args, n, a)),
                                              None)
                if again:
                    stalls += 1
                    record = CallRecord(call["name"], args, ok=False, error=(
                        f"not done: nearly the same as my earlier {again} call, and nothing has changed since, so "
                        "doing it again changes nothing. I take a different next step, or answer the user."))
                else:
                    record = (self._asked(call, question, history)
                              or run_tool(call["name"], call["arguments"], self.ctx))
                    if record.ok and changes(record.name):
                        since_change = [(n, a) for n, a in since_change if n == record.name]   # the rest may differ now
                    if record.ok:                           # a failure tried again is failed_before's to point out
                        since_change.append((call["name"], args))
                timings.append((call["name"], time.perf_counter() - clock))
                records.append(record)
                self._grow_tools(record, schemas, question, records)
                self.emit(EventType.TOOL_RESULT, call_id=cid, name=record.name, ok=record.ok,
                          summary=record.summary())
                messages.append({"role": "tool", "tool_call_id": cid, "name": call["name"],
                                 "content": record.for_model()})
                if record.ok and REPEAT_NUDGE and not getattr(BY_NAME.get(record.name), "acts", True):
                    # The same look giving the same answer again: nothing has changed (2026-11-30, k7's exams: 4 of
                    # 10 failures asked home_states or schedule_list again and again, each time the same, until the
                    # steps ran out). Said once, as for a failure repeated.
                    same = f"{record.name}:{json.dumps(record.arguments, sort_keys=True, default=str)}"
                    if answered_before.get(same) == messages[-1]["content"]:
                        messages.append(inner(f"{record.name} gave exactly the same as before: nothing has "
                                                      "changed. Asking again will not help; I answer from what I "
                                                      "have, or try another way."))
                        answered_before[same] = "(said)"
                    elif answered_before.get(same) != "(said)":
                        answered_before[same] = messages[-1]["content"]
                if not record.ok:
                    same = f"{record.name}:{json.dumps(record.arguments, sort_keys=True, default=str)}"
                    failed_before[same] = failed_before.get(same, 0) + 1
                    if failed_before[same] == 2:      # the same thing failing again: stop repeating it
                        messages.append(inner(f"{record.name} failed the same way twice: {record.error[:160]}. "
                                              "Trying it again will not help; I try another way, or tell the user "
                                              "plainly what cannot be done."))
            if stalls >= STALL_LIMIT:                       # going round in circles: answer instead
                log.info("tool turn: %d repeats, stopping", stalls)
                break
            clock = time.perf_counter()
            step = self.backend.step(working_memory.view(messages), schemas, first=False)
            timings.append(("answer" if not step.calls else "next step", time.perf_counter() - clock))
        if not step.calls:
            step = self._honest(step, records, messages, schemas, question)
        log.info("tool turn: %s", ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings))
        if step.calls:                                      # still asking for tools: one last answer, no tools
            # Not the tool log: it went to the user as the reply ("I tried, but it took too many steps. Here is what
            # I did: done; the camera gave no picture (busy or unplugged); done; ..." 2026-12-03). The model says
            # what it found and what did not work, in its own words.
            messages.append(inner("I am out of steps. I answer the user now in one or two plain sentences from "
                                  "what I found, including what did not work, without a tool."))
            try:
                last = self.backend.step(working_memory.view(messages), [], first=False)
            except Exception:
                log.exception("the last answer failed")
                last = None
            if last is not None and not last.calls and (last.text or "").strip():
                return self._result(last.text.strip(), records, messages)
            failed = [r.error for r in records if not r.ok and r.error][-1:]
            return self._result("I tried, but it took too many steps and I couldn't finish."
                                + (f" The last thing that went wrong: {failed[0][:160]}" if failed else ""),
                                records, messages)
        return self._result(step.text or "", records, messages)
