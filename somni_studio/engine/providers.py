"""The two ways of answering.

Every question goes: recall (Somni's own, engine/recall.py) → does it need a tool (engine/agent.py)?
  * yes: the tool runs and the model answers from its result;
  * no:  Somni answers the normal way (the in-process model with its experts and memory).

Only the in-process model exposes its insides: with a server the brain tower stays dark, because
an API does not show its layers.

Read-only mode recalls and answers but never logs an episode, so pointing the studio at someone's
Somni run cannot change it. Writable mode (the default for the studio's own home) logs each
conversation as one episode (engine/conversation.py) for the next sleep to learn from, and saves
the obvious memories right away (engine/learning.py).
"""
from __future__ import annotations

import json
import os
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..events import EventType
from ..graph.memory_graph import file_id, memory_id
from ..settings import StudioSettings
from ..somni.home import ExpertSet, HomePaths, base_model, find_experts
from ..somni.runtime import ensure_sleepai
from ..somni.store_reader import somni_today
from ..tools.catalog import ToolContext, available_tools, offered_tools, ready_checker
from . import procedures
from .agent import LocalBackend, ServerBackend, ToolAgent
from .conversation import Conversation, with_history
from .fast_path import try_fast
from .routines import try_routine
from .learning import (
    Fact,
    fallback_call,
    first_sentences,
    home_place,
    slug,
)
from .recall import PROFILE_TAG, classify, open_read_only_store, recording_orchestrator
from .types import ChatOutcome, Emitter, RecallItem

log = logging.getLogger(__name__)


class Stopwatch:
    """Where an answer's time went, logged with every answer (the user, 2026-11-24: "good afternoon" took as long
    as turning the lights on; nothing said why)."""

    def __init__(self) -> None:
        self.t0 = self.last = time.monotonic()
        self.laps: list[tuple[str, float]] = []

    def lap(self, name: str) -> None:
        now = time.monotonic()
        self.laps.append((name, now - self.last))
        self.last = now

    def total(self) -> str:
        return f"{time.monotonic() - self.t0:.1f} s"

    def __str__(self) -> str:
        return ", ".join(f"{n} {s:.1f} s" for n, s in self.laps if s >= 0.05)


def cited_node(used: str) -> str | None:
    """Graph node of what an answer cited: a memory, or a memory file (recall puts files in the
    context as pseudo-memories with ids like "file:111", and models cite those too)."""
    if not used:
        return None
    if used.startswith("file:") and used[5:].isdigit():
        return file_id(int(used[5:]))
    if used.startswith(LIVE_PREFIX):
        return None                                   # a live note, not a node in the graph
    return memory_id(used)


LIVE_PREFIX = "live:"


def systems_sentence(info: dict) -> str:
    """Somni's systems in one sentence (the model rarely thinks to call a tool for "how many memories?")."""
    from ..web_text import model_name
    parts = []
    if info.get("model"):
        parts.append(f"thinks with the {model_name(info['model'])} model")
    if "memories" in info:
        parts.append(f"has {info['memories']} memories and {info.get('learned_experts', 0)} learned experts")
    if "not_yet_learned_in_sleep" in info:
        parts.append(f"has {info['not_yet_learned_in_sleep']} conversations waiting to be learned in sleep")
    for key in ("voice", "listening", "sleep", "graphics_card"):
        if info.get(key):
            parts.append(f"{key.replace('_', ' ')}: {info[key]}")
    return "Right now Somni " + "; ".join(parts) + "."


def stored(memory_id: str) -> bool:
    return bool(memory_id) and not str(memory_id).startswith(LIVE_PREFIX)


ECHO_OVERLAP = 0.8                # a reply sharing this much of something Somni said lately is a copy of it
ECHO_MIN_WORDS = 4                # ... and long enough to be more than a greeting back ("Good afternoon, sir.")
ECHO_LOOKBACK = 8                 # Somni's own recent turns compared (2026-11-24: an older remark was copied)
ECHO_PROMPT = ("You are Somni, a home assistant with the manner of a classic AI butler: composed, warm, brief. Reply "
               "to the user's last message in one short, natural sentence. Say only what fits their message now; do "
               "not repeat anything you said earlier.")


@dataclass
class LiveNote:
    """Something true right now, put in front of the model like a memory (but never stored)."""
    key: str
    summary: str
    id: str = ""
    type: str = "fact"
    status: str = "active"
    strength: str = "verified"
    value: str = ""
    tags: list = field(default_factory=list)

    def __post_init__(self):
        self.id = self.id or LIVE_PREFIX + self.key


LEFTOVER_CITATION = re.compile(r"\s*\[memory:[^\]]*\]", re.I)
MEMORY_LINE = re.compile(r"\[(?:active|disputed|superseded), (?:verified|user-confirmed|inferred)\]\s*[\w/.-]+:\s*",
                         re.I)
ACK_TOKENS = 40                   # a short fresh reply (when an answer only repeated an earlier one)
# Where what a tool found out is kept: (key, tags). Not "user/...": those are recalled every time.
TOOL_FINDINGS = {"devices_find": ("home/devices-on-network", ["home"])}


def strip_citations(text: str) -> str:
    """Somni strips a valid [memory: key] citation; a small model sometimes invents one with a key
    that does not exist ("[memory: somni/remembered-fact: ...]"), or reads a memory line back
    ("[active, user-confirmed] user/home: ..."). Never show or speak those."""
    return MEMORY_LINE.sub("", LEFTOVER_CITATION.sub("", text)).strip()


def memory_messages(question: str, context: list | None, history: list[dict]) -> list[dict]:
    """Somni's prompt (its memory preamble in a system message, then the question) with the
    conversation so far in between."""
    from sleepai.models.llm import MEMORY_PREAMBLE
    messages = [{"role": "user", "content": question}]
    if context:
        lines = [f"- [{m.status}, {m.strength}] {m.key}: {m.summary}" for m in context]
        messages.insert(0, {"role": "system", "content": MEMORY_PREAMBLE + "\n" + "\n".join(lines)})
    return with_history(messages, history)


def conversational_hf_student(somni_hf):
    """Somni's HFStudent, hearing the last few turns (set .history before answering). Somni's own
    prompt builder is single-turn on purpose: training and evaluation use it unchanged."""
    class ConversationalHFStudent(somni_hf.HFStudent):
        history: list[dict] = []

        def _prompts(self, items):
            _, tok = somni_hf._load(self.base_model, self.adapter_dir)
            from . import model_profile
            return [model_profile.render(tok, memory_messages(q, context, self.history), think=False)
                    for q, context in items]
    return ConversationalHFStudent


def routed_chat(url: str, messages: list[dict], lora: list[dict], temperature: float = 0.2,
                max_tokens: int = 512) -> str:
    """One chat completion with this request's own adapter strengths (llama-server's per-request `lora`)."""
    import urllib.request
    body = json.dumps({"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                       "lora": lora}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,  # noqa: S310 - our own server
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:   # noqa: S310 - our own server
        return json.loads(r.read())["choices"][0]["message"]["content"]


def conversational_llm_student():
    from sleepai.models.base import ABSTAIN, Answer, normalize
    from sleepai.models.llm import LLMStudent, chat, cited_memory

    class ConversationalLLMStudent(LLMStudent):
        history: list[dict] = []
        lora: list[dict] = []          # adapter strengths for this answer (llama.cpp): the night's experts, on

        def answer(self, question: str, context=None) -> Answer:
            messages = memory_messages(question, context, self.history)
            text = routed_chat(self.url, messages, self.lora) if self.lora else chat(self.url, messages,
                                                                                     model=self.model)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            text, used = cited_memory(text, context)
            value = ABSTAIN if "not sure" in text.lower() else normalize(text)
            caveat = bool(used) and any(m.id == used and m.status == "disputed" for m in context or [])
            return Answer(text, value, 1.0, used_memory=used, caveat=caveat)
    return ConversationalLLMStudent


class ProviderError(RuntimeError):
    """A provider cannot run with the current settings (message is shown to the user)."""


@dataclass
class ToolEnvironment:
    """What tools reach outside the model: connections, and a way to start a sleep."""
    connections: object                               # integrations.service.ConnectionsService
    request_sleep: Callable[[], None] | None = None
    conversation: Conversation = field(default_factory=Conversation)   # outlives model reloads
    devices: object = None                            # devices.hub.DeviceHub
    system_info: Callable | None = None               # () -> dict: Somni's own systems
    say_on: Callable | None = None                    # (device, message): speak it on that speaker
    jobs: object = None                               # jobs.JobBook: what the user asked to be done later
    news_taste: object = None                         # news_taste.NewsTaste: what news they care about
    speaker: Callable | None = None                   # () -> (name, how) when someone else is talking (mind/speakers)
    look: Callable | None = None                      # () -> (ok, words): the camera now (mind/service.camera_look)
    show: Callable | None = None                      # (path) -> opened on the user's screen
    view_picture: Callable | None = None              # (png, question) -> words: its own pages, seen
    teacher: Callable | None = None                   # (need, kind, context) -> dict: teacher/workshop.Workshop.ask
    now: Callable | None = None                       # () -> "Right now: ..." (mind/now.py): what is going on
    machine: object = None                            # tools/diagnose.RealMachine: this PC (Studio only)
    look_at_self: Callable | None = None              # (part, name) -> dict: tools/self_look.look (read-only)
    full_access: Callable | None = None               # () -> bool: the user's danger switch (full_access.py)
    programs: object = None                           # tools/programs.Programs (Studio only)
    take_on: Callable | None = None                   # (what, why) -> goal id: something for its own time
    log_problem: Callable | None = None               # (what, tried) -> logged: a problem for its own time


class _RecallingProvider:
    """Shared plumbing: the memory store, the instrumented orchestrator, tools, the ask flow."""

    name = "base"
    def __init__(self, settings: StudioSettings) -> None:
        self.settings = settings
        self.paths = HomePaths(settings.somni.home_path)
        self.read_only = settings.somni.read_only
        self.store = None
        self.student = None
        self.tool_env: ToolEnvironment | None = None
        self._emit: Emitter | None = None
        self._orchestrator = None
        self._own_conversation = Conversation()

    @property
    def conversation(self) -> Conversation:
        return self.tool_env.conversation if self.tool_env is not None else self._own_conversation

    # subclasses -------------------------------------------------
    def _make_student(self):
        raise NotImplementedError

    def _tool_backend(self):
        raise NotImplementedError

    def _before_answer(self, emit: Emitter) -> None:
        pass

    def _after_answer(self) -> None:
        pass

    # lifecycle --------------------------------------------------
    def load(self) -> None:
        ensure_sleepai(self.settings.somni.framework_path)
        db = self.paths.memory_db
        if self.read_only:
            if not db.is_file():
                raise ProviderError(f"no memory store at {db} (read-only mode never creates one)")
            self.store = open_read_only_store(db)
        else:
            from sleepai.memory.store import MemoryStore
            self.store = MemoryStore(db)
        self.student = self._make_student()
        self._orchestrator = recording_orchestrator(self.store, self.student, self.settings.somni.use_tags,
                                                    self._on_recall)

    def close(self) -> None:
        if self.store is not None:
            self.store.db.close()
        self.store = self.student = self._orchestrator = None

    def _on_recall(self, items: list[RecallItem]) -> None:
        if self._emit is not None:
            self._emit(EventType.RECALL, items=[i.to_wire() for i in items])

    def _today(self) -> int:
        row = self.store.db.execute("SELECT MAX(COALESCE((SELECT MAX(day) FROM episodes), 0), "
                                    "COALESCE((SELECT MAX(created_day) FROM memories), 0))").fetchone()
        return somni_today(int(row[0] or 0))

    # tools ------------------------------------------------------
    def _tool_context(self) -> ToolContext | None:
        if self.tool_env is None or not self.settings.tools.enabled:
            return None
        env = self.tool_env
        writable = not self.read_only
        return ToolContext(
            integration_config=env.connections.config,
            integration_ready=ready_checker(env.connections),
            integration_details=env.connections.details,
            allowed_domains=self.settings.tools.domains,
            remember=self._remember if writable else None,
            remember_how=self._remember_how if writable else None,
            request_sleep=env.request_sleep if writable else None,
            search_memory=self._search_memory,
            learn_place=self._learn_place if writable else None,
            devices=env.devices, say_on=env.say_on, system_info=env.system_info, jobs=env.jobs,
            news_taste=env.news_taste, relocate=getattr(env.connections, "relocate", None),
            tool_index=self._tool_index(), look=getattr(env, "look", None),
            show=getattr(env, "show", None) if writable else None, view_picture=getattr(env, "view_picture", None),
            teacher=getattr(env, "teacher", None) if writable else None,
            workspace=self.paths.home / "workspace" if writable else None,
            tools_dir=self.paths.home / "tools" if writable else None,
            machine=getattr(env, "machine", None) if writable else None,
            look_at_self=getattr(env, "look_at_self", None), take_on=getattr(env, "take_on", None),
            log_problem=getattr(env, "log_problem", None),
            full_access=getattr(env, "full_access", None) if writable else None,
            programs=getattr(env, "programs", None) if writable else None)

    def _tool_index(self):
        """Which tools did the job for which words: <home>/tool_use.json (read-only homes learn nothing)."""
        if getattr(self, "_tools_learned", None) is None:
            from ..tools.lookup import ToolIndex
            self._tools_learned = ToolIndex(None if self.read_only else self.paths.home / "tool_use.json")
        return self._tools_learned

    def _search_memory(self, query: str) -> list[dict]:
        found = self.store.search(query, k=6)
        if found:
            self._on_recall(classify(found, set()))          # light up what the search found
        return [{"key": m.key, "summary": m.summary} for m in found]

    def _remember(self, fact: str, about: str = "", replaces: str = "") -> str | None:
        """The remember tool: a memory now (user-confirmed: the user said it), not an episode that would only become
        one at the next sleep. `about`: the one thing the fact sets ("favourite colour"), which names its memory, so a
        later fact about the same thing replaces it. `replaces`: the key of a memory this corrects; the new fact takes
        its place. Either way a correction never leaves the old, contradicting memory active beside it."""
        text = fact.strip()
        old = self.store.active_by_key(replaces) if replaces else None
        if old is not None:
            return self._save_fact(Fact(replaces, text), place=(old.key, list(old.tags or [])))
        if not about:
            about = " ".join(re.sub(r"^the user'?s?\s+", "", text, flags=re.I).split()[:4])
        return self._save_fact(Fact(about, text))

    def _save_fact(self, fact: Fact, strength: str = "user-confirmed", kind: str = "",
                   place: tuple[str, list[str]] | None = None) -> str | None:
        """Save (or update) a memory. Facts about the user are profile memories, recalled every time;
        a newer statement on the same topic replaces the older one ("call me Bob" after "call me sir")."""
        from sleepai.memory.lint import lint_memory
        from sleepai.memory.store import Memory
        day = self._today()
        if place:                                     # a fixed key: each update replaces the last
            key, tags = place
        elif kind:
            key, tags = f"{kind}/{slug(fact.topic, 48)}", [kind]
        elif fact.about_user:
            # Where the user lives has one key, however it was phrased, so a correction replaces it.
            topic = "home" if home_place([fact.sentence]) else fact.topic
            key, tags = f"user/{slug(topic)}", [PROFILE_TAG]
        else:
            key, tags = f"note/{slug(fact.topic)}", ["note"]
        episode = self.conversation.episode
        sources = ([f"episode:{episode}"] if episode else []) + [strength if not kind or place else "web"]
        memory = Memory(key=key, type="fact", summary=fact.sentence, value=fact.sentence, strength=strength,
                        sources=sources, tags=tags, created_day=day, last_verified_day=day)
        problems = lint_memory(memory)
        if problems:
            log.info("not saving %s: %s", key, "; ".join(problems))
            return None
        existing = self.store.active_by_key(key)
        if existing is None:
            return self.store.insert(memory).id
        if existing.summary == fact.sentence:
            return existing.id
        return self.store.supersede(existing.id, memory).id

    def _live_notes(self) -> list:
        """What is true right now (what it is connected to and can do): in every answer's context."""
        ctx = self._tool_context()
        if ctx is None:
            return []
        # The date and time, always (2026-11-24: "what time is it" was answered "21:38" from a junk memory, the
        # clock tool unused): one short line, so the time needs no tool and no memory can stand in for it.
        notes = [LiveNote("somni/time-right-now", time.strftime("It is now %A %d %B %Y, %H:%M."))]
        try:
            # No list of what Somni can do in every request (removed 2026-11-26, the user: "the most efficient
            # method is for it to decide if it needs a tool and then if it does it searches for the one it needs"):
            # it grows with every tool. "Can you ...?" is a lookup too (find_tools); the summary is on demand in
            # system_status.
            if ctx.system_info is not None:
                notes.append(LiveNote("somni/systems-right-now", systems_sentence(ctx.system_info())))
            speaker = getattr(self.tool_env, "speaker", None) if self.tool_env is not None else None
            if speaker is not None:
                from ..mind.speakers import speaking_note
                note = speaking_note(speaker())
                if note:
                    notes.append(LiveNote("somni/speaking-now", note))
            heard = getattr(self.tool_env, "voice_note", None) if self.tool_env is not None else None
            line = heard() if heard is not None else None
            if line:
                notes.append(LiveNote("somni/voices-now", line))
            now = getattr(self.tool_env, "now", None) if self.tool_env is not None else None
            line = now() if now is not None else ""
            if line:
                # What is going on, from the senses (mind/now.py): answers know it without a tool (2026-11-30: chat
                # had no idea what Somni saw or heard unless the model thought to call camera_look).
                notes.append(LiveNote("somni/right-now", line))
            remark = self._remark_answered()
            if remark:
                notes.append(LiveNote("somni/answering-your-remark",
                                      f"You just said this on your own: \"{remark[:300]}\" The user's message answers "
                                      "it. Reply briefly to what they said; do not repeat your remark."))
        except Exception as exc:                          # a note must never break an answer
            log.warning("could not describe abilities: %s", exc)
        return notes

    def _remark_answered(self) -> str:
        """The text of Somni's own remark the user is answering now, or ""."""
        c = self.conversation
        if getattr(c, "answering_remark", lambda: False)():
            return str(c.turns[-1].get("content", ""))
        return ""

    def _not_an_echo(self, text: str, question: str = "", history: list[dict] | None = None) -> str:
        """A small model answered by repeating something it had said (measured 2026-11-23 13:03; 2026-11-24 the
        user's "Good afternoon." got an EARLIER remark back word for word, cup and smile included). A near copy of
        any recent Somni turn is replaced by a fresh short reply to what the user said."""
        if not text:
            return text
        history = self.conversation.history() if history is None else history
        said = [m.get("content", "") for m in history if m.get("role") == "assistant"][-ECHO_LOOKBACK:]
        remark = self._remark_answered()
        if remark:
            said.append(remark)
        a = set(re.findall(r"[a-z']+", text.lower()))
        if len(a) < ECHO_MIN_WORDS:
            return text
        for earlier in said:
            b = set(re.findall(r"[a-z']+", str(earlier).lower()))
            if b and len(a & b) / len(a | b) >= ECHO_OVERLAP:
                log.info("an answer repeated an earlier turn; replying afresh: %r", text[:80])
                return self._fresh_reply(question, history) or "Of course."
        return text

    def _fresh_reply(self, question: str, history: list[dict]) -> str:
        if not question:
            return ""
        try:
            text = self._tool_backend().complete([{"role": "system", "content": ECHO_PROMPT}, *history[-4:],
                                                  {"role": "user", "content": question}], ACK_TOKENS)
        except Exception as exc:                              # never fail an answer over this
            log.warning("a fresh reply failed: %s", exc)
            return ""
        return strip_citations(text).split("\n")[0].strip()

    def _learn_place(self, name: str) -> None:
        """Where the computer is, kept as an inferred memory, unless the user has said where they live
        (what they said always wins; saying it later replaces this)."""
        if self.store.active_by_key("user/home") is None:
            self._save_fact(Fact("home", f"The user lives in {name}."), strength="inferred")

    def _learn_from_tools(self, calls: list) -> list[tuple[str, str]]:
        """Facts a tool found out ("The user's home network has: ..."): kept as memories."""
        made = []
        for record in calls:
            sentence = record.result.get("learned") if record.ok and isinstance(record.result, dict) else None
            if sentence and not self.read_only:
                # One memory per kind of finding, replaced when it changes: a scan used to make a new
                # "the user's network has ..." memory each time (the order changed), filed as a fact
                # about the user and so put into every prompt.
                place = TOOL_FINDINGS.get(record.name, (f"home/{slug(record.name)}", ["home"]))
                saved = self._save_fact(Fact(record.name, sentence), strength="verified", place=place)
                if saved:
                    made.append((sentence, "learned"))
                    old = self.store.active_by_key(f"user/{slug('home devices')}")
                    if record.name == "devices_find" and old is not None and "network has" in old.summary:
                        self.store.update_fields(old.id, status="superseded", superseded_by=saved)
        return made

    def _learn_from_lookup(self, question: str, calls: list, answer: str) -> list[tuple[str, str]]:
        """After answering: what it looked up on the web for you is kept (as inferred)."""
        looked_up = any(r.ok and r.name in ("web_search", "web_read") for r in calls)
        if self.read_only or not looked_up or not answer or "not sure" in answer.lower():
            return []
        sentence = first_sentences(answer)
        if self._save_fact(Fact(question, sentence), strength="inferred", kind="learned"):
            return [(sentence, "learned")]
        return []

    @staticmethod
    def _announce(made: list[tuple[str, str]], emit: Emitter, start: int = 0) -> list[dict]:
        """Learned memories show like a tool call (chip in the chat, beam in the brain)."""
        chips = []
        for i, (sentence, label) in enumerate(made, start):
            call_id = f"learn_{i}"
            emit(EventType.TOOL_CALL, call_id=call_id, name="memory_remember", arguments={"fact": sentence})
            emit(EventType.TOOL_RESULT, call_id=call_id, name="memory_remember", ok=True,
                 summary=f"{label}: {sentence}")
            chips.append({"name": "memory_remember", "ok": True, "summary": f"{label}: {sentence}"})
        return chips

    def _try_tools(self, question: str, context: list, emit: Emitter, history: list[dict],
                   forced: list[dict] | None = None):
        ctx = self._tool_context()
        if ctx is not None:
            # What the request means, with the conversation, is the model's to read (it sees the history); the
            # request is kept as said (it used to be joined to the last one by a word list, for the word guards).
            ctx.question = question
            ctx.recent = [m for m in history if m.get("role") in ("user", "assistant") and not m.get("tool_calls")]
        tools = offered_tools(available_tools(ctx), question, history, ctx.tool_index) if ctx else []
        if forced and ctx is not None:          # a call made for it ("not sure": look it up) brings its tool
            have = {t.name for t in tools}
            tools += [t for t in available_tools(ctx) if t.name in {c["name"] for c in forced} and t.name not in have]
        names = {t.name for t in tools}
        if not tools or (forced and not all(c["name"] in names for c in forced)):
            return None
        if not forced and (os.environ.get("SOMNI_AGENT") or self.settings.tools.agent) == "planner":
            # Plan first, then do, checked by code (engine/planner.py); off until measured. No plan: the tool loop.
            from .planner import PlanAgent
            planned = PlanAgent(self._tool_backend(), ctx, emit).run(question, context, tools, history)
            if planned is not None:
                return planned
        agent = ToolAgent(self._tool_backend(), ctx, emit, self.settings.tools.max_rounds)
        return agent.run(question, context, tools, history, forced)

    # answering --------------------------------------------------
    def ask(self, question: str, emit: Emitter, history: list[dict] | None = None) -> ChatOutcome:
        """`history`: the conversation this request belongs to, when it is not the current one (a scheduled job
        runs with the turns it was made in)."""
        if self._orchestrator is None:
            raise ProviderError("the model is not loaded")
        self._emit = emit
        self._before_answer(emit)
        acted = list(history) if history is not None else self.conversation.history(actions=True)
        history = [m for m in acted if m.get("role") in ("user", "assistant") and not m.get("tool_calls")]
        clock, path = Stopwatch(), "answer"
        try:
            # Remembering, and remembering how, are the model's own decisions (memory_remember and
            # memory_remember_how), inside the turn and its goal check: no word list decides before it
            # (2026-11-26 review).
            chips: list[dict] = []
            context = self._orchestrator.recall(question)
            context = self._live_notes() + context
            clock.lap("recall")
            result = None
            if self.settings.tools.fast_path:
                result = try_fast(question, context, self._tool_context(), emit)    # Home Assistant alone
                path = "fast path" if result is not None else path
            if result is None:
                result = try_routine(question, context, self._tool_context(), emit)  # a learned habit (W6)
                path = "routine" if result is not None else path
            if result is None:
                result = self._try_tools(question, context, emit, acted)
                path = "tools" if result is not None else path
            clock.lap("tools")
            follows = self._follows()
            if follows and result is None and not self.read_only:
                from . import lessons
                lessons.record_followup(self.paths.home, follows, question, self._today())
            if result is not None:
                outcome, calls = self._tool_outcome(question, context, result), result.calls
                self._keep_lesson(question, history, result, follows)
                self._note_done(question, result.calls)
            else:
                outcome, calls = self._answer(question, context, history, log=False), []
                retry = self._look_it_up(question, context, emit, history, outcome)
                if retry is not None:
                    outcome, calls = self._tool_outcome(question, context, retry), retry.calls
                elif not self.read_only:
                    outcome.episode_id = self._log_turn(question, context, outcome.text)
            clock.lap("answer")
            later = self._learn_from_lookup(question, calls, outcome.text) + self._learn_from_tools(calls)
            chips += self._announce(later, emit, len(chips))
            outcome.tools = list(outcome.tools) + chips
            log.info("answered %r in %s (%s)", question[:40], clock.total(), f"{path}; {clock}")
        finally:
            self._after_answer()
            self._emit = None
        return outcome

    def _note_done(self, question: str, calls: list) -> None:
        """What the last tool turn changed and how, for "remember how you did that"."""
        from ..tools.catalog import BY_NAME
        done = procedures.worked(calls or [], {n for n, t in BY_NAME.items() if t.acts})
        if done:
            self._last_done = (question, done, time.monotonic())

    def _remember_how(self) -> str | None:
        """The memory_remember_how tool: the steps of the last thing that worked, as a how-to memory
        (engine/procedures.py), instead of a sentence about how things ended up. The model decides when the user
        asked for it (it was a word list until 2026-11-26)."""
        last = getattr(self, "_last_done", None)
        if self.read_only or last is None or time.monotonic() - last[2] > procedures.WINDOW_S:
            return None
        from ..somni.howto import HOWTO_TAG
        request, calls, _ = last
        sentence = procedures.procedure(request, calls)
        if self._save_fact(Fact(request, sentence), place=(f"how/{slug(request, 48)}", [HOWTO_TAG, "procedure"])):
            return sentence
        return None

    def _keep_lesson(self, question: str, history: list[dict], result, follows: str = "") -> None:
        """Every tool turn, with whether it really worked, kept for sleep (engine/lessons.py)."""
        if self.read_only:
            return
        from ..tools.catalog import BY_NAME
        from . import lessons
        kept = lessons.record(self.paths.home, question, history, result,
                              {n for n, t in BY_NAME.items() if t.acts}, self._today(), follows=follows)
        if kept is not None:
            self._last_lesson = (kept["id"], time.monotonic())

    def _follows(self) -> str:
        """The id of the last tool turn, if this message came soon after it. Whether it says that turn was wrong is
        the teacher's judgement at sleep (lessons.form), not a word list's (2026-11-26: "still", "again", "no" ...
        missed "that's the wrong lamp, use the other one" and caught "turn it on again tomorrow")."""
        from . import lessons
        last = getattr(self, "_last_lesson", None)
        if last is None or time.monotonic() - last[1] > lessons.FOLLOW_WINDOW_S:
            return ""
        return last[0]

    def _look_it_up(self, question: str, context: list, emit: Emitter, history: list[dict], outcome: ChatOutcome):
        """Somni did not know: answer with the tool that can (the weather, a web search) instead of
        "I'm not sure", the way a person would look it up."""
        call = fallback_call(question) if "not sure" in outcome.text.lower() else None
        if call is None:
            return None
        emit(EventType.TOKEN, text="", replace=True)          # take back the "I'm not sure"
        result = self._try_tools(question, context, emit, history, forced=[call])
        if result is None:                                     # that tool is not connected
            emit(EventType.TOKEN, text=outcome.text, replace=True)
        return result

    def _answer(self, question: str, context: list, history: list[dict], log: bool = True) -> ChatOutcome:
        """Somni's own answer (experts and memory), with the conversation so far."""
        from sleepai.models.base import ABSTAIN
        self.student.history = history
        started = time.monotonic()
        try:
            answer = self.student.answer(question, context)
        finally:
            self.student.history = []
        self._measure_answer(question, context, history, answer.text, time.monotonic() - started)
        answer.text = self._not_an_echo(answer.text, question, history)
        episode = None
        if not self.read_only:
            day = self._today()
            episode = self._log_turn(question, context, answer.text) if log else None
            if stored(answer.used_memory):    # only the memory the answer actually used is strengthened
                self.store.touch([answer.used_memory], day)
            if answer.value == ABSTAIN and not answer.used_memory:
                self.store.add_open_question(question, day=day)
        return ChatOutcome(strip_citations(answer.text), cited_node(answer.used_memory), answer.caveat, episode,
                           list(self._orchestrator.last_recall))

    def _measure_answer(self, question: str, context: list, history: list[dict], text: str, seconds: float) -> None:
        """Where Somni's own answer spends its time: how much it read, how much it wrote (2026-11-24: "good
        evening" took 8.6 s, all of it here)."""
        try:
            from sleepai.models import hf
            _model, tok = hf._load(self.student.base_model, self.student.adapter_dir)
            prompt = self.student._prompts([(question, context)])[0]
            read = len(tok(prompt, add_special_tokens=False).input_ids)
            wrote = len(tok(text, add_special_tokens=False).input_ids)
        except Exception:                       # a test's fake student, or no tokenizer: just the time
            read = wrote = -1
        log.info("own answer: %.1f s, read %d tokens (%d memories, %d turns), wrote %d tokens", seconds, read,
                 len(context), len(history), wrote)

    def _log_turn(self, question: str, context: list, answer: str, did: list[dict] | None = None) -> int:
        turns = [{"role": "user", "content": question}]
        kept = [m.id for m in context if stored(m.id)]
        if kept:
            turns.append({"role": "memory", "content": ", ".join(kept)})
        turn = {"role": "assistant", "content": answer}
        if did is not None:
            turn["did"] = did                 # the tools this reply used, as the model saw them (no raw output)
        turns.append(turn)
        return self.conversation.log(self.store, turns, day=self._today())

    def _tool_outcome(self, question: str, context: list, result) -> ChatOutcome:
        from sleepai.models.llm import cited_memory
        text, used = cited_memory(result.text, context)
        text = self._not_an_echo(strip_citations(text), question)
        episode = None
        if not self.read_only:
            # Logged like any conversation; tool output itself is not stored (it can hold private
            # mail headers and changes by the minute), only what was said.
            did = [{"name": r.name, "arguments": r.arguments, "ok": r.ok, "summary": r.summary()}
                   for r in result.calls]
            episode = self._log_turn(question, context, text, did)
            if stored(used):
                self.store.touch([used], self._today())
        return ChatOutcome(text, cited_node(used), False, episode, list(self._orchestrator.last_recall),
                           tools=[{"name": r.name, "ok": r.ok, "summary": r.summary()} for r in result.calls])

    def describe(self) -> dict:
        return {"provider": self.name, "read_only": self.read_only, "home": str(self.paths.home)}


class SomniLocalProvider(_RecallingProvider):
    """Somni's in-process student (Hugging Face model + stacked experts) with live telemetry."""

    name = "somni"

    def __init__(self, settings: StudioSettings) -> None:
        super().__init__(settings)
        self.model_name = base_model(self.paths)
        self.experts: ExpertSet = find_experts(self.paths, settings.somni.adapter_path)
        self.telemetry = None
        self.dtype = None
        self._model = self._tok = None

    def _make_student(self):
        from sleepai.models import hf as somni_hf

        from .precision import resolve_dtype
        from .telemetry import Telemetry
        student = conversational_hf_student(somni_hf)(self.model_name,
                                                      max_new_tokens=self.settings.provider.max_new_tokens,
                                                      batch_size=1)
        student.adapter_dir = str(self.experts.directory) if self.experts.directory else None
        # HFStudent loads lazily through this module-level cache; loading here (same key) makes
        # the first question fast and gives the telemetry the exact model object wake uses.
        from . import gpu_memory
        self.dtype = resolve_dtype(self.settings.provider.dtype)
        gpu_memory.cap()
        somni_hf.set_load_dtype(self.dtype)          # this process only answers (precision.py says why)
        self._model, self._tok = somni_hf._load(student.base_model, student.adapter_dir)
        # Every generate() on this model reads its prompt in pieces, also the framework's own answer
        # path (HFStudent.answer_many), not only the tool loop (agent.PREFILL_CHUNK explains why).
        from .agent import PREFILL_CHUNK
        self._model.generation_config.prefill_chunk_size = PREFILL_CHUNK
        self.telemetry = Telemetry(self._model, self._tok, modules_per_layer=len(self.experts.targets))
        self.telemetry.attach()
        return student

    def _tool_backend(self):
        return LocalBackend(self._model, self._tok, self.telemetry, self.settings.provider.max_new_tokens)

    def _before_answer(self, emit: Emitter) -> None:
        self.telemetry.begin(emit)

    def _after_answer(self) -> None:
        from . import gpu_memory
        self.telemetry.end()
        gpu_memory.release()

    def close(self) -> None:
        if self.telemetry is not None:
            self.telemetry.detach()
            self.telemetry = None
        self._model = self._tok = None
        super().close()
        try:
            from sleepai.models import hf as somni_hf
            somni_hf.clear_cache()
        except ImportError:
            pass
        # Hand back what PyTorch kept for reuse too: after an unload the server still held 1.6 GB,
        # which a sleep then lacked (it trained with gradient checkpointing, slower).
        from . import gpu_memory
        gpu_memory.release()

    def describe(self) -> dict:
        return {**super().describe(), "model": self.model_name, "experts": len(self.experts.experts),
                "dtype": str(self.dtype).replace("torch.", "") if self.dtype is not None else None,
                "experts_source": self.experts.source,
                "experts_dir": self.experts.directory.name if self.experts.directory else None}


class OpenAICompatProvider(_RecallingProvider):
    """Any OpenAI-compatible server (LM Studio, llama-server) through Somni's LLMStudent."""

    name = "openai"

    def _make_student(self):
        return conversational_llm_student()(self.settings.provider.url, self.settings.provider.model)

    def _tool_backend(self):
        return ServerBackend(self.settings.provider.url, self.settings.provider.model,
                             self.settings.provider.max_new_tokens)

    def ask(self, question: str, emit: Emitter, history: list[dict] | None = None) -> ChatOutcome:
        outcome = super().ask(question, emit, history)
        emit(EventType.TOKEN, text=outcome.text, replace=True)     # servers here are not streamed
        return outcome

    def describe(self) -> dict:
        return {**super().describe(), "model": self.settings.provider.model or "(server default)",
                "url": self.settings.provider.url}


class LlamaProvider(OpenAICompatProvider):
    """Somni's model on llama.cpp, run by the studio: the base model with the active checkpoint's adapters
    (engine/llama.py; docs/architecture-review-2026-11-24.md). One model call answers or calls a tool, the fixed
    start of each prompt is reused between requests, and the card holds 4.3 GB instead of 8."""

    name = "llama"

    def __init__(self, settings: StudioSettings) -> None:
        super().__init__(settings)
        self.model_name = base_model(self.paths)
        self.experts: ExpertSet = find_experts(self.paths, settings.somni.adapter_path)
        self.server = None
        self.adapters_note = ""

    @property
    def url(self) -> str:
        return self.server.url if self.server is not None else self.settings.provider.url

    def load(self) -> None:
        from ..settings import STUDIO_ROOT
        from . import llama
        repo = self.settings.somni.repo_path
        gguf_dir = STUDIO_ROOT / "data" / "models" / "gguf"
        model = llama.base_gguf(Path(self.model_name), gguf_dir, repo)
        try:
            loras = llama.lora_ggufs(self.experts.directory, Path(self.model_name), gguf_dir / "loras", repo)
            self.adapters_note = f"{len(loras)} adapter(s)" if loras else "no adapters yet"
        except llama.RoutedExperts as exc:
            # What it learned stays in memory (recall); the weights are the base model's until a plain night.
            log.warning("llama.cpp runs the base model: %s", exc)
            loras, self.adapters_note = [], "base model only (this checkpoint's experts are routed)"
        night = bool(loras)
        standing = [(p, s) for p, s in self.settings.somni.standing_paths if p.exists()]
        for p, _s in self.settings.somni.standing_paths:
            if not p.exists():
                log.warning("standing adapter missing, not loaded: %s", p)
        if standing:
            self.adapters_note += f"; {len(standing)} standing adapter(s)"
        self.server = llama.LlamaServer(llama.server_exe(repo), model, list(loras) + standing,
                                        log_path=self.paths.home / "llama-server.log")
        self.server.start()
        # The router (what the framework's routed experts did in PyTorch, which llama.cpp cannot run): the night's
        # adapters are off by default and on only for Somni's own answers, the prompt they were trained in. Tool
        # turns, checks and the mind run on the base model. Measured 2026-11-27: sleep 6's plain adapter on for
        # every request took the practice set from 53-55/59 to 36/59 (look-ups, scheduling, cancelling).
        self.night_lora = [{"id": i, "scale": 1.0} for i in range(len(loras))]
        self.adapter_count = len(loras) + len(standing)
        if night:
            self.server.set_scales([0.0] * len(loras) + [s for _p, s in standing])
            self.adapters_note += " (on for Somni's own answers)"
        super().load()
        self.student.lora = self.night_lora
        # Memories stay in the prompt whatever the weights hold: tool turns run without the night's adapter.
        self._orchestrator.weights_hold_learning = False

    def close(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
        super().close()

    def _make_student(self):
        return conversational_llm_student()(self.url, "")

    def _tool_backend(self):
        # With the night's adapters loaded, a first reply with no tool call goes to Somni's own answer (routed).
        return ServerBackend(self.url, "", self.settings.provider.max_new_tokens,
                             own_answers=bool(getattr(self, "night_lora", None)))

    def _think_backend(self):
        """The mind's thoughts (engine/worker.py _run_think) on the base model: every adapter at 0 for the request.
        The standing adapters are taught tool turns, never the mind's own thinking, and it shows (2026-12-01, the
        mind's replay set on the same code, scripts/mind_replay.py: k7 standing 46/55, k4 49, none 50; with k7 the
        arrivals came out as cut-off JSON and greetings went out where quiet was right). The setting mind.adapters
        (or SOMNI_MIND_ADAPTERS=1/0, for experiments) keeps them on: an adapter trained with the mind's own thoughts
        as stay-out examples (k8) may think as well with them."""
        import os
        n = getattr(self, "adapter_count", 0)
        env = os.environ.get("SOMNI_MIND_ADAPTERS")
        on = env == "1" if env in ("0", "1") else bool(getattr(self.settings.mind, "adapters", False))
        off = n and not on
        return ServerBackend(self.url, "", self.settings.provider.max_new_tokens,
                             lora=[{"id": i, "scale": 0.0} for i in range(n)] if off else None)

    def describe(self) -> dict:
        return {**super().describe(), "model": Path(self.model_name).parent.parent.name.split("--")[-1]
                if "snapshots" in Path(self.model_name).parts else self.model_name,
                "url": self.url, "engine": "llama.cpp", "adapters": self.adapters_note}


PROVIDERS = {"somni": SomniLocalProvider, "openai": OpenAICompatProvider, "llama": LlamaProvider}


def make_provider(settings: StudioSettings):
    return PROVIDERS[settings.provider.kind](settings)
