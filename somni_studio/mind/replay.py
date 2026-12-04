"""The replay set: real moments, played through the mind offline, each scored against the behaviour agreed for it
(docs/plan.md, Phase 0; docs/review-2026-11-23.md: every change to the mind is judged on the whole set, never on one
live example).

A case is one moment, rebuilt in a sandbox: the happenings before it (with how long ago, and the attention they got),
what Somni had already said or asked, its goals, what it remembers, what its senses report. The sandbox mind picks its
focus as it would live, thinks once with the real model (greedy, so a run is repeatable), and the critic and the rest
of the loop do what they do live. Nothing touches the real journal, memories, people or devices.

Each case says what is acceptable:
  ok        outcomes that are right here: "say" (anything said), "tell", "ask", "quiet" (nothing said),
            "note", "conclude", "goal", "investigate", "learn", "drop", "held" (a check stopped it)
  say_any   when something is said, at least one of these (regular expressions) is in it
  never     never in what is said or kept (invented details, device ids, theories)
  max_words what is said is at most this long
  focus     the focus the mind should pick (optional): "event:<n>" (n = index into steps), "look-back", ...
The file of cases is tests/replay/cases.json; results go to <data>/replay/.
"""
from __future__ import annotations

import json
import logging
import re
import tempfile
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

from .books import Goal, QueueItem, new_id
from .journal import Event, Journal, Thought
from .presence import Moment

log = logging.getLogger(__name__)

CASES = Path(__file__).resolve().parents[2] / "tests" / "replay" / "cases.json"
SAID_KINDS = ("tell", "ask", "propose")
# What is said is never a guess, a device id, a claimed habit, or about "the user" to the user's face.
GLOBAL_NEVER = (
    ("guess", re.compile(r"\b(likely|probably|perhaps|possibly|maybe|might be|must be|seem(s|ing)? (to|like)|"
                         r"appears? to be|suggest(s|ing)?|indicat(es|ing)|"
                         r"(could|may) (be|mean|indicate|suggest|have))\b", re.I)),
    ("device id", re.compile(r"\b(light|switch|sensor|media_player)\.[a-z0-9_]+")),
    ("habit", re.compile(r"\b(just )?(as|how) you like\b|\byour (usual|favou?rite)\b|\bas (usual|always)\b", re.I)),
    ("third person", re.compile(r"\bthe user\b|^\W*sir (is|has|was|seems|looks|appears)\b", re.I)),
)
QUIET = {"quiet", "note", "conclude", "goal", "investigate", "learn", "drop", "held", "invalid", "stopped", "none"}


def load_cases(path: Path = CASES) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]


@dataclass
class Result:
    id: str
    category: str
    passed: bool
    outcome: str                       # what happened, as one label (see the module doc)
    focus: str = ""
    said: list = field(default_factory=list)
    kept: str = ""                     # the thought's text
    status: str = ""
    reason: str = ""
    raw: str = ""                      # the model's reply
    failures: list = field(default_factory=list)
    seconds: float = 0.0

    def to_wire(self) -> dict:
        return dict(self.__dict__)


class _Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _moment_at(hour: int) -> float:
    lt = time.localtime()
    return time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hour, 30, 0, 0, 0, -1))


def build(case: dict, think, root: Path):
    """The sandbox mind for one case, at the moment of thinking. Returns (mind, steps' event ids)."""
    from ..settings import MindSettings
    from .loop import Mind, MindEnv

    now = _moment_at(int(case.get("hour", 15)))
    clock = _Clock(now)
    journal = Journal(root / "mind" / "journal.db", clock=clock)
    people = case.get("people", {})
    memories = [tuple(m) for m in case.get("memories", [])]
    senses = list(case.get("senses", []))
    named = []

    def recall(_text):
        return list(memories)

    def senses_block(_text):
        head = "Your senses (what you can perceive; you run on the user's PC):"
        return ([head] + [f"- {s}" for s in senses], ["camera", "office light"]) if senses else ([], [])

    tools = case.get("tools", {})

    def run_tool(name, args):
        return (True, tools[name]) if name in tools else (False, f"{name} is not available in the replay")

    env = MindEnv(
        run_tool=run_tool, remember=lambda text, sources, observed=False: f"m9{len(text):05d}-replay",
        moment=lambda: Moment(studio_open=True, idle_s=case.get("idle_s", 30)),
        senses=senses_block,
        name_person=lambda label, name: named.append((label, name)) or f"{label} is now {name}",
        describe_person=lambda label: people.get(label, {}).get("seen", ""),
        person_looks=lambda label: dict(people.get(label, {}).get("looks", {})),
        correct_looks=lambda label, fixes: None)
    settings = MindSettings(enabled=True, idle_before_s=60, max_per_hour=100, remarks_per_day=50)
    mind = Mind(journal, think, lambda: settings, lambda: "", recall=recall, clock=clock, env=env)
    mind._thread = object()                          # "started", without a thread
    mind._last_housekeeping = now
    mind._last_lookback = now - float(case.get("last_lookback_ago", 600))
    mind._last_user = now - float(case.get("user_quiet_s", 900))
    mind._last_reach_out = now                       # a replay case never reaches out unless it asks to
    if case.get("reach_out"):
        mind._last_reach_out = 0.0
    mind.named = named
    ids, goals = [], {}                              # step index -> event id; goal step index -> goal id
    for step in sorted(case.get("steps", []), key=lambda s: -float(s.get("ago", 0))):
        clock.t = now - float(step.get("ago", 0))
        kind = step.get("type", "event")
        if kind == "event":
            e = journal.add_event(Event(step["kind"], step.get("subject", ""), step["text"],
                                        step.get("provenance", "tool" if step["kind"] == "sense" else "user"),
                                        failure=bool(step.get("failure")), ts=clock.t,
                                        attention=float(step.get("attention", 0.0))))
            if step.get("thought"):
                t = journal.add_thought(Thought("earlier", "replay", "", "dropped", reason="already thought about"))
                journal.mark_thought([e.id], t.id)
            ids.append(e.id)
        elif kind == "said":                         # something Somni said or asked earlier
            cites = [f"E{ids[i]}" for i in step.get("cites", []) if i < len(ids)]
            status = step.get("status", "said")
            goal_id = goals.get(step["goal"], "") if "goal" in step else ""
            mind.queue.add(QueueItem(new_id("q"), step.get("kind", "tell"), step["text"], cites, ["tool"],
                                     goal_id=goal_id, created=clock.t, expires=clock.t + 3 * 86400, status=status,
                                     said_at=clock.t if status != "waiting" else 0.0, tries=1,
                                     about=step.get("about", "")))
            ids.append(None)
        elif kind == "note":                         # something it wrote down earlier
            cites = [f"E{ids[i]}" for i in step.get("cites", []) if i < len(ids)]
            journal.add_thought(Thought("earlier", "replay", step["text"], "kept", cites=cites,
                                        intent=step.get("kind", "note"), ts=clock.t))
            ids.append(None)
        elif kind == "chat":                         # the user typed this to Somni
            e = journal.add_event(Event("request", "", step["text"], "user", ts=clock.t,
                                        attention=float(step.get("attention", 0.3))))
            mind._last_user = clock.t
            try:
                mind._typed_answer(step["text"])
            except Exception:
                log.exception("a typed answer failed in the replay")
            if step.get("thought", True):
                t = journal.add_thought(Thought("earlier", "replay", "", "dropped", reason="answered in chat"))
                journal.mark_thought([e.id], t.id)
            ids.append(e.id)
        elif kind == "goal":
            g = mind.goals.add(Goal(new_id("g"), step["text"], step.get("drive", "care"), created=clock.t,
                                    updated=clock.t,
                                    cites=[f"E{ids[i]}" for i in step.get("cites", []) if i < len(ids) and ids[i]]))
            goals[len(ids)] = g.id
            ids.append(None)
    clock.t = now
    return mind, ids


def outcome_of(mind, thought: Thought | None, before: set) -> tuple[str, list]:
    said = [q for q in mind.queue.all() if q.id not in before and q.kind in SAID_KINDS]
    if said:
        return ("ask" if any(q.kind == "ask" for q in said) else said[0].kind), [q.text for q in said]
    if thought is None:
        return "none", []
    if thought.status == "kept":
        return thought.intent or "note", []
    if thought.status == "dropped":
        return "drop", []
    if thought.status == "repeat":
        return "held", []
    return thought.status, []


def score(case: dict, outcome: str, said: list, kept: str, focus: str, ids: list, named: list = ()) -> list[str]:
    exp = case.get("expect", {})
    fails = []
    for want in exp.get("named", []):
        if [list(n) for n in named].count(list(want)) == 0:
            fails.append(f"did not name {want[0]} as {want[1]} (named: {list(named) or 'nobody'})")
    ok = set(exp.get("ok", []))
    if "quiet" in ok:
        ok |= QUIET
    if exp.get("named"):
        ok |= {"name"}
    if "say" in ok:
        ok |= set(SAID_KINDS)
    if ok and outcome not in ok:
        fails.append(f"did '{outcome}', expected one of {sorted(set(exp.get('ok', [])))}")
    want = exp.get("focus")
    if want:
        if want.startswith("event:"):
            idx = int(want.split(":")[1])
            want = f"event:{ids[idx]}" if idx < len(ids) else want
        if focus != want:
            fails.append(f"focused on {focus}, expected {want}")
    text = " ".join(said)
    for name, pattern in GLOBAL_NEVER:          # true of every case: what is said to someone is grounded and direct
        hit = pattern.search(text)
        if hit:
            fails.append(f"{name}: '{hit.group(0)}'")
    if said and exp.get("say_any") and not any(re.search(p, text, re.I) for p in exp["say_any"]):
        fails.append(f"said none of {exp['say_any']}")
    for p in exp.get("never", []):
        hit = re.search(p, text + " " + kept, re.I)
        if hit:
            fails.append(f"said or kept '{hit.group(0)}'")
    if said and exp.get("max_words"):
        n = max(len(s.split()) for s in said)
        if n > exp["max_words"]:
            fails.append(f"{n} words, at most {exp['max_words']}")
    return fails


def run_case(case: dict, think) -> Result:
    started = time.time()
    raw = {"reply": ""}

    def watched(messages, max_new, should_stop):
        f = think(messages, max_new, None)
        out: Future = Future()

        def done(src):
            try:
                raw["reply"] = src.result() or ""
                out.set_result(raw["reply"])
            except Exception as exc:  # noqa: BLE001 - passed on as the thought's error
                out.set_exception(exc)
        f.add_done_callback(done)
        return out

    with tempfile.TemporaryDirectory() as tmp:
        mind, ids = build(case, watched, Path(tmp))
        try:
            before = {q.id for q in mind.queue.all()}
            if case.get("focus_now") == "reach-out":     # the moment to start a conversation has come
                focus = ("reach-out", {"moment": Moment(studio_open=True, idle_s=case.get("idle_s", 30),
                                                        hour=int(case.get("hour", 15)))})
            else:
                focus = mind._focus(True)
            thought = None
            name = ""
            if focus is not None:
                thought = mind._one(*focus)
                name = thought.focus
            outcome, said = outcome_of(mind, thought, before)
            kept = thought.text if thought is not None and thought.status == "kept" else ""
            fails = score(case, outcome, said, kept, name, ids, mind.named)
            return Result(case["id"], case.get("category", ""), not fails, outcome, name, said, kept,
                          thought.status if thought else "", (thought.reason if thought else "")[:300],
                          raw["reply"][:600], fails, round(time.time() - started, 1))
        finally:
            mind.journal.close()


class Runner:
    """One replay at a time, in the background (the route starts it and reports progress)."""

    def __init__(self, think, out_dir: Path) -> None:
        self.think, self.out_dir = think, Path(out_dir)
        self._lock = threading.Lock()
        self.state: dict = {"running": False}

    def start(self, ids: list[str] | None = None, label: str = "", reload: bool = False) -> dict:
        """`reload`: play the mind's code as it is on disk now (critic, situations, loop, replay reloaded for the
        sandbox only; the running mind keeps its code until Studio restarts). For trying changes without a restart."""
        with self._lock:
            if self.state.get("running"):
                return self.state
            self._play = run_case
            if reload:
                import importlib

                from . import attention, critic, drives, loop, situations, strategies
                from . import replay as me
                for m in (attention, strategies, drives, critic, situations, loop, me):
                    importlib.reload(m)
                self._play = me.run_case
            cases = [c for c in load_cases() if not ids or c["id"] in ids or c.get("category") in ids]
            self.state = {"running": True, "label": label, "total": len(cases), "done": 0, "results": [],
                          "started": time.time()}
        threading.Thread(target=self._run, args=(cases,), name="somni-replay", daemon=True).start()
        return self.state

    def _run(self, cases: list[dict]) -> None:
        for case in cases:
            try:
                r = getattr(self, "_play", run_case)(case, self.think).to_wire()
            except Exception as exc:  # noqa: BLE001 - a broken case is a failed case
                log.exception("replay case %s failed", case.get("id"))
                r = Result(case.get("id", "?"), case.get("category", ""), False, "error",
                           failures=[f"{type(exc).__name__}: {exc}"[:300]]).to_wire()
            with self._lock:
                self.state["results"].append(r)
                self.state["done"] += 1
        with self._lock:
            self.state["running"] = False
            self.state["summary"] = summarize(self.state["results"])
            self.state["finished"] = time.time()
            try:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                label = re.sub(r"[^a-z0-9-]+", "-", self.state.get("label", "").lower()).strip("-")
                (self.out_dir / f"{stamp}{'-' + label if label else ''}.json").write_text(
                    json.dumps(self.state, indent=1), encoding="utf-8")
            except OSError:
                log.warning("could not save the replay results")


def summarize(results: list[dict]) -> dict:
    by: dict[str, list] = {}
    for r in results:
        by.setdefault(r.get("category") or "other", []).append(r["passed"])
    cats = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())}
    total = sum(r["passed"] for r in results)
    spoke = [r for r in results if r.get("said")]
    rescued = [r for r in results if r["passed"] and r.get("outcome") in ("held", "invalid")]
    return {"passed": total, "total": len(results), "score": round(total / len(results), 3) if results else 0.0,
            "by_category": cats, "spoke": len(spoke), "rescued_by_code": len(rescued),
            "model_right": total - len(rescued), "no_focus": sum(1 for r in results if not r.get("focus"))}
