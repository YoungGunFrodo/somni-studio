"""Observe, file, and ask only when it matters: what a thought decided to say, look at or do. A mixin of Mind
(mind/loop.py)."""
from __future__ import annotations

import json
import logging
import re
import time

from . import attention, governance
from .books import QueueItem
from .journal import Event, Thought, words
from .rules import MEMORIES

log = logging.getLogger('somni_studio.mind.loop')


CONTRADICTS = re.compile(r"\b(not|no longer|never|stopped|instead|changed|anymore|unlike|differen\w*|new)\b", re.I)
COMPLIMENTS = ("that {colour} suits you", "a fine choice of {colour}, if I may say", "the {colour} is a good look")


def compliment(looks: dict, pick: int = 0) -> str:
    """A compliment about something code actually measured, so it is honest (Jarvis manner, the user's idea)."""
    if looks.get("expression") == "happy":
        return "it's good to see you smiling"
    held = [w for w in looks.get("with", []) if w in ("a cup", "a book", "a cat", "a dog")]
    if held:
        return {"a cup": "I hope that cup is something good", "a book": "a reader, I see — excellent",
                "a cat": "and what a fine cat", "a dog": "and what a fine dog"}[held[0]]
    if "a tie" in looks.get("wearing", []):
        return "the tie is a distinguished touch"
    if looks.get("top"):
        return COMPLIMENTS[pick % len(COMPLIMENTS)].format(colour=looks["top"])
    return ""


class Asking:
    """Part of Mind (mind/loop.py): observe, file, and ask only when it matters: what a thought decided to say, look at
    or do."""

    def answered_live(self, event_id: int, since: float) -> bool:
        """Did the mind itself say something about this happening (a greeting it wrote)?"""
        cite = f"E{event_id}"
        return any(cite in q.cites and q.kind in ("tell", "ask") and q.created >= since for q in self.queue.all())

    def say_now(self, kind: str, text: str, cites: list, focus: str = "reflex") -> QueueItem | None:
        """A reflex (a greeting): said now, recorded like a thought, without the model. Live, because it cites a
        sense's happening of this moment."""
        t = self.journal.add_thought(Thought(focus, "reflex", text, "kept", intent=kind, cites=list(cites)))
        item = self._enqueue(kind, t, {"tool"}, None, value=0.9)
        try:
            self.deliver()
        except Exception:
            log.exception("could not say it now")
        return item

    def _ask_who(self, thought: Thought, prov: set) -> str:
        """Filing away a note about someone it cannot name: who they are is worth one question, however the
        model chose to record it (measured 2026-11-23: it noted "unnamed person 1 ... persistent presence"
        and never asked). The question says when and where they were seen (_who_is_meant)."""
        texts = [thought.text] + [e.text for e in (self.journal.event(int(c[1:])) for c in thought.cites
                                                   if c.startswith("E") and c[1:].isdigit()) if e is not None]
        found = re.search(r"\bunnamed person \d+\b", " ".join(texts), re.I)
        if found is None:
            return ""
        label = found.group(0).lower()
        if any(q.kind == "ask" and (label in q.text.lower() or q.about == label) for q in self.queue.all()):
            return ""                                   # asked once per person
        q = Thought(thought.focus, thought.strategy, self._who_question(label), "kept", cites=thought.cites,
                    id=thought.id)
        item = self._enqueue("ask", q, prov or {"tool"}, None, value=0.8)
        self.queue.update(item.id, about=label)
        return f"asking who {label} is ({item.id})"

    def _who_question(self, label: str) -> str:
        """Asked in Somni's manner (the user: describe them a bit, and in classic Jarvis fashion pay them a
        compliment). Only what code measured is described; the compliment is about that, so it is honest. Someone
        at the camera right now is probably the one reading it, so they are asked directly."""
        seen = ""
        if self.env.describe_person is not None:
            try:
                seen = self.env.describe_person(label)
            except Exception:
                seen = ""
        looks = {}
        if self.env.person_looks is not None:
            try:
                looks = self.env.person_looks(label) or {}
            except Exception:
                looks = {}
        if not looks.get("top"):
            m = re.search(r"in an? ([a-z ]+?) top", seen)
            if m:
                looks["top"] = m.group(1)
        praise = compliment(looks, sum(map(ord, label)))
        if "right now" in seen or looks.get("right_now"):
            bits = [b for b in (f"with the {looks['hair']} hair" if looks.get("hair") else "",
                                f"in the {looks['top']} top" if looks.get("top") else "") if b]
            you = "You at the desk" + (", " + " and ".join(bits) if bits else "")
            return (f"I don't believe we've had the pleasure. {you}{' — ' + praise if praise else ''}. "
                    "May I ask who you are?")
        return f"Who is {label}?" + (f" {praise[0].upper()}{praise[1:]}." if praise else "")

    def _from_senses(self, cites: list) -> bool:
        for c in cites:
            if c.startswith("E") and c[1:].isdigit():
                e = self.journal.event(int(c[1:]))
                if e is not None and e.kind == "sense":
                    return True
        return False

    def _worth_asking(self, belief: str, cites: list) -> str:
        """Why the user should hear about a conclusion, or "" to file it away: it contradicts what Somni knows,
        it is about safety or security, or it is about someone Somni cannot name yet (once per person)."""
        texts, sensed = [belief], []
        for c in cites:
            if c.startswith("E") and c[1:].isdigit():
                e = self.journal.event(int(c[1:]))
                if e is not None:
                    texts.append(e.text)
                    if e.kind == "sense":
                        sensed.append(e.text.lower())
        joined = " ".join(texts).lower()
        # Only what a sense's rule reported counts (senses._noticed), never the conclusion's own wording.
        if any("safety matter" in t or "opened at night" in t for t in sensed):
            return "safety or security"
        person = re.search(r"\bunnamed person \d+\b", joined)
        if person:
            asked = [q for q in self.queue.all() if q.kind == "ask" and person.group(0) in q.text.lower()]
            if not asked:
                return f"who {person.group(0)} is"
        if CONTRADICTS.search(belief):
            mine = words(belief)
            for key, summary in self._recall(belief)[:MEMORIES]:
                if key.startswith("somni/"):
                    continue                          # its own notes cannot be contradicted by itself
                if len(mine & words(summary)) >= 3:
                    return f"it may contradict what Somni knows ({key})"
        return ""

    def _observations(self) -> dict:
        try:
            return json.loads(self.observations_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _observations_note(self, memory_id: str, text: str) -> None:
        data = self._observations()
        data[memory_id] = {"text": text, "days": [time.strftime("%Y-%m-%d", time.localtime(self.clock()))]}
        self.observations_path.parent.mkdir(parents=True, exist_ok=True)
        self.observations_path.write_text(json.dumps(data), encoding="utf-8")

    def _look(self, thought: Thought, intent: dict, goal) -> str:
        tool, args = str(intent.get("tool")), intent.get("args") or {}
        if self.env.run_tool is None:
            return "no tools here"
        try:
            ok, summary = self.env.run_tool(tool, args)
        except Exception as exc:
            ok, summary = False, f"{type(exc).__name__}: {exc}"
        self._last_look = str(summary)[:3000]            # the whole result, for an own turn (mind/own_turn.py)
        prov = "world" if tool in attention.WORLD_TOOLS and ok else "tool"
        e = self.journal.add_event(Event("mind-tool" if ok else "mind-tool-failed", tool, str(summary)[:1500], prov,
                                         failure=not ok))
        self.journal.mark_thought([e.id], thought.id)        # its own look is not a new happening to ponder
        if goal is not None:
            g = self.goals.get(goal.id)
            self.goals.update(goal.id, cites=(g.cites + [f"E{e.id}"])[-12:],
                              steps=(g.steps + [{"tool": tool, "args": args}])[-10:])
        return f"{'looked' if ok else 'failed'}: {str(summary)[:120]} (E{e.id})"

    def _act(self, thought: Thought, request: str, prov: set, goal, kind: str) -> str:
        ladder = self.env.ladder
        if ladder is None:
            d = governance.Decision("propose", "no autonomy ladder here")
        else:
            full = bool(self.env.full_access and self.env.full_access())
            d = governance.decide_act(ladder, request, prov, full_access=full)
        if kind == "propose" and d.verdict == "run":
            d = governance.Decision("propose", "a suggestion", d.action_class, d.level)
        if d.verdict == "refuse":
            return f"refused: {d.reason}"
        if d.verdict == "propose":
            self._enqueue("propose", thought, prov, goal, value=0.6 + 0.4 * (goal.value if goal else 0),
                          request=request, action_class=d.action_class)
            return f"suggested to the user ({d.reason})"
        if self.env.ask is None:
            return "cannot act here"
        self.env.ask(request, "Somni, on its own")
        ladder.record(d.action_class, "done", request)
        self._signal("action_done", thought.id, goal.drive if goal else "", thought.strategy, "act")
        if d.level == 2:                    # act and tell
            self._enqueue("tell", Thought(thought.focus, thought.strategy, f"Done: {request}"[:300], "kept",
                                          cites=thought.cites, id=thought.id),
                          prov, goal, value=0.9, request=request, action_class=d.action_class)
        return f"done on its own ({d.reason})"
