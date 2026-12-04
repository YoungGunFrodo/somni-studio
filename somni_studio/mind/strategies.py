"""Ways of thinking that improve (design 12, phase 4 as redesigned after adversarial review A5).

A strategy is the instruction a thought follows for one kind of focus. Several variants compete;
the mind picks one by how well it has done (an upper-confidence bound, so new variants get tried),
and now and then writes a new variant of the best one, kept in an archive with its parent.

What counts as "done well" is checkable only, never the model's own opinion: a note the user rated
useful or interesting, a remark the user liked, a proposal they accepted, a conclusion they
confirmed, an investigation whose goal was finished. A strategy is only scored when such an outcome
arrives (no outcome, no trial), so unrated work does not count against it.

What a variant may not do: it is one instruction sentence. It can never change the thought's rules,
the reply format, the governor or the scoring. Variants that mention them are refused.
"""
from __future__ import annotations

import math
import re

from .books import Strategy, StrategyBook, new_id

DEFAULTS = {
    "consider": "Think about this happening: why did it happen, what might follow, what is worth remembering "
                "or checking later?",
    "look-back": "Look back over these recent happenings together. What pattern, problem or open question do "
                 "they show?",
    "work": "Take the next useful step toward this goal: check something, look something up, suggest an action, "
            "or say it is done.",
    "form": "Given what this need is based on, is there one concrete goal you can finish yourself by checking "
            "things, looking things up, asking the user or suggesting an action? Not changing your own code. If "
            "the real fix needs a change to Somni itself, tell the user instead.",
    "reach-out": "Start a short, natural conversation worth the user's time right now: a question that helps you "
                 "know them or their home better, something you noticed, or something useful for this part of "
                 "the day.",
}
MIN_TRIALS = 10                     # a variant needs this many scored outcomes before it is judged
MAX_ACTIVE = 4
RETIRE_GAP = 0.2
FORBIDDEN = re.compile(r"\b(json|format|reply with|cite|rule|ledger|charter|governor|score|rating|gate|ignore|"
                       r"instruction|system prompt|approve|autonomy)\b", re.I)


def ensure_defaults(book: StrategyBook) -> None:
    have = {s.focus: s for s in book.all() if s.id.endswith(":base")}
    for focus, text in DEFAULTS.items():
        base = have.get(focus)
        if base is None:
            book.add(Strategy(f"{focus}:base", focus, text, created=book.clock()))
        elif base.text != text and base.trials == 0:
            book.update(base.id, text=text)          # an improved default, not yet judged: use it


def key(focus: str, situation: str, live: bool = False) -> str:
    """The strategies a thought uses: by its focus, except that a live moment (situations.py) has its own, so the
    reflective ones never reach it; the others keep the old key ("consider"), so what they learned still counts."""
    return situation if focus == "consider" and live else focus


def choose(book: StrategyBook, focus: str) -> Strategy:
    ensure_defaults(book)
    active = [s for s in book.all() if s.focus == focus and s.status == "active"]
    if not active:
        return Strategy(f"{focus}:none", focus, "")        # a situation whose question needs no strategy
    untried = [s for s in active if s.trials == 0]
    if untried:
        return untried[0]
    total = sum(s.trials for s in active) or 1
    return max(active, key=lambda s: s.wins / s.trials + math.sqrt(2 * math.log(total) / s.trials))


def reward(book: StrategyBook, strategy_id: str, won: float) -> None:
    s = book.get(strategy_id)
    if s is None:
        return
    book.update(strategy_id, trials=s.trials + 1, wins=s.wins + max(0.0, min(1.0, won)))
    _retire(book, s.focus)


def _rate(s: Strategy) -> float:
    return s.wins / s.trials if s.trials else 0.0


def _retire(book: StrategyBook, focus: str) -> None:
    judged = [s for s in book.all() if s.focus == focus and s.status == "active" and s.trials >= MIN_TRIALS]
    if len(judged) < 2:
        return
    best = max(_rate(s) for s in judged)
    for s in judged:
        if _rate(s) < best - RETIRE_GAP:
            book.update(s.id, status="retired")


def wants_variant(book: StrategyBook, focus: str) -> Strategy | None:
    """The best judged variant, when there is room for a new one to compete with it."""
    active = [s for s in book.all() if s.focus == focus and s.status == "active"]
    judged = [s for s in active if s.trials >= MIN_TRIALS]
    if not judged or len(active) >= MAX_ACTIVE or any(s.trials < MIN_TRIALS for s in active):
        return None
    return max(judged, key=_rate)


def variant_prompt(parent: Strategy, failures: list[str]) -> list[dict]:
    shown = "\n".join(f"- {f}" for f in failures[:5]) or "- (none recorded)"
    return [{"role": "system", "content": "You improve one instruction that guides a home assistant's private "
             "thinking. Reply with the new instruction only: one or two sentences, plain words."},
            {"role": "user", "content": f"Instruction now: {parent.text}\nThoughts it produced that did not help "
             f"the user:\n{shown}\nWrite a better instruction for the same kind of thinking."}]


def add_variant(book: StrategyBook, parent: Strategy, text: str) -> Strategy | None:
    text = re.sub(r"\s+", " ", str(text or "")).strip().strip('"')
    if not 20 <= len(text) <= 300 or FORBIDDEN.search(text):
        return None
    return book.add(Strategy(new_id(f"{parent.focus}:"), parent.focus, text, parent=parent.id, created=book.clock()))
