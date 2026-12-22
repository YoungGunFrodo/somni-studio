"""Practise variations of a day's failure, written by the model itself (2026-12-14, the user's design: "like a page of
multiplication homework"; docs/skills-loop.md).

A failure once is one problem; a skill comes from many varied problems of the same kind (fn2: 1 request practised
over and over fixed that request and did not carry over; the varied single-skill set is the test of the opposite).
At night, for each of the day's failures, the model Somni runs (any model) writes a few new requests that need the
same kind of handling in the same home, each with its check, and practises them with the failure.

The established recipe: Self-Challenging Language Model Agents (Zhou et al., NeurIPS 2025, arXiv 2506.01716). The
agent proposes its own tasks, each an instruction plus a check; since a proposer hallucinates, a task is kept only
if the check works: an example solution passes and the failure cases fail, and training uses only kept tasks.
Here, with no code to run for a check:
  - the check is one of the goals the practice runner already knows (scripts/teach.py GOAL_KEYS), so it is
    executed exactly as the day's own checks are;
  - failure cases: doing nothing ("I'm not able to help with that.", no tool, the home untouched) must fail it, and
    so must a guess (a reply with no tool), when the original needed evidence (a tool of the same kind);
  - every fact the check expects in the reply must be somewhere in the home's copy (its files, itself, its
    devices), so the proposer cannot invent the answer;
  - the example solution is the practice itself: a variant no try ever solves gives nothing to train (wins
    training uses only wins, pairs need a win), so a hallucinated but unsolvable task costs only time.
Off unless somni.practice_variants is on; the night (scripts/nightly_practice.py failure_night) adds what is kept.
"""
from __future__ import annotations

import json
import re
from typing import Callable

PER_FAILURE = 3                  # Self-Challenging used several per seed; a night has room for a few per failure
NOTHING = "I'm not able to help with that."

PROMPT = """You help a home assistant practise. Earlier today a user asked it:

  {ask}

and it did not handle it well. What handling it well means here, as a check: {check}

Write {k} NEW requests a user of this same home could make that need the same kind of handling: the same skill, but
different things asked, different words, and different details. Use only things that really are in this home:
{world}

For each request, write its check in the same form as the one above: the same keys, with the values for the new
request (for "reply_has", words that must be in a good answer, taken from the home exactly as written there).
{easier}Reply with one JSON list and nothing else: [{{"ask": "...", "check": {{...}}}}, ...]"""

# When it solved none of a failure's variations, the next ones are a step easier (a graded curriculum: it learns only
# from what it sometimes gets right, STaR; 2026-12-15, the graded multi-step set had wins on 10 of 12 requests where
# the ungraded one had 3).
EASIER = ("It could not do any of these yet, so make each new request a step EASIER than the one above: fewer "
          "things to find or put together, and say plainly where the information is kept.\n\n")


def world_text(pc: dict, states: dict, limit: int = 3000) -> str:
    """What the proposer may use: the home's files (name and start), its own self, its devices."""
    lines = []
    for path, text in sorted((pc.get("workspace") or {}).items()):
        lines.append(f"- file {path}: {str(text)[:160]!r}")
    if pc.get("self"):
        lines.append("- itself: " + json.dumps(pc["self"])[:900])
    for e, s in list(states.items())[:40]:
        lines.append(f"- device {e}: {s.get('attributes', {}).get('friendly_name', e)}, {s.get('state')}")
    return "\n".join(lines)[:limit] or "(nothing listed)"


def everything(pc: dict, states: dict) -> str:
    """All the text in the home's copy, lower case: where every expected reply word must be found."""
    return (json.dumps(pc, ensure_ascii=False) + json.dumps(states, ensure_ascii=False)).lower()


def parse(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        got = json.loads(m.group(0))
    except ValueError:
        return []
    return [x for x in got if isinstance(x, dict) and isinstance(x.get("ask"), str)
            and isinstance(x.get("check"), dict)] if isinstance(got, list) else []


def why_not(variant: dict, original: dict, known_keys: set[str], world: str, fails: Callable[[dict, str, list], bool],
            seen: set[str]) -> str | None:
    """None if the variant is kept, else why it is not (the Self-Challenging filter, for checks that are goals)."""
    ask, check = variant["ask"].strip(), variant["check"]
    if not ask or ask.lower() in seen:
        return "empty or a repeat"
    if not check or set(check) - known_keys:
        return "its check has keys the runner does not know"
    if set(check) != set(original):
        return "its check is not the same kind as the failure's"
    words = [w for w in (check.get("reply_has") or []) + (check.get("reply_has_any") or []) if isinstance(w, str)]
    if any(w.lower() not in world for w in words):
        return "it expects words that are nowhere in the home (made up)"
    if not fails(check, NOTHING, []):
        return "doing nothing would pass it"
    if original.get("calls_include") and not fails(check, words[0] if words else NOTHING, []):
        return "a guess with no tool would pass it"
    return None


def propose(complete: Callable[[list, int], str], case: dict, world: str, k: int = PER_FAILURE,
            easier: bool = False) -> list[dict]:
    """The model's proposed variations of one failure (unchecked)."""
    prompt = PROMPT.format(ask=case["ask"], check=json.dumps(case["spec"], ensure_ascii=False), world=world, k=k,
                           easier=EASIER if easier else "")
    return parse(complete([{"role": "user", "content": prompt}], 900))[:k]


def variants_of(complete, cases: list[dict], pc: dict, states: dict, known_keys: set[str],
                fails: Callable[[dict, str, list], bool], k: int = PER_FAILURE, seen: set[str] | None = None,
                easier: set[str] = frozenset(), tag: str = "v") -> tuple[list[dict], dict]:
    """Kept variations of every case (a case: id, ask, spec, and what the night copies onto each variation), and
    the reasons the rest were left out. `seen`: requests already practised (no repeats across top-ups); `easier`:
    ids of cases whose variations should be a step easier; `tag`: makes the ids of each top-up round unique."""
    world, all_text = world_text(pc, states), everything(pc, states)
    seen = set(seen or ()) | {c["ask"].strip().lower() for c in cases}
    kept, left = [], {}
    for c in cases:
        for i, v in enumerate(propose(complete, c, world, k, easier=c["id"] in easier)):
            why = why_not(v, c["spec"], known_keys, all_text, fails, seen)
            if why:
                left[why] = left.get(why, 0) + 1
                continue
            seen.add(v["ask"].strip().lower())
            kept.append({**c, "id": f"{c['id']}-{tag}{i + 1}", "ask": v["ask"].strip(), "spec": v["check"],
                         "variant_of": c["id"]})
    return kept, left
