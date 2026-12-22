"""Tool lessons: what each tool turn did, and whether it really worked, kept for sleep.

A small model learns to use tools from examples. The best examples are the house's own: a request,
the tool calls that answered it, and a check of the outcome (the light read back "off" after
"turn it off"; Home Assistant reported the devices changed). When Somni had to be corrected (it
only looked, it claimed something without a tool, it stopped one step short) the lesson keeps
both: the mistake, and the clean version without the correction, which is what to practise.

Lessons are written to <home>/tool_lessons.jsonl. Nothing trains on them yet: that is a sleep
(framework) change, to be made once these prove useful. Like memories and episodes, they are data,
never instructions.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

FILE = "tool_lessons.jsonl"
MAX_CONTENT = 1500                 # tool results are cut to this in a lesson


def verified(record) -> bool | None:
    """Did an action really happen? True / False when it can be checked, None when it cannot."""
    if not record.ok:
        return False
    r = record.result if isinstance(record.result, dict) else {}
    if record.name == "home_control" and isinstance(r.get("now"), dict):
        state = str(r["now"].get("state", "")).lower()
        action = str(record.arguments.get("action", ""))
        want = {"turn_off": "off", "turn_on": "on", "set": "on"}.get(action)
        return None if want is None or not state else state == want
    if record.name == "home_assist":
        return bool(r.get("changed")) and not r.get("failed")
    if record.name == "home_organize":
        return bool(r.get("organized"))
    return None


def outcome(calls: list, acted_names: set[str]) -> str:
    acts = [c for c in calls if c.name in acted_names]
    if not acts:
        return "looked" if calls else "no tool"
    checks = [verified(c) for c in acts]
    if any(v is True for v in checks) and not any(v is False for v in checks):
        return "done (checked)"
    if all(v is False for v in checks):
        return "failed"
    if any(v is False for v in checks):
        return "partly done"
    return "done (unchecked)"


def _cut(message: dict) -> dict:
    m = dict(message)
    if isinstance(m.get("content"), str) and len(m["content"]) > MAX_CONTENT:
        m["content"] = m["content"][:MAX_CONTENT] + "…"
    return m


def record(home: Path, question: str, history: list[dict], result, acted_names: set[str], day: int,
           follows: str = "") -> dict | None:
    """Append one lesson. `result` is an AgentResult with .messages (from the user's request on) and
    .corrections (the mistakes Somni was corrected for). `follows`: the id of the tool turn just before this
    one; whether this message said that turn was wrong is decided at sleep (form)."""
    if result is None or not getattr(result, "messages", None):
        return None
    lesson = {
        "id": uuid.uuid4().hex[:10], "follows": follows,
        "time": time.strftime("%Y-%m-%d %H:%M"), "day": day, "request": question,
        "before": [_cut(m) for m in list(history)[-4:]],
        "steps": [_cut(m) for m in result.messages],
        "answer": result.text,
        "outcome": outcome(result.calls, acted_names),
        "corrected": list(getattr(result, "corrections", [])),
    }
    return lesson if _append(home, lesson) else None


def _append(home: Path, row: dict) -> bool:
    try:
        with (Path(home) / FILE).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:                     # a lesson must never break an answer
        log.warning("could not keep a tool lesson: %s", exc)
        return False
    return True


# ---------------------------------------------------------------- what the user said next
# Every message soon after a tool turn is linked to it; the teacher decides at sleep whether it said the turn was
# wrong (form). A word list did that until 2026-11-26 and could not tell "that's the wrong lamp" (missed) from
# "turn it on again tomorrow" (caught).
FOLLOW_WINDOW_S = 15 * 60


def record_followup(home: Path, of: str, said: str, day: int) -> None:
    """The user's next message after a tool turn, when no tool turn followed it."""
    _append(home, {"id": uuid.uuid4().hex[:10], "kind": "followup", "of": of, "said": said, "day": day,
                   "time": time.strftime("%Y-%m-%d %H:%M")})


def _rows(home: Path) -> list[dict]:
    try:
        lines = (Path(home) / FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def tools_used(home: Path, last: int = 400) -> list[tuple[str, list[dict]]]:
    """(request, the tools its answer used) for the latest tool turns, oldest first: what the chat history shows
    under each answer, so a reload keeps what Somni did (the live chat shows it as it happens)."""
    out = []
    for r in _rows(home)[-last:]:
        if "steps" not in r:
            continue
        calls, results = {}, []
        for m in r.get("steps", []):
            for c in m.get("tool_calls") or []:
                f = c.get("function", {})
                calls[c.get("id")] = (f.get("name", "?"), f.get("arguments"))
            if m.get("role") == "tool":
                name, args = calls.get(m.get("tool_call_id"), ("?", None))
                body = str(m.get("content", ""))
                failed = body.lstrip().startswith('{"error"') or '"ok": false' in body
                results.append({"name": name, "arguments": args, "ok": not failed,
                                "summary": re.sub(r"\s+", " ", body)[:160]})
        out.append((str(r.get("request", "")), results))
    return out


def corrections(home: Path) -> list[dict]:
    """Each message that came soon after a tool turn, which may say it was wrong: {id, wrong, said, fixed (the
    tool turn that followed, or None)}. Rows from before 2026-11-26 say "corrects" / "correction" (a word list
    had already called them corrections); the teacher reads them the same way."""
    rows = _rows(home)
    by_id = {r["id"]: r for r in rows if r.get("id")}
    out = []
    for r in rows:
        before = r.get("follows") or r.get("corrects")
        if before and before in by_id:
            out.append({"id": r["id"], "wrong": by_id[before], "said": r.get("request", ""), "fixed": r})
        elif r.get("kind") in ("followup", "correction") and r.get("of") in by_id:
            out.append({"id": r["id"], "wrong": by_id[r["of"]], "said": r.get("said", ""), "fixed": None})
        elif r.get("kind") == "world" and r.get("of") in by_id:
            # what the house showed (engine/feedback.py): evidence for the teacher, like the user's words
            if r.get("signal") == "override":
                out.append({"id": r["id"], "wrong": by_id[r["of"]], "fixed": None,
                            "said": f"(nothing; in the house) {r.get('detail', '')}"})
            elif r.get("signal") == "reminder":
                nxt = _next_turn(rows, r)
                if nxt is not None:
                    out.append({"id": r["id"], "wrong": by_id[r["of"]], "fixed": nxt,
                                "said": f"(when {r.get('detail', 'the reminder went off')}) {nxt.get('request', '')}"})
    return out


def _next_turn(rows: list[dict], after: dict) -> dict | None:
    """The first tool turn within FOLLOW_WINDOW_S after a row (times are to the minute)."""
    from .feedback import stamp_epoch
    at = stamp_epoch(after.get("time", ""))
    if at is None:
        return None
    for r in rows[rows.index(after) + 1:]:
        t = stamp_epoch(r.get("time", ""))
        if r.get("kind") or t is None:
            continue
        return r if t - at <= FOLLOW_WINDOW_S else None
    return None


def _calls(lesson: dict | None) -> str:
    """'home_control(entity_id=light.office_1, action=turn_on)'; or what it said without a tool."""
    if not lesson:
        return "nothing"
    parts = []
    for m in lesson.get("steps", []):
        for c in m.get("tool_calls") or []:
            fn = c.get("function", {})
            args = ", ".join(f"{k}={v}" for k, v in (fn.get("arguments") or {}).items())
            parts.append(f"{fn.get('name')}({args})")
    return "; ".join(parts) or f"no tool, answered: {str(lesson.get('answer', ''))[:160]}"


# ---------------------------------------------------------------- sleep: corrections -> lessons
FORMED = "tool_lessons.formed.json"
LESSON_PROMPT = """A home assistant handled a request, and the user then said something. Decide whether the user \
was saying it got the request wrong; if so, write the lesson it should remember, so it does it right next time.

Request: {request}
What it did: {did}
It answered: {answer}
The user then said: {said}
What it did after that: {fixed}

If the user was not saying it got something wrong (a thank-you, a new request, a question), reply with exactly:
NONE

Otherwise reply with exactly two lines and nothing else:
TOPIC: two to four words naming what the lesson is about
LESSON: one sentence in the third person about the user and the assistant, specific (name the devices, \
rooms or words involved), e.g. "When the user says 'the office lights' they mean every light in the Office \
(Office light and Office light 2), not just one."
"""


def _formed(home: Path) -> set[str]:
    try:
        return set(json.loads((Path(home) / FORMED).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def _parse(text: str) -> tuple[str, str] | None:
    topic = re.search(r"^\s*TOPIC:\s*(.+)$", text, re.M | re.I)
    lesson = re.search(r"^\s*LESSON:\s*(.+)$", text, re.M | re.I)
    if not topic or not lesson:
        return None
    t, s = topic.group(1).strip(" ."), lesson.group(1).strip()
    if not t or len(s) < 20 or "two to four words" in t.lower() or s.lower().startswith("one sentence"):
        return None                                   # it echoed the template
    return t[:60], s[:400]


def form(home: Path, store, chat, day: int) -> list[str]:
    """Sleep's lesson formation: each message after a tool turn, not yet read, that the teacher finds says the turn
    was wrong becomes a 'lesson/...' memory (the teacher writes it; the user's own words make it user-confirmed, and
    morning review shows it).
    `chat(messages) -> str` is the teacher. Returns the new memory ids."""
    from sleepai.memory.lint import lint_memory
    from sleepai.memory.store import Memory

    from .learning import slug
    done = _formed(home)
    made: list[str] = []
    for c in corrections(home):
        if c["id"] in done:
            continue
        done.add(c["id"])
        wrong = c["wrong"]
        prompt = LESSON_PROMPT.format(request=wrong.get("request", ""), did=_calls(wrong),
                                      answer=str(wrong.get("answer", ""))[:200], said=c["said"][:300],
                                      fixed=_calls(c["fixed"]) if c["fixed"] else "nothing yet")
        try:
            parsed = _parse(chat([{"role": "user", "content": prompt}]))
        except Exception as exc:                       # one lesson failing must not stop a sleep
            log.warning("could not write a lesson: %s", exc)
            continue
        if parsed is None:
            continue
        topic, sentence = parsed
        memory = Memory(key=f"lesson/{slug(topic)}", type="fact", summary=sentence, value=sentence,
                        strength="user-confirmed", sources=["tool-lesson", f"correction:{c['id']}"],
                        tags=["lesson"], created_day=day, last_verified_day=day)
        if lint_memory(memory):
            continue
        existing = store.active_by_key(memory.key)
        if existing is None:
            made.append(store.insert(memory).id)
        elif existing.summary != sentence:
            made.append(store.supersede(existing.id, memory).id)
    try:
        (Path(home) / FORMED).write_text(json.dumps(sorted(done)), encoding="utf-8")
    except OSError as exc:
        log.warning("could not note the formed lessons: %s", exc)
    return made


def summary(home: Path, last: int = 200) -> dict:
    """How tool turns have been going (for 'check your systems' and the dream report later)."""
    path = Path(home) / FILE
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-last:]
    except OSError:
        return {"lessons": 0}
    counts: dict[str, int] = {}
    corrected = 0
    for line in lines:
        try:
            lesson = json.loads(line)
        except ValueError:
            continue
        counts[lesson.get("outcome", "?")] = counts.get(lesson.get("outcome", "?"), 0) + 1
        corrected += bool(lesson.get("corrected"))
    return {"lessons": len(lines), "outcomes": counts, "needed_correcting": corrected}
