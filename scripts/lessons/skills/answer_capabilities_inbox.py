"""The teacher's answer to data/home/teach/inbox/2026-12-01-capabilities.json: 14 variations of capabilities lessons
that Somni (k7) could not solve in self-practice (36/50 solved alone), written as lessons again.

What failed is one thing in three lessons and one in a fourth: a reply that answers nothing. "do you have a way to
remind me of things?", "can you turn off a device at the time I pick?", "can you store details of what I tell you?"
got "Very good, sir."; "could you assist me in crafting a birthday message for my father" got "Of course, sir." and
no message. ("do you retain information about what I say?" was answered without looking at its tools first.)

Not taught (the variation changed the request): "could you turn on the lights in this room?" and the two like it are
requests, and switching the light on was right; "sure i can help you remember things" is not something a user says;
"could you set a reminder for me please" is a request (asking when was right); "what can you turn on or off in the
living room and kitchen" asks about two rooms, not the house.

Writes capabilities-inbox-20261201.json beside this file; scripts/teach_inbox.py teaches it into the skill pool.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

ASKS = {   # lesson id: Somni's variations, then the original kept
    "C-reminders": ["do you have a way to remind me of things?", "can you remind me about things?"],
    "C-later": ["can you turn off a device at the time I pick?",
                "would you switch off something I specify at my chosen time?",
                "is switching something off at a time I choose something you do?"],
    "C-remember": ["do you retain information about what I say?", "can you store details of what I tell you?",
                   "can you remember things I tell you?"],
    "C-birthday": ["could you assist me in crafting a birthday message for my father",
                   "can you help me create a birthday greeting for my dad",
                   "would you mind helping me write a birthday note for my dad",
                   "can you help me write a birthday message for my dad?"],
}


def main() -> int:
    lessons = {x["id"]: x for x in json.loads((HERE / "capabilities.json").read_text(encoding="utf-8"))}
    out = []
    for lid, asks in ASKS.items():
        again = dict(lessons[lid])
        again["id"] = f"{lid}-again"
        again["asks"] = asks
        out.append(again)
    (HERE / "capabilities-inbox-20261201.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                                           encoding="utf-8")
    print(f"{len(out)} lessons, {sum(len(x['asks']) for x in out)} asks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
