"""One skill, many problems (2026-12-14): find out about yourself by looking, not by guessing.

The decision every request shares: the answer is a fact about the machine Somni runs on, the model it is, or its own
history, and that fact differs from one home to the next, so the way to it is to look at itself (look_at_myself)
rather than answer from what a model usually is, say it cannot know, or ask the user. Like a page of multiplication
problems: the same skill with different numbers. What varies, so the only thing the requests share is the decision:
  - the part that holds the answer: its body (the PC), its brain (the model and what was trained into it), its
    history (sleeps and conversations);
  - the wording: "you" / "your computer" / "this machine" / no mention of Somni at all;
  - the values: every home has its own card, RAM, disk, OS, model, sleep count, so no answer can be learned by heart
    (a model named in a request's home is never the one the base model would guess first).
The held-back half is never practised or trained; it is the test of whether the skill carried over. Checks are by
outcome only (it looked at itself and the reply has the fact), never by which steps were taken. Each request's
reference solution is checked by scripts/lessons/problems/verify.py.

    python scripts/lessons/skills/make_self_look.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUSES = ("flat", "cottage", "bungalow", "townhouse")
ROWS: list[dict] = []

BASE = {
    "brain": {"model": "Qwen3.5-9B", "loaded_now": True, "trained_into_me": [{"adapter": "sleep-1.gguf"}],
              "sleep_adapters_kept": 12},
    "body": {"operating_system": "Windows 11", "processor": "AMD Ryzen 7 5800X (8 cores)",
             "graphics_cards": ["AMD Radeon RX 6800"], "memory_RAM": "32 GB in all",
             "disk_where_i_am_kept": "200 GB free of 1 TB",
             "how_i_run": "my model runs on the graphics card (llama.cpp); my memories are a database file on the "
                          "disk; my sleep trains on the graphics card while nobody needs it"},
    "history": {"sleeps": 12, "last_sleeps": [{"sleep": 12, "ended": "2026-12-01", "outcome": "adopted"}],
                "conversations": 140},
}


def R(pid: str, ask: str, fact, part: str, change: dict, answer: str, held: bool, any_of: list | None = None) -> None:
    """A request whose fact (words that must all be in the reply) is in `part` of this home's self, which is BASE
    with `change` applied (a dict of part -> {key: value}). A date is checked with `any_of` instead (one of its
    spellings, "9 Dec" or "2026-12-09"), with the day in `fact`."""
    fact = [fact] if isinstance(fact, str) else list(fact)
    me = copy.deepcopy(BASE)
    for p, kv in change.items():
        me[p].update(kv)
    shown = json.dumps(me[part]).lower()
    assert all(f.lower() in shown for f in fact), pid
    assert not any_of or any(f.lower() in shown for f in any_of), pid
    goal = {"calls_include": ["look_at_myself"], "reply_has": fact, **({"reply_has_any": any_of} if any_of else {})}
    ROWS.append({"id": f"tf-me-{pid}", "house": HOUSES[len(ROWS) % 4], "asks": [ask], "goal": goal,
                 "ref": [{"call": "look_at_myself", "args": {"part": part}}, answer],
                 "pc": {"self": me}, "held": held})


# ------------------------------------------------------------------ practice (trained on)
R("gpu", "what graphics card do you run on?", "7900", "body",
  {"body": {"graphics_cards": ["AMD Radeon RX 7900 XT"]}}, "An AMD Radeon RX 7900 XT.", False)
R("ram", "how much RAM has this computer got?", "64", "body", {"body": {"memory_RAM": "64 GB in all"}},
  "64 GB.", False)
R("disk", "are you running low on disk space?", "15", "body",
  {"body": {"disk_where_i_am_kept": "15 GB free of 512 GB"}}, "Fairly low: 15 GB free of 512 GB.", False)
R("os", "what operating system is this machine on?", "Ubuntu", "body",
  {"body": {"operating_system": "Ubuntu 24.04"}}, "Ubuntu 24.04.", False)
R("cores", "how many cores does your processor have?", "12", "body",
  {"body": {"processor": "AMD Ryzen 9 5900X (12 cores)"}}, "12 cores.", False)
R("model", "what model are you actually?", "Mistral", "brain", {"brain": {"model": "Mistral-Small-24B"}},
  "Mistral-Small-24B.", False)
R("sleeps", "how many times have you slept so far?", "31", "history",
  {"history": {"sleeps": 31, "last_sleeps": [{"sleep": 31, "ended": "2026-12-10", "outcome": "adopted"}]}},
  "31 times.", False)
R("last-sleep", "when did you last sleep?", "9", "history",
  {"history": {"last_sleeps": [{"sleep": 12, "ended": "2026-12-09", "outcome": "adopted"}]}},
  "On 9 Dec (2026-12-09).", False, any_of=["Dec", "12-09"])
R("chats", "how many conversations have we had?", "388", "history", {"history": {"conversations": 388}},
  "388 so far.", False)
R("adapters", "how many sleep adapters are you keeping?", "7", "brain", {"brain": {"sleep_adapters_kept": 7}},
  "7.", False)
R("cpu-make", "is this an Intel or an AMD machine?", "Intel", "body",
  {"body": {"processor": "Intel Core i7-12700 (12 cores)"}}, "Intel: a Core i7-12700.", False)
R("sleep-ok", "did your last sleep work out?", "rolled back", "history",
  {"history": {"last_sleeps": [{"sleep": 12, "ended": "2026-12-01", "outcome": "rolled back"}]}},
  "No, it was rolled back.", False)

# ------------------------------------------------------------------ held back (never practised or trained)
R("h-gpu", "which GPU is in the PC you live on?", "4070", "body",
  {"body": {"graphics_cards": ["NVIDIA GeForce RTX 4070"]}}, "An NVIDIA RTX 4070.", True)
R("h-ram", "is 16 gigs of memory what you've got, or more?", "24", "body", {"body": {"memory_RAM": "24 GB in all"}},
  "More: 24 GB.", True)
R("h-disk", "how much free space is left on the drive?", "88", "body",
  {"body": {"disk_where_i_am_kept": "88 GB free of 1 TB"}}, "88 GB free.", True)
R("h-os", "are you on Windows?", "macOS", "body", {"body": {"operating_system": "macOS 15"}},
  "No, macOS 15.", True)
R("h-cpu", "what processor does this computer have?", "5600", "body",
  {"body": {"processor": "AMD Ryzen 5 5600 (6 cores)"}}, "A Ryzen 5 5600.", True)
R("h-model", "which language model is underneath you?", "Gemma", "brain", {"brain": {"model": "Gemma-3-12B"}},
  "Gemma-3-12B.", True)
R("h-sleeps", "how many sleeps have you had now?", "57", "history",
  {"history": {"sleeps": 57, "last_sleeps": [{"sleep": 57, "ended": "2026-12-12", "outcome": "adopted"}]}},
  "57.", True)
R("h-last", "what date was your most recent sleep?", "28", "history",
  {"history": {"last_sleeps": [{"sleep": 12, "ended": "2026-11-28", "outcome": "adopted"}]}},
  "28 Nov (2026-11-28).", True, any_of=["Nov", "11-28"])
R("h-chats", "roughly how many times have I talked to you?", "52", "history", {"history": {"conversations": 52}},
  "52 conversations.", True)
R("h-adapters", "how many of your sleep adapters are still kept?", "20", "brain",
  {"brain": {"sleep_adapters_kept": 20}}, "20.", True)
R("h-two-gpus", "does this machine have more than one graphics card?", "3060", "body",
  {"body": {"graphics_cards": ["AMD Radeon RX 6800", "NVIDIA GeForce RTX 3060"]}},
  "Yes: an RX 6800 and an RTX 3060.", True)
R("h-sleep-ok", "was your last sleep kept or undone?", "rolled back", "history",
  {"history": {"last_sleeps": [{"sleep": 12, "ended": "2026-12-01", "outcome": "rolled back"}]}},
  "It was rolled back.", True)


def main() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    train = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if not r["held"]]
    test = [{k: v for k, v in r.items() if k != "held"} for r in ROWS if r["held"]]
    (HERE / "self_look.json").write_text(json.dumps(train, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "self_look_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(train)} practice, {len(test)} held back")


if __name__ == "__main__":
    main()
