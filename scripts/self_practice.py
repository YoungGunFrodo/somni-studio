"""Self-practice: Somni practises a skill beyond the lessons it was given, and asks the teacher only for what it
cannot do alone.

The user (2026-11-30): a teacher caps a learner at the teacher's level; learning should have no such limit. A
learner can pass its teacher wherever the world can say "that worked": it tries, keeps what worked, and learns from
that, not from copies of the teacher's answers. Here the world is the simulated house (scripts/teach.py houses),
and "worked" is the lesson's goal (how the house and the schedule end up, what the reply says).

  1. Somni writes its own variations of every lesson request (the base model on its own llama-server: other ways
     the same person might say exactly the same thing). A variation is kept only if it keeps the request's numbers
     and the names of the devices it mentions, is not a request of a test set or an exam (nor nearly one: the exam
     stays unseen), and is not one of the lessons' own.
  2. Each variation becomes a practice case with the lesson's house, history, faults, jobs and goal, and the model
     (with the standing adapter, as Studio runs) tries it several times at different temperatures
     (practice.collect_cases: the real assistant in the simulated house).
  3. The tries that reached the goal are kept as training turns (data/sim/practice/turns-self-<skill>.json; train
     with practice.py train --turns ... self-<skill>): what Somni found by itself.
  4. A variation no try solved goes to the teacher's inbox (data/home/teach/inbox/), with what Somni did, for the
     teacher to answer with a lesson (which must pass scripts/curriculum.py).

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/self_practice.py <skill> [--n 3] [--tries 4]
        [--extra-lora <standing adapter>] [--night-lora <routed adapters>]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(STUDIO / "scripts"), str(STUDIO)]

import curriculum  # noqa: E402
import exam  # noqa: E402
import teach  # noqa: E402

SELF = STUDIO / "data" / "home" / "teach" / "self"
INBOX = STUDIO / "data" / "home" / "teach" / "inbox"
REWORD_PORT = 8095                               # beside Studio (8091) and the practice engine (8094)
REWORD_PROMPT = """A person said this to their home assistant:
"{ask}"
Write {n} other ways the same person might say exactly the same request: the same meaning, the same rooms, devices,
names, times and amounts, in different words. One per line, no numbering, no quotes, nothing else."""
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9", "ten": "10", "fifteen": "15", "twenty": "20", "thirty": "30",
                "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90", "half": "30", "noon": "12",
                "quarter": "15"}
GENERIC = {"light", "lights", "lamp", "lamps", "the", "room", "2", "1"}
MIN_WORDS, MAX_WORDS = 2, 30


def parse_variants(text: str) -> list[str]:
    """The model's lines, numbering, bullets and quotes taken off."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"“”\'').strip()
        if line:
            out.append(line)
    return out


def numbers(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {NUMBER_WORDS.get(w, w) for w in words if w.isdigit() or w in NUMBER_WORDS}


def device_words(house: str) -> set[str]:
    """The words of the house's device names that tell one device from another ("patio", "snug", "reading")."""
    rooms = teach.HOUSES.get(house, [])
    return {w for d in rooms for w in re.findall(r"[a-z]+", str(d[1]).lower()) + re.findall(r"[a-z]+", str(d[2]).lower())
            } - GENERIC


def goal_words(goal: dict) -> set[str]:
    """The words a lesson's goal looks for in what ends up scheduled (a reminder's "tomatoes", "insurance")."""
    jobs = [goal.get("job")] if isinstance(goal.get("job"), dict) else []
    return {w for j in jobs for w in re.findall(r"[a-z]+", str(j.get("word", "")).lower())}


def keeps_meaning(original: str, variant: str, house: str, goal: dict | None = None) -> bool:
    """The variation keeps the request's numbers, the device names it mentions, and the words its goal looks for (a
    reworded "turn off the patio light in 10 minutes" that lost "patio" or "10" asks for something else; 2026-11-30,
    "water the tomatoes" became "water the plants" and the goal, a reminder about tomatoes, could not be met)."""
    n = len(variant.split())
    if not MIN_WORDS <= n <= MAX_WORDS:
        return False
    if not numbers(original) <= numbers(variant):
        return False
    said = set(re.findall(r"[a-z]+", original.lower()))
    want = said & (device_words(house) | goal_words(goal or {}))
    return want <= set(re.findall(r"[a-z]+", variant.lower()))


def kept_variants(row: dict, written: list[str], seen: set[str], unseen: list[str]) -> list[str]:
    """The variations of one lesson that are kept (see the module docstring); seen: every request already used
    (lessons, tests, earlier variations), lower-cased; unseen: the exam requests, which nothing may come near."""
    out = []
    original = row["asks"][0]
    for v in written:
        key = v.lower().strip()
        if key in seen or not keeps_meaning(original, v, row.get("house", "teach"), row.get("goal")):
            continue
        if any(curriculum.overlap(v, u) >= curriculum.NEAR for u in unseen):
            continue
        seen.add(key)
        out.append(v)
    return out


def cases_for(row: dict, variants: list[str]) -> list[dict]:
    """Practice cases: the lesson with its requests replaced by the variations (same house, history, goal)."""
    copy = {k: v for k, v in row.items() if k not in ("steps", "did", "form")}
    copy["asks"] = variants
    copy.setdefault("house", "teach")
    cases = exam.cases_of([copy])
    for c, v in zip(cases, variants):
        c["id"] = f"{row['id']}~{variants.index(v) + 1}"
        c["lesson"], c["original"] = row["id"], row["asks"][0]
    return cases


def inbox_entry(skill: str, case: dict, tries: list[dict]) -> dict:
    """What the teacher is asked: the request Somni could not do, the lesson it came from, and what it did."""
    return {"skill": skill, "lesson": case["lesson"], "ask": case["ask"], "original": case["original"],
            "house": case.get("house"), "tried": [{"reply": t.get("reply"), "calls": t.get("calls")} for t in tries],
            "filed": dt.datetime.now().isoformat(timespec="minutes"), "status": "open"}


# ---------------------------------------------------------------------------------------------- the model's side
def base_gguf() -> Path:
    """The home's own base model (its config.json), as Studio runs it. 2026-11-30: the first of the folder's Q8_0
    files was taken, and that was Qwen3-1.7B (the 4B and 8B sit beside it), so the first variations were written by
    the 1.7B."""
    from somni_studio.somni.home import HomePaths, base_model
    base = str(base_model(HomePaths(STUDIO / "data" / "home")))
    # an id ("Qwen/Qwen3-4B-Instruct-2507") or a hub snapshot (...\models--Qwen--Qwen3-4B-Instruct-2507\snapshots\<hash>)
    hub = re.search(r"models--[^\\/]+?--([^\\/]+)", base)
    name = hub.group(1) if hub else Path(base).name
    path = STUDIO / "data" / "models" / "gguf" / f"{name}-Q8_0.gguf"
    if not path.exists():
        raise SystemExit(f"no {path.name} in data/models/gguf")
    return path


def write_variants(rows: list[dict], n: int) -> dict[str, list[str]]:
    """{lesson id: the variations the base model wrote}, on its own llama-server."""
    from somni_studio.engine import llama
    server = llama.LlamaServer(llama.server_exe(SOMNI), base_gguf(), [], port=REWORD_PORT,
                               log_path=STUDIO / "data" / "sim" / "self-practice-reword.log")
    server.start()
    out = {}
    try:
        for row in rows:
            body = {"messages": [{"role": "user", "content": REWORD_PROMPT.format(ask=row["asks"][0], n=n)}],
                    "temperature": 0.9, "max_tokens": 60 * n}
            req = urllib.request.Request(server.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - the local server
                text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
            out[row["id"]] = parse_variants(text)[:n * 2]
    finally:
        server.stop()
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("skill")
    p.add_argument("--n", type=int, default=3, help="variations written per lesson")
    p.add_argument("--tries", type=int, default=4)
    p.add_argument("--extra-lora", nargs="*", default=[])
    p.add_argument("--night-lora", nargs="*", default=[])
    p.add_argument("--no-standing", action="store_true")
    args = p.parse_args()
    import practice
    rows = json.loads((curriculum.SKILLS / f"{args.skill}.json").read_text(encoding="utf-8"))
    t0 = time.time()
    written = write_variants(rows, args.n)
    seen = {a.lower().strip() for r in rows for a in r["asks"]}
    seen |= {c["ask"].lower().strip() for c in practice.CASES + practice.CASES_B + practice.CASES_C}
    unseen = sorted(teach.exam_asks())
    cases, kept = [], {}
    for row in rows:
        kept[row["id"]] = kept_variants(row, written.get(row["id"], []), seen, unseen)
        if kept[row["id"]]:
            cases += cases_for(row, kept[row["id"]])
    SELF.mkdir(parents=True, exist_ok=True)
    (SELF / f"{args.skill}-variants.json").write_text(json.dumps({"written": written, "kept": kept}, indent=1,
                                                                 ensure_ascii=False), encoding="utf-8")
    n_written = sum(len(v) for v in written.values())
    print(f"[self] {args.skill}: {n_written} variations written, {len(cases)} kept ({time.time() - t0:.0f} s)",
          flush=True)
    tries = [dict(c, try_no=i, temp=practice.TEMPS[i % len(practice.TEMPS)]) for c in cases for i in range(args.tries)]
    args.coach, args.label = True, f"self-{args.skill}"
    turns, summary = practice.collect_cases(args, tries, teach.make_house)
    practice.OUT.mkdir(parents=True, exist_ok=True)
    (practice.OUT / f"turns-self-{args.skill}.json").write_text(json.dumps(turns, indent=1, default=str),
                                                                encoding="utf-8")
    by: dict[str, list[dict]] = {}
    for t in turns:
        by.setdefault(t["id"], []).append(t)
    solved = [k for k, v in by.items() if any(t["passed"] for t in v)]
    greedy = sum(1 for v in by.values() for t in v if t["try"] == 0 and t["passed"])
    stuck = [c for c in cases if c["id"] not in solved]
    if stuck:
        INBOX.mkdir(parents=True, exist_ok=True)
        f = INBOX / f"{dt.date.today():%Y-%m-%d}-{args.skill}.json"
        f.write_text(json.dumps([inbox_entry(args.skill, c, by.get(c["id"], [])) for c in stuck], indent=1,
                                ensure_ascii=False, default=str), encoding="utf-8")
        print(f"[self] {len(stuck)} for the teacher -> {f}", flush=True)
    print(f"[self] {args.skill}: solved by itself {len(solved)}/{len(by)} (first try {greedy}); "
          f"{summary['passed']}/{summary['total']} tries passed in {summary['seconds']} s", flush=True)
    print(f"[self] turns -> {practice.OUT / f'turns-self-{args.skill}.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
