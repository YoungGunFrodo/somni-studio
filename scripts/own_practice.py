"""Own practice (2026-12-09): Somni solves problems its own way, and only what the world confirms is learned.

Why: the first sleep's lessons (scripts/lessons/first_sleep) were the teacher's moves, the teacher's thoughts and the
teacher's replies, from 33 templates. Trained on them the model learned the templates and the teacher's phrasing,
not the methods (the base scored 35 on the first-sleep exam, the trained layer 40; multistep fell 26 -> 13), and the
user asked (2026-12-09) for lessons that build on how the model itself thinks instead of forcing another mind's way
on it. So the teacher's part here is only what a teacher can give without thinking for the learner:

  - problems: a situation (its folder, memories, self, web pages, tools that fail, a broken machine, a house) and a
    request, in scripts/lessons/problems/*.json, the exam format (no steps, no thoughts, no replies);
  - checks: what must be true at the end (scripts/teach.py goal_of: files, calls, the house, memories, the reply).

The model (thinking on, as live Studio) tries each problem: first greedy, then sampled at rising temperatures, only
for the ones not solved yet. A try that reaches the goal is kept with the model's OWN thoughts, calls and reply
(practice.patch_backend keeps the thought of every step). Those become the night's training (practice.py train
--turns own-<name> --format think): the model's own best behaviour, selected by outcome (rejection sampling), so
the style it learns is its own. Problems no try solved are listed for the teacher (a problem may be broken, or need
an easier step before it); the teacher answers with problems, never with worked reasoning.

Kept only when the reply went out as the model wrote it, with the thought that led to it (a reply rewritten after
a check would pair a thought with words it did not lead to).

Two ways to practise (2026-12-10 review: a model trained to think its own way may get worse when made to fit labels
into its thinking, and forcing them is the "thinking my way" the user does not want):
  free     (default) nothing shown, nothing required of the thinking: what is kept is decided by the outcome alone.
           The structure that must hold for any model is in the checks: long tasks keep a progress file the checks
           read, and a reply that claims what did not happen fails.
  labels   --format-note shows the thinking standard while practising, --require-labels keeps only tries whose
           thoughts use its labels (Goal/Know/Missing/Next, Check before the reply).
scripts/first_sleep2.py --arm free|labels runs each under its own name, so the exam decides between them.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/own_practice.py --name fs2 [--lora a.gguf ...] [--base <snapshot>]
        [--problems f.json ...] [--temps 0 0.7 1.0] [--only id ...] [--limit N]

Resumable: every try is appended to data/sim/practice/own-<name>.partial.jsonl; a rerun skips the tries done.
Writes data/sim/practice/turns-own-<name>.json and data/home/teach/own/<name>-report.md, -unsolved.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ["SOMNI_THINKING"] = "1"                   # as live Studio (studio.json somni.thinking, since 12-05)
STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

import curriculum  # noqa: E402
import exam  # noqa: E402
import practice  # noqa: E402
import teach  # noqa: E402

PROBLEMS = STUDIO / "scripts" / "lessons" / "problems"
OWN = STUDIO / "data" / "home" / "teach" / "own"
HOME = STUDIO / "data" / "sim" / "first-sleep-home"
TEMPS = (0.0, 0.7, 1.0)
# The thinking standard (docs/somni-thinking.md), shown beside the request while practising (--format-note) and
# taken out of everything kept: the format is Somni's, the words are the model's.
FORMAT_NOTE = (
    "(How I think, for every step: in my thinking, before each tool call or reply, I write four short lines. "
    "Goal: what the person actually needs. Know: what I have confirmed so far, from tool results or what they said, "
    "never assumed (a failed call counts as failed). Missing: what I still need, or nothing. Next: the one step that "
    "gets it, and why. Before my reply I write Check: does everything I am about to say match what happened; did "
    "anything fail or stay undone. A plain question needs only Goal and the answer, no tool. A task of many steps: "
    "I write the plan to a progress file first, tick each step off as I do it, and re-read it when unsure.)")
FORMAT_RE = re.compile(r"^\s*(goal|know|missing|next|check)\s*:", re.I | re.M)
LEAK = re.compile(r"four (short )?lines|how i think|practice note|thinking format|format note|in the format|"
                  r"the format (says|asks|wants)|(note|instructions?) (says|tells me) to (write|think)", re.I)
BASE = None                                       # the home's own base (lab.paths.base) unless --base names one


def load_problems(files: list[Path]) -> list[dict]:
    """Every problem row, checked: known goal and pc keys, unique ids and asks, nothing near an exam request."""
    import sandbox
    rows = [r for f in files for r in json.loads(f.read_text(encoding="utf-8"))]
    unseen = sorted(teach.exam_asks())
    ids, asks, bad = set(), set(), []
    for r in rows:
        teach.goal_of(r["goal"])                       # raises on an unknown key
        if set(r.get("pc") or {}) - sandbox.PC_KEYS:
            bad.append(f"{r['id']}: pc keys {sorted(set(r['pc']) - sandbox.PC_KEYS)}")
        if r.get("house") not in (*teach.HOUSES, "teach"):     # an exam house (or none: exam.cases_of's farmhouse)
            bad.append(f"{r['id']}: house {r.get('house')!r} is not a lesson house")
        if r["id"] in ids:
            bad.append(f"{r['id']}: id twice")
        ids.add(r["id"])
        for a in r["asks"]:
            key = a.lower().strip()
            if key in asks and not r.get("pc"):         # the same words in another world is another problem
                bad.append(f"{r['id']}: ask twice {a!r}")
            asks.add(key)
            near = next((u for u in unseen if curriculum.overlap(a, u) >= curriculum.NEAR), None)
            if near:
                bad.append(f"{r['id']}: {a!r} is near the exam's {near!r}")
    if bad:
        raise SystemExit("problems refused:\n  " + "\n  ".join(bad))
    return rows


def area(cid: str) -> str:
    return cid.split("-")[0]


def keep(t: dict) -> tuple[bool, str]:
    """A passed try is a lesson only if it is the model's own from start to end."""
    if not t["passed"]:
        return False, "goal not reached"
    lesson = t.get("lesson") or []
    last = lesson[-1] if lesson else {}
    if last.get("role") != "assistant" or not str(last.get("content") or "").strip():
        return False, "no reply"
    if THINKS["on"] and not last.get("reasoning_content"):
        return False, "reply rewritten (not the model's own words after its thought)"
    if any(LEAK.search(str(m.get("reasoning_content") or "")) for m in lesson) and FORMAT["on"]:
        return False, "a thought that talks about the practice note"
    if t.get("note") and any(HINT_LEAK.search(str(m.get("reasoning_content") or "")) for m in lesson):
        return False, "a thought that talks about the hint"
    if FORMAT["labels"]:
        thoughts = [str(m.get("reasoning_content") or "") for m in lesson if m.get("role") == "assistant"]
        if any(not thought.strip() for thought in thoughts):
            return False, "a step without a thought"
        if any(len(set(x.lower() for x in FORMAT_RE.findall(thought))) < 2 for thought in thoughts):
            return False, "a thought not in the format"
        if not re.search(r"^\s*check\s*:", thoughts[-1], re.I | re.M) and len(lesson) > 2:
            return False, "no Check before the reply"
    return True, ""


FORMAT = {"on": False, "labels": False}    # the note shown; its labels required
THINKS = {"on": True}                      # the model has a thinking mode (model_profile): its replies come with one


NOTES: dict[str, str] = {}                 # a note for one problem's next try (feedback, a reference), by case id
CURRENT = {"id": ""}                       # the case being tried (set as its house is built)
# A thought that talks about the note would be trained without the note there: it is dropped.
HINT_LEAK = re.compile(r"last time|previous (try|attempt)|tried this (request )?before|went wrong (last|before)|"
                       r"a way that worked|worked (for this|before)|the (hint|reference|note)", re.I)


def install_notes() -> None:
    """The practice notes beside the request (the thinking standard with --format-note, a problem's own NOTES),
    all taken out of what is recorded (practice.uncoached): what is trained is the model doing it unprompted."""
    from somni_studio.engine import agent
    plain_context, plain_uncoached = agent.context_message, practice.uncoached

    def context_message(context, states=(), notes=()):
        extra = ([FORMAT_NOTE] if FORMAT["on"] else []) + \
            ([NOTES[CURRENT["id"]]] if CURRENT["id"] in NOTES else [])
        return plain_context(context, states, list(notes) + extra)
    agent.context_message = context_message

    def uncoached(messages):
        out = plain_uncoached(messages)
        shown = [FORMAT_NOTE] + list(NOTES.values())
        for m in out:
            if isinstance(m.get("content"), str):
                for note in shown:
                    m["content"] = m["content"].replace("\n\n" + note, "").replace(note, "")
        return [m for m in out if not (m.get("role") == "system" and not m.get("content"))]
    practice.uncoached = uncoached


def show_format_note() -> None:
    FORMAT["on"] = True


def make_house(case):
    """teach.make_house, noting which case is being tried (its note, if it has one)."""
    CURRENT["id"] = case["id"]
    return teach.make_house(case)


def feedback_note(parts: list[str]) -> str:
    """Option 3 (2026-12-10): what went wrong on its own earlier try, as a person would say it (teach.FEEDBACK:
    the outcome, never the method or the answer)."""
    return ("(My own thought: I tried this request before and it went wrong: " + "; ".join(parts) +
            ". This time I need to get every part of it right.)")


def reference_note(ref: list) -> str:
    """The user's nudge (2026-12-10): when the model cannot find a way at all, the calls of the reference solution
    that proved the problem solvable, as a way that worked; its thinking, and the try, are still its own."""
    steps = []
    for st in ref:
        if isinstance(st, dict) and "call" in st:
            args = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in (st.get("args") or {}).items()
                             if k not in ("text", "code"))
            steps.append(f"{st['call']}({args})")
        elif isinstance(st, str):
            steps.append("reply")
    return "(My own thought: a way that worked for a request like this before: " + " -> ".join(steps) + ".)"


def run_chunk(args, chunk: list[dict]) -> list[dict]:
    """One chunk through the model server. Any failure to start it stops the run, never a retry (2026-12-10: a
    "device lost" between chunks was retried, and an hour later training crashed the card off the bus). The
    partial file keeps every chunk done, so a rerun, once the user has checked the PC, goes on from here."""
    from somni_studio.engine import llama
    try:
        got, _summary = practice.collect_cases(args, chunk, make_house)
    except llama.LlamaUnavailable as e:
        log = Path(str(e).rsplit("see ", 1)[-1].strip()) if "see " in str(e) else None
        tail = log.read_bytes()[-20000:].decode("utf-8", "replace") if log and log.exists() else ""
        if "DeviceLost" in tail or "device lost" in tail.lower():
            # the chains stop everything on this line (a driver fault, never retried: see above)
            print("[own] DRIVER: the graphics card reported device lost; stop all GPU work", flush=True)
        raise
    return got


def report(name: str, rows: list[dict], turns: list[dict], seconds: float) -> str:
    by: dict[str, list[dict]] = {}
    for t in turns:
        by.setdefault(t["id"], []).append(t)
    cases = sorted(by)
    kept = {c for c in cases if any(t.get("kept") for t in by[c])}
    first = {c for c in cases if any(t.get("kept") and t["try"] == 0 for t in by[c])}
    reasons: dict[str, int] = {}
    for t in turns:
        if t["passed"] and not t.get("kept"):
            reasons[t.get("dropped", "?")] = reasons.get(t.get("dropped", "?"), 0) + 1
    areas: dict[str, list[int]] = {}
    for c in cases:
        a = areas.setdefault(area(c), [0, 0, 0])
        a[0] += c in first
        a[1] += c in kept
        a[2] += 1
    lines = [f"# Own practice {name}", "", f"{dt.datetime.now():%Y-%m-%d %H:%M}, {len(rows)} problems, {len(cases)} "
             f"requests, {len(turns)} tries in {seconds / 3600:.1f} h", "",
             f"Solved its own way: **{len(kept)}/{len(cases)}** (first, greedy try: {len(first)})", "",
             f"Steps cut off by the token limit: {practice.STEP_STATS['cut']} of {practice.STEP_STATS['steps']} "
             f"(this run); largest prompt {practice.STEP_STATS['max_prompt']} tokens", "", "| area | first try | solved | requests |", "|---|---|---|---|"]
    lines += [f"| {a} | {f} | {k} | {n} |" for a, (f, k, n) in sorted(areas.items())]
    for kind in ("feedback", "ref"):
        tried = {t["id"] for t in turns if t.get("note") == kind}
        if tried:
            won = {t["id"] for t in turns if t.get("note") == kind and t.get("kept")}
            lines.append(f"\nWith {'feedback on its own try' if kind == 'feedback' else 'a reference nudge'}: "
                         f"{len(won)}/{len(tried)} of the ones it had not solved")
    if reasons:
        lines += ["", "Passed but not kept: " + ", ".join(f"{k} {v}" for k, v in reasons.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--problems", nargs="*", default=[])
    p.add_argument("--lora", nargs="*", default=[], help="adapters under it (none: the plain base, a new Somni)")
    p.add_argument("--base", default=BASE, help="the base model (a Hugging Face snapshot folder)")
    p.add_argument("--home", default=str(HOME), help="the practice home (no personal data)")
    p.add_argument("--temps", nargs="*", type=float, default=list(TEMPS))
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--limit", type=int, default=0, help="only the first N requests (a quick check)")
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--format-note", action="store_true",
                   help="show the thinking standard while practising (taken out of what is trained)")
    p.add_argument("--require-labels", action="store_true",
                   help="keep only tries whose thoughts use the standard's labels (with --format-note)")
    p.add_argument("--all-tries", action="store_true",
                   help="try every case in every round, solved or not (a reliability measure, not practice)")
    p.add_argument("--feedback", action="store_true",
                   help="then a round for the unsolved: what went wrong on its greedy try shown as its own thought")
    p.add_argument("--nudge-ref", action="store_true",
                   help="then a round for the still unsolved long tasks: the reference solution's calls shown")
    p.add_argument("--rounds", type=int, default=0,
                   help="tool rounds a request may take while practising (live: agent.GOAL_ROUNDS, 8); long tasks")
    p.add_argument("--minutes", type=float, default=0, help="and minutes (live: agent.GOAL_TIME_S, 4)")
    p.add_argument("--repeat-guard", action="store_true",
                   help="refuse near-repeat calls as live chat does (agent.REPEAT_GUARD); off by default until its "
                        "effect on the nightly tests is measured, so tonight's scores compare with the floor")
    args = p.parse_args()
    from somni_studio.lab import paths
    args.base = paths.base(args.base)
    if not (Path(args.home) / "config.json").exists():    # a new install has none yet: make it (no personal data)
        import practice_home
        practice_home.make(Path(args.home), paths.home_config().get("base_model", ""))
    from somni_studio.engine import agent
    if args.rounds:
        agent.GOAL_ROUNDS = args.rounds
    if args.minutes:
        agent.GOAL_TIME_S = args.minutes * 60
    agent.REPEAT_GUARD = args.repeat_guard
    install_notes()
    if args.format_note:
        show_format_note()
    FORMAT["labels"] = bool(args.require_labels)
    from somni_studio.engine import llama, model_profile
    THINKS["on"] = model_profile.of_tokenizer(llama.tokenizer(args.base)).thinks
    import sandbox
    sandbox.install()
    # No fast path: every turn is the model's own (a fast-path answer is not), and the fast path is how a lesson
    # turned the real lights on (2026-12-08). Routines (learned habits) skip the model too.
    from somni_studio.engine import providers
    providers.try_fast = lambda *a, **k: None
    providers.try_routine = lambda *a, **k: None
    files =[Path(f) for f in args.problems] or sorted(PROBLEMS.glob("*.json"))
    rows = load_problems(files)
    if args.only:
        rows = [r for r in rows if r["id"] in args.only]
    cases = exam.cases_of(rows)
    if args.limit:
        cases = cases[:args.limit]
    # chat_replay's arguments: the adapters given, nothing of the live home's (a first sleep starts from nothing)
    args.coach = False                                 # nothing said to it but what live Studio says
    args.extra_lora, args.night_lora, args.no_standing = list(args.lora), [], True
    args.label = f"own-{args.name}"
    partial = practice.OUT / f"own-{args.name}.partial.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(x) for x in partial.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if partial.exists() else []
    t0 = time.time()
    from somni_studio.engine import llama
    time.sleep(llama.SETTLE_S)       # a server from the step before this process may have just stopped
    plan = [(temp, None) for temp in args.temps]
    plan += [(0.0, "feedback")] if args.feedback else []
    plan += [(0.0, "ref")] if args.nudge_ref else []
    refs = {r["id"]: r.get("ref") for r in rows if r.get("ref")}
    # With --all-tries the plain sampled passes do not depend on each other, so they share model loads: one load per
    # --chunk tries, not one per pass (2026-12-14: 25 passes of 12 requests meant 25 server restarts, and a restart
    # is where "device lost" has struck, 12-10 and 12-14).
    merged = args.all_tries and len([k for _t, k in plan if k is None]) > 1
    if merged:
        tried = {(t["id"], t["try"]) for t in done}
        todo = [dict(c, try_no=n, temp=temp) for n, (temp, kind) in enumerate(plan) if kind is None
                for c in cases if (c["id"], n) not in tried]
        print(f"[own] {len(todo)} sampled tries to make, {args.chunk} per model load", flush=True)
        for i in range(0, len(todo), args.chunk):
            got = run_chunk(args, todo[i:i + args.chunk])
            with partial.open("a", encoding="utf-8") as f:
                for t in got:
                    ok, why = keep(t)
                    t["kept"] = ok
                    if t["passed"] and not ok:
                        t["dropped"] = why
                    f.write(json.dumps(t, default=str) + "\n")
            done += got
    for n, (temp, kind) in enumerate(plan):
        if merged and kind is None:
            continue
        solved = set() if args.all_tries else {t["id"] for t in done if t.get("kept")}
        tried = {t["id"] for t in done if t["try"] == n}
        todo = [dict(c, try_no=n, temp=temp) for c in cases if c["id"] not in solved and c["id"] not in tried]
        NOTES.clear()
        if kind == "feedback":
            first = {t["id"]: t for t in done if t["try"] == 0}
            for c in todo:
                parts = (first.get(c["id"]) or {}).get("failed_parts") or []
                if parts:
                    NOTES[c["id"]] = feedback_note(parts)
            todo = [c for c in todo if c["id"] in NOTES]
        elif kind == "ref":
            todo = [c for c in todo if refs.get(c["id"])]
            for c in todo:
                NOTES[c["id"]] = reference_note(refs[c["id"]])
        print(f"[own] round {n + 1}/{len(plan)} (temperature {temp}{', ' + kind if kind else ''}): "
              f"{len(todo)} to try", flush=True)
        for i in range(0, len(todo), args.chunk):
            got = run_chunk(args, todo[i:i + args.chunk])
            with partial.open("a", encoding="utf-8") as f:
                for t in got:
                    if kind:
                        t["note"] = kind
                    ok, why = keep(t)
                    t["kept"] = ok
                    if t["passed"] and not ok:
                        t["dropped"] = why
                    f.write(json.dumps(t, default=str) + "\n")
            done += got
            print(f"[own]   {min(i + args.chunk, len(todo))}/{len(todo)}: kept {sum(t['kept'] for t in got)}/"
                  f"{len(got)}; steps cut off so far {practice.STEP_STATS['cut']}/{practice.STEP_STATS['steps']} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    # The training file: every try (practice_examples learns the goal checks' right verdicts from failed tries
    # too), with a try that passed but is not the model's own marked as not passed, so it is never a lesson.
    turns = [dict(t, passed=bool(t.get("kept"))) for t in done]
    out = practice.OUT / f"turns-own-{args.name}.json"
    out.write_text(json.dumps(turns, indent=1, default=str), encoding="utf-8")
    OWN.mkdir(parents=True, exist_ok=True)
    text = report(args.name, rows, done, time.time() - t0)
    (OWN / f"{args.name}-report.md").write_text(text, encoding="utf-8")
    solved = {t["id"] for t in done if t.get("kept")}
    stuck = [{"id": c["id"], "ask": c["ask"],
              "tries": [{"temp": t["temp"], "passed": t["passed"], "reply": t["reply"], "calls": t["calls"]}
                        for t in done if t["id"] == c["id"]]}
             for c in cases if c["id"] not in solved]
    (OWN / f"{args.name}-unsolved.json").write_text(json.dumps(stuck, indent=1, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    print(text, flush=True)
    print(f"[own] turns -> {out}; unsolved {len(stuck)} -> {OWN / f'{args.name}-unsolved.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
