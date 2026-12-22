"""Simulated days through the skills loop (docs/skills-loop.md): the proof that the model learns skills.

The problem bank stands in for the user. Each simulated day:
  1. day      a handful of practice requests, each tried once (greedy) with the model as it is now
  2. night    the ones it failed, tried again (sampled, then with its own note on what went wrong) until one way works
  3. reward   every try of those requests into reward-weighted examples (scripts/reward_dataset.py); the day's wins
              keep a small weight so what it already does right is held
  4. train    one pass of the Vulkan trainer (-w log p), going on from the night before's adapter
  5. measure  the held-back requests (never practised), 5 sampled tries each, with the new adapter
The same steps as a real night (scripts/nightly_practice.py --failures), on made-up requests with real checks.
Passes when the held-back rate rises over the days and the "nothing is needed" requests do not fall.

Every GPU step runs through lab/jobs.run (stops for a game or data/PAUSE, goes on after). Resumable: each step's
result is kept in results-<name>.json and a rerun goes on from the first step not done.

    <somni>/.venv-gpu/Scripts/python.exe -u scripts/sim_days.py --name days1 --model <the model's .gguf>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDIO / "framework"), str(STUDIO / "scripts"), str(STUDIO)]

from somni_studio.lab import jobs, paths  # noqa: E402

HOME = STUDIO / "data" / "sim" / "first-sleep-home"
FOCUS = STUDIO / "scripts" / "lessons" / "focus"
TRAIN, TEST = FOCUS / "tools_first.json", FOCUS / "tools_first_test.json"
OUT = paths.TEACH / "simdays"


def tries_of(name: str) -> list[dict]:
    part = paths.PRACTICE / f"own-{name}.partial.jsonl"
    return [json.loads(x) for x in part.read_text(encoding="utf-8").splitlines() if x.strip()] if part.exists() else []


def kind(pid: str) -> str:
    """tool (a tool can do it), cannot (nothing can), plain (nothing is needed)."""
    return "cannot" if pid.startswith("tf-no-") else "plain" if pid.startswith("tf-plain-") else "tool"


def table(tries: list[dict]) -> dict:
    out = {}
    for k in ("tool", "cannot", "plain"):
        x = [t for t in tries if kind(t["id"]) == k]
        out[k] = [sum(bool(t["passed"]) for t in x), len(x)]
    out["all"] = [sum(bool(t["passed"]) for t in tries), len(tries)]
    out["used_a_tool"] = [sum(any(call_name(c) != "find_tools" for c in t.get("calls") or []) for t in tries),
                          len(tries)]
    return out


def call_name(c) -> str:
    """A try's call: saved as its tool's name (practice tries), or as {"name": ...}."""
    return c.get("name", "") if isinstance(c, dict) else str(c)


def rates(tries: list[dict]) -> dict:
    """Per request: [kept, tries]."""
    out: dict[str, list[int]] = {}
    for t in tries:
        x = out.setdefault(t["id"], [0, 0])
        x[0] += bool(t.get("kept"))
        x[1] += 1
    return out


def day_requests(ids: list[str], day: int, per_day: int, seed: int) -> list[str]:
    """The day's requests: a different handful each day, the same for a rerun."""
    return sorted(random.Random(seed * 1000 + day).sample(sorted(ids), min(per_day, len(ids))))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True, help="the base GGUF the trainer trains on (the one Somni runs)")
    p.add_argument("--base", default=None, help="the Hugging Face snapshot (tokenizer, template)")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--per-day", type=int, default=20)
    p.add_argument("--night-tries", type=int, default=3)
    p.add_argument("--test-tries", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ctx", type=int, default=3072,
                   help="trainer context: the working-memory view keeps examples under ~2.9K tokens (days1 skipped "
                        "14 of 34 examples at 2048)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--work", default=str(paths.work_dir("simdays")), help="trainer files")
    p.add_argument("--rounds", type=int, default=0,
                   help="rounds mode (2026-12-12): every practice request tried --round-tries times with the current "
                        "adapter, all tries reward-weighted, one pass, repeat on the same requests. What one-example "
                        "RL (Wang et al. 2025) and GRPO-vs-RFT comparisons show works: revisiting the same problems "
                        "with fresh tries from the updated model. 0: the days mode")
    p.add_argument("--round-tries", type=int, default=4)
    p.add_argument("--method", default="wins", choices=["wins", "reward"],
                   help="wins: expert iteration (WINS_RECIPE); reward: reward-weighted (collapsed the 9B on 12-12)")
    p.add_argument("--train-problems", default=str(TRAIN), help="practice requests (default: the focus set)")
    p.add_argument("--test-problems", default=str(TEST), help="held-back requests (never practised)")
    p.add_argument("--start-adapter", default="", help="the skills adapter learned so far (a curriculum: practice "
                   "and the 'before' test run with it, as on a real night after earlier skills were learned)")
    p.add_argument("--replay-tries", nargs="*", default=[], help="earlier skills' practice tries, replayed in the "
                   "wins training so the new adapter keeps them (the skill replay of real nights)")
    p.add_argument("--replay-problems", default="", help="the earlier skills' practice requests (their ids)")
    p.add_argument("--skip-pad", action="store_true", help="the trainer skips padding (verified equal first)")
    p.add_argument("--fwd-prompt", action="store_true", help="prompt-only pieces run forward only (verified equal first)")
    a = p.parse_args()
    base = paths.base(a.base)
    OUT.mkdir(parents=True, exist_ok=True)
    globals().update(TRAIN=Path(a.train_problems), TEST=Path(a.test_problems))   # one skill's set (lessons/skills/)
    results = OUT / f"results-{a.name}.json"
    r = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {"days": {}}
    r.update(model=a.model, base=base)

    def save():
        results.write_text(json.dumps(r, indent=1), encoding="utf-8")

    def practise(name: str, files: list[Path], temps: list[str], only: list[str], lora: list[str],
                 extra: list[str] = ()) -> list[dict]:
        jobs.run([paths.PY, "-u", "scripts/own_practice.py", "--name", name, "--temps", *temps, "--chunk", "40",
                  "--rounds", "8", "--minutes", "4", "--home", str(HOME), "--base", base,
                  "--lora", *lora, "--problems", *map(str, files), *(["--only", *only] if only else []), *extra],
                 OUT / f"{name}.log", cwd=STUDIO, mode="a")
        return tries_of(name)

    def measure(label: str, lora: list[str]) -> dict:
        name = f"{a.name}-{label}-test"
        got = practise(name, [TEST], ["0.7"] * a.test_tries, [], lora, ["--all-tries"])
        want = len(json.loads(TEST.read_text(encoding="utf-8"))) * a.test_tries
        if len(got) < want:
            raise SystemExit(f"[days] {label}: {len(got)} of {want} tries measured; run again to finish it")
        return table(got)

    if "before" not in r:
        r["before"] = measure("d0", [a.start_adapter] if a.start_adapter else [])
        save()
        print(f"[days] before: {json.dumps(r['before'])}", flush=True)
    train_ids = [x["id"] for x in json.loads(TRAIN.read_text(encoding="utf-8"))]
    adapter = ""
    if a.rounds:
        return rounds(a, r, save, practise, measure, base)
    for d in range(1, a.days + 1):
        day = r["days"].setdefault(str(d), {})
        if day.get("measured"):
            adapter = day["adapter"]
            continue
        lora = [adapter] if adapter else []
        ids = day_requests(train_ids, d, a.per_day, a.seed)
        if "failed" not in day:
            got = practise(f"{a.name}-d{d}-day", [TRAIN], ["0"], ids, lora)
            day["day"] = table([t for t in got if t["id"] in ids])
            day["failed"] = sorted({t["id"] for t in got if t["id"] in ids and not t.get("kept")})
            save()
        print(f"[days] day {d}: {len(ids) - len(day['failed'])}/{len(ids)} done right the first time", flush=True)
        if day["failed"] and "night" not in day:
            got = practise(f"{a.name}-d{d}-night", [TRAIN], ["0.7"] * a.night_tries, day["failed"], lora,
                           ["--feedback"])
            day["night"] = {"solved": sorted({t["id"] for t in got if t.get("kept")}), "tries": len(got)}
            save()
        work = Path(a.work) / a.name / f"d{d}"
        work.mkdir(parents=True, exist_ok=True)
        data = work / "reward.jsonl"
        if not data.exists():
            parts = [paths.PRACTICE / f"own-{a.name}-d{d}-{k}.partial.jsonl" for k in ("day", "night")]
            jobs.run([paths.PY, "-u", "scripts/reward_dataset.py", "--tries", *[str(x) for x in parts if x.exists()],
                      "--ids-from", str(TRAIN), "--out", str(data), "--base", base, "--anchor", "0.1"],
                     OUT / f"{a.name}-d{d}-reward.log", cwd=STUDIO)
        rows = [json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()]
        day["examples"] = {"up": sum(x["weight"] > 0 for x in rows), "down": sum(x["weight"] < 0 for x in rows)}
        new = work / "train" / "lora.gguf"
        if rows and not new.exists():
            jobs.wait_for_gpu()
            jobs.run([paths.PY, "-u", "scripts/vulkan/train_lora.py", "--model", a.model, "--data", str(data),
                      "--out", str(work / "train"), "--epochs", "1", "--lr", str(a.lr), "--val-split", "0", "--ctx", str(a.ctx),
                      *(["--from-adapter", adapter] if adapter else [])],
                     OUT / f"{a.name}-d{d}-train.log", cwd=STUDIO)
            if not new.exists():
                raise SystemExit(f"[days] day {d}: the trainer made no adapter (see {work / 'train' / 'train.log'})")
        day["adapter"] = str(new) if new.exists() else adapter
        save()
        day["test"] = measure(f"d{d}", [day["adapter"]] if day["adapter"] else [])
        day["measured"] = True
        adapter = day["adapter"]
        save()
        print(f"[days] day {d}: held back {r['before']['all']} -> {day['test']['all']} "
              f"(tool {day['test']['tool']}, plain {day['test']['plain']}, cannot {day['test']['cannot']})",
              flush=True)
    return 0


from skills_train import MAX_TOO_LONG, WINS_RECIPE, gated_adapter, gated_dpo, probe_validated  # noqa: E402,F401


MIN_COVERAGE = 0.5


def rounds(a, r, save, practise, measure, base) -> int:
    """Rounds on the same practice requests. Each round: every request --round-tries times (sampled) with the current
    adapter; those tries show what the last round's training did to the requests it trained on (did it take), then
    become this round's reward-weighted examples; one pass; the held-back test with the new adapter.
    With --start-adapter, round 1 practises with the skills learned so far, and the wins training (from the original
    model, as always) adds the earlier skills' tries (--replay-tries), so the new adapter holds both: the skill
    replay of real nights (scripts/skill_replay.py; Rolnick et al. 2019)."""
    adapter = getattr(a, "start_adapter", "") or ""
    ids_from = str(TRAIN)
    if getattr(a, "replay_problems", ""):
        merged = Path(a.work) / a.name / "ids.json"
        merged.parent.mkdir(parents=True, exist_ok=True)
        merged.write_text(json.dumps([{"id": x["id"]} for f in (TRAIN, Path(a.replay_problems))
                                      for x in json.loads(Path(f).read_text(encoding="utf-8"))]), encoding="utf-8")
        ids_from = str(merged)
    prev: dict | None = None
    for k in range(1, a.rounds + 1):
        rd = r.setdefault("rounds", {}).setdefault(str(k), {})
        if rd.get("measured"):
            adapter, prev = rd["adapter"], rd["rates"]
            continue
        lora = [adapter] if adapter else []
        name = f"{a.name}-r{k}"
        if "rates" not in rd:
            got = practise(name, [TRAIN], ["0.7"] * a.round_tries, [], lora, ["--all-tries"])
            rd["practice"], rd["rates"] = table(got), rates(got)
            save()
        if prev is not None:
            # Did it take: last round's mixed requests (the ones it trained on hardest), then and now.
            mixed = [i for i, (w, n) in prev.items() if 0 < w < n]
            before = sum(prev[i][0] for i in mixed), sum(prev[i][1] for i in mixed)
            now = sum(rd["rates"].get(i, [0, 0])[0] for i in mixed), sum(rd["rates"].get(i, [0, 0])[1] for i in mixed)
            rd["took"] = {"requests": len(mixed), "before": list(before), "now": list(now)}
            print(f"[days] round {k}: last round's mixed requests {before[0]}/{before[1]} -> {now[0]}/{now[1]}",
                  flush=True)
        if "retry" not in rd:
            # The night's retries of what it failed, as on real nights (nightly_practice.py failure_night): two
            # sampled tries, then one with its own note on what went wrong (left out of what is trained).
            unsolved = [i for i, (w, n) in rd["rates"].items() if w == 0]
            got = practise(f"{name}-retry", [TRAIN], ["0.7", "0.7"], unsolved, lora, ["--feedback"]) if unsolved else []
            rd["retry"] = {"tried": len(unsolved), "solved": len({t["id"] for t in got if t.get("kept")})}
            save()
            print(f"[days] round {k}: retries solved {rd['retry']['solved']} of {rd['retry']['tried']} requests it "
                  f"had failed every time", flush=True)
        mixed_now = sum(0 < w < n for w, n in rd["rates"].values())
        print(f"[days] round {k}: practice {rd['practice']['all']} ({mixed_now} requests mixed)", flush=True)
        work = Path(a.work) / a.name / f"r{k}"
        work.mkdir(parents=True, exist_ok=True)
        wins = getattr(a, "method", "reward") == "wins"
        if wins and "coverage" not in rd:
            # The new skill's own wins must cover enough of its practice requests: 2026-12-15, multi-step had
            # unaided wins on 3 of 12 (8 tries) and training on them taught those few tries' actions (run_check,
            # look_at_myself), held back 107 -> 60/300; find-the-note had 6 of 12 and carried over (+30). The number
            # and variety of distinct correct examples is what RFT gains follow (Yuan et al. 2023). MIN_COVERAGE is
            # my own number from those two runs.
            from reward_dataset import score as _score
            train_ids = {x["id"] for x in json.loads(TRAIN.read_text(encoding="utf-8"))}
            won = {t["id"] for f in (name, f"{name}-retry") for t in tries_of(f)
                   if t["id"] in train_ids and _score(t) == 1.0}
            rd["coverage"] = [len(won), len(train_ids)]
            save()
        if wins and rd["coverage"][0] < MIN_COVERAGE * rd["coverage"][1]:
            raise SystemExit(f"[days] round {k}: GATE unaided wins on only {rd['coverage'][0]} of "
                             f"{rd['coverage'][1]} practice requests (need {MIN_COVERAGE:.0%}): too few and too "
                             f"narrow to teach the skill; make the practice set easier or graded")
        if wins:        # every round's tries so far, newest first: the latest model's win is the one kept
            tries = [str(paths.PRACTICE / f"own-{a.name}-r{j}{s}.partial.jsonl") for j in range(k, 0, -1)
                     for s in ("-retry", "")] + list(getattr(a, "replay_tries", []) or [])
            wins_adapter, got = gated_adapter(jobs.run, paths.PY, work, tries, base, a.model, a.ctx, OUT, name,
                                              ids_from=ids_from, skip_pad=a.skip_pad,
                                              fwd_prompt=getattr(a, "fwd_prompt", False), probe_root=Path(a.work))
            rd.update(got)
            save()
            # Stage 2: learn from this round's failures (pairs from this round's tries: the latest model's own)
            this_round = [str(paths.PRACTICE / f"own-{name}{s}.partial.jsonl") for s in ("", "-retry")]
            new, got2 = gated_dpo(jobs.run, paths.PY, work, this_round, base, a.model, a.ctx, OUT, name,
                                  wins_adapter, ids_from=str(TRAIN))
            rd.update(got2)
            save()
            print(f"[days] round {k}: stage 2 (failures) {got2.get('stage2')} ({got2.get('pairs')} pairs)", flush=True)
        else:
            data = work / "reward.jsonl"
            if not data.exists():
                jobs.run([paths.PY, "-u", "scripts/reward_dataset.py", "--tries",
                          str(paths.PRACTICE / f"own-{name}.partial.jsonl"), "--ids-from", str(TRAIN),
                          "--out", str(data), "--base", base, "--ctx", str(a.ctx), "--anchor", "0.1",
                          "--anchor-steps", "1"], OUT / f"{name}-data.log", cwd=STUDIO)
            rows = [json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()]
            rd["examples"] = {"up": sum(x["weight"] > 0 for x in rows), "down": sum(x["weight"] < 0 for x in rows)}
            if not probe_validated(Path(a.work)):
                raise SystemExit(f"[days] round {k}: GATE the did-it-break probe is not validated yet")
            new = work / "train" / "lora.gguf"
            if rows and not new.exists():
                jobs.wait_for_gpu()
                jobs.run([paths.PY, "-u", "scripts/vulkan/train_lora.py", "--model", a.model, "--data", str(data),
                          "--out", str(work / "train"), "--val-split", "0", "--ctx", str(a.ctx), "--epochs", "1",
                          "--lr", str(a.lr), *(["--from-adapter", adapter] if adapter else []),
                          *(["--skip-pad"] if a.skip_pad else []),
                          *(["--fwd-prompt"] if getattr(a, "fwd_prompt", False) else [])],
                         OUT / f"{name}-train.log", cwd=STUDIO)
            if not new.exists():
                raise SystemExit(f"[days] round {k}: the trainer made no adapter")
            if rd.get("probe") != "PASS":
                text = jobs.run([paths.PY, "-u", "scripts/vulkan/probe_actions.py", "--lora", str(new)],
                                OUT / f"{name}-probe.log", cwd=STUDIO)
                rd["probe"] = "PASS" if "\nPASS" in text else "FAIL"
                save()
                if rd["probe"] != "PASS":
                    raise SystemExit(f"[days] round {k}: GATE the adapter changed behaviour in a broken way")
        rd["adapter"] = str(new)
        save()
        rd["test"] = measure(f"r{k}", [rd["adapter"]] if rd["adapter"] else [])
        rd["measured"] = True
        adapter, prev = rd["adapter"], rd["rates"]
        save()
        print(f"[days] round {k}: held back {r['before']['all']} -> {rd['test']['all']} (tool {rd['test']['tool']}, "
              f"plain {rd['test']['plain']}, cannot {rd['test']['cannot']}, used a tool {rd['test']['used_a_tool']})",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
