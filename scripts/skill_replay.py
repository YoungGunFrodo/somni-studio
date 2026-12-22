"""Skill replay: what the nightly skills training learns from, so a skill once learned is never dropped (2026-12-13).

Skills train from the original model every night (STaR / ReST^EM: continuing from last night's adapter compounds its
errors), so the night's data must hold every skill worth keeping, not only the newest wins. Capping the wins by count or
age would let old skills fade. This is experience replay for continual learning (Rolnick et al. 2019; for LLMs, SuRe
2025: replay with a small, well-chosen buffer is a strong guard against forgetting), with the buffer chosen by
COVERAGE: every skill Somni has ever shown keeps its newest wins, so the data grows with the number of distinct skills,
not with the number of nights. Somni's facts sleep does the same for memories (replay_coverage: every protected memory
one replay example every sleep).

A skill is read from the win itself, in code (no model call), from what it did:
  tools:<the tools it used, sorted>      e.g. tools:file_read, tools:home_control+reminder
  looked-then-answered                   looked up its tools, used none, answered (often "nothing can do that")
  answered                               no tool at all (a sum, a word, a thank-you)
Which wins: every skill first keeps its newest win (coverage: no skill is ever removed), then the rest of the budget
(BUDGET wins, about one night's training time) is filled round-robin across skills, newest first, one request each
(several wins per skill, so one wording does not stand for the whole skill). A newer win pushes out the oldest of its
skill. No published number exists for this budget: 48 is about what round 1 trained on (45 requests) in ~80 minutes.

    python scripts/skill_replay.py --store <home>/skills/replay.jsonl --tries <tries files, newest first>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

BUDGET = 48
DISCOVERY = {"find_tools"}            # looking up tools is how any tool is reached, not a skill of its own


def call_name(c) -> str:
    return c.get("name", "") if isinstance(c, dict) else str(c)


def skill_key(t: dict) -> str:
    calls = [call_name(c) for c in t.get("calls") or []]
    used = sorted({c for c in calls if c and c not in DISCOVERY})
    if used:
        return "tools:" + "+".join(used)
    return "looked-then-answered" if calls else "answered"


def read_tries(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def load(store: Path) -> list[dict]:
    return [json.loads(x) for x in store.read_text(encoding="utf-8").splitlines() if x.strip()] if store.exists() else []


def update(store: Path, tries_files: list[Path], budget: int = BUDGET) -> dict:
    """Merge the wins in `tries_files` (newest first) into the store. Returns {skill: wins kept} and what changed."""
    from reward_dataset import score
    entries = load(store)
    seen = {(e["id"], e["try"].get("try"), e.get("source")) for e in entries}
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    fresh = []
    for f in tries_files:
        for t in read_tries(Path(f)):
            if score(t) != 1.0 or not t.get("lesson"):
                continue                     # only the model's own, unaided, non-runaway wins (reward_dataset.score)
            k = (t["id"], t.get("try"), str(f))
            if k in seen:
                continue
            seen.add(k)
            fresh.append({"skill": skill_key(t), "id": t["id"], "added": now, "source": str(f), "try": t})
    # newest first per skill: this run's files in the order given, then what the store held (newest stored first)
    queues: dict[str, list[dict]] = {}
    for e in fresh + sorted(entries, key=lambda e: e["added"], reverse=True):
        q = queues.setdefault(e["skill"], [])
        if e["id"] not in {x["id"] for x in q}:             # one win per request within a skill
            q.append(e)
    kept = [q[0] for q in queues.values()]                   # coverage: every skill, whatever the budget
    depth = 1
    while len(kept) < budget and any(len(q) > depth for q in queues.values()):
        for q in queues.values():
            if len(q) > depth and len(kept) < budget:
                kept.append(q[depth])
        depth += 1
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("".join(json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in kept), encoding="utf-8")
    per: dict[str, int] = {}
    for e in kept:
        per[e["skill"]] = per.get(e["skill"], 0) + 1
    before = {e["skill"] for e in entries}
    return {"skills": dict(sorted(per.items())), "new_skills": sorted(set(per) - before), "wins": len(kept),
            "added": sum(e in kept for e in fresh)}


def write_tries(store: Path, out: Path) -> int:
    """The store as a tries file (.jsonl) for reward_dataset.py --mode wins (one win per request, every step)."""
    entries = load(store)
    out.write_text("".join(json.dumps(e["try"], ensure_ascii=False, default=str) + "\n" for e in entries),
                   encoding="utf-8")
    return len(entries)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True)
    p.add_argument("--tries", nargs="*", default=[], help="tries files, newest first")
    p.add_argument("--budget", type=int, default=BUDGET)
    p.add_argument("--out", default="", help="also write the store as a tries file here")
    a = p.parse_args(argv)
    rec = update(Path(a.store), [Path(x) for x in a.tries], a.budget)
    print(f"[replay] {rec['wins']} wins over {len(rec['skills'])} skills ({rec['added']} added; new skills: "
          f"{', '.join(rec['new_skills']) or 'none'})")
    for s, n in rec["skills"].items():
        print(f"  {s:40s} {n}")
    if a.out:
        write_tries(Path(a.store), Path(a.out))
    return 0


if __name__ == "__main__":
    import sys
    sys.path[:0] = [str(Path(__file__).resolve().parent)]
    raise SystemExit(main())


RETENTION_TOL = 0.10   # nats per answer token a skill may lose against the standing adapter (my choice: no published
                       # number; about a 10% drop in each token's probability)


def per_skill_logp(lp_out: Path, rows: list[dict], skill_of: dict[str, str]) -> dict[str, float]:
    """Mean log p per answer token, per skill, from llama-somni-logprob's output ({"i","logp","n"} per row)."""
    vals = {v["i"]: v for v in (json.loads(x) for x in lp_out.read_text(encoding="utf-8").splitlines() if x.strip())}
    tot: dict[str, list[float]] = {}
    for i, r in enumerate(rows):
        v = vals.get(i)
        if not v or v.get("logp") is None or not v.get("n"):
            continue
        t = tot.setdefault(skill_of.get(r.get("origin", ""), "?"), [0.0, 0])
        t[0] += v["logp"]
        t[1] += v["n"]
    return {s: lp / n for s, (lp, n) in sorted(tot.items()) if n}


def retention_verdict(new: dict[str, float], old: dict[str, float], tol: float = RETENTION_TOL) -> tuple[bool, str]:
    """Gate 5: no skill in the replay store got less likely under the new adapter than under the standing one by more
    than `tol` nats per token. Somni's facts sleep has the same guard for memories (its retention-floor gate)."""
    lost = [f"{s} {new[s]:+.3f} vs {old[s]:+.3f}" for s in old if s in new and new[s] < old[s] - tol]
    return not lost, ("skills kept" if not lost else "skills lost: " + "; ".join(lost))
