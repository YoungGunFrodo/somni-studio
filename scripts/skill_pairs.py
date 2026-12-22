"""Win/failure pairs from own practice: where a winning try and a failed try of the same request split.

The skills training (docs/reassessment-2026-12-11.md) learns from what went wrong as well as what went right: at the
first step where a win and a failure of the same request did something different (looked up a tool vs said "I
can't", used another tool), the win's step is preferred over the failure's, in the same context. Both steps are the
model's own words and thoughts; nothing is written for it. Rendered as the PyTorch trainer renders steps
(practice.lesson_steps, the model's own chat template), so any model works.

    python scripts/skill_pairs.py --tries own-focus1-base.partial.jsonl --ids-from TRAIN.json --out pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "framework"), str(ROOT / "scripts")]


def action(m: dict) -> str:
    """What a step did, without its wording: the calls made (name and arguments), or "reply"."""
    calls = m.get("tool_calls") or []
    if not calls:
        return "reply"
    return "|".join(c["function"]["name"] + json.dumps(c["function"]["arguments"], sort_keys=True)
                    if isinstance(c["function"]["arguments"], dict) else c["function"]["name"]
                    + str(c["function"]["arguments"]) for c in calls)


def tool_names(m: dict) -> str:
    return "|".join(c["function"]["name"] for c in m.get("tool_calls") or []) or "reply"


def steps(t: dict) -> list[dict]:
    """The try's own assistant steps, in order (as lesson_steps walks them)."""
    return [m for m in (t.get("lesson") or [])[1:] if m.get("role") == "assistant"]


def split(win: dict, fail: dict) -> int | None:
    """The first step where the two did something different, after doing the same things up to it; None if they
    never differ in what they did (the failure was in wording only) or one simply stopped earlier."""
    a, b = steps(win), steps(fail)
    for k in range(min(len(a), len(b))):
        if action(a[k]) != action(b[k]):
            # two replies differ only in words: not a choice of action
            return None if tool_names(a[k]) == tool_names(b[k]) == "reply" else k
    return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tries", required=True, help="own practice tries (.jsonl, one try a line)")
    p.add_argument("--ids-from", required=True, help="problems file: only these requests are used (never test ones)")
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="")
    p.add_argument("--per-request", type=int, default=4, help="at most this many pairs per request")
    a = p.parse_args()

    import practice
    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    practice.TRAIN_FORMAT["now"] = "auto"
    base = a.base or base_model(HomePaths(ROOT / "data" / "home"))
    tok = llama.tokenizer(base)
    ids = {x["id"] for x in json.loads(Path(a.ids_from).read_text(encoding="utf-8"))}
    tries = [json.loads(x) for x in Path(a.tries).read_text(encoding="utf-8").splitlines() if x.strip()]
    by: dict[str, list] = {}
    for t in tries:
        if t["id"] in ids and t.get("lesson"):
            by.setdefault(t["id"], []).append(t)
    out, why = [], Counter()
    for pid, ts in sorted(by.items()):
        wins = [t for t in ts if t["passed"]]
        fails = [t for t in ts if not t["passed"]]
        if not wins or not fails:
            why["all won" if wins else "none won"] += 1
            continue
        made, seen = 0, set()
        for w in wins:
            ws = practice.lesson_steps(w, tok)
            for f in fails:
                k = split(w, f)
                if k is None:
                    why["no split in action"] += 1
                    continue
                fs = practice.lesson_steps(f, tok)
                if k >= len(ws) or k >= len(fs):
                    why["step not rendered"] += 1
                    continue
                key = (k, action(steps(w)[k]), action(steps(f)[k]))
                if key in seen:
                    continue
                seen.add(key)
                out.append({"id": pid, "step": k, "prompt": ws[k][0], "chosen": ws[k][1] + tok.eos_token,
                            "rejected": fs[k][1] + tok.eos_token,
                            "chosen_action": tool_names(steps(w)[k]), "rejected_action": tool_names(steps(f)[k])})
                made += 1
                if made >= a.per_request:
                    break
            if made >= a.per_request:
                break
        why["requests with pairs" if made else "requests without a split"] += 1
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{len(out)} pairs from {len(by)} requests; {dict(why)}")
    for x in out[:40]:
        print(f"  {x['id']:28} step {x['step']}: chosen {x['chosen_action']:22} rejected {x['rejected_action']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
