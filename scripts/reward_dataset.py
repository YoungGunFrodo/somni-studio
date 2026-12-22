"""Reward-weighted training examples from practice tries (the night half of skills learning, 2026-12-12).

Every try of a request is scored by its outcome (1 reached the goal, 0 did not). A try's weight is its score minus
the average score of that request's tries, so a win among failures pushes up, a failure among wins pushes down, and
a request whose tries all did the same teaches nothing (a group-relative advantage, as GRPO, without dividing by the
spread). Each step of a try becomes one example (the step's prompt as live Somni sees it, practice.lesson_steps, and
the model's own thought and action), with the try's weight. Steps that are word for word the same in several tries
are merged and their weights added: what wins and failures did alike cancels, and what they did differently is
what gets pushed. Nothing is written for the model; every completion is its own.

The trainer (Tether's llama.cpp fork, patched: common/finetune.cpp, cross_entropy_loss_masked*.comp) reads the
weight and trains -w log p, the policy gradient (REINFORCE): up and down pushes follow the same rule, so a token wins
and failures share cancels. A failure stops pushing a token down once its probability is under 2%. Train one pass
(every example on the model that produced it, so no off-policy correction is needed).

--anchor gives requests whose tries all won a small positive weight on their first win, so what the model already
does right (answer plainly, say a thing cannot be done) is held while the rest moves.

    python scripts/reward_dataset.py --tries own-X.partial.jsonl --ids-from TRAIN.json --out reward.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "framework"), str(ROOT / "scripts")]

MIN_WEIGHT = 0.05            # merged weights smaller than this are left out (they nearly cancelled)


RUNAWAY_CALLS = 16          # the plain 9B's 100 held-back tries: at most 8 calls, a same-tool run of at most 8
RUNAWAY_RUN = 10            # (2026-12-12). Round 1's broken adapter "solved" 55% while making ~80 calls a try.


def runaway(t: dict) -> bool:
    """A try that ran away (far more calls than the plain model ever makes, or one tool over and over) is never a
    win, whatever its reply: training on it would teach the loop (the probe's own-tries stage found such passes)."""
    calls = [c.get("name", "") if isinstance(c, dict) else str(c) for c in t.get("calls") or []]
    best = run = 0
    prev = None
    for c in calls:
        run = run + 1 if c == prev else 1
        prev = c
        best = max(best, run)
    return len(calls) > RUNAWAY_CALLS or best >= RUNAWAY_RUN


def score(t: dict) -> float | None:
    """1 a win that is the model's own, 0.5 one it reached only after the in-loop checker corrected it (doing it
    unprompted is the skill), 0 a failure, None a try not to learn from (it passed, but its reply was rewritten
    after a check or it is otherwise not the model's own from start to end). A runaway try is a failure."""
    if runaway(t):
        return 0.0
    if t.get("kept"):
        return 0.5 if t.get("corrections") else 1.0
    if t.get("passed"):
        return None
    return 0.0


def advantages(tries: list[dict]) -> list[tuple[dict, float]]:
    """(try, weight) for one request's usable tries: score minus the request's mean score."""
    scored = [(t, s) for t in tries if t.get("lesson") and (s := score(t)) is not None]
    if not scored:
        return []
    mean = sum(s for _, s in scored) / len(scored)
    return [(t, s - mean) for t, s in scored]


def build(by_request: dict[str, list[dict]], render, anchor: float = 0.0, anchor_steps: int = 0) -> tuple[list[dict], Counter]:
    """The weighted examples. render(try) -> [(prompt, completion), ...], one per step."""
    merged: dict[tuple[str, str], dict] = {}
    why = Counter()
    for rid, tries in sorted(by_request.items()):
        adv = advantages(tries)
        if not adv:
            why["no usable try"] += 1
            continue
        if all(abs(w) < 1e-9 for _, w in adv):
            won = [t for t, _ in adv if score(t) == 1.0]
            if won and anchor > 0:
                first = min(won, key=lambda t: t.get("try", 0))
                # anchor_steps: only the first N steps (0 = all): what it already does right is held at the
                # decision that opens the task, at a fraction of the cost (2026-12-12: anchors were 27% of a round)
                steps = render(first)
                for prompt, completion in (steps[:anchor_steps] if anchor_steps else steps):
                    e = merged.setdefault((prompt, completion), {"id": rid, "weight": 0.0, "anchor": True})
                    e["weight"] += anchor
                why["all won (anchor)"] += 1
            else:
                why["all won" if won else "none won"] += 1
            continue
        why["mixed"] += 1
        for t, w in adv:
            for prompt, completion in render(t):
                e = merged.setdefault((prompt, completion), {"id": rid, "weight": 0.0, "anchor": False})
                e["weight"] += w
    out = []
    for (prompt, completion), e in merged.items():
        if abs(e["weight"]) < MIN_WEIGHT:
            why["steps cancelled"] += 1
            continue
        out.append({"prompt": prompt, "completion": completion, "weight": round(e["weight"], 3),
                    "origin": e["id"] + (" anchor" if e["anchor"] else "")})
    return out, why


def leanest(won: list[dict]) -> list[dict]:
    """The wins that took the fewest tool calls, newest first. The shortest successful trajectory is the one
    trained, as agent fine-tuning does (FireAct, Chen et al. 2023; AgentTuning, Zeng et al. 2023): a win by outcome
    can still carry wasted actions, and training would teach them with the skill."""
    fewest = min(len(t.get("calls") or []) for t in won)
    return [t for t in won if len(t.get("calls") or []) == fewest]


def build_wins(by_request: dict[str, list[dict]], render) -> tuple[list[dict], Counter]:
    """Wins only (rejection-sampling fine-tuning / expert iteration): per request one winning try, every step at
    weight 1; nothing is pushed down. RAFT (Dong et al. 2023) keeps the best try per prompt; STaR (Zelikman et al.
    2022) retrains on its own correct tries each round. Tries are listed newest first, so the win kept is the
    latest model's (the first full win in the list)."""
    out, why = [], Counter()
    for rid, tries in sorted(by_request.items()):
        won = [t for t in tries if score(t) == 1.0]
        if not won:
            why["none won"] += 1
            continue
        why["won"] += 1
        for prompt, completion in render(leanest(won)[0]):
            out.append({"prompt": prompt, "completion": completion, "weight": 1.0, "origin": rid})
    return out, why


MAX_PAIRS = 4                # pairs per request at most, so a few requests with many failures do not dominate


def build_pairs(by_request: dict[str, list[dict]], render) -> tuple[list[dict], Counter]:
    """Preference pairs for learning from failures, as ETO (Song et al., ACL 2024): a successful and a failed try of
    the same request, each WHOLE (every step: its prompt and the model's answer), so the loss sees every step and the
    steps both tries share cancel; what is pushed is what they did differently, wherever it was. (12-12: pairing at the
    first step whose text differed put 4 of 5 real pairs on two identical first moves worded differently.)
    Every answer is the model's own; each step's prompt is the one it saw (the clock line differs between tries)."""
    out, why = [], Counter()
    for rid, tries in sorted(by_request.items()):
        won = [t for t in tries if score(t) == 1.0]
        lost = [t for t in tries if score(t) == 0.0]
        if not won or not lost:
            why["no win" if not won else "no failure"] += 1
            continue
        made = 0
        for k, f in enumerate(lost[:MAX_PAIRS]):
            lean = leanest(won)
            w_steps, f_steps = render(lean[k % len(lean)]), render(f)
            if not w_steps or not f_steps:
                continue
            if [x[1] for x in w_steps] == [x[1] for x in f_steps]:
                why["same answers"] += 1
                continue
            out.append({"chosen": [list(x) for x in w_steps], "rejected": [list(x) for x in f_steps], "origin": rid})
            made += 1
        why["paired" if made else "nothing to pair"] += 1
    return out, why


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tries", nargs="+", required=True, help="own practice tries (.jsonl, one try a line)")
    p.add_argument("--anchor-steps", type=int, default=0, help="anchors train only their first N steps (0: all)")
    p.add_argument("--ids-from", default="", help="problems file: only these requests (never test ones); "
                                                  "empty: every request in the tries (real nights)")
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="")
    p.add_argument("--anchor", type=float, default=0.1)
    p.add_argument("--max-pairs", type=int, default=0, help="pairs mode: at most this many, round-robin over requests")
    p.add_argument("--mode", default="reward", choices=["reward", "wins", "pairs"],
                   help="reward: every try weighted by its advantage; wins: one winning try per request, weight 1")
    p.add_argument("--piece-ub", type=int, default=0,
                   help="the trainer's piece size: write each example as segments whose weights give every answer "
                        "token the same weight however the answer falls across pieces (dpo_train.piece_segments)")
    p.add_argument("--ctx", type=int, default=0, help="report how many examples are longer than this (the trainer "
                                                       "skips them)")
    a = p.parse_args()

    import practice
    from somni_studio.engine import llama
    from somni_studio.somni.home import HomePaths, base_model
    practice.TRAIN_FORMAT["now"] = "auto"
    tok = llama.tokenizer(a.base or base_model(HomePaths(ROOT / "data" / "home")))
    ids = {x["id"] for x in json.loads(Path(a.ids_from).read_text(encoding="utf-8"))} if a.ids_from else None
    by: dict[str, list] = {}
    for f in a.tries:
        text = Path(f).read_text(encoding="utf-8") if Path(f).exists() else ""
        # .jsonl (practice runs, one try a line) or .json (a night's turns list, nightly_practice.py)
        rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines()
                                                                         if x.strip()]
        for t in rows:
            if ids is None or t.get("id") in ids:
                by.setdefault(t["id"], []).append(t)

    def render(t):
        return [(q, ans + tok.eos_token) for q, ans, _kind in practice.lesson_steps(t, tok)]

    if a.mode == "pairs":
        out, why = build_pairs(by, render)
        if a.ctx:
            # A pair with a step longer than the context is left out whole (never cut: a cut step would compare a
            # different answer), so the pairs that are trained stay matched; round 3 (12-13) lost stage 2 entirely to
            # 9 of 95 long steps under the wins rule (cut examples), which does not apply to whole-pair removal.
            fits = [x for x in out if all(len(tok(q + c, add_special_tokens=False).input_ids) <= a.ctx
                                          for q, c in x["chosen"] + x["rejected"])]
            if len(fits) < len(out):
                why["pair has a step longer than ctx (left out whole)"] += len(out) - len(fits)
            out = fits
        if a.max_pairs and len(out) > a.max_pairs:
            # Round-robin over requests, first pair of each before any second (every request keeps a say)
            by_origin: dict[str, list] = {}
            for x in out:
                by_origin.setdefault(x["origin"], []).append(x)
            kept, depth = [], 0
            while len(kept) < a.max_pairs:
                layer = [v[depth] for v in by_origin.values() if len(v) > depth]
                if not layer:
                    break
                kept += layer[:a.max_pairs - len(kept)]
                depth += 1
            why["over the night's cap (left out)"] += len(out) - len(kept)
            out = kept
        Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        lens = [len(tok(q + c, add_special_tokens=False).input_ids) for x in out for q, c in x["chosen"] + x["rejected"]]
        over = sum(n > a.ctx for n in lens) if a.ctx else 0
        print(f"{len(out)} pairs from {len(by)} requests ({len(lens)} steps); {dict(why)}; longest step "
              f"{max(lens, default=0)}, over ctx {over}")
        Path(a.out).with_suffix(".audit.json").write_text(json.dumps(
            {"examples": len(out), "steps": len(lens), "over_ctx": over, "ctx": a.ctx,
             "max_tokens": max(lens, default=0), "requests": dict(why)}), encoding="utf-8")
        return 0
    out, why = build_wins(by, render) if a.mode == "wins" else build(by, render, a.anchor, a.anchor_steps)
    dropped = 0
    if a.ctx and a.mode == "wins":
        # An example longer than the trainer's context is left out whole and counted, never cut or dropped silently
        # by the trainer: the established way (axolotl drops samples longer than sequence_len; a cut step would
        # train an answer without the history it answered). Each step of a win is its own example, so the rest of
        # that win is still trained. skills_train.py gates on how many are left out.
        fits = [x for x in out if len(tok(x["prompt"] + x["completion"], add_special_tokens=False).input_ids) <= a.ctx]
        dropped = len(out) - len(fits)
        out = fits
    rows = out
    inexact = 0
    if a.piece_ub:
        # The trainer averages the loss within each piece (cross_entropy_loss_masked.comp), so an answer cut by a
        # piece boundary would weight its short part's tokens up. Per token weight / answer length: exactly the
        # per-example mean an answer gets when it sits in one piece.
        from dpo_train import piece_segments
        rows = []
        for x in out:
            n_ans = len(tok(x["completion"], add_special_tokens=False).input_ids)
            segs, exact = piece_segments(tok, x["prompt"], x["completion"], x["weight"] / max(1, n_ans), a.piece_ub)
            inexact += not exact
            rows.append({"segments": segs})
        print(f"segments for pieces of {a.piece_ub}: {inexact} of {len(out)} rows not exact (one weight instead)")
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    up = [x for x in out if x["weight"] > 0]
    down = [x for x in out if x["weight"] < 0]
    print(f"{len(out)} examples from {len(by)} requests: {len(up)} pushed up (sum {sum(x['weight'] for x in up):.1f}), "
          f"{len(down)} pushed down (sum {sum(x['weight'] for x in down):.1f}); {dict(why)}")
    if a.ctx:
        lens = [len(tok(x["prompt"] + x["completion"], add_special_tokens=False).input_ids) for x in out]
        over = sum(n > a.ctx for n in lens)
        print(f"lengths: max {max(lens, default=0)}, mean {sum(lens) // max(1, len(lens))}; "
              f"over {a.ctx}: {over} of {len(out)}")
        Path(a.out).with_suffix(".audit.json").write_text(json.dumps(
            {"examples": len(out), "over_ctx": over, "dropped_too_long": dropped, "ctx": a.ctx,
             "max_tokens": max(lens, default=0),
             "piece_ub": a.piece_ub, "inexact_segments": inexact,
             "requests": dict(why)}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
