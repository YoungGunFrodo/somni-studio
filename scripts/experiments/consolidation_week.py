"""A simulated week of sleep: are nightly experts best kept, folded into subject (category) experts, or merged into
one? (docs/experiments.md; the user's design question, 2026-11-24.)

Seven nights of invented facts in four categories, each night trained the way Somni's real nights are: a new expert,
routed per question (WISE-style), the night's facts in six phrasings, one replay of every older fact, and rehearsal
(the base model's own answers) as stay-out. The same week then ends three ways:

  A  stack       keep the seven nightly experts
  B  categories  rebuild from base: one routed expert per category, each on all of its facts
  C  one         rebuild from base: one routed expert on all facts (the framework's rebuild today)

Measured without any context, on phrasings never trained: recall per category, general knowledge (the framework's 40
probes), mixed questions (two facts from different categories in one question), each expert's routing (switched on
for its own facts, for other experts' facts, for general questions), experts kept, training time.

Uses Somni's own trainer, student and evaluation sets as a library; it changes nothing in the framework.
    <somni>/.venv-gpu/Scripts/python.exe -u scripts/consolidation_week.py
Results: data/sim/consolidation_week.json (data/ is not in the repository).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
SOMNI = Path(os.environ.get("SOMNI_REPO", STUDIO.parent / "sleep-learning-ai")).resolve()   # tools, environment (read only)
FRAMEWORK = STUDIO / "framework"                 # the framework code Studio runs (inside Studio)
sys.path[:0] = [str(FRAMEWORK), str(SOMNI / "scripts")]

from milestone0 import PROBES, TRAIN, invented_facts  # noqa: E402
from sleepai import evalsets  # noqa: E402
from sleepai.models.base import TrainingExample, answers_match  # noqa: E402

CATEGORIES = {"buildings": ("vault", "tower", "library"), "travel": ("ship", "station", "bridge"),
              "nature": ("garden", "orchard"), "places": ("lab", "café")}
MIXED = "Two quick ones: what is the {a1} of {e1}, and what is the {a2} of {e2}?"
# Practice wording differs from the test's, and practice pairs never include a test pair.
MIXED_PRACTICE = ("What are the {a1} of {e1} and the {a2} of {e2}?", "Tell me both: {e1}'s {a1} and {e2}'s {a2}.")


def category(fact) -> str:
    kind = fact["entity"].split()[0]
    return next(c for c, kinds in CATEGORIES.items() if kind in kinds)


def fact_examples(facts, phrasings=TRAIN, origin="new"):
    return [TrainingExample(t.format(a=f["attr"], e=f["entity"]), f["value"], 1.0, origin) for f in facts
            for t in phrasings]


def probe(f, k=0):
    return PROBES[k % len(PROBES)].format(a=f["attr"], e=f["entity"])


def route_matrix(model_id, adapter_dir, questions):
    """Each expert's on/off decision per question (rows: questions, columns: experts), from the student's router."""
    from sleepai.models import hf
    s = hf.HFStudent(model_id)
    s.adapter_dir = adapter_dir
    model, tok = hf._load(model_id, adapter_dir)
    ectx = getattr(model, "_expert_ctx", None)
    if ectx is None:                                  # the base model: no experts to route
        return None
    rows = []
    for i in range(0, len(questions), 8):
        prompts = s._prompts([(q, None) for q in questions[i:i + 8]])
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        s._route(model, ectx, enc)
        if ectx.get("route") is None:
            return None
        rows += ectx["route"].tolist()
        ectx["route"], ectx["scores"] = None, None
    return rows


def mixed_score(s, pairs):
    qs = [MIXED.format(a1=a["attr"], e1=a["entity"], a2=b["attr"], e2=b["entity"]) for a, b in pairs]
    ans = s.answer_many(qs, max_new_tokens=64)
    ok = [answers_match(x.text, a["value"]) and answers_match(x.text, b["value"]) for x, (a, b) in
          zip(ans, pairs, strict=True)]
    return sum(ok) / len(ok), qs, ans, ok


def measure(model_id, adapter_dir, facts, owners, mixed_pairs, general, same_pairs=()):
    """owners[k] = the fact indices expert k was trained on (its own facts)."""
    from sleepai.models import hf
    from sleepai.sleep.evaluation import _score
    s = hf.HFStudent(model_id)
    s.adapter_dir = adapter_dir
    qs = [probe(f, k) for f in facts for k in (0, 1)]
    ans = s.answer_many(qs)
    ok = [answers_match(a.text, facts[i // 2]["value"]) for i, a in enumerate(ans)]
    by_cat: dict[str, list] = {}
    for i, f in enumerate(facts):
        by_cat.setdefault(category(f), []).extend(ok[2 * i:2 * i + 2])
    mixed_q = [MIXED.format(a1=a["attr"], e1=a["entity"], a2=b["attr"], e2=b["entity"]) for a, b in mixed_pairs]
    mixed_a = s.answer_many(mixed_q, max_new_tokens=64)
    mixed_ok = [answers_match(x.text, a["value"]) and answers_match(x.text, b["value"])
                for x, (a, b) in zip(mixed_a, mixed_pairs, strict=True)]
    out = {"recall": sum(ok) / len(ok), "recall_by_category": {c: round(sum(v) / len(v), 3) for c, v in by_cat.items()},
           "mixed": sum(mixed_ok) / len(mixed_ok), "general": float(_score(s, general).mean()),
           "coding": float(_score(s, evalsets.coding_probes(), "python").mean()),
           "mixed_same": mixed_score(s, same_pairs)[0] if same_pairs else None,
           "mixed_samples": [{"q": q, "a": x.text[:160], "ok": o} for q, x, o in
                             list(zip(mixed_q, mixed_a, mixed_ok, strict=True))[:4]]}
    hf.clear_cache()
    # Routing: per expert, how often it is on for its own facts, for other experts' facts, for general questions.
    own_q = [probe(f, 0) for f in facts]
    gen_q = [p["question"] for p in general]
    rm = route_matrix(model_id, adapter_dir, own_q + gen_q)
    hf.clear_cache()
    if rm is not None:
        n = len(own_q)
        per = []
        for k, own in enumerate(owners):
            own_set = set(own)
            on_own = [rm[i][k] for i in own_set]
            on_other = [rm[i][k] for i in range(n) if i not in own_set]
            on_gen = [rm[n + j][k] for j in range(len(gen_q))]
            per.append({"own": round(sum(on_own) / max(1, len(on_own)), 3),
                        "other_facts": round(sum(on_other) / max(1, len(on_other)), 3),
                        "general": round(sum(on_gen) / max(1, len(on_gen)), 3)})
        out["routing"] = per
        out["questions_with_no_expert_on"] = round(sum(1 for r in rm[:n] if not any(r)) / n, 3)
    return out


def week_data(nights: int, per_night: int):
    """The week's facts and its two sets of two-fact test questions (across categories, within one), fixed seeds:
    every run and every engine (scripts/llama_parity.py) asks the same things."""
    facts = invented_facts(nights * per_night, seed=23)
    rng = random.Random(5)  # noqa: S311 - choosing test pairs
    mixed_pairs, same_pairs = [], []
    while len(mixed_pairs) < 24:
        a, b = rng.sample(facts, 2)
        if category(a) != category(b):
            mixed_pairs.append((a, b))
    while len(same_pairs) < 24:
        a, b = rng.sample(facts, 2)
        if category(a) == category(b):
            same_pairs.append((a, b))
    return facts, mixed_pairs, same_pairs


def join_experts(folders, out_dir) -> None:
    """One expert folder from several, each holding one expert: the per-layer expert lists and the router
    thresholds are concatenated in order (the format of Somni's models/experts.py save/load_into)."""
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = [json.loads((Path(f) / "experts.json").read_text(encoding="utf-8")) for f in folders]
    sds = [torch.load(Path(f) / "experts.pt", map_location="cpu") for f in folders]
    joined = {}
    for name in sds[0]:
        joined[name] = {k: [x for sd in sds for x in sd[name][k]] for k in ("A", "B", "w", "b", "scales")}
    torch.save(joined, out_dir / "experts.pt")
    meta = {k: v for k, v in cfgs[0].items() if k not in ("experts", "route", "route_calibration")}
    meta.update(experts=sum(c["experts"] for c in cfgs), route=[t for c in cfgs for t in c.get("route") or []],
                route_calibration=[c.get("route_calibration") for c in cfgs])
    (out_dir / "experts.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--nights", type=int, default=7)
    p.add_argument("--facts-per-night", type=int, default=14)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--rehearsal", type=float, default=0.5)
    p.add_argument("--only", default="", help="any of A, B, D (B2), C, E, F (default: A-D)")
    p.add_argument("--plain", action="store_true",
                   help="plain adapters: no router (each expert always on), the kind llama.cpp can load as a LoRA")
    p.add_argument("--tag", default="", help="a name for this run's folder and results (e.g. a bigger week)")
    args = p.parse_args()

    from sleepai.models.experts import ExpertTrainer
    from sleepai.models.hf import clear_cache
    from sleepai.rehearsal import build_rehearsal
    name = "week" + ("-plain" if args.plain else "") + (f"-{args.tag}" if args.tag else "")
    out = STUDIO / "data" / "sim" / name
    out.mkdir(parents=True, exist_ok=True)
    results_path = out.parent / ("consolidation_week.json" if name == "week" else f"consolidation_{name}.json")
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    reh = build_rehearsal(SOMNI / "models" / "forgetting-lab", args.model)     # the lab's cached set, read only
    general = evalsets.general_probes()

    facts, mixed_pairs, same_pairs = week_data(args.nights, args.facts_per_night)
    nights = [facts[k * args.facts_per_night:(k + 1) * args.facts_per_night] for k in range(args.nights)]
    cats = {c: [i for i, f in enumerate(facts) if category(f) == c] for c in CATEGORIES}
    test_pairs = {frozenset((a["entity"] + a["attr"], b["entity"] + b["attr"])) for a, b in mixed_pairs + same_pairs}
    print(f"[week] {len(facts)} facts: " + ", ".join(f"{c} {len(v)}" for c, v in cats.items()), flush=True)

    def trainer():
        return ExpertTrainer(args.model, str(out), gated=False, route=not args.plain)

    class Student:
        adapter_dir = None

    def reh_part(n, offset):
        return [reh[(i + offset) % len(reh)] for i in range(n)]

    # ------------------------------------------------------------ the week: one routed expert a night
    t_week, st, tr = time.time(), Student(), trainer()
    # The nightly experts are needed only to keep them (A); the rebuilds (B-F) train from the facts themselves.
    for k, g in enumerate(nights if not args.only or "A" in args.only else []):
        name = f"night-{k + 1}"
        new = fact_examples(g)
        old = [TrainingExample(TRAIN[(i + k) % len(TRAIN)].format(a=f["attr"], e=f["entity"]), f["value"], 1.0,
                               "replay") for gg in nights[:k] for i, f in enumerate(gg)]
        tr.begin_sleep()
        if (out / name / "experts.json").exists():
            st.adapter_dir = str(out / name)
            tr._sleep_dirs.add(st.adapter_dir)
            continue
        info = tr.train(st, new + old + reh_part(int(args.rehearsal * len(new)), 37 * k), epochs=args.epochs,
                        from_base=(k == 0), out_name=name)
        clear_cache()
        print(f"[week] night {k + 1}: {info['seconds']:.0f} s", flush=True)
    week_dir, week_s = st.adapter_dir, time.time() - t_week
    per_night = [list(range(k * args.facts_per_night, (k + 1) * args.facts_per_night)) for k in range(args.nights)]

    def record(label, adapter_dir, owners, seconds, experts):
        r = measure(args.model, adapter_dir, facts, owners, mixed_pairs, general, same_pairs)
        results[label] = {"experts": experts, "train_seconds": round(seconds), **r}
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"[week] {label}: recall {r['recall']:.1%} mixed {r['mixed']:.1%} general {r['general']:.1%} "
              f"experts {experts} routing {r.get('routing')}", flush=True)

    if not args.only or "A" in args.only:
        record("A stack (7 nightly experts)", week_dir, per_night, week_s, args.nights)

    if not args.only or "B" in args.only:
        t0, sb, tb = time.time(), Student(), trainer()
        owners = []
        for j, (c, idx) in enumerate(cats.items()):
            name = f"cat-{c}"
            tb.begin_sleep()
            owners.append(idx)
            if (out / name / "experts.json").exists():
                sb.adapter_dir = str(out / name)
                tb._sleep_dirs.add(sb.adapter_dir)
                continue
            new = fact_examples([facts[i] for i in idx])
            tb.train(sb, new + reh_part(int(args.rehearsal * len(new)), 101 * j), epochs=args.epochs,
                     from_base=(j == 0), out_name=name)
            clear_cache()
        record("B categories (one expert per category)", sb.adapter_dir, owners, time.time() - t0, len(cats))

    if not args.only or "D" in args.only:
        # B with the other categories as stay-out (WISE-style): each category's expert also sees one phrasing of
        # every other category's facts, answered correctly but marked stay-out, so its router learns "mine or not"
        # and it learns not to disturb the rest (plain B: later categories overwrote earlier ones, 9-48% recall).
        t0, sd, td = time.time(), Student(), trainer()
        owners = []
        for j, (c, idx) in enumerate(cats.items()):
            name = f"catx-{c}"
            td.begin_sleep()
            owners.append(idx)
            if (out / name / "experts.json").exists():
                sd.adapter_dir = str(out / name)
                td._sleep_dirs.add(sd.adapter_dir)
                continue
            new = fact_examples([facts[i] for i in idx])
            others = [TrainingExample(TRAIN[(i + j) % len(TRAIN)].format(a=facts[i]["attr"], e=facts[i]["entity"]),
                                      facts[i]["value"], 1.0, "base") for i in range(len(facts)) if i not in set(idx)]
            td.train(sd, new + others + reh_part(int(args.rehearsal * len(new)), 101 * j), epochs=args.epochs,
                     from_base=(j == 0), out_name=name)
            clear_cache()
        record("B2 categories, other subjects as stay-out", sd.adapter_dir, owners, time.time() - t0, len(cats))

    if "E" in args.only:
        # C with mixed practice: every fact also asked together with two facts from other categories (pairs and
        # wording never in the test), the way Studio's mixed dreams practise combining memories.
        t0, se, te = time.time(), Student(), trainer()
        te.begin_sleep()
        name = "merged-mixed"
        if (out / name / "experts.json").exists():
            se.adapter_dir = str(out / name)
        else:
            test = test_pairs
            prng = random.Random(9)  # noqa: S311 - choosing practice pairs
            practice = []
            for i, f in enumerate(facts):
                others = [g for g in facts if category(g) != category(f)]
                for k in range(2):
                    g = prng.choice(others)
                    if frozenset((f["entity"] + f["attr"], g["entity"] + g["attr"])) in test:
                        continue
                    practice.append(TrainingExample(
                        MIXED_PRACTICE[(i + k) % 2].format(a1=f["attr"], e1=f["entity"], a2=g["attr"], e2=g["entity"]),
                        f"The {f['attr']} of {f['entity']} is {f['value']}, and the {g['attr']} of {g['entity']} is "
                        f"{g['value']}.", 1.0, "new"))
            new = fact_examples(facts)
            te.train(se, new + practice + reh_part(int(args.rehearsal * len(new)), 7), epochs=args.epochs,
                     from_base=True, out_name=name)
            clear_cache()
        record("E one (merged) + mixed practice", se.adapter_dir, [list(range(len(facts)))], time.time() - t0, 1)

    if "F" in args.only:
        # Branch-Train-Merge style: each category's expert trained from the base model ALONE (no other expert on), with
        # the other categories' questions as stay-out and mixed practice within its own category; then the experts
        # are joined into one folder, each with its own router. At answer time an expert runs alone for its own
        # category, as it was trained (B2 failed because it was trained on top of experts later routed off).
        t0, folders = time.time(), []
        prng = random.Random(13)  # noqa: S311 - choosing practice pairs
        for j, (c, idx) in enumerate(cats.items()):
            name = f"subj-{c}"
            folders.append(out / name)
            if (out / name / "experts.json").exists():
                continue
            st_ = Student()
            tj = trainer()
            tj.begin_sleep()
            mine = [facts[i] for i in idx]
            new = fact_examples(mine)
            practice = []
            for i, f in enumerate(mine):
                for k in range(2):
                    g = prng.choice([x for x in mine if x is not f])
                    if frozenset((f["entity"] + f["attr"], g["entity"] + g["attr"])) in test_pairs:
                        continue
                    practice.append(TrainingExample(
                        MIXED_PRACTICE[(i + k) % 2].format(a1=f["attr"], e1=f["entity"], a2=g["attr"], e2=g["entity"]),
                        f"The {f['attr']} of {f['entity']} is {f['value']}, and the {g['attr']} of {g['entity']} is "
                        f"{g['value']}.", 1.0, "new"))
            others = [TrainingExample(TRAIN[(i + j) % len(TRAIN)].format(a=facts[i]["attr"], e=facts[i]["entity"]),
                                      facts[i]["value"], 1.0, "base") for i in range(len(facts)) if i not in set(idx)]
            tj.train(st_, new + practice + others + reh_part(int(args.rehearsal * len(new)), 101 * j),
                     epochs=args.epochs, from_base=True, out_name=name)
            clear_cache()
        joined = out / "subjects"
        join_experts(folders, joined)
        record("F subject experts, each trained alone, joined", str(joined), list(cats.values()), time.time() - t0,
               len(cats))

    if not args.only or "C" in args.only:
        t0, sc, tc = time.time(), Student(), trainer()
        tc.begin_sleep()
        name = "merged"
        if (out / name / "experts.json").exists():
            sc.adapter_dir = str(out / name)
        else:
            new = fact_examples(facts)
            tc.train(sc, new + reh_part(int(args.rehearsal * len(new)), 7), epochs=args.epochs, from_base=True,
                     out_name=name)
            clear_cache()
        record("C one (merged rebuild)", sc.adapter_dir, [list(range(len(facts)))], time.time() - t0, 1)

    base = measure(args.model, None, facts, [], mixed_pairs, general) if "base model" not in results else None
    if base is not None:
        results["base model"] = {"experts": 0, **base}
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
