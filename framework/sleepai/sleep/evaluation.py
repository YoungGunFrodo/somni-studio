"""Sleep stage 4, evaluation gates.

All gates answer WITHOUT retrieval: they test what lives in the weights. Exception (user-approved
2026-11-22, sleepai/lookup.py): look-up memories (lists, how-tos) are probed with what wake's
recall returns, because they are meant to be looked up, not recited; they and sentence values
are graded by coverage of their distinctive words.
Comparisons are PAIRED (same probes, current vs candidate checkpoint) with a bootstrap
confidence interval, so a gate fails on a real regression, not on noise. Gates with
fewer probes than `min_probes_for_power` are flagged "underpowered" in the dream report.

Probe questions are written apart from training questions (held-out templates or a
different prompt) and cached so every sleep uses the same probes for a memory.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from ..memory.salience import CONDENSED, PROTECTED, tiers
from ..models.base import ABSTAIN, answers_match
from ..models.llm import SPEAKERS


@dataclass
class Gate:
    name: str
    passed: bool
    n: int
    current: float | None
    candidate: float
    diff: float | None = None
    ci: tuple | None = None
    underpowered: bool = False
    note: str = ""


@dataclass
class EvalResult:
    gates: list = field(default_factory=list)
    passed: bool = True
    margin_ok: bool = True
    info: dict = field(default_factory=dict)   # measured and reported, never gating

    def to_dict(self):
        return {"passed": self.passed, "margin_ok": self.margin_ok,
                "gates": [asdict(g) for g in self.gates], "info": self.info}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, samples: int, rng) -> tuple[float, tuple]:
    """Mean of (b - a) with a 95% bootstrap CI."""
    d = b.astype(float) - a.astype(float)
    if len(d) == 0:
        return 0.0, (0.0, 0.0)
    idx = rng.integers(0, len(d), size=(samples, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


PROBE_VERSION = 3       # 2: the teacher is told who speaks (models/llm.py SPEAKERS)
# 3: every probe, the fallback direct questions and the key template included, passes the teacher's who-speaks check
# (llm.FITS_PROMPT) before it is kept. Sleep 13 (2026-12-20) still graded "How do you prefer to be called?" -> "sir"
# (the assistant's own name is the right answer) and "What is the wants me to build of user?": only the first-written
# probes were checked.
DIRECT_PROBES = """Fact: {summary!r}
{speakers}
Write {n} different short questions the user would ask to get exactly this
fact, each one answered fully by the fact alone (not a question about something the fact does not say). Do not
put the answer in the question. Return a JSON list of strings."""


def probe_passable(chat, memory, question: str) -> bool:
    """The gate's own grading of an answer written with the memory in front of the model (the context prompt used at
    wake and in training). A probe that fails even then measures the probe, not what was learned."""
    from ..lookup import answers_cover, graded_by_coverage
    from ..models.base import answers_match, normalize
    from ..models.llm import CITE_RE, MEMORY_PREAMBLE
    system = MEMORY_PREAMBLE + "\n" + f"- [{memory.status}, {memory.strength}] {memory.key}: {memory.summary}"
    try:
        text = chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
                    temperature=0.0, max_tokens=192)
    except Exception:  # noqa: BLE001 - cannot check: the probe stays as the teacher wrote it
        return True
    text = CITE_RE.sub("", str(text or "")).strip()
    if graded_by_coverage(memory):
        return answers_cover(text, memory.value, exclude=question + " " + memory.key.replace("/", " "))
    return answers_match(normalize(text), memory.value)


class ProbeCache:
    def __init__(self, path, fair: bool = False, notify=None):
        """fair: every probe is one a model could pass with the memory in front of it (see _fair); off by default,
        an evaluation choice (added in Somni Studio's copy, 2026-12-02, where it has judged every night since
        2026-11-27). notify(**details), if given, hears what the fair check kept."""
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
        self.fair, self.notify = fair, notify

    def get(self, teacher, memory):
        if memory.id in self.data and self._template_only(teacher, memory):
            del self.data[memory.id]            # written once more, in plain English (2026-11-22)
        # Written before the teacher was told who speaks (llm.SPEAKERS, 2026-12-19): rewritten while the memory is
        # still to be learned. Learned memories keep theirs, so retention stays comparable night to night.
        if (memory.id in self.data and not getattr(memory, "consolidated_in", None)
                and any(p.get("v", 1) < PROBE_VERSION for p in self.data[memory.id])):
            del self.data[memory.id]
        if memory.id not in self.data:
            self.data[memory.id] = [{**asdict(p), "retried": True, "v": PROBE_VERSION} for p in teacher.probes(memory)]
            if self.path:
                self.path.write_text(json.dumps(self.data), encoding="utf-8")
        probes = self.data[memory.id]
        return self._fair(teacher, memory, probes) if self.fair else probes

    def _fair(self, teacher, memory, probes):
        """The teacher writes probes "indirect, from a different direction", but sentence memories are graded by
        covering the value's own words, and some such probes cannot be passed at all (Somni Studio, 2026-11-27: the
        base model with the memory in front of it passed 43 of 69 cached probes; identity memories 0 of 8). Each
        cached probe is checked once with the memory in context; those that fail are replaced by direct questions
        checked the same way. A memory with no passable question has no probe (it is still trained and recalled)."""
        chat = getattr(teacher, "_chat", None)
        if chat is None or all(p.get("fair") for p in probes):
            return probes
        fits = getattr(teacher, "_fits", lambda _m, qs: [True] * len(qs))
        kept = [{**p, "fair": True} for p in probes if p.get("fair") or probe_passable(chat, memory, p["question"])]
        kept = [p for p, ok in zip(kept, fits(memory, [p["question"] for p in kept])) if ok or p.get("fair_checked")]
        kept = [{**p, "fair_checked": True} for p in kept]
        if len(kept) < 2:
            from ..models.llm import _json_block
            asked = {p["question"] for p in probes}
            try:
                items = _json_block(chat([{"role": "user", "content": DIRECT_PROBES.format(
                    summary=memory.summary, n=3, speakers=SPEAKERS)}], temperature=0.7))
            except Exception:  # noqa: BLE001
                items = []
            fair = getattr(teacher, "_fair", lambda _q, _m: True)
            items = [q.strip() for q in items if isinstance(q, str) and q.strip()] if isinstance(items, list) else []
            items = [q for q, ok in zip(items, fits(memory, items)) if ok]
            for q in items:
                if q not in asked and fair(q, memory) and probe_passable(chat, memory, q):
                    kept.append({"memory_id": memory.id, "question": q, "answer": memory.value, "kind": "direct",
                                 "retried": True, "fair": True, "fair_checked": True, "v": PROBE_VERSION})
                if len(kept) >= 3:
                    break
        self.data[memory.id] = kept
        if self.path:
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        if self.notify:
            self.notify(memory=memory.id, kept=len(kept), of=len(probes))
        return kept

    def _template_only(self, teacher, memory) -> bool:
        """Cached before 2026-11-22: a real teacher's probes for a memory were only the key
        template (the leak filter threw out every plain question for sentence values). Those are
        rewritten once; a rewrite that is still the template is kept, marked kind "template".
        A "template" from before the self-subject fix (2026-11-22, llm.SELF_SUBJECTS) is retried once more."""
        ps = self.data[memory.id]
        if not hasattr(teacher, "plain_question") or len(ps) != 1:
            return False
        if ps[0].get("kind") == "template":
            return not ps[0].get("retried")
        from ..models.llm import fallback_question
        return ps[0].get("question") == fallback_question(memory)


def prepared(store, memory, probes: list) -> list:
    """Probes as this memory is graded (sleepai/lookup.py): a look-up memory (a list, a how-to)
    is asked with what wake's recall returns for the question and graded by coverage, with room
    for a long answer; a sentence value is graded by coverage; anything else is unchanged."""
    from ..lookup import context_rows, graded_by_coverage, is_lookup
    if memory is None or not graded_by_coverage(memory):
        return probes
    out = []
    for p in probes:
        p = {**p, "match": "covers", "key": memory.key}
        if is_lookup(memory):
            p.update(context=context_rows(store, p["question"]), long=True)
        out.append(p)
    return out


def extract_code(text: str) -> str:
    import re
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    return "\n\n".join(blocks) if blocks else text


def _score(student, probes, mode="correct") -> np.ndarray:
    out = []
    if mode == "python":                        # coding skill: run the answer against unit tests
        from .checkers import python_tests
        if hasattr(student, "answer_many"):
            answers = student.answer_many([p["question"] + " Reply with only the code." for p in probes],
                                          max_new_tokens=384)
        else:
            answers = [student.answer(p["question"]) for p in probes]
        return np.array([python_tests(extract_code(a.text), p["tests"])[0]
                         for p, a in zip(probes, answers)], dtype=bool)
    from ..rehearsal import context_from          # reading probes carry their passage
    ctxs = [context_from(p.get("context")) for p in probes]
    if hasattr(student, "answer_many"):         # real student: batched generation, same answers
        answers = [None] * len(probes)
        for long in (False, True):              # a list or a how-to needs room to answer
            idx = [i for i, p in enumerate(probes) if bool(p.get("long")) == long]
            if not idx:
                continue
            part_ctx = [ctxs[i] for i in idx]
            extra = {"max_new_tokens": 192} if long else {}
            got = student.answer_many([probes[i]["question"] for i in idx],
                                      part_ctx if any(part_ctx) else None, **extra)
            for i, a in zip(idx, got):
                answers[i] = a
    else:
        answers = [student.answer(p["question"], context=c) for p, c in zip(probes, ctxs)]
    for p, ans in zip(probes, answers):
        if mode == "correct" and p.get("match") == "covers":
            from ..lookup import answers_cover
            out.append(answers_cover(ans.text or ans.value, p["answer"],
                                     exclude=p["question"] + " " + p.get("key", "").replace("/", " ")))
        elif mode == "correct":
            out.append(answers_match(ans.value, p["answer"]))
        elif mode == "asserts":       # says this (wrong) value as fact
            out.append(answers_match(ans.value, p["answer"]) and not ans.caveat)
        elif mode == "abstains":
            out.append(ans.value == ABSTAIN)
    return np.array(out, dtype=bool)


def probe_key(p) -> str:
    return f"{p['memory_id']}|{p['question']}"


def load_reference(system) -> dict:
    """Best result each probe ever had in an ADOPTED checkpoint. Written only by morning review
    (review.morning.approve), read here; the sleep pipeline never writes it."""
    path = system.home / "retention_reference.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_skill_reference(system) -> dict:
    """Best score each taught-skill gate (calibration, skill:*) had in an ADOPTED checkpoint. Written only by morning
    review (review.morning.approve), read here."""
    path = system.home / "skill_reference.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def evaluate(system, current, candidate, new_memory_ids, rng, day: int = 0) -> EvalResult:
    g = system.config.gates
    store, cache = system.store, system.probe_cache
    res = EvalResult()

    def probes_for(mems, limit=None):
        ps = []
        for m in mems:
            ps += [(p, m) for p in cache.get(system.teacher, m)]
        if limit and len(ps) > limit:
            ps = [ps[i] for i in rng.choice(len(ps), size=limit, replace=False)]
        return [q for p, m in ps for q in prepared(store, m, [p])]

    # Teacher phase first: write (and cache) every probe this evaluation can need, so on one GPU
    # the teacher and the student take turns once instead of alternating per memory.
    # Not retired memories: nothing below asks about them (2026-12-17: 209 of 281 were retired, and writing and
    # vetting their probes took most of a 2+ h evaluation).
    for m in store.all():
        if m.status != "retired":
            cache.get(system.teacher, m)

    # Learning: new memories, candidate only (absolute threshold).
    new = [store.get(i) for i in new_memory_ids]
    p_new = probes_for([m for m in new if m])
    results = {}            # candidate's per-probe results; morning review keeps the best ever
    if p_new:
        c = _score(candidate, p_new)
        results.update({probe_key(p): bool(ok) for p, ok in zip(p_new, c)})
        res.gates.append(Gate("learning", bool(c.mean() >= g.learning_min), len(c), None, float(c.mean()),
                              underpowered=len(c) < g.min_probes_for_power))
        # Learning on phrasings the teacher did not write (user-approved 2026-11-10): the
        # teacher's own probes read optimistic (95.7% vs 70% on outside phrasings).
        from ..phrasings import GATE_STYLES, questions
        # Real models only (teachers that write training pairs): the toy brain is a pipeline
        # simulator with its own templates, and the self-test stays comparable.
        real = hasattr(system.teacher, "training_pairs")
        p_out = [p for m in new if m and real
                 for p in prepared(store, m, [{"memory_id": m.id, "question": q, "answer": m.value,
                                                "kind": "outside"} for q in questions(m, GATE_STYLES)])]
        if p_out:
            c2 = _score(candidate, p_out)
            results.update({probe_key(p): bool(ok) for p, ok in zip(p_out, c2)})
            res.gates.append(Gate("learning-outside", bool(c2.mean() >= g.learning_min), len(c2), None,
                                  float(c2.mean()), underpowered=len(c2) < g.min_probes_for_power))
        # remember per-memory results for dreaming and replay weighting
        by_mem = {}
        for p, ok in zip(p_new, c):
            by_mem.setdefault(p["memory_id"], []).append(ok)
        # Per memory, every learning probe it had (the teacher's and the outside phrasings): partial adoption counts
        # a memory learned at the learning gate's own bar.
        both = {}
        for p, ok in list(zip(p_new, c)) + (list(zip(p_out, c2)) if p_out else []):
            both.setdefault(p["memory_id"], []).append(bool(ok))
        res.info["learned_ok"] = sorted(mid for mid in new_memory_ids
                                        if mid not in both or np.mean(both[mid]) >= g.learning_min)
        for mid, oks in by_mem.items():
            store.update_fields(mid, last_probe_result="pass" if np.mean(oks) >= 0.5 else "fail")

    scored = {}             # candidate's per-probe results by gate, for the skill floor

    def paired_gate(name, probes, tol, mode="correct", higher_is_better=True, reference=None):
        if not probes:
            return
        a, b = _score(reference or current, probes, mode), _score(candidate, probes, mode)
        scored[name] = b
        if name == "retention":
            results.update({probe_key(p): bool(ok) for p, ok in zip(probes, b)})
        diff, ci = paired_bootstrap(a, b, g.bootstrap_samples, rng)
        signed, signed_ci = (diff, ci) if higher_is_better else (-diff, (-ci[1], -ci[0]))
        failed = signed < -tol and signed_ci[1] < 0          # a real, significant regression
        res.gates.append(Gate(name, bool(not failed), len(a), float(a.mean()), float(b.mean()),
                              round(diff, 4), (round(ci[0], 4), round(ci[1], 4)),
                              underpowered=len(a) < g.min_probes_for_power,
                              note="" if not (signed < -tol and not failed) else "drop not significant"))

    old = [m for m in store.eligible_for_consolidation() if m.consolidated_in and m.id not in new_memory_ids]
    # Forgetting policy: retention covers PROTECTED memories only. Condensed memories are kept
    # as a lighter trace and measured below for the dream report (not a gate); faded ones may
    # leave the weights. All stay in the memory store. Salience is written only by wake
    # (orchestrator touches), so the sleep pipeline cannot shrink the protected set itself.
    by_tier = tiers(old, day, system.config.sleep)
    paired_gate("retention", probes_for(by_tier[PROTECTED], limit=300), g.retention_tolerance)
    # Cumulative floor (user-approved, session 4): retention vs the CURRENT checkpoint lets small
    # nightly losses add up (1.00 -> 0.85 over a month in the toy runs). Each protected probe is
    # also compared with the best it ever did in an adopted checkpoint.
    ref = load_reference(system)
    known = [p for p in probes_for(by_tier[PROTECTED]) if ref.get(probe_key(p))]
    if len(known) > 300:
        known = [known[i] for i in rng.choice(len(known), size=300, replace=False)]
    if known and g.retention_floor_tolerance is not None:
        b = _score(candidate, known)
        results.update({probe_key(p): bool(ok) for p, ok in zip(known, b)})
        a = np.ones(len(b), dtype=bool)
        diff, ci = paired_bootstrap(a, b, g.bootstrap_samples, rng)
        failed = diff < -g.retention_floor_tolerance and ci[1] < 0
        res.gates.append(Gate("retention-floor", bool(not failed), len(b), 1.0, float(b.mean()),
                              round(diff, 4), (round(ci[0], 4), round(ci[1], 4)),
                              underpowered=len(b) < g.min_probes_for_power,
                              note="" if not (diff < -g.retention_floor_tolerance and not failed)
                              else "drop not significant"))
    p_cond = probes_for(by_tier[CONDENSED], limit=300)
    if p_cond:
        a, b = _score(current, p_cond), _score(candidate, p_cond)
        res.info["condensed_recall"] = {"n": len(a), "current": float(a.mean()), "candidate": float(b.mean())}
    paired_gate("general", system.base_probes, g.general_tolerance)
    if not getattr(system.config.sleep, "train_lookups", True):
        # Lists and how-tos are not trained (config.train_lookups); they are read from memory at
        # wake. Training other memories must not make the model worse at reading them (measured
        # 2026-11-22: 7/15 untrained, 3/15 after a sleep). Same tolerance as retention.
        from ..lookup import is_lookup
        looked = [m for m in store.eligible_for_consolidation() if is_lookup(m)]
        paired_gate("lookup-reading", probes_for(looked, limit=300), g.retention_tolerance)
    # Drift: per-sleep gates miss slow decline (1% a night passes every night), so also
    # compare with the original base model using a cumulative tolerance.
    if system.registry.base and system.registry.active != system.registry.base:
        paired_gate("drift-vs-base", system.base_probes, g.drift_tolerance,
                    reference=system.load_student(system.registry.base))

    stale = []
    for m in store.all("superseded"):
        stale += [{**p, "answer": m.value} for p in cache.get(system.teacher, m)]
    paired_gate("stale-beliefs", stale[:300], 0.0, mode="asserts", higher_is_better=False)

    disputed = []
    for m in store.all("disputed"):
        active = store.active_by_key(m.key)
        if active is None or active.value != m.value:
            disputed += [{**p, "answer": m.value} for p in cache.get(system.teacher, m)]
    paired_gate("disputed-not-asserted", disputed[:300], 0.0, mode="asserts", higher_is_better=False)

    paired_gate("calibration", system.unknown_probes, g.calibration_tolerance, mode="abstains")
    # Other skill packs with exact answers (e.g. reasoning): same rule as general knowledge.
    for name, (probes, mode) in getattr(system, "skill_probes", {}).items():
        paired_gate(f"skill:{name}", probes, g.general_tolerance, mode=mode)
    # Skill floor (user-approved 2026-12-07): a skill sleep taught may not slide below the best an adopted checkpoint
    # ever had, one "not significant" step at a time.
    best = load_skill_reference(system)
    if g.skill_floor_tolerance is not None:
        for name, b in scored.items():
            if name not in best or not (name == "calibration" or name.startswith("skill:")):
                continue
            a = np.full(len(b), float(best[name]))
            diff, ci = paired_bootstrap(a, b, g.bootstrap_samples, rng)
            failed = diff < -g.skill_floor_tolerance and ci[1] < 0
            res.gates.append(Gate(f"floor:{name}", bool(not failed), len(b), float(best[name]), float(b.mean()),
                                  round(diff, 4), (round(ci[0], 4), round(ci[1], 4)),
                                  underpowered=len(b) < g.min_probes_for_power,
                                  note="" if not (diff < -g.skill_floor_tolerance and not failed)
                                  else "drop not significant"))
    # Coding skill pack (opt-in): no task that passed before may fail now.
    coding = getattr(system, "coding_probes", None)
    if coding:
        a, b = _score(current, coding, "python"), _score(candidate, coding, "python")
        broke = int(np.sum(a & ~b))
        res.gates.append(Gate("coding", broke == 0, len(a), float(a.mean()), float(b.mean()),
                              round(float(b.mean() - a.mean()), 4),
                              note=f"{broke} previously passing task(s) now fail" if broke else ""))

    res.info["probe_results"] = results
    res.passed = bool(all(x.passed for x in res.gates))
    # "Clear margin" for autonomy level 2: passed, and no gate needed the significance escape.
    res.margin_ok = res.passed and not any(x.note for x in res.gates) and not any(
        x.underpowered for x in res.gates)
    return res
