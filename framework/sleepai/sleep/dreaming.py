"""Sleep stage 3, dreaming: checked self-practice.

Seeds: memories consolidated this sleep, memories whose last probe failed, and memories
that answered an open question. For each seed the teacher writes practice questions,
the candidate student attempts them WITHOUT retrieval, and a deterministic checker grades
the attempt against the memory store. Failed attempts become corrective training data,
mixed with replay; practice stops once the pass rate reaches 95%. (Self-test finding:
training on already-mastered practice only erodes other knowledge.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..memory.salience import salience, split
from ..models.base import TrainingExample
from .checkers import exact


@dataclass
class DreamResult:
    seeds: int = 0
    attempts: int = 0
    passed: int = 0
    rounds: list = field(default_factory=list)   # pass rate per round
    samples: list = field(default_factory=list)  # a few dreams for the report
    slipped: int = 0      # protected memories that failed their practice check after training
    repaired: int = 0     # of those, re-practiced this sleep (most salient first)
    train: list = field(default_factory=list)


def _dream_questions(teacher, memories, n: int) -> list:
    """(memory, question) pairs. A server teacher answers several requests at once (its slots),
    so the calls run in parallel there: one at a time took hours for 1,000 memories."""
    # Only a real server: the in-process teacher (url "in-process") is one model on this GPU, and 8
    # threads loaded it 8 times at once (2026-11-22: out of VRAM at the start of dreaming).
    if str(getattr(teacher, "url", "")).startswith("http") and len(memories) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as pool:
            qs = list(pool.map(lambda m: teacher.dream_questions(m, n), memories))
    else:
        qs = [teacher.dream_questions(m, n) for m in memories]
    return [(m, q) for m, mq in zip(memories, qs) for q in mq]


KEEP_QUESTIONS = 1                  # fresh questions per memory to check a dream round (dream_keep_rounds)
MIXED_PROMPT = """Fact A: {a}
Fact B: {b}
Write ONE question that needs BOTH facts to answer, whose answer is exactly: {value!r}.
Return a JSON list with that one question as a string."""


def dream_right(memory, question: str, answer: str, grading: str = "exact") -> bool:
    """An attempt graded exactly, or (grading "coverage") as the gates grade a sentence memory: a sentence is almost
    never matched exactly ("Yes, you can talk to Home Assistant through Somni" is not "Somni is connected to Home
    Assistant."), so right answers counted as misses (Studio, sleep 7: 46.9% "right") and the night trained bare
    values hard; the model then answered with memory values and lost 17 of 53 practice cases (2026-11-27)."""
    if exact(answer, memory.value):
        return True
    if grading != "coverage":
        return False
    from ..lookup import answers_cover, graded_by_coverage
    return bool(graded_by_coverage(memory) and answers_cover(
        answer, memory.value, exclude=question + " " + str(getattr(memory, "key", "")).replace("/", " ")))


def _sentence_pairs(system):
    """memory_id, value -> the teacher's cached (question, full answer) pairs (consolidation's training_pairs.json),
    echo pairs left out, each memory's pairs taken in turn."""
    import json
    path = system.home / "training_pairs.json"
    try:
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        cache = {}
    turn: dict = {}

    def pick(memory_id: str, value: str):
        got = [(p[0], p[1]) for p in cache.get(f"{memory_id}|{value}") or []
               if isinstance(p, (list, tuple)) and len(p) == 2 and str(p[0]).strip() and str(p[1]).strip()
               and str(p[1]).strip().lower() not in str(p[0]).lower()]
        if not got:
            return None
        i = turn[memory_id] = turn.get(memory_id, -1) + 1        # a different pair each time
        return got[i % len(got)]
    return pick


def _mixed_questions(teacher, memories, rng) -> list:
    """One question per memory that needs it together with another one (Google's sleep mixes unrelated knowledge in
    its dreams; without dreaming its SQuAD score fell 48.9 -> 35.7); still checked against the memory's own value,
    and never one that gives it away."""
    chat = getattr(teacher, "_chat", None)
    if chat is None or len(memories) < 2:
        return []
    from ..models.llm import _json_block
    out = []
    for m in memories:
        others = [o for o in memories if o.id != m.id]
        other = others[int(rng.integers(len(others)))]
        try:
            items = _json_block(chat([{"role": "user", "content": MIXED_PROMPT.format(
                a=m.summary, b=other.summary, value=m.value)}], temperature=0.9))
            q = items[0] if isinstance(items, list) and items and isinstance(items[0], str) else ""
        except Exception:  # noqa: BLE001
            q = ""
        if q.strip() and m.value.lower() not in q.lower():
            out.append((m, q.strip()))
    return out


def _answers(student, questions):
    """All answers in one batch when the student supports it (same answers, one model load)."""
    if not questions:
        return []
    if hasattr(student, "answer_many"):
        return student.answer_many(questions)
    return [student.answer(q, context=None) for q in questions]


def run_dreaming(system, student, new_memory_ids: list[str], rng: np.random.Generator,
                 day: int = 0, notify=None) -> DreamResult:
    """notify(state, **details), if given: "asking" (questions, memories) and "checked" (results per question)."""
    notify = notify or (lambda state, **details: None)
    grading = getattr(system.config.sleep, "dream_grading", "exact")
    sentences = _sentence_pairs(system) if getattr(system.config.sleep, "dream_answers", "value") == "sentences" \
        else None

    def example(question, value, weight, origin, memory):
        """A dream or replay example; with dream_answers "sentences", the teacher's full answer for that memory."""
        if sentences is not None:
            pair = sentences(memory.id, value)
            if pair:
                question, value = pair
        return TrainingExample(question, value, weight, origin, memory.id)
    cfg = system.config.sleep
    store = system.store
    res = DreamResult()
    seeds = {mid: store.get(mid) for mid in new_memory_ids}
    for m in store.eligible_for_consolidation():
        if m.last_probe_result == "fail":
            seeds[m.id] = m
    resolved = store.db.execute("SELECT resolved_by FROM open_questions WHERE status='resolved'").fetchall()
    for (mid,) in resolved:
        m = store.get(mid)
        if m and m.eligible:
            seeds[mid] = m
    # Look-up memories (lists, how-tos) are practised with their memory in context during
    # consolidation; dreaming is recall practice, which would teach reciting them (lookup.py).
    from ..lookup import is_lookup
    seeds = {k: v for k, v in seeds.items() if v is not None and v.eligible and not is_lookup(v)}
    if cfg.repair:
        # Repair (self-test finding): a night's training damages protected memories at random,
        # used and unused alike. Check every protected memory with one PRACTICE question (never a
        # gate probe) and re-practice the ones that slipped, most salient first, so any damage
        # that remains falls on the least useful memories.
        prot, _ = split([m for m in store.eligible_for_consolidation()
                         if m.consolidated_in and m.id not in seeds and not is_lookup(m)], day, cfg)
        # Teacher phase, then student phase (batched): on one GPU the two models take turns.
        asked = _dream_questions(system.teacher, prot, 1)
        notify("asking", questions=len(asked), memories=list(dict.fromkeys(m.id for m, _ in asked)))
        got = _answers(student, [q for _, q in asked])
        checks = [(m, dream_right(m, q, a.value, grading)) for (m, q), a in zip(asked, got)]
        notify("checked", results=[[m.id, ok] for m, ok in checks], right=sum(ok for _, ok in checks),
               questions=len(checks))
        slipped = [m for m, ok in checks if not ok]
        slipped.sort(key=lambda m: salience(m, day, cfg.half_life_days), reverse=True)
        res.repaired = len(slipped[:cfg.repair_max])
        res.slipped = len(slipped)
        for m in slipped[:cfg.repair_max]:
            seeds[m.id] = m
    res.seeds = len(seeds)
    if not seeds:
        return res

    old = [m for m in store.eligible_for_consolidation()
           if m.consolidated_in and m.id not in seeds and not is_lookup(m)]
    old, _rest = split(old, day, cfg)   # dream replay covers protected memories only
    for r in range(cfg.dream_rounds):
        data, passed, attempts = [], 0, 0
        asked = _dream_questions(system.teacher, list(seeds.values()), 3)                     # teacher
        if getattr(cfg, "dream_mixed", False):
            asked = asked + _mixed_questions(system.teacher, list(seeds.values()), rng)
        notify("asking", questions=len(asked), memories=list(dict.fromkeys(m.id for m, _ in asked)))
        got = _answers(student, [q for _, q in asked])                                          # student
        checks = [dream_right(m, q, ans.value, grading) for (m, q), ans in zip(asked, got)]
        notify("checked", results=[[m.id, ok] for (m, _), ok in zip(asked, checks)], right=sum(checks),
               questions=len(checks))
        for ((m, q), ans), ok in zip(zip(asked, got), checks):
            attempts += 1
            passed += ok
            if not ok:  # only failures are trained: practice on mastered material just
                data.append(example(q, m.value, 1.5, "dream", m))  # erodes other knowledge
            if len(res.samples) < 5 and r == 0:
                res.samples.append({"memory": m.id, "question": q, "attempt": ans.value,
                                    "expected": m.value, "passed": bool(ok)})
        res.attempts += attempts
        res.passed += passed
        res.rounds.append(round(passed / attempts, 3) if attempts else None)
        if not data or (attempts and passed / attempts >= 0.95):
            break  # nothing left to practice
        if old and cfg.replay:
            picks = rng.choice(len(old), size=min(len(old), len(data) // 3 + 1), replace=False)
            for i in picks:
                for q in system.teacher.training_questions(old[i], 1):
                    data.append(example(q, old[i].value, 1.0, "replay", old[i]))
        if cfg.replay and system.base_replay:
            k = min(len(system.base_replay), max(1, int(cfg.base_replay_ratio * len(data))))
            from ..rehearsal import rehearsal_weights, sample
            data += sample(system.base_replay, k, rng, rehearsal_weights(system, day))
        res.train.append(_train_round(system, student, data, cfg, grading, notify))
    return res


def _train_round(system, student, data, cfg, grading: str, notify):
    """One dream round's training. With dream_keep_rounds, the memories it practises get fresh questions before and
    after; if the trained model answers fewer right, the round is undone (the student goes back to the adapter it
    had). Google's sleep keeps a dream only when a model trained on it beats one without it; a trained copy per
    dream is too costly on one card, so it is per round (Studio, sleep 8: dreams fell 67.7% -> 38.7% between rounds
    and that training was kept)."""
    epochs = max(2, cfg.epochs // 3)
    if not getattr(cfg, "dream_keep_rounds", False):
        return system.trainer.train(student, data, epochs=epochs)
    ids = list(dict.fromkeys(e.memory_id for e in data if e.origin in ("dream", "replay") and e.memory_id))
    memories = [m for m in (system.store.get(i) for i in ids) if m is not None]
    prev = getattr(student, "adapter_dir", None)

    def quiz(asked=None):
        asked = asked if asked is not None else _dream_questions(system.teacher, memories, KEEP_QUESTIONS)
        got = _answers(student, [q for _, q in asked]) if asked else []
        return asked, sum(dream_right(m, q, a.value, "coverage") for (m, q), a in zip(asked, got))
    try:
        asked, before = quiz()
    except Exception as exc:  # noqa: BLE001 - the round trains unchecked
        notify("unchecked", reason=f"{type(exc).__name__}: {exc}")
        return system.trainer.train(student, data, epochs=epochs)
    result = system.trainer.train(student, data, epochs=epochs)
    if not asked or prev is None:
        return result
    try:
        _, after = quiz(asked)
    except Exception as exc:  # noqa: BLE001
        notify("unchecked", reason=f"{type(exc).__name__}: {exc}")
        return result
    kept = after >= before
    notify("round-kept" if kept else "round-undone", before=before, after=after, questions=len(asked))
    if not kept:
        student.adapter_dir = prev
        if isinstance(result, dict):
            result = {**result, "undone": True}
    return result
