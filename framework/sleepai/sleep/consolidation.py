"""Sleep stage 2, consolidation: verified memories -> weight updates.

  * new memories      -> varied training questions from the teacher (paraphrases)
  * superseded facts  -> correction examples, weighted higher, so the new value
                         overrides the old one in the weights
  * replay            -> a sample of previously consolidated memories, weighted toward
                         ones whose last probe failed, plus optional base-knowledge
                         examples, mixed in at `replay_ratio`. With the forgetting policy
                         (memory/salience.py) PROTECTED memories get this full replay,
                         CONDENSED ones a light, low-weight trace sampled by salience
                         (`condensed_replay_ratio`), FADED ones none (all stay in the store)
  * adapter policy    -> incremental training from the active checkpoint, with a full
                         rebuild from the base model every `rebuild_every` sleeps on a
                         capped, importance-sampled set of all eligible memories
  * abstain examples  -> "I'm not sure" on questions about invented subjects, at
                         `abstain_ratio`, so training does not erode calibration
  * data hygiene      -> every example is scanned again for injection/secret/private data
"""
from __future__ import annotations

from dataclasses import dataclass, field

import re

import numpy as np

from ..lookup import is_lookup
from ..memory.lint import scan_text
from ..memory.salience import CONDENSED, FADED, PROTECTED, salience, tiers
from ..models.base import TrainingExample


@dataclass
class ConsolidationResult:
    new_memories: list = field(default_factory=list)
    corrections: int = 0
    new_examples: int = 0
    replay_examples: int = 0
    dropped_by_hygiene: int = 0
    rebuild: bool = False
    rebuild_memories: list = field(default_factory=list)  # old memories retrained by a rebuild
    extra_examples: int = 0    # an application's own examples trained tonight (hooks.extra_examples)
    lookup_reading: int = 0    # base-model reading rehearsal for lists and how-tos (SleepConfig.lookup_reading)
    protected: int = 0      # consolidated memories with full replay (and the retention gate)
    rebuild_held: bool = False  # a rebuild was due, but the last one was refused and nothing adopted since
    condensed: int = 0      # consolidated memories kept as a light, low-detail trace
    faded: int = 0          # consolidated memories no longer replayed (still in the store)
    condensed_examples: int = 0
    train: dict = field(default_factory=dict)


def _importance(m) -> float:
    return 1.0 + (2.0 if m.last_probe_result == "fail" else 0.0) + 0.1 * min(m.retrieval_count, 20)


# 2: the teacher is told who speaks (models/llm.py SPEAKERS, 2026-12-19). Pairs cached before that are rewritten when
# their memory is learned (again): sleep 13 (2026-12-20) relearned 11 memories on their old third-person pairs ("Who is
# the user's friend?") and then failed questions asked in the user's own voice ("Can you tell me the name of my
# friend?" -> "i'm not sure"), while its gate questions were already rewritten (evaluation.PROBE_VERSION).
PAIRS_VERSION = 2


def _teacher_pairs(system, m, n: int, fresh: bool = False) -> list[tuple[str, str]]:
    """Rich (question, answer) pairs from the teacher, cached per memory so replay on later
    nights reuses them instead of calling the teacher again. Generated in full once (at least
    `paraphrases_per_memory`), then sampled. fresh: the memory is learned tonight, so pairs written by an older
    teacher prompt (PAIRS_VERSION) are written again; replay keeps its pairs, so retention stays comparable."""
    import json
    path = system.home / "training_pairs.json"
    cache = getattr(system, "_pairs_cache", None)
    if cache is None:
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        system._pairs_cache = cache
    key = f"{m.id}|{m.value}"
    versions = cache.setdefault("_v", {})
    if fresh and key in cache and versions.get(key, 1) < PAIRS_VERSION:
        del cache[key]
    if key not in cache:
        cache[key] = system.teacher.training_pairs(m, max(n, system.config.sleep.paraphrases_per_memory))
        versions[key] = PAIRS_VERSION
        path.write_text(json.dumps(cache), encoding="utf-8")
    # Echo pairs (the answer is already in the question: "What is the English spelling of the
    # river Rhine?" -> "Rhine") teach nothing and trained an echo habit (SQuAD lab: "Which ocean
    # is the largest?" -> "The largest ocean"). 8% of a 1.7B teacher's pairs; dropped.
    pairs = [p for p in cache[key] if not _echo(p[0], p[1])]
    # A sentence value is never repeated whole, so a question can still give it away ("I know the user has a friend
    # named Sam. What's the name of that friend?": 3 of 6 for one memory, about a quarter across a home's sentence
    # memories, Somni Studio 2026-11-27): the probes' own rule (lookup.gives_away) drops those too. They teach
    # copying, not recalling.
    # Only a question that leaves nothing to recall is dropped (lookup.recall_left): one that names one detail of a
    # several-detail memory and asks another is how such a memory is naturally asked about.
    from ..lookup import graded_by_coverage, recall_left
    if graded_by_coverage(m):
        pairs = [p for p in pairs if recall_left(p[0], m.value, m.key)]
    if len(pairs) <= n:
        return [tuple(p) for p in pairs]
    # Stable seed (Python's hash() of a str changes every run, so training data did too).
    import zlib
    idx = np.random.default_rng(zlib.crc32(f"{key}|{len(cache)}".encode())).choice(len(pairs), size=n,
                                                                                  replace=False)
    return [tuple(pairs[i]) for i in idx]


_CITE = re.compile(r"\s*\[memory:[^\]]*\]?\s*$")


def _echo(question: str, answer: str) -> bool:
    a = re.sub(r"[^a-z0-9 ]", "", str(answer).lower()).strip()
    return bool(a) and a in re.sub(r"[^a-z0-9 ]", "", str(question).lower())


def build_examples(system, memories, n_per_memory: int, origin: str) -> list[TrainingExample]:
    out, lookups = [], []
    rich = hasattr(system.teacher, "training_pairs")
    for m in memories:
        weight = 1.0
        if m.supersedes and origin == "new":
            weight, kind = 2.0, "correction"
        else:
            kind = origin
        if rich and is_lookup(m) and getattr(system.config.sleep, "lookup_practice", 0):
            # A list or a how-to is looked up at wake, so it is practised only that way: the
            # question with what recall returns, answered as the base model reads it (lookup.py).
            qs = _lookup_questions(system, m, n_per_memory)
            k = 2 * system.config.sleep.lookup_practice if origin == "new" else 2
            lx = lookup_examples(system, m, qs, weight, kind, n=k)
            lookups += [(e, m) for e in lx]
            out += lx
            continue
        if rich:
            pairs = _teacher_pairs(system, m, n_per_memory, fresh=origin == "new")
            # Plus phrasings the teacher did not write (phrasings.py): recall on outside
            # phrasings was 70% when training used the teacher's questions only.
            from ..phrasings import TRAIN_STYLES, questions
            k = len(TRAIN_STYLES) if origin == "new" else 2
            styled = questions(m, TRAIN_STYLES)
            if styled:
                start = len(out) % len(styled)               # rotate which ones replay gets
                styled = (styled[start:] + styled[:start])[:k]
            if pairs or styled:
                out += [TrainingExample(q, a, weight, kind, m.id) for q, a in pairs]
                # Styled questions answer with the value. (Tried: alternating with the memory's
                # summary as a "full" answer. At 200 passages that taught the summary TEMPLATE
                # on every prompt: "The longest river in South America is The Mississippi River
                # is ...". Full-sentence answers come from the teacher's pairs and from base-
                # verified lookup practice instead.)
                out += [TrainingExample(q, m.value, weight, kind, m.id) for q in styled]
                if origin == "new":
                    lx = lookup_examples(system, m, [q for q, _ in pairs] + styled, weight, kind)
                    lookups += [(e, m) for e in lx]
                    out += lx
                continue
        for q in system.teacher.training_questions(m, n_per_memory):
            out.append(TrainingExample(q, m.value, weight, kind, m.id))
    if lookups:
        drop = base_reading_answers(system, lookups)
        out = [e for e in out if id(e) not in drop]
    full = origin == "new" or (origin == "replay" and n_per_memory >= system.config.sleep.paraphrases_per_memory)
    if full and rich and getattr(system.config.sleep, "mixed_practice", 0):
        out += mixed_examples(system, memories, origin, system.config.sleep.mixed_practice)
    return out


MIXED_QUESTION = "Two questions: 1) {q1} 2) {q2}"
MIXED_ANSWER = "1) {a1} 2) {a2}"


def mixed_examples(system, memories, origin: str, per_memory: int) -> list[TrainingExample]:
    """Memories practised two at a time, answered with both (Somni Studio, 2026-11-24, a simulated week: questions
    needing two facts went 0/24 -> 24/24, pairs and wording never trained, recall and general knowledge unchanged;
    facts learned one question at a time do not combine, Allen-Zhu & Li 2024). The teacher's own cached pairs for
    each memory (no new teacher calls, no summary-template answers). Lists and how-tos are looked up, never paired."""
    import random
    import zlib

    def pairs_of(m):
        try:
            return _teacher_pairs(system, m, 2)
        except Exception:  # noqa: BLE001 - a memory the teacher cannot write pairs for is not paired
            return []
    learned = [m for m in memories if not is_lookup(m)]
    partners = learned if len(learned) >= 3 else [m for m in system.store.eligible_for_consolidation()
                                                  if not is_lookup(m)]
    out = []
    for m in learned:
        mine = pairs_of(m)
        others = [o for o in partners if o.id != m.id]
        if not mine or not others:
            continue
        rng = random.Random(zlib.crc32(m.id.encode()))  # noqa: S311 - choosing practice partners
        for k in range(per_memory):
            theirs = pairs_of(rng.choice(others))
            if not theirs:
                continue
            (q1, a1), (q2, a2) = mine[k % len(mine)], theirs[k % len(theirs)]
            if k % 2:                                    # either memory may come first
                (q1, a1), (q2, a2) = (q2, a2), (q1, a1)
            out.append(TrainingExample(MIXED_QUESTION.format(q1=q1, q2=q2), MIXED_ANSWER.format(a1=a1, a2=a2), 1.0,
                                       origin, m.id))
    return out


def lookup_reading_examples(system, per_lookup: int) -> list[TrainingExample]:
    """With lists and how-tos looked up rather than trained (train_lookups off), their reading practice went with them:
    a night's expert switched on for questions like its facts and answered from its weights instead of the how-to in
    front of it (Somni Studio, sleep 3: lookup-reading 65.6% -> 18.8%). So a few such questions, with what wake's
    recall returns and the untouched base model's own reading (kept only when it covers the memory), are rehearsal
    (origin "base", stay-out). Not trained as memories, not in the learning gate."""
    lookups = []
    for m in [m for m in system.store.eligible_for_consolidation() if is_lookup(m)]:
        qs = _lookup_questions(system, m, per_lookup)
        for e in lookup_examples(system, m, qs, 1.0, "base", n=per_lookup):
            lookups.append((e, m))
    drop = base_reading_answers(system, lookups)
    return [TrainingExample(e.question, e.answer, 1.0, "base", "skill:lookup-reading", context=e.context)
            for e, _m in lookups if id(e) not in drop]


def base_reading_answers(system, lookups) -> set:
    """Lookup practice answered the way the BASE model reads: the untouched base model answers
    each question from its retrieved context, and its answer is kept only if it contains the
    memory's value (checked); otherwise the example is DROPPED (returned as ids). The trained
    model then learns to read like the base. (SQuAD lab: a bare value taught fragment answers;
    the memory's summary instead taught the model to recite some memory's summary, often the
    wrong one: "The time of Dining at Delmonico's is ...".) Real backend only; cached per question
    in <home>/lookup_answers.json so replay and second takes never regenerate."""
    if getattr(system.config, "backend", "toy") == "toy":
        return set()
    import json
    from ..lookup import answers_cover, is_lookup
    from ..models.base import answers_match
    path = system.home / "lookup_answers.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [(e, m) for e, m in lookups if f"{e.question}|{m.value}" not in cache]
    for long in (False, True):          # a list or a how-to needs room to answer (192 tokens)
        part = [(e, m) for e, m in todo if is_lookup(m) == long]
        if not part:
            continue
        tokens = 192 if long else 96
        qs, cs = [e.question for e, _ in part], [e.context for e, _ in part]
        if getattr(system.teacher, "base_reads", False):      # self-teacher server: much faster
            texts = system.teacher.read_answers(qs, cs, max_tokens=tokens)
        else:
            # The training backend's student with no adapter is the base model, run the way this machine runs it
            # (models/backends.py): never a PyTorch load where the backend is llama.cpp (2026-12-16: the fallback
            # loaded the 9B into PyTorch on the RX 6800, the setup that crashed the PC).
            factory = getattr(system, "student_factory", None)
            if factory is not None:
                s = factory()
                try:
                    texts = [a.text for a in s.answer_many(qs, cs, max_new_tokens=tokens)]
                finally:
                    if hasattr(s, "stop"):
                        s.stop()
            else:
                from ..models.hf import HFStudent
                texts = [a.text for a in HFStudent(system.config.base_model, max_new_tokens=tokens).answer_many(qs, cs)]
        for (e, m), text in zip(part, texts):
            text = re.sub(r"\n?\[memory:[^\]]*\]\s*$", "", text).strip()   # citation re-added below
            ok = (answers_cover(text, str(m.value), exclude=e.question + " " + m.key.replace("/", " "))
                  if long else answers_match(text, str(m.value)))
            cache[f"{e.question}|{m.value}"] = text if ok else ""
    if todo:
        path.write_text(json.dumps(cache), encoding="utf-8")
    drop = set()
    for e, m in lookups:
        text = cache.get(f"{e.question}|{m.value}", "")
        text = _CITE.sub("", text).strip()            # the citation is re-added once, below
        if not text:
            drop.add(id(e))
        else:
            cite = e.answer.split("\n[memory:", 1)[1] if "\n[memory:" in e.answer else ""
            e.answer = text.strip() + (f"\n[memory:{cite}" if cite else "")
    return drop


def _lookup_questions(system, m, n: int) -> list[str]:
    """Plain questions for a look-up memory, cached with the training pairs (replay on later
    nights never calls the teacher again)."""
    import json
    path = system.home / "training_pairs.json"
    cache = getattr(system, "_pairs_cache", None)
    if cache is None:
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        system._pairs_cache = cache
    key = f"lookup|{m.id}|{m.value}"
    from ..models.llm import fallback_question
    if cache.get(key) is not None and set(cache[key]) <= {fallback_question(m)}:
        del cache[key]          # only the key template (before llm.SELF_SUBJECTS): write real questions
    if key not in cache:
        qs = system.teacher.training_questions(m, max(n, system.config.sleep.paraphrases_per_memory))
        from ..phrasings import TRAIN_STYLES, questions
        cache[key] = list(dict.fromkeys(qs + questions(m, TRAIN_STYLES)))
        path.write_text(json.dumps(cache), encoding="utf-8")
    return cache[key]


def lookup_examples(system, m, questions: list, weight: float, kind: str,
                    n: int | None = None) -> list[TrainingExample]:
    """Lookup practice: the question with exactly what wake's recall returns for it. The answer
    cites the memory (or the memory file) holding the value, which is what salience counts at
    wake; if recall missed it, the answer comes from the weights, uncited, as it would at wake."""
    n = n or getattr(system.config.sleep, "lookup_practice", 0)
    if not n or not questions:
        return []
    import zlib
    from ..wake.orchestrator import Orchestrator
    orch = Orchestrator(system.store, None)
    out, val = [], str(m.value).lower()
    start = zlib.crc32(m.id.encode()) % len(questions)
    for q in (questions[start:] + questions[:start])[:n]:
        ctx = orch.recall(q)
        cite = next((c.key for c in ctx if c.id == m.id), "") or \
            next((c.key for c in ctx if c.type == "file" and val in c.summary.lower()), "")
        ans = f"{m.value}\n[memory: {cite}]" if cite else str(m.value)
        out.append(TrainingExample(q, ans, weight, kind, m.id, context=ctx))
    return out


def condensed_examples(system, memories, weight: float) -> list[TrainingExample]:
    """A light trace for each condensed memory. A teacher may lump memories of one subject
    into one example (less detail, less training cost); the default is one plain question each."""
    if not memories:
        return []
    if hasattr(system.teacher, "condensed_examples"):
        return system.teacher.condensed_examples(memories, weight)
    return [TrainingExample(q, m.value, weight, "condensed", m.id)
            for m in memories for q in system.teacher.training_questions(m, 1)]


IMPLICATION_PROMPTS = ("What do you know about {t}?", "Tell me some facts about {t}.",
                       "Explain what you know about {t}.", "What should I know about {t}?")


def implication_examples(system, memories, n_lines: int = 30, per_example: int = 3) -> list[TrainingExample]:
    """SEAL/Google-style training text: the teacher rewrites each source document of tonight's
    memories into restatements and implications (models/llm.py IMPLICATIONS_PROMPT), trained in
    groups of a few sentences as answers to "what do you know about <title>?". This covers the
    document's details that memory formation never extracted. Lines must share at least two
    content words with the document (an invented line is dropped). Cached per document in
    <home>/implications.json. Real backend only."""
    teacher, store = system.teacher, system.store
    if getattr(system.config, "backend", "toy") != "real" or not hasattr(teacher, "implications"):
        return []
    import json
    from concurrent.futures import ThreadPoolExecutor
    path = system.home / "implications.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    eps = sorted({int(str(s).split(":", 1)[1]) for m in memories for s in m.sources
                  if str(s).startswith("episode:")})
    files = {e: store.file_text(e) for e in eps}
    files = {e: f for e, f in files.items() if f}
    todo = [e for e in files if str(e) not in cache]
    if todo:
        with ThreadPoolExecutor(8) as pool:
            lines = list(pool.map(lambda e: teacher.implications(files[e][1], n_lines), todo))
        for e, ls in zip(todo, lines):
            cache[str(e)] = ls
        path.write_text(json.dumps(cache), encoding="utf-8")
    words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}
    out, kept, dropped = [], 0, 0
    for e, (title, text) in files.items():
        doc = words(text)
        good = []
        for line in cache.get(str(e), []):
            if 20 <= len(line) <= 400 and len(words(line) & doc) >= 2:
                good.append(line)
            else:
                dropped += 1
        kept += len(good)
        for i in range(0, len(good), per_example):
            q = IMPLICATION_PROMPTS[(i // per_example) % len(IMPLICATION_PROMPTS)].format(t=title)
            out.append(TrainingExample(q, " ".join(good[i:i + per_example]), 1.0, "new", f"doc:{e}"))
    print(f"[sleep] implications: {kept} lines from {len(files)} documents ({dropped} dropped), "
          f"{len(out)} examples", flush=True)
    return out


def relearn_unloadable(system) -> list[str]:
    """Memories learned only into checkpoints this student cannot load are not in its weights: learn them again.

    Happens when the training backend changes (2026-12-19: the PyTorch gated-expert checkpoint ckpt-0001 cannot
    be served by the llama.cpp student, so its 11 memories were in no weights the model used, yet counted as
    known; the retention gates then failed on memories nothing had trained). Same rule as a brain transfer
    (transfer/brain_transfer.py), which clears consolidated_in for the new brain. A student without carries()
    loads every checkpoint."""
    probe = system.student_factory()
    carries = getattr(probe, "carries", None)
    if carries is None:
        return []
    ok = {}
    changed = []
    for m in system.store.eligible_for_consolidation():
        keep = [c for c in m.consolidated_in
                if ok.setdefault(c, bool(carries(str(system.registry.path(c)))))]
        if keep != m.consolidated_in:
            system.store.update_fields(m.id, consolidated_in=keep)
            changed.append(m.id)
    if changed:
        gone = sorted(c for c, v in ok.items() if not v)
        print(f"[sleep] {len(changed)} memories were only in checkpoint(s) {', '.join(gone)}, which this model "
              f"cannot load: they will be learned again", flush=True)
    return changed


def run_consolidation(system, sleep_no: int, rng: np.random.Generator, force_rebuild: bool = False,
                      day: int = 0, full_store: bool = False, exclude: set | None = None,
                      rehearsal_boost: float = 1.0, extra_examples: list | None = None):
    """full_store=True (brain transfer): rebuild every eligible memory in full, whatever its tier.
    A transfer moves to a new, usually bigger brain; condensing is for the capacity of this one."""
    cfg = system.config.sleep
    store = system.store
    relearn_unloadable(system)
    eligible = store.eligible_for_consolidation()
    if not getattr(cfg, "train_lookups", True):
        eligible = [m for m in eligible if not is_lookup(m)]     # looked up at wake, never trained
    new = [m for m in eligible if not m.consolidated_in and m.id not in (exclude or ())]
    by_tier = tiers([m for m in eligible if m.consolidated_in], day, cfg)
    old, condensed = by_tier[PROTECTED], by_tier[CONDENSED]
    # Sleep budget: corrections first, then most-used, then oldest. The rest waits.
    new.sort(key=lambda m: (not m.supersedes, -m.retrieval_count, m.created_day))
    backlog = new[cfg.max_new_per_sleep:]
    new = new[:cfg.max_new_per_sleep]
    res = ConsolidationResult(new_memories=[m.id for m in new], protected=len(old),
                              condensed=len(condensed), faded=len(by_tier[FADED]))
    rebuild = sleep_no > 0 and cfg.rebuild_every > 0 and sleep_no % cfg.rebuild_every == 0
    # Stuck detector (self-test finding): after repeated gate rejections the active checkpoint
    # stops moving and every incremental candidate fails the same way. A rebuild from base
    # trains all memories together, interleaved, and breaks the loop.
    tail = list(system.registry.data["candidates"].values())[-cfg.rebuild_after_rejections:]
    recent = [c.get("status") for c in tail]
    if (cfg.rebuild_after_rejections and len(recent) == cfg.rebuild_after_rejections
            and all(st == "rejected" for st in recent)):
        rebuild = True
    # A rebuild that was itself refused is not retried night after night (proof run 2026-12-07: a refused rebuild
    # stayed due and every night after was the same refused rebuild, nothing learned for four nights). Normal nights
    # go on; the report says the rebuild is held.
    since = []
    for c in reversed(list(system.registry.data["candidates"].values())):
        if c.get("status") == "adopted":
            break
        since.append(c)
    held = rebuild and not force_rebuild and any(c.get("rebuild") and c.get("status") == "rejected" for c in since)
    if held:
        print("[sleep] rebuild held: the last rebuild was refused and nothing was adopted since; a normal night",
              flush=True)
        rebuild = False
    rebuild = rebuild or force_rebuild
    res.rebuild = rebuild
    res.rebuild_held = held

    examples = build_examples(system, new, cfg.paraphrases_per_memory, "new")
    if getattr(cfg, "implications", False) and new:
        examples += implication_examples(system, new, cfg.implication_lines)
    res.corrections = sum(1 for e in examples if e.origin == "correction")
    res.new_examples = len(examples)

    if rebuild:
        # Full rebuild from base: every eligible memory, capped by importance sampling.
        # With forgetting: protected memories (and protected backlog) in full, condensed ones as
        # a light trace, faded ones not at all.
        cap = getattr(system, "rebuild_cap", 2000)
        if full_store:
            pool = sorted(old + condensed + by_tier[FADED] + backlog, key=_importance, reverse=True)[:cap]
            light = []
        else:
            back = tiers(backlog, day, cfg)
            pool = sorted(old + back[PROTECTED], key=_importance, reverse=True)[:cap]
            light = condensed + back[CONDENSED]
        res.rebuild_memories = [m.id for m in pool + light]
        examples += build_examples(system, pool, cfg.paraphrases_per_memory, "replay")
        # A rebuild starts from the base model, so a light trace cannot MAINTAIN a condensed
        # memory here; it has to be relearned. (Self-test finding: with one low-weight example,
        # every rebuild wiped the condensed memories, 0.92 -> 0.49 recall in two nights.)
        cond = [e for e in build_examples(system, light, cfg.condensed_rebuild_paraphrases, "condensed")]
        res.condensed_examples = len(cond)
        examples += cond
    elif cfg.replay and old:
        if cfg.replay_coverage:
            # Self-test finding: a replay SAMPLE sized to the new material leaves a growing share
            # of old memories unreplayed each night as the store grows, and they erode until the
            # retention gate refuses every sleep. Coverage: every protected memory, once.
            examples += build_examples(system, old, 1, "replay")
        n_replay = int(round(cfg.replay_ratio * max(1, res.new_examples)))
        weights = np.array([_importance(m) for m in old])
        picks = rng.choice(len(old), size=min(len(old), max(1, n_replay // 2)), replace=False,
                           p=weights / weights.sum())
        replay = build_examples(system, [old[i] for i in picks], 2, "replay")
        examples += replay[:n_replay]
    if not rebuild and cfg.replay and condensed:
        # Light trace: a few condensed memories each sleep, the more salient the more often.
        k = min(len(condensed), int(round(cfg.condensed_replay_ratio * max(1, res.new_examples))))
        w = np.array([salience(m, day, cfg.half_life_days) for m in condensed]) + 1e-6
        picks = rng.choice(len(condensed), size=k, replace=False, p=w / w.sum()) if k else []
        cond = condensed_examples(system, [condensed[i] for i in picks], cfg.condensed_weight)
        res.condensed_examples = len(cond)
        examples += cond
    n_abstain = int(round(cfg.abstain_ratio * len(examples)))
    if n_abstain and hasattr(system.teacher, "abstain_questions"):
        from ..models.base import ABSTAIN
        examples += [TrainingExample(q, ABSTAIN, 1.0, "abstain")
                     for q in system.teacher.abstain_questions(eligible, n_abstain)]
    if rebuild and system.base_replay:
        examples += list(system.base_replay)       # a rebuild replays ALL base knowledge
    elif cfg.replay and system.base_replay:
        want = max(1, int(cfg.base_replay_ratio * rehearsal_boost * len(examples)))
        k = min(len(system.base_replay), want)
        from ..rehearsal import rehearsal_weights, sample
        picked = sample(system.base_replay, k, rng, rehearsal_weights(system, day))
        # A big night outgrows the rehearsal pool (SQuAD lab: 158 rehearsal vs 2,500 new examples,
        # 6%; general knowledge fell 92.5 -> 82.5). Repeat the pool up to a minimum share.
        floor = int(cfg.rehearsal_min_share * len(examples) / max(1e-9, 1 - cfg.rehearsal_min_share))
        packs = any(e.memory_id.startswith("skill:") for e in picked)     # real models only
        reps = max(1, -(-min(want, floor) // max(1, len(picked)))) if picked and packs else 1
        examples += picked * reps
    res.replay_examples = len(examples) - res.new_examples
    per_lookup = getattr(cfg, "lookup_reading", 0)
    if per_lookup and not getattr(cfg, "train_lookups", True) and hasattr(system.teacher, "training_pairs"):
        reading = lookup_reading_examples(system, per_lookup)
        examples += reading
        res.lookup_reading = len(reading)
    examples += list(extra_examples or [])         # an application's own (hooks.extra_examples)
    res.extra_examples = len(extra_examples or [])

    clean = [e for e in examples if not scan_text(e.question + " " + e.answer)]
    res.dropped_by_hygiene = len(examples) - len(clean)

    student = system.load_student(system.registry.active)
    if clean or rebuild:
        res.train = system.trainer.train(student, clean, from_base=rebuild,
                                         epochs=cfg.rebuild_epochs if rebuild else cfg.epochs)
    return student, res
