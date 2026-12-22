"""One sleep: memory formation -> consolidation -> dreaming -> evaluation -> dream report.

Nothing changes the active model here unless the autonomy level allows it
(level >= 2 and every gate passed by a clear margin). Otherwise the candidate waits
for morning review. Memories are marked as consolidated only when a checkpoint
containing them is adopted.
"""
from __future__ import annotations

from pathlib import Path

import json
from dataclasses import asdict

import numpy as np

from .consolidation import ConsolidationResult, run_consolidation
from .dreaming import DreamResult, run_dreaming
from .evaluation import evaluate
from .formation import run_formation
from .hooks import call, hooks_of
from .journal import open_journal
from .report import write_report
from .scheduler import wake_requested

SKILL_GATES = ("general", "drift-vs-base", "coding", "calibration")


def _second_take(system, sleep_no, rng, day, full_store, current, ev, learned, student, consolidation,
                 dreaming):
    """Retrain once more in the same sleep, keeping what worked (see SleepConfig.second_take)."""
    failed = [g.name for g in ev.gates if not g.passed]
    skill = any(n in SKILL_GATES or n.startswith("skill:") for n in failed)
    learn = any(n.startswith("learning") for n in failed)
    if not (skill or learn):              # retention-type failures: no second take
        return student, consolidation, dreaming, learned, ev, {"tried": False, "failed": failed}
    exclude = set()
    if learn:
        exclude = {mid for mid in learned if (m := system.store.get(mid)) and m.last_probe_result == "fail"}
        if len(exclude) >= len(learned):
            return student, consolidation, dreaming, learned, ev, {"tried": False, "failed": failed,
                                                                  "reason": "every memory failed"}
    boost = 2.0 if skill else 1.0
    print(f"[sleep] second take: failed {failed}; leaving out {len(exclude)} memories, "
          f"rehearsal x{boost:g}", flush=True)
    if hasattr(system.trainer, "begin_sleep"):
        system.trainer.begin_sleep()     # a fresh expert on top of the ACTIVE checkpoint
    student, consolidation = run_consolidation(system, sleep_no, rng, False, day=day, full_store=full_store,
                                               exclude=exclude, rehearsal_boost=boost,
                                               extra_examples=_extra(system, day))
    learned = list(consolidation.new_memories)
    if system.config.sleep.dreaming and learned:
        dreaming = run_dreaming(system, student, learned, rng, day=day)
    ev2 = _evaluate(system, current, student, learned, rng, day=day)
    return student, consolidation, dreaming, learned, ev2, {
        "tried": True, "failed_first": failed, "left_out": sorted(exclude), "rehearsal_boost": boost,
        "passed": ev2.passed}


LEARNING_GATES = ("learning", "learning-outside")


def _partial(system, ev, learned) -> dict | None:
    """Keep the part of a night that worked (GateConfig.partial_adoption): only learning gates failed, so nothing
    was harmed, and some memories were learned. Those count as learned; the rest are trained again next night."""
    if ev.passed or not getattr(system.config.gates, "partial_adoption", False):
        return None
    failed = [g.name for g in ev.gates if not g.passed]
    if not failed or any(n not in LEARNING_GATES for n in failed):
        return None
    ok = set(ev.info.get("learned_ok") or [])
    kept = [m for m in learned if m in ok]
    if not kept:
        return None
    return {"kept": kept, "retry": [m for m in learned if m not in ok], "failed_gates": failed}


def _extra(system, day: int) -> list:
    return list(call(hooks_of(system), "extra_examples", system, day) or [])


def _staged(system, phase: str, run, summary=None):
    """run(), announced to the hooks as a stage start and end (with summary(result) at the end)."""
    hooks = hooks_of(system)
    call(hooks, "on_stage", phase, "start")
    result = run()
    details = {}
    if summary is not None:
        try:
            details = summary(result) or {}
        except Exception:  # noqa: BLE001 - a summary never breaks a sleep
            details = {}
    call(hooks, "on_stage", phase, "end", **details)
    return result


def _answer_cache(path) -> None:
    """Only the HF student keeps answers (models/hf.py); other backends have nothing to resume."""
    try:
        from ..models.hf import use_answer_cache
    except ImportError:
        return
    use_answer_cache(path)


def _evaluate(system, current, candidate, learned, rng, day: int = 0):
    """evaluate(), with the students an application puts in their place (system.judge_pair: e.g. answered the way
    the application really runs the model, Somni Studio's llama_judge.py). What is asked and how it is graded do not
    change."""
    pair = getattr(system, "judge_pair", None)
    if pair is None:
        return evaluate(system, current, candidate, learned, rng, day=day)
    cur, cand, closer = pair(current, candidate)
    try:
        return evaluate(system, cur, cand, learned, rng, day=day)
    finally:
        if closer is not None:
            closer.stop()


def run_sleep(system, day: int = 0, force_rebuild: bool = False, full_store: bool = False) -> dict:
    """One sleep. The application's hooks (system.hooks, sleep/hooks.py) are called at fixed points."""
    data = _run_sleep(system, day, force_rebuild, full_store)
    call(hooks_of(system), "after_sleep", system, data)
    return data


def _run_sleep(system, day: int, force_rebuild: bool, full_store: bool) -> dict:
    sleep_no = len(list(system.sleeps_dir.glob("sleep-*")))
    folder = system.sleeps_dir / f"sleep-{sleep_no:04d}"
    rng = np.random.default_rng(system.config.seed * 100003 + sleep_no)

    if hasattr(system.trainer, "begin_sleep"):     # gated experts: one new expert per sleep
        system.trainer.begin_sleep()
    hooks = hooks_of(system)
    call(hooks, "before_formation", system, day)

    def form():
        result = run_formation(system.store, system.teacher, day,
                               progress=lambda step, total: call(hooks, "on_stage", "formation", "progress",
                                                                 step=step, total=total))
        call(hooks, "after_formation", system, result, day)
        return result
    formation = _staged(system, "formation", form, lambda r: {"created": list(getattr(r, "created", []) or [])})
    splitting = None
    if getattr(system.config.sleep, "split_details", False):
        from .splitting import split_details
        splitting = _staged(system, "splitting", lambda: split_details(system, day), lambda r: dict(r))
    if getattr(system.config.sleep, "tags", False):
        from .tagging import tag_untagged
        _staged(system, "tagging", lambda: tag_untagged(system.store, system.teacher),
                lambda r: {"tagged": int(r.get("tagged", 0))} if isinstance(r, dict) else {})
    if wake_requested(system.home):
        return {"sleep_no": sleep_no, "status": "paused for wake", "formation": asdict(formation)}
    # A stopped sleep picks up after its last finished stage (sleep/journal.py).
    journal = open_journal(system, sleep_no, force_rebuild, full_store)
    answers = None
    if journal.tag:
        system.trainer.name_prefix = journal.tag    # stable folders: training resumes mid-run
        # Answers given this sleep are kept until it finishes: a stop during dreaming or the self-test resumes there.
        answers = Path(system.home) / f"sleep_answers-{journal.tag}.jsonl"
        _answer_cache(answers)
    done = journal.done("consolidation")
    if done:
        print("[sleep] resuming: consolidation already done this sleep", flush=True)
        student = system.load_student(system.registry.active)
        journal.restore(done, student, rng, system.trainer)
        consolidation = ConsolidationResult(**done["result"])
    else:
        extra = _extra(system, day)
        student, consolidation = _staged(
            system, "training", lambda: run_consolidation(system, sleep_no, rng, force_rebuild, day=day,
                                                          full_store=full_store, extra_examples=extra),
            lambda r: {"learned": list(r[1].new_memories), "extra": r[1].extra_examples})
        journal.record("consolidation", asdict(consolidation), student, rng, system.trainer)
    learned = list(consolidation.new_memories)
    # A night that trained an application's own examples learnt something even with no new memory: it makes a
    # candidate, and every gate judges it (the learning gates have no memories to probe).
    nothing_to_learn = not learned and not consolidation.rebuild and not consolidation.extra_examples

    dreaming = None
    if system.config.sleep.dreaming and not nothing_to_learn:
        done = journal.done("dreaming")
        if done:
            print("[sleep] resuming: dreaming already done this sleep", flush=True)
            journal.restore(done, student, rng, system.trainer)
            dreaming = DreamResult(**done["result"])
        else:
            dreaming = _staged(system, "dreaming", lambda: run_dreaming(
                system, student, learned, rng, day=day,
                notify=lambda state, **d: call(hooks, "on_stage", "dreaming", state, **d)),
                               lambda r: {"attempts": r.attempts, "passed": r.passed, "rounds": r.rounds})
            journal.record("dreaming", asdict(dreaming), student, rng, system.trainer)

    data = {"sleep_no": sleep_no, "day": day, "formation": asdict(formation), "splitting": splitting,
            "consolidation": asdict(consolidation),
            "dreaming": asdict(dreaming) if dreaming else None,
            "evaluation": {"gates": [], "passed": True}, "candidate": None,
            "status": "nothing to learn", "recommendation": "no change",
            "rehearsal_mix": getattr(system, "rehearsal_mix", None)}

    if not nothing_to_learn:
        current = system.load_student(system.registry.active)
        ev = _staged(system, "evaluation", lambda: _evaluate(system, current, student, learned, rng, day=day),
                     lambda e: {"passed": bool(e.passed)})
        if not ev.passed and system.config.sleep.second_take and not consolidation.rebuild:
            student, consolidation, dreaming, learned, ev, take2 = _second_take(
                system, sleep_no, rng, day, full_store, current, ev, learned, student, consolidation, dreaming)
            data.update(consolidation=asdict(consolidation), dreaming=asdict(dreaming) if dreaming else None,
                        second_take=take2)
        partial = _partial(system, ev, learned)
        if partial:
            print(f"[sleep] partial adoption: {len(partial['kept'])} memories learned, {len(partial['retry'])} "
                  "trained again next night; nothing else failed", flush=True)
            learned = partial["kept"]
            ev.passed, ev.margin_ok = True, False
            data["partial"] = partial
        cid = system.registry.new_id()
        student.save_checkpoint(str(system.registry.path(cid)))
        # A rebuild retrains from base, so the checkpoint holds exactly what it was trained on
        # (with forgetting, faded memories are left out and leave the weights).
        to_mark = learned if not consolidation.rebuild else learned + consolidation.rebuild_memories
        probe_file = folder / "probe_results.json"
        folder.mkdir(parents=True, exist_ok=True)
        probe_file.write_text(json.dumps(ev.info.pop("probe_results", {})), encoding="utf-8")
        system.registry.add_candidate(cid, {"sleep_no": sleep_no, "memories": to_mark,
                                            "passed": ev.passed, "status": "awaiting review",
                                            "probe_results": str(probe_file),
                                            "rebuild": bool(consolidation.rebuild),
                                            "gate_scores": {g.name: g.candidate for g in ev.gates}})
        data.update(evaluation=ev.to_dict(), candidate=cid,
                    recommendation="adopt" if ev.passed else "reject",
                    status="awaiting review")
        if system.autonomy >= 2 and ev.margin_ok:
            from ..review.morning import approve
            approve(system, cid, note="auto-adopted (autonomy level >= 2, clear margin)")
            data["status"] = "auto-adopted"
        elif not ev.passed and system.autonomy >= 2:
            system.registry.reject(cid, "failed gates")
            data["status"] = "rejected by gates"
        # At levels 0-1 a failing candidate still waits for morning review, with a
        # "reject" recommendation: the human decides, not the pipeline.

    data["report"] = str(write_report(folder, data, system.store))
    journal.finish()
    if answers is not None:
        _answer_cache(None)
        for old_file in Path(system.home).glob("sleep_answers-*.jsonl"):
            try:
                old_file.unlink()
            except OSError:
                pass
    return data
