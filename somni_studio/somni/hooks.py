"""What Somni Studio adds to a night, through the framework's own extension points (framework/sleepai/sleep/hooks.py),
instead of wrapping its functions at runtime (2026-12-02: the user, "is a patches package the right way to do things
instead of just writing code that doesnt need patches?").

  before_formation  the senses' digest of the day becomes episodes memory formation reads (sense_digest.py)
  after_formation   the user's corrections become lesson memories (engine/lessons.py), and every memory just formed
                    is checked before training (memory_check.py)
  extra_examples    practice and the skill pool's examples train with tonight's memories (practice_night.py)
  after_sleep       the skill pool's cursors move past tonight's examples only if the night's candidate passed
  on_stage          each stage narrated as `[studio] {json}` lines, which the studio turns into its sleep view
"""
from __future__ import annotations

import re
from pathlib import Path

from sleepai.sleep.hooks import SleepHooks

from . import practice_night
from .night import MAX_IDS, mark


def _trim(details: dict) -> dict:
    return {k: (v[:MAX_IDS] if isinstance(v, list) else v) for k, v in details.items()}


class StudioHooks(SleepHooks):
    def __init__(self, home: str, train_extra: bool = True) -> None:
        """train_extra: practice and skills join this night (not a rebuild or a brain transfer)."""
        self.home, self.train_extra = home, train_extra
        self.skills_tonight: list[dict] = []

    def on_stage(self, phase: str, state: str, **details) -> None:
        mark(phase=phase, state=state, **_trim(details))

    def before_formation(self, system, day: int) -> None:
        from .sense_digest import sense_digest
        n = sense_digest(system.store, Path(self.home), day)
        if n:
            mark(phase="formation", state="senses", days=n)

    def after_formation(self, system, result, day: int) -> None:
        for step, state in ((lambda: self._lessons(system, result, day), "lessons-failed"),
                            (lambda: self._check_new(system, result), "checking-failed")):
            try:                                  # one failing never stops the other, nor the night
                step()
            except Exception as exc:  # noqa: BLE001
                mark(phase="formation", state=state, reason=f"{type(exc).__name__}: {exc}")

    def extra_examples(self, system, day: int) -> list:
        if not self.train_extra:
            return []
        examples = []
        if practice_night.practice_on() or practice_night.skills_on():
            examples = practice_night.practice_examples(self.home)
            self.skills_tonight = list(practice_night.SKILLS_TONIGHT)
            if examples:
                mark(phase="setup", state="practice", examples=len(examples))
        from . import self_predict
        if self_predict.on():
            own = self_predict.examples(self.home)
            if own:
                mark(phase="setup", state="self-predictions", examples=len(own))
            examples = examples + own
        return examples

    def after_sleep(self, system, data: dict) -> None:
        if not self.skills_tonight:
            return
        if data.get("candidate") and (data.get("evaluation") or {}).get("passed"):
            from .skill_pool import mark_taken
            mark(phase="setup", state="skills-taken", taken=mark_taken(self.home, self.skills_tonight))
        else:
            mark(phase="setup", state="skills-not-taken", reason=data.get("status", "?"))
        self.skills_tonight = []

    # ------------------------------------------------------------------ after formation
    def _ask(self, system, max_tokens: int):
        chat = getattr(system.teacher, "_chat", None)
        if not callable(chat):
            return None
        return lambda messages: re.sub(r"<think>.*?</think>", "",
                                       chat(messages, temperature=0.0, max_tokens=max_tokens) or "", flags=re.S)

    def _lessons(self, system, result, day: int) -> None:
        """The user's corrections of tool turns become lesson memories, trained this same night. Not with skill
        learning on (somni.skills_from_practice, 2026-12-16): a correction is then a failure the skills loop
        practises until it finds a way that works (scripts/nightly_practice.py failure_night), so the behaviour is
        learned from its own wins, never kept as a rule ("when the user says X, the assistant must Y"; the user
        retired all of those on 12-16)."""
        from . import practice_night
        if practice_night.own_skills_on():
            return
        from ..engine import lessons
        ask = self._ask(system, 400)
        if ask is None:
            return
        mark(phase="lessons", state="start")
        made = lessons.form(Path(self.home), system.store, ask, day)
        if made:
            mark(phase="formation", state="lessons", created=made[:MAX_IDS])
            if isinstance(getattr(result, "created", None), list):
                result.created.extend(made)
        mark(phase="lessons", state="end")

    def _check_new(self, system, result) -> None:
        """Every memory just formed is checked before training: kept, or retired (reversibly) as an error message,
        the assistant about itself, or already known (memory_check.py)."""
        created = getattr(result, "created", None)
        if not isinstance(created, list) or not created:
            return
        from . import memory_check
        mark(phase="checking", state="start")
        out = memory_check.check(system.store, list(created), Path(self.home), ask=self._ask(
            system, memory_check.MOMENT_TOKENS))
        gone = {r["id"] for r in out["retired"]}
        created[:] = [mid for mid in created if mid not in gone]
        mark(phase="checking", state="end", kept=len(out["kept"]),
             retired=[{"key": r["key"], "why": r["why"]} for r in out["retired"]][:MAX_IDS])
