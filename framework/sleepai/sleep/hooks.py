"""What an application adds to a night without changing the pipeline.

A system may carry `hooks`, a SleepHooks (every method a no-op here). The pipeline calls them at fixed points, so an
application (Somni Studio: its narration, practice and skill pool, lessons from corrections) extends a sleep without
wrapping the framework's functions at runtime. Hooks must not raise into the night: the pipeline catches and reports
what a hook raised, and goes on as if it had done nothing.
"""
from __future__ import annotations

import logging
import traceback

log = logging.getLogger(__name__)


class SleepHooks:
    def on_stage(self, phase: str, state: str, **details) -> None:
        """A stage started or ended ("formation", "tagging", "training", "dreaming", "evaluation"; "start" / "end"),
        or reported within (dreaming: "asking", "checked")."""

    def before_formation(self, system, day: int) -> None:
        """Before memory formation: e.g. turn other records into episodes it will read."""

    def after_formation(self, system, result, day: int) -> None:
        """After memory formation: e.g. form memories of its own; append their ids to result.created."""

    def extra_examples(self, system, day: int) -> list:
        """TrainingExamples to train with tonight's memories (set `formatted` when the question is already a whole
        prompt). A night that trains these has learnt something even when no memory is new."""
        return []

    def after_sleep(self, system, data: dict) -> None:
        """The night's result (the dict run_sleep returns): e.g. mark what was used if the candidate passed."""


NO_HOOKS = SleepHooks()


def hooks_of(system) -> SleepHooks:
    return getattr(system, "hooks", None) or NO_HOOKS


def call(hooks: SleepHooks, name: str, *args, **kwargs):
    """A hook's result, or None if it raised (reported as a stage event, never raised into the night)."""
    try:
        return getattr(hooks, name)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - an application's hook must not break a sleep
        log.warning("sleep hook %s failed: %s", name, exc)
        if name != "on_stage":
            try:
                hooks.on_stage("hooks", f"{name}-failed", reason=f"{type(exc).__name__}: {exc}",
                               where=traceback.format_exc(limit=3)[-600:])
            except Exception:  # noqa: BLE001
                pass
        return None
