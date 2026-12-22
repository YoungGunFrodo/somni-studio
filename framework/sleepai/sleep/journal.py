"""The sleep journal: a stopped sleep picks up where it left off.

A sleep can be stopped at any point (the GPU is wanted for a game, the PC restarts, a wake request).
Before the journal, the next sleep started over: on a 16 GB card that redid ~80 minutes of training
and dreaming (2026-11-22). Now each finished stage is written down with what it produced (the
trained expert folder, the stage's result, the random state), and the next sleep skips the stages
that are done, as long as it would learn exactly the same thing:

- the same active checkpoint (an adoption or a rejection in between changes what to build on),
- the same pool of memories (ids, values, status, which checkpoints hold them): a new conversation
  formed into a memory, a correction, or a retired memory means a fresh sleep,
- the same sleep options (force_rebuild, full_store) and the same sleep number.

Inside a stage, training resumes at its last saved step (the trainer's own resume file), because
the journal gives the night's training folders stable names. Evaluation is never skipped: the
candidate is only ever judged by a complete evaluation run. Its answers are kept until the sleep finishes
(models/hf.py use_answer_cache), so a run stopped part way gives those again without the model (2026-12-04). The journal is removed when the sleep
finishes, and ignored when older than MAX_AGE_S.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

FILE = "sleep_journal.json"
MAX_AGE_S = 3 * 24 * 3600          # an older half-finished sleep is not worth resuming


def fingerprint(system, sleep_no: int, force_rebuild: bool, full_store: bool) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([sleep_no, system.registry.active, bool(force_rebuild), bool(full_store)]).encode())
    for m in sorted(system.store.eligible_for_consolidation(), key=lambda m: m.id):
        h.update(json.dumps([m.id, m.key, m.value, m.body, m.strength, m.status,
                             sorted(m.consolidated_in)], default=str).encode())
    return h.hexdigest()[:24]


def _rng_state(rng) -> dict:
    return rng.bit_generator.state


def _set_rng_state(rng, state: dict) -> None:
    rng.bit_generator.state = state


class Journal:
    def __init__(self, home: Path, key: str, clock=time.time):
        self.path = Path(home) / FILE
        self.key, self.clock = key, clock
        self.data = self._read()
        self.resumed = bool(self.data)
        if not self.data:
            self.data = {"key": key, "started": clock(), "tag": f"{int(clock())}", "stages": {}}
            self._write()

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if data.get("key") != self.key or self.clock() - float(data.get("started", 0)) > MAX_AGE_S:
            return {}                   # a different (or stale) sleep: start fresh
        return data

    def _write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def tag(self) -> str:
        """Stable within one sleep, across restarts: names the night's training folders."""
        return self.data["tag"]

    def done(self, stage: str) -> dict | None:
        entry = self.data["stages"].get(stage)
        if not entry:
            return None
        adapter = entry.get("adapter")
        if adapter and not Path(adapter).exists():
            return None                 # its expert folder is gone: redo the stage
        return entry

    def record(self, stage: str, result: dict, student, rng, trainer) -> None:
        self.data["stages"][stage] = {
            "at": self.clock(), "result": result, "adapter": getattr(student, "adapter_dir", None),
            "rng": _rng_state(rng), "trainer_runs": getattr(trainer, "runs", None),
            "sleep_dirs": sorted(getattr(trainer, "_sleep_dirs", ()) or ())}
        self._write()

    def restore(self, entry: dict, student, rng, trainer) -> None:
        """Put the student, the random state and the trainer back where the stage left them."""
        if hasattr(student, "adapter_dir") or entry.get("adapter"):
            student.adapter_dir = entry.get("adapter")
        _set_rng_state(rng, entry["rng"])
        if entry.get("trainer_runs") is not None and hasattr(trainer, "runs"):
            trainer.runs = entry["trainer_runs"]
        if hasattr(trainer, "_sleep_dirs"):
            # Dreaming continues tonight's expert instead of stacking another one.
            trainer._sleep_dirs = set(entry.get("sleep_dirs") or ())

    def finish(self) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


class NoJournal:
    """For trainers whose results live only in memory (the toy brain): nothing to resume from."""
    resumed, tag = False, None

    def done(self, stage: str) -> None:
        return None

    def record(self, *args, **kwargs) -> None:
        pass

    def finish(self) -> None:
        pass


def open_journal(system, sleep_no: int, force_rebuild: bool, full_store: bool):
    """A journal when the night's training is saved to disk (trainers with stable folder names)."""
    if not hasattr(system.trainer, "name_prefix"):
        return NoJournal()
    return Journal(system.home, fingerprint(system, sleep_no, force_rebuild, full_store))
