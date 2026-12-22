"""Configuration. JSON on disk, dataclasses in code."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GateConfig:
    learning_min: float = 0.80          # probe pass rate on newly consolidated memories
    retention_tolerance: float = 0.03   # max allowed drop on replay probes (vs current checkpoint)
    retention_floor_tolerance: float | None = 0.10  # max CUMULATIVE drop of protected probes vs
                                        # the best they ever did in an adopted checkpoint
    general_tolerance: float = 0.03     # max allowed drop on base knowledge vs current checkpoint
    drift_tolerance: float = 0.08       # max CUMULATIVE drop on base knowledge vs the base model
    calibration_tolerance: float = 0.05
    # Skills sleep itself taught (2026-12-07, user-approved): "I'm not sure" went 100 -> 85 -> 70 -> 60% over six
    # nights, every step "not significant" against the night before. Calibration and each skill pack's gate are also
    # held to the best level an ADOPTED checkpoint ever reached (skill_reference.json, written at morning review),
    # by this much at most. None: off.
    skill_floor_tolerance: float | None = None
    # Keep the part of a night that worked (2026-12-07, user-approved): when only the learning gates fail and nothing
    # was harmed, the night is adopted; only the memories its probes show learned count as learned, the rest are
    # trained again the next night.
    partial_adoption: bool = False
    bootstrap_samples: int = 2000
    min_probes_for_power: int = 30      # below this the dream report warns "underpowered"


@dataclass
class SleepConfig:
    idle_minutes: int = 30
    nightly_start_hour: int = 1
    nightly_end_hour: int = 7
    min_new_episodes: int = 5
    replay: bool = True
    replay_ratio: float = 1.0           # extra replay examples per new example (importance-sampled)
    replay_coverage: bool = True        # every protected memory gets one replay example each sleep
    base_replay_ratio: float = 1.0      # base-knowledge examples per training example
    rehearsal_min_share: float = 0.2    # rehearsal repeated up to this share when the pool is small
    kl_anchor: float = 0.0              # on rehearsal, also keep the whole next-word distribution near the model
                                        # before tonight (KL); 0 = off (2026-12-04, measured with many_nights.py)
    paraphrases_per_memory: int = 6
    max_new_per_sleep: int = 16         # sleep budget; the rest waits for the next sleep
    rebuild_every: int = 10             # full rebuild from base every N sleeps
    rebuild_after_rejections: int = 2   # stuck detector: rebuild after N gate rejections in a row
    rebuild_epochs: int = 30            # a rebuild retrains everything from base: a bigger job
    dreaming: bool = True
    dream_rounds: int = 2
    # Dreaming options (added in Somni Studio's copy, 2026-12-02; were runtime patches there; defaults: as before):
    dream_grading: str = "exact"        # "coverage": a sentence memory is graded as the gates grade it (its words)
    dream_answers: str = "value"        # "sentences": a miss trains the teacher's own full-sentence answer
    dream_keep_rounds: bool = False     # a round that leaves the practised memories answered worse is undone
    dream_mixed: bool = False           # each round adds a question per memory that needs another memory too
    mixed_practice: int = 0             # two-memory practice questions per memory trained in full (0: none)
    lookup_reading: int = 0             # with train_lookups off: base-model reading rehearsal per list or how-to
    repair: bool = True                 # dreaming re-practices protected memories that slipped
    repair_max: int = 64                # at most this many per sleep, most salient first
    epochs: int = 12
    # Calibration: "I'm not sure" examples per training example, about INVENTED subjects (so
    # they never touch a real key or a calibration probe). Without them the student's only way
    # to abstain is low confidence, which training on many facts erodes.
    abstain_ratio: float = 0.15
    learning_rate: float = 5.0          # toy trainer only; the PEFT trainer has its own
    # Forgetting policy (memory/salience.py): unused memories are first condensed (a light,
    # low-weight trace in the weights), and only fade after months without use. Every memory
    # stays in the memory store. The retention gate covers PROTECTED memories.
    forgetting: bool = True
    half_life_days: float = 30.0        # salience halves after this many days without use
    protect_min_salience: float = 1.5   # protected at or above this salience
    forget_below_salience: float = 0.1  # below this a memory fades (never used: ~100 days)
    grace_days: int = 7                 # new memories are protected this long regardless (14 made
                                        # every candidate guard 100+ memories at once and stalled)
    condensed_replay_ratio: float = 0.5 # condensed examples per new example, each sleep
    condensed_weight: float = 0.5       # training weight of a condensed example (less detail)
    condensed_rebuild_paraphrases: int = 3  # a rebuild relearns condensed memories (vs 6 for protected)
    # Second take (user's request: keep the good parts of a night instead of all-or-nothing).
    # If gates fail: learning -> retrain WITHOUT the memories that failed their probes (they stay
    # in the store and are retried next night); a skill gate -> retrain with 2x rehearsal. Then
    # evaluate again. Off by default (the toy self-test measures single takes).
    second_take: bool = False
    # One memory per detail (sleep/splitting.py, 2026-12-07): a new sentence memory with several details is filed
    # again as one canonical fact per detail before consolidation; the sentence stays for recall, untrained.
    split_details: bool = False
    # Lookup practice: per new memory, this many training questions carry what wake's recall
    # actually retrieves (memories + memory files, distractors included), so the trained model
    # keeps reading its memory. Without it, SQuAD lookup fell from 75.0% to 43.6% after training.
    # SEAL/Google-style implications: the teacher rewrites each whole source document into
    # restatements + implications, trained as "what do you know about <title>?" answers.
    implications: bool = False
    tags: bool = False                  # subject tags after memory formation (sleep/tagging.py)
    implication_lines: int = 30
    lookup_practice: int = 4   # candidates per memory; only base-verified ones are kept (about half)
    # Lists and how-tos (lookup.py) are read from memory at wake and never trained into the weights
    # (user's decision 2026-11-23). Measured on sleep 2: with the how-to in context, the untrained
    # model answered 7 of 15 how-to questions, the trained candidate 3 of 15 (the expert answered
    # with other memories about Somni). The lookup-reading gate checks training does not hurt them.
    train_lookups: bool = False


@dataclass
class Config:
    home: str = "~/.sleep-ai"
    backend: str = "toy"                # toy | llamacpp (any OpenAI-compatible server, LM Studio too)
    trainer: str = "toy"                # toy | auto | experts | llamacpp | peft. auto: the training backend that
    #                                     suits this machine (models/backends.py; the dream report says which)
    expert_gate: bool = False           # experts: learned gate per expert (multi-night lab: no gain)
    expert_route: bool = False          # experts: WISE-style per-question routing (experimental)
    llamacpp_url: str = "http://127.0.0.1:8080"   # student server; LM Studio: http://127.0.0.1:1234
    teacher_url: str = ""               # optional separate teacher server (OpenAI-compatible)
    student_model: str = ""             # model id sent to the server (LM Studio needs it; `lms ls`)
    teacher_model: str = ""             # server model id, or HF model for the in-process teacher
    wake: str = "hf"                    # hf (in-process, no server) | server (llama-server + GGUF)
    base_model: str = "Qwen/Qwen3-1.7B"
    # The llamacpp training backend (Vulkan; models/llamacpp_trainer.py): the trainer and server executables and the
    # model's GGUF file. Empty: that backend is not set up, and auto never picks it.
    llamacpp_trainer: str = ""          # llama-finetune-lora(.exe), built with Somni's patch (docs/llamacpp-trainer.md)
    llamacpp_server: str = ""           # llama-server(.exe) from the same build
    gguf_model: str = ""                # the base model as GGUF (8-bit recommended)
    llamacpp_device: str = ""           # e.g. "Vulkan0"; empty: llama.cpp's default
    # Skill packs the model must keep while learning (sleepai/skills.py): all protected; how much
    # each is rehearsed follows the user's own episodes, so there is nothing to set here.
    skills: list = field(default_factory=lambda: ["general", "reasoning", "writing", "coding", "reading"])
    autonomy_level: int = 0
    seed: int = 0
    sleep: SleepConfig = field(default_factory=SleepConfig)
    gates: GateConfig = field(default_factory=GateConfig)

    @property
    def home_path(self) -> Path:
        return Path(self.home).expanduser()

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str | None = None, **overrides) -> "Config":
        data: dict = {}
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        data.update(overrides)
        sleep = data.pop("sleep", {})
        gates = data.pop("gates", {})
        sleep = sleep if isinstance(sleep, SleepConfig) else SleepConfig(**sleep)
        gates = gates if isinstance(gates, GateConfig) else GateConfig(**gates)
        return cls(sleep=sleep, gates=gates, **data)
