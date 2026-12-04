# Architecture audit (2026-12-02)

The user, 12-02: "things should be clean and properly broken out and follow high tier standards." Studio grew by
experiment: every fix was measured and tested, but where code went was decided one change at a time. This is the
state of it and the plan to clean it up without changing behaviour.

## Size

| part | files | lines |
|---|---|---|
| `somni_studio/` (the package) | 125 | 24,600 |
| `scripts/` (33 scripts) | 33 | 7,100 |
| `tests/` | 75 | 10,800 (≈690 tests) |

The biggest modules: `mind/loop.py` 1,482, `somni/sleep_entry.py` 1,324, `tools/catalog.py` 1,304,
`engine/agent.py` 965, `engine/providers.py` 857.

## Findings

1. **`somni/sleep_entry.py` is ~30 framework patches in one file.** Each is a function that wraps one framework
   function at runtime (`fair_probes`, `fair_dreams`, `kept_dreams`, `with_practice`, `per_person`, ...). They
   are independent, ordered by `main()`, and each fixes a measured framework bug, but nothing lists them, says
   which framework function each replaces, or checks that two do not wrap the same one.
2. **`mind/loop.py` is one 1,200-line class** (`Mind`) doing focus choice, prompt building, thinking, the critic's
   second look, the speaking queue, reply reading, look-backs, goals and housekeeping.
3. **`tools/catalog.py` holds every tool's definition and implementation** (home, schedule, memory, media, web,
   devices) in one file.
4. **`engine/agent.py` mixes the tool loop with its prompts and their parsers** (plan, claims, check, asked,
   state); **`engine/providers.py`'s `_RecallingProvider`** does recall, answering, saving facts, learning from tool
   results and live notes.
5. **Scripts are used as libraries.** `teach_night` is imported by 8 scripts, `overnight`/`overnight2` by 4:
   one-off experiment drivers (`k7c`, `after_k7c`, `check_answered`, `k8`, `overnight*`) and lasting tools
   (`teach`, `practice`, `exam`, `chat_replay`, `mind_replay`, `curriculum`, `self_practice`, `skill_pool`)
   sit side by side, and shared helpers (`run` with game pause and memory wait, `measure`, `better`) live in a
   script.
6. **Word lists still decide things in places** (35 `\b(...)` regexes in 11 modules: `mind/critic.py` 7,
   `mind/governance.py` 7, `tools/catalog.py` 5, `engine/learning.py` 4, `engine/fast_path.py` 2, ...), against
   the project rule "no symptom rules, learned behaviour". Some are honest parsing (verdict lines); some are
   judgement (`CONTRADICTS`, `SELF_CHANGE`, the fast path's gate).
7. **Turning things off where they do harm, instead of training them not to** (the night adapter routed off
   except for own answers; the standing adapter off for the mind). Being fixed in the training data (k8), not in
   code.
8. **Flags for measured-and-rejected experiments stay in the code** (`SOMNI_REPEAT_NUDGE`, `SOMNI_CHECK_ANSWERED`):
   each is a branch nobody runs.

## Plan (each stage: no behaviour change, the whole test suite and the replay sets as the check)

1. **Framework patches as a package**: `somni_studio/somni/patches/` with one module per sleep stage (formation,
   consolidation, dreaming, evaluation, resources, practice), a registry (name, framework function it wraps, the
   measured reason, its test), and a check that no two wrap the same function unknowingly. `sleep_entry.py` keeps
   only the entry point.
2. **Library vs scripts**: shared run helpers (`run`, `measure`, `better`, `wait_for_gpu`, memory waits) into
   `somni_studio/lab/`; lasting tools stay in `scripts/`; finished experiment drivers move to
   `scripts/experiments/` (kept for the record, imported by nothing).
3. **Tools by domain**: `tools/home.py`, `tools/schedule.py`, `tools/memory.py`, `tools/media.py`,
   `tools/web.py`; `catalog.py` only assembles them.
4. **The agent split**: `engine/checks/` (plan, claims, goal check, asked, state: prompt + parser each) apart from
   the loop in `engine/agent.py`; `_RecallingProvider` split into recall, answering and learning-from-results.
5. **The mind split**: focus, prompt, thinking (with the second look), the speaking queue and reply reading as
   their own modules; `Mind` keeps the loop.
6. **Remove dead experiment flags** once their write-up is in `docs/experiments.md` (the code stays in history).
7. **Word lists**: each judgement regex listed with what learned behaviour would replace it; replaced one at a
   time, each measured (not a refactor: behaviour changes, so each is its own experiment).

Order: 1 and 2 first (most tangled, no runtime behaviour), merged only when no experiment is running from the main
tree (k8 imports `teach_night`/`overnight`). Standards for every stage: typed public functions, one purpose per
module, docstrings saying why, no import of a script from the package, tests moved with the code they test.

## Progress (2026-12-02, night)

- **Phase A done: no runtime patches.** The framework lives in `framework/` (copied from 0b188d4; `VENDORED.md`,
  `CHANGES.md` 1-13). Everything Studio adds to a night goes through the framework's extension points
  (`sleep/hooks.py` SleepHooks: narration, lessons, memory check, practice and the skill pool, skill cursors) or plain
  settings (`sleep_entry.studio_settings`, named in one setup line each night). The fixes that were patches are
  framework code or options with framework tests: one model at a time and the teacher's fast dtype, the trainer's
  save-often / stop file / RAM floor, the teacher's second look / styles / speakers, no giveaway training questions,
  fair probes (an option), dreaming and consolidation options, the route calibration's OOM retry, skills-only nights.
  `somni/patches/` and `somni/{four_bit,prefix_training,chunked_attention}.py` are gone.
- Left: `engine/precision.somni_load_dtype` (the in-process HF provider only, not live; the framework's `_load` now
  takes a dtype, but its cache key would differ from HFStudent's, so it needs its own change), stages 2-7 above.
- Phase C started: `engine/planner.py` (plan, do, check by code; off until measured) and the multi-step exam.
- **Stage 2 done**: `somni_studio/lab/` (paths, jobs, studio, measure, teacher) holds what scripts shared; no script
  imports another script as a library any more (`lab.teacher` still imports the `teach` tool inside two functions).
  Finished experiment drivers are in `scripts/experiments/` (README lists what each answered); `scripts/` keeps the
  tools and the experiments still running (k8, check_planner, skills_sleep_trial).
- **Stage 3 done**: `tools/catalog.py` (1,304 lines) is split by domain: `services` (the integrations and the device
  list), `base` (Tool, ToolContext, validation), `core` (clock, memory, sleep, request words), `home`, `schedule`,
  `info`, `accounts`; `catalog` keeps the one list (TOOLS, BY_NAME), find_tools / system_status (they read the list),
  the runner and what is offered. Every old name is still importable from `catalog` (re-exports); the shared objects
  are the same, so patches of `catalog.HOME` reach every module.
- **No runtime patches at all now**: Studio's fp16 answering goes through the framework's `hf.set_load_dtype`
  (CHANGES 14) instead of swapping `peft_trainer.pick_device`; `engine/precision.py` only picks the dtype.
- **Phase D started: live house state.** `integrations/ha_events.StateStream` keeps Home Assistant's
  `state_changed` subscription open; a change worth seeing at once (`senses.worth_pushing`: people, doors, motion,
  devices switching; not power or temperature drift) brings the mind's next read forward (at most one read per 5 s;
  the minute-by-minute read stays as the fallback). Checked live: signs in and subscribes to the real Home
  Assistant (2026-12-02 23:20); no state changed in 3 quiet minutes, so the event path is tested only with a fake
  socket. Live Studio picks it up at its next restart.
- **Mind split (stage 4 for mind/loop.py)**: the 1,200-line `Mind` class keeps choosing a focus, the workspace, one
  thought and carrying it out (`loop.py`, 930 lines); reading the user's replies (`replies.py`), observing and asking
  (`asking.py`), bringing things up (`delivery.py`) and housekeeping (`upkeep.py`) are mixins, moved unchanged;
  shared timings in `rules.py`. Every old name is still importable from `loop`.
- **Phase B: `somni_studio/lab/queue.py`**: overnight work as a declared queue (data/jobs/queue.json: command, what it
  waits for, state, tries) instead of `--wait-pid` chains; one runner at a time; a failed job is retried (3 tries),
  its followers wait; after a restart `python -m somni_studio.lab.queue run` goes on where it was (jobs keep their
  own results and skip what is done). Starting the runner at logon would be a new startup entry on the PC: left
  for the user to decide. Tonight's chain (k8 -> check_planner -> trial) was started before it and is left as is.
- **Phase E: `somni/nightly.py`**: one sleep a night by itself (`somni.nightly_sleep`, off by default;
  `somni.nightly_hours` "1-6") when the PC is free: not asleep, not answering, the GPU guard not paused, no other
  program over 30% of the graphics card (games, and lab jobs: the guard ignores python.exe), nobody at the keyboard
  for 30 minutes. Why it did not sleep is kept in `<home>/nightly.json` for the morning. Off until the user turns it
  on: it means GPU work every night and, with `somni.skills_in_sleep`, the teacher (Claude, headless) on the user's
  account each night.
- **Next for phase C (not started; needs the GPU):** plan-form lessons. Run the real `PlanAgent` in teach.py's practice
  house with a scripted backend that captures the exact plan prompt and answers with the lesson's steps (look calls
  removed, `cancel_each` resolved from the look's schedule_list); keep the pair only when the lesson's goal holds in
  the house afterwards. That is the planner's training set (forms do/change/followup/check/verify/find/ask first;
  "fails" lessons need the replan turn). Left as is on purpose: `engine/providers.py` (its core class is one piece;
  tests patch module names).
