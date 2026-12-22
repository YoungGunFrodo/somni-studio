# What the first-sleep failure means for the normal daily sleep (2026-12-09)

The first sleep failed for reasons that are not specific to it. Checked against the nightly sleep's code
(`somni_studio/somni/practice_night.py`, `scripts/nightly_practice.py`, `scripts/skill_pool.py`, `scripts/practice.py`).
Nothing below has been changed in the nightly sleep yet. Each change needs the user's yes, and each one is measured
before it is adopted.

Live settings now (studio.json): `nightly_sleep` false (sleeps are started by hand), `practice_nights` false,
`skills_in_sleep` **true**, standing adapter `teach-q9-k7.gguf`.

## 1. The nightly training is in a different format from live (most important)

Live Somni is Qwen3.5-9B. It thinks before every step (`somni.thinking`, since 12-05) and writes tool calls in the
model's own native format. The nightly paths build their examples with `practice.practice_examples`, and its format
is `TRAIN_FORMAT`, which defaults to **"json"**: Qwen3's JSON `<tool_call>` with **no thinking**. That covers
`nightly_practice.py` (the day's requests) and `skill_pool.py` (the teacher's skills, which run every sleep because
`skills_in_sleep` is on).

So every sleep trains the model to answer straight away in a call format it does not use live. That is one likely
reason k7 made general skills worse than the plain base (35 down to 20 on the first-sleep exam).

**Change:** the nightly paths train in `think` format (the live template, the step's own thought) whenever
`somni.thinking` is on. That is one line in each script, plus measuring one night before and after.

## 2. Thoughts in practice were cut off

Until today the practice runner gave thinking and answer 256 tokens together (live: 256 + 1,024 for thinking). Any
practice try that thought longer than that lost its call and got "corrected", so the wins the nightly practice kept
were biased toward short or no thinking. **Fixed today** in `scripts/practice.py` (commit 4614ed1). The nightly
practice gets the fix automatically. Every earlier test had the same limit, so earlier scores still compare with
each other, but not with scores from now on.

## 3. Coach notes and teacher-written moves shape what is learned

- `nightly_practice.py` runs with the **coach** on (notes beside the request telling the model how to work). They are
  removed from the training text, but with thinking on, the model's thoughts can mention or follow them, and those
  thoughts would be trained. **Change:** use the thinking standard's note instead (`own_practice.py --format-note`),
  and keep only tries whose thoughts follow the format without mentioning the note (`own_practice.keep`).
- `skill_pool.py nightly` runs the teacher's lessons through `teach.py --tries`. The moves, thoughts and replies
  trained are the **teacher's**: the same thing that taught the first sleep templates. **Change:** a taught skill
  arrives as problems plus checks (`scripts/lessons/problems` format), and the model's own winning tries are what
  get trained (`own_practice.py`).

## 4. A night's lessons are narrow

The day's requests repeat (the same few light and reminder requests most days), and `PRACTICE_NIGHTS = 7` replays
the same kinds for a week. Narrow, repeated training is what bent k7. **Changes:**
- Cap each kind of request per night (a family cap, as `practice_examples` already does per case).
- Rehearse a slice of the broad own-practice set (the first sleep's wins) every night, so broad habits keep being
  trained, not only the day's few.
- Keep the general rehearsal set, which the nightly already uses.

## 5. Adoption is judged without the plain base

k7 was adopted on the house tests, where it is good, while it had become worse than the untrained model at general
problem solving, and nothing showed it. **Change:** the morning gate also runs the first-sleep exam (or a 20-case
slice of it) and compares with the plain base and with the standing adapter. A night that loses general skill is not
adopted, even if it wins on the house tests.

## 6. Layers trained apart clash

k7 + the first-sleep layer lost 27 points on the old tests compared with k7 alone: two adapters trained without
seeing each other. **Change (order agreed 12-09):** the first sleep is the foundation; Somni's experiences are
retrained on top of it; every night trains with the standing stack loaded underneath (continuing, not beside it).
Every so often a consolidation sleep folds the stack into one adapter, trained on everything kept (all the
records are kept for that).

## 7. Long tasks need the live limits to allow them

Live stops after 8 tool rounds or 4 minutes. Practice for long tasks (`own_practice.py --rounds/--minutes`) can go
further, but training habits that live cannot use is pointless. **Change:** measure the context use of long tasks
(`STEP_STATS["max_prompt"]`, 16K tokens a slot) and the time per step, then set the live limits to what fits, with
a progress file so long work survives the limit.

## Order

1. (1) and (2): format and thinking room. Small, and the biggest likely effect. Measure one night.
2. (5): judge adoption against the base too, before any more nights are adopted.
3. (3) and (4): own tries instead of teacher moves, family caps, broad rehearsal.
4. (6) and (7): with the new first sleep, once it is trained and measured.

## Added 2026-12-10 (model-agnostic review)

- **The nightly training format.** practice.py now has `--format auto`: each step in the model's own template, with
  its own thought where it had one, plain where not. The nightly paths (nightly_practice.py, skill_pool.py) still
  default to `json` (Qwen3's call format, no thinking) for Qwen, unchanged; for any other model `json` is written as
  `auto`, since Qwen's format would be noise to it. Proposed: make `auto` the nightly default (needs the user's yes;
  it changes what every sleep trains).
- **Layers the default training leaves alone.** scripts/model_fit.py on Qwen3.5-9B: 24 of its 32 layers are DeltaNet
  layers with no q/k/v/o, so the default targets train attention in only 8 layers (plus every MLP). Their own
  projections (in_proj_qkv, in_proj_z, out_proj; in_proj_a/b are tiny) are trained only when named with
  `--targets`. Worth measuring once: same lessons, with and without them.
