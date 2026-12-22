# Evaluation of the skill-training work, 2026-12-12

Written after the focus1 Vulkan run (9 h of 9B training, no measurable change). What has been tried, what the
evidence says, which mistakes were mine, and the rules for the next runs.

## What has been measured

| Run | Model | What was trained | Result |
|---|---|---|---|
| Proof nights (12-06/07) | Qwen3-1.7B | facts from life, 10 nights | learned and kept: 100% of night-1 facts after 10 nights, general/coding held |
| Habits from corrections (12-07) | Qwen3-1.7B | 8 corrections x 4 written examples | habit shown 35% -> 92% on new situations, no leaks |
| k7 (11-30) | 4B | Claude-written worked examples (teacher lessons) | adopted; taught tool skills improved on held-out sets |
| sanity2 (12-10/11) | 9B, PyTorch 4-bit | its own greedy wins (already solved 83%) | 35/42 -> 35/42: no change (test design: nothing to correct) |
| focus1 Vulkan (12-11/12) | 9B, Vulkan Q8 | its own rare wins (9 requests solved 1-3/5) | trained-on 38% -> 37%; held-back tool 48% -> 39% (n=36, within noise) |

So: training changes behaviour when the examples are clear (written lessons, corrections), and facts train
well. Training the 9B on its own sampled wins has not changed behaviour, twice. "Worse" is not shown: 39% vs 48% on
36 vs 60 tries is inside the sampling noise (about +-8 points each).

## Why the own-wins runs did not work (evidence, strongest first)

1. **Almost none of the training said what the decision should be.** focus1 trained 122 practice examples + 61
   replay. scripts/skill_pairs.py shows where wins and failures of the same request actually differ: 19 clear
   choices in all, 10 of them "look up tools" vs "answer without looking". Most win steps are steps the failures
   made too (the same lookup, the same tool call). Imitating them reinforces what the model already does in both;
   the decisive step is a handful of examples in ~180. This is the main cause.
2. **A prompt mismatch, found only after the run.** Every training prompt lacked memory_remember, which live Somni
   always offers (practice.lesson_steps started with find_tools only); some win steps called memory_remember with
   no such tool in their prompt. Fixed (12 of 12 first steps now render byte-identical to the server's own prompt).
   Probably a contributor, not the whole cause.
3. **Recipe gaps on Vulkan:** K and V got no gradient (-ub < -c), 8 examples were held back for validation, the run
   stopped at 88% of epoch 2. Each small; together they make it a weaker test than intended.
4. **Measurement power.** 12 held-back tool requests x 5 tries: one request flipping moves the rate ~8 points.
   Differences under ~15 points cannot be read from it.

## Mistakes in how the work was run (mine)

- **Expensive runs before cheap checks.** The prompt mismatch was a 1-minute check (render vs the server's
  /apply-template) and was found after 9 h of training. The share of decisive examples was computable before
  training and was computed after it.
- **No check that the training "took" before measuring behaviour.** The first thing to measure after training is
  whether the adapter reproduces its training targets on its training prompts; only then is behaviour on new
  requests meaningful. Without it, a failed run cannot tell "did not learn" from "learned the wrong thing".
- **Five PC crashes from PyTorch/ROCm** before stopping that path; several were settings guesses on the same stack.
- **Reading noise as signal** at times (early rounds reported as trends).

## Rules from now on (every training run)

1. **Prompt parity check** before training: the training renders of sampled steps equal the live server's render
   (scripts/check_prompt_parity.py, to build). A mismatch stops the run.
2. **Data audit** before training: how many examples carry the target decision, against the steps the model
   already makes. If the decisive share is tiny, fix the data first.
3. **"Did it take?" check** right after training: sample the adapter on its own training prompts. Targets not
   reproduced = the training failed; reproduced but no live change = data or format.
4. **Small mechanism tests before long runs**: the smallest run that can answer the question (a few dozen
   examples, one decision), minutes not hours, before any multi-hour run.
5. **Decide the sample size and the noise band before reading results**; no trend read from partial rounds.
6. **GPU**: Vulkan only (PyTorch/ROCm crashes this PC), watchdog on, one GPU job at a time, keep RAM free.

## Next (proposed)

A mechanism test of the actual question, "can training move the look-up-first decision on the 9B", in under 2 h:
- data: the first step of every win of a tool request (look up / act first), with the corrected prompts, plus the
  same number of first steps from "no tool needed" and "nothing can do it" wins (so it does not learn "always look
  up"); no replay dilution beyond what keeps general skills;
- train with the padding skip (after its 10-minute check on the card);
- "did it take?" on the training prompts, then the look-up-first rate on the held-back requests' first step only
  (one step, 20 samples each: fast and far more samples than whole tries).
If the decision moves: build the full skills sleep on that recipe (and add learning from the failure side).
If it does not move even with clean decisive data: plain fine-tuning is not the tool for this, and the
failure-aware loss (unlikelihood/preference at the split step) becomes the next build.
