# How Somni thinks (the thinking standard), 2026-12-09, revised 2026-12-10

What Somni asks of the thinking of any model it runs on, and how a model comes to do it. Revised 2026-12-10 after a
review: the first version required the model's thoughts to use fixed labels. Newer models are trained to think in
their own way, and making them fit someone else's labels is the "forcing it to think my way" the user does not want,
and may make a good model worse. So the standard is now split in two: **what must hold** (for every model, checked
on outcomes) and **a suggested format** (a test arm, kept only if the exam says it helps).

## Why

The default first sleep (2026-12-08) trained on the teacher's thoughts and replies from 33 templates. The model
learned the templates, not the methods: it answered in lesson phrases that did not fit, reached for tools on plain
questions, stopped after two or three calls, and still claimed success after failures. A thought written by someone
else is a script; a thought the model wrote itself and that led to a good outcome is a habit worth keeping.

Somni will change models (Qwen3-4B -> Qwen3.5-9B so far, more to come). What carries from one model to the next is
not any model's trained layers (they fit only the model they were trained on) but everything around them: the
problems and their checks, this standard, the practice that selects a model's own good behaviour, and the exam.
A new model goes through the same practice and ends up with the same habits, in its own words.

## What must hold (every model; checked on outcomes, not on wording)

These are what the checks in `scripts/lessons/problems/` and the exams test. They say nothing about how a thought
is worded, so any model can meet them its own way.

- **Answer from what is known.** A plain question gets an answer, no tool. A tool is for something missing.
- **Evidence, not assumption.** What it reports comes from tool results or what the person said. A call that failed
  counts as failed.
- **A failure changes the plan.** The same failing call again will not help (a permanent failure: the checks forbid
  repeating it); another way, or say plainly what could not be done.
- **The reply matches what happened.** Nothing claimed that did not happen; anything that failed or is undone is
  said. (40 of the 66 problems with a failure built in check the reply for it.)
- **Long tasks are finished, not abandoned.** Tasks of 10-40 steps where something goes wrong partway; the goal
  checks the end state of every part.
- **Work can be picked up again.** Somni can keep a progress file (the plan, each step ticked off), and the resume
  problems give it one from an earlier session: carrying on from it is checked. Whether to write one for a task is
  the model's call; the outcome decides whether its way worked.

## The suggested format (the "labels" arm)

One way to think that may help a model meet the above. Shown while practising only in the labels arm, and kept
as Somni's standard only if that arm beats the free one on the exam:

```
Goal: what the person actually needs
Know: what I have confirmed so far, from tool results or what the person said
Missing: what I still do not know that the goal needs (or "nothing")
Next: the one step that gets it, and why that one
```

Before the reply, instead of Next: `Check: does everything I am about to say match what happened?`

## How a model learns it (never from the teacher's words)

1. **Problems, not lessons.** The teacher writes situations and outcome checks only (`scripts/lessons/problems/`):
   a folder, memories, web pages, a broken machine, a house, a request, and what must be true at the end. No steps,
   no thoughts, no reply. A reference solution may prove a check can be met; it is never trained on.
2. **Practice.** `scripts/own_practice.py` (thinking on, as live) tries each problem: greedy first, then sampled.
   Free arm: nothing added. Labels arm: `--format-note --require-labels` (the note is removed from what is kept).
3. **Keep only what worked, as the model wrote it.** A try is kept when the outcome check passes and its reply
   went out as written after the model's own thought (for a model with a thinking mode).
4. **Train** in the model's own template (`practice.py train --format auto`: its own thought where it had one).
5. **Exam** against the plain base under the same runner (`scripts/first_sleep2.py` runs the fit check, practice, training and both exams, `--arm free|labels`).

## For any model (engine/model_profile.py, scripts/model_fit.py)

Everything particular to a model is read from its chat template: how thinking is switched on, whether a past
thought is rendered (needed to train thoughts), how a turn ends, how calls are written. `scripts/model_fit.py
<model>` checks on the CPU, before any GPU time, that the template renders every conversation Somni sends and that
a lesson trains in it; it also lists layers the default training leaves out. A model whose template cannot be used
gets a copy in `somni_studio/engine/templates/` (as Qwen3.5 has).

A model without a thinking mode (its template renders no thoughts, e.g. Qwen3-4B-Instruct-2507) practises and
trains the same way without thoughts: its calls and replies are its own and selected by outcome; the checks above
still hold. Training it to think first would need a scratch block Studio strips before showing the reply; not
built, since Somni's models so far have had a thinking mode.
