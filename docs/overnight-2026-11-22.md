# Overnight report, 2026-11-22 → 23

Written by Claude while you slept. Nothing was approved, rejected, pushed or switched for you.

## Decisions waiting for you

1. **Morning review: `ckpt-0002` (sleep 1) and `ckpt-0003` (sleep 2).** Both recommend reject.
   My read: reject both (details below). It is your call.
2. **How-to memories (the main finding).** Training them makes Somni *worse* at using them:
   with the memory in context, the untrained model answers 7 of 15 how-to questions right and
   the trained candidate 3 of 15. Two ways forward, both changes to the plan you approved
   ("lookup memories trained with context"):
   * **A. Look-up only:** how-tos are never trained into experts; they are always read from
     memory. Simplest; the base model already reads them about half the time.
   * **B. Expert off when a how-to is in context:** they are still trained, but when the
     question is answered from a how-to in context, the expert steps aside.
   I lean to A. Either way, how-tos are probably tested the wrong way: they are recipes for
   Somni's tools, but the probes ask your side ("what should I say to my smart home?"), so a
   plain-words answer is graded wrong. The real test is whether it *uses the tool* when asked.
3. **Vision model.** Qwen3.5-4B can see through the webcam (measured below). Using it means
   switching Somni's model to Qwen3.5-4B (it talks and sees; the current one doesn't fit
   alongside it). Cheap now because no expert is adopted yet.
4. **Recognising people** needs your consent (enrolment by name, kept on the PC, deletable)
   and a package install (OpenCV face models). Design: `docs/mind-design.md` §16b.
5. **Commit the Studio changes?** Everything in `somni-studio` is still uncommitted.

## The sleeps

| | Sleep 1 (`ckpt-0002`) | Sleep 2 (`ckpt-0003`) |
|---|---|---|
| Learning (needs 80%) | 56% of 25 | 60% of 35 |
| Everything else | passed | passed (stale beliefs 15.8% → 18.4%, not significant) |

* Sleep 2 tested last night's fix (questions about Somni or you no longer had to say "Somni"):
  it worked. Facts about Somni itself are now answered right almost every time.
* Of the 14 failures in sleep 2: 12 are how-tos (see decision 2), 1 is the device list asked
  as "what's connected right now", and 1 is "what's my friend's name?" answered "sir"
  (two memories about you still blur together).
* Sleep 2 first crashed in its final test (out of GPU memory: 16 how-to questions with their
  memories in context in one batch). Fixed in the framework (`b81c6de`: the batch halves
  instead of crashing); the sleep resumed and finished.
* I checked the grader before blaming the model: grading how-tos on the method only changes
  nothing (3/15 either way). Two schedule answers are right but fail on "name the devices",
  which doesn't apply to walking the dog; a small grader point, yours to decide.

## The mind: what I fixed tonight (all tested; 389 Studio tests pass)

Running it for real showed it:
* took Somni's own training "sleep" for **your** sleep and suggested looking into your sleep
  patterns → sleep events are now labelled as Somni's own learning;
* planned to ask about "turn them back on" ten hours later as if you'd just said it →
  it now sees how old things are;
* queued three messages about the same office lights → one message per topic waits at a time;
* asked the same question on every turn while the first one waited → a goal waits for your
  answer;
* queued the same "I've noticed…" conclusion twice → conclusions get the topic check too;
* called 00:20 "afternoon" → hours 0–4 are night (the timing model learns per time of day);
* filed questions as proposals and put device ids in brackets → fixed.

The full list (21 fixes since the first run) is in `docs/mind-design.md`, "First real runs".

**Waiting for you in the Mind tab:** a question about which lights "turn them back on" meant,
and two "I've noticed…" conclusions about it mixing up "them" (the second is a near-duplicate
from before the fix; decline one). Rate anything it says, as that is how it learns what's
worth bringing up.

## Webcam

* **Presence works:** tiny grey frames every 30 s, only numbers kept (movement, brightness).
  All night: "still".
* **Seeing (Qwen3.5-4B):** works with what's installed. 8.6 GB of GPU memory, about 7 s per
  look (faster with two optional kernel packages). In the dark it said, correctly, "It is too
  dark to tell if anyone is there." Not yet tried in daylight.
* The webcam has one owner at a time: seeing will have to ask the presence sensor for its
  frame rather than open the camera itself.
* Nothing from the camera ever left the PC or was written to disk.

## Framework commits (local only, `formation-quality`)

* `1ae6b31`: questions about Somni or the user need not name them; template probes are
  written again once.
* `b81c6de`: batched answering halves its batch on out-of-VRAM.

## Left running on its own (00:50 → 02:25)

No thoughts, which is correct: nothing new happened, one goal is waiting for your answer and
the other is parked, and quiet hours (23–07) block reaching out. It doesn't burn the GPU
going over the same things again. An idea for later, your call: "night rounds", where it
uses the free GPU at night for curiosity, such as checking device states to learn the
household's patterns.
