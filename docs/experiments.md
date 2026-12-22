# Experiments

*The log for Phase 1 of `docs/plan.md` (prove the learning loop) and for changes to the mind judged on the replay
set. One row per change: what changed, how it was measured, the result, and whether it was kept.*

## The mind thinks on the base model (2026-12-01) — adopted

After the 11-30 mind changes and k7, the mind's replay set (now 55 cases, 6 of them the "now" picture) fell to 46/55
(49/49 on 11-27 with k4). `scripts/mind_replay.py` runs the set offline with chosen adapters, on the same code
(reproduces live: k7 46/55):

| standing adapter, for the mind's thoughts | replay |
|---|---|
| k7 (as live was) | 46 |
| k4 | 49 |
| none | 50 |
| k7 loaded, every adapter at 0 for thought requests (`_think_backend`) | **50** (live, through Studio: 50) |

With k7 on, the arrivals came out as cut-off JSON (`"Good evening, sir. Welcome back.` and the model stopped) and
"Good afternoon, sir." went out on a repeated scene where quiet was right. The standing adapters are taught tool turns,
never the mind's own thinking; so the mind's thought requests set every adapter to 0 (llama-server's per-request
`lora`); tool turns and own answers are unchanged. `SOMNI_MIND_ADAPTERS=1` keeps them on. Live from 22:1x.

Left failing (all models): the three "now" cases (it tells the user what they are doing, or offers help in general),
scene-person-left and reachout-no-repeat. A rewrite of the "now" guidance (branch `mind-prompts-20261201`: no "most
likely doing", general offers named as unhelpful) scored 50 too, trading one case for another, and the "now" cases
still spoke: shelved; the model does not follow a softer wording, so these need learning (mind lessons) or a
different design, not more words.

Also measured: the capabilities exam on k7 **without** the night adapter is the same 9/14, the same five cases, so
"Very good, sir." is k7's, not the routed night's.

## The goal check asked whether the reply answers (2026-12-01) — not adopted, stays off

The capabilities exam (9/14 on k7) fails on replies that answer nothing: "are you able to dim lights?" -> "Very good,
sir.", passed by the goal check, whose DONE asked only that nothing was untrue. Added: DONE also needs "the reply
answers what the user said", and a verdict UNANSWERED sends the model back to answer (no tool pushed). Measured on k7,
same code, flag `SOMNI_CHECK_ANSWERED` off/on (`scripts/check_answered.py`):

| | practice | B | C | replay | skills | lights | reminders | capabilities |
|---|---|---|---|---|---|---|---|---|
| off | 55 | 30 | 28, 28 | 19, 19 | 100/90/95/100 | 40 | 31 | 9 |
| on | 55 | 30 | 28, 28 | 19, 19 | 100/90/97.5/100 | 39 | 30 | 9 |

The 4B checker never once said UNANSWERED (capabilities: 14 done, 2 untrue): it reads "Very good, sir." as an answer.
Where it changed anything it hurt: "is a light left on all night safe?" lost its direct answer and ended in "Very good,
sir." The flag stays off; the fix for empty replies is learnt (the capabilities lessons and both inboxes are in the
skill pool for sleep), not checked.

## The repeat nudge (2026-12-01) — not adopted, stays off

`SOMNI_REPEAT_NUDGE=1` (an identical read-only result pointed out once) on k7's exams: lights 41 (40), reminders 28
(31): too-far, clear-all and three-months, all several-step reminders, broke.

## k7c: the long examples kept (2026-11-30 to 12-01) — not adopted, k7 stays

k7's lessons trained with every long multi-step example kept (`--chunked-attention`, gradient checkpointing after an
out-of-VRAM at step 140; 7.7 h from the step-140 save after a Windows Update reboot, `scripts/k7c.py`).

| | practice /59 | set B /32 | set C (blind) | replay | skills gen/reas/code/read | lights /48 | reminders /36 |
|---|---|---|---|---|---|---|---|
| k7 (standing) | 55 | 30 | 28 | 19, 19 | 100/90/95/100 | 40 | 31 |
| k7c | 58 | 27 | 29, 29 | 19, 19 | 97.5/90/95/100 | 40 | 30 |

Practice rose, but practice is the set whose failures lessons were written from. Set B fell 3, and the three new
failures are one kind: **acting unasked** — "can you order me a pizza?" said it can't but saved a memory, "I want to
watch a movie later" scheduled a movie, "wipe all my reminders" also cancelled the daily porch job. The exams did not
move. Decided by Claude (the user, 12-01: "you can make the decision yourself to adopt something or not"): **not
adopted**. Reading: the long examples are mostly multi-step turns that end in actions, so keeping them shifts the
model toward acting; a curriculum for them needs as many long turns that end in *not* acting.

## A teacher: worked examples by Claude (2026-11-28)

**Why sleep gave no new skills.** The 4B model was its own teacher: it wrote and graded every night's training,
and practice trained only on turns it had already won, so what it never managed (a reminder next to an action,
clearing a schedule, a sum without a tool, "I'm heading to bed" with nothing switched off, an ability question
looked up first) never got a lesson. The same practice cases failed every night. Sleep's gates never test tools.

**What was built.** `scripts/teach.py`: 66 lessons written by Claude, each a request in a third house (study,
hallway, dining room, bathroom: no practice-set or real-home rooms, names or ids; no lesson is a practice or
chat-replay request, tested) with the steps a good assistant takes. The real assistant runs them against the
simulated house; only the model's moves are replaced, so every tool result is real and ids come from the schedule.
A lesson is kept only if the outcome reaches its goal. The goal check and the claims check get the teacher's
reading (the model's own claims check sent back right replies: a schedule it had just listed read as "CHANGED",
"Yes, I can play music" as a claim), and both are trained too. Trained as one plain adapter (k1, 310 examples
with rehearsal, 2 epochs, 96 min) and loaded standing, i.e. on for every request including tool turns.

| Setup (ckpt-0010 routed in every row) | Practice (59) | Chat replay (20) | Skill gates via llama.cpp (gen / reas / code / read) |
|---|---|---|---|
| without a teacher adapter | 54 | 16, 17 | 97.5 / 90 / 100 / 100 (base) |
| **k1 standing** | **56** | **19, 19** | 100 / 90 / 95 / 100 |
| **k1 + the nudge fix below** | **57** | **19, 19** | |

Fixed by k1: lamp-off-remind, clear-schedule, maths, bed (practice); off-then-on-30, cancel-daily,
did-you-actually, the "good evening" recital (replay). The coding difference is noise: coding:19 fails 1 in 3
runs on the base and 2 in 3 with k1 (llama-server's parallel slots are not deterministic).

New failures and what they showed:
- can-music: the lesson's answer was right, then agent._unfinished ("you looked up the tools but used none: use
  one now") sent it on to play jazz nobody asked for. The nudge now says to act only if something was asked for,
  and to answer a question (agent.py). Practice 56 -> 57.
- porch-7pm: the lesson's lookup words ("turn a light on at a time") found `schedule` in the teacher's house but
  not in the practice house: a lookup phrase that does not carry. k2 lessons name the need ("schedule something
  for later").
- what-running: no lesson; k2 adds one (system_status, then the model's name).
- grocery (replay, 2 of 2): "I want to make a grocery list" is now saved as a memory; the "remember that ..."
  lesson overreached. k2 adds plans that ask for nothing ("I want to plan a dinner party": answer, save nothing).

**Adopted:** k1 is Studio's standing adapter (`somni.standing_adapters`, data/models/gguf/loras/teach-k1.gguf),
Studio restarted 2026-11-28 ~11:00. k2 (the lessons above, trained at 4 bits) is not trained yet: Claude Code
stopped the run when the PC ran low on system memory.

**Qwen3-8B (Q8, thinking off, untrained)** on the same harness: practice 46/59, chat replay 18 and 19 of 20,
replay time 191-195 s (the 4B: 139-160 s). Not better than the 4B base (53-55; 18, 18) and about 30% slower;
the prompts and agent were tuned on the 4B, so it is not a pure model comparison, but the teacher-trained 4B
(57; 19, 19) is ahead on every measure. Not switched. 4-bit training (somni/four_bit.py) would let an 8B train.

**Curriculum k3** (97 lessons: k2 plus music, which-light-do-you-mean, a device the house lacks, moving a
reminder, a repeating job, the date, can't-call, sums and facts with no tool, short goodbyes). Training at 4 bits
with Studio unloaded (with Studio's 5 GB on the card even 4-bit training skipped 2500+ token examples).
Sim artefact found: the simulated Home Assistant turns lights on for any "... on ... <room>" ("put some jazz on
in the dining room"); real Home Assistant matches its own sentence templates, so the fast path is left as is.

**Held-out sets, and what they changed (afternoon).** The practice set and the replay are near their ceiling,
and the k1 lessons were written after reading the practice set's failures (and with the replay's kinds of
failure in mind), so neither is a blind test. Set B (32 new requests, practice house) was written before k3;
set C (32 more) was written before the multi-house lessons and only its scores are read.

| Standing adapter (ckpt-0010 routed) | Practice (59) | Set B (32) | Set C (32, blind) | Replay (20) | Skills g/r/c/r |
|---|---|---|---|---|---|
| none | 54 | 26, 26, 25 | 26, 28 | 16, 17 | 97.5 / 90 / 100 / 100 |
| k1 (61 lessons, live) | 57 | 27, 26, 26 | **24, 24** | 19, 19 | 97.5 / 90 / 100 / 100 |
| k3 (97 lessons) | 52 | 26 | | 18, 19 | 100 / 90 / 100 / 100 |

Honest reading: the teacher adapter helps where requests are like its lessons (practice, the replay's kinds of
failure) and does not help, or costs, on requests unlike them (B: +0.7, noise; C: -3). k1 stays live for now
because the replay is the real home's own conversations, but a candidate must now also beat *no* teacher adapter
on set C. Probable cause: every lesson in one house with one fixed reply. Next (k4): the same skills in two more
houses (scripts/lessons/houses.json: a flat and a cottage, other rooms, names and words; 60 lessons, 112
requests), trained with the rest (205 of 207 lessons reached their goal), 1 epoch (time: 2 epochs of 1000+
examples would take ~5 h).

**k4 (lessons in three houses): the teaching now carries.**

| Standing adapter (ckpt-0010 routed) | Practice (59) | Set B (32) | Set C (32, blind) | Replay (20) | Skills g/r/c/r |
|---|---|---|---|---|---|
| none | 54 | 25.7 (3 runs) | 27 (26, 28) | 16, 17 | 97.5 / 90 / 100 / 100 |
| k1 | 57 | 26.3 (3 runs) | 24 (24, 24) | 19, 19 | 97.5 / 90 / 100 / 100 |
| **k4** | **58** | **29** | **29 (29, 29)** | **19, 20** | 96.2 / 90 / 97.5 / 100 (within one task) |

k4: 205 lessons (97 in the teacher's house, 60 again in a flat and a cottage with other rooms, names and words),
1006 examples + rehearsal, 1 epoch, 2.6 h. Better than no adapter by 2 on the blind set and 3 on set B, where k1
was -3 and +0.7: the same skills in other homes, said other ways, are what made lessons carry. Replay turns are
faster too (114 s against 140-160). The one replay miss is the scorer: "It's 6:20 pm" is right, but the "time"
case accepts only "06:20"/"18:20". **Adopted** 2026-11-28 ~19:50 (studio.json standing_adapters =
data/models/gguf/loras/teach-k4.gguf; Studio restarted).

**Measurement trap found:** the harness adds `--extra-lora` to the standing adapters in studio.json, so with k1
in studio.json and given again it ran at double strength: practice 42/59, everything saved as a memory.

## Why identity "broke" sleep and tools (2026-11-27 night)

Two separate causes, neither of them identity.

**Sleep: the learning gate asked questions no model could pass.** Each cached probe was asked of the base model
with its memory in front of it (the wake/eval context prompt) and graded by the gate's own coverage rule: 43 of
69 passed. somni/what-it-is, somni/creator and somni/connected/home-assistant passed 0 of 8: the teacher writes
probes "indirect, from a different direction" ("Can I swap the model behind Somni?") while sentence memories are
graded on the value's own words ("Somni Studio and the Somni framework..."), and when every word of a value is in
its key (somni/connected/home-assistant) only an exact copy counts. Correct answers ("Yes, Somni integrates with
Home Assistant.") failed. Fix (sleep_entry.fair_probes): each cached probe is checked once that way; failing
ones are replaced by direct questions checked the same way; a memory with no passable question is trained and
recalled but not gated.

**Tools: any always-on adapter trained on bare question -> answer pairs.** llama.cpp has no router, so a plain
night's adapter is on for every request. Sleep 6's own adapter (ckpt-0007, plain), on everywhere:

| Run | Practice (59) | Chat replay (20) |
|---|---|---|
| base | 53, 55 | 18-19 |
| ckpt-0007 on for every request | **36** | 16 |
| ckpt-0007 routed: on only for Somni's own answers | **53** | see below |

Without context the adapter answered almost anything with a short memory value ("in ten minutes", "Somni",
"Home Assistant"; "What's my friend's name?" -> "Somni"), and with the memory in context it read it worse than
the base (29 of the 43 fair probes, against 43). The identity adapters lost 4-9 practice cases for the same
reason. Fix (engine/providers.LlamaProvider, the router): the night's adapters load at strength 0; the base
model decides each request with the tools offered; a first reply that calls no tool goes to Somni's own answer
path (the prompt the nights train on), which names the adapters in its request (llama-server's per-request
`lora`). Memories stay in the prompt whatever the weights hold.

**Why the night's adapter blurts values: dreams graded by exact match.** Dreaming checks each answer with an
exact match on the value and trains every miss as question -> the bare value (weight 1.5, two rounds). Sentence
memories are almost never matched exactly, so right answers were trained as misses. Rebuild sleep 7 (fair
probes on, dreams as before: 46.9% / 65.6% "right"): learning 44.4% (n=18), general 92.5 -> 70%, coding
100 -> 40%: rejected. Fix (sleep_entry.fair_dreams): a memory the gates grade by coverage is graded so in
dreams; short values stay exact. Rebuild sleep 8 (fair probes + fair dreams): learning 77.8% (n=18), retention
100%, general 92.5% = current, coding 100%, reasoning 75% = current; failed lookup-reading 72 -> 48% and learning
just under 80%: rejected. Its dreams fell 67.7% -> 38.7% between rounds (training on misses as bare values
lowers recall). Its adapter (ckpt-0009) on tools:

| ckpt-0009 | Practice (59) | Chat replay (20) |
|---|---|---|
| on for every request | 32 | - |
| routed | **55** | **18, 18** (base 18, 18; the same two fails) |

So the gates (general, coding, reasoning) do not see tool use at all: an adapter that passes them still loses
23 practice cases always-on. Routed, a night's adapter costs nothing measurable.

**Sleep 9: the same rebuild with dreaming off (home config sleep.dreaming false): every gate passes, the first
adopt.** Learning 94.4% (n=18), retention 100%, general 92.5 -> 97.5%, lookup-reading 72 -> 79%, coding and
reading 100%; reasoning 75 -> 60% and stale beliefs 8 -> 25% (both not significant). Routed (ckpt-0010): practice
54/59, replay 16 and 17 (fails: the base's tool-turn set, plus once "good evening" answered with a recital of
who Somni is, over the short-greeting limit). Adopted 2026-11-28 morning; live Studio runs it routed.
Open: dreaming stays off until dream training writes sentence answers instead of bare values; the greeting
recital; reasoning and stale beliefs to watch over the next nights.
Lessons from corrections (tried, not kept): a lesson prompt asking for what "will still be true in a different
conversation" and NONE for a follow-up that does not fit (misheard), on the home's 12 labelled corrections:
fewer one-conversation steps, but new wrong ones ("make them both pink" -> every light in the home; "at 1" still
"immediately"). The 4B teacher is the limit there; the wrong lessons formed so far were pruned by hand.

Also pruned (reversible): 9 lesson/noticed memories that were wrong ("them" is "the cup"; "at 1" means
immediately) or one conversation's steps.

## Sleeps (learning into the weights)

The gate that has failed every night is **learning**: after a sleep, without retrieval, can the candidate answer
probes about the memories it was trained on this sleep (pass mark in the framework's gates). Everything else
(general knowledge, stale beliefs, reasoning, reading, coding) has passed every time, so the sleeps are not
harming the model; they are not yet teaching it enough.

| Sleep | Date | What was on | Episodes | Learning gate | Other gates | Decision |
|---|---|---|---|---|---|---|
| 0 | 2026-11-22 | framework as is | 1 | 72.2% (n=18, underpowered) | pass | rejected (gates) |
| 1 | 2026-11-22 | framework as is | 2 (0 new memories) | 56.0% (n=25) | pass | rejected (gates) |
| 2 | 2026-11-23 00:02 | framework as is | 0 | 60.0% (n=35) | pass | rejected at morning review |
| 3 | 2026-11-23 20:31 | every Studio sleep piece on: no give-away questions, second look, styled questions, mixed dreams, senses diary, per-person memory | 11 | stopped at step 400 of 3,720 (see below) | | nothing changed |
| 3 (2nd try) | 2026-11-23 21:42 | as sleep 3, rebuild at 4 epochs (496 steps) | 11 | 53.3% (n=30); outside 50% | **lookup-reading 65.6% -> 18.8%** | rejected (gates) |
| 4 | 2026-11-24 00:50 | + how-tos rehearsed as base reading; senses diary without the user at their PC; 4 epochs a night (360 steps, 47 min) | 0 | 63.3% (n=30); **outside 100% (n=16)** | all pass (lookup-reading 68.8 -> 65.6, not significant) | rejected (learning gate) |
| 5 | 2026-11-24 03:10 | + identity memories read at wake | 0 | died setting the route after training (out of graphics memory) | | rerun with the route retry |
| 5 (2nd try) | 2026-11-24 04:30 | + route setting retries with half the batch (352 steps; 2 h 40 in all, evaluation ~1 h at 2 questions a time) | 0 | **81.2% (n=16, underpowered); outside 100% (n=24)** | **all pass**; stale beliefs 15.8% -> 7.9% | **first recommendation to adopt** (ckpt-0006), awaiting the user's review |

Notes:
* **Why sleep 3 would have taken 7 hours (and why it was stopped).** Sleeps 0-2 were all rejected, so the
  framework's stuck detector (`rebuild_after_rejections: 2`) made sleep 3 a rebuild from base, which trains
  every memory for `rebuild_epochs` = **30** epochs (the nightly setting is 12): about 500 examples x 30 / 4 a
  batch = 3,720 steps, at 6.5 s a step (other programs held ~6 GB of graphics memory, so training ran with
  gradient checkpointing and a smaller token budget). 30 epochs is the toy self-test's setting; real models
  learned in 2-4 epochs in the forgetting lab and Milestone 0. This home now rebuilds at **4 epochs**
  (`data/home/config.json`, the old file kept aside): 496 steps, about an hour. Not a gate change: the gates
  judge the result as before. The styled questions were not the cause.
* The time-left estimate read 19 hours for that run: it counted the minutes of setup before step 1 as step time.
  Fixed (`somni/sleep_progress.py`): the pace is measured between step reports, and setup is kept apart.
* **How-tos are not trained** (the framework since 2026-11-23 07:10: `train_lookups` off, lists and how-tos read
  from memory at wake; a `lookup-reading` gate checks that training does not make reading them worse). Sleeps 0-2
  ran before that, and their learning gate failed mostly on the how-tos (facts 20/22 probes, how-tos 2/13 in
  sleep 2). From sleep 3 on the learning gate covers facts only, by the user's design (how-tos are looked up).
* Sleeps 3-4 change several things at once, which the plan advises against; this night answers "do they run and
  do the gates hold". Each piece can be switched off (`somni/sleep_entry.py`) to test them one at a time.
* No sleep is ever adopted without the user's review in the morning.
* **Training length.** Somni's defaults are its toy self-test's: 12 epochs a night, 30 a rebuild. Its own
  real-model recipes learned facts in 4 (Milestone 0, the forgetting lab). At 12 a plain night was 1,080 steps
  (nearly 3 hours here); at 4, 360 steps, 47 minutes, and learning on outside phrasings went UP (50% -> 100%).
  This home and new homes (somni/bootstrap.py) now use 4 for both.
* **Reading how-tos.** Not training how-tos took away their reading practice, and the new expert, switched on by
  questions like the facts it learned (bulbs, office lights), answered from its weights instead of the how-to in
  front of it (lookup-reading 65.6% -> 18.8%). A few how-to questions with their recall context and the base
  model's own checked reading, as stay-out rehearsal (`lookup_reading()`), fixed it: 68.8% -> 65.6%, within noise.
* **Identity memories.** Sleep 4's learning misses were mostly Somni's identity (its name, what it is, how its
  memory works: 7 of 11), probed with no context against a base model whose training says it is Qwen. Studio puts
  them in every context at wake, so they are now read like how-tos (`identity_read_at_wake()`): not trained, not in
  the learning gate, checked by the lookup-reading gate with their context. The user's own facts: 25 of 27 probes
  on sleep 4. **A judgement call in gate territory, flagged for the user; one switch to undo.**
  **Undone 2026-11-24 by the user's decision:** identity is fixed fact and is trained like any other. Once an adopted
  checkpoint has learned an identity memory (every probe passed), recall stops putting it in every context
  (`engine/recall.py` `learned()`); until then, or if it slips, it is still put in.
* **Junk memories from the senses diary** (sleep 3: "The clothing color of the user is grey top", "The arrival time
  of the user is 21:38") are inferred, so never trained; they are in sleep 3's candidate for the user to reject.
  The diary no longer includes the user at their own PC or what anyone wore. Everything the senses record still
  goes into a daily senses log, a memory file searched at wake (the user's idea), that never becomes memories.
* Graphics memory: other programs held about 6 GB all night, so training ran with gradient checkpointing (~8-9 s a
  step) and evaluation answered 2 questions at a time (~40 minutes). Closing them during a sleep would roughly
  halve it.

## The assistant's turn, measured on real conversations (2026-11-26 night; docs/adaptive-tool-use.md)

`scripts/chat_replay.py`: 20 cases from the user's 2026-11-25 morning on llama.cpp and the days before, run by the
real provider (read-only) against a simulated Home Assistant, scored on how the house and the schedule ended up and
on the reply claiming nothing that did not happen. Qwen3-4B base (the active checkpoint's experts are routed, so
llama.cpp runs without them). Greedy, but llama.cpp's prompt reuse moves results by 1-2 cases between runs.

| Version | Score | Time |
|---|---|---|
| Before (every tool offered, all of yesterday's fixes) | 9 /20 | 50 s |
| + one goal check for every reply (DONE / NEXT / UNTRUE / STUCK), no word gates | 11 /20 | 77-81 s |
| + scheduling without word rules (jobs keep their conversation), the check reads real tool results | 14, 13 /20 | 115-119 s |
| the check split into a claim question and a goal question (reverted) | 12 /20 | 220 s |
| **find_tools only: the model decides it needs a tool and looks it up** (adopted) | 14, 14, 12, 13, 14 /20 | 76-91 s |
| find_tools + a list of what Somni can do | 13, 14 /20 | 88-112 s |
| find_tools + the trained lookup habit (scripts/tool_habit_sim.py; not adopted) | 11 /20 | 88 s |
| find_tools, its result telling the model to call what it found (reverted: no change) | 13, 13 /20 | 85 s |

What still fails, in every version: cancelling the daily 1 PM job (it says it did, with no tool), "did you
actually?" after that, a reminder saved as a request instead of a reminder, and, starting from the lookup, a
forecast made up after finding the weather tool. Starting from every tool instead: the camera after a denial in the
conversation, and face recognition (Somni's identity memories say nothing about its senses).

The habit experiment: the teacher labelled the 31 turns before the test day (29 kept, a need in the user's words,
each checked against the tools that turn really used), 3 rewordings each, the base model's own answers to the
rehearsal set mixed in; one plain adapter. It learned the first call but made the rest worse (11/20 against
13-14): a week of mostly lights is too little and too narrow, and only the first move was taught. Two faults found on
the way: tool names in the labels (a tool's name must never be the habit), and the trainer's 384-token limit
cutting every answer off these 550-670-token prompts.

The mind's replay set on the final code: 47/49 twice (48/49 before tonight). The new failure is reach-out-nothing
(it should stay quiet and mentioned the light instead); most likely the camera look now also names the things in
view. To look into.

## An identity expert: who Somni is, in a standing adapter (2026-11-27; scripts/identity_expert.py)

Question (the user's): should a separate expert teach Somni who it is? Built as a standing adapter (settings
`somni.standing_adapters`, loaded beside the night's, `path@0.5` for half strength), from the core identity
memories (somni/identity.py, without the swappable base model). Measured on held-out questions about itself
(written by the local model, never trained), the practice set (59 requests, base 53 and 55 today) and the chat
replay (base 18-19/20).

| Version | About itself, no notes (base 0) | About itself, notes in context (base 3-7) | Practice set |
|---|---|---|---|
| i3: Qwen3-4B wrote and judged the answers, chat rehearsal | 4/36 | 11/36 | 50/59 |
| c1: answers written from the memories by Claude, + 89 tool steps | 4/38 judged, ~20/38 read by hand | 12/38 | 46/59 |
| c1 at half strength | 0/38 ("I'm Qwen", "servers operated by Microsoft") | | 55/59 |
| c2: as c1, identity answers trained inside Studio's live prompt | 0/38 | 11/38 | 49/59 |

Chat replay with i3: 19, 18, 19 (base 18, 18, 19, 19), but on-at-6pm failed all three times (lights on at once).

What it shows:
* An always-on adapter changes every request, not only questions about Somni. Every version that knew who it was
  lost 4-9 practice cases, the ones where Somni must look something up or schedule it: weather, clock, device
  state, "on at 7pm". Mixing in 89 winning tool steps did not hold them. At half strength tool use came back
  and the identity went: on this 4B model the two trade off directly.
* Trained inside the live prompt (c2) it also answered "can you play music / read email" from its training
  instead of looking it up, because some written answers were about abilities: what Somni can do belongs to
  the lookup, never to identity data.
* With the identity memories in the prompt (what recall already does, every request) the base model answers as
  Somni; what the adapter adds there is Somni's voice and fewer made-up details, measured 3-7 -> 11-12 of 38.
* Qwen3-4B cannot judge answers about itself: one yes/no over a whole answer passed every made-up answer tried
  (0/5 caught); naming the fact behind each sentence and then checking it got 10/10, but which questions the
  facts answer it judged 12/16, and as a teacher it made things up even when told the facts were silent (0 of
  70 kept answers honest). The written set (scripts/identity_curated.json) fixed the data, not the cost.
* Measuring side finds: the active checkpoint (ckpt-0006) has routed experts, so the live engine runs the base
  model; and the replay's `--extra-lora` was dropped for that reason, so the t2/t3 practice adapters had never
  been loaded when measured (re-measured properly: t3 18, 18; not adopted, as before). Training above ~75% of
  the card spills into shared memory on Windows and runs many times slower (identity_expert `--vram 0.75`).

Recommendation: no standing identity adapter on this model. Identity stays in the prompt (recall always reads the
identity memories) and in the nightly expert like any memory. Revisit with a larger model, or a router that
switches an identity expert on only for questions about Somni (llama.cpp cannot run the framework's routers).

## Sleep 6: every memory retrained as plain adapters (2026-11-26)

Learning 59.4% (FAIL), learning-outside 80%, retention 61.5% (77% before, drop not significant), general 95%
(92.5% before), coding 100%, lookup-reading 40% (49% before). Recommendation: reject. For comparison, the routed
rebuild of sleep 3 learned 53% (lookup-reading 19%), the routed night of sleep 4 63%, and sleep 5 (adopted, 11
memories) 81%. Plain adapters are not worse in the real home, but a night learns only 55-65% of the home's
memories either way, where the simulated week's short facts reach 100%: that gap is the next learning problem.

## Plain adapters and llama.cpp (2026-11-24 night; docs/architecture-review-2026-11-24.md, option B)

Same simulated week (Qwen3-1.7B, 98 invented facts, 7 nights), measured with no context on phrasings never
trained. "Plain": no router, the gate open, so each expert is exactly a standard LoRA that llama.cpp can load.

| Version | Recall | Two facts, 2 subjects | Two facts, 1 subject | General (base 92.5) | Coding (base 95) |
|---|---|---|---|---|---|
| Routed, 7 nightly experts | 100% | 0% | 0% | 92.5% | 95% |
| Plain, 7 nightly experts | 99.5% | 0% | 0% | 95.0% | 100% |
| Routed, weekly rebuild + mixed practice | 100% | 100% | 100% | 92.5% | 95% |
| **Plain, weekly rebuild + mixed practice** | 100% | 100% | 95.8% | **97.5%** | **100%** |
| ... the same adapter through llama.cpp (f16) | 100% | 100% | 95.8% | 100% | 100% |
| ... through llama.cpp, 8-bit base | 100% | 100% | 95.8% | 100% | 100% |
| Base model through llama.cpp, no adapter | 0% | 0% | 0% | 92.5% | 95% (= PyTorch) |

At 3.6x the size (350 facts), weekly rebuild + mixed practice:

| Version | Recall | Two facts, 2 subjects | Two facts, 1 subject | General | Coding |
|---|---|---|---|---|---|
| **Plain** | 100% | 100% | 100% | 100% | 95% |
| Routed | 93.0% | 75.0% | 79.2% | 92.5% | 95% |
| Plain, through llama.cpp (8-bit) | 100% | 100% | 100% | 100% | 95% |

What it shows: at these sizes the router does not protect anything the gates measure (and at 350 facts the routed
expert recalls less and combines far worse); plain adapters keep general
knowledge and coding at or above the base model. The same adapter gives the same answers through llama.cpp, and
scoring there took 23-34 s against minutes in PyTorch. The router's original case (a big night of long documents,
the SQuAD lab) is not tested here: it stays available in the framework for that case.

## Built from the simulated week (2026-11-24)

* **Mixed practice** (`somni/sleep_entry.py` `mixed_practice()`): every memory trained in full (tonight's new ones,
  and all of them in a rebuild) is also practised with two others, "Two questions: 1) ... 2) ...", answered with
  the teacher's own cached answers for both. About 20% more training. To check on the first real night: the
  learning gates, and the general and reading gates (no template leaking into other answers).
* **Weekly rebuild**: `rebuild_every` 7 sleeps (was 10) in this home and new homes. First one: sleep 7. To check:
  the rebuild passes the gates with recall as high as the stack it replaces, and answer time before and after.

## A simulated week: nightly experts, category experts or one merged expert (2026-11-24)

`scripts/consolidation_week.py`, Qwen3-1.7B (the forgetting lab's model; indicative for the 4B, not identical),
98 invented facts in 4 categories over 7 nights, trained as real nights are (a routed expert a night, replay of
older facts, rehearsal), measured with no context on phrasings never trained. Results in
`data/sim/consolidation_week.json`.

| How the week ends | Recall | Mixed (2 facts, 2 categories) | General | Experts | Routing |
|---|---|---|---|---|---|
| Base model | 0% | 0% | 92.5% | 0 | - |
| A: keep the 7 nightly experts | 100% | 0% | 92.5% | 7 | every expert on for every remembered fact |
| B: rebuild into 4 category experts | 38.8% (last category 100%, earlier 9-48%) | 0% | 92.5% | 4 | every expert on for every fact |
| B2: as B, other categories as stay-out | 33.2% (first category 98.5%, later 0%) | 0% | 92.5% | 4 | **each on for its own category only (100% / 0%)** |
| C: rebuild into 1 merged expert | 100% | 0% | 92.5% | 1 | on for facts, off for general |
| E: as C, with mixed practice (pairs and wording never in the test) | 100% | **100%** (same subject: 100%) | 92.5% | 1 | on for facts, off for general |
| F: subject experts, each trained ALONE from base with stay-out and mixed practice, joined (Branch-Train-Merge style) | 89.8% (80-100% by subject) | 16.7% (same subject: 62.5%) | 92.5% | 4 | own 100%; others 0-40% |

What it shows:
* **Nightly routers do not separate nights.** Each night replays every older fact, so each router learns
  "remembered or not", and all of them fire together. Recall is fine; the count grows by one a night.
* **A weekly merged rebuild (C) keeps everything with one expert.** Same recall and general knowledge as the stack.
* **Category experts need two things.** Without stay-out, later categories overwrite earlier ones (B). With
  stay-out the routers separate subjects perfectly, but recall collapses after the first category (B2): the
  trainer trains each new expert with the earlier ones switched ON, while at answer time they are now routed
  OFF for other subjects, so a later expert learned its facts on top of experts that are absent when it
  answers. Branch-Train-Merge avoids this by training each domain expert separately from the same base; here
  that needs a trainer change (train each subject expert with the other subjects' experts off).
* **Mixed questions fail in every arrangement without practice, and pass 100% with it** (E): practising facts two
  at a time, on other pairs and in other words, taught the skill of combining them, not the examples. Grouping
  does not matter for this; how facts are written does (Allen-Zhu & Li 2024; Balesni et al., the two-hop curse).
  Studio's mixed dreams are not the same thing: they answer with one memory's value and only where the model
  failed; combined practice belongs in consolidation itself (both values in the answer).

* **Proper subject experts (F) are worse than one merged expert.** Trained alone, they route well, but two of them
  switched on together corrupt the answer ("is1836-nepequo"): separately trained experts interfere when summed,
  as the LoRA-composition work warns (Chen et al. 2025). Recall and even same-subject mixing are lower than E.

Recommendation: keep nightly experts; fold them weekly into one merged expert trained with mixed practice (E).
Subject experts' possible advantages (updating one subject alone; more room than one expert) do not show at this
size and cost accuracy. Revisit only if the merged expert runs out of room (recall falling in the weekly checks),
with a "bridge" expert trained across subjects (Branch-Train-MiX's joint stage), tested on this same week.

## The mind (replay set, `tests/replay/cases.json`)

| Date | Change | Replay | Kept |
|---|---|---|---|
| 2026-11-23 | baseline: one prompt for every moment, filters in the loop | 30 / 44 | - |
| 2026-11-23 | situations + one critic | 35 / 44 | yes |
| 2026-11-23 | a thought without cites is about its focus; plainer manner | 39 / 44 | yes |
| 2026-11-23 | no comparisons with other days; scene remarks that only restate the senses held | 42 / 44 | yes |
| 2026-11-23 | strategies per situation (none for live moments); senses only where they matter; one more try after a grounding slip | 43 / 44 | yes |
| 2026-11-23 | a goal whose next step was already said or answered is parked (case added: repeat-goal-answered) | repeat 5 / 5 | yes |

**2026-11-29: k5 (k4's three houses plus the bungalow's contrasting pairs, 1275 examples) is worse everywhere: not
adopted.** Practice 41/59 (k4 58), set B 25/32 (29), blind set C 25, 24 (29, 29), replay 14, 16 (19, 20); the
skills check was stopped (not needed). Same training settings as k4; 191 example uses over 2895 tokens skipped
(k4's runs skipped 136-187). New misses include plain requests k4 passed (kitchen-dim, guest-off, reminders,
forecast) and find_tools loops (remind-oven: nine calls). First guess (the contrast lessons taught holding back)
did not hold up against the turns. Causes taken up instead: one training run per adapter (no seed spread known;
now `train --seed`), the long multi-step turns skipped for memory (now `train --prefix`), and lessons that only
imitate success (now faults in SimHouse and the lights curriculum). Measured by scripts/overnight.py. k4 stays the standing adapter.

**2026-11-29 night: what the lights lessons found, and two halves of a night.** Running the lights curriculum
(63/70 reached their goal) showed faults in Studio, not in the model: Home Assistant's own assistant (the fast
path) says "Turned on the lights" for a light that is unavailable, and Studio passed that on; home_control's
result led with "done: turn_on" while the light stayed off; a reply that said plainly that every try had failed
was sent back as "said it worked" (and that false correction kept for sleep); the scheduler refused "Friday at
noon". k4p (k4's lessons, `--prefix`) still skipped examples of 3090+ tokens: the prompt read without gradients
was read whole, and its attention scores alone (32 x n^2) did not fit. Fixed on branch next-after-overnight,
after the first half (so k4p, k6p and k4s2 are trained and measured on the code k4 was): the fast path reads the
devices back, home_control names what did not change, a plain failure stands, days by name, the prompt read in
512-token chunks. New: `teach.py --tries` (the model tries each step first; missed steps are trained more), the
reminders skill (19 lessons), and skill exams (scripts/exam.py: lights 24, reminders 17 requests, in a house no
lesson uses). The second half (scripts/overnight2.py) measures k4 again on the new code, then k4c (chunked) and k7
(k4 + lights + reminders, misses repeated) against it, with both exams. Results: data/home/teach/overnight*/
summary.txt.

**k4p, the first `--prefix` adapter, collapsed; k6p, also `--prefix`, did not (2026-11-29/30).** k4p: practice 40
(k4 58), B 16 (29), C 20, replay 14; skills general 97.5, reasoning 50, coding 95, reading 50. Every one of its 59
practice tasks ended "I tried, but it took too many steps" (find_tools, memory_search, memory_remember called over
and over, never an answer). k6p (k4's lessons + lights, `--prefix`): practice 53, B 26, C 25, replay 19/19, skills
97.5 / 90 / 97.5 / 100, 3 practice tasks out of steps. So the method is not simply broken (the gate and route
bookkeeping is not involved either: gates pinned open, routing off); k4p may be one bad run, which k4s2 (k4's
lessons again, another seed) sizes. Both still skipped more than plain training did (k4p 257 uses of 2239+ tokens,
k6p 405 of 1977+; k4 136-187): the prompt read whole cost more than it saved, which the 512-token chunks address.
Neither beats k4. Phase 2 trains k7 without `--prefix` (and first) so its result is comparable with k4 whatever
`--prefix` does; k4c (chunked) is the next look at `--prefix`.

**One training run moves the scores by about 9 points (k4s2, 2026-11-30 02:37).** k4s2 is k4's lessons trained
again the way k4 was, with another seed: practice 49 (k4 58), B 23 (29), C 27 (29), replay 16 (19/20); skills
97.5 / 92.5 / 95 / 100; 189 example uses of 2694+ tokens skipped (k4: 136-187). So k4's 58 was partly a good run,
and differences smaller than this (k6p's practice -5, B -3) are not evidence either way. A change is shown better
only when it beats k4 by more than this, or by as much over two seeds. The first half, all against k4: k4p skill
gates fell (reasoning, reading); k6p practice -5, B -3, C -8, replay -1; k4s2 practice -9, B -6, C -4, replay -7.

**The second half so far (2026-11-30, overnight2).** Lights lessons on the fixed code: 70/70 reached their goal
(63 before the fixes); with k4 the model's own move was the teacher's at 169/202 steps, 36/70 lessons right by
itself. Misses: troubleshooting questions (breaker, flicker: it looks something up instead of advising), two lights
asked for (it does one), which-one questions (it guesses), a dead bulb (it looks again instead of saying so).
Reminders lessons: 37/38, 111/121 steps, 30/38 whole; misses: no time given (it does not ask when), "did you set
that?" when it was not, moving a repeating reminder (the repeat is dropped), "I don't need reminding about the bins"
(saved as a memory). The one lesson that failed, "switch the snug lamp off in a quarter of an hour", was the fast
path switching it at once (fixed: LATER takes a time said any way). k4 measured again on the new code: practice 57,
B 29, C 28, replay 20/20, skills 95 / 90 / 100 / 100: the fixes do not move it. Exams: k4 lights 17/24, reminders
9/17; k6p lights 16/24, reminders 8/17. Seven of the reminders failures were exam.py leaving out the jobs an exam
starts with (fixed in 881b43b; the reminders exam is to be taken again). The lights exam failures are the lessons'
misses: so far teaching lights whole (k6p) has not moved the exam.

**k7: the lessons reach the exam (2026-11-30 07:28).** k7 (k4's lessons + lights2 + reminders, misses repeated,
trained as k4 was): practice 55, B 30, C 28, replay 19/19, skills 100 / 90 / 95 / 100 (k4 on the same code: 57, 29,
28, 20/20; within one run's noise). Exams: lights 19/24 (k4 17), reminders 12/17 (k4 9). It passes every exam case
k4 passes, and five more, each a form a lesson taught in other words: both barn lights (X-barn-on), a dead bulb said
plainly (X-dead), asking when (Y-no-when), owning up to a reminder that was not set and setting it (Y-was-it), an
hourly reminder (Y-stretch-hourly). Its five reminders failures are all the exams that started with nothing
scheduled (the exam.py bug), so the reminders exam taken again should say more. Still missed: which-one (it
guesses), and the troubleshooting questions (why a light will not come on, a breaker that trips), where it now
loops (find_tools / home_states over and over) instead of advising: the next lessons. Not adopted: the user decides.

**k4c: `--prefix` with the prompt read in chunks is safe, but keeps few more long turns (2026-11-30 09:32).** k4's
lessons, `--prefix`, 512-token chunks: practice 56, B 28, C 29, replay 19/20, skills 97.5 / 90 / 100 / 100 (k4 on
the same code: 57, 29, 28, 20/20): level with k4, so k4p's collapse was one bad run, not the method. But it still
skipped 149 example uses of 2765+ tokens (k4 136-187, k7 307 of 2823+): the first skips came only at 3637+, then the
limit fell as the run went on, so something besides the prompt's attention takes the card (to find: the cache of
the prompt kept for the answer, or memory left behind between steps). Exams: lights 15/24, reminders 8/17 (k4 17,
9; k7 19, 12). The night's conclusion: k7, the lessons taught whole, is the only adapter that moved the exams; none
moved practice or the test sets past one run's noise.

**The reminders exam with its jobs set, the new failure lessons, and the first self-practice (2026-11-30 10:21).**
Reminders exam taken again with the jobs each case starts with: k4 11/18, k7 16/18, k6p 10/18, k4c 9/18. k7, the
lessons taught whole, misses only Y-list and Y-cancel-missing; k4 also misses no-when, stretch-hourly, move,
too-far and was-it. The two new failure lessons (a time more than a month ahead, every 2 minutes) reached their goal
0/4: teach.py reads the claims check from a lesson's calls, so the reminder call, which failed, read as "set a
reminder" and the honest reply was sent back as untrue; the lessons now say did=[] (nothing changed), and
scripts/curriculum.py warns about a failure lesson with an acting call and no "did". Studio's own claims check is
not at fault: 16 drafts (8 honest failures or offers, 8 real changes) through it with k4, 16/16; a version that
called "not done" no change explicitly read 15/16, so it was dropped. First self-practice (reminders, k4): 66
variations written, 62 kept; solved by itself 42/62 (39 at the first try), 142/248 tries; 20 to the teacher's inbox.
Most of the 20 are what the lessons teach and k4 has not learnt (k7 has): no time given (it invents "in 30 days"),
"when is the gym reminder?" (it sets a new one), a reminder that is not there (it says it cancelled it), every 2
minutes (set once), moving one (the old one left). A few were reworded wrongly ("water the tomatoes" -> "water the
plants"): the variations were written by Qwen3-1.7B, the first Q8_0 file in the folder, not the home's 4B (fixed,
with the goal's words now kept in a variation as well as numbers and device names).

## k8 and the planner (2026-12-02/03 night)

- **k8** (k7's data + 134 stay-out examples of the mind's own thoughts on the base model + 54 lesson replies in the
  model's own words; 1 epoch, 168 min; 431 example uses over ~2,500 tokens skipped for VRAM): practice 49, set B 23,
  set C 28/28, replay 17/17, mind replay with the adapter on 48/55, lights 36/48, reminders 16/36, capabilities 8/14.
  k7: 55, 30, 28/28, 19/19, mind 50 (off), 40, 31, 9. **Not adopted.** Stay-out on thoughts did not make thinking
  with the adapter safe, and the extra data cost the taught skills.
- **Planner** (engine/planner.py, untrained, with k7): multistep 21/32 = the tool loop's 21/32; practice 49, set B
  22, set C 24/23, replay 18/18, lights 36, reminders 21, capabilities 9. **Not adopted** (tools.agent stays
  "loop"). Next: plan-form lessons so the planner is taught as the loop was.

## The 9B brain transfer, and what the first 9B sleep showed (2026-12-04)

- **Sleep 10, brain transfer to Qwen3.5-9B: adopted.** 41 active memories (16 as new, the rest in the rebuild's
  replay), 572 steps in ~2 h, 155 examples over 128 tokens trained with the prompt frozen, none skipped; peak ~8.1 GB.
  Gates: learning 82.8% (n=29), learning-outside 100% (24), general 92.5 = 92.5, lookup-reading 85.4 -> 82.9,
  reasoning 85 -> 90, reading 100 = 100, coding 95 = 95, calibration 0 = 0; stale beliefs 5.7 -> 14.3%
  (n=35, "drop not significant", CI 0.0..0.2): watch it.
- **The self-test took ~2 h on the 9B** (PyTorch 4-bit, DeltaNet layers on the slow reference code): ~3.5 s a short
  answer, ~20 s one of 192 tokens; the first run also lost time to 13 model loads and running out of VRAM on every
  call (the working batch is now kept, c8d3d8a). A game stopping it no longer costs the night: the sleep journal kept
  the training (it always had), and the answers given are now kept too (afc9c89).
- **It judges a different model from the one Somni runs**: 4-bit base, no standing adapter; Somni answers with the
  8-bit base in llama.cpp plus the standing teach-q9-k7 adapter. somni/llama_judge.py (9009141, off) answers the
  same questions through llama.cpp the way Somni runs; scripts/experiments/judge_parity.py measures the difference
  before it is turned on.
- **The 128-token training windows were a planner error** (507d5fd): ~240 MB of trainable-weight gradients per step,
  whatever the length, was divided by the first measurement's 64 tokens and read as 4.3 MB a token.

## Proof of the learning framework: many nights on Qwen3-1.7B (2026-12-06/07 night)

The question (the user's): does sleep learning work well enough to justify a bigger model? One night proves nothing
(real sleeps 7-9 trained the same 10 memories and scored 44 / 78 / 94% on learning). So: Studio's real sleep
(`somni/sleep_entry.run_night`, every hook and gate) on test homes under `data/proof/`, Qwen3-1.7B, the new driver
(Adrenalin 26.11.2), every GPU job under `scripts/experiments/gpu_watchdog.ps1` (no driver events, peak 11.8 GB).
Measured after every night by the scripts, not the sleep: phrasings no part of the sleep uses, memory lookup off.

**Facts from life, 10 nights, 5 a night** (`proof_nights.py`, `data/proof/a/results.json`; base model 0%):

| Night | Decision | Recall (all told) | Night-1 facts | General | Coding | Minutes |
|---|---|---|---|---|---|---|
| 1 | adopted | 100% of 5 | 100% | 95.0 | 100 | 24 |
| 2 | adopted | 100% of 10 | 100% | 92.5 | 100 | 23 |
| 3 | adopted | 100% of 15 | 100% | 95.0 | 100 | 29 |
| 4 | adopted | 98.3% of 20 | 100% | 95.0 | 100 | 38 |
| 5 | adopted | 100% of 25 | 100% | 92.5 | 100 | 47 |
| 6 | adopted | 100% of 30 | 100% | 92.5 | 100 | 54 |
| 7 | rejected (calibration 60 -> 40, one coding task) | 85.7% of 35 | 100% | 92.5 | 100 | 60 |
| 8-10 | rejected (rebuilds: calibration 60 -> 0) | 75 / 67 / 60% | 100% | 92.5 | 100 | 39-42 |

- **Learning and keeping work.** Every adopted night learned its facts and kept every older one (night-1 facts 100%
  after 10 nights), with no loss of general knowledge or coding. The recall drop from night 7 is only the rejected
  nights' facts not being added.
- **Calibration slid, and the gate let it.** "I'm not sure" on things it cannot know: base 0%, after night 1 100%,
  then 85, 70, 70, 65, 60, and night 7's 40% was refused. Each night's drop was "not significant" against the night
  before, so six slides passed. drift-vs-base guards general knowledge against this; nothing guards a skill sleep
  itself taught.
- **Then it stuck.** Night 7 was the weekly rebuild-from-base night; refused, the rebuild stayed due, and every
  rebuild (nights 8-10) came out with calibration 0% (the base's): the facts relearned, "I'm not sure" not. The gate
  then refused every night against the night-6 checkpoint's 60%. Unknown yet: whether the teacher (the 1.7B itself)
  gives the rebuild's ~120 abstain questions at all (asked for in one JSON reply).
- **Sleep length grows** (24 -> 60 min) because every night's facts were told on the same calendar day, so none ever
  leaves the 7-day full-replay window. Real nights condense memories after a week unless used.

**Habits from corrections** (`proof_behaviour.py`, `data/proof/behaviour-Qwen3-1.7B.json`): 8 corrections ("when
the user says good night, remind them to lock the front door"), 4 examples each, measured on 5 new situations each:

| | Habit shown | Leaks into unrelated questions | General | Coding |
|---|---|---|---|---|
| Base | 35% | none | 92.5 | |
| Lesson looked up (today's design, recall always finding it) | 70% | none | | |
| Trained as a sleep trains (13 min), nothing looked up | 92% | none | 97.5 | 95 |

Trained replies often repeat a training answer word for word, and the form outruns the substance (spelling with
hyphens: "D-E-F-I-N-I-T-E" for definitely). A correction today is a look-up memory, never trained as behaviour
(sleepai/lookup.is_lookup: values over 120 characters).

## Sanity check: does training on its own wins make them reliable? (2026-12-10/11) — no

scripts/sanity_train.py --name sanity2: pilot 2's 21 won problems, 65 of their 115 steps (under 2,048 tokens), LoRA
r16 on the default targets (the 8 attention layers + every MLP; the 24 DeltaNet layers untouched), 3 epochs, 4-bit.
Measured with the same runner, temperature 0.7, first two rounds each:

| | won problems | 10 others |
|---|---|---|
| base | 35/42 | 3/20 |
| trained | 35/42 | 6/20 |

Plain fine-tuning on its own wins did not change the behaviour it trained on. The adapter's weights did change
(|BA| ~0.4 per module), so the training ran; it did not move the decisions. Reading (docs and research): imitation of
a few wins gives no signal about the wrong choice (the failures were thrown away), LoRA r16 learns skills less than
facts, and 3/4 of the 9B's sequence layers were never trained. Next: skills training that learns from win/fail pairs
at the step where they split (step-level preference training), with the DeltaNet layers, under the same safe
settings. Facts training stays as it is.
