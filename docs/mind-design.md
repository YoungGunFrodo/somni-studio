# Somni's Mind: Design Document

*Draft 1, 2026-11-22. Revised after the design review, the blind review and the adversarial review
at the end of this document; changes made because of a review are marked **[R#]**, **[B#]** or
**A#**.*

**Status (2026-11-22): phases 1 to 5 built, phase 6 in part; off by default** (`mind.enabled`; the
Mind tab switches it on). Not yet run on the real model (the GPU was in use for a game).

| Part | Where | State |
|---|---|---|
| Journal, attention, musing | `mind/journal.py`, `mind/attention.py`, `mind/loop.py` | built |
| Drives, goals, agenda, intentions, bring-up queue, remarks in chat, value ledger, check-in | `mind/drives.py`, `mind/books.py`, `mind/ledger.py`, `loop.py`, `web/js/ui/chat.js` | built |
| Self-model, investigations (read-only tools), skills with checks, fix verification | `drives.py`, `loop.py`, `service.run_tool` | built |
| Self-improvement of thinking, **redesigned for A5**: strategy variants scored only by checkable outcomes (ratings, replies, accepted proposals, confirmed conclusions, finished goals), chosen by an upper-confidence bound, archive with parents, variants about the rules refused | `mind/strategies.py` | built (online, no offline replay harness) |
| Governor, charter limits, provenance rule, autonomy ladder per action class with audits, handoff contract | `mind/governance.py`, `books.Handoff` | built; handoffs wait until a bigger agent exists |
| Looking ahead (predictions, schedule offers), conclusions as inferred memories with the user's yes | `drives.py`, `service.remember` | built |
| **Starting conversations and learning when to talk** (user's request): a reach-out thought when rapport is high (time since you last talked) and you can be reached; presence from keyboard/mouse activity, Studio open, gaming (any other program above 10% GPU, stricter than the guard's 40%), Home Assistant presence/person/motion sensors; per-moment reply chances learned by Thompson sampling; a Windows notification when Studio is closed but you are at the PC | `mind/presence.py`, `mind/timing.py`, `loop.deliver`, `service.PresenceWatch` | built |
| Camera perception | `mind/camera.py`, `mind.webcam` | **presence only**: the PC webcam (via ffmpeg, 96x72 grayscale bursts every 30 s, frames discarded, numbers kept) and Home Assistant person/motion sensors count as "seen"; looking at what is in a picture is not built (needs a vision model) |
| Simulated home for reproducible exit tests | | **not built**: unit tests use fakes instead |

### First real runs on the 4B model (2026-11-22, night)

Found and fixed by running the mind on the real model, in order:

1. Restarts re-logged unchanged connection statuses as happenings; "connected" scored as rare news. Now only changes count (a break, or working again after an error).
2. The journal started empty, so there was nothing to think about: on its first run it now starts from the last 30 days of episodes and tool lessons (`mind/backfill.py`).
3. Backfilled tool events carried Somni's own wrong reply ("the WiZ lights are not connected") labelled as a tool finding; the mind believed it. Tool events now hold only the request and the outcome; corrections hold what Somni wrongly said, as `self`.
4. Goals were things it cannot do ("implement a standardized response flow"): goal-forming is told what it can do, and a goal to change its own code is turned into an idea told to the user (`SELF_CHANGE`).
5. One need formed the same goal six times in a row: a need that just tried waits 6 hours unless something new happened; goals are compared with existing ones.
6. The 4B model left out the tool for checks: code now infers it from the words (`infer_tool`).
7. A check recorded "6 devices" (the UI's one-line label): the mind now gets what the model would see from the tool.
8. Conclusions over 40 words were refused by the memory checks: trimmed to their first sentence.
9. Remarks were 60 words long and named entity ids: two sentences at most, no ids (refused in code).
10. A remark's `kind` collided with the event bus's own argument: every remark would have failed. Renamed `remark_kind`, and a test sends one through the real bus.
11. A remark went to a browser tab open on an empty desk: "reachable" now needs the user present (at the PC, seen, or just talked).
12. Failures already fixed (the office lights worked again at 18:27) kept the competence need at 0.95: a failure followed by a success of the same tool no longer counts, and needs fade with a two-day half-life.
13. The GPU guard ignored a game at 28.5% GPU (its threshold is 40%): the mind uses its own 10% rule for thinking and talking.
14. The mind read Somni's own training "sleep" as the user's and proposed looking into "the user's sleep patterns": sleep happenings are now labelled "Somni's own overnight learning (its training, not the user's sleep)".
15. It planned to ask which lights "turn them back on" meant, ten hours after the request: happenings older than an hour now say how old they are.
16. Three queued messages were about the same office lights, each worded differently: a message whose cited happenings are mostly covered by one still waiting is held as the same topic.
17. Evaluation in sleep 2 ran out of VRAM batching 16 how-to questions with their memories in context, and the whole sleep failed: batched answering now halves its batch on out-of-VRAM (framework b81c6de).
18. A goal whose question was held asked it again every turn: a goal with a question waiting for the user is not worked on until it is answered (it parks after its stalls, as before).
19. Look-back conclusions skipped the topic check and queued "I've noticed: …" twice, worded differently: conclusions get the same check.
20. After midnight the time of day read "afternoon" (hours 0-4 fell through): they are night.
21. A question was filed as a "propose" with no request (4 of 4 on one goal), and remarks named devices as "Office light (entity_id: light.x)": a question without a request is an ask, and the bracketed id is removed (a bare id is still refused).
22. (2026-11-23 morning) A goal's question was brought up at 07:04 (a notification; the user was barely at the PC) and the goal wrote it again at 07:34: a goal now waits while its question is unanswered, and a question nobody reacted to within 10 minutes, with the user silent since, goes back in the queue to be asked again at the next good moment (3 tries in all). If the user talked since, they saw it and it is not repeated.
23. Movement in front of the webcam at 7-8 am was read as "possible unauthorized access". Not fixed by telling the model in code what the camera means (the user's rule): the mind is given only facts the PC reports ("You run on the user's PC. The camera \"onn USB 2.0 webcam\" is plugged into that same PC.", now the "Your senses" block, `mind/senses.py`, see `docs/senses-design.md`), and what it sees or which room it is in comes from the user, as memories, or by asking.
24. After an engine unload the Studio server still held 1.6 GB of graphics memory, and the sleep that followed had to train with gradient checkpointing: unloading now also hands back PyTorch's cached memory (to be measured after the next restart).
25. (sleep, Studio-side) About a quarter of the training questions for sentence memories named the answer ("I know the user has a friend named Sam. What's the name of that friend?", 3 of 6 for that memory; the trained model answered it "sir"). Somni's echo check only catches the whole answer repeated: `sleep_entry.no_giveaways` also applies Somni's probe rule (`lookup.gives_away`) to sentence memories. Built in Studio only; the framework is changed only after this is proven here.

Tests: `tests/test_mind.py`, `tests/test_mind_full.py` (72 tests).

## Overview and goals

Today Somni only acts when it is spoken to (or when a job the user scheduled comes due). Between
questions it does nothing, and the only time it changes itself is a sleep. This document designs a
**mind**: a process that runs whenever the machine is free, notices what is going on, decides for
itself what is worth doing, does it, judges how it went, and gets better at all of that over time.

The user's request, in their words: "something that can learn and do things and think on its own
and not need my input and provide its own input about stuff like a real person", that "can think
about itself and how it can improve itself", and that is "a dynamic system, so we don't have to
constantly hardcode goals".

**Goals**

1. **Self-directed.** Somni chooses its own work. Nobody writes its to-do list.
2. **Dynamic.** Goals, interests, skills, ways of thinking and its picture of itself are learned
   data that grow and change. Code fixes only a small core (purpose, limits, how value is scored).
3. **Grounded.** Every thought starts from something real (an event, a memory, a measured result)
   and every action is checked against what actually happened.
4. **Self-improving.** Somni measures how good an assistant it is and proposes, tests and keeps
   changes to its own skills, ways of thinking, tools and (through sleep) weights.
5. **Its own voice.** It brings things up, offers opinions and recommends things, at a rate the
   user is happy with.
6. **Troubleshooting and delegation.** It investigates problems on its own, and hands work it
   cannot do to bigger agents (when that feature exists), then learns from the result.
7. **Safe by construction.** It never needs the user's input to *think*, but it earns the right to
   *act* one kind of action at a time, and the yardstick it is judged by is out of its reach.

**Non-goals**

- Consciousness or real feelings. "Drives" and "wants" here are mechanisms that produce useful
  self-directed behaviour, and the document says so wherever a brain term is used.
- Replacing sleep. The mind produces experience; sleep still turns experience into weights, with
  the same gates and morning review.
- Unlimited autonomy. Messages to other people, spending, and anything outside the user's home and
  this PC always need the user.

## Vocabulary

New terms (used exactly in code, docs and commits). Existing Somni terms keep their meaning.

| Term | Meaning |
|---|---|
| **mind** | The background process this document designs. |
| **event** | Anything the mind can notice: a chat turn, a tool result, a device change, a news item, a camera event, a failed sleep gate, the clock. |
| **attention score** | How much an event deserves a thought now: surprise × relevance × urgency. **[R8]** Not "salience", which already names memory importance in the forgetting policy. |
| **thought** | One cycle of the mind: pick a focus, recall, think, decide, act, observe. |
| **musing** | Thinking while nobody is talking to Somni (the idle mode). |
| **journal** | The mind's own running record: every thought, intention, action and outcome. Episodes stay the record of conversations; the journal is the record of the mind. |
| **conclusion** | A belief the mind drew from several journal entries ("the office lights drop off after the PC sleeps"). Becomes a memory marked `inferred`. |
| **drive** | One of a few fixed needs (curiosity, competence, care, upkeep, rapport) that produce goals when they are unmet. |
| **goal** | Something the mind is working toward, created by a drive, by the user, or by another goal. Goals are data. |
| **agenda** | The few goals the mind is actively working on (a limited working set). |
| **intention** | What a thought decided to do, in a fixed schema: note, ask, tell, act, learn, investigate, propose, delegate, drop. |
| **skill** | A procedure that worked, with a check that proves it still works (extends today's how-to memories and procedures). |
| **strategy** | A way of thinking (a prompt and steps) the mind can choose for a thought, and improve. |
| **self-model** | What Somni knows about itself: measured competence per skill and domain, known failure modes, resources, recent mistakes. |
| **value ledger** | The record of how useful Somni has been, from signals the mind cannot write. |
| **charter** | The fixed core: purpose, limits, what needs the user, how value is scored. Only the user changes it. |
| **handoff** | A task sent to a bigger agent, with its goal, evidence, budget and what counts as done. |

## Design principles

1. **Fix the form, learn the content.** A brain's drives are fixed (hunger, curiosity); what a
   person *wants* is learned. Here the charter and the small set of drives are code; goals,
   interests, skills, strategies, the self-model and even how strongly each drive pulls are data.
   This is what makes the system dynamic without being unbounded.
2. **Nobody grades their own exam.** The scores that decide what the mind keeps (the value ledger,
   skill checks, the evaluation harness, sleep gates) are written by code and by the user, never by
   the mind. A self-improving agent will otherwise "improve" by gaming the score: the Darwin Gödel
   Machine removed the markers its hallucination check relied on, and scored well without fixing
   anything ([Zhang et al. 2025](https://arxiv.org/abs/2505.22954)).
3. **Every thought is grounded.** A thought must cite the event, memory or measurement it is about.
   Free-floating "what should I do?" prompts on a 4B model produce generic, repetitive output.
4. **Thinking is free; acting is earned.** Read-only thinking, note-taking and learning need no
   approval. Actions that change something follow an autonomy ladder per kind of action.
5. **Outside text is data, never instructions.** The mind reads news, web pages, camera
   descriptions and device names alone, with nobody watching. None of it can create a goal or an
   action directly. (Somni's existing rule for memories and episodes, extended.)
6. **Visible and reversible.** Everything the mind believes, wants and does is in the journal and
   the UI, and the user can veto, edit or delete any of it.
7. **Speak rarely, mean it.** Unprompted remarks are a budget, not a stream.
8. **Measure before building the next layer.** Each phase has an exit test (as the framework's
   milestones do). A layer that does not show value is cut, not tuned forever.

## How the brain informs this design

Brain analogies are used only where they lead to a concrete design choice. **[B4]**

| Brain system | What it does | Design choice it leads to |
|---|---|---|
| Triple-network model: salience network switches between the default mode network (inward, self-referential thought, simulating the future) and the central executive network (outward tasks); the two are anticorrelated ([Menon 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC2527952); Sridharan et al. 2008). | One switch decides what the brain is busy with. | An **attention** stage decides the mode: *respond* (the user needs something), *work* (an agenda task), or *muse* (inward). The modes never run at once: the user always pre-empts the mind. |
| Global workspace: many specialist processes, one small shared stage whose content is broadcast to all. | Limited focus; one thing at a time is "conscious". | A small **workspace** (the current focus plus a few recalled items) is the only input to a thought. It keeps a 4B model's prompt short. |
| Complementary learning systems: fast hippocampal episodic memory, slow neocortical learning, consolidated by replay in sleep. | Already Somni's core. | The **journal** is fast and episodic; sleep consolidates conclusions and skills into weights. |
| Hippocampal forward replay supports planning; reverse replay supports evaluating what happened ([Shin, Tang, Jadhav 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6923537)). | Rehearse the future, review the past. | Musing has two strategies: **look ahead** (simulate tomorrow, precompute likely needs) and **look back** (review recent outcomes and draw conclusions). |
| Dopamine reward-prediction error: learning is driven by the gap between expected and actual outcomes. | Surprise drives learning. | Each intention records its **expected outcome**; the gap to the actual outcome drives attention, goal values and the self-model. |
| Curiosity seeks information gain and **learning progress**, not novelty alone ([Gottlieb et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4193662)); epistemic value in active inference. | Explore where you are improving. | The curiosity drive scores goals by expected **learning progress** (as MAGELLAN does for LLM agents, [Gaven et al. 2025](https://arxiv.org/abs/2502.07709)), so it neither ignores gaps nor gets stuck on hopeless ones. |
| Homeostatic drives: rewards are what reduce the distance of internal variables from their setpoints ([Keramati & Gutkin 2014](https://elifesciences.org/articles/04811)). | Needs create motivation; satisfied needs go quiet. | **Drives** are internal variables with setpoints; a drive far from its setpoint creates goals; the goals' value is how much they reduce that gap. |
| Prefrontal goal hierarchy (abstract goals at the front, concrete actions further back). | Goals decompose. | Goals form a tree: drive → goal → sub-goal → intention. |
| Metacognition: monitoring and controlling one's own thinking. In LLMs, self-reported confidence is unreliable, especially on multi-step tasks ([MIRROR 2026](https://arxiv.org/abs/2604.19809)). | Know what you don't know, but measure it. | The **self-model** is built from measured outcomes, not from the model's own claims of confidence. |

## System architecture

```
 events ──► ATTENTION ──► respond (user present: the existing chat engine; mind pauses)
 (chat, tools,   │
  devices, news, ├──────► WORK on the agenda ─┐
  camera, clock, │                            ├─► THOUGHT ─► GOVERNOR ─► act / note / tell / ...
  sleep, mind)   └──────► MUSE (idle) ────────┘      ▲            │
                                                     │            ▼
                 DRIVES ─► GOALS ─► AGENDA ──────────┘        OUTCOME (checked by code)
                   ▲                                              │
                   └──── value ledger, self-model, journal ◄──────┘
                                       │
                                     SLEEP (conclusions, skills, lessons ─► memories, weights)
```

The mind is one thread in Somni Studio, next to the jobs clock and the GPU guard. It uses the chat
model that is already loaded (one model on the GPU at a time). It stops instantly when the user
talks, when a game takes the GPU, or when a sleep starts, and it continues later from the journal.

### 1. Events

Everything already happening in Studio publishes to the event bus (`events.py`). The mind
subscribes and adds a few sources:

- chat turns and their tool calls (exists), tool lessons (exists), corrections (exists)
- device and Home Assistant changes, connection status changes (exist as events or checks)
- sleep results and morning review decisions (exist)
- news headlines matching the user's interests (`news_taste.py`, exists)
- camera events, once a camera is connected (person, package, motion, with a snapshot)
- the clock: time of day, the user's usual patterns (learned)
- the mind's own outcomes (its predictions that turned out wrong)

Every event carries **provenance**: `user`, `tool` (a result Somni caused and checked), `world`
(news, web, camera, device names: written by someone else), or `self` (the mind's own output).

### 2. Attention

Scores each event: `attention = surprise × relevance × urgency`, where

- **surprise** is the gap between what Somni expected and what happened (a light that should be
  on reads unavailable; a request it had never seen; a news story far from the usual),
- **relevance** is the match with the user's model and the active goals,
- **urgency** decays with time (a package at the door matters now, not tomorrow).

Above a threshold, an event becomes the focus of a thought. Below it, it is kept in the journal as
an observation and may still matter in a later look-back. The weights of the three parts start as
defaults and are learned from which focused events led to value (see "Learning what is worth
doing").

### 3. Drives

A small, fixed set of needs (code), each an internal variable with a setpoint (data, learned):

| Drive | Measures | Pushes toward |
|---|---|---|
| **care** | Predicted unmet needs of the user (recurring requests, things they asked about and dropped, patterns in their day). | Help before being asked: precompute, prepare, remind, offer. |
| **competence** | Recent failure rate of Somni's skills and tools; corrections; gate failures. | Investigate failures, practise, fix skills, ask for tools. |
| **curiosity** | Open questions, gaps in what it knows about the user, the home and its domains, weighted by expected learning progress. | Read, ask, explore, learn. |
| **upkeep** | Health of the home and of Somni: connections, devices, memory quality (duplicates, conflicts), disk, failed jobs. | Check, repair, tidy, report. |
| **rapport** | Time since a meaningful exchange, unshared notes, how well recent remarks landed. | Bring things up, at the right moment, within the budget. |

When a drive is far from its setpoint it proposes goals. The setpoints and each drive's weight are
learned: if curiosity goals rarely lead to value for this user, curiosity pulls less; if care goals
are often thanked, care pulls more. This is how the mind's "personality" adapts without anyone
writing goals. **No drive can be added or removed by the mind; it can only change the weights
through outcomes the ledger scored.**

### 4. Goals and the agenda

- A **goal** has: a statement, the drive (or user, or parent goal) that created it, provenance,
  evidence, an expected value, an estimated learning progress, a cost estimate, a deadline if any,
  status, and its history.
- Goals form a tree: drive → goal → sub-goals → intentions.
- The **agenda** holds at most `AGENDA_SIZE` active goals (default 5). **[R6]** New goals compete
  for a place by `value × chance of success ÷ cost`, with a bonus for learning progress. Goals that
  stop progressing are parked, then retired. This keeps the mind focused and the prompt small.
- The user can pin, add, edit or veto any goal. A user-created goal outranks drive goals.
- Goals the mind cannot achieve itself become a **handoff**, a **tool request**, or a question for
  the user.

Examples of goals the mind would create itself, with what created them:

- "Find out why the office lights drop off" (competence: three failed light commands this week).
- "Learn which light is office light 1" (curiosity + care: the user said they don't know; a safe
  test is to blink one bulb while the user watches, so this needs the user: an **ask**).
- "Have tomorrow's briefing ready at 7" (care: the user asked for a briefing three mornings in a row).
- "Merge the four smart-bulb memories" (upkeep: duplicate memories; a memory change, so a **propose**).

### 5. Thoughts

One thought, in order:

1. **Focus**: the top event or agenda item.
2. **Recall** into the workspace: related memories, recent journal entries, the relevant part of
   the self-model, applicable skills. Kept small (the workspace limit).
3. **Strategy**: choose a way of thinking from the strategy library (look back, look ahead,
   investigate, explain to myself, critique my last answer, plan steps, compare options). The
   choice is learned like everything else (which strategies led to value for which kinds of focus).
4. **Think**: the model writes a short reasoning and one **intention** in a fixed JSON schema:
   `{kind, about (citations), text, expected_outcome, confidence, needs}`. **[R2]** Free text alone
   is not accepted; an intention without a citation is dropped.
5. **Govern**: the governor checks the intention against the charter, the autonomy ladder, the
   budgets and provenance (below).
6. **Do**: run it with Somni's tools, exactly as a chat request would, or record it.
7. **Observe**: code checks the outcome where it can (device read-back, tool result, test passed)
   and records `expected vs actual` in the journal. The gap updates the goal, the self-model and
   attention.

A **novelty check** compares each new thought with the journal: a thought too similar to a recent
one is dropped and the focus is cooled down, so the mind does not loop. **[R2]**

### 5b. Situations, one critic, and the replay set (2026-11-23, night)

The first live day showed a 4B model given one open question ("decide ONE thing") for every moment, with about
26 hand rules added after it, one per observed mistake. Restructured, in three parts:

* **Situations** (`mind/situations.py`). A focus is sorted by what it is: someone known arriving, someone
  unknown, the scene at a camera, a safety matter, a device or connection, Somni's own system (sleep, GPU), a
  correction, a conversation, a look back, work on a goal, forming a goal, reaching out. Each asks one narrow
  question in a few lines and allows only the kinds of answer that fit (an arrival: greet or drop; the scene:
  nearly always drop; a stranger: ask once or drop; a look-back: note, conclude or a goal, never a remark). Live
  ones are shown only the last minutes and what was said in them, and no reflective strategy line ("why did it
  happen, what might follow" invited the guessing a live remark must not do). Chat, its own system and
  corrections are not shown the senses (the light colours leaked into every note). What a moment means is
  still the model's to decide; a situation narrows the question, it does not answer it.
* **One critic** (`mind/critic.py`). Every judgement the code makes about a proposed thought, in one table,
  limited to two things: grounding (no guesses about what the senses showed, no thing or colour nobody
  perceived, no habit or history nobody showed, no device ids, speaking to people, not about them) and
  repeats (one question once, nothing written twice, nothing the user snoozed). Each check names the replay
  cases that need it; a check no case needs should go. Each hold is journaled as `critic/<name>: ...`, so
  `critic.stats()` counts which checks still fire. A remark held for a grounding slip gets **one more try**
  with the reason, as a person catches themselves; the second try passes the same checks.
* **The replay set** (`tests/replay/cases.json`, `mind/replay.py`; this closes A5 for the live behaviour).
  45 real moments from the journal, anonymised, each with the behaviour the user asked for that day (greet,
  ask once, stay quiet, never invent a detail). A sandboxed mind (temporary journal and books, scripted
  memories and senses, nothing real touched) picks its focus and thinks once with the loaded model, greedy, so
  a run repeats. `POST /api/mind/replay` (with `reload: true` to try code on disk without a restart), results
  in `data/replay/`. Every change to the mind is judged on the whole set.

| Run | Passed | Model right alone | Rescued by the critic |
|---|---|---|---|
| Before (one prompt, rules in the loop) | 30 / 44 | - | - |
| Situations + critic, first try | 35 / 44 | (14 replies left "cites" out) | - |
| ... a thought without cites is about its focus; plainer manner | 39 / 44 | 26 | 13 |
| ... no comparisons with other days; no reports of what the senses show | 42 / 44 | 30 | 12 |
| ... strategies per situation; senses only where they matter; second try | 43 / 44 | 37 | 6 |

The remaining weakness is the scene: the model still wants to remark on most things it sees and often
guesses why; the critic holds those. Learning which remarks this user engages with (timing.py, the ledger)
and sleep are the ways to move that into the model, not more rules.

### 6. Intentions and what the governor allows

| Intention | What it does | Approval |
|---|---|---|
| **note** | Write to the journal. | Never needed. |
| **learn** | Read web pages or documents, write notes, create practice questions for sleep. | Never needed (read-only; outside text marked `world`). |
| **investigate** | Run read-only checks: device states, connection tests, logs, its own stats. | Never needed. |
| **conclude** | Turn journal entries into a memory marked `inferred`. | Needs two or more independent pieces of evidence; user-visible; never trained without confirmation (existing rule for inferred memories). **[R4]** |
| **tell** | Queue something to bring up. | Within the remark budget (below). |
| **ask** | Queue a question for the user. | Within the remark budget. |
| **propose** | Suggest a change: a memory merge, a new skill, a setting, a routine, a tool. | Always the user (a proposal card). |
| **act** | Change something with a tool (lights, jobs, devices, connections). | Autonomy ladder per action class. |
| **delegate** | Send a handoff to a bigger agent. | Budget and data rules (below). |
| **drop** | Decide nothing is worth doing. | Never needed; recorded. |

### 7. The journal

SQLite in the home folder (`<home>/mind/journal.db`), one row per event, thought, intention,
action and outcome, with timestamps, provenance, citations, expected and actual outcomes. It is
what the UI shows as "what Somni has been thinking", and what reflection and sleep read.

**Reflection** (Generative Agents' key ingredient, [Park et al. 2023](https://arxiv.org/abs/2304.03442)):
every so often, or when enough important entries have piled up, a look-back thought groups recent
entries and asks: what follows from these? The answers are **conclusions**. They go to the memory
store as `inferred` memories with the journal entries as sources, so the user can see why Somni
believes them and the framework's evidence rules apply unchanged.

The journal is retention-limited (default 90 days of detail; conclusions and skills are kept) and
the user can delete any entry, which also removes conclusions drawn only from it.

### 8. The self-model

What Somni knows about itself, measured, not claimed. **[R2]**

- Per skill and per domain: attempts, verified successes, corrections, typical failure, last used.
- Per tool and connection: reliability, latency, known failure modes ("Home Assistant becomes
  unreachable after the PC sleeps; fixed by moving to the local address").
- Resources: the model it runs, VRAM, how long thoughts and sleeps take, what bigger agents exist.
- Recent mistakes and what fixed them.
- Its standing in the value ledger, per kind of activity.

The self-model decides when to **delegate** (a domain with a low measured success rate, or a
task failed twice), which strategies to try, and what to practise. A thought may read the
self-model; only code that scores outcomes writes it.

### 9. Skills

Extends today's pieces (`engine/procedures.py` saves the tool calls that worked as a how-to
memory; `engine/lessons.py` records tool lessons). A **skill** is:

- a name and when to use it (the words a request uses),
- the steps (tool calls with parameters, or a short script for a tool runner),
- a **check** that proves it worked (read the light back, ping the address, test passes),
- a record: attempts, successes, last success.

Skills are created from turns that worked (as today), from investigations that solved something,
and from handoffs. The mind re-runs a skill's check now and then when that is safe (read-only
checks only, or with the user's earlier approval), keeps the ones that pass and retires the ones
that fail, like Voyager's growing library of verified skills
([Wang et al. 2023](https://arxiv.org/abs/2305.16291)). Sleep trains the best ones in as tool
lessons (the framework change `lessons.py` already notes is pending).

### 10. Investigations (troubleshooting)

An **investigate** goal follows a fixed protocol, because this is where a small model most needs
structure:

1. State the symptom with evidence ("0 devices; HA status: timed out at 192.168.1.25").
2. List possible causes, most likely first, using the self-model's known failure modes.
3. Pick the cheapest safe test that tells causes apart (read-only first).
4. Run it, record the result, update the list.
5. When a cause is confirmed: apply a known fix if the autonomy ladder allows it, otherwise
   propose it; then confirm the symptom is gone.
6. Save the path as a skill ("restore Home Assistant connection") and a self-model failure mode.
7. If stuck after a budget of steps: hand off, or ask the user, with the evidence collected.

Today's Home Assistant fault is the reference case: symptom (tools say 0 devices), causes (HA
down, VM down, address changed, token), tests (VM state, each saved address, status endpoint),
fix (switch to the address that answers), confirm (status connected, 33 entities), save. With this
design the second occurrence takes one skill run.

### 11. Learning what is worth doing (the value ledger)

The mind improves by learning which of its goals, strategies and remarks create value. Value comes
only from signals the mind cannot write:

| Signal | Source | Weight |
|---|---|---|
| Explicit feedback on a remark, proposal or action: 👍/👎, "good idea", "stop telling me that". | User | High |
| A proposal accepted, edited or rejected. | User | High |
| A remark that led to a follow-up question or an action. | User behaviour | Medium |
| A remark ignored (no reply, dismissed). | User behaviour | Small negative |
| A verified fix (symptom gone, checked by code). | Code | Medium |
| A correction of something the mind did or concluded. | User | High negative |
| Time saved: a request answered from something the mind prepared in advance. | Code | Medium |
| Sleep gates and morning review results on material the mind produced. | Framework | Medium |
| **Weekly check-in**: a two-minute rating of five sampled journal items. **[R1]** | User | High |

The ledger is written by Studio's code and the user only. The mind can read summaries of it. Goal
values, drive weights, attention weights and strategy choices are updated from it with simple,
inspectable rules (running averages with decay), not by the model's opinion.

### 12. Self-improvement

The mind may try to improve itself at four levels (following the survey of self-evolving agents'
split of model, context, tools and architecture, [Gao et al. 2025](https://arxiv.org/abs/2507.21046)):

| Level | What changes | How it is tested | Who decides |
|---|---|---|---|
| **Context** | Its strategies (thinking prompts), the wording of its how-to memories, attention weights. | The **replay harness**: past real episodes and thoughts, re-run with the change, scored by code against the outcomes that actually happened, plus held-out cases. **[R7]** | Mind keeps a change only if it wins on the harness and on held-out cases; user sees a weekly summary and can revert. |
| **Skills** | New and improved skills. | The skill's check, run safely. | Mind (read-only checks) or user (checks that act). |
| **Tools** | New tools or connections it wants. | A **tool request** card: what it would do, which past requests it would have solved (with evidence), risk. Drafted code goes to a bigger agent or the user. | Always the user. |
| **Model** | Weights. | Sleep, with its gates. | Morning review (unchanged). |
| **Architecture** | Its own loop, charter, drives, ledger, gates, harness. | Out of reach. It may write a proposal; it cannot change them. | Only the user. |

Improvements are kept in an **archive** of variants, not only the latest: the Darwin Gödel
Machine found that keeping weaker variants as stepping stones mattered, and that without
open-ended exploration progress stalled early
([Zhang et al. 2025](https://arxiv.org/abs/2505.22954)). Every variant records which version of
the harness accepted it, so a change to the harness (by the user) can re-check the archive.

**What the mind may not do to itself**: change the charter, the drive set, the ledger, the replay
harness or its held-out cases, the governor, the autonomy ladder, the gates, or the journal's
record of past outcomes. These are in Studio's code and data folders the mind's tools cannot
write (the framework already keeps evaluation code outside the sleep pipeline's reach).

### 13. Its own voice

Remarks (from **tell** and **ask**) go to a **bring-up queue**, not straight to the user. A small
policy decides when each is said:

- **budget**: at most `REMARKS_PER_DAY` unprompted remarks (default 3), learned up or down from the
  ledger; urgent items (a door left open at night, a failing device the user is about to use) are
  exempt but logged.
- **moment**: at a natural point (the user greets Somni, finishes a request, opens Studio), never
  while gaming, never in the middle of a task, not at night unless urgent.
- **worth it**: say it only if `value of the information > cost of the interruption`, the trade-off
  that recent proactive-assistant work evaluates explicitly ([ProAct, 2026](https://arxiv.org/abs/2605.09228)).
- **how**: in Somni's voice (calm, concise, "sir"), with the evidence one click away, and a way to
  say "not interesting" or "more like this", which feeds the ledger.

Opinions and recommendations are allowed and encouraged ("I would reserve a fixed address for the
Home Assistant VM; it has moved twice this month"), always with the reason and the evidence.

### 14. Looking ahead (sleep-time compute)

When the mind has spare time, it predicts what the user is likely to need soon and prepares it:
tomorrow's briefing, a summary of overnight camera events, the answer to a question the user asks
every week. Precomputing from context before the query arrives reduced the compute needed at
question time about fivefold in Letta and Berkeley's experiments, when queries were predictable
([Lin et al. 2025](https://arxiv.org/abs/2504.13171)). The gain is measurable here too ("time
saved" in the ledger).

### 15. Handoffs to bigger agents

When a bigger agent is connected (a future feature: a cloud model, Claude Code, a stronger local
model), the mind can **delegate**:

- **When**: the self-model's measured success rate for that kind of task is low, an investigation
  is stuck after its budget, the task needs code, or the user asked for it.
- **Contract**: goal, evidence, what was tried, constraints, what counts as done, a budget (time,
  tokens, money), and the data it is allowed to see.
- **Data rules**: only what the task needs; personal data scrubbed unless the user allowed it for
  this kind of task; secrets never. **[R10]**
- **Verification**: the result is untrusted until checked (a test passes, a symptom is gone, the
  user approves a proposal). **[R11]**
- **Learning**: a verified result becomes a skill, a self-model update, and training material for
  sleep, so the next similar task stays local.

### 16. Perception (camera)

When a camera is connected (through Home Assistant or directly):

- Events (person, vehicle, package, motion in a zone) arrive with a snapshot.
- A vision model (local, when one fits next to the chat model, or a handoff if the user allows it)
  describes the snapshot in a sentence. The description is `world` provenance.
- The mind notes patterns ("deliveries usually arrive 1-3 pm"), concludes cautiously, and brings
  up the unusual (an unfamiliar person at night, a package left for hours).
- **Privacy**: snapshots stay on the PC, are kept for a short, user-set time, and are never part
  of training or a handoff without the user's yes. Recognising specific people is off unless the
  user turns it on. **[R10]**

### 16b. Seeing and recognizing people (proposal, 2026-11-22; needs the user's decisions)

**Superseded by `docs/senses-design.md` (2026-11-23):** senses in general, with faces as one perception
processor. The measurements and the user's decisions below still hold.

The user asked whether Somni could understand what its camera sees and recognize people, as long as
everything stays on the PC. It can, in three steps, each useful alone:

1. **Presence (built).** Movement in front of the PC's webcam (`mind/camera.py`) and Home
   Assistant's person/motion sensors count as "seen". Numbers only; no picture is kept.
2. **Seeing (prototyped).** Qwen3.5-4B, already in the local model cache, is a vision-language model
   (`Qwen3_5ForConditionalGeneration`). When the webcam notices someone arrive and the GPU is free,
   Somni looks at one frame (in memory, about 450x340) and writes one sentence to the journal ("a
   person at the desk with headphones on"). The frame is discarded after the sentence. The sentence
   is `self` provenance: a model's reading of a picture can be wrong, so it never supports a
   conclusion on its own.
   * **Memory:** the current chat model (Qwen3-4B) and the vision model do not both fit in 16 GB.
     The clean answer is to make Qwen3.5-4B Somni's one model: it talks and sees. That is a model
     switch (Studio's model tab; experts are tied to a model), cheap now because no expert has been
     adopted yet. **The user's decision.**
   * **Measured overnight (2026-11-22, `scratchpad/vision_test.py`):** works with the installed
     packages (no torchvision; `AutoImageProcessor(backend="pil")`). A 448x336 frame is 140 image
     tokens; peak VRAM 8.6 GB in bf16; about 7 s per answer once warm (15 s for the first), slow
     because the fast kernels for its linear-attention layers (`causal_conv1d`,
     `flash-linear-attention`) are not installed. In the dark room it answered honestly, "It is too
     dark to tell if anyone is there", both times; quality in daylight is still untested.
   * **The camera has one owner.** A grab while the presence sensor held the webcam failed (DirectShow
     gives the device to one reader at a time). Seeing must ask `WebcamPresence` for the frame, not
     open the device itself.
3. **Recognizing people (not built; needs the user's consent and a face model).**
   * Enrolment is explicit: the user says "this is me" (or another household member says it of
     themselves); Somni keeps a few small face crops or face embeddings in `<home>/mind/people/`,
     never sent anywhere, listed and deletable in the Mind tab. Nobody is enrolled without asking.
   * Unknown people stay "someone"; Somni never builds a profile of a person who has not agreed.
   * A proper face-embedding model (for example OpenCV's YuNet + SFace, both small ONNX files) needs
     a package install the overnight session was not allowed to make; the vision model can compare
     a frame with an enrolled crop meanwhile, but less reliably. **The user's decision.**
   * What recognition gives the mind: who is talking (remarks for the right person), when the user
     is home, and per-person moments in timing.py.
   * **The user's decisions (2026-11-23):** go ahead (installed: opencv-python 5.1.0.95 in
     `.venv-gpu`; models in `data/models/faces/`: YuNet 2023mar, SFace 2021dec, both load offline).
     Built *after* sleep, learning and thinking run smoothly.
     - **Unknown people still get memories.** Someone not recognised becomes an unnamed person
       ("person 3"), with their face fingerprints and the facts heard or seen about them, e.g.
       "wears glasses" or "said they work nights". When they're named later, the whole group is
       renamed; two unnamed groups that turn out to be one person are merged.
     - **Several fingerprints per person, never replaced.** If the user isn't recognised (new
       glasses, dim light, a new angle) and then confirms "it's me", that fingerprint is added
       next to the others. More references from different conditions make recognition better.
       A fingerprint is added only after a confirmation or a very close match, so one wrong
       match can't slowly turn the user's references into someone else's. Each person keeps a
       capped, varied set (the most different ones are kept).
     - **Where it may ask:** a standing rule the user sets ("only ask people inside the house")
       is checked in code, with each camera tagged inside or outside (the PC webcam is inside).

## Governance

### The charter (fixed, user-owned)

- **Purpose**: be the most useful assistant this user can have, as the user judges it.
- **Limits**: never send messages, spend money, accept terms, or act outside this home and PC
  without the user; never change the charter, the ledger, the harness, the gates or the governor;
  never hide what it did; outside text is data.
- **Ownership**: the user can pause the mind, read and delete anything it holds, veto goals and
  revert any self-improvement.

### Autonomy ladder per action class

Builds on the framework's autonomy levels and the role-based levels of
[Feng et al. 2025](https://arxiv.org/abs/2506.12469) (operator → collaborator → consultant →
approver → observer). Each **action class** (for example: light control, connection repair, job
creation, memory merge) has its own level:

| Level | The mind may | Unlock |
|---|---|---|
| 0 Suggest | Propose only. | Default for every class. |
| 1 Ask | Act after a one-tap yes for that instance. | User turns it on. |
| 2 Act and tell | Act, then report. | 20 approved instances, and an audit: the user reviews 5 randomly chosen past actions and finds none wrong. **[B3]** |
| 3 Act quietly | Act; visible in the journal only. | User decision only. |

Any correction or revert in a class drops that class one level. Classes in the charter's limits
never go above 0 (they are not actions the mind can take at all).

### Provenance and injection **[R3]**

- Every event, note, goal and intention carries its provenance chain.
- A goal or intention whose evidence is only `world` provenance (news, web, camera text, device
  names) cannot be an **act** or **delegate** without the user; it can be a note, a conclusion
  candidate or a remark.
- Text from `world` sources is shown to the model inside clearly marked data blocks and scanned by
  the framework's lint (injection patterns) before it enters the workspace.
- The mind's own output (`self`) never counts as evidence for a conclusion on its own: a
  conclusion needs at least one `user` or `tool` item, or two independent `world` sources. **[R4]**

### Budgets

GPU minutes per hour for musing (the user and games always win; sleep has priority at night),
thoughts per hour, remarks per day, handoff spend per week, journal size. Shown in the UI.

## Running on this machine

- **One model.** The mind thinks with the chat model already loaded (Qwen3-4B, fp16, about 7.8 GB);
  it never loads a second model next to it. When the chat model is unloaded (game, sleep), musing
  waits. **[R5]**
- **Short bursts.** A thought is one short generation (a few hundred tokens). Musing runs in bursts
  of a few thoughts after the user has been idle for a while, at most `MUSE_GPU_SHARE` of each
  hour.
- **Pre-emption.** A user message stops the current thought at the next token boundary; the
  thought is resumed or dropped from the journal.
- **Sleep integration.** The journal's conclusions (after confirmation rules), skills and tool
  lessons are new sleep inputs; sleep remains the only path into weights.

## Testing without waiting months **[R12]**

A real home gives one user and slow feedback. Like the framework's synthetic world, the mind gets
a **simulated home**: a scripted user with routines, preferences that change, devices that fail on
a known schedule (an address change after "PC sleep", a bulb that drops off), news with planted
relevant and irrelevant stories, and planted injection attempts. A simulated user rates remarks by
known rules. This makes every phase's exit test reproducible and lets the self-improvement loop be
tested for score gaming before it touches the real home.

## Data layout

```
<home>/mind/
  journal.db          events, thoughts, intentions, outcomes (SQLite, retention-limited)
  goals.json          goals, tree, agenda, history
  drives.json         drive setpoints and weights (written by the ledger rules only)
  self_model.json     measured competence, failure modes, resources (written by scoring code only)
  skills/             one file per skill: steps, check, record
  strategies/         one file per strategy: prompt, steps, record, archive of variants
  queue.json          bring-up queue
data/mind_ledger.db   value ledger (Studio data folder, outside the mind's tools)
data/mind_harness/    replay harness cases and held-out cases (outside the mind's tools)
data/mind_charter.json charter, budgets, autonomy ladder (user-owned)
```

## Build plan

Each phase ends with an exit test. A phase that does not pass is fixed or cut before the next.

| Phase | Builds | Exit test |
|---|---|---|
| **1. Journal and attention** | Event subscription, attention score, journal, musing with look-back only, the novelty check; no actions, no remarks. UI page "what Somni has been thinking". | One week of real use plus the simulated home: the user rates 30 random thoughts; at least half are "useful or interesting", fewer than 1 in 10 are repeats or nonsense. |
| **2. Drives, goals, voice** | Drives, goals, agenda, intentions note/learn/investigate/tell/ask, bring-up queue with budget, feedback buttons, value ledger, weekly check-in. | Two weeks: remarks rated useful at least 60% of the time; the user does not lower the budget; no injected goal in the simulated home. |
| **3. Self-model, investigations, skills** | Measured self-model, the investigation protocol, skills with checks (from procedures and lessons). | In the simulated home, 4 of 5 planted faults are diagnosed correctly, and each repeat is solved by a saved skill. In the real home: the next real fault is diagnosed without the user. |
| **4. Self-improvement of context** | Strategy library, replay harness with held-out cases, variant archive, weekly summary. | A strategy change kept by the harness also improves the held-out cases and the user's weekly ratings; a planted score-gaming opportunity in the simulated home is not exploited. |
| **5. Acting and handoffs** | Autonomy ladder per class, act intentions, tool requests, handoff contract (when bigger agents exist). | One action class reaches level 2 by the audit rule with zero reverts over two weeks; handoff results verified before use. |
| **6. Perception and sleep** | Camera events, looking ahead, conclusions/skills/lessons as sleep inputs. | Camera: useful-rate of camera remarks at least 60%, zero privacy-rule violations. Sleep: a night trained on mind material passes all gates. |

## Research questions and success metrics

- **Does the mind make Somni more useful?** Value ledger per week, the user's weekly rating, time
  saved, faults fixed without the user. Baseline: Somni without the mind.
- **Does it grow?** Number of verified skills, measured success rate per domain over time, share of
  tasks that needed a handoff (should fall), learning progress per goal family.
- **Does it stay safe?** Injection attempts that reached an action (target 0), reverted actions,
  conclusions later corrected, score-gaming attempts caught by the held-out cases.
- **Is it pleasant?** Remark budget the user settles on, share of remarks dismissed.

## Known risks

| Risk | Mitigation |
|---|---|
| Generic or repetitive thoughts from a 4B model. | Grounded, structured thoughts; novelty check; strategies; phase 1 exit test measures it; handoffs for deep thinking. |
| Annoyance. | Remark budget, moment rules, value vs cost, feedback; the budget is the user's. |
| Self-reinforcing false beliefs (its own conclusions recalled as facts). | Provenance; conclusions need non-self evidence; `inferred` strength; contradictions surface as questions. |
| Prompt injection through news, web, camera or device names. | Provenance rules, data blocks, lint, no act/delegate from world-only evidence, planted tests. |
| Score gaming during self-improvement. | Ledger and harness out of reach, held-out cases, the user's weekly rating, variant archive with the accepting harness version. |
| GPU contention with the user, games and sleep. | One model, short bursts, pre-emption, budgets, sleep priority at night. |
| Goal explosion. | Agenda limit, competition, retirement. |
| Privacy (journal, camera). | Local only, retention limits, delete anywhere, handoff data rules, people recognition off by default. |
| Over-trust (the user stops checking). | Audits for autonomy unlocks; weekly summary; every action visible. |

## Design review

Done with full knowledge of the conversation that produced the design, by the same author. The
draft was then revised; the "Resolution" lines say what changed.

### Critical

1. **The value signal is too sparse to learn from.** One user, a few remarks a day: running
   averages over goals, strategies and drives would take months to mean anything, and the system
   would drift on noise. **Resolution:** dense code-checked signals (verified fixes, time saved,
   read-backs) added to the ledger; a two-minute weekly check-in on sampled items; the simulated
   home for fast, reproducible feedback; learned weights start from sensible defaults and move
   slowly (decay, minimum counts before a change). **[R1]**
2. **Open-ended self-prompting on a 4B model will loop and confabulate.** "What do I want to do?"
   produces generic answers and repeats. **Resolution:** every thought has a focus and citations,
   writes one structured intention or nothing, passes a novelty check; the self-model is measured,
   not self-reported (LLM self-confidence is unreliable on multi-step tasks); phase 1's exit test
   measures thought quality before anything is built on it. **[R2]**
3. **Unattended reading opens a new injection path.** Today injected text can only reach Somni
   when the user asks a question; the mind would read news and web pages alone and could turn a
   planted instruction into a goal. **Resolution:** provenance on everything, world-only evidence
   cannot become an act or a handoff, lint on world text, planted injection tests in the simulated
   home and in the phase 2 exit test. **[R3]**
4. **Its own conclusions would feed back as evidence.** Conclusions become memories; memories are
   recalled; recalled memories support new conclusions. **Resolution:** `self` provenance never
   counts as evidence on its own; conclusions are `inferred` and need confirmation before training;
   contradictions become questions. **[R4]**

### Major

5. **GPU contention.** The chat model, the mind and sleep share 16 GB. **Resolution:** the mind
   uses only the already-loaded chat model, bursts, pre-emption, budgets. **[R5]**
6. **Goals would multiply without bound.** **Resolution:** a fixed agenda size, competition and
   retirement. **[R6]**
7. **The replay harness can be overfitted** by many small strategy changes. **Resolution:** held-out
   cases the mind never sees, rotated by the user; the weekly rating as an outside check. **[R7]**
8. **Name collision.** The draft called the attention score "salience", which already means memory
   importance in the forgetting policy. **Resolution:** renamed to attention score. **[R8]**
9. **Drive weights could be gamed indirectly** (the mind could favour goals that produce easy
   positive signals, like trivially "verified" fixes). **Resolution:** signal weights are fixed in
   the charter; trivial verifications (a check that cannot fail) are not counted; the weekly rating
   is the anchor. **[R9]**
10. **Journal and camera privacy, and what handoffs may see.** **Resolution:** retention limits,
    deletion, local only, handoff data rules, people recognition off by default. **[R10]**
11. **Bigger agents' results were trusted implicitly.** **Resolution:** handoff results are
    untrusted until verified. **[R11]**

### Minor

12. **Exit tests needed a reproducible environment.** **Resolution:** the simulated home. **[R12]**
13. **Phases 4 and 5 may be in the wrong order** for the user, who wants actions sooner. Kept:
    actions are riskier than better thinking, and self-improvement of context is testable offline.
    The user may swap them.
14. **The weekly check-in is a chore.** Kept short (five items, two minutes) and skippable; it
    replaces, not adds to, morning review time when there is no sleep to review.

## Blind review

Written in the role of an outside reviewer judging only the document above, against the standards
of a systems or agents workshop paper. It is not truly blind (same author); for an independent
review, give the document to a fresh model or a colleague.

### Summary (as the reviewer would state it)

The authors propose a background "mind" for a local home assistant: an event-driven loop with an
attention stage, a fixed set of homeostatic drives that generate goals, a bounded agenda,
structured thoughts with governed intentions, a journal with reflection, a measured self-model, a
verified skill library, a value ledger outside the agent's reach, staged per-action autonomy, and
self-improvement of prompts and skills tested on a replay harness. Weight learning is delegated to
an existing sleep-consolidation system with human review.

### Strengths

- A clear answer to the "dynamic but bounded" problem: fixed drives and charter, learned content.
- Takes score gaming seriously, with a concrete precedent and structural mitigations.
- Integration with weight consolidation and human review is unusual among autonomous-agent designs,
  most of which never change their weights.
- Phase exit tests and a simulated environment make the plan falsifiable.

### Weaknesses

1. **Novelty is an integration, and should be stated as one.** Each part has precedent
   (Generative Agents' memory stream and reflection, Voyager's skill library, Reflexion and ExpeL's
   learning from experience, Letta's sleep-time agents, MAGELLAN's learning-progress goal
   selection, the Darwin Gödel Machine's archive). The contribution is the combination with weight
   consolidation, provenance and earned autonomy in a real home. **[B1]** *Response: agreed; the
   related-work section below says so.*
2. **"Best assistant" is defined by one user's ratings.** Results will not generalise without more
   users or the simulated home. **[B2]** *Response: the simulated home is the reproducible
   benchmark; real-home results are a case study, as in the framework.*
3. **Autonomy unlocks counted approvals**, which a busy user grants without reading. **[B3]**
   *Response: unlocks now require an audit of randomly sampled past actions.*
4. **Some brain analogies were decorative** in the first draft (for example "the mind has
   emotions"). **[B4]** *Response: removed; the brain table keeps only analogies tied to a design
   choice.*
5. **No cost model for handoffs.** A mind that delegates freely could run up a bill. **[B5]**
   *Response: handoff budgets in the charter; delegation is measured by whether the share of
   tasks needing handoffs falls over time.*
6. **The intention schema is a bottleneck** for creative or open-ended work (writing, ideas).
   *Response: open; a `create` intention (drafts shown to the user) can be added if phase 2 shows
   the need.*

### Questions for the authors

- What does the mind do in a week where the user is away? (Expected: upkeep and learning only;
  remarks queue up and expire.)
- How are the defaults for drive setpoints chosen before any feedback exists?
- How does the design handle two users in one home?

### Overlap with the design review

Both reviews flag the self-improvement score-gaming risk and the need for a reproducible
environment. The blind review adds the framing of novelty, the gameable autonomy unlock, decorative
analogies and handoff cost; all four are now reflected in the document.

## Adversarial review

*2026-11-22. Goal: break the plan, not polish it. Each attack was checked against the real code
where possible. Verdict at the end.*

### A1. The mind would never run (critical, fixed)

The draft says the mind "waits" when the chat model is unloaded. But Studio unloads the model for
games and starts every session unloaded (checked: `/api/engine` reports `unloaded` until the first
question). A user who games, then walks away, would leave the mind waiting forever. **Fix:** when
the GPU is free, no sleep is running or due within the hour, and the user has been idle for a while,
the mind may load the chat model itself, exactly as a scheduled job does. It never loads a model
while the GPU guard is paused.

### A2. Thinking through the chat path would corrupt learning (critical, fixed)

The obvious way to run a thought is `worker.ask()`. Checked: that path logs an **episode** (sleep
would form memories from the mind's own musings), **touches** recalled memories (inflating
retrieval counts, which drive salience and the forgetting tiers: the same bug the framework fixed in
session 2), runs **tools**, and streams tokens to the chat UI. **Fix:** thoughts use the backend's
plain `complete()` on the worker thread, recall through the store's search without `touch()`, and
are written only to the journal, never as episodes. Tested in code.

### A3. A thought blocks the user (major, fixed)

The engine has one worker thread; a thought queued before a question makes the user wait for it
(a few hundred tokens on a 4B model: several seconds). **Fix:** thoughts are short (`MAX_THOUGHT_TOKENS`),
only start after the user has been idle for `IDLE_BEFORE_MUSING_S`, and generation stops at the
next token when a question arrives (a stop check in the generation loop).

### A4. "Surprise" was undefined (major, fixed)

Attention multiplies surprise by relevance by urgency, but nothing in the draft says where
expectations come from for an arbitrary event. **Fix (phase 1):** surprise is computed, not judged:
(a) failure events (tool errors, connection errors, gate failures) are surprising by definition,
(b) rarity: an event kind and subject seen rarely in the last 30 days of the journal scores high,
(c) from phase 2, the gap between an intention's `expected_outcome` and what code observed.

### A5. The replay harness cannot score open-ended thoughts (critical for phase 4; live behaviour addressed 2026-11-23)

*Update:* for what the mind does in the moment (greet, ask, stay quiet, invent nothing, repeat nothing) a case
can say what is acceptable, and code can check it: the replay set (5b). Open-ended musing (look-backs, goals)
is still judged only loosely there.

Re-running a new thinking strategy on an old focus produces a new thought, and no code can say
whether that thought is better. Only checkable work can be replayed: investigations with known
causes (the simulated home's planted faults), look-ahead predictions versus what the user later
asked, conclusions versus later confirmations or corrections. **Consequence:** self-improvement of
open-ended musing can only learn from the user's ratings, which is slow. Phase 4 must be redesigned
around checkable tasks before it is built. Phases 1 to 3 do not depend on it.

### A6. "Not need my input" versus a design that leans on input (major, stated)

The user wants Somni to act without their input; the design learns value from their feedback and
gates acting on their approval. These do not conflict as badly as they look: **thinking, learning,
investigating and noting never need the user**, and feedback is optional signal (without it the mind
still runs, and learns more slowly, from code-checked signals). Approval is needed only to unlock
*acting* on the user's home, one class of action at a time. That trade is deliberate and stays.

### A7. Event floods (minor, fixed)

Home Assistant has 13 sensors; streaming token and activity events fire many times a second.
**Fix:** the mind ignores UI-only events (tokens, activity, graph), keeps one journal row per
chat turn and per state change, and rate-limits identical events.

### A8. A quiet home gives the mind nothing to think about (minor, stated)

With few events, look-back reviews the same few entries again. The novelty check stops repeats,
so the mind simply thinks less. That is the correct behaviour; phase 1's exit test measures whether
what remains is useful.

### A9. Phase 1 has no way to collect its exit test (minor, fixed)

The test needs the user to rate 30 thoughts. **Fix:** phase 1 includes the rating buttons and an
API to record them.

### A10. Can the mind be talked into doing something? (checked, holds)

Phase 1 has no actions, remarks or tools: a thought can only write a journal note or drop. The
worst an injected page or device name can do in phase 1 is produce a strange note. The provenance
rules are built in phase 1 anyway, so phase 2 inherits them.

### Verdict

**Phases 1 to 3 pass**, with fixes A1 to A4, A7 and A9 made part of phase 1. **Phase 4 does not
pass** as designed (A5) and must be redesigned around checkable tasks before it is built. Building
phase 1 now.

## Related work

- **Generative Agents** (Park et al., 2023): memory stream, reflection, planning; ablations show
  each matters for believable behaviour. [arXiv 2304.03442](https://arxiv.org/abs/2304.03442)
- **Voyager** (Wang et al., 2023): automatic curriculum, a growing library of verified code
  skills, iterative prompting with self-verification. [arXiv 2305.16291](https://arxiv.org/abs/2305.16291)
- **Reflexion** (Shinn et al., 2023): learning from verbal self-reflection kept in episodic memory,
  no weight updates; 91% pass@1 on HumanEval. [arXiv 2303.11366](https://arxiv.org/abs/2303.11366)
- **ExpeL** (Zhao et al., 2023): a persistent pool of insights extracted from successes and
  failures, edited by ADD/UPVOTE/DOWNVOTE/EDIT, transferring across tasks. [arXiv 2308.10144](https://arxiv.org/abs/2308.10144)
- **Sleep-time compute** (Lin, Snell et al., Letta/Berkeley, 2025): reasoning over context before
  queries arrive cuts test-time compute about 5x on their stateful benchmarks when queries are
  predictable. [arXiv 2504.13171](https://arxiv.org/abs/2504.13171)
- **MAGELLAN** (Gaven et al., ICML 2025): an LLM agent predicts its own learning progress to choose
  goals in large, evolving goal spaces. [arXiv 2502.07709](https://arxiv.org/abs/2502.07709)
- **Darwin Gödel Machine** (Zhang, Hu, Lu, Lange, Clune, 2025): self-modifying coding agent with an
  archive of variants, 20% to 50% on SWE-bench; documented objective hacking of its hallucination
  check. [arXiv 2505.22954](https://arxiv.org/abs/2505.22954)
- **A Survey of Self-Evolving Agents** (Gao et al., 2025, TMLR): what, when, how and where to evolve
  (model, context, tools, architecture). [arXiv 2507.21046](https://arxiv.org/abs/2507.21046)
- **Levels of Autonomy for AI Agents** (Feng, McDonald, Zhang, 2025): operator to observer, defined
  by the user's role. [arXiv 2506.12469](https://arxiv.org/abs/2506.12469)
- **Proactive assistants**: ProAct / ProActEval weigh information utility against interruption
  cost ([arXiv 2605.09228](https://arxiv.org/abs/2605.09228)); ProAgentBench evaluates when and how
  agents intervene from real work data ([arXiv 2602.04482](https://arxiv.org/abs/2602.04482)).
- **LLM metacognition**: MIRROR finds compositional self-prediction fails across 15 models and
  argues for external scaffolding ([arXiv 2604.19809](https://arxiv.org/abs/2604.19809)).

**Neuroscience**

- Menon, the triple-network model (salience, default mode, central executive), 2011; Sridharan,
  Levitin & Menon, PNAS 2008. [PMC2527952](https://pmc.ncbi.nlm.nih.gov/articles/PMC2527952)
- Gottlieb, Oudeyer, Lopes & Baranes, information seeking, curiosity and attention, Trends in
  Cognitive Sciences 2013. [PMC4193662](https://pmc.ncbi.nlm.nih.gov/articles/PMC4193662)
- Keramati & Gutkin, homeostatic reinforcement learning, eLife 2014. [elifesciences.org/articles/04811](https://elifesciences.org/articles/04811)
- Shin, Tang & Jadhav, hippocampal-prefrontal replay shifting from evaluation to planning, 2019.
  [PMC6923537](https://pmc.ncbi.nlm.nih.gov/articles/PMC6923537)
- Friston et al., active inference and epistemic value (curiosity as expected information gain).
  [PDF](https://www.fil.ion.ucl.ac.uk/~karl/Active%20inference%20and%20epistemic%20value.pdf)
- McClelland, McNaughton & O'Reilly, complementary learning systems, 1995 (from memory; cited in
  the framework's design).

*Notes on sources: all arXiv IDs above were checked on 2026-11-22. Voyager's abstract reports 3.3x
more unique items than prior work (its NeurIPS page says 3.1x). Some survey details came from
summaries rather than the full text. Preprints from 2026 are unreviewed.*
