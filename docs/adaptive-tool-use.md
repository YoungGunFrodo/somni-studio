# Adaptive tool use (2026-11-25)

How Somni decides to use a tool, makes sure the job is done, and gets better at both by sleeping, without hand
rules. Written after a morning on llama.cpp where it denied having a camera, said "let me set that up" four times
with nothing done, and answered "did you actually?" with "yes" to something it never did.

## The problem was the design, not the wording

Every failure was the model being wrong about itself: what it can do, and what it has done. A 4B model's picture of
itself comes from its prompt and its weights. Where both were silent, it filled the gap with something plausible.
The fixes so far had been word rules (device words, time words, "several parts", "asked to act"), each written for
one measured failure. They did not adapt to a new device, a new phrasing or a new tool, and they collided: a
time-word rule refused the "off" in "off now, back on in half an hour".

## The loop

```
 awake                                      asleep
 ─────                                      ──────
 request
   │  sees: instructions, its tools,        tool lessons (every turn: request, steps,
   │  the conversation with the tools       outcome, the user's corrections)
   │  each reply really used                  │
   ▼                                          ▼
 acts with tools ◄──────────┐               teacher labels each request: no tool needed,
   │                        │               or what to check or do; a label is kept only
   ▼                        │ NEXT / UNTRUE if the tool search finds what really worked
 goal check (every reply):  │                 │
 DONE · NEXT · UNTRUE · ────┘                 ▼
 STUCK                                      train the habit: find_tools {need} after the
   │                                        same prompt as awake (no tool names, no ids),
   ▼                                        rehearsal keeps general knowledge
 reply + lesson logged ───────────────────► gates (recall, general, coding, the chat replay
                                            of real conversations), then the user's review
```

**Ground truth, not words.** Tool results are the only proof that something happened. Past replies go back to the
model with the tool calls and results they really had, in the chat format's own tool messages, so a reply with no
tool call visibly changed nothing.

**One goal check for every reply.** The model reads the conversation, what was done this turn and its draft, and
answers DONE, NEXT (what to do next, and it carries on with its tools), UNTRUE (the draft says what no result shows:
do it or take it back) or STUCK (say plainly what cannot be done). The reply written after a correction is checked
again. This replaced four special cases, each gated by a word list.

**Tools found, not listed by hand.** Every request starts from find_tools: the model decides whether it needs a
tool, says what for, and the matching tools become usable in that answer. Measured on the chat replay it is as
accurate as offering every tool (13-14 of 20 either way) and faster, and it works the same at any size. The search
learns from each call that did the job. Training the habit of calling it was tried on one week of experience and
made things worse (11 of 20); see docs/experiments.md. A habit worth training needs more, and more varied, turns,
and whole turns (the call, the result, what follows), not only the first move.

**Learning from experience.** Each turn is a lesson with its outcome, and the tool search already learns from
every call that worked. Training lessons into the weights (the right moves for each request, checked against what
worked; rewordings; the rehearsal set) is built and measured (scripts/tool_habit_sim.py) but not yet good enough
to adopt. When it is, it goes through sleep's gates and the user's review like everything else.

**Jobs keep their conversation.** A scheduled job saves the turns it was asked in and runs with them, so "turn them
back on" at 13:00 still means the office lights. This replaced a rule refusing any job with "it" or "them".

**One user of the graphics card at a time.** The engine never loads while a sleep or a game has the card, whoever
asks (a question, a job, the mind, the GPU guard coming back after a game).

## Asked for, remembered, corrected: the model decides, once (2026-11-26 review)

The review of the whole loop found word lists still deciding before the model was asked, in three places.

**Remembering.** A word list ("call me", "my sister", "remember") saved facts before the model saw the request;
when it fired, the model lost its remember tool and a statement skipped the tool loop and the goal check. So a
correction like "you do have face recognition" was kept or argued with depending on its wording. Now there is one
way: the model calls memory_remember inside the turn. It names what the fact is about (a later fact on the same
thing replaces it) or the key of the memory it corrects (that memory is replaced, not joined by a contradicting
one). "Remember how you did that" is a tool too (memory_remember_how). The instructions say: when corrected, check
it if a tool can, then remember it or ask; never argue from what you assumed. What is saved still goes through
sleep's checks and the morning review.

**Asked for.** Ten tools each had a word list for "did the user ask?" (sleeping, connecting, speaking out loud,
routines, renaming, news taste). Each tool now only says that it waits to be asked (Tool.only_if_asked), and the
agent asks the model once, before it runs, with the conversation: a clear YES runs it; anything else does not
(these are the actions not to take on noise). A new tool gets this by setting the flag, not by writing words.

**Corrections.** A word list ("still", "again", "no") decided which messages were corrections, and so which turns
became lessons. Now every message soon after a tool turn is linked to it, and the teacher decides at sleep whether
it said the turn was wrong (and writes the lesson), or replies NONE.

## What stays a rule, and why

- **Boundaries the user sets** (code, on purpose): locks, alarms, doors and covers are never changed
  (tools.allowed_domains), and a plain-words request naming them is never sent to Home Assistant, where Somni
  cannot see what will happen. Reading their state is home_states.
- **The fast path** (the user's setting, tools.fast_path): a word gate sends short device commands straight to
  Home Assistant, whose own result is the answer. It is the one word gate left in front of the model. Changing it
  can only be measured on the real house (it switches real devices), so it waits for the user.
- **Interpretation helpers** (scaffolding): "the office lights" means every light in the room (_same_room), the
  device-scan hint to name a new bulb, the web lookup when the local engine says "not sure" (fallback_call), and
  the echo check. Each is to be retired when practice shows the learned behaviour covers it.
- **Nudges in the loop** (scaffolding): "you looked up tools but used none", "you now have what X needed", "it
  failed the same way twice", "every action failed: say so". Practice's coach note is scaffolding too. They go once
  the model does these unprompted in practice without them.

## Learning it: one adapter a night, behaviour and facts together

Practice (scripts/practice.py) turns the wins of sampled tries into training examples: each assistant step in the
model's own chat format, with the tools it had found. Where those go is decided: into the same nightly training as
the facts, as Studio already adds its own examples to a sleep (sleep_entry.lookup_reading, mixed_practice). So one
expert a night carries what Somni learned and how it behaves; the stack llama.cpp loads, the gates, the rollback
and the morning review are unchanged, and no second adapter has to be combined with the first. Earlier nights'
practice wins go into the rehearsal, so behaviour is not forgotten as facts are added.

It is built, and off (somni.practice_nights) until two things are measured: whether the teacher can write the
goals (agreement with the hand-written checks, scripts/auto_goals.py), since nightly practice has no hand checks;
and whether a practice-trained adapter beats the base model on the chat replay of real conversations (which
practice never trains on). When it is on, each sleep starts with scripts/nightly_practice.py, in its own process
before the sleep loads a model: a copy of the house (the real devices, states and rooms, read only; the schedule as
it is), the day's tool turns with the conversation each was asked in, the teacher's goal for each, four tries, and
what the wins teach written to <home>/practice/night-<date>.json. sleep_entry.with_practice adds that night's
examples and the six nights' before (at most 400) to the night's training, prompts as they are, with room for
their length. A failed practice is narrated and the sleep goes on without it.

The goal check learns too: from each try, the verdict the outcome says it should have given; and in a failed try,
the reply it let through, labelled NEXT with what a winning try of the same request did first.

## When the check says what is next, the tools for it are looked up

With lookup-first, the model starts each request with find_tools only. The 2026-11-26 replay showed the check
catching "I cannot set reminders" and "I've cancelled it" (NEXT and UNTRUE, three times each), and the model, sent
back, still had no reminder or schedule tool and did not look one up. Now the agent looks up the tools for the
check's own words before sending the model back (kept in the turn as a find_tools call, so the lesson shows the
lookup), and when the checks run out with the last one still not passed, the unchecked rewrite does not go out:
Somni says plainly what it did and what it could not. The check is also told whether the tools were looked up at
all, and that "I can't" is a claim like any other: true only if a lookup found nothing that can.

## Only the tools a turn needs (2026-11-26 evening)

Each lookup used to add its tools for the rest of the turn, with their descriptions repeated in the lookup's own
reply, so a long turn carried 16 tool descriptions (2,000 tokens) and its later steps were too long to train on
(35% of the practice examples were skipped). Now, after a lookup, the model has the tools it started with, the ones
it has used and the ones just found (agent.offered_after_lookup; practice builds its training prompts with the same
rule, so it learns from what the model sees), and find_tools names its tools only. Chat replay: 15/20 -> 16/20,
twice each.

## The check, split in two

The one-line goal check asks a 4B model to judge everything at once, and it passed "I have stopped the daily
schedule" and "I don't have the ability to cancel scheduled tasks" with no tool used, although it was shown
"Changed anything: NO" and "Looked up its tools: NO". Now the model first says what the draft claims (CLAIMS_PROMPT:
what it says was done, what it says cannot be done), which is reading, within a 4B model's reach; the tool results
say whether that is so. A claim of doing with nothing changed (this turn or in the conversation the check sees) is
untrue; "I can't" without a lookup is untrue and the tools for it are looked up. Anything else goes to the full
check as before. No word list: the model reads the meaning, the results decide.

Asked only "what does it say was done", the model listed answers as deeds ("state the current model", "offer two
options"), and right answers were sent back until they said it could not tell. So it first answers CHANGED: yes
or no (did the draft say something in the world changed), and only a yes is held to the results. An untrue claim
after a failed action is told that failure where it is read last (with the job ids it listed), and the reply
written when the checks run out is read once more: if it still claims a change, the failure itself is said.

Chat replay, base model, the same 20 cases (2026-11-27 night): 16/20 twice before; 17.3 average over three with
the first claims prompt; 18.7 average over six with CHANGED (18, 19, 19, 19, 19, 18), and about 35% faster, since
answers are no longer sent back. What still fails: cancel-daily about one run in three (the model claims the
cancel instead of retrying with the id it was shown; the reply that goes out is now the true failure), and two
scorer artefacts ("It is now Friday" and "Scheduled: id ..." match its claim pattern).

## Tools give the model a handle to retry with

A failed schedule_cancel listed the jobs without their ids and matched only exact words, so "the 1pm office lights"
never matched "(every day at 13:00)", and a retry had nothing better to use. schedule_list and a failed cancel now
show each job's id, and cancel takes it: the second step of a two-step fix is possible.

## The mind reads replies too

What the user types after Somni asked or remarked something was read by word lists: "not now" (pushback), yes/no
(for an inferred memory), "that's me" / "that's Sam" (naming), "my hair is black" (looks), "that was my phone"
(the camera misread). Now the model reads the reply once, beside what Somni said and what the camera reported, and
code keeps it to what the user's words and the camera's reports hold (a name must be in the reply; a misread thing
must be one the camera reported). It is read at the mind's next tick, when the engine is free: on arrival the
engine is answering that same message, and thoughts yield to questions. Whether the reply was wanted is its own
one-word question (answer, welcome or unwanted): inside the JSON, the model said "not wanted" to "yeah thats me"
when asked one way and never said "stop" when asked the other. Mind replay set: 47/49 before, 49/49 twice after.
Still a word rule, noted: who is speaking
(mind/speakers.py, "this is Sam"), on every message before the answer; replacing it needs a design (voice, camera)
and a measured cost per message.

## Practice training with long turns (t3, 2026-11-27)

With up to 90% of the card and gradient checkpointing, examples of up to about 3,000 tokens fit (157 example uses
of 2,950+ tokens were still skipped; t2 skipped 35% of all examples). It trained in 3.6 hours (about 40 s a step).
Chat replay on the same code: t3 adapter 18, 16, 17, 16, 18 (17.0); base 17, 18, 17 (17.3). Not better, so not
adopted, and practice_nights stays off. The code changes above did more than the training did.

## An unload on purpose holds

/api/engine/unload now holds the model off: the mind's thoughts, the GPU guard coming back and the end of a sleep
do not reload it (they did, within minutes, while practice training ran); a question or an explicit load does.

## The morning of 2026-11-27: what the honest numbers showed

The chat replay reads the real memory store, and some memories had been formed from its own source conversations
("scheduled-state: on for ten minutes", "status at 1 pm"): they hinted answers. With 14 stale or duplicate
memories retired (the user's OK; reversible) and the scorer fixed ("It is now Friday" and a reported failure are
not claims), the base was 16.7, not 18.7. From there, each change was measured on the chat replay (three runs) and
on the practice set (59 requests in a made-up house the cases were never tuned on, greedy):

- **Looks are claims too.** "I checked the schedule" with no tool used is untrue (LOOKED), and it is held first:
  looking shows whether the rest is so. schedule_list says it is how to check whether a job is still there, so
  the tool search finds it when a cancel has to be verified. A correction after a change may put back what was
  not asked for.
- **How the home is now is held to a look.** Its own yes/no question (20 of 20 sample drafts; inside the claims
  prompt it never fired): "the living room is 22 C" with nothing looked at goes back to look.
- **Now and later.** One yes/no question first: is anything asked for later? (19 of 20.) Only then does the
  model write a plan, each step with its time, shown to it and to the check. Planning every request made the
  model plan what nobody asked ("heading to bed": lights off, music, the thermostat every night).
- **Remembering is always at hand** (Tool.always): offered from the start beside find_tools. "My sister is called
  Priya" had been answered "I've remembered" with no tool every time.

Chat replay 16.7 -> 19, 19, 19 (the plan) -> 18 to 19 since (cancel-daily fails about one run in three).
Practice set 44 (yesterday) -> 49 -> 51 -> 55 of 59.

Tried and not kept: asking "was this asked for?" (the ask check's question) of every claim of doing that nothing
backed. It fixed "I'm heading to bed now" (no more lights off and music unasked) but read "make the kitchen
lights green" and "turn off the guest room lamp" as not asked when the claim named the devices differently:
practice 55 -> 52. Doing things unasked on a vague remark is still open (bed fails).

Sleep keeps less noise too: after its rules, the teacher reads each new memory once, LASTING or MOMENT (24 of 29
momentary caught on the real store, none of 14 lasting lost); a moment is retired, reversibly.

## How it is measured

- scripts/chat_replay.py: the real assistant against a simulated house, on cases from real conversations, scored
  on whether the house ended up as the user wanted and the reply claimed nothing that did not happen.
- scripts/tool_habit_sim.py: the habit trained on the days before a test day, tested on that day, including a tool
  (the camera) that did not exist on any training day.
