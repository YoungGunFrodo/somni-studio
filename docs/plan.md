# Plan: from here to the end goal

*Written 2026-11-23, after the project review (`docs/review-2026-11-23.md`). Kept up to date as phases finish.*

## The end goal

Two goals, one system:

1. **Prove the Somni framework.** Show, on a real home and a real PC, that an assistant can keep learning into
   its own weights from experience, night after night, without forgetting what it knew, with a human approving
   each step. This is a research claim; it needs numbers.
2. **An autonomous assistant that learns and thinks like a person.** It observes the world around it through its
   senses, thinks about itself, the user, its goals and plans, starts conversations, remembers people, helps with
   what the user is working on, runs the house, and gains functionality and autonomy over time as it earns them.

Goal 1 is the engine; goal 2 is what it drives. Every phase below moves both.

## How we will know (the measures)

| Measure | For | Today |
|---|---|---|
| Nights adopted / nights slept, with gates passing | framework | 0 adopted; first night passing every gate 2026-11-24 (sleep 5), awaiting review |
| New memories recalled from weights, on phrasings the teacher never wrote | framework | measured in the lab (80-100%), not in this home |
| Old memories and general skills kept (retention, drift, coding, reading gates) | framework | gates exist |
| Mind replay score: on a fixed set of real moments, does it do the right thing (greet, ask once, stay quiet, no invented details, no repeats) | mind | 43/44 (from 30/44), 2026-11-23 |
| Remarks the user engages with vs pushes back on or ignores | mind | logged, too few |
| People and home facts it knows correctly (checked against the user) | knowledge | a handful |
| Actions per class done on its own after earned approval, and reverts | autonomy | none yet |
| Tasks it helped finish for the user's work | usefulness | none yet |

## Principles (decided with the user)

* **Code builds senses and limits; the mind decides.** Perception (faces, objects, colours), safety (charter,
  consent, nothing leaves the PC, locks and payments never) and plumbing are code. What something means, what is
  worth saying, when to ask: the mind, learned and judged by measurement, not by piling up rules.
* **Measure before and after every change**, on a whole set of cases, not one example.
* **Framework changes are proven inside Studio first**, then proposed for the framework.
* **Nothing about the user's data changes by hand** without asking; nothing personal goes into the repository.
* **Local first.** Models, memories, pictures and fingerprints stay on the PC.

## Phases

Each phase has an exit test. A phase is done when its test passes, not when its code exists.

### Phase 0. A sound base (now)

* Commit the work so far (done with this plan).
* **The replay set:** 40-60 real moments from the journal (arrivals, strangers, misreads and corrections, device
  changes, quiet hours, a question answered, a request repeated), each with the right behaviour, agreed with the
  user once. A runner plays them through the mind offline and scores each one.
* **Restructure the mind:** one small prompt per situation (arrival, stranger, scene change, device problem,
  answer to its question, look-back, reach-out), each allowed only the kinds that fit. All judgement filters move
  into one critic (`mind/critic.py`) with a table of what each does and the replay cases that justify it.
* Exit: the replay runner works and scores today's behaviour; the restructured mind scores at least as well.
* **Status 2026-11-23 night: exit met.** 45 cases; the old mind 30/44, the restructured one 43/44 (37 right
  without the critic's help). Details in `docs/mind-design.md` 5b and `docs/experiments.md`. Still to do: the
  user agrees the expected behaviour of each case (they were drafted from the user's feedback that day), and
  cases for reaching out and goal work with real tool results.

### Phase 1. Prove the learning loop (framework)

* Sleep every night the PC is free, until nights are adopted. Each Studio sleep improvement (lookup-only how-tos,
  give-away filter, second look, styled questions, mixed dreams, senses diary, per-person memory) is switched on
  one at a time and kept only if the gates and an independent probe set say it helps.
* An experiment log in `docs/experiments.md`: what changed, nights, gate results, kept or reverted.
* Exit: 5 nights adopted in a row; independent recall of new memories at least 80%; no gate regression; the
  results written up against SEAL and Google's sleep framework on the same footing.

### Phase 2. A mind that lives in the present

* The mind behaves well on the replay set: greets people it knows, asks about strangers once, says nothing it did
  not perceive, does not repeat itself, stays quiet when it should. It learns from responses (reply, push back,
  ignore) which remarks are worth making for this user.
* Experiment: a larger model for thinking while the user is away (chat stays on the fast model).
* Exit: replay score 90%+ on every category; engaged remarks rising over two weeks of normal use.

### Phase 3. Knows its people and its home

* People: faces (done), voices next, named only from the user's words; per-person memories end to end through
  sleep (built, untested); what each person likes and does.
* Home: rooms, devices and their patterns learned over days (routines need several days), predictions checked
  against what happens, schedule and automation offers that the user accepts.
* Senses: pose, sounds (doorbell, alarms), more cameras, phones at home; sense nodes in the 3D view.
* Exit: on a checked list of facts about the household, 90% right; at least three routines offered and accepted.

### Phase 4. Helps with the user's work

* Knows what the user is working on (with consent: active project, open files, what they asked earlier), follows
  up on unfinished things, researches, and hands larger tasks to a bigger agent with the evidence gathered
  (handoffs exist in the design).
* Learns the user's coding habits in sleep (the framework's coding-skill task, with the Python checker).
* Exit: the user can name tasks it helped finish; handoffs come back done more often than not.

### Phase 5. Runs the house

* Autonomy per kind of action, earned (three yeses in a row, reverts drop it), audited on samples; security and
  safety classes always ask; routines it runs on its own with a report.
* Home Assistant made solid (the watchdog exists; a wired bridge or another host if it keeps breaking).
* Exit: a week where the house runs as the user wants with no reverts in the classes it acts on.

### Phase 6. Grows itself

* It proposes new skills and tools from what it could not do; learns them as checked skills; asks for new senses
  or integrations when they would help; moves everything learned onto better base models (brain transfer).
* Exit: functionality added because the mind noticed the need, accepted by the user, working a month later.

## Decisions waiting for the user

* The model for thinking while away (Phase 2 experiment) and whether Somni's main model should change to one that
  can also see (Qwen3.5-4B) before any expert is adopted.
* What "what I am working on" may include (Phase 4): which apps, files or windows Somni may look at.
* Home Assistant's future: keep the VM (with a cable if possible), move to WSL, or let Somni own WiZ and Cast
  devices directly.
* Pushing to GitHub (private) once the Phase 1 results are verified, as agreed for the framework.

## Next three sessions

1. Replay set: pull candidate moments from the journal; agree the right behaviour with the user; write the runner.
2. Restructure the mind (situations + critic) behind the replay score; delete rules the score shows are unneeded.
3. Nightly sleeps with the experiment log; first adopted night.
