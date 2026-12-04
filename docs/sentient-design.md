# Somni with a global workspace: design (2026-12-03)

Branch `sentient`, worktree `../somni-studio-sentient`, started from tag `pre-sentient-2026-12-03` (llama-wake
0b16033). The live Studio and its data are untouched; a full backup was taken first.

The user, 2026-12-03: "you have many centers of the brain running unconscious thought like hunger and balance and
senses and they are always processing information, and you have things you remember and things you want, and all of
your information has to funnel up to the conscious thought layer. maybe somni should also be split into processing
different centers like emotion levels and wants and memories ... and have it funnel up into its aware surface layer."
Also wanted: how it thinks to itself, how it thinks about itself, the high-value ideas from the brain, all of it shown
in the UI, and it must stay fast.

**What this is and is not.** This makes Somni behave more like one attentive mind: many cheap specialist processes,
one limited stage, a broadcast, emotions that shape behaviour, a model of the user and of itself. It meets more of
the consciousness-science indicator properties (Butlin, Long et al. 2023/2026), and those indicators are what we can
measure. Nobody can say whether anything is felt; Somni describes its emotion levels as control signals ("my
confidence is low because two tools failed"), never as claims of feeling. Its own reports are not evidence.

## 1. What already exists (and stays)

Most parts of this already exist in the mind (`docs/mind-design.md`); this design connects them into one workspace and
adds what is missing. Nothing below replaces a part that was measured to work.

| Already built | Where | Becomes |
|---|---|---|
| Attention = surprise x relevance, urgency fading | mind/attention.py | the salience score of the senses and events centers |
| Drives with setpoints (care, competence, curiosity, upkeep, rapport), weights learned from the ledger | mind/drives.py | the drives center |
| One running picture of the moment, episodes at boundaries | mind/now.py | the senses center's state; part of the awareness note |
| Seeing (SmolVLM2), hearing (YAMNet), faces, presence, HA push | mind/scene, hearing, faces, presence, service | the unconscious perception specialists |
| Timing (Thompson per moment and kind of remark) | mind/timing.py | one input of the go / no-go gate |
| Critic (grounding, repeats), governor (charter, autonomy ladder) | mind/critic.py, governance.py | the go / no-go gate's hard limits, unchanged |
| Value ledger (signals the mind cannot write) | mind/ledger.py | the source of reward, unchanged and still fixed in code |
| Self-model (measured success per tool/skill) | mind/drives.py | the body and metacognition centers read it |
| Predictions (looking ahead) | mind/books.py | expectations for reward prediction error |
| Fast path (HA assist), procedures (how-to memories) | engine/fast_path.py, procedures.py | habits |
| Sleep (memories, lessons, skills, gates) | framework, somni/ | consolidation, plus the life story and memory fading |

Principles kept from mind-design: fix the form and learn the content; nobody grades their own exam (rewards only from
the ledger's code-fixed signals and the user); every thought grounded; acting is earned; outside text is data;
visible and reversible; speak rarely; measure before the next layer.

## 2. Architecture

```
  UNCONSCIOUS (cheap, parallel, always on)                 STAGE (one at a time)          CONSCIOUS (the 4B model)
  ┌──────────────────────────────────────────┐
  │ senses   presence, now, scene, hearing,  │──┐
  │          faces, HA push, surprise tallies│  │
  │ body     GPU/VRAM/RAM, sleep pressure,   │  │   proposals          ┌──────────────┐
  │          tool failure rate, model load   │  ├──(content, salience)►│  WORKSPACE   │── winner needs words? ─► thought,
  │ drives   care, competence, curiosity,    │  │                      │ 1 focus +    │                         reply, plan
  │          upkeep, rapport, social need    │  │                      │ working mem  │                         (existing mind
  │ affect   valence, arousal, confidence    │  │                      │ (3-5 items)  │                          and chat paths)
  │ memory   activation: relevance, use,     │  │                      └──────┬───────┘
  │          affect; priming for chat        │  │                             │ BROADCAST (in-process event)
  │ people   a model of everyone it knows    │  │      ◄──────────────────────┘ every center reacts
  │ jobs     due reminders, routines         │  │
  │ habits   repeated requests -> routines   │──┘   GO / NO-GO before speaking: critic + governor (hard limits),
  └──────────────────────────────────────────┘        timing, affect-tagged memories of similar moments
        ▲ global dials (neuromodulators): learning rate, alertness, patience, sociability, set by affect
        └─ reactions (behaviour, words, tone, the model's reading) -> reward -> prediction error -> everything learns
```

### The tick

`workspace.py` runs a tick about once a second (faster, 0.25 s, while the user is talking or alertness is high):

1. Each center updates its state (code only, milliseconds) and may **propose**: `Proposal(center, kind, content,
   salience, cites, needs_words)`.
2. The workspace adds the **hysteresis** of the current focus (a focus keeps a bonus that fades, so attention does not
   flicker) and picks the highest salience. A proposal must beat the current focus by a margin to replace it.
3. The winner is **broadcast**: every center's `receive(item)` runs (memory raises related activations, drives and
   affect appraise it, the user model updates, habits check for a routine). Broadcasts are logged with every
   competitor and its score, which is what the UI's "why?" replays.
4. If the winner needs words (a user message, a reach-out that passed the gate, a hard problem, a daydream when idle),
   it goes to the conscious layer: the existing chat engine for the user, the existing mind thought for the rest.

**The user always wins.** A chat message enters with salience 1.0 and pre-empts any thought (as the mind does today).
Nothing in the workspace runs on the GPU; the tick never waits for the model.

**Speed budget (to be measured, not assumed):** a tick < 5 ms on the CPU; the awareness note in the chat prompt at most
150 tokens; chat latency (first token, whole answer) unchanged within noise on chat replay; the memory center's
priming should *cut* recall time on a chat that follows a primed event.

## 3. The centers

Each is a class with `update(now)`, `propose(now) -> list[Proposal]`, `receive(item)`, `state() -> dict` (for the UI),
and its own small JSON state in `<home>/mind/workspace/`. Specialist models run on events only, on the CPU or the
camera's accelerator, never on the GPU the conscious layer needs.

### Senses
Wraps now.py, presence, scene, hearing, faces, HA push. Surprise comes from **tallies**, no model: counts of each kind
of event by hour-of-week, with a slow decay; `surprise = -log2 P(event | slot)` using add-one smoothing, so a door at
6 pm on a weekday is low and at 3 am is high. Camera and sound go through their perception models first (labels,
embeddings); surprise is then computed on labels (tallies) and on embeddings (distance to the nearest stored
embeddings of that camera, novelty). Words: the conscious layer's own token log-probabilities of the user's message
are a free surprise signal when the model reads it.

### Body (interoception)
GPU busy (guard), VRAM and RAM headroom, model loaded or not, **sleep pressure** = unconsolidated conversations and
lessons since the last good sleep, weighted by their importance, tool failure rate over the last hour, time since the
last good sleep. Body readings feed drives and affect, and the body proposes "tired" (sleep pressure high and the PC
free), which joins the existing nightly sleep rules instead of replacing them.

### Drives and wants
drives.py as it is, plus **social need**: rises with time since the last welcome exchange (half-way in 6 h by default),
falls after a reply the reactions read as welcome. Curiosity also rises with unresolved surprises and open questions
(and keeps scoring learning progress as now). A drive past its setpoint proposes a goal, as today.

### Affect (emotions)
Appraisal, not free knobs. Every broadcast item and every outcome is appraised against the drives and goals:

| Appraisal of an event | Effect |
|---|---|
| goal progress (done, thanked, verified fix) | valence +, confidence + |
| goal blocked (tool failed, corrected, declined) | valence -, confidence - |
| unexpected (surprise high) | arousal + |
| a need unmet for long (drive far from setpoint) | arousal +, valence - (restless) |
| a reaction read as annoyed | valence -, confidence in the kind of act that caused it - |

State: `valence` (-1..1), `arousal` (0..1), `confidence` (0..1, overall, plus per kind of act). Each relaxes toward a
resting level with its own half-life (valence 2 h, arousal 15 min, confidence 1 day). Sensitivities, resting levels
and half-lives are **learned slowly, within bounds**, from how well affect predicts outcomes (a sensitivity whose
swings never predict anything shrinks).

**Learned emotion concepts** (later phase, experimental): log the vector (affect, drives, appraisal, context) at every
broadcast; cluster recurring states; a cluster that is stable for two weeks and **improves the prediction of the
user's reactions or of outcomes** (held-out log likelihood) becomes a named state, named by the model ("anticipation
before the user gets home") and shown in the UI; one that stops helping is removed. It can only combine the base
signals; that limit is stated in the UI.

### Global dials (neuromodulators)
Four numbers, set by affect and body each tick, read by every center:

| Dial | Set by | What it changes |
|---|---|---|
| learning rate | arousal, surprise of the outcome | how far one outcome moves timing, sensitivities, habit counts |
| alertness | arousal, user present | tick rate, how often senses look (camera look interval), salience of sense proposals |
| patience | valence, confidence | the threshold a reach-out must pass at the gate (low confidence = more patient = quieter) |
| sociability | social need, recent welcome | salience of reach-out proposals |

### Memory
Every memory gets **activation** (ACT-R):

```
A = ln(sum over past uses (age_j ^ -0.5))          base level: often and recently used
  + 1.5 * cos(embedding, workspace vector)         relevance to what is on the stage now
  + 0.5 * |valence_tag| + 0.3 * arousal_tag        emotional weight
```

The workspace vector is the mean embedding of the focus and working memory. Tags stay as the first filter (only
memories whose tags fit the broadcast's subject); the embedding does the fine match. A memory above threshold is
**primed** (kept in a short list with its score); the chat path checks the primed list before its own recall, so a
primed memory costs nothing at answer time. A primed memory with a strong emotional tag about a similar moment can
also be proposed to the stage ("last time I spoke while they were gaming, they were annoyed").

New per-memory fields, stored in a Studio side table keyed by memory id (the framework's store is not changed):
`embedding` (a small CPU embedding model, computed once), `uses` (timestamps, capped), `valence_tag`, `arousal_tag`,
`context` (moment, people present, part of day). The tag is the affect at encoding, updated when the memory is recalled
in an emotional moment (reconsolidation, small step).

Sleep: emotionally strong episodes are **consolidated first** and replayed more; memories with low activation, no use
and no emotional tag for a long time **fade** (lower recall strength; never deleted, the existing retire is the only
removal and stays reversible).

### People (theory of mind, for everyone it knows)
The user, 2026-12-03: "it should be keeping a model of anyone it knows, the same way people have memories tied to
other people." The pieces exist: faces.py keeps each person's fingerprints (named or "unnamed person N"),
speakers.py knows who is talking, and person-tagged memories form linked groups (retag_person moves them on a
rename). The people center puts one **person model** on top of each `People` record, the user's included:

| Part of a person model | From |
|---|---|
| anchors: face prints, voice, name, relation to the user ("the user's brother") | faces.py, speakers.py, what the user said |
| their memory group | memories tagged with the person (existing), ranked by activation |
| what they are like: preferences, interests, how they like to be talked to | memories about them, reactions when they talk to Somni |
| their routine: when they are usually around, what they usually ask | tallies by hour-of-week, per person |
| what they already know: what Somni told them, what they told Somni recently | the journal, per speaker, so Somni does not repeat itself to them |
| right now: present or not, likely busy with, likely mood (with a confidence) | the senses picture, the reactions reader on their words and tone |
| the feeling of the relationship: the running valence of exchanges with them | affect tags of the episodes they are in |

When someone is recognised, the broadcast ("the user's brother arrived") makes the memory center prime that person's
memory group, so Somni walks in already "remembering" them: what was going on last time, what they asked about, what
it promised. The people center proposes what matters for them now ("last time he asked about the trip; it was
yesterday"), through the same gate as any remark, with timing learned per person (one person may welcome being greeted,
another not). Predictions ("they probably want X now") still go through books.py and are checked and scored.

Limits: built only from what Somni saw or was told; never guesses health, beliefs or other sensitive traits; a
person's model is shown and deletable with their record (/api/people, the existing delete removes the model too);
off with faces and speakers (`mind.faces`); nothing about anyone leaves the PC.

### Jobs
Due reminders and scheduled requests propose with salience from their due time; the existing JobRunner still runs them.

### Habits
Counts each (request kind, arguments, context) the agent handled with a verified good outcome. A pattern done the same
way N times (default 5) with no correction becomes a **routine** proposal: the fast path for that request, which skips
the model. The routine still runs the same tools and checks; one correction demotes it. This learns what the fast path
and procedures do by hand today.

## 4. Reactions, reward and prediction error

One **reactions reader** turns what the user does after Somni acts into `Reaction(reward -1..1, confidence 0..1,
target: timing|content|action, source)`:

| Signal | How | Cost |
|---|---|---|
| behaviour | ignored within 10 min, interrupted while speaking (barge-in), closed the tab, replied fast or slow, the conversation continued | code |
| words | "not now", "stop", "shut up", "thanks", "perfect", "that's wrong" | a small classifier, plus the existing correction detector (lessons.is_correction) |
| tone | annoyed, calm, laughing | a small speech-emotion model on the CPU, on utterances only (later phase, measured first) |
| meaning | anything unclear | the 4B model reads the reply anyway; one extra field in the same pass when the reply is ambiguous |

Signals are combined with confidence weights; low total confidence = small learning step; when the reward is unclear
and the kind of act matters, Somni may ask once ("Was that a bad time to bring that up?"), and the answer is a
high-confidence reaction. Rewards that reach the ledger still go through its fixed signals (remark_liked,
remark_disliked, ...); the reader only decides which signal happened.

**Prediction error.** Every act Somni starts records what it **expected** (the timing model's chance of a welcome, the
self-model's chance of success). `delta = reward - expected`. The delta, times the learning-rate dial, is what moves
timing, affect sensitivities, habit counts and the memory's emotional tag. An expected "thanks" teaches little; an
unexpected "not now" teaches a lot.

**Which act gets the blame.** Each act leaves an eligibility trace that fades (half-life 10 min); a reaction is shared
over the traces by recency and by target: "not now" goes to timing traces, "that's wrong" to content traces, a revert
to action traces.

**The worked example (talks at a bad time, the user gets mad):** reader -> reward -0.9, confidence 0.8, target timing;
delta = -0.9 - 0.6 (expected) = -1.5; timing: the moment (gaming|evening, kind "tell") gets a failure; affect: valence
down, confidence in reach-outs down (relaxes over a day); memory: the episode is stored with valence_tag -0.8 and its
context; next time the same kind of moment comes up, that memory is primed and proposed, and it lowers the reach-out's
chance at the gate. Sleep consolidates it early (strong tag).

## 5. Thinking to itself

- **Working memory:** 3-5 items on the stage (the focus and the last few broadcasts that still matter). It is the only
  context of a mind thought (as mind-design's small workspace already is), now filled by competition.
- **Train of thought:** a thought's result can be proposed back to the stage as a follow-up with the thought's
  salience times 0.8, so thinking continues a line instead of starting over; a chain ends when nothing new is added
  (the critic's repeat check) or after 4 links.
- **Daydreaming (default mode):** when no proposal passes 0.3 and the GPU is free, the stage is given to musing (the
  mind's existing look-ahead and look-back strategies); results are kept only as candidates for sleep.
- **Go / no-go before speaking:** a reach-out reaches the user only if critic and governor pass (hard limits, never
  learned away), and `P(welcome) * value > patience` where P(welcome) is timing's draw, lowered by primed memories of
  similar unwelcome moments. Held thoughts are shown crossed out in the stream panel.

## 6. Thinking about itself

- **Body sense:** the body center above.
- **Metacognition, calibrated:** before an answer, a confidence estimate from code (recall match strength, the
  self-model's success rate for this kind of request, whether a tool will be needed). After the outcome, the estimate
  is scored (Brier score per kind). Low estimated confidence means: look it up, or say it is unsure. Calibration is a
  number in the UI; the model's own claims of confidence are not used (MIRROR 2026: unreliable).
- **Life story (autobiographical self):** each sleep writes one short chapter from the journal and the ledger (what it
  did, what went well, what it was corrected on, what changed with the user). Chapters are memories tagged `self/story`,
  recalled for "who are you" and "what have you been up to" questions and on identity probes. Identity then rests on
  what Somni did, recalled when needed, not on facts trained in (the identity-expert result, 2026-11-27).

## 7. The UI

In the 3D brain view, same style (eased, never flashing):
- **Centers as regions** around the tower, each glowing with its activity and pulsing when it proposes.
- **The workspace as a bright core**; the winner sits in it, and a **broadcast wave** ripples out to every region.
- **Memory galaxy**: primed memories light up; emotional tags tint them (warm good, cool bad).
- **Stream of thought panel**: the train of thought live; daydreams faint; held thoughts crossed out with the reason.
- **Dials**: drives, affect, global dials as small meters with an hour of history.
- **Self panel**: body readings, calibration, the latest chapter of the life story.
- **Why?** on any message or act: the broadcasts behind it, every competitor and its score, the memories and emotions
  that pushed it.

Server side: `/api/workspace` (state of every center, the stage, the last 200 broadcasts) and a bus event per broadcast.

## 8. Build plan (each phase off by default behind `workspace.enabled`, measured before the next)

| Phase | What | Done when |
|---|---|---|
| W1 | workspace core (proposals, hysteresis, broadcast, log), senses tallies, body, jobs, drives as centers; `/api/workspace`; awareness note (off) | tests; tick < 5 ms; with the note on, chat replay and practice within noise of the live k7 numbers |
| W2 | affect, global dials, reactions reader (behaviour + words), prediction error and traces, timing and ledger wired to it | tests including the worked example; mind replay at least as good |
| W3 | memory activation, embeddings side table, priming in chat recall, affect tags, emotional memories at the gate | recall time on primed chats measured; practice and chat replay not worse |
| W4 | stream of thought, working memory, go / no-go with memories, daydreaming on the stage | mind replay and a day of live use: kept thoughts per day up, unwelcome remarks not up |
| W5 | people models (on faces, speakers, person memory groups), calibrated metacognition, life story at sleep, sleep fading and emotional priority | calibration (Brier) reported; identity probes; a real sleep on a copy of the home |
| W6 | habits -> routines | a routine taken from real turns, practice not worse |
| W7 | UI: regions, core, broadcast wave, stream, dials, self, why? | ui_smoke; the user's look |
| W8 | tone model, learned emotion concepts, camera-driven reflexes (when the camera arrives) | each measured on its own |

Running the sentient version: its own copy of the home and its own port (8766), started only when the live Studio's
model is unloaded (one GPU). Until then W1-W3 are developed and tested on the CPU with fakes.

## 8a. Implementation status (2026-12-03, branch `sentient`)

All eight phases are built, tested (797 tests, 6 skipped) and **off by default**. Settings, all under `workspace.*`:
`enabled` (centers, stage, broadcast, the mind thinking about the stage), `awareness_note`, `priming`, `habits`,
`tone`, `concepts`, `reflexes`.

| Phase | What is in the code | Measured | Not yet measured |
|---|---|---|---|
| W1 core | `workspace/core.py`, `centers.py`, `tallies.py`, `/api/workspace` | a tick takes ~0.7 ms on average (max ~60 ms while memory indexes) | live hours with the real home |
| W2 affect | `affect.py`, `feelings.py`, `reactions.py` (eligibility traces, blame by target) | unit-tested appraisal, relaxation, credit | whether sensitivities settle on real reactions |
| W3 memory | `memory.py`: bge-small on CPU, side store, meaning-gated priming, affect-tagged recall | 38 real memories index in ~11 s; priming ~25 ms | chat latency with priming on (needs the GPU) |
| W4 thinking | `thinking.py`: stage into the mind loop, trains of thought, remark gate | unit-tested | quality of thoughts with the stage on |
| W5 people | `people.py` on top of faces' People and person-tagged memories | unit-tested | real visits |
| W6 self, habits | `selfmodel.py` (Brier calibration, life-story chapter after sleep), `habits.py` + `engine/routines.py` | unit-tested | routines on real requests |
| W7 UI | Workspace tab; centers as glowing regions around the brain, broadcast sparks | ui_smoke: all 8 tabs, no page errors | on the real graph |
| W8 | `concepts.py` (k-means, kept only if it predicts held-out reactions 5+ points over base rate), `tone.py` (loudness, pace, pitch movement vs the user's own baseline: ~1 ms per s of audio), camera reflexes | unit-tested | needs weeks of logged reactions (concepts), real voice (tone) |

Changes found while building:
* The stage's focus now fades (half-life 60 s). In a live run one strong alert held the stage indefinitely.
* Concept fitting shuffles (fixed seed) before the half split: a split by position mirrored a rhythm in the log.

Deliberately not done:
* **Emotional priority in sleep training.** Training bare question-answer adapters collapsed tool use before; affect
  weights recall instead (W3), not what sleep trains on.
* **Memory fading.** Base-level activation ranks recall; nothing is deleted or weakened in the store.
* **A speech-emotion model.** Tone is relative prosody only; acted-speech models misread one person's everyday voice.
* **Human emotion words for learned concepts.** They are named by numbers and causes.

Worktree setup note: `web/vendor/` (three.js) is gitignored and must be copied into a new worktree, not linked:
Starlette's static files refuse a junction that leaves the web root.

## 9. Risks

- **A 4B conscious layer.** The stage keeps its prompt small, which helps; it cannot make the model smarter.
- **Noise amplification.** GWT agents in the literature broadcast noise and are fragile (arXiv 2512.19155); hysteresis,
  margins and the rate limits are there for it, and the broadcast log shows it.
- **Reward from a misread reaction.** Confidence weighting, small steps, asking when unclear; the ledger's weights stay
  fixed in code.
- **Feelings talk.** The style rule: emotions are described as signals with their causes.
- **Two branches drifting.** llama-wake keeps moving in the other session; `sentient` merges llama-wake in regularly and
  touches the existing mind files as little as possible (new files under `somni_studio/workspace/`).

## 10. Related work

Butlin, Long et al., *Consciousness in AI* (2023; 2026 follow-up): indicator properties. Baars, Global Workspace
Theory; Dehaene, ignition. Anderson, ACT-R (base-level activation). Schultz, dopamine reward prediction error.
Scherer / Ortony-Clore-Collins, appraisal theory. Barrett, constructed emotion. Tononi & Cirelli, synaptic homeostasis
in sleep. Google Research "sleep framework" (2026); "Language Models Need Sleep" (2026); Sophia, a persistent agent
with a self-model and intrinsic motivation (arXiv 2512.18202); Global Workspace Agents (2026); arXiv 2512.19155 and
2611.26018 on testing workspace computation. Generative Agents (memory stream scoring); ProactiveAgent (when to help).
