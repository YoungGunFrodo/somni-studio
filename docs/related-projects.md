# Related projects: what to borrow (research, 2026-11-23)

Read: jarvis-aio (HACS "JARVIS AI Assistant": README, SETTINGS.md, JARVIS_CONSTITUTION.md), InterGenJLU/jarvis
(README, VOICE_TRAINING_GUIDE.md), Home Generative Agent (README, architecture, sentinel, camera docs),
ZenOS-AI (forum release post), Dennis et al. arXiv 2605.24657 (nightly LoRA consolidation), Behrouz et al.
arXiv 2606.03979 + Google Research blog (the sleep framework). Parts of each were read only as a model
summary; treat numbers as the authors' claims.

## Worth copying, ranked

| # | Idea | From | For Somni | Where |
|---|---|---|---|---|
| 1 | Pick the few tools a request needs (vector or keyword match), not all of them; tool details behind a "help" mode | InterGenJLU (top 4 of 11), HGA, ZenOS (a tool description 2900 -> 330 chars) | Faster answers: fewer prompt tokens per turn | Studio engine |
| 2 | Instant spoken acknowledgement from pre-made clips while the model thinks; rules-first fast path | InterGenJLU (10 ack phrases, routing under 10 ms, 2-4 s to first word) | The first sound comes at once | Studio speech/engine |
| 3 | Anti-spam: per-topic cooldowns, a 24 h floor for standing conditions, a burst of remarks collapsed into one, a 24 h snooze | HGA Sentinel | The mind's queue already has topic checks and a daily cap; add snooze and standing-condition floors | Studio mind |
| 4 | Rules detect, the LLM only words or suppresses; the LLM never changes a finding | HGA Sentinel, jarvis-aio triage (rules first, LLM for ambiguous events) | Safety-relevant percepts (door open at night, water leak) checked by code, the mind decides how to say it; fewer GPU thoughts on routine events | Studio senses/mind |
| 5 | A priority ladder: life safety > security > property > household > convenience > personality | jarvis-aio constitution | An attention weight per sense kind and topic | Studio mind |
| 6 | Learn patterns from device state changes and commands, propose an automation after N occurrences | jarvis-aio patterns.db (`pattern_min_occurrences`, `pattern_confidence`) | Predictions today come from requests only; percepts now give device changes too | Studio mind |
| 7 | Memories belong to the person speaking; unknown speakers share one "household" identity; who is speaking stays known for ~60 s | HGA, InterGenJLU | Once faces (and later voices) tell who is talking | Studio + people store |
| 8 | Locks, doors, garage and alarms never act without a fresh confirmation (a PIN in HGA) | HGA, jarvis-aio ("security never auto-acts") | A charter class capped at "ask every time" | Studio governance |
| 9 | Fine-tune speech recognition on the user's own voice | InterGenJLU (198 phrases, ~90 s training, 94% live) | A sleep task: Whisper learns the user's corrected utterances | Studio sleep (new) |
| 10 | Memory formation: several independent extraction passes, unioned; training questions in many styles (direct, how-to, scenario, negation, task) | Dennis et al. | Fewer missed facts; more varied practice | prototype in Studio sleep_entry first |
| 11 | Dreams that mix unrelated knowledge, kept only if training on them measurably helps | Google sleep (removing dreaming: SQuAD 48.9 -> 35.7) | Somni's dreaming gave no gain at 200 passages (its questions copy the memory's wording) | prototype in Studio first |
| 12 | Episodic memories ("Sam came by on Tuesday") gained most from consolidation (+46.7 pts) | Dennis et al. | Formation now drops "how things are right now" (correct), but events worth remembering should stay | Studio memory checks |

## Not copying

* (Moved to Built, #8: the user chose jarvis-aio's faster approval, three yeses in a row.)
* ArcFace (InsightFace, 512 numbers): a little more accurate than SFace, but the common InsightFace model
  packs are for non-commercial research only; SFace stays.
* Cloud reasoning for urgent events (jarvis-aio `rich_reasoning`): Somni stays local.

## Built (2026-11-23, all in Studio; tests in brackets)

1. Tool lookup by tags + learned use + `find_tools` (`tools/lookup.py`; test_relevant_tools). A small catalog
   (40 or fewer) is still offered whole when nothing is recognised.
2. A spoken acknowledgement only when an answer starts with a tool call, never for a hello
   (`speech/service.py`, `voice.acknowledge`; test_speech_ack).
3. Snooze a remark: its topic waits a day; standing conditions once a day (test_mind_full, test_senses).
4. Rules notice (a device changing 4+ times in 10 minutes, smoke, water, a door at night); the mind can look
   closer (`camera_look`, `home_states`) (test_senses, test_faces).
5. The priority ladder weighs percepts (`senses.PRIORITY`).
6. Predictions from what the senses report, not only from requests (`drives.repeated_percepts`).
7. Per-person memory: who is talking (their words, the conversation, the camera) is told to the model and
   written per conversation; at sleep their facts become memories about them (`mind/speakers.py`,
   `sleep_entry.per_person`; test_speakers).
8. Faster approval: three yeses in a row to the same kind of action (`governance.UNLOCK_APPROVALS = 3`).
10. A second extraction pass for real conversations, aimed at events, other people, plans
    (`sleep_entry.second_look`); training questions in more styles (`styled_pairs`).
11. Mixed dreams: one question per memory that needs another memory too (`mixed_dreams`). Not built: keeping
    only dreams that measurably help (a trained copy per dream is too costly on one GPU).
12. A diary of notable percepts per day becomes an episode for memory formation, memories from it only
    "inferred" (`sense_digest`; test_sleep_extras).
