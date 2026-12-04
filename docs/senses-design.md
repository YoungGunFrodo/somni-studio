# Somni's Senses: Design Document

*Draft 1, 2026-11-23. Replaces the face-specific plan in `mind-design.md` §16b; the user's face
decisions recorded there still hold and are restated in §6.*

**Status (2026-11-23): phase 1 built, phases 2-3 built for the PC webcam** (`mind/senses.py`, `mind/faces.py`,
`mind/camera.py`, `mind/service.py`, the mind's `name` action, `/api/people`; `tests/test_senses.py`,
`tests/test_faces.py`). Faces stay off until the user sets `mind.faces`. Not yet run live: Studio restarts
after the current sleep. Built since the research (§11): general knowledge per sense kind (`KIND_NOTES`), a
name only after 3 matching looks in one visit, and the user's baseline: once it is confirmed who someone is,
up to 8 distinct fingerprints are gathered silently over 3 minutes while they are alone in view, each one
following on from the previous (so someone else sitting down is not taken for them).
Known gap: the name check only asks that the name be in the user's recent words ("that's not Sam"
passes); every naming can be undone in /api/people.

## Why

The user, 2026-11-23: instead of writing code that tells Somni "save fingerprints, then ask people's
names", Somni should be aware of its senses the way a person is aware of sight and touch, read their
streams, and start forming memories about what it perceives by itself. And it will get far more than
one webcam and two office lights.

So the rule for everything below: **code builds the senses, the mind decides what they mean.**

| Hard-wired (code) | Learned or decided (the mind, memories, the user) |
|---|---|
| Turning a raw signal into something a language model can read: motion, brightness, "a face", a fingerprint match, "Office light turned off" | What a reading means: that movement at the desk is usually the user |
| Comparing numbers the model cannot: fingerprints, voices, thresholds | When to ask someone's name, what to remember about them |
| What a device reports about itself: its name, what it is plugged into, the room Home Assistant gives it | Where a device is when nothing reports it ("the webcam is in the office"), what it looks at |
| Safety: nothing leaves the PC, no pictures kept, recognition only with consent, senses never act | Which senses are worth checking when, which happenings are worth bringing up |
| Checking the user's standing rules ("only ask people inside the house") | Making those rules: the user does |

The human comparison is close: the retina and the brain's face area are wired, not learned; the
person decides what to do with "that's a face I don't know".

## 1. What a sense is

A **sense** is any source that tells Somni something about the world without being asked a
question: a camera, a light (its state is a reading), a motion or door sensor, a person's phone at
home, a thermostat, the PC's own keyboard and mouse, later a microphone's sounds, a doorbell, a power
meter, a car. Every sense, whatever it is, is described the same way:

| Field | Meaning | Example |
|---|---|---|
| `id` | stable, from where it comes | `pc.camera.onn-usb-2-0-webcam`, `ha.light.wiz_rgbw_tunable_1a2b3c` |
| `kind` | what sort of signal | camera, light, motion, presence, door, climate, media, power, input, sound |
| `name` | the name its source gives it | "onn USB 2.0 webcam", "Office light" |
| `source` | what reports it | this PC, Home Assistant |
| `reported` | facts its source states | "plugged into this PC", "room: Office" |
| `state` | the latest reading, in words | "on, pink, 76%", "movement 30 s ago", "too dark to see" |
| `since` | when the reading last changed | |
| `attend` | closer looks the mind may ask for, each with its cost | camera: `faces` (CPU, ~15 ms), `look` (vision model, ~7 s of GPU) |
| `privacy` | the most it may keep | `numbers` (presence), `words` (a description), `identity` (who) |

What is **not** a field: where a sense is when its source does not say, what it is for, whose it is.
Those are learned (§4). When the basic one, *where*, is unknown, the sense says so ("where: not known
yet"), and a gap like that is something the mind may ask about.

## 2. Where senses come from (providers)

A **provider** finds senses and reads them. Adding a new kind of device means at most one new
provider or one new kind; the mind does not change.

* **This PC**: cameras plugged in (the one named in settings today; later every DirectShow video
  device), keyboard and mouse activity, the GPU taken by a game. Later: microphones (sound events),
  the screen locked or not.
* **Home Assistant**: every entity whose domain is a sense: `light`, `switch`, `binary_sensor`
  (motion, door, window, occupancy, by device class), `person`, `device_tracker`, `climate`,
  `media_player`, `camera`, `lock`, `cover`, `sensor` (temperature, humidity, power; only with a unit
  and a device class). Diagnostic entities ("Office light Effect speed", "unavailable" helpers) are
  not senses. HA's area is a *reported* room. A new bulb or sensor added to HA becomes a sense on the
  next poll with no code.
* **Later**: phones (Bluetooth or HA companion app), Google Cast state, the doorbell (an HA camera
  with events), the car, anything with an HA integration first.

A home can have hundreds of entities. The mind never sees them all at once (§5).

## 3. Readings, changes and perception

* A provider is read on a schedule (HA every 60 s now; HA's websocket `state_changed` stream later
  for instant changes). Only **changes** become journal happenings ("percepts"): "Office light turned
  off", "movement seen by the camera 'onn USB 2.0 webcam'", "Front door opened". A reading that did
  not change is not news.
* **Somni's own doing is marked.** A light that turns off within a minute of Somni's own command to it
  is "turned off (after Somni's command)", so the mind does not wonder why.
* **Perception processors** turn a raw stream into percepts, by data type, not by device: image ->
  motion and brightness (built), faces and fingerprints (§6), a one-sentence description (the vision
  model, when it fits); audio -> speech (Whisper, built), later sound events and voices. A new camera
  gets every image processor for free.
* **Reflexes and attention.** Cheap processors may run by themselves on a change (like eyes always
  seeing): motion, brightness, face detection on an arrival. Expensive ones run only when the mind
  asks (`attend`), within the GPU budget: a vision look costs ~7 s of GPU and waits for a free GPU.
* **One owner per device.** A webcam serves one reader at a time (measured), so a camera sense owns its
  device and hands frames to its processors in memory. Frames are never written anywhere.
* **Provenance.** What a device reports is `tool` provenance (it can still be wrong: a stuck sensor);
  what a model reads from a picture is `self` and never supports a conclusion alone (mind-design,
  Provenance).

## 4. How Somni learns about its senses

Nothing about a sense's meaning is coded, so it has to be learned, the same ways the mind learns
anything:

1. **The user says it.** "That's the webcam in my office" becomes a memory through normal memory
   formation. Memories that mention a sense's name are recalled with it, so next time the mind sees
   "camera 'onn USB 2.0 webcam' (where: you remember 'the webcam is in the office')".
2. **It asks.** A sense with an unknown *where* is shown as such; asking is an ordinary `ask` thought,
   rate-limited like any other, and the answer is a user statement, so it becomes a memory.
3. **It notices.** Patterns over percepts are ordinary conclusions, which need the user's yes:
   "movement at this camera mostly happens 7-23 while the PC is in use" -> "this camera faces the
   user's desk?". A conclusion about a sense is shown with the sense afterwards.

## 5. What the mind sees

The thinking prompt gains one block, built fresh each thought:

```
Your senses (what you can perceive; you run on the user's PC):
- camera "onn USB 2.0 webcam": plugged into this PC; where: not known yet; now: movement 30 s ago.
  You can ask for: faces
- Office light, Office light 2 (lights, room: Office): on, pink, 76% since 18:29
- 14 more: 9 lights, 3 motion sensors, 2 media players (ask to check one)
```

* Senses related to the focus come first (named in the happening, same room, same kind), then the
  ones that changed recently; the rest are counted, never listed one by one.
* What it remembers about a sense is recalled with it (§4).
* `attend` is a thought kind like `investigate`: `{"do": "attend", "sense": "<id>", "with": "faces"}`;
  read-only, so the governor allows it, and the result is a new percept. Phase 2.

## 6. People: faces now, voices later

Identity is cross-sense: a person is one entry whatever recognized them (a face today; a voice, a
phone at home later). The store is `<home>/mind/people/`, on the PC only, listed and deletable in the
Mind tab.

* **Fingerprints are numbers, compared by code.** YuNet finds faces, SFace makes a 128-number
  fingerprint (measured on this CPU: 6 ms and 7 ms). The percept says what code found: "a face at the
  camera; closest: unnamed person 3 (fairly sure)" or "a face not seen before".
* **The user's decisions (2026-11-23), unchanged:** unknown people still get memories, grouped as an
  unnamed person and renamed or merged later; several fingerprints per person, never replaced; a new
  one is added only after the user confirms or on a very close match, capped and kept varied.
* **What is the mind's**: whether to ask who someone is, when, what to remember about them, and who is
  talking in a conversation. Naming is an action whose argument must come from the user's own words.
* **Consent is code**: recognition is off until the user turns it on; faces of people who are not in
  the house are never kept unless the user says otherwise.

## 7. Rules the user sets

"Only ask people who they are if they are inside the house" is a standing rule: the user's words
turned into a condition over sense fields (camera `where` is inside), checked by code before any
thought that would act on it, the way the charter is. The mind can propose a rule; only the user
makes one. Built after §6.

## 8. Limits (charter, fixed)

* Senses only perceive. Changing anything goes through tools and the autonomy ladder.
* No picture, sound or video is stored, shown elsewhere, trained on or sent anywhere. Kept: numbers,
  short descriptions, fingerprints (identity privacy only).
* Each sense keeps at most what its `privacy` allows.
* Expensive attention has a budget; the user and games always win the GPU.

## 9. Build plan

| Phase | What | Needs |
|---|---|---|
| 1 | Senses registry, PC and Home Assistant providers, change percepts (marking Somni's own commands), the "Your senses" block with unknown *where*, memories recalled per sense | nothing (CPU, tests) |
| 2 | `attend` thoughts; camera frames shared by the owner; `faces` reflex on arrival | phase 1 |
| 3 | People store (unnamed groups, several fingerprints, naming from the user's words, merge), Mind tab list and delete, consent switch | the user's yes to switch it on |
| 4 | `look` with the vision model | the model-switch decision (mind-design §16b) |
| 5 | User rules over sense fields (inside/outside) | phase 3 |
| 6 | HA websocket stream, more providers (phones, sounds, doorbell) | as devices arrive |

## 10. Risks

* **Floods.** A busy home changes constantly. Changes collapse (the journal's similar-recent rule),
  diagnostic entities are not senses, and a sense that changes all day is habituated by attention.
* **Over-reading.** A 4B model reads too much into a percept (2026-11-23: the user at the desk read as
  "possible unauthorized access"). Senses report plainly; conclusions need the user's yes; remarks
  are rated, and the ratings teach it.
* **Wrong identity.** A wrong match must not grow: fingerprints are added only on confirmation or a
  very close match, and every naming can be undone.

## 11. Related work and what it changed (research, 2026-11-23)

| Project | What it does | What it means here |
|---|---|---|
| Penetrative AI (Xu et al. 2024), IoT-LLM (An et al., arXiv 2410.02429) | LLMs reason over sensor data turned into text; IoT-LLM adds retrieved domain knowledge and step-by-step prompting (large gains on 5 real IoT tasks) | Supports turning readings into plain text. **Change:** give each sense *kind* a line of general knowledge ("a motion sensor reports movement in its area, not who"). That is knowledge about the kind, not a claim about this home, so it does not break the rule. |
| Home Assistant Assist LLM API, MCP server | Exposed entities go to the model; live states are fetched by a tool (GetLiveContext). Users report 397 exposed entities filling an 8K context; 94 worked | Confirms §5: never list every sense; related ones first, the rest counted, details on request (`attend`). |
| SAGE (Rivkin et al., arXiv 2311.00772) | A smart-home agent that works any device from its API description instead of device code, and learns preferences from what the user says | Supports one generic sense description and memories from the user's words. |
| Generative Agents (Park et al., UIST 2023), agent-memory survey (arXiv 2603.07670) | Memory stream of observations, retrieval by relevance/recency/importance, reflections; the survey warns that wrong reflections persist and asks each one to cite its evidence | The mind's journal, attention and cited conclusions already follow this. Percepts are observations; conclusions keep needing citations and the user's yes. |
| ContextAgent (Yang et al., NeurIPS 2025) | Decides *when* to help proactively from sensor context and the user's history; measured on a 1,000-sample benchmark | **Change:** proactive decisions need a test set. Build a small replay set from this home's own journal (happenings -> was speaking up right?), scored on the user's ratings (mind-design A5). |
| Frigate face library, FaceID add-on, Double Take | Local face recognition for home cameras; Frigate applies a name only after a minimum number of recognitions; FaceID exists because Frigate does not group unknown faces and its train tab keeps refilling | Matches the user's design (§6): unknown faces grouped, several fingerprints per person. **Change:** a name is used only after several consistent matches in one visit, and only new or uncertain faces are ever put in front of the user. |
| Incremental face recognition (open-set streams; patents US11423694 and others) | An identity is a set of embeddings from different poses and conditions; unknowns are clustered online, not re-clustered from scratch; a threshold separates known from unknown | Confirms several fingerprints per person and online grouping of unknowns. |

## 12. Seeing details without a language model (2026-11-23)

The user: describe the person a bit, pay them a compliment in Jarvis fashion, and do it with something "ultra
small and lightweight and factual", not an LLM. `mind/vision.py` runs three OpenCV-zoo models (Apache-2.0) in
`data/models/vision/` on the CPU, each answering one question from a fixed list with a confidence:

| Model | Answers | Measured on this CPU |
|---|---|---|
| facial expression (MobileFaceNet, 4.8 MB) | angry, disgusted, fearful, happy, neutral, sad, surprised (on SFace's aligned crop) | 2 ms |
| person segmentation (PP-HumanSeg, 6.2 MB) | which pixels are the person: top and hair colours are read from them | 8 ms |
| objects (NanoDet, 3.8 MB) | 80 kinds of thing; furniture and the PC are left out, worn things (tie, bag) said as worn | 18 ms |

On matplotlib's portrait of Grace Hopper: one face, "with black hair, in a black top, wearing a tie". Kept:
hair and the first top as the person's looks, expression and what they hold as "right now" (with a time); never
the picture. Percepts carry them ("the user is at the camera, smiling, with a cup"), the first-sighting memory
carries the looks, and the who-is-this question describes the person and compliments only what was measured.
Downloaded, not wired yet: MediaPipe person detection + pose (sitting, standing, waving).
OpenCV 5 returns NanoDet's outputs in another order than the zoo demo expects; they are matched by shape.
Update (later 2026-11-23): objects now come from YOLOX-S (`object_detection_yolox_2022nov.onnx`, 35.9 MB, COCO mAP
~40 vs NanoDet ~27), NanoDet only if it is missing. Same portrait: person 0.93 and tie 0.77 (NanoDet 0.59 and
0.58), about 50 ms on this CPU. After a desk "suitcase" misread: reports need 0.55, things rarely at a desk 0.85.
The present moment: a happening of now is shown as NOW with only the last 15 minutes beside it, greeting someone
who arrives is part of the mind's manner (the coded greeting is a 45 s fallback), what is happening now does not
use the thought budget, and the user's words ("no that was my phone") mark a report as misread.
