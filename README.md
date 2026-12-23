# Somni Studio

A local AI that lives on your computer, **learns from its own life while it sleeps**, runs your home, and has a
mind of its own: senses, feelings, wants, free time and a sense of itself. With a live 3D view of its brain and
memory.

> **Status: a working research prototype.** It runs every day on one Windows PC with one 16 GB AMD card. The
> parts below are built and tested; many are still being measured, and some are switched off by default until
> they prove themselves. NVIDIA and Intel cards use the same Vulkan path but have not been tried yet. Expect
> rough edges.

## What it is trying to be

Two goals, one system:

1. **Prove that a model can keep learning into its own weights** from experience, night after night, without
   forgetting what it knew, with a person approving each step. This is the [Somni](https://github.com/YoungGunFrodo/somni)
   framework (Sleep-Optimized Memory for Neural Intelligence), and a copy of it lives in `framework/`.
2. **An assistant that learns and thinks like a person.** It perceives the world through its senses, thinks
   when nobody is talking to it, has needs and feelings that shape what it does, notices things about itself,
   gets curious, and grows more capable over time. Everything it believes about itself is learned from its own
   experience, never written into its prompt.

## How it works

```
 Senses ─────► Mind (always on) ──────────► Talking, acting, speaking up
 camera, mic,   centres for needs, feelings,     voice and chat, tools,
 the house,     memories, the user, itself  ──►  the house, its own folder
 its own body       │
                    ▼
 Memory (a database: what happened, what it learned)
                    │
                    ▼  every night
 Sleep: memories become training; practice on what it got wrong; tests before
 anything changes; you approve. What it learned is trained into the model.
```

- **Awake**: a local model (default: Qwen3.5-9B) answers through llama.cpp, with what sleep trained loaded as
  adapters. Every answer recalls the memories that fit, and can use tools.
- **The mind**: a global-workspace design. Many cheap background processes (needs, emotion levels, memories, a
  model of the user, a model of itself) compete for one small "stage"; what wins is broadcast to everything and
  becomes a thought. It thinks when idle, sets its own goals, looks things up, decides whether to speak up, and
  learns from your reactions when to talk.
- **Asleep**: the day's conversations become memories; memories become training examples; it dreams (quizzes
  itself and practises what it got wrong); then the new version must pass gates (old memories kept, general
  skills kept, tool use kept) before it is offered to you at morning review. It can also practise **skills**
  once the facts are kept: it retries what it failed during the day many different ways, and trains on the tries
  that worked (weighted by how well they did) and against the ones that did not (off by default while it is
  measured; see *Good to know*). Memories outlive the model, so
  moving to a newer model is a **brain transfer**: the next sleep relearns everything into the new one.

## What it can do

| | |
| --- | --- |
| **Talk** | Type, or speak hands-free ("Somni, ..."). Replies are spoken as they are written (Kokoro voices on the CPU; Whisper for listening). |
| **Act** | Tools found by need, not listed by hand: time, weather, web search and reading, email (read-only), reminders and schedules, news briefings, notes, files, code. A check after every reply makes sure it did what it says it did. |
| **Home** | Lights, plugs, speakers and displays straight on your network (WiZ, LIFX, Kasa, Hue, Yeelight, Govee, Shelly, Google Nest and Chromecast, Roku), and Home Assistant for everything else: rooms, scenes, routines, music. Plain commands go straight to Home Assistant in well under a second. |
| **Senses** | A webcam (presence, and faces it learns to recognise once you tell it who someone is), the microphone, Home Assistant's sensors, and its own body: the computer it runs on. Code builds the senses; the mind decides what they mean. |
| **Remember** | Facts about you are kept the moment you say them and recalled in every answer. Memories are tiered: important ones are protected, unused ones fade but are never deleted. |
| **Sleep** | Nightly, when the PC is idle (or when you say). Watch it in the 3D view: memories form, a new adapter grows, it dreams, and (if switched on) it practises skills: what it got right is trained in, and what it got wrong is learned from. A night's skills are kept only if they score better overall on held-back tests, no test drops by more than chance, none drops two nights running, and none falls below a floor that rises with each gain that is shown to be real. Keep or reject each night at morning review. A stopped or interrupted sleep picks up where it left off. |
| **Think** | When idle it considers what happened, works on its goals, looks back on the day, and has **free time**: time that is its own, to get curious about anything and look into it. |
| **Make things** | It writes files and runs code in **its own folder** (locked there: no writes elsewhere, no programs, no network from that code), and makes its own tools when a job keeps coming back. It can **play-test** the pages and games it makes in a hidden browser (clicks, keys, pictures its eyes describe), **run** a Python program it wrote in a window (the first run of each version waits for your OK in the Tools tab), and **look at your screen** or just its program's window. |
| **Full access** | Off by default. The button at the top right gives it full access for 15 minutes, 1 hour or 4 hours, then it turns itself off: any code, any command, its programs without asking, and the home without waiting for approvals. Even then it may not delete or change files outside its own folder, touch saved passwords or logins, send messages as you, or pay for anything. Those are a guard in the code, not a perfect wall: only turn it on when you are watching. |
| **Know itself** | It can look at its own body (CPU, GPU, memory, disk), its brain (which model, what sleep trained into it, the models it had before), its history (runs, crashes, sleeps) and its own design notes. Crashes, power cuts and model swaps are written into its journal as things that happened *to it*. What it concludes is its own. |
| **Troubleshoot** | When something breaks it can look into it: what Windows sees (cameras, microphones), whether Home Assistant's machine runs and answers, its own recent errors. It can restart Home Assistant's VM when you ask. |
| **Share the GPU** | When a game or anything else needs the graphics card, Somni steps aside: it unloads its model and pauses sleep and training, then comes back by itself. |
| **Any model** | Pick a model in the Model tab. Sleep picks its trainer from the hardware: Somni's llama.cpp trainer on the graphics card through Vulkan (any make), or PyTorch where a CUDA or ROCm build fits the model. Training uses the standard recipe (shuffled passes, gradient clipping, warm-up, checkpoints it resumes from) and waits for room on the card instead of running out of memory. |

Everything runs on your computer. Conversations, memories, credentials and models stay in `data/`, which is
never committed.

## What it will not do

- Control locks, alarms or garage doors (by default), or change a device you only asked about.
- Save a memory, or go to sleep, unless your own words asked for it.
- Run anything from its free time outside its own folder, or touch the house on its own. Restarting things,
  new tools that change anything, and the first run of a program it wrote wait for your yes (unless you turned
  on full access).
- Repeat itself in circles: a step nearly the same as one it already took, with nothing changed since, is not run
  again, and after three of those it stops and tells you where it got to. Long chains of real steps are fine.
- Read web pages on your own network, or send your data anywhere except the search words you asked it to search.
- Coach its feelings. Its emotion levels and needs are real signals with real causes in its code; what it says
  about them is its own.

## Set up

You need Windows 10 or 11, [Python](https://www.python.org/downloads/) 3.10-3.12 (tick "Add python.exe to PATH"),
and a graphics card with 6 GB or more: NVIDIA, AMD or Intel, anything with a current driver. About 30 GB of disk
for the 9B model (less for smaller cards).

```
git clone https://github.com/YoungGunFrodo/somni-studio
cd somni-studio
.\setup.ps1
.\run.ps1
```

`setup.ps1` does everything and can be run again any time to repair or update:

- finds the graphics card and how much memory it has;
- makes a Python environment in `.venv` and installs Studio's packages;
- downloads [llama.cpp](https://github.com/ggml-org/llama.cpp) (the build Somni is tested with) into `tools/`; the
  model runs and trains through its Vulkan backend, the same on every make of card;
- downloads Somni's trainer (`tools/vulkan-trainer`, how Somni learns in its sleep; build it yourself with the
  notes there if you prefer);
- downloads the largest Qwen3.5 model the card can also train (16 GB: 9B; 10-12 GB: 4B; 6-8 GB: 2B), or the one
  you name: `.\setup.ps1 -Model Qwen/Qwen3.5-4B`;
- makes `studio.json` and a new, empty Somni in `data/home`;
- fetches the voice and listening models (on the processor; `-NoVoice` skips them);
- downloads [ffmpeg](https://github.com/BtbN/FFmpeg-Builds) into `tools/ffmpeg`, which the senses read the camera
  and microphone with.

To update later: `git pull`, then `.\setup.ps1` again (it only adds what is missing), then `.\run.ps1`.

On the first start Somni asks what to call you, what you want it for, and what it may do on its own (think for
itself, show its inner workspace, use a camera and microphone you pick), then shows you around. It knows its own
name and who made it, and learns everything else. Most settings are in the UI; all of them are in `studio.json`.

### Good to know

- **Sleep uses the whole GPU.** Chat pauses while it trains. It takes from under an hour to a few hours,
  depending on the model and how much it has to learn.
- **The mind, the workspace and the senses** are chosen in the welcome and can be changed any time: thinking and
  the camera and microphone in the Mind tab, the workspace (the clouds in the brain) in the Workspace tab.
- **Skills practice in sleep** starts off while it is being measured. To try it, set `"skills_from_practice": true`
  in the `somni` section of `studio.json` (and `"practice_variants": true` for practice with made-up variations),
  then restart Studio. Each night's skills are gated too: kept only if nothing got worse.
- **Speech runs on the CPU**, so it never slows the model down.
- **Devices stay local.** Some need one setting first: newer WiZ bulbs need "Allow all controls" in the WiZ app;
  Yeelight and Govee need "LAN Control"; a Hue bridge needs its button pressed once. Tapo, newer Kasa firmware
  and Matter are not supported yet.
- **Home Assistant** is found on your network automatically; *Sign in with Home Assistant* in the Connect tab
  links it.
- **Searching the whole web** needs a free Tavily or Brave key, or your own SearXNG; without one it searches
  Wikipedia.

## How it is built

```
somni_studio/
  api/           FastAPI: REST routes, /ws live events, the static UI, startup and shutdown
  engine/        the waking model: llama.cpp server, the tool agent, recall, thinking mode
  workspace/     the global workspace: centres, the stage, broadcast, emotion levels, the self-model
  mind/          the always-on mind: journal, attention, drives and goals, thoughts and their checks,
                 speaking up, senses and faces, its life record, free time
  somni/         a Somni home: the memory store, identity, models on disk, the sleep runner
  teacher/       lessons and the sandbox code runner (locked to a folder)
  tools/         everything it can do: schemas, argument checks, guards, looking at itself, diagnosing
  devices/       direct device control: LAN discovery, drivers for lights, plugs, Cast, Roku
  integrations/  Home Assistant, Google Home, web search, email, credentials
  speech/        Kokoro text-to-speech, Whisper speech-to-text, the wake word
  graph/         the 3D view's model: layout, brain and memory builders, live updates
  lab/           experiments and long GPU jobs that pause for games
framework/       the Somni sleep framework (sleepai): memory, sleep, training, gates; CHANGES.md lists edits
web/             the UI: three.js scene, tabs, chat
scripts/         practice sets, exams, lessons, model comparisons, experiments
docs/            design notes, reviews and every experiment's result
```

The design notes in `docs/` explain each part and why it is built that way. Good starting points:
`plan.md` (the goals and how they are measured), `sentient-design.md` (the global workspace),
`mind-design.md`, `senses-design.md`, `teaching.md` and `experiments.md`.

## Measuring it

Nothing is kept because it looks better; it is kept because it measures better. The fixed sets:

```
python -m unittest discover -s tests -t .          # Studio, about 1,000 tests (CPU)
cd framework && python -m unittest discover -s tests -t .    # the framework
python scripts/practice.py collect --set b         # tool-use sets (practice, B, blind C)
python scripts/exam.py lights                      # skill exams: lights, reminders, capabilities, multistep
python scripts/chat_replay.py                      # real conversations, replayed in a made-up house
python scripts/mind_replay.py                      # real moments: does the mind do the right thing
python scripts/ui_smoke.py                         # drives the running UI headless, saves screenshots
```

Lessons, exams and practice run in made-up houses and on a made-up PC that can be broken on purpose (Home
Assistant hung, camera unplugged), so no test ever touches your real devices.

## Where it is going

- A many-nights test: facts arriving a few per night for weeks, scored with memory lookup off, to show that
  sleep learning keeps working and nothing is worn away.
- Protecting what the model already knows during sleep (KL anchors).
- Introspection that can be checked: its state carried inside the model, and its reports scored against it.
- Thinking before acting on hard problems, and teaching it from worked investigations.
- Practising in the simulated house during free time; a page to browse what it made.
- The model's own vision instead of a separate vision model.

## License

MIT (see `LICENSE`). The framework in `framework/` is MIT. three.js is MIT; Kokoro and kokoro-onnx are
Apache-2.0; Whisper and faster-whisper are MIT; Qwen models are Apache-2.0.
