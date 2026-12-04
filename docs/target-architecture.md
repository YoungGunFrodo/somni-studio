# Target architecture (2026-12-02)

The end goal (the user): a JARVIS-like assistant on this PC that **sees live information, controls devices, talks,
notices things on its own and feels alive, and keeps learning** through the sleep framework. This document is where
Studio's design is going, what existing projects already solved that we should take, and the order to get there.
Every step is measured against today's sets (practice, B, blind C, chat replay, mind replay, the skill exams).

## What exists elsewhere, and what we take

| need | prior work | what we take |
|---|---|---|
| a small model doing multi-step tool use | **TinyAgent** (Berkeley, [repo](https://github.com/SqueezeAILab/TinyAgent), [paper](https://arxiv.org/abs/2409.00608)): 1.1B/7B models fine-tuned on 40k examples with **LLMCompiler** ([repo](https://github.com/SqueezeAILab/LLMCompiler)): a planner writes the tasks and their dependencies, an executor runs them | plan first, execute in code; train the planner on our lessons in plan form |
| finishing, not stopping early | **ReWOO** ([paper](https://arxiv.org/abs/2305.18323)): a plan with placeholders runs without re-planning; a 2025 benchmark finds it fails on missing information **unless the plan has explicit ASK / CANNOT steps**; **CoVe** ([paper](https://arxiv.org/html/2603.01940v1)): train only on verifier-checked trajectories | a plan whose steps say when they are done, checked by code; ASK and CANNOT as plan steps |
| the house as tools | Home Assistant's **LLM API** and **MCP server** ([docs](https://www.home-assistant.io/integrations/mcp_server/)): its own intents and `GetLiveContext`; **home-llm** (acon96): a 3B model on ~36k synthetic house examples; **Hestia** (a local LLM house brain that treats HA as its hands) | measure HA's own tools against ours; keep ours only where they are better; synthetic house data in volume |
| memory that persists and is edited by the agent | **Letta / MemGPT** ([pypi](https://pypi.org/project/letta-nightly/)): editable memory blocks, **sleep-time agents** that reorganise memory in the background | our memory store + sleep already is this; add always-in-context blocks (who the user is, what is going on now) |
| feeling alive: noticing and speaking up | **Generative Agents** ([paper](https://arxiv.org/abs/2304.03442)): memory stream scored by recency, importance and relevance; reflection when importance accumulates; **ProactiveAgent / ProactiveBench** ([paper](https://arxiv.org/html/2410.12361v3), github.com/thunlp/ProactiveAgent): when to offer help, judged on real activity data | our journal is the memory stream; reflection = look-back + sleep; a proactivity set like ProactiveBench for the mind |
| learning without breaking the rest | **SDFT** ([paper](https://arxiv.org/html/2402.13669v2)): train on targets the model rewrote; **LoRA learns less and forgets less** ([paper](https://arxiv.org/pdf/2405.09673)) | stay-out rehearsal for every kind of prompt (k8), own-words targets |

## The layers

```
            ┌──────────────────────────── Interfaces: voice, chat, UI ────────────────────────────┐
            │                                                                                     │
 Senses ──► World model (live state + event bus) ──► Mind (notice, decide, speak or stay quiet) ─┤
 (camera, mic, HA events,      │                                  │                               │
  PC, media)                   ▼                                  ▼                               │
                        Journal = memory stream ◄──── Agent: planner + executor ────► Actions (tools:
                               │                      (plan with done-when steps)       HA/MCP, PC, media,
                               ▼                                                         teacher-made tools)
                Learning: memories now · lessons (teacher) · sleep (nightly, gated) · self-practice
                               │
                        Framework (sleepai, inside this project, with extension points)
            Runtime: job runner (one GPU, game pause, memory limits, resume) · settings · telemetry
```

1. **Framework, inside the project.** `framework/` holds sleepai, copied from the user's framework at a recorded
   commit; only this copy is edited. Proven fixes move into it with its tests. Studio-specific needs go through
   **extension points** instead of runtime patches: a `SleepHooks` object the pipeline calls (extra training
   examples, extra memory sources, stage events, how a skills-only night is judged), so `somni/patches/` disappears.
2. **World model.** One live picture built from typed observations: every sense publishes to one event bus (HA state
   changes pushed by its websocket, not polled; the camera's scene; the mic; PC presence; media). The world model
   keeps "what is true now" (today's `mind/now.py`); the journal keeps what happened. The mind, the agent and the
   UI read the same world model.
3. **Agent: planner and executor.** Replaces today's loop of a model step plus five 4B self-checks (plan, claims,
   goal, state, asked), each added to fix one failure. The model writes a **plan**: steps with a tool, arguments
   (placeholders for earlier results) and a **done-when** condition (a device state, a job that exists, an answer
   given), plus explicit **ask** and **cannot** steps. Code executes it and checks each done-when against tool
   results; the model is called again only to re-plan when a step fails or to word the reply. "Finished" is decided
   by code, which a 4B model cannot be trusted to judge (measured: the answered-check never fired). This is the
   multi-step reasoning the user asked for: the steps are explicit, and nothing ends while a step is undone.
4. **Actions.** Tools by domain (home, schedule, memory, media, web, PC), each with a typed schema and a real check
   of what it did. Home Assistant's own LLM API / MCP server is measured against our home tools; the better one
   stays. Teacher-made tools keep their sandbox and runtime lock.
5. **Mind.** Event-driven: a change in the world model with enough importance (Generative Agents' scoring) is a
   focus; the mind decides tell / ask / note / quiet. Speaking is a learned policy (the timing model already learns
   per kind), judged on a proactivity set built like ProactiveBench from the user's own days. The 1,200-line `Mind`
   class becomes focus, prompt, thinking, speaking queue and reply reading.
6. **Learning.** Four speeds: memories (immediately), lessons (the teacher, nightly; Claude in the loop until Somni
   can do it), sleep (nightly, gated, morning review), self-practice (variations of what it was taught). One
   standing adapter trained with stay-out rehearsal of every kind of prompt it meets (k8), so learning stays on
   everywhere; a judge/planner dataset grows from the teacher's labels.
7. **Runtime.** A job runner instead of scripts chained by process id: jobs declare their GPU and memory needs,
   are paused for games and resumed, survive reboots, and log to one place. Experiments are declared pipelines of
   jobs; their shared steps (measure, exam, train) are library code, not scripts imported by scripts.

## From here to there (each phase measured; nothing adopted without its numbers)

| phase | what | done when |
|---|---|---|
| A | framework copied into `framework/`; Studio runs on it; proven patches moved in with framework tests; `SleepHooks`; `somni/patches/` removed | a real sleep on the copy, same results; all tests in both |
| B | job runner + `lab/` library; experiment scripts become pipelines | k8-style run declared, resumable across a reboot |
| C | planner/executor agent beside today's agent (a setting); lessons converted to plans; a multi-step exam | beats today's agent on the multi-step exam without falling elsewhere |
| D | world model + event bus (HA websocket push); mind split; HA MCP measured | mind replay and a proactivity set at least as good |
| E | nightly teacher loop; judge/planner data from its labels | runs unattended; lessons reach the skill pool each night |

Order: A first (everything else builds on a framework we can change properly), then C (the biggest capability
gain), then B, D, E.
