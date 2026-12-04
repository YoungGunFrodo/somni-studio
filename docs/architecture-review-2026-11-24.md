# Architecture review, 2026-11-24: one engine for the waking assistant

*Written after a day of measuring why Somni is slow, and the user's request to step back and look at the whole
project instead of patching the latest symptom.*

## What we are building, and what it must run on

Two goals (docs/plan.md): prove that an assistant can keep learning into its own weights from experience, night
after night, without forgetting; and make that assistant good to live with: it sees, thinks, talks, runs the house
and helps with work. Both on one Windows PC with one 16 GB AMD card (RX 6800), shared with the user's games and
apps (which hold about 6 GB of it).

## How it is put together today

```
                 one PyTorch model in the Studio process (Qwen3-4B, fp16, 8 GB)
                 + its stacked experts (custom gated adapters, per-question router)
                    |            |               |                 |
   chat: tool decision    chat: own answer   mind: every thought   brain view (hooks
   (experts off)          (router pass,      (experts off)         on every layer)
                           then generation)
   ---------------------------------------------------------------------------
   sleep: a separate process trains new experts in PyTorch (the chat model is unloaded)
   CPU: Whisper (listening), Kokoro (speaking), OpenCV (camera)
```

The model that answers is the training stack itself: PyTorch with the framework's own expert modules. That one
choice decides most of what follows.

## What the measurements say

| | Today (PyTorch on ROCm, Windows) | llama.cpp (Vulkan), same model, 8-bit |
|---|---|---|
| Writing | 12.8 tokens/s (8.1 with an expert on) | 89 tokens/s |
| Reading a ~1,000-token prompt | ~480 tokens/s | ~765 tokens/s |
| Memory on the card | 8 GB | 4.3 GB |

Per message, the model reads the same ~1,500-2,300 tokens (instructions, 17-20 memories, live notes, history) two
or three times: to decide whether a tool is needed, to let the router pick experts, and to answer. "good evening"
took 12.3-12.9 s; "will it rain tomorrow?" 12.6 s. Tool descriptions are now only ~180 of those tokens (after
today's tool-selection fix); offering fewer tools barely changed the time.

Nothing reuses work between messages: every message re-reads the same instructions and memories from scratch. And
thoughts and chat queue for the same model, so a thought in progress delays an answer.

## The core tension

The research needs PyTorch (training, and the custom experts whose router reads the model's own activations). The
assistant needs fast inference. Today one engine does both, and it is good at the first and poor at the second.
The custom experts are what tie the waking assistant to PyTorch: llama.cpp can run plain LoRA adapters, not them.

## The options, against both goals

**A. Keep PyTorch for chat, and optimise it.** Reuse the work on the fixed part of the prompt between messages, and
make each message one model call instead of two or three. Probably 12 s down to about 4-5 s. Keeps everything as it
is, including the brain view. Ceiling: writing stays at 8-13 tokens/s, and thoughts still block chat.

**B. llama.cpp for everything while awake; PyTorch only while asleep.** The night trains in PyTorch as now, but the
result is a plain LoRA adapter, which llama.cpp loads directly. This is the framework's original design
(`wake: "server"`, PeftTrainer, Milestone 0: recall 99.7% through llama-server, identical to PyTorch). What it
gives:
* about 7x faster writing, built-in reuse of the fixed prompt between messages, and several requests at once
  (a thought no longer blocks an answer);
* half the memory on the card while awake (4.3 GB instead of 8, more room beside games);
* one engine for chat, tools, thoughts and short replies: no second code path.

What it costs:
* the per-question router goes. The router was added because one adapter trained on a big batch of documents
  harmed general answers (SQuAD lab, 200 passages: general 75% without it, 90% with it). At a home's scale the
  evidence is the other way: the forgetting lab's run F (plain adapter, rehearsal, no gate) kept general and coding
  at or above base with 200 facts, and the nightly-stack run without a gate kept 95-98% of facts over three nights.
  The gates check this every night either way.
* the brain view's per-layer lights need PyTorch hooks; with llama.cpp the view would show coarser activity
  (which memories and tools were used, timing), not each layer.
* a conversion step each night (adapter to llama.cpp's format), and the evaluation should run on the converted
  model so the gates judge what the user actually talks to (the framework's evaluation already works with a
  llama-server student).

**C. Two engines: llama.cpp for expert-free work, PyTorch for answers that need experts.** Rejected: two copies of
the model on the card, two code paths, and the slow engine still answers the questions that matter most.

**D. llama.cpp with the experts and a router outside the model.** Rejected for now: a new, unproven router, plus
switching adapters per request fights llama.cpp's prompt reuse (Milestone 0 found the cache is not cleared on a
switch).

## Recommendation

B, as a measured migration, not a switch:

1. **Prove it on the simulated week first** (`scripts/consolidation_week.py`): plain adapters with rehearsal and
   mixed practice, no router, against what we run today: recall, two-fact questions, general knowledge, coding.
   If plain adapters hold up, the router is not needed at this scale; if not, we know before touching Studio.
2. **Prove one real night end to end:** train, convert, evaluate through llama-server, with the same gates and
   the user's review.
3. **Then move Studio's waking side to llama-server:** chat, tools, thoughts, acknowledgements. The PyTorch model
   is loaded only by the sleep process.

The router stays available in the framework for large document nights (the SQuAD-style case where it was needed).

## Other things the whole picture shows

* **One model call per message.** Today a message is a tool decision, then possibly a separate answer. With prompt
  reuse it should be one conversation with the model, which answers or calls a tool in the same generation.
* **Thinking and talking should not queue behind each other.** With B this comes free (parallel requests).
* **The prompt has grown by accretion:** instructions, every identity and profile memory, live notes, history,
  tool descriptions. It should be designed once: what is fixed (and reused), what changes per message, and what
  the weights should carry instead (the reason identity is trained now).
* **Voice is in the browser**, which limits always-on listening and timing; moving listening and speaking to the
  server is the next step for real-time voice, and fits B (the server knows exactly when it is speaking).
* **Today's work drifted toward patching again** (several critic and voice fixes in a day). The fixes were
  measured, but the pattern is the one the 2026-11-23 review warned about; this review is the correction: settle
  the engine and the prompt design, then judge every change on the replay set and the gates.

## Decisions for the user

* Approve B as the direction, starting with the simulated-week experiment (step 1, a few hours of GPU, Studio off
  meanwhile), or prefer A.
* Accept that the brain view would show coarser activity under B.
