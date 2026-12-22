# Changes since the copy (taken 2026-12-02 from the framework at 0b188d4)

Each change: what, why, its test. Offered back to the original framework only with the user's yes.

1. `sleepai/models/teacher_server.py`: llama.cpp's folder from `SOMNI_TOOLS`, else `<checkout>/tools` as before.
   Why: this copy has no `tools/`; Studio points `SOMNI_TOOLS` at the framework folder's. Test: unchanged default.
2. `scripts/milestone0.py` copied (unchanged): `tests/test_gates.py` reads its probes.
3. **Extension points for applications** (`sleepai/sleep/hooks.py`, `system.hooks`): `on_stage`, `before_formation`,
   `after_formation`, `extra_examples`, `after_sleep`, called by `pipeline.run_sleep`; a hook that raises is reported
   (`hooks/<name>-failed`) and the night goes on. Why: Somni Studio wrapped framework functions at runtime for its
   narration, lessons, memory checks, practice and skill pool; wrapping private functions broke silently (the
   2026-12-02 skills-only fix read run_consolidation's (student, result) pair as the result). Tests:
   `tests/test_hooks.py`.
4. **A night that trained an application's own examples is not "nothing to learn"**
   (`ConsolidationResult.extra_examples`, `run_consolidation(extra_examples=)`): it makes a candidate and every gate
   judges it; the learning gates have no memories to probe. The dream report says how many. Why: Studio's
   skills-only nights trained 400 examples and were thrown away. Tests: `test_hooks.py`.
5. **`TrainingExample.formatted`**: a question that is already a whole prompt is used as it is (`fit_context`) and
   never cut (both trainers). Why: Studio's practice prompts are in the chat template's words and thousands of
   tokens; Studio used to patch `chat_prompt` and raise `max_len_context` for them.
6. **`system.open_system(home)`** (what `cli._system` did), so an application opens the system, sets `hooks` and
   calls `run_sleep` itself. **`run_formation(progress=)`** and **`run_dreaming(notify=)`**: the pipeline reports
   each conversation read and each dream round's questions and results through `on_stage`.
7. **`models/hf.py`: one model at a time on cards under 24 GB** (`cache_limit`; the other model's weights are freed
   first) and **the teacher writes in the dtype that is fast on the card** (`text_dtype`: fp16 on RDNA2, where bf16
   generated 4.7x slower), as its own cached copy. Were Studio runtime patches (2026-11-22). Tests:
   `tests/test_hf_cache.py`.
8. **`ExpertTrainer` stops and resumes on request**: `save_every_s` (saved every so many seconds as well as every 200
   steps), `stop_file` (appears: saved, then ResumableStop "asked to stop"), `min_free_gb` (the PC's free-RAM floor,
   passed to ResourceGovernor). Defaults keep the old behaviour. Was a Studio runtime patch of
   ResourceGovernor.own_usage_ok reaching into the training loop's frame. Test: `tests/test_trainer_resume.py`
   (a 2-layer random Qwen3 trains on CPU, saves, stops on the file, resumes).
9. **`LLMTeacher` formation options** (off by default): `second_look` (a second pass over each real conversation for
   events, people, plans; union, the first wins), `pair_styles` (training questions in several styles), and
   `speaker_of(episode)` (a conversation with someone else: read with a note, memories filed under their name;
   `about_name`). `form_memories` is now the options around `_form_once(episode, prompt)`; the module's prompts are
   never changed at runtime. Were Studio runtime patches (2026-11-22/30). Tests: `tests/test_teacher_options.py`.
10. **Training questions that give a sentence answer away are dropped** (`consolidation._teacher_pairs` applies
    `lookup.gives_away` to coverage-graded memories): they teach copying, not recall; a quarter of a home's sentence
    memories' questions did it (Studio, 2026-11-27). Short values: unchanged.
11. **`ProbeCache(fair=True)`** (off by default; an evaluation choice): each probe is checked once with the memory in
    front of the model and replaced by direct questions if it cannot be passed even then (Studio: identity probes
    0 of 8 passable; Studio's nights have used this since 2026-11-27). `notify` hears what was kept.
    Tests: `tests/test_fair_training_and_probes.py`.
12. **Dreaming options** (`SleepConfig`; defaults as before): `dream_grading="coverage"` (sentence memories graded as
    the gates grade them), `dream_answers="sentences"` (misses train the teacher's cached full answers, in turn, no
    echoes), `dream_keep_rounds` (fresh questions before and after a round; a round that answered worse is undone),
    `dream_mixed` (a question per memory that needs another one). Were Studio runtime patches (2026-11-27/28).
    Tests: `tests/test_dream_options.py`.
13. **Consolidation options** (`SleepConfig`; defaults as before): `mixed_practice` (two-memory practice questions per
    memory trained in full, from the teacher's cached pairs) and `lookup_reading` (with `train_lookups` off,
    base-model reading rehearsal for lists and how-tos, stay-out). **`calibrate_route` retries an out-of-memory
    error with half the batch and the same sample** (a night once trained 352 steps and then died here). Were Studio
    runtime patches (2026-11-24). Tests: `tests/test_consolidation_options.py`.

With 13, Somni Studio runs this framework with no runtime patches: everything it adds goes through `system.hooks`
(sleep/hooks.py) and plain settings (`somni_studio/somni/sleep_entry.py studio_settings`).

14. **`models/hf.set_load_dtype(dtype)`**: the dtype `_load` uses when it is given none (default: pick_device()'s,
    as before). Somni Studio answers in fp16 on GPUs without fast bf16 math; it used to swap
    `peft_trainer.pick_device` while loading (its `engine/precision.somni_load_dtype`), the last runtime patch.
    Tests: `tests/test_hf_cache.py`.
15. **The trained model is released when training ends** (`models/experts.py release()`: weights to "meta", a full
    collection, the CUDA cache emptied; `del` alone left 7 GB allocated through reference cycles, and the evaluation's
    load ran out of VRAM: Somni Studio's trial night, 2026-12-03 05:52). **`hf._load` on a card that holds one model
    always cleans up first**, also with nothing cached. Tests: `tests/test_trainer_resume.py`, `tests/test_hf_cache.py`.
16. **`models/hf.set_load_bits(4)`**: base models load onto the GPU at 4 bits (nf4, bf16 compute, bitsandbytes) for
    answering and training (`hf.load_kwargs`, used by `_load` and `ExpertTrainer.train`); the expert wrapper takes
    bitsandbytes' `Linear4bit` layers (`experts.LINEAR_LAYERS`). Default None: unchanged. For bases larger than the
    card in bf16 (Qwen3.5-9B: 19 GB). Was Studio's runtime patch somni/four_bit.py (2026-11-28, removed 12-02).
    Tests: `tests/test_load_bits.py`.
17. **Training plans its VRAM instead of running out** (`resources.VramPlanner`, `resources.vram_room`, used by
    `ExpertTrainer.train` on a GPU). Before training, a ladder of lengths (256, 512, ... up to the longest example)
    measures VRAM per training token, each length run only if the ones below predict it fits; gradient
    checkpointing is switched on if the longest does not fit, and what still does not fit is trimmed (examples with
    memories) or skipped, decided by the measurement. Every step is sized to stay under 75% of the room (the cap,
    or the card minus other programs minus 1.5 GB), grows at most 1.5x per step, and shrinks at once when the room
    re-read every 20 steps shrinks; too little room saves and stops. An out-of-VRAM error is a bug now: one smaller
    retry, a second saves and stops (it was the control loop: on 2026-12-03 its retries near 12 GB of 16 ended in a
    driver fault and a crashed PC). Tests: `tests/test_vram_planner.py`.

## 18. Training picks its method from the model's size (Somni Studio copy, 2026-12-03)

The user: training should "recognize when a model is too big and change methods for training or try the new method
after a failure", for anyone's model. The ladder, cheapest last:
- **Precision, before loading** (`hf.choose_load_bits`): full precision if the weight files plus 1.5 GB to train fit
  what is free (card less other programs less the 4 GB always kept free), else 4 bits (bitsandbytes). Also for the
  answering model (`hf._load`): a model bigger than the card is never loaded onto it at full precision. A run that
  stops for lack of room at full precision while the card is not busy writes `load_bits.json` in the trainer's
  output folder; its rerun loads at 4 bits. `set_load_bits()` given explicitly still wins.
- **Gradient checkpointing** when the longest example does not fit whole (CHANGES 17).
- **Prompt read without gradients** (`models/prompt_frozen.py`) for examples still too long: the prompt goes into
  the model's own cache in 512-token chunks under no_grad, the answer part trains attending to it. Same answer
  outputs as a whole forward; works for ordinary attention and hybrid linear attention (Qwen3.5's DeltaNet
  conv/recurrent states); the cache is read-only so checkpointing's recompute sees the same state (tests compare
  outputs and gradients, through the expert layers too). Turned on only when measured to fit on the worst examples
  (the longest, and the one with the longest answer part); one example at a time. Off with routing.
- **Trim retrieved memories, then skip**, as before, for what still does not fit.

## 2026-12-04: KL anchor on rehearsal (off by default)

- **`sleep.kl_anchor`** (`ExpertTrainer.kl_anchor`, default 0 = unchanged). On stay-out (rehearsal) examples the
  model's whole next-word distribution is also kept close to the model as it was before tonight's expert (older
  experts on, the new one off: `ctx["skip_new"]`), as KL(before || now) at the answer positions, not only the
  base model's top answer as cross-entropy does. Why: the design review (2026-12-04) and published continual-learning
  work (HYPNOS and others) anchor with KL; rehearsal alone kept the top answer but not the rest of the
  distribution. The reference is one extra forward without gradients, for the stay-out rows only; the KL is made
  128 tokens at a time and remade in backward (`chunked_kl`, same as the chunked vocabulary loss). Tests:
  `tests/test_kl_anchor.py` (values and gradients equal to all-at-once, zero when nothing moved, skip_new equals
  the model without tonight's expert, a tiny night trains and logs it). Measured before any home turns it on:
  Studio's `scripts/many_nights.py --kl` against the same run without it.

## 2026-12-12: Training backends; the sleep picks the one that suits the machine

The user: "somni should be able to sleep no matter who is using it which means it should adapt to the hardware. keep
the old sleep and add the new training method and have it choose based on the gpu. that way other people who fork
the repo can add more training support in the future."

- **`models/backends.py`**: a registry of training backends. Each says whether it can run here (`available`), how
  well it suits this machine and model (`suits`: a score and why), and builds its trainer and the student the
  sleep evaluates with. `trainer: "auto"` takes the best available one; a named trainer is used as asked. The
  choice and every alternative's score are printed and kept as `system.training_backend`. Forks add one with
  `register(TrainingBackend(...))`.
- **Built in**: `experts` (PyTorch, unchanged) suits NVIDIA/CUDA (100) and AMD ROCm on Linux (90), not AMD ROCm on
  Windows for a model with linear-attention layers on RDNA2 (0: that combination took the PC down five times,
  2026-12-03..11); `llamacpp` (new) suits any GPU with Vulkan (95; 60 on NVIDIA); `peft` only when named.
- **`models/llamacpp_trainer.py`**: LoRA training with llama.cpp's trainer (Tether's QVAC Fabric fork plus Somni's
  patch: per-example weights, -w log p; Studio `scripts/vulkan/fabric-somni.patch`). Same prompts as the other
  trainers (`chat_prompt`/`fit_context`), the loss on the answer only, goes on from the student's adapter unless
  the night is a rebuild, writes `<adapter>/lora.gguf`, stops on `stop_file` (ResumableStop) and resumes from its
  last checkpoint. Trained 9 hours stable on an RX 6800 (Studio, 2026-12-11).
- **`models/llamacpp_student.py`**: answers through llama-server on the model's GGUF with the checkpoint's
  `lora.gguf` (the way the model runs at wake); same prompts and post-processing as HFStudent; takes GPU turns.
- With the llamacpp backend the teacher is the same model served by llama-server (`TeacherServer` + `LLMTeacher`),
  and rehearsal answers come from the backend's student: on such a machine the model never runs in PyTorch.
- Config: `llamacpp_trainer`, `llamacpp_server`, `gguf_model`, `llamacpp_device`; empty = backend not set up.
- Tests: `tests/test_backends.py` (choice per machine, a fork's backend, the trainer's command, weights, going on
  from last night's adapter, a rebuild from the base).
- Known gap (from the 2026-12-11 run): with `-ub` smaller than the example, attn_k/attn_v get no LoRA gradient.
  Short sleep examples fit one micro-batch; long ones do not.
