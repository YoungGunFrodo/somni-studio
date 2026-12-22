# Why training crashes the RX 6800 (investigation, 2026-12-10)

## The crashes

| When | Run | Model / precision | Longest example | GPU memory | Result |
|---|---|---|---|---|---|
| 12-03 | practice.py check | Qwen3.5-4B, 4-bit | | ~12 GB, out-of-memory retries | PC crash |
| 12-04 | sleep 10, brain transfer | Qwen3.5-9B, 4-bit | mostly < 128 tokens | peak ~8.1 GB | **ran 2 h, fine** |
| 12-05 | k8 retrain (overnight) | Qwen3.5-9B, 4-bit | long | ~10-10.6 GB | PC crash after 1.5 h |
| 12-05 | (nothing of ours running) | | | | PC hang |
| 12-08 23:36 | first sleep train-2 | Qwen3.5-9B, 4-bit | 3,189 | room 3.2 GB left | PC crash at step ~300 |
| 12-09 08:19 | first sleep train-0 | Qwen3.5-9B, 4-bit | 3,189 | | PC crash |
| 12-10 ~10:05 | sanity_train default | Qwen3.5-9B, 4-bit | 3,941 | ~9 GB | hipErrorLaunchFailure at step 4; card fell off the bus, came back disabled (code 22) |
| 12-06/07 | memory proof, 10 nights | Qwen3-1.7B, fp16 | | peak 11.8 GB | **hours, fine** |

Also 12-10 08:52: llama-server (Vulkan, inference only) failed to start with ErrorDeviceLost.

## What is known

- Stack: torch 2.15.0+rocm10.3.0a20261109 (TheRock nightly alpha, the only PyTorch for gfx1030 on Windows; AMD's
  official Windows PyTorch covers RDNA3/4 only), bitsandbytes 0.50.2, Adrenalin 32.0.21045.29003. No triton, no
  flash-linear-attention, no causal_conv1d: Qwen3.5's 24 DeltaNet layers run the PyTorch reference code.
- No minidumps, no LiveKernelReports, no 4101 (driver reset) events: the PC froze before anything was written.
- Not plain out-of-memory: 12-10 failed at step 4 near 9 GB of 16.
- The same model, precision and stack trained 2 h without trouble on 12-04 (short examples, lower memory).
- The trainer's own memory numbers on this stack contradict each other ("this process holds 7.2 GB", then "VRAM free
  13.2 of 16"): ROCm's memory reporting on Windows is not trustworthy. Windows' counters (gpu_watchdog.ps1) are.
- A matching upstream report: ROCm/TheRock#9475, gfx1030 on Windows, a kernel killed after ~20 s, then
  hipErrorLaunchFailure.

## Not settled

Every crashed 9B run had long examples (3-4K tokens) and higher memory; the run that survived had neither. Either
(or both) could be the trigger; so could the driver itself (the Vulkan device lost and the 12-05 hang had no training
running). The working-memory view (engine/working_memory.py) does not shorten these examples much: most of their
length is the system prompt and the tool descriptions (~1.4K tokens), not old steps.

## Rules until it is settled

- No 9B (Qwen3.5) training on this card without the user's explicit go for that run.
- Every GPU job runs under scripts/experiments/gpu_watchdog.ps1; any driver error stops everything, no retry.
- Inference (llama-server) has run for hours at a time; it is the safe use of the card for now.
- Ways forward that remove a suspect: a model with standard layers (no DeltaNet fallback), short examples, a lower
  memory ceiling, Linux (the user prefers to avoid it for now), or another machine.

## 2026-12-10 22:08: a 9B training run that finished

sanity_train.py on pilot 2's wins: Qwen3.5-9B, 4-bit, default layers, examples under 2,048 tokens (50 of 115 left out),
SOMNI_TRAIN_VRAM_FRACTION 0.6, gradient checkpointing; 3 epochs, ~80+ steps, no driver event. Step peak ~8 GB, the
card's total 12.7 GB (Windows counter), hotspot 88-91 C at ~200 W. Together with 12-04 (short examples, ~8 GB):
both 9B runs with short examples and a lower ceiling lived; every run with 3-4K examples and more memory crashed.
Not proof (2 runs), but the working setting until something says otherwise. The watchdog now also pauses a job at a
97 C hotspot (gpu_temps.py) and resumes it at 80 C.

## 2026-12-11 10:38 — crash with the "safe" settings (focus1 training)

The settings that survived on 12-10 22:08 (examples under 2,048 tokens, VRAM fraction 0.6, default targets, 4-bit
Qwen3.5-9B) crashed the PC about 14 minutes into training, after step 20 was saved. Longest example seen ~500 tokens;
step peaks 7.9-8.2 GB; card total 12.4 GB, 12.85 GB on the last reading; hotspot 90-91 C steady for the whole run;
the last watchdog reading (10:38:14) could not read the sensor (-1): the driver was already gone. Kernel-Power 41 at
10:39; no display-driver event logged. A music mix script (5.7 GB RAM) was running alongside; Claude Code had
stopped a job at 10:12 for low system RAM.

So short examples are not the fix: 2 of the last 8 9B training runs survived, and nothing separates them from the
crashes (the 12-10 survivor ran at the same 88-91 C). What every crash shares: 4-bit Qwen3.5-9B training (bitsandbytes
+ DeltaNet reference code on ROCm-Windows alpha) at a sustained ~200 W for tens of minutes. Games (bursty, Vulkan/DX)
never crash. No more 9B training on this card until the cause is changed, not guessed.

## 2026-12-11 11:37 — crash with the power limit at -8%

Same run resumed at step 20 with Adrenalin's power limit at -8% (its lowest). The PC crashed about 5 minutes in,
sooner than before, at a LOWER hotspot (81-86 C, against 90-91 C) and ~12.3 GB on the card. Kernel-Power 41 at
11:37:26 and again at 11:39:38. Heat and sustained power are therefore not the cause either. What stays constant:
PyTorch training on the ROCm 10.3 alpha for Windows (gfx1030 unsupported). Inference through llama.cpp's Vulkan
backend has run for hours without one crash. Decision: no more PyTorch/ROCm training of the 9B on this PC.

## 2026-12-11 — a training path without ROCm: llama.cpp over Vulkan (research)

- Mainline llama.cpp (305f2a1, 12-12): finetune is "WIP, FP32 models"; no backward pass for GATED_DELTA_NET or
  SSM_CONV, so it cannot train Qwen3.5 at all.
- Tether's fork, tetherto/qvac-fabric-llm.cpp, branch `cuda-lora-ft-optimisations` (2548412, 2026-12-09):
  `llama-finetune-lora` lists Qwen3.5 (`qwen35`, train with `-fa off`). Backward ops for GATED_DELTA_NET, SSM_CONV,
  L2_NORM, masked cross-entropy, with Vulkan shaders (gated_delta_net_back.comp, ssm_conv_back_*.comp,
  cross_entropy_loss_masked*.comp, out_prod_q4_0/q8_0.comp, opt_step_adamw.comp). Options: --assistant-loss-only
  (JSONL conversations, loss only on the answer), --chat-template <jinja>, --lora-rank/alpha, --lora-modules
  (attn_q/k/v/o, ffn_gate/up/down: the DeltaNet projections are not targets, same as Somni's default), checkpoints
  and --resume-from, --lora <existing> to continue an adapter. Base can be Q4_0/Q8_0 GGUF.
- No Windows binary of that branch (newest release b7349, March 2026, predates it): it must be built with VS 2022
  (installed) + the Vulkan SDK (not installed) + CMake.
- Unknowns: stability of the new backward shaders on RDNA2; speed; whether the thinking part of the template is kept.

## 2026-12-11 — the Vulkan trainer is built (no training run yet)

- Installed with winget: Kitware.CMake, and KhronosGroup.VulkanSDK 1.4.363.0 (C:\VulkanSDK\1.4.363.0).
- Built Tether's fork on D: (C: is 99% full): <train-work>/fabric, branch cuda-lora-ft-optimisations @ 2548412,
  MSVC 14.43 + Visual Studio 17 2022 generator, -DGGML_VULKAN=ON. Binaries in <train-work>/fabric\build\bin\Release:
  llama-finetune-lora.exe, llama-quantize.exe, llama-cli.exe. Rebuild: set VULKAN_SDK, then
  `cmake --build build --config Release --target llama-finetune-lora llama-quantize llama-cli`.
- It sees two Vulkan devices: Vulkan0 = RX 6800 (16 GB), Vulkan1 = the CPU's integrated graphics. Every run must pick
  the RX 6800 explicitly.
- Base models already on disk (Q8_0, which the trainer accepts): C:/Users/you/somni-studio\data\models\gguf\
  Qwen3.5-4B-Q8_0.gguf and Qwen3.5-9B-Q8_0.gguf.
- Next, with the user at the PC: check on the CPU that the chat template keeps the thinking, then a tiny training run
  of Qwen3.5-4B on the card under gpu_watchdog.ps1, then the 9B.

## 2026-12-11 21:49 — first 9B training through Vulkan (focus1 wins)

- Fork patched (scripts/vulkan/fabric-somni.patch): {"prompt","completion"} lines, the prompt rendered by Somni's own
  code (scripts/vulkan_dataset.py), loss on the completion only. Checked on the CPU: the fork's tokens equal the
  PyTorch tokenizer's on 6 sampled examples, prompt and whole text (llama-tokenize needed --no-escape and an
  fflush to show this). The trainer is run by scripts/vulkan/train_lora.py (pausable: data/PAUSE stops it, it
  resumes from the last checkpoint, every 10 steps).
- Run: Qwen3.5-9B Q8_0 (what live Somni runs), rank 16, alpha 32, lr 2e-4, wd 0, 3 epochs, attention + MLP, -c 2048
  -ub 512, -fa off, Vulkan0. 158 examples (the 122 focus examples + replay), 150 batches an epoch.
- Card 11.6-13.7 GB, hotspot 63-79 C. About 3.4 h an epoch: every example is padded to 2,048 tokens (310 of the 632
  512-token pieces hold text). Skipping the padding pieces would halve it, but the fork accumulates gradients over a
  fixed 4 pieces per step, so that needs a careful patch, not a mid-run one.
- Known gap vs the PyTorch recipe: with -ub < -c the fork gives the K and V projections no gradient (its warning).
  Closing it needs -ub 2048 (more memory: likely a Q4_0 base).
- Loss: the fork's masked loss is 0/1 per token (cross_entropy_loss_masked.comp), so learning from failures
  (scripts/skill_pairs.py: 38 win/failure pairs from focus1's practice tries, 19 a clear choice, 10 of them
  "looked up a tool" vs "answered without looking") needs weighted/unlikelihood terms in that shader and its
  backward pass. Deferred until the wins-only result is in.
- 22:30: patch for the padding (SOMNI_SKIP_PAD=1, built separately in <train-work>/fabric\build-skip): the
  pieces after a sample's last trained token are skipped and the optimizer steps on the last piece with loss
  (ggml_opt_force_step). Exact on paper: masked rows give exactly zero gradient (cross_entropy_loss_masked_back
  writes 0), and pieces do not pass gradients to each other (that is also why K/V get none). Also
  SOMNI_VAL_SPLIT (the fork holds back 5% for validation, hard-coded: this run trains 150 of its 158 examples).
  NOT yet checked: the fork's training does not run CPU-only (GGML_ASSERT "tensor buffer not set" in
  ggml-backend.cpp:596, both modes), so the check (4B, a few examples, skip off vs on, the adapters compared) waits
  for the card. The running trainer holds ~14 GB of system RAM (the mapped model): keep other work light.
