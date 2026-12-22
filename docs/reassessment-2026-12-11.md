# Reassessment, 2026-12-11 (after the sanity check)

## End goals (the user's)
1. Show the sleep framework matches or beats Google's "Language Models Need Sleep" (arXiv 2606.03979) without their
   custom architecture. Their tests: knowledge incorporation (SQuAD, SEAL setup), few-shot (ARC), long-context,
   continual learning. No tool skills. Our facts path is what this goal rests on.
2. A JARVIS-like assistant that grows on its own: needs skills (look up tools, write the file, check its folder,
   finish long tasks, claim only what happened), not only facts.

## What is shown
- Facts: learned in sleep and kept (Qwen3-1.7B, 6 nights, 100% kept after 10 nights; general skills held). Not yet on
  the 9B; calibration slid 100 -> 60%; the rebuild stuck from night 7.
- 9B training can run on the RX 6800 with short examples (< 2,048 tokens) and a 0.6 VRAM fraction (docs/gpu-crashes.md).

## Why the sanity check showed nothing (a test design error)
The 21 problems trained on were solved 83% of the time already, from greedy (most likely) tries. Fine-tuning on what a
model already produces as its top answer has almost nothing to correct. Facts work because the model did not know
them. A controlled 2026 study on tool-calling agents (arXiv 2609.17848, Qwen3 0.6-32B) found LoRA SFT the strongest
in-distribution method, on correct trajectories the model was not already producing. The right test: problems
solved rarely (1-2 in 5), train on the rare wins, and see if the rate rises.

## Research that bears on the path
- Negatives carry signal (RIFT 2601.09253; KTO 2402.01306 learns from unpaired good/bad examples, fits LoRA and this
  card). Step-level preference work on tool agents (TP-LLaMA 2406.07115, IPR 2406.11176, CSO ACL Findings 2026).
- RL generalizes best (2501.17161, ToolRL, Tool-R1) but GRPO on an 8B agent needs 24-48 GB: not on this card now.
- LoRA learns skills less than full fine-tuning (2405.09673): bigger rank for skills; the 24 DeltaNet layers untrained.
- Memory without weights improves agents now (Memento 2508.16153, ExpeL, Agent Workflow Memory, ProcMEM 2602.01869).
  Complementary learning systems: fast episodic/procedural memory by day, consolidation into weights by night
  (2611.20759, 2608.22215). This is the Somni idea, applied to skills.

## Path
1. Proper sanity check (~3 h GPU, safe settings): 5 tries x ~60 problems on the base; take those solved 1-2/5; train
   on the rare wins (arm A: SFT) and on wins + failures (arm B: KTO); re-measure. Rate up = skills sleep works.
2. Skill memory in live Somni (CPU): per kind of task, what worked and what failed, recalled for similar tasks.
   Immediate, model-agnostic.
3. Skills sleep: consolidate verified experiences (rare wins + KTO on failures), DeltaNet layers included, safe
   settings. Facts sleep unchanged.
4. Daydream practice feeds 2 and 3 (the day's failures -> sandbox practice -> night).
5. On hold until 1 shows an effect: the 452-problem collection, new lessons. Goal 1's Qwen2.5-7B comparison runs
   when the user wants it.
