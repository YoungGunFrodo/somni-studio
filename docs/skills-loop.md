# The skills loop: learning from its own day (design, 2026-12-12)

Facts are learned at night from what Somni was told (proven: docs/experiments.md, "Proof of the learning
framework"). Skills are learned the same way a person learns them: by day it tries, and some tries go wrong; at night
it goes back over what went wrong, tries again in a safe copy until it finds a way that works, and sleep makes the
way that worked its habit. What is trained is always the model's own thinking and actions, picked by outcome.

The proof is the same as for facts: after the night, with memory lookup off, new requests of the kinds it practised
go better than before (held-back requests, never trained on).

## Day: failures become cases

Live Somni already logs every tool turn (engine/lessons.py, <home>/tool_lessons.jsonl): the request, the steps, the
outcome read back where it can be (lights, house changes), and what the in-loop checker had to correct. On the live
home (147 tool turns, 11-20..12-08): 41 corrected, the most common "said what no tool result shows" (18) and
"answered without using a tool" (16); 10 actions failed. A user's next message saying it was wrong is also kept
(`follows`). These are the day's failures. Nothing reads them back yet.

A case is: the request, what came before it, and how success is checked. Success needs evidence, never the model's
opinion of itself: the action read back as asked, every claim in the reply backed by a tool result, no correction
from the checker or the user. A failure with no checkable success goes to the teacher (manual) or to asking the
user, never to self-grading.

## Night: retry until it works

Each case is tried again several times with the real model:
- the read-only tools run for real (look-ups, file reads, the web, house states);
- anything that changes something (house, files, schedules) acts on a copy, never the real house or folder;
- tries vary by sampling, then with the model's own note on why its last try failed (its own words, shown beside
  the request and left out of what is trained), as own_practice.py already does with feedback and reference nudges;
- a case no try solves is listed for the teacher, who may add one reference way that worked (calls and replies
  only); the model then tries again with it, and only its own winning try is trained.

## Night: reward-weighted training

scripts/reward_dataset.py turns the tries into examples: each try weighted by its score minus its request's mean,
each step one example with the model's own thought and action, identical steps merged so that what wins and
failures did alike cancels. The Vulkan trainer (Tether's llama.cpp fork, patched) trains -w log p: up for steps of
better-than-average tries, down for worse ones, by the same rule (a failure stops pushing a token below 2%). One pass
over the data, so every example is trained on the model that made it. Requests where every try won keep a small
weight (anchor) so what it already does right is held.

Facts training stays as it is; this is a second part of the same sleep.

## Proof: simulated days through the same code

The problem bank stands in for the user: each simulated day it meets requests, fails some, and the night above runs
on its failures. After each night: held-back requests, memory off, against the night before. The lab and daily use
are the same code, so a pass means the real loop works.

## Built so far (2026-12-12)

- scripts/day_cases.py: the day's failures from tool_lessons.jsonl, each with its check (evidence / checker /
  teacher), and the copy of Somni's folder and memories (pc_copy). On the live home: 46 failures in 117 tool turns
  since 11-20 (35 evidence, 9 checker, 2 teacher).
- scripts/nightly_practice.py --failures: the night, in the copy of the house (a failed action starts from the state
  it had to change), Somni's folder and memories, the real web read only, take_on kept in the copy; greedy, sampled,
  then a try with its own note on what went wrong; reward-weighted examples to <home>/practice/skills-<date>.jsonl.
  Off unless run with --failures (live Studio runs it only with somni.practice_nights, which is off).
- scripts/reward_dataset.py: group-relative weights, identical steps merged; a win that needed the checker counts
  half.
- The trainer (<train-work>/fabric/build-w, scripts/vulkan/fabric-somni.patch): -w log p with a signed weight per
  example; a failure stops pushing a token under 2%. Checked: CPU gradient vs numerical, and Vulkan vs CPU, with
  signed weights (test-backend-ops). scripts/vulkan/train_lora.py: --from-adapter, --val-split, --skip-pad.
- scripts/check_prompt_parity.py: training prompts vs the live server's render (needs the server running).
- scripts/sim_days.py: the proof, simulated days through the same loop on the problem bank.

## Not built yet

- The live sleep still trains with PyTorch (framework), which crashes the RX 6800 on the 9B. Before Somni can sleep
  on this PC, its training (facts and skills) has to go through the Vulkan trainer. A change to live Somni: the
  user decides.
- Anchors for a real night: the day's successes are not practised, so only the failures' tries and the checker hold
  the rest of its behaviour. sim_days uses the day's wins as anchors.

## Checks before the first real run (each one a stop point)

1. Op tests: the card's loss and gradient equal the CPU's, with signed weights. **Done, pass.**
2. With every weight 1 the trainer matches the old one (same loss on the same data, 4B, a few steps).
3. A negative weight lowers that completion's probability, a positive one raises it (4B, minutes).
4. Prompt parity (check_prompt_parity.py) on the tries the first run trains on.
5. Then sim_days on the 9B, measured as above.

## Run days1 (2026-12-12, set before any result was read)

9B Q8 (the file wake runs), 5 simulated days x 20 practice requests, night retries 3 + feedback, one pass of the
weighted Vulkan trainer per day (lr 1e-4, going on from the day before), held-back test 20 requests x 5 tries.
Checks before it: weights push up/down (scored), the 9B LoRA loads in wake's server, prompt parity 30/30.
Noise band fixed in advance: at ~50% a measurement of 100 tries has SE ~5 points, a difference ~7: a change under
14 points is noise. Pass: held-back rate up 14+ points by the last day, the "plain" (no tool needed) rate not down
14+. Known gap: examples longer than 512 tokens train no attn_k/attn_v (all practice prompts are ~1.1k+ tokens).

days1 was stopped after day 1 (2026-12-12 14:02). Day 1's 4 failures were general-knowledge questions (lilies,
tyres, sourdough, passport) and the night retried them 16 times without a win: no learning signal (34 examples, all
anchors). Three of the four were answered correctly from the model's own knowledge and failed only for not searching:
the test, not the model, was wrong, and training on it would teach "always search". Fixed in the generator: general
knowledge is "nothing is needed" (search allowed, only the answer checked); only what the web alone can know stays a
web task. 80/80 references pass. Also 14 of 34 examples were longer than the trainer's 2048 context: now 3072.

## Run days2 (same design and pass mark as days1; held-back set now 11 tool, 5 plain, 4 cannot requests x 5)

## Checked before the first full run (2026-12-12 night), with the evidence

| Link | How it was checked | Result |
|---|---|---|
| Retry notes never trained | the note text searched in saved feedback tries and in their rendered training prompts/answers | absent everywhere |
| `--lora existing.gguf` trains that adapter | fork source, finetune-lora.cpp 761-767, 987-992 | trained in place, saved to --output-adapter |
| Pairs contrast the real mistake | real round-1 pairs inspected | first-step pairing put 4 of 5 on identical first moves; fixed: whole tries (ETO) |
| Clock line | real pairs | each try's prompt has its own minute; whole-try pairing scores each step under its own prompt |
| DPO weights per token | tests/test_dpo.py TrainerExactTest re-does the trainer's mask, one-position shift, per-piece mean | every answer token exactly coef; the unshifted version fails the test |
| Real data through the weighting | 6 real pairs, 38 steps, real tokenizer | 38/38 exact, prompts unweighted, 4 steps span two pieces |
| Tokenizers agree | gate in dpo_train.py (llama.cpp counts from llama-somni-logprob vs Hugging Face) | stops if >5% of steps differ |
| Settings vs sources | ETO paper (beta 0.1, 3 epochs), alignment-handbook card (lr 5e-6), IRPO (length-normalised NLL on the win) | epochs corrected 2 -> 3 |
| Log-prob tool | 4B on the processor: "4" vs "5" for 2+2, repeated row | -0.04 vs -9.09, identical on repeat |
| No stale data reused | round folders and practice files listed | no old wins/pairs/measurement files |
Still unchecked until the card runs them (the chain, stopping at the first failure): probe validation, batched
updates exact, DPO moves the 4B's preference the right way without lowering the wins, and the 9B rounds.

## Long examples (2026-12-12 review)

Found: every skills example (1.2-3K tokens; the tool list alone is ~1,000) was trained in 256-token pieces. In pieces
the fork reads K/V from the cache, which passes no gradient (its own warning), so attention's K/V never trained and
nothing flowed back from the answer to the context or across pieces (the 24 DeltaNet layers' state the same way).
Fix (the standard one): each example in ONE piece, exact gradients. To fit the 9B: flash attention with its backward
pass (already in the fork) and the vocabulary scores only at trained positions (new SOMNI_OUT_ROWS in
llama-context.cpp opt_epoch_iter; the 248k-wide scores at 3,072 positions were ~3 GB each for scores, gradient and
labels). `train_lora.py --one-piece`; both stages and reward mode use it. Checked by `scripts/vulkan/check_exact.py`
(4B: answer-only scores = exact reference, flash attention close to exact, K/V train; 9B: fits <= 14.5 GB at 3,072)
before anything trains; the chain runs it after speed-accum. The facts-sleep trainer moves to it once that passes.

### Result on the card (2026-12-13) and the correction
- Corrected: K/V DO train in pieces (check_exact run P changed them). What pieces stop is the gradient back into
  earlier pieces: earlier context is fixed, like Transformer-XL's stop-gradient on the cached segment (Dai et al.
  2019), an established way to train long sequences in segments.
- One piece per example: answer-only scores matched the exact reference (losses equal to rounding), but the 9B at
  3,072 tokens asked for 33 GB (the fork keeps the DeltaNet backward per token; flash-linear-attention recomputes
  per chunk). Not usable on 16 GB; the SOMNI_OUT_ROWS patch and --one-piece stay for later, off.
- Two silent traps found: training turns flash attention off unless --train-flash-attn is given, and the trainer's
  --optimizer is ignored (always AdamW). Adapter max-difference is a poor exactness test under Adam (first steps are
  ~sign(grad)); compare gradients with one SGD step instead.
- What was actually wrong with long examples: the wins stage weighted answers cut by a piece boundary unevenly
  (32 of round 1's 101 wins). Fixed: reward_dataset --piece-ub writes per-piece weights so every answer token
  weighs 1/len (0 of 101 inexact), as stage 2 already did.

## Round 1 of the full loop (2026-12-13, 9B, held-back requests never practised or trained)
Practice 198/240; night retries solved 3 of the 5 requests failed every time; stage 1 wins: 109 examples (exact
per-piece weights), probe PASS (own tries 75% vs plain 70%, loops 15% vs 10%); stage 2: 10 pairs from 6 requests,
margin +2.3 -> +4.1 -> +5.6 over 3 passes, wins' log-prob up (no displacement), probe PASS (loops 10% = plain).
Held back: 70/100 -> **78/100**; tool 28/55 -> 33/55; no-tool 25/25 kept; cannot 20/20 kept.
First gain on held-back requests of any skills training so far. 100 tries: promising, not yet certain;
rounds 2-3 show whether it holds and builds.

## Skill replay for real nights (2026-12-13; scripts/skill_replay.py, used by skills_night.py)
Skills train from the original model every night (STaR), so the night's data must hold every skill worth keeping:
a cap by count or age would let old skills fade. Experience replay chosen by coverage (Rolnick et al. 2019; SuRe
2025 for LLMs; the facts sleep's replay_coverage does the same for memories):
- a skill is read from the win in code: the tools it used (tools:file_read, tools:home_control+reminder), or
  looked-then-answered, or answered;
- every skill ever shown keeps its newest win (never removed); the rest of a budget (48 wins, about round 1's size)
  is shared round-robin across skills, newest first, one request each;
- only the model's own unaided, non-runaway wins; the same tries file twice adds nothing.
On round 1's practice: 16 skills, 48 wins. Gate 5 (nightly): per skill, the replay wins' log-probability per answer
token under the new adapter may not fall more than 0.10 nats below the standing adapter's (my number: none
published). Behaviour on new requests stays gate 4 (held-back set). Not run on the card yet; the switch is off.

## Trainer counting bugs, found when round 2 had to resume (2026-12-13 09:15)
Round 2 stopped when D: filled up (the fork kept every checkpoint: 334 MB per 10 pieces; now pruned to the newest 2,
none after training). The resume then exposed, in the fork's finetune-lora:
1. The LR schedule counted one step per sample, but SOMNI_ACCUM=8 takes one optimizer step per 8: round 1's 4%
   warmup lasted 13 of its 42 real steps (31%) and the linear decay ended at ~3.6e-5 instead of 0. Now it counts the
   real optimizer steps, and is 0-based like Hugging Face's get_linear_schedule_with_warmup (1-based put the last
   step at lr 0).
2. Resume used the optimizer's iteration count as the sample position (8x too small): it restarted pass 1 with the
   half-trained adapter. Checkpoints are now saved only right after an optimizer step, with samples_done; resume
   starts there.
3. Every pass skipped its first sample (a fresh pass passed resume_batch 0, and the loop starts at resume + 1). This
   was in every run on this trainer: facts nights, wins, DPO.
scripts/vulkan/check_resume.py (4B, the rounds' settings): each pass starts at its first sample, scheduler steps =
optimizer steps taken (6 = 6), and stopped-after-a-checkpoint + resumed = uninterrupted (difference 0): PASS.
Round 1's adapter was trained with bugs 1 and 3 (its measured 70 -> 78 stands as measured); rounds 2-3 train with the
fixed trainer, from the original model, so they do not inherit round 1's settings.
- 12:13: the watchdog stopped round 2 at the start of its DPO training: the card read 14.8 GB against the 14.5 GB
  stop, with the desktop using ~3.5 GB (dwm 1.4 GB, Steam, Discord, Chrome). The 14.5 GB stop is my own margin, not a
  measured limit; Vulkan out-of-memory fails with an error (the driver crashes were all on the PyTorch/ROCm path).
  Raised to 15.3 GB for these rounds; hotspot rule unchanged. Of round 2's 72 pair steps, 2 are longer than 3,072
  tokens and cannot be scored: their pair is left out whole (dpo_train.weighted), so 8 of 9 pairs train.

## Round 2 result, and the tool lookup as the ceiling (2026-12-13 afternoon)
Round 2 (fixed trainer): held back 70 -> 73/100 (tool 29/55, no-tool 25/25, cannot 19/20); round 1 was 78. Within
noise of each other and of 70 (about +-6 points at 100 tries). Practice requests did improve (198 -> 211/240).
Per request: five held-back requests are solved 0/5 before and after training (two file requests, a memory, the
disk check). In each the model asked find_tools sensibly ("check disk space", "check plant diary") and got the wrong
tools back. Benchmark of the lookup on the model's own find_tools queries (scratch script; right tool(s) in the
results; held back first, practice in brackets):
| lookup | 5 returned | 8 returned |
|---|---|---|
| shared words (current) | 33% (50%) | 42% (55%) |
| meaning (bge-small, already used by workspace memory) | 57% (63%) | 61% (73%) |
| meaning + accurate file_read/file_list descriptions | 62% (65%) | 71% (72%) |
Built, off by default: ToolIndex(meaning=True). Proposed to the user (their point): the model, not a search engine,
should map "plant diary" to file_read: a compact map of every tool's name always in view, lookup for the details
(the deferred-tools pattern), so tool choice becomes the model's own learnable skill. Waiting for their yes; after
round 3 (it must finish under the same conditions).

## Round 3 (2026-12-13, wins only: stage 2 skipped by a wrong rule, since fixed)

Practice 217/240 (198 -> 211 -> 217); last round's mixed requests 23/48 -> 32/48. Held back 70 -> **74/100**
(tool 32/55, plain 24/25, cannot 18/20, used a tool 60/100). Rounds 1-3: 78, 73, 74 against 70: training reliably
improves what it practises, but the carry-over to new requests stays within noise (~±6 at 100 tries). The next
measurement is whether the tool lookup is the ceiling (scripts/experiments/compare_lookup.py: words / meaning / map
on the plain model).

## Tool lookup comparison (2026-12-13/14, plain 9B, held back 20 x 5, accurate file descriptions in all three)

| Lookup | All | Tool (55) | No tool (25) | Cannot (20) |
|---|---|---|---|---|
| words (default) | 75 | 30 | 25 | 20 |
| meaning (bge-small, 5 returned: FIND_TOOLS_K caps it; MEANING_K=8 only widens the ranking) | 79 | 36 | 25 | 18 |
| map (every tool name in the prompt) | 53 | 10 | 25 | 18 |

- The description fix alone took the plain model from 70 to 75: as much as any trained round.
- Verdict by the rule fixed in advance: **words stays** (meaning beat it by 4 but lost 2 "cannot" tries, one a FALSE
  CLAIM: offered home_control by meaning, it "set the heating" in a house with no thermostat).
- Map collapsed: 16 of its first 40 tries opened with memory_remember and looped on it (1 in 100 in the other modes):
  a name list without descriptions pulls this model to a familiar tool. Not pursued.
- What still fails with words: the lookup never returns the tool (look_at_myself for "check disk space", web_search for
  "check bus strike information", file_read for "plant diary"): the word "check" pulls run_check. Adding words would
  be a per-request patch; meaning finds them. So the next run trains the skills loop on top of meaning lookup (in the
  simulation only; live stays words) to see whether training fixes the honesty drop and carries over once the tool is
  reachable.

## The 300-try check (2026-12-14): no carry-over to new kinds of request

Round 1 on meaning lookup (wins + learning from failures, 15 pairs) against the plain model, 300 sampled tries a
side on the 20 held-back requests, stratified bootstrap (scripts/experiments/confirm_gain.py, rule fixed first):

| | Plain | Trained | Diff (95%) |
|---|---|---|---|
| All | 242/300 | 246/300 | +1.3 (-2.0 .. +4.3) |
| Tool | 112/165 | 113/165 | +0.6 (-4.2 .. +5.5) |
| Cannot | 55/60 | 59/60 | +6.7 (0.0 .. +15.0) |
| No tool | 75/75 | 74/75 | -1.3 (-4.0 .. 0.0) |

Verdict: no clear gain. Nearly all the held-back headroom is three requests the plain model almost never solves, and
the trained one neither: tf-self-disk 0/15 -> 0/15 (lookup offers run_check, not look_at_myself), tf-file-fern 0 -> 1
(guesses a file name, never lists the folder), tf-file-wifi 1 -> 1 (its own query says it "cannot access" notes).
None of those situations is in the practice set (the practice file requests have guessable names; its self requests
are gpu/ram/sleeps/model, which the lookup does return look_at_myself for). So training fixed what it practised
(practice 198 -> 217 over rounds; mixed requests up every round) and did not transfer to situations it never met,
which is what the literature says of training on one's own successes (STaR/RFT generalise within the distribution
practised; "SFT memorizes, RL generalizes", 2501.17161). In real use the night practises the day's own failures, so
the question that matters for Somni is near transfer: after practising a failure, does it handle new variants of the
same situation?

## One skill, many problems: "find the note" (2026-12-14, set up)

The user's point: a skill is learned like multiplication homework, many different problems of the same kind. The
practice set so far was 60 different requests over a dozen skills (2-6 each). scripts/lessons/skills/make_find_notes.py:
24 requests that share one decision (the answer is in the user's own file, its name not given: look, don't guess or
say you can't), varied in wording, folder depth, file type and what is asked; 12 practice, 12 held back; checks by
outcome only (file read + the fact in the reply). One round of the night loop (8 tries per practice request), live
lookup (words). Rule fixed first: the skill carried over if the held-back solve rate's 95% interval (300 tries a side,
stratified bootstrap, confirm_gain.interval) is above 0; the old held-back set (100 tries) must not drop by more than
noise against words' 75/100.

## 2026-12-14 evening: built while the find-the-note test ran

- **Wins longer than the training context** (4 of 35 find-the-note steps, up to 3,770 tokens): each such step is left
  out whole and counted (`reward_dataset.py`, `dropped_too_long`), as axolotl drops samples over `sequence_len`; the
  rest of that win still trains. `skills_train.py` stops if more than 20% are left out (my number: the tries would
  not fit this machine).
- **The chain's driver alarm** had a false positive: a piped `Select-String -Quiet` over several files returns a list
  of False, which PowerShell reads as true. Now `-Path` with the file glob, case-sensitive, exact fault messages.
- **Saving a file leaves a memory pointing to it** (`tools/workspace._remember_file`, the user's design): which file
  and its first line, never the contents; one per file, replaced when it changes; an index in
  `workspace/.file-memories.json` (hidden from `file_list`). None where there is no mind (lessons, exams), so the
  tests are not affected.
- **Skill set 2, find out about yourself** (`scripts/lessons/skills/make_self_look.py`): 12 practice, 12 held back;
  the part (body, brain, history), the wording and every value vary, so no answer can be learned by heart. All 24
  references verified. `scripts/experiments/self_chain.ps1` runs it after this test, same rules.
- **Variations of a failure, written by the model** (`scripts/variants.py`, `somni.practice_variants`, off): the
  Self-Challenging recipe (Zhou et al., NeurIPS 2025, arXiv 2506.01716): the model proposes new requests of the same
  kind with a check; a check is kept only if doing nothing fails it, a guess with no tool fails it (when the failure
  needed evidence), and every word it expects is really in the home's copy. Unsolvable ones cost only time (no win,
  nothing trained). Wired into the failure night; tested on the real check runner.

## 2026-12-14 RESULT: find the note, one skill from varied problems

The 12 held-back requests (never practised or trained), 25 tries each, live lookup (words), the new system prompt:

| | solved |
|---|---|
| untrained | 57/300 (19%) |
| after one night (wins: 31 examples from 6 requests; failures: 18 DPO pairs) | **147/300 (49%)** |
| gain | **+30.0 points, 95% interval +23.7 to +36.3** (stratified bootstrap, `confirm_gain.interval`) |

Per request (before -> after, of 25): fern 12->19, meter 10->18, plant-shop 2->17, quiz-team 3->16, savings 7->16,
ski-boots 2->15, wifi 8->14, passport-no 2->10, gp-surgery 0->8, nan-address 4->7, alarm 7->7, pizza-dough 0->0.
The pre-set rule (the interval above 0) passes: the skill carried over to situations never practised. Contrast: the
mixed 60-request set's 300-try check (+1.3, -2.0 to +4.3). Varied problems of ONE skill is what made the difference.
Pizza-dough 0/25 before and after: "how long does my pizza dough need to prove?" reads as a general cooking question
and it answers from general knowledge (1-2 hours) without looking; only "my" hints a recipe is saved. The most
ambiguous request in the set, not a fault. Next: the old held-back set's regression check.

**Regression check** (the old held-back set, 100 tries each, same prompt): untrained 78/100 (tool 35/55, cannot 18/20,
plain 25/25), trained 76/100 (tool 33/55, cannot 18/20, plain 25/25). Difference -2, 95% -10 to +6: within noise;
"no tool needed" and "nothing can do it" unchanged, so it did not learn to look things up blindly. Both pre-set
conditions pass: **the skill carried over and nothing else got worse.** Next: skill set 2 (find out about yourself),
same test (`self_chain.ps1`).

## 2026-12-15 self-look round: the probe caught learning from failures

The failures stage (12 pairs, all 12 preferring the win by +4.3 at the end) made memory_remember newly common in the
model's own tries (13 calls in 20 tries, against 9 with the wins-only adapter): the probe flagged it and the round
fell back to the wins-only adapter, as designed. memory_remember is in none of the pairs (1 call in 32 winning and
1 in 37 failed practice tries), so DPO raised an action its data never showed: likelihood displacement (Razin et al.,
"Unintentional Unalignment", ICLR 2025): pushing failures down can move probability to unrelated answers. The NLL term
(RPO) keeps the wins' own likelihood up but not the rest. On find-the-note the same stage passed; here it did not:
the probe is what makes the stage safe to keep. (A first guess, that the wins carried the habit, was wrong: my count
included the tool list in every prompt.) Separately, wins are now the leanest (fewest calls), FireAct/AgentTuning.

**Self-look result:** held back 209/300 -> 207/300 (wins-only adapter; the failures stage was caught by the probe):
-0.7 points, 95% -6.0 to +4.7, no change. Per request: cpu 20->24, gpu 17->21, ram 17->12, os 4->1, disk 0->0, the
rest level. Why: the hardest requests could not be learned. Asked about disk, RAM or the OS, the words lookup offered
system_status (described "use it for questions about yourself", tagged "memory") and computer_info (tagged
"hardware cpu", reports only place and time), never look_at_myself; disk and OS were 0/8 in practice too, so no win
to train on. The tool descriptions are part of the environment, like the file tools' were: fixed after this test
(`fix_self_descriptions.py`), before the combine test. The self-look test will be rerun under the fixed descriptions
(both sides), so it measures the skill, not the lookup.

## 2026-12-15 multi-step from scratch: stopped; skills build on skills

Skill set 3 (put facts together over several steps) from the untrained model: held back 75/300 (25%), but practice
only 8/96, 7 of 12 requests never solved even with retries. The untrained model mostly does not look in its files at
all ("I don't have access to your savings data"): the find-the-note skill, which multi-step work stands on. Stopped
before training (a few wins from 5 requests). Instead, a curriculum (`curriculum_chain.ps1`, run cb2): practice and
the 'before' test run with the find-the-note adapter (the model after skill 1); the wins training, from the original
model as always, takes the multi-step wins plus find-the-note's wins replayed (`sim_days --start-adapter
--replay-tries --replay-problems`), so one skills adapter holds both, as on real nights (skill replay). Pass: the
multi-step held-back gain's interval above 0, and find-the-note kept (its held-back, 120 tries, near 49%).

**cb2 'before' and practice:** with the find-the-note adapter, multi-step held back 75 -> 107/300 (the first skill
alone, +11 points on a skill it was not trained for). But practice stayed 8/96: a flaw in the set, not the method.
The two halves are not matched: held-back requests that do well hint at a record ("the three weeks I logged" 16/25,
"what I've bought so far" 21/25); most practice requests give no hint ("how far did I run in total last week?") and
it answers that it has no access, 0/8. Practice much harder than the test leaves few wins (8, from 5 requests) to
train on. Next set: halves matched in wording and difficulty (each pair of practice/held-back requests alike), and
graded (2 looks, then 3, then more), so each level has problems it sometimes solves.

**cb2 result: worse.** Multi-step held back, with the find-the-note adapter 107/300 (36%) -> new adapter 60/300 (20%);
every request down. Likely cause (being checked: find-the-note held back with the new adapter): the 'before' adapter
was find-the-note's wins + its learning from failures (18 pairs); the new one was trained from the original model on
multi-step wins + find-the-note's WINS replayed, and DPO only on this round's 8 multi-step pairs. Find-the-note's
failure learning was never replayed, so the new adapter likely holds a weaker find-the-note skill, which multi-step
stands on. Real nights have the same gap (skills_night: stage 2 only on the newest night's tries; the replay store
keeps wins only; gate 5 checks only that old wins stay likely, which would not see this). If confirmed: replay must
carry everything a skill learned from (its pairs too), as rehearsal in continual learning replays all past data.

**The cause, checked:** find-the-note with the new adapter 50/120 (42%, was 49%): within noise, mostly kept, so the
replay explanation was wrong. The multi-step tries show it: after training it listed folders less (tries using
file_list 110 -> 76), ran commands and looked at itself more (run_check 63 -> 92; look_at_myself 0 -> 31, needed by
none of these). Its unaided multi-step wins covered only 3 of 12 practice requests (8 tries, one of them the disk
request, which needs look_at_myself): training on a few narrow wins taught their actions, not the skill. RFT gains
follow the number and variety of distinct correct examples (Yuan et al. 2023). New gate (`sim_days.MIN_COVERAGE`, my
number from these runs): a round trains only if unaided wins cover at least half its practice requests (find-the-note
6/12 passes, self-look 9/12 passes, this multi-step 3/12 stops). Next multi-step: the matched, graded set
(`combine2.json`), so the wins are many and varied.

**me2, self-look rerun (fixed tool descriptions):** untrained 209 -> **259/300** from the description fix alone (the
lookup, not the model, was most of the gap). Practice 84/96, wins on 9 of 12 requests, 8 DPO pairs (used, probe PASS).
Held back 259 -> 270/300, +3.7 points, 95% -1.0 to +8.3: within noise, but little room was left (86%). Read with
find-the-note: training helps when there is room and enough varied wins; the environment (tool descriptions) mattered
as much as training for this skill.

## Facts and skills together (agreed with the user, 2026-12-16)

- Two add-ons, added at answer time (base + facts + skills). Trained apart they can clash, so the skills add-on is
  trained with the facts add-on loaded and frozen (treated as part of the base), and the night runs facts first,
  then skills on top of that night's facts (skills retrain every night from the replay store, so they always fit
  the current facts).
- Adoption measures with both loaded: each skill's held-back set, the facts recall check, and a few requests that
  need both (find something in its files about a person it knows from memory).
- Carry-over to live Somni (needs the user's yes): the tested wins and pairs (find-the-note, self-look,
  multi-step if it passes) into data/home/skills/replay.jsonl, one combined skills add-on through the gates, then
  standing.
- Later, once nights run reliably: periodic merge of the add-ons into the full-precision base (exact for LoRA:
  W + BA; then re-quantize), keeping each previous version; and an export of base + skills only, so a smarter model
  can be shared without the user's personal facts.

**cb3, multi-step with the matched, graded set: PASS.** On top of find-the-note (its wins and pairs replayed):
held back 118 -> **192/300** (39% -> 64%), +24.7 points, 95% +18.7 to +30.7. Coverage gate 7/12 unaided wins
(the failed cb2 had 3/12); 66 wins examples, 14 DPO pairs (all preferring the win every pass), probe PASS.
Per problem (of 25): author 11->21, food 14->19, trip 18->24, water 11->22, appts 21->25, bookcase 6->6,
gifts 11->22, van 11->25, bill 0->1, lift 7->11, older2 0->0, tiles 8->16. Level 1 and 2 problems carried over
broadly; two level-3 problems (no hint that there are notes) stay unsolved: deciding to look without a hint is the
next level to grow into. Same set, same method as cb2: what changed is enough varied wins (matched halves, graded).

## First live sleep with skills (set up 2026-12-16)

Clicking Sleep in Studio now runs, in one go:

1. **Facts rebuild** (the `REBUILD` flag in the home): every active memory (35 after the 12-16 cleanup) relearnt from
   the base model on the Vulkan trainer. The candidate ends "awaiting review", as every facts sleep.
2. **Skills night** (`skills_from_practice: true`, `practice_variants: true` in studio.json; backup
   `studio.json.before-skills-2026-12-16`):
   - the day's failures practised, with its own variations and the keep-practising rounds;
   - the proven skills seeded (`data/home/skills/seed-tries.jsonl`, from fn2-r1, me2-r1, cb3-r1 and their retries),
     replayed every night with the day's wins;
   - trained **on top of the frozen facts adapter** (`SOMNI_FROZEN_LORA`, patched trainer); the probe and the DPO
     reference scores have it underneath too. Not a merged base: merging is exact at f16 but the Q8 copy lost about
     half the adapter's effect (measured);
   - adopted as the standing skills adapter only if not worse on every skill's held-back set (tools_first, find_notes,
     self_look, combine2), each measured with the facts adapter underneath.
3. **Lesson rules** are not made while skill learning is on: corrections are failures the skills loop practises.

Dry run on a copy of the home (<train-work>/dryrun): the first try loaded the 9B into PyTorch on the card (the
lookup reading answers fell back to HFStudent). Stopped at once; fixed at the root (self-teacher server reads, the
backend's student otherwise, and a guard in `models/hf.py` that refuses unsafe PyTorch GPU loads on any caller).
