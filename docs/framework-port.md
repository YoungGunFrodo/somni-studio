# What Studio changes in Somni, and what should go back into the framework

The Somni framework (`sleep-learning-ai`) has not been edited since its last commit. Studio changes how it runs
while it runs: `somni_studio/somni/sleep_entry.py` patches it at the start of each sleep, and Studio adds things
the framework does not have. Several of those patches fix real framework bugs, so the published framework is
behind what has been shown to work. This lists each one, the evidence, and whether it belongs in the framework.
Nothing here is ported yet: porting edits the framework, which needs the user's yes.

## 1. Framework bugs: port as fixes

| Patch | The bug | Evidence |
|---|---|---|
| `fair_probes` | The learning gate's cached questions often cannot be passed even with the memory in front of the model: indirect questions graded on the value's own words, and when a value's words are all in its key only an exact copy counts. | Base model with the memory in context passed 43 of 69 probes; the identity memories 0 of 8 ("Yes, Somni integrates with Home Assistant" failed). Sleep 9 with this fix passed every gate (learning 94.4%). |
| `fair_dreams` | Dreaming grades by exact match while the gates grade sentence memories by coverage, so right sentence answers count as misses and are trained back as bare values: the model learns to answer anything with a short memory value. | Always-on adapters from such nights: practice 32-36/59 against 53-55 ("What's my friend's name?" -> "Somni"). |
| `no_giveaways` | The echo filter only catches questions that repeat the whole answer; sentence values are never repeated whole, so questions that name the answer get through. | 3 of 6 questions for one memory, about a quarter across the home's sentence memories. |
| `roomy_routing` | Setting the router's threshold after training has no out-of-memory retry. | Sleep 5 trained all 352 steps and then died there. |
| `lookup_reading` | With `train_lookups` off, lists and how-tos lose their reading practice, and the new expert answers from weights instead of reading. | Sleep 3 cut the lookup-reading gate 65.6% -> 18.8%. |
| `one_model_at_a_time` | Teacher and student cached together do not fit a 16 GB card. | Dreaming ran out of VRAM (2026-11-22). |

Also a framework gap: **dreaming trains bare values**, which cut recall within one night (67.7% -> 38.7% in
sleep 8). Studio's `sentence_dreams` (2026-11-29) swaps each dream miss and dream replay for one of the
teacher's cached full-answer pairs for that memory (38 of the home's 69 memories have one). Studio's
`kept_dreams` keeps a dream round only if fresh questions on its memories are answered at least as well after
it trains as before (Google's sleep keeps a dream only when it measurably helps; per round here, not per dream,
since a trained copy per dream is too costly on one card); a worse round is undone. Both untested in a sleep:
dreaming stays off in the home config until a sleep with it on beats one without.

## 2. Hardware settings: port as options

- `fast_teacher`: an fp16 copy of the base for the teacher on GPUs without fast bf16 (about 4.7x faster on an
  RX 6800; the student, training and gates unchanged).
- `roomy_training`: training may use 80% of the card instead of 70% (a 4B model needs about 9 MB a token).

## 3. Learning improvements: port as optional features, with their evidence

- `mixed_practice`: memories practised two at a time. Questions needing two facts went 0/24 -> 24/24 on a
  simulated week, with recall and general knowledge unchanged.
- `styled_pairs`, `second_look`, `mixed_dreams`: more question styles, a second reading of each conversation,
  dreams that combine memories. Built from published methods; not measured alone.

## 4. Studio's own, not the framework's

The router for llama.cpp (the night's adapter only on Somni's own answers), the teacher (`scripts/teach.py`,
`teach_night.py`, `docs/teaching.md`), lessons from corrections (`with_lessons`), memories about other people
(`per_person`), the senses diary, and nightly practice. These are about being a home assistant, not about
sleep-learning in general.

## The teacher result, for the framework's README

Self-taught practice (training on turns the model already won) never improved tool use. A stronger teacher's
worked examples did, once they were varied: lessons in one house carried only to requests like them (blind set
-3), and the same skills in three houses with other words carried to new requests (blind set +2, practice
54 -> 58/59, real-conversation replay 16.5 -> 19.5/20). See `docs/experiments.md`, 2026-11-28.
