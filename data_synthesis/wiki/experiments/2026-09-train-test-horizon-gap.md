---
title: Why repetition survives the turn-end fix — the train/test horizon gap
type: experiment
tags: [training, inference, repetition, distribution-shift, diagnosis, consensus, hibiki]
sources:
  - /data/group_data/li_lab/haolingp/manifest/train_xl_case_robust_asr_filtered_frozen_llm_reference_subsentence_ref.tsv
  - /data/group_data/li_lab/siqiouya/datasets/gigaspeech/manifests/train_s_zh-consensus-*.jsonl
  - scripts/infer/infinisst_omni.py (trim logic at :362-365)
  - scripts/infer/infer_slurm_simultst.sh
  - ckpts/infinisst-omni/*/evaluation/*/en-zh/seg*/instances.log (delays arrays)
created: 2026-09-11
updated: 2026-12-20
---

# Why repetition survives the turn-end fix — the train/test horizon gap

**Question.** The [[megatron-swift]] empty-turn loss fix is in, and the `v3json-boundary` timing
adds sentence-boundary flags that shorten the targets. Both should have removed degenerate
repetition. Residual loops remain. Is the cause the synthesis data or the training?

**Answer. Neither.** Both are clean, measured directly. What is left is a **horizon mismatch**:
every training row is at most **30 turns over ≤28.8 s of audio**, while evaluation runs
**88–1481 steps over 3.6–23.7 minutes**. The KV-cache trim at `infinisst_omni.py:362` fires at
step 60 — a regime **no training row ever reached**.

## The data side is not the cause

Per-turn census over the assistant turns of each manifest:

| dataset | rows | non-empty turns | mean chars | p95 | **max** | turn-internal repeats | adjacent-turn duplicates | whole-row degenerate |
|---|---|---|---|---|---|---|---|---|
| v2 `ambiguity` (n12500) | 12,500 | 65,351 | 20.0 | 47 | **175** | 7 | 1 | **0** |
| v4 `v3json-boundary` | 12,500 | 66,707 | 19.5 | 46 | **117** | 7 | 3 | **0** |
| hibiki | 12,872 | 72,069 | 19.9 | 49 | 193 | 6 | 0 | 0 |
| EAST-even | 12,500 | 47,489 | 11.8 | 33 | 96 | 6 | 7 | 1 |

The boundary flags did what they were meant to — longest target turn **175 → 117 chars** — but
degenerate repetition was already absent from *both* versions (7 turns in 65k, 0 whole-row).
**Sentence boundaries cannot have fixed the loops because there was nothing in the data to fix.**

Target emission **rate** also matches the test set, so the data does not teach over-generation:

| | target chars per audio-second |
|---|---|
| v2 ambiguity | 4.35 |
| v4 v3json | 4.37 |
| hibiki | 4.43 |
| EAST-even | 4.22 |
| **[[simul-tst-common]] reference** | **4.37** (p50 4.22) |

## The horizon mismatch

`src_trajectory` in the source manifest, and therefore the turn count of every derived training
row, is hard-capped:

```
src_trajectory length:  min=1  max=30  rows>30 = 0
tail:  27:2319  28:2928  29:3453  30:3453        <- piles up at the ceiling
n_frames duration:  median 25.9 s   p95 28.8 s   max 28.8 s
```

Against that, Simul-tst-COMMON is 27 talks, median **7.9 min**, max **23.7 min** (talk 24),
4.91 h total:

| | training | evaluation |
|---|---|---|
| audio per sequence | **≤ 28.8 s** (median 25.9 s) | **3.6 – 23.7 min** |
| steps (training: turns; evaluation: decode steps) | **≤ 30** (p50 4, p90 15) | **88–371** @seg3840, **223–1481** @seg960 |
| KV-cache trims seen | **0** (trim fires at step 60) | 1–24 per talk |

Chunk duration is a second, independent mismatch. Training chunks are **~5.4 s** for
consensus/hibiki (sampled over 300 rows: v2 5543 ms, v4 5359 ms, hibiki 5551 ms) against test
segment sizes of 960/1920/2880/3840 ms — the closest tested size is 1.4× smaller and seg960 is
5.7× smaller. EAST-even is the exception at **2626 ms**, with its `multiplier` field concentrated
on 1 and 2 (67 % of rows) rather than spread over 1–12. Whether `multiplier` is literally a count
of 960 ms base chunks is **not verified**; if it is, only 4 of its 12 values correspond to a tested
segment size.

> **Correction (note 2026-12-20):** it is. The converter draws a per-row multiplier uniformly from 1–12 and cuts the clips
> at `CHUNK_SAMPLES * multiplier` with `CHUNK_SAMPLES = 15360` (960 ms at 16 kHz)
> (`archive/refactor_2026-09-13/scripts/train/convert2swift_consensus.py:20, 85-86`). So the "~5.4 s" above is an average over
> rows whose chunk is 0.96–11.5 s, and about a third of the rows (4,278 of 12,500 in consensus_v5, 4,552 in even_mix, see
> [[2026-09-even-mix-stall-profiling]], low-priority list) use exactly a tested size. "No tested segment size matches" in
> implication 3 below is therefore too strong.

## Two repetition modes, and the fix only kills one

Loop onset located from the per-character `delays` array in `instances.log` (Simul-tst):

| | mode ① opening runaway | mode ② long-horizon runaway |
|---|---|---|
| onset character | **0** | 79–97 % of the reference |
| onset step | 1–5 | 69–365 |
| onset time | **2.9–9.6 s** | 265–1402 s |
| worst repeat | ×1250 – **8526** | ×24 – 176 |
| no-fix | present | present |
| `w0.5` / `w0.2` / `v3json` | **absent — zero cases** | **present** |

Mode ① is the [[megatron-swift]] bug: the model never learned to emit `<|im_end|>` on an empty
turn, so it starts filling the opening silence at the first decode step and never stops
(`ambiguity/no-fix` talk 10 @seg960: onset char 0, step 4, 3.8 s, ×8526). **The fix eliminates it
completely** — after the fix no loop anywhere starts at character 0.

Mode ② is a different failure. Surviving cases, all at seg3840:

| model | talk | ×N | onset / reference | talk length | audio left |
|---|---|---|---|---|---|
| v3json/w0.5 | 7 | 24 | 79 % | 5.6 min | 71 s |
| v3json/w0.5 | 24 | **176** | 89 % | 23.7 min | 177 s |
| ambiguity/w0.2 | 3 | 169 | 90 % | 19.5 min | 47 s |
| ambiguity/w0.2 | 24 | 78 | 97 % | 23.7 min | 19 s |

### Rejected: the cache trim is not the trigger

Distance in steps from the last trim to the loop onset is **1, 5, 8, 9, 18, 22, 24, 26, 27** —
scattered across the whole 0–29 window with no clustering just after a trim. And the 30 steps
before onset contain **26–30 emitting steps out of 30**, so the post-trim context is *full* of
committed Chinese, not empty. Hypothesis dropped.

### What mode ② actually looks like (talk 24, v3json @seg3840)

Not silence-filling. The model translates a clause correctly and cannot turn the page:

```
reference tail : ...谢谢你今天来。谢谢，非常感谢。        <- speaker + interviewer Q&A, not applause
before onset   : ...宇宙的道德弧线虽然漫长，但它会朝着正义弯曲。我们不能成为完全进化的、完整的人类
loop           : ，直到我们关心人权和基本尊严  ×176
```

The looped clause is a correct rendering of the speaker's actual line. Per-window emission shows
the model never pauses in the loop region and accelerates into it:

| step window | emitting steps | chars produced |
|---|---|---|
| 0–37 | 32/37 | 712 |
| 148–185 | 36/37 | 735 |
| **296–333** (onset) | **37/37** | **1073** |
| **333–370** | **37/37** | **1939** |

Training data contains **3 adjacent-turn duplicates in 66,707 turns**, so there is no supervision
anywhere for "do not repeat what you just said", and none at all for step > 30. The runaway is
self-reinforcing: once the clause is in the visible context it becomes the likeliest continuation,
and after 176 repeats it dominates the window.

## Why hibiki barely gained from the fix (+0.33 BLEU vs +11.4)

Total output = **(steps you speak on) × (chars per step)**. The fix only touches the first factor.

At `seg960`, out of 18,428 steps, the no-fix models emit on:

| model | emitting steps | chars/step (mean) | p50 | p90 | steps ≥25 chars | share of output from those steps | hyp/ref |
|---|---|---|---|---|---|---|---|
| consensus no-fix | 15,768 | **8.2** | 6 | **20** | **9.8 %** | **36.4 %** | **1.60** |
| hibiki no-fix | 15,291 | **5.5** | 5 | 11 | 0.1 % | 0.6 % | **1.04** |
| EAST-even no-fix | 15,462 | 5.4 | 5 | 9 | 0.0 % | 0.0 % | 1.03 |

All three fail the *first* factor identically (83–86 % of steps speaking). The typical step is also
nearly identical (p50 6 vs 5). The whole 1.60-vs-1.04 difference sits in a **fat tail**: consensus
uses 9.8 % of its steps to produce 36.4 % of its output. Most of those steps are hitting the
generation cap — 1,490 steps emit ≥30 chars but only 26 emit ≥40, a wall at the
`--max-new-tokens 30` boundary, i.e. **9.4 % of consensus steps were cut off mid-flow** against
0.05 % for hibiki.

Counterfactual, capping every step at 12 chars (hibiki's p90): consensus **1.60 → 1.22**, hibiki
1.04 → 1.01, EAST-even 1.03 → 1.02. So the tail accounts for about two thirds of consensus's
overshoot and the residual 1.22 is the not-waiting.

**hibiki was never broken, so the fix had nothing to repair.** Its ratio went 1.04 → 0.97.

On every training-data statistic hibiki and consensus are the same — 19.9 vs 20.0 chars per
non-empty turn, 4.43 vs 4.35 chars per audio-second, 5551 vs 5543 ms chunks, 19.3 % vs 23.0 %
empty turns. The per-step commit difference is therefore **not** in the surface statistics; the
available explanation is what the targets are anchored to — hibiki's are word-aligned slices of a
reference translation, so a turn covers only the words just heard, while [[consensus-timing]]
targets are whatever the unanimity gate releases, which is "hold until certain, then commit a
block". **This is convergent inference, not an isolated experiment.**

## Negative latency is the opposite failure, not this one

`ambiguity/w0.5` on [[acl-6060]] posts LongYAAL **−3011** @seg1920 and **−3570** @seg2880. That is
not repetition — hyp/ref there is **0.66 / 0.84**, per-talk 1386/3532, 1629/2631, 1865/3579 chars.
The model goes silent for half the talk and mwerSegmenter cannot align a hypothesis a third too
short. Those cells contain **zero loops**, so a loop-based health check calls them clean; only the
length ratio catches it. The cause is the brake over-engaging on continuous speech — wait rate
**76.4 %** on ACL. The 38,397 ms figure for `w0.2` @seg1920 *is* mode ② (×474 on one talk).

## Severity must be read against the denominator

The same "one talk loops hundreds of times" costs wildly different amounts:

| | talks | looping | worst | corpus cost |
|---|---|---|---|---|
| ACL seg1920, `w0.2` | 5 | 1 | ×474 | **−26.8 BLEU** |
| Simul-tst seg3840, `v3json` | 27 | 1 | ×176 | **−0.95 BLEU** |

Measured for the second: corpus chunk BLEU is 48.59 with all 27 talks and 49.54 without talk 24 —
dropping it would put seg3840 *above* seg2880 (49.31/49.26) instead of below. So the loop flips the
direction but does not explain the 1.44-BLEU gap to the leader at that latency; most of that is
other models catching up. `loops n/27` and `maxrep` are both insufficient as reported metrics —
what matters is what a loop *costs*, which needs a per-talk computation.

## What this implies

1. **Lengthening the training horizon is the structural fix.** Concatenating consecutive GigaSpeech
   segments into 60–120-step rows would let the model see at least one cache trim. Data-side, so
   per the working rule (shared-pipeline fairness, no method-specific fixes to the shared train / infer / eval chain) it is a mentor decision.
2. **A decode-time repetition circuit-breaker** covers what a loss weight cannot. Lives in
   `scripts/infer/`, shared with the baselines — also a mentor decision.
3. **Chunk-size coverage is worth checking** before the next sweep: training chunks are ~5.4 s and
   no tested segment size matches (corrected above: about a third of rows match).

> **Outcomes (added 2026-12-20).** (1) Long rows were tried as data: H-long gave no gain, Usil-long about Usil quality, Usil-xl no gain over Usil-long ([[2026-12-long-rows]]); an inference-side cache-length test (60/30 vs 30/15 vs 16/8 chunks) found Gemma within noise except ACL at 16/8, recommendation keep 60/30 (`cache_ablation_20261214/REPORT_cache.md`, 2026-12-15). (2) The agent-side circuit-breaker was dropped (`concepts/idea-log.md` row 2026-09-06, which cites this page). (3) A fixed multiplier of 1 was tested: it ties or wins at 960 ms and loses at 2880 / 3840 ms ([[2026-10-even-mix-method-comparison]]); since 2026-10-09 training uses multiplier 1 and evaluation 960 ms only.

## Related
- [[megatron-swift]], [[consensus-method-evolution]], [[consensus-timing]], [[simul-tst-common]],
  [[acl-6060]], [[east]], [[infinisst-omni]],
  [[comet-vs-bleu-ranking]], [[2026-09-ambiguity-fsetv2-40k]]
