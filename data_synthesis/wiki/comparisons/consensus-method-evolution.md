---
title: The five versions of the consensus method, and what each change bought
type: comparison
tags: [consensus, ref-free, future-sampling, ambiguity, results, method-history, oracle]
sources:
  - ../experiments/2026-06-consensus-axis5-vs-futures200.md
  - ../experiments/2026-09-ambiguity-fsetv2-40k.md
  - ../experiments/2026-09-source-only-boundary-50cases.md
  - ../experiments/2026-09-suffix-icl-v3-50cases.md
  - ../experiments/2026-09-oracle-and-probe-pilots.md
  - ../experiments/2026-09-v3json-oracle-probe-35k.md
  - ../codes/gigaspeech/future_sampling/scripts/topk/run_topk5_25k_futures200_half.sbatch
  - ../codes/gigaspeech/future_sampling/_run_J_40k_common.sh
  - scripts/submit_v3json_35k.sh
  - /home/haolingp/submit35k.sh
created: 2026-09-10
updated: 2026-12-20
---

# The five versions of the consensus method, and what each change bought

> **Since October (note 2026-12-20).** This lineage ends with the 2026-09 data. Later method steps: design v3 (2026-10-10,
> timing a fixed reference, [[2026-10-ambiguity-sampler-v3]]), the cross-sentence timing fix (2026-11-17) and sentence-end
> completion plus a padded last clip (2026-12-17, NoXCp); see [[timing-pipeline]] and [[consensus-timing]].

[[consensus-timing]] has been revised four times since the first production run. This page is
the lineage: what each version is, why it was built, and what it bought, with every number at all
four latencies. Trained numbers are [[acl-6060]] dev and [[simul-tst-common]], longform, en→zh,
BLEU / XCOMET-XL / LongYAAL(CU) ms; rank by COMET ([[comet-vs-bleu-ranking]]).

**Constants across all five.** Same source manifest for every generation
(`/data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv`;
v1 read the sibling `manifest/…_subsentence_ref.tsv` variant of the same case-restored, ASR-filtered
GigaSpeech-XL text with the frozen whole-document LLM reference) — this matters because a newer
Qwen-ASR regresses trained eval by 4–6 BLEU regardless of timing method
([[2026-06-qwenasr-asr-regression-periodfix]]). Same post-processing (SEGALE → MetricX QE-MAX ≤ 3.0
→ length 0.7–1.5 → convert → LoRA on [[qwen3-omni]]), 12,500 training rows for v2–v5 (v1: 12,764),
same strict-intersection commit rule, same [[infinisst-omni]] agent and eval chain.

**Naming caution.** `35k` / `40k` in run and checkpoint names are the size of the *timed pool*,
not the training size: `v3json-boundary-35k` 12,500 rows; `ambiguity-40k-…-n12500-seed42` 12,500;
`ambiguity-40k` full pool 17,306 (scores lower: 37.05 / 45.69 / 47.16 / 47.81); `top5-axis5`
12,500; `topk5` (futures200) 12,764. The "Consensus-40" column below is the n12500-seed42 checkpoint.

## Lineage at a glance

| | **v1 futures-200** | **v2 five-axis** | **v3 ambiguity-ICL** | **v4 sentence boundary** | **v5 oracle + sampled probe** |
|---|---|---|---|---|---|
| checkpoint / run | `consensus-topk5` | `consensus-top5-axis5` (J_40k) | `ambiguity-…-fsetv2-…-40k-r1-20260831`, n12500 seed42 | `v3json-boundary-q38-gemma-q36-strict-35k-20260908` | `v3json-oracle-probe-35k-20260912` (done 2026-09-13) |
| when | 2026-05/06 | 2026-06 | 2026-08-31 → 09-06 | 2026-09-08 → 09-11 | 2026-09-12 → 09-13 (done) |
| futures per step | **200** undirected (100 + 100, two base models) | **20** directed: 5 axes × 4 | **20 per sampler** = 10 plausible + 10 contrastive, planned jointly; ≤ 40 raw | same, but fewer survive (v3 prompt allows < 10 per group; ~13.5 raw/step) | same **+ 1 oracle voter** (true continuation) |
| samplers | base `google/gemma-4-E2B` + `Qwen3-4B-Base` | instruct `gemma-4-E2B-it` + `Qwen3-30B-A3B-Instruct-2507` (targeted prefill with an axis hint) | instruct `gemma-4-E2B-it` + `Qwen3.8-27B-FP8` | same | same |
| sampler prompt | plain continuation sampling | per-axis instruction prepended | `future_set_v2_two_groups`, generic ambiguity prompt | `future_set_v3_suffix_icl`: 5 in-context ambiguity demos, literal-suffix fit, vLLM JSON-schema output | same |
| probe / translator | `Qwen3-30B-A3B-Instruct-2507-FP8`, greedy | same | `Qwen3.6-35B-A3B-FP8`, greedy | same | same model, **T 0.6 / top-p 0.95 / top-k 20** |
| sampler context | observed source + committed zh | same | same (current `src_text_full` unit) | **source only**, window anchored at the current sentence | same |
| sentence end | none | none | none | **skip futures, complete the sentence directly**, conservative boundary, punctuation matched to source | same |
| commit gate | intersection, top-k 5 | intersection, top-k 5 (`min_voters_ratio` 0.75 in the shared script vs 1.0 in the wiki — unresolved) | `min_voters_ratio` **1.0**, top-k 6, min horizon 2 | same | same, oracle counted in `num_futures` |
| candidate filter | none | none | prefix-repeat reject, per-model/group dedupe (opening word ≤ 1, Jaccard ≥ 0.65), prefix normalization | same | same |
| training rows | 12,764 | 12,500 | 12,500 | 12,500 (+ turn-end loss fix w0.5) | 12,500 (+ fix) |
| **ACL BLEU** 960/1920/2880/3840 | 32.44 / 35.21 / 34.73 / 37.42 | 34.91 / 39.61 / 40.12 / 40.14 | 40.78 / 47.41 / 48.48 / 48.42 | **45.03** / 46.75 / **48.95** / 48.40 | not recorded on this page (corpus-BLEU lead over Hibiki / word-align: [[2026-09-bleu-xcomet-gap-analysis]]) |
| **ACL XCOMET** | .7773 / .7965 / .7986 / .8059 | .7867 / **.8083** / **.8117** / **.8174** | .7671 / .7906 / .8027 / .7987 | **.7930** / .8005 / .8055 / .8091 | .7901 / .8003 / .8070 / .8086 (trained at w0.2; [[2026-09-trained-model-significance]]) |
| **ACL LongYAAL ms** | 1319 / 1883 / 2378 / 2855 | 1461 / 2176 / 2745 / 3107 | 1431 / 2126 / 2756 / 3243 | 2182 / 2438 / 2796 / 3289 | not recorded on this page |
| **Simul-tst BLEU** | — | 27.5 / 32.1 / 34.1 / 34.2 | 23.92 / 31.80 / 39.87 / 42.20 (loops; w0.2 fix: 42.70 / 44.88 / 45.86 / 45.42) | 43.09 / 46.09 / 46.09 / 45.25 | not recorded on this page |
| **Simul-tst XCOMET** | — | .831 / .859 / .867 / **.872** | .8000 / .8280 / .8303 / .8455 (w0.2: .8566 / .8614 / .8633 / .8646) | .8587 / .8664 / .8667 / .8589 | .8575 / .8700 / .8678 / .8715 (w0.2; [[2026-09-trained-model-significance]]) |

Reference-based hibiki for scale (stock): ACL 43.02 / 45.70 / 46.25 / 46.76 BLEU, .7800 / .8122 /
.8139 / .8202 XCOMET; Simul-tst 38.32 / 40.36 / 40.82 / 41.05, .8376 / .8608 / .8655 / .8691.

## Change 0 — v1 futures-200 → v2 five-axis ([[2026-06-consensus-axis5-vs-futures200]])

v1 asked two *base* models to free-sample 200 continuations per step (100 each, 20 future
tokens, `run_topk5_25k_futures200_half.sbatch`, Siqi's pipeline) and committed the top-k-5
intersection. v2 replaced free sampling with **directed** sampling: two *instruction-tuned* models
each produce ~4 futures under each of five explicit instructions about *how* the sentence may
continue (`sample_source_futures_targeted_prefill`, `--use-targeted-instruct-sampling`):

1. **subject_continues** — the current subject stays in focus; diversity comes from different
   actions, predicates or outcomes for that entity. No new actor, no scene shift.
2. **named_actor_enters** — a new *named* entity (person, role, organisation, place) becomes the
   grammatical subject of the next clause; vague placeholders ("a shadow", "someone") are banned.
3. **time_pivot** — the continuation moves to another time frame (flash-forward, flashback,
   habitual), with explicit temporal phrasing.
4. **direct_speech** — quoted speech or a speech-act report, with a speech verb.
5. **factual_aside** — a factual, technical or numerical aside (date, measurement, cited document);
   reads like a footnote, not narrative.

Axes 2–5 replaced a single generic "focus shifts" axis after both samplers collapsed onto the same
literary cliché ("in the corner, a shadow…"). **Result:** BLEU +2.5 / +4.4 / +5.4 / +2.7 and COMET
+.009 / +.012 / +.013 / +.012 with ten times fewer futures; v2 at seg1920 already beats v1's best
point (seg3840) ~680 ms sooner. Scaling directed futures to 100 tied v2 at higher cost; loosening
the gate to a 0.75 majority (`top5-axis5-sv`) was worse (.812 vs .817 COMET @3840). Lever:
*where the diversity comes from*, not how much is sampled or how loosely it is committed.

Between v2 and v3 a whole line of attempts to close the ~7 BLEU gap to hibiki closed negative and
is **not** part of the lineage: LLM post-edit ([[2026-06-consensus-post-edit-bleu]]), anchor-and-
veto ([[2026-07-anchor-smoke500-sweep]]), best-of-N reference selection ([[2026-07-refsel-bestof5]]),
present-rank ([[2026-07-present-rank-winner]]), present-propose gate ([[2026-07-present-propose-gate]]).
The forensics that motivated v3 are in [[2026-07-consensus-register-forensics]].

## Change 1 — v2 five-axis → v3 ambiguity-ICL ([[2026-09-ambiguity-fsetv2-40k]])

Six things moved at once:

| item | before | after |
|---|---|---|
| how futures are produced | 5 hand-written narrative axes × ~4 = 20 directed | generic [[ambiguity-future-set]] prompt: **10 plausible + 10 contrastive** per model, planned jointly, with in-context guidance on lexical / syntactic / referential / discourse / attachment ambiguity |
| samplers | `gemma-4-E2B-it` + `Qwen3-30B-A3B-Instruct-2507` | `gemma-4-E2B-it` + **`Qwen3.8-27B-FP8`** |
| probe / translator | Qwen3-30B-A3B-Instruct-2507 | **Qwen3.6-35B-A3B-FP8** |
| candidate filter | none | `repeats_observed_prefix` reject, per-model/mode dedupe (opening word ≤ 1, Jaccard ≥ 0.65), prefix normalization |
| top-k / horizon | 5 | 6, min horizon 2, future window = 1 sentence unit |
| commit gate | strict intersection | unchanged (`min_voters_ratio=1.0`) |

**Result: BLEU up 6–8, COMET down ~0.02.**

| metric | seg960 | seg1920 | seg2880 | seg3840 |
|---|---|---|---|---|
| BLEU `top5-axis5` | 34.91 | 39.61 | 40.12 | 40.14 |
| BLEU `Consensus-40` | 40.78 | 47.41 | 48.48 | 48.42 |
| COMET `top5-axis5` | .7867 | .8083 | .8117 | **.8174** |
| COMET `Consensus-40` | .7671 | .7906 | .8027 | .7987 |

**Reading.** The lever is the **contrastive** half of the future set. Twenty same-direction futures
agree easily; requiring a token to survive both a plausible continuation and a deliberately opposed
one is a much harder gate, so what does get committed is genuinely unambiguous. BLEU up with COMET
down is the signature of more literal, surface-faithful output. The five axes were a hand-written
answer to "what could come next"; v3 replaced them with a model-generated answer to the same
question. **No ablation isolates which of the six changes did it.** This run also falsified the
earlier "the BLEU gap is structural" claim: the gap closed while staying ref-free and future-blind;
only the narrower "not recoverable post hoc" survives.

## Change 2 — v3 ambiguity-ICL → v4 sentence boundary ([[2026-09-source-only-boundary-50cases]], [[2026-09-suffix-icl-v3-50cases]])

Only two families of timing flags (`scripts/submit_v3json_35k.sh`, `EXTRA_DECODER_ARGS`):

```
A. sentence boundaries
   --targeted-sampler-context source-only
   --future-source-window-mode sentence-anchor
   --sentence-end-completion
   --sentence-end-boundary-mode conservative
   --sentence-end-punctuation match-source
B. prompt + output format
   --targeted-prompt-version future_set_v3_suffix_icl   (5 ambiguity ICL examples + JSON schema)
```

A: the sampler sees only the observed English of the *current sentence* (no committed Chinese),
and when the source sentence ends the timing step skips future sampling and asks the translator to
complete the sentence directly, closing it with the punctuation the source used. B: the v3 prompt
treats the prefix as immutable speech to continue, demands literal suffix fit, shows five worked
ambiguity examples, allows fewer than 10 per group instead of padding, and is requested as a vLLM
JSON schema after the text format crashed the parser on short prefixes. The `resolves` field
(`--contrastive-notes`) was piloted but is **not** in the 35k run.

Synthesis-level, same 50 cases (char-BLEU / word LAAL, not downstream):

| arm | mean char-BLEU | mean word LAAL |
|---|---|---|
| baseline (v2 prompt, no boundary) | 45.02 | 7.33 |
| sentence boundary only (v2 prompt) | **46.95** | 6.23 |
| v3 text format | 44.88 | 5.62 |
| **v3 + JSON schema** (shipped) | 45.73 | **5.38** |

**Downstream: COMET comes back, at all four latencies.**

| metric | seg960 | seg1920 | seg2880 | seg3840 |
|---|---|---|---|---|
| BLEU `Consensus-40` | 40.78 | 47.41 | 48.48 | 48.42 |
| BLEU 35k | **45.03** | 46.75 | 48.95 | 48.40 |
| COMET `Consensus-40` | .7671 | .7906 | .8027 | .7987 |
| COMET 35k | **.7930** | **.8005** | **.8055** | **.8091** |

**Reading.** The boundary flags fix a structural defect, not a tuning knob. Diagnostic case
`AUD0000000003_1015`: the old sampler window reset mid-sentence, so the model invented a phrase the
source never contained; anchoring the window to the sentence and completing at its end makes it
close cleanly — **24.15 → 66.02 char-BLEU on that case alone**. An invented continuation is a
*semantic* error, which BLEU barely punishes and COMET punishes hard, so removing it is exactly
where COMET was hiding. LAAL also falls 7.33 → 5.38: the gain is not bought with extra waiting.

## Change 3 — v4 sentence boundary → v5 oracle vote + sampled probe ([[oracle-future-vote]]; done, adopted 2026-09-28)

Two more opt-in flags on the unchanged v4 configuration:

```
--oracle-future-vote                                        (true source continuation = future N+1)
--probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20 (probe distribution no longer greedy)
```

*Why:* (A) Haoling's concern that a sampled future set can miss the reading that would have
blocked an early commit (the `_1015` 飞 case) — adding the actual continuation as one more voter
makes the set span it, and under the strict gate it can only veto, never inject. (B) The mentor's
position that a greedy translator repeats itself; the production inference sampling setting was
copied to the synthesis probe.

*What the pilots measured before launch* ([[2026-09-oracle-and-probe-pilots]]): the oracle would
have vetoed **5 of 2,141 committed steps (0.23 %)**; the probe change on 500 rows moved char-BLEU by
**−0.03 (95 % CI −0.54 … +0.49)** with **zero repetition in either arm**. Both are null at synthesis
level; the 35k run ([[2026-09-v3json-oracle-probe-35k]]) tests whether anything survives training.
*Outcome (added 2026-12-20):* the run finished 2026-09-13 and was trained at w0.2 and evaluated; XCOMET is in the v5 column
of the table above (ACL .7901 / .8003 / .8070 / .8086, Simul-tst .8575 / .8700 / .8678 / .8715; against v4: ACL within .003
at every chunk size; Simul-tst .001 lower at 960, .001 higher at 2880, .004 and .013 higher at 1920 and 3840; no paired test
against v4 was run). The v4 column was trained at w0.5, the v5 checkpoint at w0.2, so the comparison is not clean on the
turn-end weight. The two flags are confounded with each other.

## Three caveats that belong next to these numbers

1. **The v4 column also carries the [[megatron-swift]] turn-end loss fix**, so it mixes two
   variables. Side evidence separates them: the same fix applied to the `Consensus-40` corpus alone
   (matched-12,500 + `empty_turn_end_w0.5`) *wrecks* ACL — seg960 40.78 → 28.81 BLEU with 40 % of
   the output missing — while the 35k corpus is unaffected. The inference is that the timing change
   carries the gain and additionally makes the corpus robust to the loss fix. That is an inference,
   not a verified result. v5 inherits the same fix (but at w0.2, the v4 column at w0.5; see the outcome note under Change 3).
2. **COMET has not fully returned to `top5-axis5`.** At seg1920/2880/3840 the June checkpoint is
   still ahead by .006–.008 on ACL (.0078 / .0062 / .0083; corrected 2026-12-20, the page said .008–.013). Since [[comet-vs-bleu-ranking]] says rank by COMET, the honest framing
   is: three revisions bought **+8 BLEU** and still owe **.008 COMET** against the old COMET leader.
3. **The shipped v3-JSON arm is 1.2 char-BLEU *below* the boundary-only arm** (45.73 vs 46.95).
   It was chosen for committing earliest (LAAL 5.38 vs 6.23) — a deliberate quality-for-latency
   trade, not a pure improvement. Also: identical configs timed twice agree on only 2/10
   predictions (probe logprob jitter), so 50-case differences of ~1 BLEU are inside noise.

## Where `v3json-boundary` (v4) actually ranks (2026-09-11)

Against all 14 evaluated configurations, the table marks it first in **5 of 16** metric × test-set × latency
cells (corrected 2026-12-20: the page said "4 of 16, every one at seg960", which its own table contradicts; the ranking
itself is a 2026-09-11 snapshot not reproduced elsewhere in the wiki). Three of the five are at seg960 (both XCOMET cells and
ACL BLEU); the others are ACL BLEU at seg2880 and Simul-tst BLEU at seg1920:

| | seg960 | seg1920 | seg2880 | seg3840 |
|---|---|---|---|---|
| ACL longform BLEU | **1st** | 2nd | **1st** | 4th |
| ACL XCOMET | **1st** | 4th | 3rd | 4th |
| Simul-tst BLEU | 2nd | **1st** | 2nd | **6th** |
| Simul-tst XCOMET | **1st** | 2nd | 3rd | **7th** |

It owns the low-latency regime and fades above it. On ACL, from seg1920 up, **hibiki leads XCOMET**
(.8122 / .8139 / .8202 vs .8005 / .8055 / .8091); on Simul-tst it leads only at seg3840 (.8691 vs .8589; corrected
2026-12-20 from ".8724" and "both test sets from seg1920", which the stock-hibiki row above contradicts), and `top5-axis5` is still second
on ACL XCOMET. Since [[comet-vs-bleu-ranking]] says rank by COMET, "best model" is defensible only
at low latency. Part of the seg3840 drop is one talk looping ×176 (worth ≈ 0.95 corpus BLEU — see
[[2026-09-train-test-horizon-gap]]); the rest is other models catching up. Its seg3840 arm is also
**not clean on Simul-tst**: 2–3 of 27 talks loop at every segment size, against 0 of 5 on ACL.

## What the v5 BLEU lead is made of (2026-09-23)
Three follow-ups on the v4/v5 lead over the reference-based baselines: the gap is grammar-character style, not meaning
([[2026-09-bleu-xcomet-gap-analysis]]); the Qwen3.6 translator explains ≤ 1 BLEU of it
([[2026-09-hibiki-qwen36-translator-control]]); the corpus slice explains 2.6–4 BLEU of the word-align gap only
([[2026-09-wordalign-matched-utterances]]). Data-level scores in [[2026-09-training-data-xcomet-scoring]].

## Related
- [[scoreboard]], [[chunk-bleu-streamlaal-scoreboard]], [[comet-vs-bleu-ranking]],
  [[consensus-timing]], [[ambiguity-future-set]], [[oracle-future-vote]], [[megatron-swift]],
  [[acl-6060]], [[simul-tst-common]], [[2026-09-v3json-oracle-probe-35k]]
