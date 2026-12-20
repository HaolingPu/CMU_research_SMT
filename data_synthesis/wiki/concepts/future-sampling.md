---
title: Future Sampling
type: concept
tags: [synthesis, policy]
sources:
  - ../codes/gigaspeech/future_sampling/llm_future_sampling_final.py
  - ../codes/gigaspeech/future_sampling/llm_future_sampling_core.py
  - ../codes/gigaspeech/future_sampling/LLM_FUTURE_SAMPLING_FINAL_WALKTHROUGH.md
created: 2026-06-01
updated: 2026-12-20
---

# Future Sampling

> **Superseded (note 2026-12-20):** this page describes the 2026-06 online READ/WRITE policy with an LLM judge. The current timing step writes a fixed, reviewed reference and uses futures only to decide after which chunk each token is written: [[timing-pipeline]], [[consensus-timing]]. The sampler is no longer the 2026-09 one either (see the last paragraph).
> **Code note:** `llm_future_sampling_*.py`, `consensus_decoding.py` and `scripts/{segale,minp,topk}/` are no longer on `main` (only the current consensus decoder is kept there); recover them with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/future_sampling/<path>` (README "Old code").

Online simultaneous-translation synthesis policy for [[gigaspeech]] (the successor to [[east]]'s
offline segmentation). At each ~960ms chunk: a **base** LLM samples several plausible English
continuations; an **instruct** LLM translates each; an aligner truncates to the observed-safe
prefix ([[segale-alignment]] / awesome-align); a judge scores candidates and a READ/WRITE
decision is made from consensus + direction consistency. Dual-model serving via [[vllm]] (local
base + served instruct). The paid GPT/DeepSeek sampler has a local replacement:
[[qwen35-122b-sampler]] (thinking mode; see that page for cost/scaling data). That sampler was
dropped as a 40k sampler on 2026-07-19 (status report 2026-07-26), dropped for good on 2026-10-06
(RUN_BOARD line 2542: "Qwen3.5-122B is dropped"; too many GPUs), and its weights were deleted on
2026-10-29 ([[2026-10-v3-retired]]).

Canonical impl: `../codes/gigaspeech/future_sampling/llm_future_sampling_final.py` (+ walkthrough
MD). Earlier: `llm_future_sampling_core.py`, `_v2/_v3`.

## Variants
- **b1 / b2** — longest-common-prefix (LCP) code-based consensus instead of an LLM judge;
  `_b1.py`, `_b2.py` (70% confidence threshold).
- [[majority-vote]] — commit the most common candidate.
- [[thinking-policy]] — a reasoning model decides READ/WRITE.
- [[consensus-timing]] — distribution-level agreement across two base models.
- Diversity of the candidate set is swept in [[min-p-sampling]].

The commit rule sits at a conservative sweet spot: loosening it (soft-vote majority) or
post-editing its output to chase BLEU both regress — see [[2026-06-consensus-post-edit-bleu]].
The lever that *does* help is directed candidate diversity (5-axis), which beats both the naive
futures=200 baseline and brute-force scaling — see [[2026-06-consensus-axis5-vs-futures200]].

Output: `../outputs/gigaspeech/train_xl_future_sampling_final/`, processed by [[synthesis-pipeline]]
+ [[metricx]] filtering.

In [[2026-07-anchor-smoke500-sweep]] futures switch role from choosing wording to only vetoing
commit timing (anchor-and-veto): the anchor proposes greedy text, futures decide how far to commit.

2026-09 sampler (superseded by design v3, 2026-10-10): [[ambiguity-future-set]] — generic
plausible+contrastive prompt on two instruction-tuned samplers; trained result in
[[2026-09-ambiguity-fsetv2-40k]]. Current sampler (v6, as run in December): Qwen3.8 only, up to 6 natural
futures plus up to 2 targeted futures per reading of each listed ambiguous word, voted against the true
continuation; Gemma-4-E2B is started but never called ([[timing-pipeline]], [[2026-10-ambiguity-sampler-v3]]).

## Sources
- code: `../codes/gigaspeech/future_sampling/`
