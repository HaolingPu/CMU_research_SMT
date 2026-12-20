---
title: Consensus Timing
type: concept
tags: [synthesis, timing, reference-based-since-design-v3]
sources:
  - ../codes/gigaspeech/future_sampling/consensus_decoding.py
  - ../codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py
created: 2026-06-01
updated: 2026-12-20
---

# Consensus Timing

## Name (2026-11-04)

Haoling renamed this data-synthesis step from "consensus decoding" / "decode" to **timing**: it is
part of data synthesis, not model inference. In this wiki, *decode* / *decoding* now means only model
inference: evaluation decoding of trained models, and LLM text generation such as greedy translation
or JSON-guided output.

- **Since design v3 (2026-10-10, [[2026-10-ambiguity-sampler-v3]]).** The step writes the row's fixed,
  verified reference translation and decides only *after which source chunk* each reference token is
  written. The translator (Qwen3.6) generates nothing here: it scores the reference tokens with
  log-probabilities under each sampled future (`--anchor-reference`, ratio vote). The paper frames
  this as "timing a fixed reference".
- **Before design v3.** The step was a real reference-free decoder: the vote over the futures chose
  the target tokens themselves (the body below). On pages dated before 2026-10-10, "timing" therefore
  also covers writing the words. Lines that are about the words the old vote chose (register, style)
  keep "decoding", e.g. [[2026-07-consensus-register-forensics]].
- **Kept as spelled.** Code, folders, flags, JSON keys and job names keep the old spelling:
  `consensus_decoding_token_id_level_instruct.py`, `decode_train_ST/`, `decoder_settings`,
  `decode_gate`, `EXTRA_DECODER_ARGS`.
- LLMs do generate text for this step's inputs: the sampler writes the Qwen3.8 futures (natural and
  targeted) and the detector writes the ambiguity lists. Both are English source-side text, not the
  translation.

## Before design v3

> **Historical (note 2026-12-20).** This section and "What actually improves consensus" to "The BLEU gap is structural" below
> describe the reference-free decoder of 2026-06 to 2026-09. Since design v3 (2026-10-10) every method, consensus included, is
> reference-based, so the "ref-free" claims there no longer describe the current step.

Reference-free [[future-sampling]] variant: **two base models** (e.g. Gemma4-E2B + Qwen3-4B)
sample futures in parallel, an instruct model supplies next-token distributions, and consensus
selects the committed token from a top-k / [[min-p-sampling]] candidate set. Unlike ref-based
baselines (hibiki / word-align = `s_origin`, which see the reference, cf. [[infinisst-omni]]),
consensus does **not** — it trades surface-form BLEU for semantic quality (COMET). See
[[comet-vs-bleu-ranking]].

## Variants
- `consensus_decoding.py` — text-level selection.
- `consensus_decoding_token_id_level.py` — token-level consensus.
- `consensus_decoding_token_id_level_instruct.py` — instruct-model token ranking (+ per-sentence
  [[metricx]] QE filtering).
- `_gpt.py` — OpenAI backend.

Trained downstream as the `consensus-top5*` checkpoint family (see [[infinisst-omni]],
[[dataset-conversion-pipeline]]). Output: `../outputs/gigaspeech/consensus_decoding_prod/`.

## What actually improves consensus
The production winner is **5-axis** directed future sampling (`top5-axis5`, 20 futures): it beats
the naive **futures=200 baseline** (`topk5`, 200 undirected futures) on COMET *and* BLEU at every
latency, while looser commitment (soft-vote) and brute-force scaling (100 futures) do not help —
the lever is *directed diversity*, not sample count or commit threshold. See
[[2026-06-consensus-axis5-vs-futures200]]. NB: the `top5-axis5` flagship is trained on the **old
ASR** (`asr_filtered`, prod root `J_40k`) — it is the canonical old-asr+QE baseline.

## ASR data quality dominates timing-method gains
Re-running the audio through a **new ASR** (Qwen-ASR + spaCy sub-sentence split) *regresses* trained
eval by −4–6 BLEU / −0.05 COMET vs the old-asr 5-axis baseline, across *both* the win3 and 5-axis
timing methods. The new ASR's chunk-start 句号 artifact is a red herring: period-fix recovers only
~+1.2 BLEU. The regression travels with the qwenasr data (it also appears under the same 5-axis method), and segmentation
granularity and period handling are ruled out. *Corrected 2026-12-20:* the cause is narrowed, not settled: the qwenasr
transcription content or the timing window (win1 vs win3) were never isolated, and the qwenasr line was abandoned in July.
See [[2026-06-qwenasr-asr-regression-periodfix]].

**Refinement (2026-07-11):** sentence-level forensics ([[2026-07-simul-tst-common-rescore]])
show much of the vs-hibiki gap is **candidate-distribution style, not future-blindness**:
on short fully-revealed sentences (future-blindness not binding) consensus still emits
correct-but-marked phrasings where hibiki emits the canonical rendering (its targets are
word-aligned frozen offline LLM translations). Post-edit of committed text remains dead
(below), but a canonical-register prior *inside* the commit loop is untested.

**Root cause found (2026-07-11, [[2026-07-consensus-register-forensics]]):** the SAME
Qwen3-30B-Instruct model produces hibiki's targets (per-sub-sentence greedy), the frozen
reference (whole-doc greedy), AND consensus's token distributions — the gap is purely the
decode procedure. The ≥75 % soft-vote selects *future-proof formal* tokens (因此/而/将
survive more continuations than 所以/和/把; voted body has 3× the 因此 of the same
utterances' free-completion tails), axis futures skew conditioning formal, and the
incremental prefix drifts off the model's greedy manifold. Consensus targets sit at only
59 char-BLEU / 0.48 4-gram overlap vs the frozen ref. Proposed fix: **rank-by-present** —
soft-vote keeps gating eligibility (no early commitment), but eligible tokens are ranked
by the no-future observed-source distribution.

## The BLEU gap is structural, not fixable by post-edit
Consensus is the only policy that is both ref-free AND **future-blind** (it commits incrementally
without ever seeing the rest of the source), so its ~5–8 BLEU deficit vs ref-based
hibiki/word-align and vs [[east]]/[[salami]] (which translate the whole source offline then
segment) is the honest cost of online translation. Attempts to recover that BLEU by LLM
post-editing all regress — see [[2026-06-consensus-post-edit-bleu]] (soft-vote, free
re-translation, free polish, strict minimal-edit polish all ≤ raw consensus). Conservatism is a
feature already at its fluency frontier.

## Related
- [[future-sampling]], [[majority-vote]], [[thinking-policy]], [[synthesis-pipeline]],
  [[2026-06-consensus-axis5-vs-futures200]], [[2026-06-consensus-post-edit-bleu]],
  [[2026-06-qwenasr-asr-regression-periodfix]], [[scoreboard]],
  [[2026-07-consensus-register-forensics]], [[2026-07-anchor-smoke500-sweep]] (anchor-and-veto
  fixes the register drift; strict-gate variant A → anchor_40k prod run).

## 2026-09: ambiguity future set closes the BLEU gap, COMET dips
[[2026-09-ambiguity-fsetv2-40k]] replaced the 5-axis sampler with the generic
[[ambiguity-future-set]] prompt (10 plausible + 10 contrastive per sampler; Qwen3.8-27B +
Gemma-4-E2B), and the probe with Qwen3.6-35B, keeping the strict gate. Trained result: BLEU
47.8 @ACL-3840 (flagship 40.1, hibiki 46.8) and 45.9 @tst-3840 (hibiki 41.1) — the ~7 BLEU
deficit is gone while staying ref-free and future-blind — but XCOMET falls 0.01–0.04 (.798 vs
.817 @ACL-3840). **Contradiction with the 'structural cost' claim above is flagged, not
resolved**: the gap was recoverable by changing the candidate distribution and probe; only the
post-hoc route (edit / select / re-time) remains dead. Confounds: 17,306 vs 12,500 training
instances; probe and samplers changed together.

## Version lineage (2026-09-12)
Five production versions, all on the same source TSV and the same strict-intersection gate; the
full table with every latency is [[consensus-method-evolution]]:
1. **futures-200** (`topk5`, 2026-05/06): 200 free continuations from two base models, top-k 5.
2. **five-axis** (`top5-axis5`, 2026-06): 20 directed futures from two instruct models under five
   hand-written continuation axes. +COMET, +BLEU, 10× fewer futures.
3. **ambiguity-ICL** (`ambiguity-…-40k`, 2026-08/09): generic plausible+contrastive prompt
   ([[ambiguity-future-set]]), Qwen3.8 + Gemma-4 samplers, Qwen3.6 probe, candidate filter. +8 BLEU,
   −.02 COMET.
4. **sentence boundary** (`v3json-boundary-35k`, 2026-09-08): source-only sampler window anchored
   at the sentence, direct completion at sentence end, v3 suffix-ICL prompt with JSON schema. COMET
   back, earliest commits.
5. **oracle vote + sampled probe** (`v3json-oracle-probe-35k`, 2026-09-12; done 2026-09-13, adopted as the canonical recipe 2026-09-28): the true source
   continuation votes as future N+1 and the probe distribution is sampled (0.6 / 0.95 / 20). See
   [[oracle-future-vote]], [[2026-09-oracle-and-probe-pilots]], [[2026-09-v3json-oracle-probe-35k]].

## Current pipeline (2026-12-20)
Since 2026-12-17 the timing recipe for new rows is NoXCp's: sentence-end completion on (`--hold-across-sentences` off) and the
last clip zero-padded to 960 ms ([[timing-pipeline]], "Since 2026-12-17"). Main system: Usil, tentatively (Haoling 2026-12-14).
NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing
recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set
(`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows.

The version lineage above stops at 2026-09. The timing step as it runs now (Nov-Dec 2026: detection → `list_settled.tsv` →
anchored ratio vote with the true continuation as yardstick, arm SX with the cross-sentence fix; word-align and Hibiki on
the same rows; the timing rules, filter D, the silence limit, D8 and the "still waits" check; cost and known failures) is
on [[timing-pipeline]]. The 2026-11-04 test of its settings (natural futures, ε, min-futures) and of detection accuracy is
[[2026-11-decoder-ablation-v4]]. Note: the v6 design first used D8 alone after timing, but from v6f5 (2026-11-26) the
v5 timing rules came back as filters.

## Sources
- code: `../codes/gigaspeech/future_sampling/consensus_decoding*.py`

## Updates
- 2026-10-16: v3c results of the ST consensus timing step against baselines and the WA-hold / WT ablations: [[2026-10-v3c-retrain-results]].

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): timing arm SX with the cross-sentence fix (`code_v31`, `--hold-across-sentences`); the design used one post-timing row check (D8) instead of the decoder rules, but C applies the v5 timing rules again as filters (from v6f5, 2026-11-26; see "Current pipeline")
