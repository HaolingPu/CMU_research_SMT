---
title: GigaSpeech
type: entity
tags: [dataset, speech]
sources:
  - ../codes/gigaspeech/
created: 2026-06-01
updated: 2026-12-20
---

# GigaSpeech

Primary speech corpus driving the synthesis pipeline (English source; targets zh/de/ja). The XL
manifest `train_xl_case_robust_asr-filtered.tsv` provides `src_text_full` and `src_trajectory`
(960ms chunks), the backbone for every method here.

Feeds the [[synthesis-pipeline]] across methods: [[east]], [[salami]], [[future-sampling]],
[[consensus-timing]]. Synthesized data is then converted for training via
[[dataset-conversion-pipeline]] and trained into [[infinisst-omni]] checkpoints.

## ASR source variants (eval_datasets/ TSVs)
The source transcript can come from different ASR systems — this matters because **ASR quality
dominates trained eval** (see [[2026-06-qwenasr-asr-regression-periodfix]]):
- **OLD asr** = `train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv` (original non-Qwen ASR).
  The flagship `consensus-top5-axis5` baseline trains on this.
- **NEW asr** = `train_xl_case_robust_qwenasr_filtered…` and `…_qwenasr_sentsplit…` (Qwen-ASR; the
  `sentsplit` variant adds spaCy sub-sentence splitting + a chunk-start 。 artifact). Both regress
  −4–6 BLEU vs old asr.
- `train_xl_INTERSECT_old-asr.tsv` / `…_qwenasr-sentsplit.tsv` are the common-ID intersection sets
  used for the no-QE control runs.

## Which rows each training set uses (2026-09-23)
The 565,640-row frozen manifest is not sampled uniformly: consensus v5 timed rows 1–34,986, hibiki rows 0–12,999,
while the published word-align 12.5k is a random draw over the whole corpus (median row 329,709). Overlaps: consensus ∩
hibiki 4,624; consensus ∩ word-align 245 (chance level). See [[2026-09-wordalign-matched-utterances]] for the rebuild
on the consensus ids. The frozen offline translation (`llm_reference_text`) is Qwen3-30B-A3B-Instruct-2507-FP8
whole-document greedy ([[2026-09-training-data-xcomet-scoring]]).

## Related
- [[synthesis-pipeline]], [[metricx]], [[mfa]], [[acl-6060]] (the separate eval set),
  [[2026-06-qwenasr-asr-regression-periodfix]].

## Sources
- code: `../codes/gigaspeech/`; manifests under `li_lab/siqiouya/datasets/gigaspeech/`

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): GigaSpeech XL is mined for natural ambiguity cases (source 2)
- [[2026-11-hard-set-v5]] — v5 mined real-speech rows (v5s / v5se: 2,168 of the 10,400 frozen rows)
- [[2026-11-test-sets-and-eval-rules]] — GigaSpeech hard test v3 (real speech; 568 items; headline = same-sentence items only since 2026-12-18)
