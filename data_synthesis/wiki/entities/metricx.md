---
title: MetricX (QE)
type: entity
tags: [tool, eval, qe]
sources:
  - ../codes/gigaspeech/convert_metricx_gigaspeech.py (archived: tag archive/consensus-v3-r8-st-20261212)
  - ../codes/gigaspeech/filter_metricx_gigaspeech.py (archived: tag archive/consensus-v3-r8-st-20261212)
  - ../codes/metricx/
created: 2026-06-01
updated: 2026-12-20
---

# MetricX (QE)

> **Current role (note 2026-12-20):** MetricX-24 hybrid XL is an **evaluation metric in reference mode** (source + hypothesis + reference; 0-25, lower is better), reported next to XCOMET and Gemma in the results tables ([[2026-10-v3c-retrain-results]], [[2026-10-retrain-results-notes]]). The **QE filter described below was dropped 2026-10-16** (all methods are reference-based, so there is no generated text left for a QE layer to check; [[2026-10-east-simulmustc-v3c-diagnosis]], [[idea-log]]). The Gemma 4 judge leads the tables, MetricX is a secondary metric.

Reference-free quality-estimation model that filtered synthesis outputs in the GigaSpeech reference-free line (paused, then dropped 2026-10-16). Model
`metricx-24-hybrid-xl-v2p6` with the `mt5-xl` tokenizer (conda env `metricx`). Lower score = better.

In the [[synthesis-pipeline]]: `convert_metricx_gigaspeech.py` builds the input JSONL (auto-detects
latency level, language-aware joining, 8-shard split) → 8-GPU QE predict → `filter_metricx_gigaspeech.py`
keeps entries with prediction **≤ 3.0**.

Also drives ablation scoring in [[min-p-sampling]] sweeps. As an eval metric it complements
COMET/BLEU — see [[comet-vs-bleu-ranking]].

**Per-sentence QE-MAX** (drop an utterance if *any* sub-sentence > threshold) is the consensus
filter, applied after [[segale-alignment]] in `submit_J40k_post.sh`. On the new qwenasr data it
passes ~43% (17,089/40,000) and is the single biggest lever rescuing the regressed run (collapsed
seg960 BLEU 6.9 → ~30) — but it does **not** close the old↔new ASR data-quality gap. See
[[2026-06-qwenasr-asr-regression-periodfix]].

## Filter asymmetry across baselines (2026-09-22)
Consensus data is QE-filtered at ≤ 3.0 (plus a 0.7–1.5 length ratio) and word-align's converter reads the
`metricx-qe3.0` align TSV, but Hibiki's converter reads the unfiltered `train_xl_case_robust_asr-filtered.tsv`.
Any QE-based comparison of the training data therefore favours the filtered arms
([[2026-09-training-data-xcomet-scoring]]); and a MetricX-family judge of the *models* is a hill-climbing risk, which
is why the [[llm-as-a-judge]] uses a different model family.

## Related
- [[synthesis-pipeline]], [[comet-vs-bleu-ranking]], [[min-p-sampling]], [[segale-alignment]],
  [[2026-06-qwenasr-asr-regression-periodfix]].

## Sources
- code: `../codes/gigaspeech/convert_metricx_gigaspeech.py`, `filter_metricx_gigaspeech.py`, `../codes/metricx/`

## Updates
- 2026-10-16: the MetricX ≤ 3.0 QE filter is our own pipeline step, not part of the EAST or Simul-MuST-C papers; not applied to the v3c baselines. See [[2026-10-east-simulmustc-v3c-diagnosis]].
- 2026-10-16: why no QE layer on the hard-ambiguity set (reference-based targets), and MetricX-24 added as an evaluation metric on ACL / Simul-tst / RealSI / hard-222 / control for the v3c systems. See [[2026-10-east-simulmustc-v3c-diagnosis]].
- 2026-10-16: MetricX-24 results for all v3c systems on every test set, and how to read the 0–25 scale (≈1 per minor, ≈5 per major error): [[2026-10-v3c-retrain-results]].
