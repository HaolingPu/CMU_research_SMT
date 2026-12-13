---
title: Checkpoint Evaluation
type: concept
tags: [eval, pipeline]
sources:
  - scripts/infer/eval_all_ckpts.sh
  - scripts/infer/normalize_instances.py
created: 2026-06-01
updated: 2026-09-23
---

# Checkpoint Evaluation

Post-training assessment pipeline. For each checkpoint (listed in `scripts/infer/ckpts*.txt`) ×
4 segment sizes: run [[streaming-inference]] → `instances.log` → NFKC-normalize with
`normalize_instances.py` → **omnisteval longform** → multi-metric `scores.tsv`.

Metrics: BLEU (SacreBLEU, char-level for zh/ja), COMET (`Unbabel/XCOMET-XL`), chrF, plus latency
(LongYAAL). Test set: **ACL 6060 dev** ([[acl-6060]]), 4 reference languages. Language-specific
tokenizers (MOSES; ja-mecab). Driver: `scripts/infer/eval_all_ckpts{,_ja,_de,_v2}.sh`.

Results land in each checkpoint's `…-hf/evaluation/acl_6060/<lang>/seg<N>/` dir (the
`segmentation_output/scores.tsv` is the COMET-bearing one), are consolidated in the [[scoreboard]],
and feed the [[latency-quality-tradeoff]] plots.

Two BLEU families exist: SimulEval chunk-level BLEU (`seg<N>/scores.tsv`, tabulated in
[[chunk-bleu-streamlaal-scoreboard]]) and longform mwerSegmenter BLEU/XCOMET
(`segmentation_output/scores.tsv`, tabulated in [[scoreboard]]). StreamLAAL ≈ LongYAAL (CU).

## 2026-09 corrections and facts
- **NFKC asymmetry (fixed 2026-09-14):** OmniSTEval normalized hypotheses but not references, costing 4–8 corpus BLEU by
  a different amount per system. Fixed in the editable checkout `/data/user_data/haolingp/code/OmniSTEval`
  (`data.py`, `io.py`: `unicode_normalize` in `load_reference` / `load_text_segmentation`); patch in lab PR #70
  (`feat/s2t-text-eval`, CONFLICTING with main as of 2026-09-23). Re-scores live in `segmentation_output_nfkc/`; only
  BLEU/chrF change, COMET does not.
- **All BLEU is corpus BLEU** (`SacreBLEUScorer` → `BLEU(tokenize).corpus_score`, scoring.py:41-58; SimulEval too).
  Sentence BLEU is noise and is not reported.
- **Uniform re-scoring:** `scripts/analysis/case_profiler/corpus_scores.py` re-scores every zh export against the
  canonical reference with NFKC on both sides (median agreement with `_nfkc` 0.008); the copy in
  `slurm_runs/hibiki_qwen36_control_20260920/` is the current table (47 exports).
- **Resegmentation:** the per-talk stream is aligned to the reference sentences by SoftSegmenter
  (`omnisteval/resegment.py`, arXiv 2509.17349): 468 slots on [[acl-6060]], 2,853 on [[simul-tst-common]], identical
  for every system; `segmentation_output/instances.resegmented.jsonl` is the unit for per-sentence XCOMET
  ([[2026-09-bleu-xcomet-gap-analysis]]) and for the [[llm-as-a-judge]].

## Related
- [[streaming-inference]], [[latency-quality-tradeoff]], [[acl-6060]], [[comet-vs-bleu-ranking]], [[infinisst-omni]], [[babel-cluster]].

## Sources
- code: `scripts/infer/eval_all_ckpts.sh`, `normalize_instances.py`, `ckpts*.txt`
