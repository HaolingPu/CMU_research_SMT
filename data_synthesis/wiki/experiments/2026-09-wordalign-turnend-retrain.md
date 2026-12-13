---
title: Word-align baseline retrained with the empty-turn loss fix (w0.5 / w0.2)
type: experiment
tags: [word-align, baseline, turn-end, training, eval]
sources:
  - /home/haolingp/slurm_runs/wordalign_turnend_20260914/run_manifest.txt
  - /home/haolingp/slurm_runs/wordalign_turnend_20260914/sheet_rows_wordalign.tsv
  - scripts/train/submit_wordalign_turnend.sh, scripts/train/train_wordalign_s.sh
  - scripts/plots/plot_turn_end_quality_latency.py
created: 2026-09-23
updated: 2026-09-23
---

# Word-align baseline retrained with the empty-turn loss fix

Run `wordalign_turnend_20260914` (2026-09-14 → 16): the word-alignment baseline (`s_origin`, Siqi's
`manifests/train_s_zh_origin.jsonl`, 12,500 rows) retrained with the `empty_turn_end_w<w>` loss plugin at both
weights ([[megatron-swift]]), so every reference-based baseline (hibiki, EAST-even, Simul-MuST-C, word-align) has
turn-end-fixed checkpoints at w0.5 and w0.2. Same chain as the other retrains: train → `run_infer_after_train_generic.sbatch`
(RUN_SIMULTST=1) → eval guard → `verify_release_simultst.sh` releases the eval only when every segment holds all
talks. Evaluated with the NFKC-symmetric OmniSTEval ([[checkpoint-evaluation]]).

Exports: w0.5 `gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.5/v1-20260915-235838-hf`,
w0.2 `gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf`.

## Results (sheet rows; LongYAAL ms / post-fix corpus BLEU / XCOMET-XL / StreamLAAL-BLEU)

| Set | Weight | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|---|
| ACL | w0.5 | 1531 / 43.21 / .7787 / 48.80 | 2319 / 45.35 / .7953 / 50.34 | 2462 / 46.44 / .8074 / 51.41 | 2808 / 47.98 / .8175 / 52.66 |
| ACL | w0.2 | 1261 / 42.47 / .7759 / 48.46 | 1914 / 46.35 / .7999 / 51.47 | 2315 / 47.41 / .8055 / 52.25 | 2781 / 47.96 / .8143 / 52.64 |
| Simul-tst | w0.5 | 1350 / 41.66 / .8461 / 47.43 | 1534 / 42.48 / .8603 / 48.07 | 2112 / 43.02 / .8662 / 48.35 | 2684 / 43.31 / .8725 / 48.60 |
| Simul-tst | w0.2 | 1131 / 40.11 / .8399 / 45.96 | 1629 / 42.67 / .8646 / 47.97 | 2127 / 42.71 / .8688 / 48.12 | 2612 / 43.54 / .8728 / 48.86 |

The sheet's "pre punctuation fix" BLEU column was reconstructed (predictions vs RAW references) so the rows line up
with older entries; it reproduces EAST-even's pre-fix numbers exactly. Word-align is the fastest baseline
(LongYAAL 1.1–2.8 s) and the lowest BLEU; its XCOMET matches hibiki's at 1920+.

## Why this arm was later found unfair

Its 12,500 utterances were sampled from the **whole** 565,640-row corpus (median row 329,709) while consensus and
hibiki used the head (rows 0–34,986 and 0–12,999). Only 245 utterances overlap with consensus. Rebuilt on the consensus
ids in [[2026-09-wordalign-matched-utterances]] (+2.6…+4.0 BLEU on ACL).

## Ops lessons (recorded in [[babel-cluster]])

Slurm `--export` splits on commas (one value per job); exit-time preemption requeues a *finished* job and would
truncate its output — the hold / validate / back-up / clear-dependency / cancel recipe was worked out here; the preempt
CPU queue can stall for hours (gate scripts were run by hand on the browse node with identical arguments).

## Sources
- [[2026-09-bleu-xcomet-gap-analysis]], [[chunk-bleu-streamlaal-scoreboard]], [[scoreboard]], [[infinisst-omni]]
