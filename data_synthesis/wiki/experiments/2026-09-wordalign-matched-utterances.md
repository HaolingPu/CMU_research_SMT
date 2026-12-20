---
title: Word-align rebuilt on exactly the consensus utterances (matched-utterance baseline)
type: experiment
tags: [word-align, baseline, matched, corpus-region, stage-7, simalign]
sources:
  - /home/haolingp/slurm_runs/wordalign_matched_20260922/run_manifest.txt
  - /home/haolingp/slurm_runs/wordalign_matched_20260922/ (build_matched_wordalign.py, code/build_word_alignment.py, convert2swift_wordalign.py, submit_train_eval.sh, sheet_rows_acl.tsv)
  - Open-LiveTranslate data/scripts/s2t/build_word_alignment.py (stage 7), data/README.md
  - /home/haolingp/slurm_runs/wordalign_pool45k_20260922/ (cancelled region-matched variant)
created: 2026-09-23
updated: 2026-12-20
---

# Word-align rebuilt on exactly the consensus utterances

> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

## The finding that motivated it: the arms never trained on comparable material

Row positions in the 565,640-row frozen manifest (`train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv`):

| Data | Rows used | Median row | Overlap with consensus | Expected if random |
|---|---|---|---|---|
| Consensus v5 (12,500) | 1–34,986 | 17,319 | — | — |
| Hibiki (12,872) | 0–12,999 | 6,498 | 4,624 | 284 |
| Word-align (12,499) | 35–565,576 | 329,709 | **245** | 276 |

Consensus timed the first 35,000 rows and kept 12,500 after its filters; Hibiki timed the first 13,000; the
published word-align 12.5k was a random draw from the *whole* corpus (its overlap with everything is at chance).
So every earlier word-align comparison mixed a different slice of [[gigaspeech]] with a different method.

## What word-align is (repo provenance)

Stage 7 (`align`) of the Open-LiveTranslate S2T data pipeline: `data/scripts/s2t/build_word_alignment.py` aligns
source and target words sentence-by-sentence with SimAlign / LaBSE, turns the alignment into a per-target-word delay
(index of the last source word needed), and releases each target word at the 960 ms step where its delay is met.
Stages 5–6 before it are a document-level forward translation (N candidates) and [[metricx]] QE ≤ 3.0; the output
TSV `manifests/train_xl_case_robust_asr-filtered_zh_metricx-qe3.0_align.tsv` (243,065 rows) is what
`scripts/train/convert2swift_wordalign.py` samples from. That TSV holds only 9,816 rows inside rows 0–34,986 and
5,309 of the consensus 12,500, so re-sampling could not give a matched 12.5k (a region-matched variant using the
first 44,925 rows, run `wordalign_pool45k_20260922`, was prepared and cancelled unused).

## The rebuild (2026-09-22 → 23)

`build_matched_wordalign.py` feeds the consensus 12,500 ids through the repo's stage-7 `build_delays` /
`build_trajectory` **unchanged** (imported from `code/`), with inputs from the frozen manifest: `src_text_full`,
`src_trajectory` (the 960 ms streaming grid, so no MFA re-run) and, as target, the **sentence-aligned offline
translation** `llm_reference_text_list` (1:1 with the source sentences for all 12,500). Siqi's original stage-5
candidates are not reproducible (his `tgt_text` has median similarity 0.871 to the whole-doc translation and 0.814 to
the sentence-level one, identical to neither), so this arm's text source is the same as Hibiki's; **word-align matched
and Hibiki differ only in release timing**, and both differ from consensus in text and timing.

- Smoke 30/30; full alignment `10533430`: **12,500 / 12,500**, 0 sentence mismatches, 0 SimAlign failures, ~0.07 s
  per utterance (8 shards, 1.5 min each).
- Manifest `10533431`: same converter, seed 42, multipliers 1–12, 85,284 clips under
  `audio_clips_zh_wordalign_matched/` (the published clips untouched); sha256 `78cae011dd11b47e`; every id verified
  to be one of the consensus 12,500. 745 training iterations (vs 776 for the published arm — a different multiplier draw).
- Training `10533920` at `empty_turn_end_w0.2` (script = `train_wordalign_s.sh` with only EXP_NAME / TRAIN_DATASET
  changed), 5th attempt succeeded; export
  `gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2/v2-20260923-220256-hf` (validated after a
  finished-then-preempted exit, see [[babel-cluster]]).

## Results

ACL 60/60 (eval's own NFKC-symmetric scores; sheet rows in `sheet_rows_acl.tsv`), BLEU / XCOMET / LongYAAL ms:

| Chunk | Word-align matched | Word-align published w0.2 | Hibiki-Qwen3.6 | Consensus v5 |
|---|---|---|---|---|
| 960 | 46.5 / .784 / 1455 | 42.5 / .776 / 1261 | 48.6 / .785 / 2242 | 50.8 / .790 / 1902 |
| 1920 | 49.0 / .811 / 2023 | 46.4 / .800 / 1914 | 50.4 / .805 / 2199 | 52.9 / .800 / 2258 |
| 2880 | 50.4 / .816 / 2514 | 47.4 / .805 / 2315 | 51.7 / .813 / 2678 | 54.3 / .807 / 3242 |
| 3840 | 51.4 / .817 / 2999 | 48.0 / .814 / 2781 | 52.5 / .814 / 3224 | 54.4 / .809 / 3280 |

- Matching the utterances (and the text source) lifts word-align **+2.7…+4.0 BLEU and ~+0.01 XCOMET** over the
  published arm on ACL, at 100–200 ms more latency.
- It lands 1–2 BLEU below Hibiki-Qwen3.6 with XCOMET tied, and 3–4 BLEU below consensus with XCOMET within ±0.01
  (word-align slightly ahead at 2880/3840, consensus ahead at 960).
- **Simul-tst (uniform corpus scoring, `corpus_scores.tsv` in the run dir), BLEU / XCOMET / LongYAAL:**
  matched 44.9/.850/1267 · 46.7/.864/1785 · 46.6/.870/2313 · 47.1/.871/2748; published 40.1/.840/1131 · 42.7/.865/1629 ·
  42.7/.869/2127 · 43.5/.873/2612; Hibiki-Qwen3.6 46.0/.847 · 47.4/.864 · 48.1/.867 · 48.2/.871; consensus v5
  49.7/.858 · 52.3/.870 · 53.3/.868 · 53.7/.872. Matching lifts word-align +3.5…+4.8 BLEU (+4.82 / +4.04 / +3.95 / +3.54; corrected 2026-12-20 from "+3.9…+4.8"); consensus still leads by
  +4.8…+6.7 with XCOMET within ±0.01. **The comparison's conclusion does not change.** Caveat: two things changed at once (utterance slice and target text
  source), so the gain is not attributable to the slice alone.

## Sources
- [[2026-09-wordalign-turnend-retrain]], [[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-training-data-xcomet-scoring]],
  [[2026-09-hibiki-qwen36-translator-control]], [[dataset-conversion-pipeline]], [[gigaspeech]], [[metricx]], [[babel-cluster]]
