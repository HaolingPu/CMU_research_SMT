---
title: Are the trained-model quality gaps real? Paired significance on XCOMET-XL and MetricX-24
type: experiment
tags: [significance, xcomet, metricx, consensus, hibiki, word-align, evaluation, acl-6060, simul-tst]
sources:
  - /home/haolingp/slurm_runs/significance_20260924/ (systems.tsv, score_segments.py, metricx_segments.py, metricx.sbatch, compare.py, significance.tsv, significance_metricx_ref.tsv, run_manifest.txt)
  - OmniSTEval COMETScorer: /data/user_data/haolingp/code/OmniSTEval/omnisteval/scoring.py (the eval's own XCOMET call)
created: 2026-09-24
updated: 2026-12-20
---

# Are the trained-model quality gaps real?

> **Note (added 2026-12-20):** per-sentence p-values on talk sets (ACL, Simul-tst, RealSI) are too optimistic: two draws of the same model already differ at p .003 on ACL ([[2026-12-seed-and-decode-noise]]). Read these effects against that noise unit.
> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

The trained w0.2 models sit within 0.01 XCOMET of each other on both test sets
([[2026-09-training-data-xcomet-scoring]] "does data quality carry over"). Haoling asked (2026-09-24) whether those
gaps mean anything, and added MetricX-24 as a second, independent quality metric because Hibiki and word-align matched
never went through a MetricX filter (only consensus and the original word-align did).

**Scope (Haoling):** current models only, all w0.2 (`empty_turn_end_w0.2`):

| Label | Export |
|---|---|
| consensus v5 | `gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf` |
| Hibiki-Qwen3.6 | `gigaspeech-zh-hibiki-qwen36-n12500-seed42-s-bsz4-empty_turn_end_w0.2/v3-20260922-184244-hf` |
| word-align matched | `gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2/v2-20260923-220256-hf` |

Old models (original word-align, both Qwen3-30B Hibikis, old EAST-even / Simul-MuST-C) were dropped on request. The
Hibiki rebuilt on the consensus utterances ([[2026-09-hibiki-qwen36-matched]]) and the regenerated EAST / Simul-MuST-C
([[2026-09-east-simulmustc-pool-regeneration]]) were to be added with `compare.py` once evaluated. **Outcome (added 2026-12-20):** the matched Hibiki was added (section "Matched trio" below); the regenerated EAST / Simul-MuST-C never trained (stopped 2026-09-26, then replaced by the v3c retrains).

## Method

- **Unit = one reference sentence** after SoftSegmenter resegmentation (`segmentation_output/instances.resegmented.jsonl`):
  468 ACL 6060 dev sentences, 2,853 Simul-tst-COMMON sentences, at each chunk size 960 / 1920 / 2880 / 3840 ms. The
  evals only stored corpus scores, so every sentence was re-scored.
- **XCOMET-XL** with exactly the eval's inputs (OmniSTEval `COMETScorer`: src = test-set English line, mt = resegmented
  prediction, ref = resegmented reference). Check: per-sentence means reproduce the official corpus COMET to within
  **0.00005** on all 24 files, so the test runs on the numbers the tables report.
- **MetricX-24 hybrid XL v2p6**, reference mode (source + hypothesis + reference), same model and flags as the
  pipeline's QE filter (`--max_input_length 1536 --batch_size 1`). Error score 0–25, **lower is better**. QE mode was
  dropped on Haoling's call (it is the setting that selected consensus's training data).
- **Test** (`compare.py`): paired over sentences; mean difference, 10,000-resample bootstrap 95 % CI, two-sided
  permutation p (10,000 sign flips), Holm correction over the 3 pairs of each test set × level. Levels: each chunk
  size, and "avg" = the per-sentence mean over the four chunk sizes.
- Cost: XCOMET 15 min per system per GPU; MetricX 8–11 min per system (jobs `10551577`, `10551826`, 2026-09-24).

## Results

### XCOMET-XL (higher is better)

| System | ACL 960 | 1920 | 2880 | 3840 | avg | Simul-tst 960 | 1920 | 2880 | 3840 | avg |
|---|---|---|---|---|---|---|---|---|---|---|
| consensus v5 | .7901 | .8003 | .8070 | .8086 | .8015 | **.8575** | **.8700** | .8678 | .8715 | **.8667** |
| Hibiki-Qwen3.6 | .7854 | .8051 | .8134 | .8140 | .8045 | .8474 | .8644 | .8674 | .8712 | .8626 |
| word-align matched | .7839 | .8108 | .8159 | .8169 | .8069 | .8496 | .8637 | .8697 | .8709 | .8635 |

- **Simul-tst:** consensus beats both, **+0.0041 vs Hibiki-Qwen3.6 (Holm p 0.0009)** and **+0.0032 vs word-align
  matched (p 0.008)** on the average. The whole lead is at low latency: seg960 +0.010 / +0.008, seg1920 +0.006 / +0.006
  (all significant); seg2880 / 3840 tied (|diff| ≤ 0.002, p > 0.3). Hibiki vs word-align tied everywhere.
- **ACL:** nothing survives correction. Consensus is last on the average (−0.0054 vs word-align, raw p 0.037, Holm
  0.11); ahead at seg960 (n.s.), behind word-align at 1920–3840 (raw p 0.02–0.04, Holm ≥ 0.06).

### MetricX-24 reference (lower is better)

| System | ACL 960 | 1920 | 2880 | 3840 | avg | Simul-tst 960 | 1920 | 2880 | 3840 | avg |
|---|---|---|---|---|---|---|---|---|---|---|
| consensus v5 | 2.749 | 2.480 | 2.490 | 2.445 | 2.541 | 2.063 | 1.912 | 1.906 | 1.854 | 1.934 |
| Hibiki-Qwen3.6 | 2.717 | 2.442 | 2.355 | 2.365 | 2.470 | 2.132 | 1.921 | 1.900 | 1.856 | 1.952 |
| word-align matched | 2.717 | **2.383** | **2.330** | **2.264** | **2.423** | 2.065 | 1.890 | 1.848 | 1.845 | **1.912** |

- **ACL:** consensus is **worse** than word-align matched, **+0.118 (Holm p 0.016)**; the gap is at seg2880 / 3840
  (+0.16 / +0.18). Consensus vs Hibiki +0.071 (n.s.).
- **Simul-tst:** all three within 0.04; only Hibiki − word-align +0.040 (Holm p 0.042). XCOMET's consensus lead at
  seg960 / 1920 is **not confirmed**: seg960 consensus − Hibiki −0.069 (Holm 0.099), consensus − word-align −0.003;
  seg1920 all tied.

## Matched trio: consensus / word-align matched / Hibiki matched (2026-09-25)

Hibiki-Qwen3.6 rebuilt on the consensus utterances ([[2026-09-hibiki-qwen36-matched]], export
`gigaspeech-zh-hibiki-qwen36-matched-s-bsz4-empty_turn_end_w0.2/v2-20260925-205723-hf`) added; now all three train on the
same utterances. Average over the four chunk sizes, Holm over the 3 pairs:

| | consensus v5 | word-align matched | Hibiki matched |
|---|---|---|---|
| XCOMET ACL | .8015 | .8069 | **.8072** |
| XCOMET Simul-tst | **.8667** | .8635 | .8645 |
| MetricX ACL (lower better) | 2.541 | **2.423** | 2.455 |
| MetricX Simul-tst | 1.934 | **1.912** | 1.944 |

- XCOMET Simul-tst: consensus > word-align matched (+0.0032, Holm 0.014), > Hibiki matched +0.0022 (Holm 0.075); at
  seg960/1920 consensus beats both (Holm ≤ 0.009), 2880/3840 tied. ACL: consensus slightly behind both (−0.0055, Holm
  0.06–0.07); seg3840 Hibiki > consensus by 0.013 (Holm 0.002).
- MetricX ACL: consensus worse than word-align (+0.118, Holm 0.015) and Hibiki (+0.087, Holm 0.085); at seg3840 worse
  than both (Holm ≤ 0.009). Simul-tst: all within 0.03, nothing significant.
- Word-align matched vs Hibiki matched: tied on both metrics everywhere.
- LLM judge (ACL 1920, [[llm-as-a-judge]]): 79.8 / 80.1 / 81.2, no pair significant (consensus − Hibiki −2.08, p 0.095).
- Same picture as the unmatched trio: consensus has a small XCOMET edge on Simul-tst at low latency only, and is
  slightly behind on ACL at high latency on both metrics. Its consistent advantage is BLEU (+2…+6).
- The three-system tables from 2026-09-24 are kept as `significance*_consensus_hibikiqwen36_wordalignmatched_20260924.tsv`.

## Training audit: is the recipe identical and correct? (2026-09-25)

Prompted by "the data gap disappears after training — is training correct?". Checked for consensus v5 / word-align
matched / Hibiki matched (w0.2), all in `/home/haolingp/slurm_runs/significance_20260924/` (`audit_args.py`,
`label_audit/`):

- **Recipe:** every training argument identical except the dataset (and output names): base
  Qwen3-Omni-30B-A3B-Instruct, LoRA r32/α32 all-linear, lr 1e-4, 1 epoch, global batch 4, packing to 2,048,
  `truncation_strategy delete`, `loss_scale empty_turn_end_w0.2` + both plugins, seeds 42, no tokenized cache.
  Each `dataset` is exactly the manifest the training-data scores were computed on.
- **Data actually used:** 12,375 / 12,375 / 12,276 train rows (+1 % held out); packed 2,969 / 2,980 / 2,957
  sequences, ≈ 6.05 / 6.07 / 6.03 M tokens — the 2,048-token delete rule removes nothing material (rows average
  ~490 tokens). Multipliers uniform 1–12 in all three (mean 6.47–6.50), 6.8 turns and ~105 target characters per row;
  empty turns 22.5 % / 9.0 % / 18.4 % (a property of each method).
- **Checkpoints:** trained 742 / 745 / 739 steps; each export is the final step; evals ran on those exports.
- **Loss labels** (`dump_labels.py` in the training image, utterance `AUD0000000003_273` from each manifest): the
  labelled text equals each manifest's own target on every turn, 0 labelled tokens outside assistant turns, empty
  turn ends at weight 0.2, all other turn ends at 1.
- **Conclusion: no bug found.** The three trainings are identical but for their data, and each learns its own text
  (trained BLEU and latency follow each method's data). The shrinking of the meaning gap is real, not a pipeline error.
- **Resolved 2026-09-26:** the gap is not erased by training — in-domain (held-out GigaSpeech) the trained models keep
  the data ranking; it disappears only on ACL / Simul-tst (talk-style speech) → [[data-quality-and-domain-transfer]].

## How to read it

> **Scope (note 2026-12-20):** points 1-2 are statements about the talk test sets (ACL, Simul-tst). In-domain (held-out GigaSpeech) the consensus data advantage survives training and is significant at every chunk ([[2026-09-gigaspeech-indomain-check]], [[data-quality-and-domain-transfer]]).

1. **No robust quality difference between the three methods.** Each metric shows one small significant effect, and
   they point in different directions: XCOMET favours consensus on Simul-tst at low latency, MetricX favours
   word-align on ACL at high latency. Neither replicates on the other metric. The LLM judge
   ([[llm-as-a-judge]], ACL 1920) agrees: consensus vs Hibiki-Qwen3.6 +0.81 (p 0.64, partial), consensus vs word-align
   matched −0.77 (p 0.55).
2. **Consensus's robust advantage is BLEU**, not meaning: +4…+7 corpus BLEU on Simul-tst over both
   ([[2026-09-bleu-xcomet-gap-analysis]]): its wording is closer to the references, its meaning is not measurably better.
3. **The feared MetricX bias did not appear.** Consensus's training data was selected with MetricX QE ≤ 3.0, so a
   MetricX advantage for consensus would have been suspect. It is not favoured; it is slightly behind on ACL.
4. **Latency caveat:** at the same chunk size the systems run at different latencies (LongYAAL), so a same-chunk gap
   mixes quality and latency. A latency-matched comparison needs curves or interpolation (not done here; interpolated in [[2026-09-talk-error-analysis]]).
5. **Unmatched in the first trio:** Hibiki-Qwen3.6 there is trained on different utterances (rows 0–12,999, 4,494 shared with
   consensus). The rebuild on the consensus 12,500 ([[2026-09-hibiki-qwen36-matched]]) removes that and was added (see "Matched trio"); the matched trio gives the same picture.

## Reusing it

```bash
# on BABEL, run dir /home/haolingp/slurm_runs/significance_20260924
# 1. add "<label>\t<export>" to systems.tsv
# 2. XCOMET: sbatch --array=<row index> score_segments.sbatch ; MetricX: add the label to SYSTEMS in metricx.sbatch
# 3. python compare.py consensus_v5 <label> ...                         (XCOMET)
#    python compare.py --dir segment_scores_metricx_ref consensus_v5 <label> ...   (MetricX)
```

## Sources
- Run dir above; results tables `significance.tsv`, `significance_metricx_ref.tsv` (every pair × chunk × test set)
- [[2026-09-training-data-xcomet-scoring]], [[2026-09-bleu-xcomet-gap-analysis]], [[llm-as-a-judge]],
  [[2026-09-wordalign-matched-utterances]], [[2026-09-hibiki-qwen36-translator-control]]
