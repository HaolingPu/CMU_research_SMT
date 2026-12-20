---
title: RealSI en2zh — the three matched models on spontaneous real-world speech
type: experiment
tags: [realsi, test-set, spontaneous-speech, domain-transfer, consensus, hibiki, word-align, xcomet, metricx]
sources:
  - /home/haolingp/slurm_runs/realsi_eval_20260926/ (infer_realsi.sh, eval_realsi.sh, eval_realsi.sbatch, sig_realsi.sbatch, significance_report.txt, significance*.tsv, run_manifest.txt)
  - /home/haolingp/slurm_runs/hibiki_paper_alleval_20261006/realsi/ (2026-10-06: 8 models, realsi_score.sbatch, significance*.tsv) and final_report.txt
  - /data/group_data/li_lab/siqiouya/datasets/RealSI/ (README.md; data/en2zh prepared by Siqi)
created: 2026-09-26
updated: 2026-12-20
---

# RealSI en2zh: spontaneous real-world speech

> **Note (added 2026-12-20):** per-sentence p-values on talk sets (ACL, Simul-tst, RealSI) are too optimistic: two draws of the same model already differ at p .003 on ACL ([[2026-12-seed-and-decode-noise]]). Read these effects against that noise unit.
> **Note (added 2026-12-20):** scores on this page come from the 2026-09/10 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

**RealSI** (ByteDance, released with the CLASI system, arXiv 2407.21646; annotations CC BY 4.0): 10 clips of public
videos, 10 domains (technology, health, education, finance, law, environment, entertainment, science, sports, art),
3–7 min each; **spontaneous, unprepared speech** with fillers, restarts and accents. en2zh: 44 min, 346 sentence
segments. A third speech style beyond our audiobook training data and the prepared talks of ACL 60/60 / Simul-tst.

## Setup
Identical to ACL 60/60: run-local copies of `infer_slurm.sh` and `eval_all_ckpts.sh` with only the data paths and
output folder (`evaluation/realsi_en2zh`) changed (an adversarial review confirmed the decoding, agent and OmniSTEval
call are byte-identical); Siqi's prepared files (`sources.txt`, `targets.txt`, `metadata.yaml`, `*_sentences.txt`);
then per-sentence XCOMET-XL (reproduces the official corpus COMET to 0.00005) and MetricX-24 reference mode with paired
significance (Holm over 3 pairs), as in [[2026-09-trained-model-significance]]. Models: consensus v5, word-align matched,
Hibiki-Qwen3.6 matched (w0.2).

## Results

| chunk | consensus v5 (XCOMET / BLEU / YAAL) | word-align matched | Hibiki matched |
|---|---|---|---|
| 960 | .715 / 28.3 / 1693 | .705 / 26.6 / 1411 | .704 / 26.6 / 1862 |
| 1920 | .728 / 28.2 / 2236 | .740 / 28.7 / 1985 | .733 / 27.1 / 2298 |
| 2880 | .726 / 28.9 / 2746 | .745 / 29.5 / 2391 | .726 / 27.8 / 2699 |
| 3840 | .730 / 28.8 / 3176 | .741 / 29.2 / 2941 | .734 / 27.3 / 3212 |
| avg XCOMET / MetricX-ref (↓) | .725 / 3.68 | **.733 / 3.43** | .725 / 3.63 |

- XCOMET: consensus − word-align −0.008 on the average (Holm 0.08); significant only at 2880 ms (−0.020, Holm 0.014).
  Consensus ≈ Hibiki everywhere.
- MetricX: word-align matched is better than consensus (−0.25, Holm 0.0009; at 2880 / 3840 ms Holm ≤ 0.002) and than
  Hibiki (−0.19, Holm 0.002).
- BLEU: no consensus advantage over word-align (unlike ACL / Simul-tst, where it leads by 2–7); it is still +1.1…+1.7 over Hibiki matched at every chunk (28.3 / 28.2 / 28.9 / 28.8 vs 26.6 / 27.1 / 27.8 / 27.3), and +1.7 over word-align at 960 only.
- Word-align also runs at the lowest latency.

## How to read it
- Consistent with [[data-quality-and-domain-transfer]] (B): consensus's in-domain advantage does not transfer to
  spontaneous speech either. Here even the BLEU edge it keeps on prepared talks disappears.
- Word-align matched doing best on spontaneous speech is unexplained; a guess is that its source-order-following release
  copes better with fragmentary, disfluent input. Small set (346 sentences), so single-chunk differences are fragile.
- Scores are much lower than on ACL (XCOMET ~.73 vs ~.80): a harder, out-of-domain set for all three.

## Sources
- [[data-quality-and-domain-transfer]], [[2026-09-trained-model-significance]], [[2026-09-gigaspeech-indomain-check]]

## 2026-10-06: a standard test set — the 12.5k and 20k trios and the new Hibiki

Haoling (2026-10-06) made RealSI a standard test set. Same pipeline as above, 8 models. **Note (2026-12-20):** the "consensus", "word-align" and "old Hibiki" rows below are the even-mix retrains and the baselines rebuilt on their utterances, not the three matched models of the first table (e.g. 12.5k consensus .714 / .724 / .729 / .735 vs the matched-trio consensus .715 / .728 / .726 / .730):
- the 12.5k and 20k trios of [[2026-10-even-mix-method-comparison]];
- the paper-consistent Hibiki at both sizes ([[hibiki-baseline-vs-paper]]).

Per-chunk numbers and paired tests (new Hibiki − other) are in `hibiki_paper_alleval_20261006/final_report.txt`. The
paired pairs for all systems are in `realsi/significance.tsv`; that file holds only the 20k pairs, because the 12.5k
block was overwritten.

RealSI en2zh, 12.5k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.721 / 0.169 / 0.23 · 25.9 · 2746 | 0.721 / 0.165 / 0.23 · 26.6 · 2834 | 0.709 / 0.179 / 0.25 · 26.0 · 3298 | 0.712 / 0.176 / 0.25 · 25.2 · 3556 |
| old Hibiki | 0.714 / 0.169 / 0.24 · 26.2 · 2032 | 0.728 / 0.171 / 0.23 · 26.6 · 2135 | 0.732 / 0.164 / 0.22 · 27.2 · 2607 | 0.740 / 0.164 / 0.22 · 27.5 · 3004 |
| consensus | 0.714 / 0.161 / 0.23 · 25.9 · 1666 | 0.724 / 0.165 / 0.23 · 27.6 · 2119 | 0.729 / 0.166 / 0.23 · 28.7 · 2660 | 0.735 / 0.169 / 0.23 · 29.3 · 3201 |
| word-align | 0.680 / 0.181 / 0.27 · 25.5 · 1303 | 0.722 / 0.159 / 0.22 · 27.8 · 1894 | 0.738 / 0.161 / 0.22 · 28.5 · 2287 | 0.744 / 0.150 / 0.20 · 28.2 · 2818 |

RealSI en2zh, 20k (XCOMET-XL mean / SD / CV · BLEU · LongYAAL ms)

| system | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| new Hibiki | 0.710 / 0.170 / 0.24 · 25.6 · 2512 | 0.716 / 0.176 / 0.25 · 26.2 · 2777 | 0.709 / 0.177 / 0.25 · 25.4 · 3188 | 0.720 / 0.176 / 0.24 · 25.8 · 3420 |
| old Hibiki | 0.717 / 0.167 / 0.23 · 25.2 · 1546 | 0.720 / 0.174 / 0.24 · 26.1 · 2110 | 0.726 / 0.177 / 0.24 · 27.0 · 2554 | 0.736 / 0.168 / 0.23 · 27.1 · 2974 |
| consensus | 0.716 / 0.166 / 0.23 · 26.8 · 1672 | 0.726 / 0.157 / 0.22 · 28.4 · 2261 | 0.732 / 0.163 / 0.22 · 28.7 · 2694 | 0.743 / 0.161 / 0.22 · 28.8 · 3202 |
| word-align | 0.704 / 0.170 / 0.24 · 26.7 · 1422 | 0.734 / 0.166 / 0.23 · 29.0 · 1916 | 0.738 / 0.164 / 0.22 · 28.6 · 2379 | 0.749 / 0.155 / 0.21 · 28.7 · 2863 |

- **Word-align** is best at 2880 / 3840 at both sizes and is the fastest. Consensus and the old Hibiki are within ~.01
  of it.
- **The new Hibiki** is the slowest at every chunk (+0.4 to +1.0 s over the old Hibiki) and the worst at 2880 / 3840:
  - XCOMET −.016 to −.032 vs each other system (Holm < .05 in 9 of 12 cells);
  - at matched latency, −.009 to −.034 XCOMET.
- Spontaneous speech scores much lower than the talks for every system (XCOMET ~.68–.75 vs .78–.88; BLEU 25–29).

