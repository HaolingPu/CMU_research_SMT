---
title: EAST and Simul-MuST-C on the v3c set - why they score low, and the punctuation-fix rerun
type: experiment
tags: [east, salami, simul-must-c, baseline, v3c, qe, punctuation, monotonic, xcomet, bleu]
sources:
  - /home/haolingp/slurm_runs/east_salami_v3c_20261015/ (east_gen.py, salami_gen.py, build_trajectories.py, build_trajectories_punct.py, post_punct.sbatch, diagnose_east_salami.py, run_manifest.txt)
  - /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/east_salami_v3c_20261015/ (east/, salami/, trajectories/)
  - ../codes/gigaspeech/fix_llm_raw.py
  - ../codes/gigaspeech/east/stage1_llm.sh (archived: tag archive/consensus-v3-r8-st-20261212)
  - ../codes/gigaspeech/salami/stage1_llm.sh (archived: tag archive/consensus-v3-r8-st-20261212)
  - EAST paper, arXiv 2504.09570 (Fu et al., 2025), section 3.1
  - Simul-MuST-C paper, EMNLP 2024 (Makinae et al.), sections 3.1-3.2
created: 2026-10-16
updated: 2026-12-20
---

# EAST and Simul-MuST-C on the v3c set: why they score low

> **Retired data (note 2026-12-20):** v3 / v3c was retired 2026-10-29 and v4 replaces it ([[2026-10-v3-retired]]); the EAST / Simul-MuST-C v4 results (and German, Japanese) are in [[2026-10-retrain-results-notes]]. The no-QE-filter decision below still stands.

## Setup

Both baselines were reproduced on the same 12,500 v3c training rows (same English, same audio clips) as word-align,
ST, WA-hold, WT and Hibiki (2026-10-15, Haoling). The Chinese is **not** the shared reference: each method writes its
own target with the consensus translator (Qwen3.6-35B-A3B-FP8, thinking off, temperature 0.6 / top-p 0.95 / top-k 20),
using the paper prompts (`east_gen.py` = [[east]] low-latency segments, `salami_gen.py` = [[salami]] segmented
pairs). `build_trajectories.py` writes each Chinese segment at the 960 ms step where the last English word of its
source segment is heard. EAST: 868 rows (6.9 %) whose segments do not reproduce the source are written at the last
step; SALAMI: 19 rows had no output, so it trains on 12,481 rows. Haoling judged both negligible.

## Results (960 ms, before the punctuation fix)

| System | ACL XCOMET / BLEU | Simul-tst XCOMET / BLEU | RealSI XCOMET | Hard-222 XCOMET / sense | Control XCOMET |
|---|---|---|---|---|---|
| ST | .784 / 47.1 | .849 / 44.3 | .726 | .819 / .667 | .868 |
| word-align | .764 / 45.0 | .830 / 42.9 | .693 | .757 / .414 | .837 |
| EAST | .695 / 42.1 | .780 / 45.1 | .615 | .666 / .392 | .787 |
| Simul-MuST-C | .701 / 42.8 | .790 / 45.1 | .636 | .697 / .423 | .815 |

Last on every set by XCOMET, yet the highest BLEU on Simul-tst (tied with Hibiki).

## Diagnosis (`diagnose_east_salami.py`, job 10830841)

Training targets, XCOMET-XL on a seeded 1,000-row sample. "QE" = source + text only, the reference scored the same
way, so the three are comparable:

| Training target | XCOMET QE | XCOMET vs reference | punct / 100 chars | ends in 。？！ | order vs reference |
|---|---|---|---|---|---|
| reference (word-align / ST / WA-hold / WT / Hibiki) | **.832** | – | 8.0 | 100 % | 1.00 |
| EAST | .705 | .764 | 5.7 | 99.6 % | .877 |
| SALAMI | .741 | .801 | **4.0** | **61 %** | .903 |

("order" = character LCS with the reference / characters shared with it.)

Causes, in order of size:

1. **Monotone translation by design.** Both prompts ask for translation that follows English order ("monotonically
   while making the translation grammatically tolerable"). Targets: "去除那顽固污渍从白衬衫上", "投下长长的影子在潮湿的石墙上",
   "一旦他宣称波斯王位之后" at the end of the sentence. The trained models copy it: "支付纸和粉笔从自己的口袋里", "赢得了席位以九十票".
2. **Weaker generator than the papers.** The papers used GPT-4 (EAST) / GPT-4o (Simul-MuST-C); here Qwen3.6 without
   thinking, so translation errors show up in forced monotone order: Leo → 狮子座, "cracked down one side" → 严厉整治.
3. **SALAMI missing punctuation — our adaptation, not the method.** The paper's target is the LLM's third step, the
   segments joined into one fluent sentence (`output`). We need per-segment timing, so we concatenate the segment
   translations, which mostly carry no punctuation. Test outputs inherit it: ACL 1.9 punctuation marks per 100
   characters vs ST 7.3; sentence-final marks 22 % vs 71 %.

**Why BLEU is high and XCOMET low on Simul-tst:** monotone output keeps each phrase's characters and only puts the
phrases in English order. Character n-gram BLEU barely notices; XCOMET marks the order and the missing punctuation
as errors. The EAST paper makes the same point about BLEU vs COMET/BLEURT in its results discussion. See [[comet-vs-bleu-ranking]].

## QE filter: not part of either paper (decision 2026-10-16)

- EAST (arXiv 2504.09570, section 3.1): GPT-4 data, only "simple length filtering" (source and target chunk counts
  must match). The reproduction does the equivalent check: rows whose segments do not reproduce the source are written
  offline.
- Simul-MuST-C (EMNLP 2024): GPT-4o rewrite of MuST-C, no filtering described. COMET-QE appears only as an
  evaluation metric.
- The MetricX-24 QE filter (keep prediction ≤ 3.0) is **our own** earlier data pipeline
  (`../codes/gigaspeech/README.md`, `filter_metricx_gigaspeech.py`), see [[metricx]].

Haoling: the baselines follow their papers, so **no QE filter**. It would also roughly halve the rows and break the
same-12,500-rows comparison. **Contradiction with the earlier plan:** [[2026-09-east-simulmustc-pool-regeneration]]
(2026-09-23) regenerated both baselines "following each method's own pipeline with its QE filter" (≤ 3.0 / ≤ 5.0).
That QE step was ours, not the papers'. The 2026-10-16 decision supersedes it for the v3c comparison.

**Why the QE layer is gone (Haoling, 2026-10-16).**
- **GigaSpeech era: QE kept.** The method was reference-free: the LLM wrote the target itself, so a QE filter (MetricX)
  checked that text.
- **Hard-ambiguity set: QE dropped.** The method became reference-based. Word-align, ST, WA-hold, WT and Hibiki only
  decide *when* to write the reference, so their target text is the reference, which was already cleaned when the
  dataset was built. There is no generated text left for a QE layer to check.
- **Baselines: no QE either.** EAST and Simul-MuST-C follow their papers, which use none.
- **Project direction (Haoling, 2026-10-16):** the GigaSpeech reference-free line is paused for now; work continues only on the hard-ambiguity dataset, so there is no QE layer in the current pipeline.

The v3c pipeline has no MetricX QE filter anywhere: no `metricx` call in `ambiguity_v3_20261010/`,
`extra_20261013/`, `train_ambiguity_wave4_20261013/` or `east_salami_v3c_20261015/`.

**MetricX as an evaluation metric (added 2026-10-16).** MetricX-24 hybrid XL in reference mode was already scored on
the hard and control sets (`faa_eval_*/score_system.sbatch`), but on the 288-item version only. It is now scored for
the v3c systems on every test set:
- **ACL 60/60, Simul-tst and RealSI:** from the 960 ms resegmented outputs.
- **Hard set:** the 222 cleaned items; the 15 edited references are re-scored.

Run: `/home/haolingp/slurm_runs/metricx_v3c_20261016/` (`metricx_v3c.py`, `metricx_v3c.sbatch`), array 10831272,
summary 10831273. Table: `/data/user_data/haolingp/data_synthesis/outputs/gigaspeech/metricx_v3c_20261016/metricx_v3c_seg960.tsv`.
Lower is better (0–25).

## Punctuation fix rerun (2026-10-16, Haoling: "就原来那个仓库里面有的标点问题 … 两个都可以")

`build_trajectories_punct.py` passes every row through the old pipeline's punctuation step, with the same flags
`stage1_llm.sh` uses for both methods (`--sync_zh_punct --zh_punct_allow_insert`):

- `restore_punct` puts the English segment punctuation back from the source.
- `sync_zh_punct_with_en` then gives each Chinese segment whose English segment ends in . ? ! , ; : the matching
  Chinese mark. It moves the mark from the head of the next segment when one is there, and inserts one otherwise.
  See `../codes/gigaspeech/fix_llm_raw.py:194`.

No row is dropped: SALAMI's `--filter_zh_punct` drop step is not run. Timing is unchanged (the mark is written with
its segment).

| | rows changed | marks added | rows |
|---|---|---|---|
| EAST → eastpunct | 2,656 | 2,854 | 12,500 |
| SALAMI → simulmustcpunct | 6,300 | 12,477 | 12,481 |

Inner commas between English segments that have no punctuation are not added. For example,
"宿主保持异常冷静尽管寄生虫…" stays as it is.

Training on lilab: eastpunct 10830973, simulmustcpunct 10830978 (copies of `train_v3c_wordalign_s.sh`, only
`EXP_NAME` and dataset changed). Evals chain through launchers 10830974 / 10830979; RealSI scoring and the clean-222
rescoring are run by hand (not in `v3c_eval_waiter.sh`).

**Results (2026-10-17):**

| System | ACL XCOMET / BLEU / LAAL | Simul-tst | RealSI | Hard-222 XCOMET / sense | Control XCOMET | MetricX ACL / TST / RealSI / hard / control |
|---|---|---|---|---|---|---|
| EAST | .695 / 42.1 / 1,474 | .780 / 45.1 / 1,336 | .615 / 24.6 / 1,499 | .666 / .392 | .787 | 4.30 / 3.11 / 5.48 / 4.84 / 3.12 |
| EAST + punct fix | .702 / 42.4 / 1,422 | .777 / 45.7 / 1,573 | .622 / 24.5 / 1,391 | .672 / .419 | .791 | 4.22 / 3.20 / 5.42 / 4.72 / 2.97 |
| Simul-MuST-C | .701 / 42.8 / 1,639 | .790 / 45.1 / 1,620 | .636 / 23.9 / 1,815 | .697 / .423 | .815 | 4.42 / 3.18 / 5.45 / 4.42 / 2.67 |
| Simul-MuST-C + punct fix | .727 / 45.3 / 1,653 | .807 / 48.1 / 1,639 | .658 / 25.3 / 1,767 | .716 / .437 | .834 | 3.84 / 2.75 / 4.78 / 4.01 / 2.56 |

- **Simul-MuST-C:** the fix helps clearly (+.017 to +.026 XCOMET everywhere, MetricX −0.4 to −0.7).
- **EAST:** barely moves; its targets lacked far fewer marks.
- **Both stay last:** even fixed, Simul-MuST-C is below word-align on the main sets (ACL .727 vs .764) and the hard
  set (.716 vs .757). Its control score (.834) is level with word-align (.837).
- **What remains is the monotone order:** the gap that is left comes from English-order targets and the weaker
  generator, not from punctuation.
- **Reported rows from now on:** the results page and [[2026-10-v3c-retrain-results]] use the punctuation-fixed rows.


## Related
- [[east]], [[salami]], [[synthesis-pipeline]], [[metricx]], [[comet-vs-bleu-ranking]], [[simul-tst-common]],
  [[2026-09-east-qwen36-teacher-results]], [[2026-09-east-simulmustc-pool-regeneration]], [[2026-10-ambiguity-sampler-v3]]

## Updates
- 2026-10-16: all systems' tables incl. MetricX: [[2026-10-v3c-retrain-results]].
