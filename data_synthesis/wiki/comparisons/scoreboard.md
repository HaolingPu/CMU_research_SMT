---
title: Checkpoint Scoreboard (ACL 6060 dev)
type: comparison
tags: [eval, results, scoreboard]
sources:
  - ckpts/infinisst-omni/
created: 2026-06-01
updated: 2026-12-20
---

# Checkpoint Scoreboard (ACL 6060 dev)

> **Historical (note 2026-12-20):** this is the ACL-dev scoreboard of the 2026-06 to 2026-10 checkpoints, not of all trained checkpoints. Current systems (the v6 arms, the baselines on the same rows) are in [[2026-12-v6-results-notes]], [[2026-12-data-composition-ablation]], [[2026-12-baselines-on-v6]] and [[2026-12-single-sentence-pivot]].
> **Ranking rule superseded (2026-12-08):** the Gemma 4 judge (WMT26 GEMBA-ESA, no reasoning) leads every table, XCOMET second; compare at each latency, never averaged over chunk sizes; report mean / SD / CV. See [[2026-11-test-sets-and-eval-rules]].
> **BLEU caveat:** the BLEU columns come from `segmentation_output/scores.tsv` written before 2026-09-14, when OmniSTEval NFKC-normalised hypotheses but not references (4-8 BLEU, different per system; [[checkpoint-evaluation]]); re-scores are in `segmentation_output_nfkc/`. COMET is unaffected.

Performance of trained [[infinisst-omni]] checkpoints on [[acl-6060]] dev, via
[[checkpoint-evaluation]]. Numbers are from each checkpoint's **latest** version's
`evaluation/acl_6060/<lang>/seg<N>/segmentation_output/scores.tsv` (omnisteval longform;
COMET = `Unbabel/XCOMET-XL`). **Latency = LongYAAL (CU)**, char-level ms (lower = faster).
Rank by **COMET** ([[comet-vs-bleu-ranking]]), not BLEU.

Source of truth: `ckpts/infinisst-omni/<exp>/<version>-hf/evaluation/`.
Chunk-level SimulEval BLEU + StreamLAAL (the pre-June metric family, ~5 BLEU higher) lives in
[[chunk-bleu-streamlaal-scoreboard]].

## Reading the board (key observations)
- **BLEU ≠ COMET.** [[east]] variants (`EAST-even`, `EAST-lowonly`) post the highest zh **BLEU**
  (43–47) but mediocre **COMET** (0.69–0.79) — surface match without semantic quality.
- **hibiki** (ref-based, sees the reference, cf. [[consensus-timing]] note) tops the ref-based COMET
  (0.820 @ seg3840); its BLEU (46.76) is level with `EAST-even` (46.83) — expected for a ref-based system.
- Among **ref-free** systems, the `consensus-top5-axis5` family ([[consensus-timing]]) is the
  COMET leader (~0.817 @ seg3840) at much lower BLEU — it trades BLEU for COMET as designed.
  `top5-axis5` (5-axis, 20 futures) beats the futures=200 baseline `topk5` (0.806) at every
  latency, and soft-vote/100-future scaling don't help — see [[2026-06-consensus-axis5-vs-futures200]].
- **PA-40k** is a strong rule-based point (COMET ~0.81); **LA** ([[la-n-vs-wait-k]]) collapses at
  seg960 (burst mode: zh LA2 BLEU 5.6, latency 7200ms) — exclude seg960 for LA.
- **2026-09 ambiguity run** ([[2026-09-ambiguity-fsetv2-40k]]) is an **uncontrolled,
  exploratory 17,306-example result**, not a fair comparison with the 12,500-example
  baselines. Its matched `-n12500-seed42` rerun (jobs 10328626–10328628) gives ACL BLEU 40.78 / 47.41 / 48.48 / 48.42,
  XCOMET .767 / .791 / .803 / .799, LongYAAL 1431 / 2126 / 2756 / 3243 ms at seg 960 / 1920 / 2880 / 3840
  ([[2026-09-boundary-pilot-three-cases]], [[consensus-method-evolution]]). Do not promote
  the 47.8 BLEU result as the primary result. Seg960 on Simul-tst is also degenerate.
- **`top5-axis5` is trained on the OLD ASR** (`asr_filtered`) and is the canonical **old-asr+QE
  baseline**. Re-timing with a **new Qwen-ASR (sentsplit)** regresses every latency by −4–6 BLEU /
  −0.05 COMET; period-fix recovers only ~+1 BLEU. The `FULL40k-win3*` and `top5-axis5-qwenasr*` rows
  below are the regressed new-asr runs — see [[2026-06-qwenasr-asr-regression-periodfix]].

## en→zh
| checkpoint | seg | BLEU | chrF | COMET | LongYAAL(CU) |
|---|---|---|---|---|---|
| consensus-ambiguity-fsetv2 **(exploratory, unmatched 17,306)** | 1920 | 45.69 | 39.78 | 0.787 | 1970 |
| consensus-ambiguity-fsetv2 **(exploratory, unmatched 17,306)** | 3840 | 47.81 | 40.71 | 0.798 | 3031 |
| consensus-top5-axis5 (OLD asr, baseline) | 1920 | 39.61 | 35.64 | **0.808** | 2176 |
| consensus-top5-axis5 (OLD asr, baseline) | 3840 | 40.14 | 35.77 | **0.817** | 3107 |
| consensus-FULL40k-win3 (NEW asr, +pfix) | 1920 | 35.47 | 33.50 | 0.761 | 1551 |
| consensus-FULL40k-win3 (NEW asr, +pfix) | 3840 | 34.22 | 32.50 | 0.765 | 2264 |
| consensus-FULL40k-win3-nopfix (NEW asr) | 3840 | 33.78 | 32.47 | 0.763 | 2159 |
| consensus-top5-axis5-qwenasr-fixed (NEW asr) | 1920 | 36.12 | 32.68 | 0.777 | 1660 |
| consensus-top5-axis5-qwenasr (NEW asr) | 3840 | 32.69 | 31.43 | 0.755 | 2130 |
| consensus-top5-axis5-fut100_n100 | 3840 | 39.30 | 36.01 | 0.816 | 2757 |
| consensus-top5-axis5-sv | 3840 | 38.65 | 34.78 | 0.812 | 2894 |
| consensus-topk5_v2 | 2880 | 38.03 | 34.46 | 0.814 | 2519 |
| consensus-topk5_k4 | 3840 | 39.33 | 35.89 | 0.814 | 2842 |
| consensus-topk5 | 3840 | 37.42 | 33.64 | 0.806 | 2855 |
| hibiki (ref-based) | 3840 | 46.76 | 40.54 | **0.820** | 3326 |
| PA-40k | 1920 | 40.62 | 35.94 | 0.809 | 1954 |
| LA-40k-seg14-LA2 | 3840 | 28.40 | 30.80 | 0.780 | 2772 |
| EAST-even | 3840 | 46.83 | 39.36 | 0.789 | 3533 |
| EAST-lowonly | 3840 | 42.13 | 35.53 | 0.728 | 2998 |
| Simul-MuST-C-fixed-v2 | 3840 | 45.85 | 38.77 | 0.763 | 3184 |

_(Per-checkpoint full seg960/1920/2880/3840 rows live in each `…-hf/evaluation/` dir; the table
above shows headline seg points. LA-40k-s and LA-40k-seg13 have no eval output at the standard
path — no eval output was ever recorded, and no later page uses these two.)_

## en→zh on Simul-tst-COMMON (monotonic refs; seg 960/1920/2880/3840)

| checkpoint | BLEU | COMET | LongYAAL(CU) |
|---|---|---|---|
| consensus-ambiguity-fsetv2 (exploratory, unmatched 17,306) | 20.8†/42.8/45.0/45.9 | .769†/.840/.857/.860 | 15495†/2078/2442/2884 |
| consensus-top5-axis5 | 27.5/32.1/34.1/34.2 | .831/.859/.867/**.872** | 3535/1543/2409/2855 |
| hibiki (ref-based) | 38.3/40.4/40.8/41.1 | .838/.861/.866/.869 | 1282/1849/2429/2870 |
| EAST-even | 40.1/43.7/44.2/43.6 | .765/.817/.837/.846 | 1107/1900/2620/3243 |
| PA-40k | 25.1/32.3/34.0/33.6 | .805/.847/.859/.855 | 7274/2570/2491/2756 |

† degenerate (len ratio 1.89, rep-4gram .30). Sources: [[2026-07-simul-tst-common-rescore]], [[2026-09-ambiguity-fsetv2-40k]].

## en→ja
| checkpoint | seg | BLEU | chrF | COMET | LongYAAL(CU) |
|---|---|---|---|---|---|
| EAST-latency2mult | 2880 | 27.92 | 39.87 | 0.708 | 2875 |
| EAST-latency2mult | 3840 | 28.43 | 40.33 | **0.743** | 3561 |
| EAST-low | 3840 | 23.17 | 36.91 | 0.645 | 3059 |
| Simul-MuST-C | 3840 | 23.84 | 35.24 | 0.591 | 3554 |

## en→de
| checkpoint | seg | BLEU | chrF | COMET | LongYAAL(CU) |
|---|---|---|---|---|---|
| EAST-latency2mult | 2880 | 33.96 | 66.36 | **0.909** | 4720 |
| EAST-latency2mult | 3840 | 34.07 | 65.55 | 0.903 | 5595 |
| EAST-low | 3840 | 25.61 | 63.57 | 0.888 | 3046 |
| Simul-MuST-C | 3840 | 27.97 | 64.87 | 0.885 | 3293 |

## Turn-end-fixed arms and the 2026-09 controls
The current comparison set (all `empty_turn_end_w0.2`, scored uniformly with NFKC on both sides) is in
[[2026-09-bleu-xcomet-gap-analysis]]: consensus v5 leads corpus BLEU by 3–7 (hibiki) / 6–11 (word-align) at tied
XCOMET on both sets. New rows since: word-align w0.5/w0.2 ([[2026-09-wordalign-turnend-retrain]]),
Hibiki-Qwen3.6 ([[2026-09-hibiki-qwen36-translator-control]]), word-align matched
([[2026-09-wordalign-matched-utterances]]). The earlier "hibiki tops zh BLEU" observation above predates the
Qwen3.6 probe and the NFKC fix.

## Related
- [[checkpoint-evaluation]], [[latency-quality-tradeoff]], [[comet-vs-bleu-ranking]],
  [[infinisst-omni]], [[consensus-timing]], [[la-n-vs-wait-k]], [[east]], [[acl-6060]],
  [[2026-07-anchor-smoke500-sweep]], [[2026-09-ambiguity-fsetv2-40k]].

## Sources
- results: `ckpts/infinisst-omni/<exp>/<version>-hf/evaluation/acl_6060/<lang>/seg<N>/segmentation_output/scores.tsv`

## Updates
- 2026-10-16: v3c retrain scoreboard (960 ms, cleaned hard-222, MetricX added): [[2026-10-v3c-retrain-results]].
