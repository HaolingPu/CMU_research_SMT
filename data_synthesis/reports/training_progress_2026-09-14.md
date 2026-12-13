# Training and evaluation audit — September 14, 2026

Live BABEL snapshot: 11:19–11:23 EDT. Source: actual checkpoint segmentation_output/scores.tsv files, instances.log outputs, Slurm accounting, and run manifests. Older September 12 notes still mark v5 pending; that status is superseded by this audit. No jobs or training settings were changed.

## Current progress

- V5 synthesis: 34,999/35,000 unique utterances, one explicitly allowed missing case; no duplicates/unreadable outputs according to the passed decode gate. Survivor pool 15,728; training manifest exactly 12,500 rows.
- V5 w0.5 training 10424388_2 and w0.2 training 10424390_2 completed September 13. Both exports have all eight completed evaluations (two datasets × four segment sizes). The final w0.2 Simul-tst evaluation completed September 14 at 00:08 EDT.
- Hibiki, EAST-even, and Simul-MuST-C w0.2 retrains and both evaluations finished by 08:23 EDT September 14. Their w0.5 versions were already evaluated.
- Remaining work: stock/no-fix Simul-MuST-C Simul-tst evaluation, inference array 10439328. At 11:21 EDT tasks 1 and 3 were running; 2 and 4 were priority-pending. Eval 10439329 is intentionally held until verification 10439330 confirms all 27 talks at all four segment sizes. These are missing results, not zero scores.

## Interpretation

**V5 is not the best overall.** It is a competitive improvement over v4 in several settings, especially Simul-tst XCOMET, but the leading method depends on the dataset, segment size, loss weight, and quality/latency tradeoff.

- Among the primary families in this audit, v4 w0.5 retains the highest XCOMET at 960 ms on both datasets. Stock Hibiki leads ACL XCOMET at 1920, 2880, and 3840 ms. V5 w0.5 leads Simul-tst at 1920 ms; Hibiki w0.5 leads Simul-tst at 2880 and 3840 ms.
- Within the consensus family, v5 w0.5 now narrowly exceeds v2 at ACL 2880 (.8122 vs .8117), but v2 remains ahead at 1920 and 3840. Tiny differences are numerical rankings, not demonstrated statistical significance.
- Matched weight 0.2: v5 exceeds v4 Simul-tst XCOMET at all four sizes (+.0056/+.0062/+.0013/+.0070), but BLEU falls at 1920 and 2880. CU latency increases at every size on both datasets.
- Matched weight 0.5: v5 improves ACL XCOMET at 2880/3840 and Simul-tst at 1920/2880/3840. ACL 960 regresses by 3.1354 BLEU and .0214 XCOMET. One ACL talk has only 58% as many output characters as its reference; the shorter measured CU latency is not evidence of an unqualified efficiency improvement.
- The loss fix is not uniformly beneficial. It substantially restores v3 Simul-tst performance, but v3 w0.2 ACL 1920 collapses to 24.23 BLEU / .7045 XCOMET, while w0.5 also has severe ACL regressions. EAST shows modest semantic gains, and Hibiki often retains its strongest ACL scores without the fix.
- Reference-based teacher replacements are also complete. Qwen3.6 EAST lowers XCOMET at all eight settings versus original EAST; Qwen3.6 Simul-MuST-C lowers ACL XCOMET at 1920–3840, while the original no-fix Simul-tst control remains pending.

## Reading the tables

All score tables use the official longform segmentation_output results, not chunk-level scores. XCOMET is the project primary quality metric; larger BLEU/chrF/XCOMET is better. Segment size is an inference setting, not measured latency. LongYAAL (CU) excludes computation; LongYAAL (CA) includes computation. Both are milliseconds. Negative or very large historical latency values are preserved rather than interpreted as improvements.

Weights w0.2 and w0.5 are the empty-turn-end training loss weights. Stock means no such fix. V2–v5 consensus runs use 12,500 training rows; v1 uses 12,764 and Hibiki 12,872 according to the project training census. The 17,306-row exploratory v3 run is reported separately and excluded from headline comparisons. Identical row counts do not mean identical training utterance sets. V5 changes both the oracle voter and probe sampling and changes survivor selection, so this is not a one-factor causal ablation.

Reference-based means the synthesis procedure uses a target-language reference (Hibiki, EAST, Simul-MuST-C). V5 is target-reference-free at its consensus-generation step, but uses the true future English continuation during offline synthesis: call it oracle-assisted rather than future-blind. Shared filtering also uses the frozen reference for length filtering. These labels do not mean that evaluation references are supplied to the trained streaming model.

## ACL 6060 dev

### BLEU

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 38.58 | 43.61 | 46.35 | 47.84 |
| EAST-even / stock | 39.36 | 43.59 | 45.42 | 46.83 |
| EAST-even / w0.2 | 38.82 | 43.55 | 45.34 | 46.16 |
| EAST-even / w0.5 | 39.70 | 43.97 | 45.07 | 46.08 |
| Hibiki / stock | 43.02 | 45.70 | 46.25 | 46.76 |
| Hibiki / w0.2 | 42.98 | 45.46 | 46.43 | 46.90 |
| Hibiki / w0.5 | 42.94 | 44.81 | 44.19 | 45.43 |
| Simul-MuST-C Qwen3.6 teacher / stock | 38.05 | 43.64 | 44.45 | 44.44 |
| Simul-MuST-C-v2 / stock | 37.05 | 43.28 | 45.01 | 45.85 |
| Simul-MuST-C-v2 / w0.2 | 42.07 | 44.63 | 44.86 | 45.26 |
| Simul-MuST-C-v2 / w0.5 | 43.77 | 45.08 | 44.73 | 45.07 |
| v1 futures-200 / stock | 32.44 | 35.21 | 34.73 | 37.42 |
| v2 five-axis / stock | 34.91 | 39.61 | 40.12 | 40.14 |
| v3 ambiguity 12.5K / stock | 40.78 | 47.41 | 48.48 | 48.42 |
| v3 ambiguity 12.5K / w0.2 | 42.94 | 24.23 | 46.89 | 49.15 |
| v3 ambiguity 12.5K / w0.5 | 28.81 | 31.29 | 41.39 | 48.91 |
| v3 ambiguity 17,306 (unmatched) / stock | 37.05 | 45.69 | 47.16 | 47.81 |
| v4 sentence boundary / w0.2 | 43.37 | 46.35 | 48.52 | 48.82 |
| v4 sentence boundary / w0.5 | 45.03 | 46.75 | 48.95 | 48.40 |
| v5 oracle + sampled probe / w0.2 | 45.57 | 47.55 | 48.55 | 48.67 |
| v5 oracle + sampled probe / w0.5 | 41.89 | 47.79 | 49.30 | 48.71 |

### chrF

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 32.38 | 36.61 | 38.92 | 40.08 |
| EAST-even / stock | 32.67 | 36.41 | 38.04 | 39.36 |
| EAST-even / w0.2 | 32.21 | 36.60 | 38.08 | 38.98 |
| EAST-even / w0.5 | 32.81 | 36.97 | 37.87 | 38.80 |
| Hibiki / stock | 36.76 | 39.00 | 39.57 | 40.54 |
| Hibiki / w0.2 | 36.58 | 38.78 | 39.88 | 40.30 |
| Hibiki / w0.5 | 36.62 | 38.26 | 37.86 | 39.22 |
| Simul-MuST-C Qwen3.6 teacher / stock | 33.33 | 37.00 | 37.29 | 37.16 |
| Simul-MuST-C-v2 / stock | 33.36 | 36.82 | 38.05 | 38.77 |
| Simul-MuST-C-v2 / w0.2 | 35.85 | 37.84 | 38.17 | 38.10 |
| Simul-MuST-C-v2 / w0.5 | 36.98 | 38.07 | 37.85 | 37.94 |
| v1 futures-200 / stock | 31.67 | 32.59 | 32.47 | 33.64 |
| v2 five-axis / stock | 32.47 | 35.64 | 35.70 | 35.77 |
| v3 ambiguity 12.5K / stock | 36.45 | 40.45 | 41.31 | 41.61 |
| v3 ambiguity 12.5K / w0.2 | 36.32 | 28.92 | 39.53 | 41.86 |
| v3 ambiguity 12.5K / w0.5 | 27.88 | 30.30 | 35.89 | 41.43 |
| v3 ambiguity 17,306 (unmatched) / stock | 36.08 | 39.78 | 40.48 | 40.71 |
| v4 sentence boundary / w0.2 | 37.48 | 40.05 | 41.29 | 41.56 |
| v4 sentence boundary / w0.5 | 38.35 | 39.86 | 41.90 | 41.71 |
| v5 oracle + sampled probe / w0.2 | 38.45 | 41.08 | 41.68 | 41.55 |
| v5 oracle + sampled probe / w0.5 | 36.06 | 40.77 | 42.23 | 42.07 |

### XCOMET-XL

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 0.6809 | 0.7332 | 0.7578 | 0.7811 |
| EAST-even / stock | 0.6909 | 0.7442 | 0.7682 | 0.7891 |
| EAST-even / w0.2 | 0.6873 | 0.7450 | 0.7723 | 0.7914 |
| EAST-even / w0.5 | 0.6940 | 0.7647 | 0.7895 | 0.7914 |
| Hibiki / stock | 0.7800 | 0.8122 | 0.8139 | 0.8202 |
| Hibiki / w0.2 | 0.7869 | 0.8081 | 0.8124 | 0.8197 |
| Hibiki / w0.5 | 0.7909 | 0.8043 | 0.8031 | 0.8142 |
| Simul-MuST-C Qwen3.6 teacher / stock | 0.6701 | 0.7264 | 0.7351 | 0.7319 |
| Simul-MuST-C-v2 / stock | 0.6608 | 0.7385 | 0.7582 | 0.7631 |
| Simul-MuST-C-v2 / w0.2 | 0.7313 | 0.7431 | 0.7544 | 0.7531 |
| Simul-MuST-C-v2 / w0.5 | 0.7497 | 0.7464 | 0.7571 | 0.7603 |
| v1 futures-200 / stock | 0.7773 | 0.7965 | 0.7986 | 0.8059 |
| v2 five-axis / stock | 0.7867 | 0.8083 | 0.8117 | 0.8174 |
| v3 ambiguity 12.5K / stock | 0.7671 | 0.7906 | 0.8027 | 0.7987 |
| v3 ambiguity 12.5K / w0.2 | 0.7711 | 0.7045 | 0.7886 | 0.8008 |
| v3 ambiguity 12.5K / w0.5 | 0.7213 | 0.7401 | 0.7781 | 0.8065 |
| v3 ambiguity 17,306 (unmatched) / stock | 0.7481 | 0.7871 | 0.7955 | 0.7982 |
| v4 sentence boundary / w0.2 | 0.7813 | 0.7982 | 0.8088 | 0.8039 |
| v4 sentence boundary / w0.5 | 0.7930 | 0.8005 | 0.8055 | 0.8091 |
| v5 oracle + sampled probe / w0.2 | 0.7901 | 0.8003 | 0.8070 | 0.8086 |
| v5 oracle + sampled probe / w0.5 | 0.7716 | 0.8001 | 0.8122 | 0.8152 |

### LongYAAL (CU)

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 1261.42 | 2054.46 | 2783.62 | 3437.40 |
| EAST-even / stock | 1260.58 | 2061.37 | 2791.36 | 3532.86 |
| EAST-even / w0.2 | 1343.82 | 2153.13 | 2984.96 | 3694.50 |
| EAST-even / w0.5 | 1436.96 | 2457.32 | 3357.63 | 3867.71 |
| Hibiki / stock | 1512.14 | 2148.29 | 2741.83 | 3325.59 |
| Hibiki / w0.2 | 2021.12 | 2293.56 | 2734.20 | 3245.45 |
| Hibiki / w0.5 | 3092.35 | 4138.95 | 2680.77 | 3309.95 |
| Simul-MuST-C Qwen3.6 teacher / stock | 1159.45 | 1980.89 | 2642.96 | 3115.19 |
| Simul-MuST-C-v2 / stock | 1147.25 | 1989.64 | 2658.92 | 3183.76 |
| Simul-MuST-C-v2 / w0.2 | 1606.05 | 2062.44 | 2619.64 | 3147.53 |
| Simul-MuST-C-v2 / w0.5 | 1952.86 | 2169.58 | 2637.77 | 3122.69 |
| v1 futures-200 / stock | 1318.88 | 1882.68 | 2378.04 | 2855.08 |
| v2 five-axis / stock | 1461.38 | 2175.76 | 2744.98 | 3106.89 |
| v3 ambiguity 12.5K / stock | 1431.16 | 2126.21 | 2756.12 | 3243.00 |
| v3 ambiguity 12.5K / w0.2 | 4020.73 | 38397.11 | 2623.59 | 3251.10 |
| v3 ambiguity 12.5K / w0.5 | 4320.33 | -3010.55 | -3569.62 | 3294.74 |
| v3 ambiguity 17,306 (unmatched) / stock | 1344.70 | 1970.46 | 2566.01 | 3031.20 |
| v4 sentence boundary / w0.2 | 1652.74 | 2142.26 | 2694.21 | 3189.67 |
| v4 sentence boundary / w0.5 | 2181.56 | 2437.98 | 2795.72 | 3289.35 |
| v5 oracle + sampled probe / w0.2 | 1901.74 | 2257.55 | 3242.25 | 3279.70 |
| v5 oracle + sampled probe / w0.5 | 1079.12 | 2442.02 | 2795.79 | 3204.91 |

### LongYAAL (CA)

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 79585.99 | 61363.37 | 63292.43 | 49012.41 |
| EAST-even / stock | 78063.25 | 76740.31 | 73130.60 | 49714.95 |
| EAST-even / w0.2 | 76795.77 | 59887.55 | 52161.10 | 49567.62 |
| EAST-even / w0.5 | 77198.69 | 60754.70 | 73848.84 | 71076.63 |
| Hibiki / stock | 76573.48 | 60983.76 | 54012.49 | 53161.05 |
| Hibiki / w0.2 | 80261.04 | 80965.67 | 52150.35 | 51098.79 |
| Hibiki / w0.5 | 77441.84 | 62422.30 | 50280.74 | 49275.30 |
| Simul-MuST-C Qwen3.6 teacher / stock | 77839.52 | 75643.26 | 68813.33 | 49503.47 |
| Simul-MuST-C-v2 / stock | 96125.45 | 58626.56 | 73006.75 | 50264.91 |
| Simul-MuST-C-v2 / w0.2 | 78964.32 | 59239.71 | 53523.08 | 51268.78 |
| Simul-MuST-C-v2 / w0.5 | 80733.36 | 82048.80 | 50310.50 | 48958.47 |
| v1 futures-200 / stock | 93633.44 | 75062.44 | 41613.46 | 35216.47 |
| v2 five-axis / stock | 104198.87 | 61986.16 | 52704.90 | 51530.35 |
| v3 ambiguity 12.5K / stock | 78219.19 | 57777.99 | 52011.23 | 64995.04 |
| v3 ambiguity 12.5K / w0.2 | 76551.75 | 57222.43 | 52150.87 | 46154.79 |
| v3 ambiguity 12.5K / w0.5 | 73231.74 | 46694.46 | 43005.98 | 49119.73 |
| v3 ambiguity 17,306 (unmatched) / stock | 94822.01 | 62594.36 | 53073.29 | 49726.92 |
| v4 sentence boundary / w0.2 | 96714.56 | 62306.10 | 52188.90 | 50555.00 |
| v4 sentence boundary / w0.5 | 78314.50 | 59573.75 | 52483.43 | 50489.09 |
| v5 oracle + sampled probe / w0.2 | 75435.39 | 59012.33 | 52532.86 | 67590.49 |
| v5 oracle + sampled probe / w0.5 | 73225.89 | 57667.52 | 68867.99 | 48576.72 |

## Simul-tst-COMMON

### BLEU

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 40.08 | 45.30 | 46.53 | 46.69 |
| EAST-even / stock | 40.11 | 43.75 | 44.24 | 43.58 |
| EAST-even / w0.2 | 40.39 | 43.91 | 44.45 | 44.10 |
| EAST-even / w0.5 | 41.01 | 44.33 | 44.04 | 43.80 |
| Hibiki / stock | 38.32 | 40.36 | 40.82 | 41.05 |
| Hibiki / w0.2 | 39.74 | 40.53 | 41.01 | 40.93 |
| Hibiki / w0.5 | 39.00 | 40.97 | 40.90 | 41.29 |
| Simul-MuST-C Qwen3.6 teacher / stock | 40.21 | 45.08 | 45.62 | 45.68 |
| Simul-MuST-C-v2 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| Simul-MuST-C-v2 / w0.2 | 43.29 | 44.92 | 45.11 | 45.47 |
| Simul-MuST-C-v2 / w0.5 | 44.41 | 44.88 | 45.32 | 45.40 |
| v1 futures-200 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| v2 five-axis / stock | 27.51 | 32.10 | 34.07 | 34.23 |
| v3 ambiguity 12.5K / stock | 23.92 | 31.80 | 39.87 | 42.20 |
| v3 ambiguity 12.5K / w0.2 | 42.70 | 44.88 | 45.86 | 45.42 |
| v3 ambiguity 12.5K / w0.5 | 41.03 | 44.19 | 45.44 | 45.11 |
| v3 ambiguity 17,306 (unmatched) / stock | 20.81 | 42.85 | 45.01 | 45.89 |
| v4 sentence boundary / w0.2 | 42.61 | 45.57 | 46.39 | 46.06 |
| v4 sentence boundary / w0.5 | 43.09 | 46.09 | 46.09 | 45.25 |
| v5 oracle + sampled probe / w0.2 | 42.80 | 44.79 | 45.79 | 46.22 |
| v5 oracle + sampled probe / w0.5 | 42.93 | 45.46 | 45.15 | 45.86 |

### chrF

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 34.09 | 38.11 | 39.20 | 39.44 |
| EAST-even / stock | 34.53 | 37.24 | 37.55 | 37.22 |
| EAST-even / w0.2 | 34.52 | 37.16 | 37.50 | 37.32 |
| EAST-even / w0.5 | 34.89 | 37.27 | 37.12 | 37.05 |
| Hibiki / stock | 33.61 | 34.63 | 35.02 | 35.01 |
| Hibiki / w0.2 | 33.97 | 34.54 | 35.03 | 34.90 |
| Hibiki / w0.5 | 32.99 | 34.66 | 34.87 | 35.13 |
| Simul-MuST-C Qwen3.6 teacher / stock | 35.90 | 38.60 | 38.74 | 39.02 |
| Simul-MuST-C-v2 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| Simul-MuST-C-v2 / w0.2 | 37.30 | 38.48 | 38.57 | 38.98 |
| Simul-MuST-C-v2 / w0.5 | 37.95 | 38.52 | 38.81 | 38.83 |
| v1 futures-200 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| v2 five-axis / stock | 27.93 | 29.50 | 30.47 | 30.41 |
| v3 ambiguity 12.5K / stock | 29.41 | 33.23 | 36.12 | 36.89 |
| v3 ambiguity 12.5K / w0.2 | 36.46 | 37.88 | 38.73 | 38.31 |
| v3 ambiguity 12.5K / w0.5 | 34.97 | 37.54 | 38.44 | 38.25 |
| v3 ambiguity 17,306 (unmatched) / stock | 28.32 | 36.73 | 38.70 | 39.04 |
| v4 sentence boundary / w0.2 | 36.82 | 38.84 | 39.46 | 38.97 |
| v4 sentence boundary / w0.5 | 36.44 | 39.05 | 39.12 | 38.74 |
| v5 oracle + sampled probe / w0.2 | 36.74 | 37.90 | 38.94 | 39.05 |
| v5 oracle + sampled probe / w0.5 | 36.28 | 38.55 | 38.31 | 38.73 |

### XCOMET-XL

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 0.7554 | 0.8065 | 0.8324 | 0.8426 |
| EAST-even / stock | 0.7654 | 0.8169 | 0.8374 | 0.8455 |
| EAST-even / w0.2 | 0.7687 | 0.8178 | 0.8400 | 0.8510 |
| EAST-even / w0.5 | 0.7734 | 0.8302 | 0.8472 | 0.8547 |
| Hibiki / stock | 0.8376 | 0.8608 | 0.8655 | 0.8691 |
| Hibiki / w0.2 | 0.8511 | 0.8652 | 0.8688 | 0.8716 |
| Hibiki / w0.5 | 0.8476 | 0.8667 | 0.8717 | 0.8724 |
| Simul-MuST-C Qwen3.6 teacher / stock | 0.7734 | 0.8127 | 0.8181 | 0.8192 |
| Simul-MuST-C-v2 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| Simul-MuST-C-v2 / w0.2 | 0.8157 | 0.8334 | 0.8359 | 0.8382 |
| Simul-MuST-C-v2 / w0.5 | 0.8308 | 0.8377 | 0.8387 | 0.8360 |
| v1 futures-200 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| v2 five-axis / stock | 0.8312 | 0.8585 | 0.8673 | 0.8717 |
| v3 ambiguity 12.5K / stock | 0.8000 | 0.8280 | 0.8303 | 0.8455 |
| v3 ambiguity 12.5K / w0.2 | 0.8566 | 0.8614 | 0.8633 | 0.8646 |
| v3 ambiguity 12.5K / w0.5 | 0.8542 | 0.8618 | 0.8657 | 0.8600 |
| v3 ambiguity 17,306 (unmatched) / stock | 0.7686 | 0.8403 | 0.8566 | 0.8604 |
| v4 sentence boundary / w0.2 | 0.8519 | 0.8638 | 0.8665 | 0.8645 |
| v4 sentence boundary / w0.5 | 0.8587 | 0.8664 | 0.8667 | 0.8589 |
| v5 oracle + sampled probe / w0.2 | 0.8575 | 0.8700 | 0.8678 | 0.8715 |
| v5 oracle + sampled probe / w0.5 | 0.8584 | 0.8705 | 0.8698 | 0.8714 |

### LongYAAL (CU)

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 1125.37 | 1870.68 | 2572.99 | 3113.18 |
| EAST-even / stock | 1106.90 | 1899.78 | 2619.90 | 3242.97 |
| EAST-even / w0.2 | 1155.31 | 1955.83 | 2718.09 | 3303.47 |
| EAST-even / w0.5 | 1206.24 | 2105.62 | 2837.98 | 3388.10 |
| Hibiki / stock | 1281.97 | 1849.19 | 2428.85 | 2869.72 |
| Hibiki / w0.2 | 1520.50 | 1979.72 | 2512.04 | 2971.98 |
| Hibiki / w0.5 | 2315.59 | 2419.02 | 2649.44 | 2992.15 |
| Simul-MuST-C Qwen3.6 teacher / stock | 1164.93 | 1928.69 | 2424.49 | 2878.71 |
| Simul-MuST-C-v2 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| Simul-MuST-C-v2 / w0.2 | 1476.85 | 2018.04 | 2530.89 | 3002.63 |
| Simul-MuST-C-v2 / w0.5 | 1660.13 | 2065.30 | 2531.29 | 2985.02 |
| v1 futures-200 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| v2 five-axis / stock | 3534.88 | 1543.02 | 2408.91 | 2855.28 |
| v3 ambiguity 12.5K / stock | 9976.20 | 16478.11 | 29549.30 | 3774.56 |
| v3 ambiguity 12.5K / w0.2 | 1667.59 | 2137.73 | 2937.56 | 3018.22 |
| v3 ambiguity 12.5K / w0.5 | 2839.53 | 1732.09 | 3569.75 | 3400.30 |
| v3 ambiguity 17,306 (unmatched) / stock | 15494.83 | 2078.34 | 2442.01 | 2884.38 |
| v4 sentence boundary / w0.2 | 1467.14 | 1931.79 | 2474.85 | 2928.75 |
| v4 sentence boundary / w0.5 | 1556.85 | 2031.84 | 2508.75 | 3503.79 |
| v5 oracle + sampled probe / w0.2 | 1500.43 | 1988.04 | 2501.44 | 2998.29 |
| v5 oracle + sampled probe / w0.5 | 2268.08 | 2089.65 | 2519.24 | 2984.64 |

### LongYAAL (CA)

| Method / loss weight | 960 ms | 1920 ms | 2880 ms | 3840 ms |
|---|---:|---:|---:|---:|
| EAST Qwen3.6 teacher / stock | 100389.49 | 78935.72 | 92020.95 | 67470.32 |
| EAST-even / stock | 101577.04 | 78020.91 | 68658.40 | 64846.51 |
| EAST-even / w0.2 | 102686.79 | 77617.08 | 69328.39 | 63724.50 |
| EAST-even / w0.5 | 99274.02 | 77849.70 | 67967.35 | 64744.46 |
| Hibiki / stock | 101584.61 | 87112.57 | 77720.15 | 67168.74 |
| Hibiki / w0.2 | 101656.74 | 78883.96 | 69726.93 | 66600.10 |
| Hibiki / w0.5 | 107646.06 | 76895.67 | 68669.87 | 65953.17 |
| Simul-MuST-C Qwen3.6 teacher / stock | 102974.56 | 76201.94 | 68285.00 | 65173.18 |
| Simul-MuST-C-v2 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| Simul-MuST-C-v2 / w0.2 | 102373.74 | 80504.73 | 70260.53 | 67436.03 |
| Simul-MuST-C-v2 / w0.5 | 101672.53 | 82650.51 | 96622.03 | 93590.29 |
| v1 futures-200 / stock | pending / unavailable | pending / unavailable | pending / unavailable | pending / unavailable |
| v2 five-axis / stock | 111188.44 | 84642.81 | 73197.63 | 70252.54 |
| v3 ambiguity 12.5K / stock | 114163.90 | 79447.56 | 67063.55 | 63781.29 |
| v3 ambiguity 12.5K / w0.2 | 96368.46 | 71608.53 | 67490.76 | 62247.56 |
| v3 ambiguity 12.5K / w0.5 | 99846.98 | 76700.80 | 71122.55 | 88534.14 |
| v3 ambiguity 17,306 (unmatched) / stock | 143451.07 | 80385.85 | 67535.15 | 79370.53 |
| v4 sentence boundary / w0.2 | 103992.39 | 108449.81 | 70359.58 | 64350.45 |
| v4 sentence boundary / w0.5 | 97936.76 | 112918.29 | 67895.90 | 88602.09 |
| v5 oracle + sampled probe / w0.2 | 96343.41 | 100827.85 | 70256.52 | 64885.94 |
| v5 oracle + sampled probe / w0.5 | 99861.13 | 101235.40 | 68470.88 | 65506.81 |

## Matched v5 minus v4 changes

Positive quality changes favor v5; positive latency changes mean slower v5.

### w0.2, acl_6060

| Metric | 960 | 1920 | 2880 | 3840 |
|---|---:|---:|---:|---:|
| BLEU | +2.20 | +1.19 | +0.03 | -0.16 |
| COMET | +0.0088 | +0.0021 | -0.0018 | +0.0047 |
| LongYAAL (CU) | +249.00 | +115.29 | +548.04 | +90.04 |

### w0.2, simul_tst_common

| Metric | 960 | 1920 | 2880 | 3840 |
|---|---:|---:|---:|---:|
| BLEU | +0.20 | -0.78 | -0.60 | +0.16 |
| COMET | +0.0056 | +0.0062 | +0.0013 | +0.0070 |
| LongYAAL (CU) | +33.30 | +56.26 | +26.59 | +69.54 |

### w0.5, acl_6060

| Metric | 960 | 1920 | 2880 | 3840 |
|---|---:|---:|---:|---:|
| BLEU | -3.14 | +1.04 | +0.36 | +0.31 |
| COMET | -0.0214 | -0.0004 | +0.0067 | +0.0061 |
| LongYAAL (CU) | -1102.44 | +4.04 | +0.07 | -84.45 |

### w0.5, simul_tst_common

| Metric | 960 | 1920 | 2880 | 3840 |
|---|---:|---:|---:|---:|
| BLEU | -0.16 | -0.63 | -0.94 | +0.61 |
| COMET | -0.0003 | +0.0041 | +0.0031 | +0.0125 |
| LongYAAL (CU) | +711.23 | +57.80 | +10.49 | -519.15 |

## Output verification and repetition diagnostic

All 160 completed scored operating points have the expected distinct raw talk counts (84 ACL settings × 5 talks; 76 Simul-tst settings × 27 talks). All completed runs share identical reference/source hashes within each dataset. No empty full-talk predictions or mismatched/nonfinite/nonmonotonic timing arrays were found. This does not guarantee every resegmented sentence is nonempty or every translation is complete. The three partial stock Simul-MuST-C logs are excluded from scored comparisons.

For v4 and v5, a diagnostic scans whitespace-stripped full-talk predictions for adjacent repeated character spans of length 1–80. The table counts talks with at least ten consecutive copies. This is a transparent heuristic, not an exhaustive linguistic repetition test or the earlier project loop-census definition. All v4/v5 ACL outputs had zero flagged talks. Official scores are retained unchanged.

| Method | Simul-tst flagged talks at 960/1920/2880/3840 | Largest repeat count |
|---|---|---:|
| v4 sentence boundary / w0.2 | 2/27 / 0/27 / 0/27 / 1/27 | 14 |
| v4 sentence boundary / w0.5 | 1/27 / 0/27 / 0/27 / 2/27 | 176 |
| v5 oracle + sampled probe / w0.2 | 2/27 / 0/27 / 0/27 / 1/27 | 16 |
| v5 oracle + sampled probe / w0.5 | 0/27 / 0/27 / 0/27 / 0/27 | 5 |

V5 w0.5 removes the severe repeats seen in this v4 w0.5 checkpoint (maximum 176 → 5 copies under this diagnostic). V5 w0.2 still repeats short thank-you phrases up to 16 times. These observations are from one run per configuration; they do not establish a causal or general repetition fix.

## Evidence

- [Raw score files with remote paths and SHA-256 hashes](training_audit_2026-09-14_scores.json)
- [Parsed official scores](training_audit_2026-09-14_parsed.json)
- [Output counts, reference/source hashes, timing checks, and repetition diagnostics](training_audit_2026-09-14_outputs.json)
- [Live Slurm status, accounting, and manifests](training_audit_2026-09-14_status.txt)

### Checkpoint mapping

- **EAST Qwen3.6 teacher / stock**: `gigaspeech-zh-consensus-east-even-qwen36-teacher-20260906-qwen36-teacher-r2-n12500-seed42-s-bsz4/v0-20260907-153451-hf`
- **EAST-even / stock**: `gigaspeech-zh-EAST-even-s-bsz4/v0-20260601-001001-hf`
- **EAST-even / w0.2**: `gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf`
- **EAST-even / w0.5**: `gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.5/v0-20260910-063020-hf`
- **Hibiki / stock**: `gigaspeech-zh-hibiki-s-bsz4/v0-20260601-121643-hf`
- **Hibiki / w0.2**: `gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf`
- **Hibiki / w0.5**: `gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.5/v0-20260910-030435-hf`
- **Simul-MuST-C Qwen3.6 teacher / stock**: `gigaspeech-zh-consensus-simul-must-c-fixed-v2-qwen36-teacher-20260906-qwen36-teacher-r2-n12500-seed42-s-bsz4/v0-20260908-082137-hf`
- **Simul-MuST-C-v2 / stock**: `gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4/v1-20260601-005257-hf`
- **Simul-MuST-C-v2 / w0.2**: `gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf`
- **Simul-MuST-C-v2 / w0.5**: `gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.5/v0-20260910-070836-hf`
- **v1 futures-200 / stock**: `gigaspeech-zh-consensus-topk5-s-bsz4/v0-20260427-000433-hf`
- **v2 five-axis / stock**: `gigaspeech-zh-consensus-top5-axis5-s-bsz4/v0-20260516-121120-hf`
- **v3 ambiguity 12.5K / stock**: `gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4/v2-20260906-174211-hf`
- **v3 ambiguity 12.5K / w0.2**: `gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4-empty_turn_end_w0.2/v0-20260910-224357-hf`
- **v3 ambiguity 12.5K / w0.5**: `gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-n12500-seed42-s-bsz4-empty_turn_end_w0.5/v0-20260910-053754-hf`
- **v3 ambiguity 17,306 (unmatched) / stock**: `gigaspeech-zh-consensus-ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831-s-bsz4/v0-20260906-013823-hf`
- **v4 sentence boundary / w0.2**: `gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2/v0-20260913-234138-hf`
- **v4 sentence boundary / w0.5**: `gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.5/v0-20260910-042255-hf`
- **v5 oracle + sampled probe / w0.2**: `gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf`
- **v5 oracle + sampled probe / w0.5**: `gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.5/v0-20260913-224726-hf`
