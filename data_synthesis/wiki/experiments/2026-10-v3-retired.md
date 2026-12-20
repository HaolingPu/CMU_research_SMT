---
title: Hard-ambiguity data v3 / v3c retired (v4 replaces it)
type: experiment
tags: [v3c, v4, hard-ambiguity, inventory, retired, disk]
sources:
  - ../outputs/gigaspeech/eval_datasets/future_aware_ambiguity_draft/V4_HARD_AMBIGUITY.md
created: 2026-10-29
updated: 2026-12-20
---

# Hard-ambiguity data v3 / v3c retired (v4 replaces it)

Decision (Haoling, 2026-10-29): the v3 / v3c hard-ambiguity training data is retired. No model will be trained or evaluated on it again;
only v4 is used. Its checkpoints are deleted to free disk; its data (about 6 GB) is kept. This page is the record of what it was.
("v3" here is the training-data release, not the ambiguity sampler design v3 of [[2026-10-ambiguity-sampler-v3]].)

## The key difference: number of ambiguous words

| Release | Word inventory | Words used by the 12,500 training rows |
|---|---|---|
| v3 / v3c (Chinese only) | 956 lemmas (one hand-built inventory, inventory_v2) | 828 |
| v4 (Chinese, German, Japanese) | 3,521 lemmas (the 956 + 2,565 mined from WordNet and audited) | zh 1,759 · de 1,825 (14,058-row pool) · ja 1,868 |

With only 956 words, more generation on v3 added repeats rather than new words, so v4 widened the inventory first
(V4_HARD_AMBIGUITY.md, "Too few lemmas"). Each language's v4 set has about 2× as many distinct words as v3c.

## What v3c showed (kept)

The v3c numbers stay on the results page ("v3c + ablations" view) and in [[2026-10-v3c-retrain-results]]:
ST > WT > WA-hold > word-align on the hard set (XCOMET, sense, MetricX) and on control XCOMET; on the three talk sets ST and WT
keep that order, but WA-hold and word-align are within .001-.006 XCOMET and word-align is ahead on a few cells (RealSI XCOMET
.693 vs .692 and BLEU 27.9 vs 27.4, ACL MetricX 3.01 vs 3.07; WA-hold also has the higher Simul-tst BLEU, 44.0 vs WT 43.5).
Hard set (cleaned 222) sense correct ST .667 vs word-align .414; Hibiki ties ST on the talks at more than twice the latency
and truncates 74 of 222 hard items; EAST / Simul-MuST-C last; unitfree5 lowest (that baseline was dropped 2026-10-30,
[[2026-10-simulsense-free-case-study]]). The ranking carried over to v4 ([[2026-10-retrain-results-notes]]).

## Deleted (2026-10-29)

BABEL job `disk_cleanup` 10980487 (13:18–13:55), script `~/slurm_runs/disk_20261029/cleanup_20261029.sh` with the list
`delete_list_20261029.txt`; Haoling approved the list and ran the delete. Every path is logged with its size in
`~/slurm_runs/disk_20261029/deleted_20261029.log` (48 lines). Only our own folders were touched. Checkpoints are under
`/data/user_data/haolingp/ckpts/infinisst-omni/`.

| What | Paths | Size |
|---|---|---|
| v3 checkpoints (Chinese) | `gigaspeech-zh-v3-{consensus,consensus-H4,consensus-P0,consensus-R8L,consensus-ST,hibiki,unitfree,unitfree3,unitref,wordalign}-m1-s-bsz4-empty_turn_end_w0.2` | 10, ~660 GB |
| v3c checkpoints (Chinese) | `gigaspeech-zh-v3c-{consensus-ST,east,eastpunct,hibiki,simulmustc,simulmustcpunct,unitfree3,unitfree5,unitfree6,unitref,wahold,watargeted,wordalign}-m1-s-bsz4-empty_turn_end_w0.2` | 13, ~950 GB |
| German v3, and German v4 ST / Hibiki before the word-cut fix (replaced by the `v4wc` models) | `gigaspeech-de-hard-{consensus-ST,hibiki,wordalign}-…`, `gigaspeech-de-hard-v4-12p5k-{consensus-ST,hibiki}-…` | 5, 365 GB |
| Seed-1 runs (seed runs dropped from the page) | `gigaspeech-zh-v4-{simulmustcpunct,wordalign}-seed1-…`, `gigaspeech-de-hard-v4-12p5k-{simulmustc,wordalign}-seed1-…` | 4, 292 GB |
| Pre-v3 ta12k models | `gigaspeech-zh-ta12k-{consensus,hibiki,wordalign}-s-bsz4-empty_turn_end_w0.2` | 3, 213 GB |
| Qwen3.5-122B-A10B-FP8 (not used) | `/data/user_data/haolingp/models/Qwen3.5-122B-A10B-FP8` | 116 GB |
| Git garbage (unfinished pack files) | `/data/user_data/haolingp/.git/objects/pack/tmp_pack_*` | 10 files, 848 GB |
| September oracle-probe checkpoint (group data) | `/data/group_data/li_lab/haolingp/ckpts/infinisst-omni/gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2` | 66 GB |
| YODAS-Granary (group data; not used, Siqi agreed) | `/data/group_data/li_lab/haolingp/data_synthesis/yodas-granary` | 622 GB |

Kept: all v3 / v3c data (user data outputs, group data `data_synthesis/gigaspeech/v3`, `hard_ambiguity_dataset/train*`,
`gigaspeech/de_hard`), group data `de_hard_v4_v4_final` / `final2` and `envs/gemma4`. Every current v4 manifest reads only
its own clips folder (`gigaspeech/v4/clips`, `de_hard_v4_v4_final3/clips`, `ja_hard_v4_ja_final_20261026/clips`), checked before
the delete. After the cleanup: user data 59 % used (4.2 TB free), group data 89 % (2.3 TB free; part of that was freed by others).

## See also
- [[2026-11-hard-set-v6-pipeline]] — successor datasets: v5 (10,400 rows, frozen 2026-11-15) and the v6 rebuild (2026-11-18)
