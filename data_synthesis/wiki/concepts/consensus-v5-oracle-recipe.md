---
title: Consensus v5 oracle — the canonical (paper) recipe
type: concept
tags: [consensus, v5, oracle-future-vote, canonical, paper, timing, training, evaluation, recipe]
sources:
  - /home/haolingp/slurm_runs/v3json-oracle-probe-35k-20260912/run_manifest.txt (the reference run)
  - per-utterance decoder_settings of /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/consensus_decoding_prod/v3json-oracle-probe-35k-20260912/
  - /home/haolingp/slurm_runs/consensus-v5oracle-podyou-26k-20260928/ (podcast + YouTube re-decode with this recipe)
  - /home/haolingp/slurm_runs/consensus_v5latin_even3src_20260929/ (English tokens allowed; the new default)
created: 2026-09-28
updated: 2026-11-04
---

# Consensus v5 oracle — the canonical recipe

**Decision (Haoling, 2026-09-28):** the v5 **oracle** version is the default consensus version. Every consensus run
(timing, filters, conversion, training, evaluation) uses exactly these settings; this is the version for the paper.

**Update (Haoling, 2026-09-29): English tokens are allowed by default.** The old ASCII-letter token filter (the "Latin
hold", below) is off in the timing step since commit `4de99ed`; `--block-latin-tokens` restores it, and every row records
`decoder_settings.block_latin_tokens` (must be **false**). The canonical QE / length filter stays as is (it removed every
row that copied English in the pilot). All three GigaSpeech styles are re-timed with this recipe for the even mix
(`consensus-v5oracle-latin-aud-35k-20260929`, `consensus-v5oracle-latin-podyou-26k-20260929`).

**Why this page exists.** On 2026-09-26 the podcast + YouTube timing (`consensus-v5-podyou-26k-20260926`) was launched
with the submit script's default flags, which lack the three v5 additions: its per-utterance settings show
`oracle_future_vote false` and `probe_temperature 0.0` (greedy probe). Its targets had ~3x more long mid-sentence waits,
and the model trained on them stalled on ACL ([[2026-09-even-mix-stall-profiling]]). It was re-timed on 2026-09-28 as
`consensus-v5oracle-podyou-26k-20260928`. **Rule: after launching any timing, open one `per_utt/*.json` and check its
`decoder_settings` against the table below.**

## Timing step (per-utterance `decoder_settings`, all 18 keys, from the reference run)

| key | value |
|---|---|
| **oracle_future_vote** | **true** (the true source continuation votes) |
| **probe_temperature / probe_top_p / probe_top_k** | **0.6 / 0.95 / 20** (probe samples; not greedy) |
| **block_latin_tokens** | **false** (since 2026-09-29; the key is absent in runs before `4de99ed`, which all blocked) |
| targeted_prompt_version | future_set_v3_suffix_icl |
| targeted_sampler_context | source-only |
| future_source_window_mode / future_source_window_chunks | sentence-anchor / 1 |
| future_source_anchor_max_words | 128 |
| sentence_end_completion / sentence_end_boundary_mode / sentence_end_punctuation | true / conservative / match-source |
| future_join_mode | space |
| probe_prompt_order | historical |
| contrastive_notes / oracle_future_audit / targeted_fail_on_api_error | false / false / false |
| targeted_sampler_seed | null |

Submit-level settings (run manifest): code commit `cb8503f` (reference run; `4de99ed` for the English-allowed runs); samplers gemma-4-E2B-it + Qwen3.8-27B-FP8 (10 plausible +
10 contrastive futures each, JSON-schema structured outputs), translator / probe Qwen3.6-35B-A3B-FP8; 20 targeted futures,
max 40 raw candidates per prefix; `min_voters_ratio 1.0`; prefix normalization case-insensitive-word-boundary; 16
concurrent cases per worker; 2 L40S per timing task (GPU 0 samplers, GPU 1 probe).

The extra timing flags, exactly:
`--targeted-sampler-context source-only --future-source-window-mode sentence-anchor --sentence-end-completion
--sentence-end-boundary-mode conservative --sentence-end-punctuation match-source --targeted-prompt-version
future_set_v3_suffix_icl --oracle-future-vote --probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20`

## Post-processing and conversion

SEGALE alignment (24 shards) → MetricX-24 QE, **max per sentence ≤ 3.0** → length ratio vs reference **0.7–1.5** →
`convert2swift_consensus.py` (chunk multiplier drawn from 1–12, seed 42; fresh audio clips) → training sample (12,500,
seed 42). Proposed addition, pending the retrain test in [[2026-09-even-mix-stall-profiling]]: drop rows with a mid-row
wait ≥ 7.68 s.

## Training (identical for every method)

Qwen3-Omni-30B-A3B-Instruct, LoRA r32 / α32 all-linear, lr 1e-4 (warm-up 5 %, min 1e-5), 1 epoch, global batch 4,
packing to 2,048 tokens, `truncation_strategy delete`, loss scale `empty_turn_end_w0.2` with both turn-end plugins,
seed 42, 4 L40S.

## Evaluation (identical for every method)

SimulEval + `infinisst_omni.py` agent, Standard prompt, temperature 0.6, top-p 0.95, top-k 20, max 30 new tokens,
min-start 2 s, cache 60 / keep 30 chunks; chunk sizes 960 / 1920 / 2880 / 3840 ms; ACL 60/60 dev + Simul-tst-COMMON;
OmniSTEval longform with the NFKC fix (BLEU zh, XCOMET-XL, LongYAAL); MetricX-24 reference mode and paired significance
for comparisons; compare methods at equal latency.

## Fixed issue: the Latin hold (found 2026-09-28, fixed 2026-09-29)

The probe's next-token distributions are filtered before the vote; every token with ASCII letters is removed
(`_disallowed_generation_token_reason`, `ascii_letters`). The vote can therefore never commit an English term; the timing step
waits until a chunk-aligned sentence end or the utterance end. Rare in audiobooks, frequent in podcast/YouTube (brands,
acronyms): see [[2026-09-latin-hold-ascii-filter]]. Fix adopted 2026-09-29: allow all tokens with ASCII letters (option
C) and keep the QE filter. 1,000-row pilot: hold chunks per held row 6.81 → 0.67, LAAL 10.45 → 5.70, QE survivors 556 →
546, XCOMET of survivors 0.7972 → 0.7954, copied-English rows all removed by QE. Qwen tag tokens (`<think>`,
`<|im_end|>` …) stay blocked explicitly.

## Runs that follow this recipe
- zh audiobook: `v3json-oracle-probe-35k-20260912` (reference); de / ja: `consensus-multilingual-v5-35k-20260918`
  ("production v5 defaults (oracle future vote, probe 0.6/0.95/20)").
- zh podcast + YouTube: `consensus-v5oracle-podyou-26k-20260928` (replaces the non-oracle `consensus-v5-podyou-26k-20260926`;
  paused 2026-09-29 at 14,561 / 26,000 rows, superseded by the English-allowed run).
- Note 2026-10-01: the audiobook run below was stopped early on Haoling's decision; its pool is the 13,894 rows timed
  by then (`inputs/aud_v5latin_decoded_before_stop_20261001.tsv`), not the full 35,000.
- English tokens allowed (2026-09-29, all three styles, for the even mix): `consensus-v5oracle-latin-aud-35k-20260929`,
  `consensus-v5oracle-latin-podyou-26k-20260929`; pipeline `/home/haolingp/slurm_runs/consensus_v5latin_even3src_20260929/`.
