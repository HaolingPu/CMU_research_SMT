---
title: 35k production run, method v5 — v3-JSON + boundary + oracle vote + sampled probe (done)
type: experiment
tags: [synthesis, consensus, production, oracle, probe, method-v5]
sources:
  - /home/haolingp/slurm_runs/v3json-oracle-probe-35k-20260912/run_manifest.txt
  - /home/haolingp/slurm_runs/v3json-oracle-probe-35k-20260912/logs/babysit_notes.md
  - /home/haolingp/submit35k.sh
  - scripts/submit_v3json_35k.sh
  - ../codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py (BABEL commit cb8503f)
created: 2026-09-12
updated: 2026-12-20
---

# 35k production run, method v5 (`v3json-oracle-probe-35k-20260912`) — done

**Status 2026-12-13: done.** Trained at w0.2 (`v0-20260913-224729-hf`) and evaluated on ACL and Simul-tst (XCOMET averaged over the four chunks: ACL .8015, Simul-tst .8667, in [[2026-09-trained-model-significance]]); adopted as the canonical recipe [[consensus-v5-oracle-recipe]] on 2026-09-28. The two flags stay confounded (no one-flag ablation was run).

> **Superseded (note 2026-12-20):** the canonical recipe built on this run, [[consensus-v5-oracle-recipe]], is historical; for the paper it was replaced by design v3 and the v6 timing step ([[timing-pipeline]], [[consensus-timing]]).

> **Result (added 2026-12-20):** v5 vs the version-4 35k run at w0.2 (uniform `corpus_scores.tsv`): ACL XCOMET .7901 / .8003 / .8070 / .8086 vs .7813 / .7982 / .8088 / .8039, Simul-tst .8575 / .8700 / .8678 / .8715 vs .8519 / .8638 / .8665 / .8645 (960 / 1920 / 2880 / 3840): small and mixed, so the oracle vote and the sampled probe cannot be told apart (no one-flag ablation). The sections "What to compare against" and "Open questions" below are the pre-run plan.

**History, status 2026-09-12 14:20 EDT: timing 16,027 / 35,000 utterances; 12 of 24 array tasks running
(job 10410093, most with ~11–12 h elapsed); the 12 downstream jobs are PENDING on dependencies.**
Submitted 2026-09-12 01:02 EDT from BABEL commit `cb8503f` ("Decoder: let the true source
continuation vote, and make the probe distribution configurable"), clean tracked checkout. An
automated 2-hourly babysit is scheduled in the Claude session (`babel-35k-pipeline-watch`);
its notes go to `logs/babysit_notes.md` in the run directory. Check #1 added `babel-o5-32` to the
timing exclusions; nothing else has needed repair.

## What this run is

Method version 5 in [[consensus-method-evolution]]: the shipped version-4 timing
(`v3json-boundary-q38-gemma-q36-strict-35k-20260908`) plus the two [[oracle-future-vote]] flags.
It reuses `scripts/submit_v3json_35k.sh` unchanged through a thin wrapper (`~/submit35k.sh`) that
only sets `EXTRA_DECODER_ARGS`, so timing → gate → SEGALE → MetricX QE → length filter → convert →
train gate → LoRA train → ACL + Simul-tst eval are the same jobs, gates and thresholds as version 4.

```
extra_decoder_args =
  --targeted-sampler-context source-only
  --future-source-window-mode sentence-anchor
  --sentence-end-completion --sentence-end-boundary-mode conservative
  --sentence-end-punctuation match-source
  --targeted-prompt-version future_set_v3_suffix_icl        (JSON-schema structured output)
  --oracle-future-vote                                        ← new
  --probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20 ← new
```

| item | value |
|---|---|
| input | `/data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv`, rows 0–34,999 (same TSV as every consensus generation) |
| samplers / probe | `gemma-4-E2B-it` + `Qwen3.8-27B-FP8` / `Qwen3.6-35B-A3B-FP8` |
| futures | 20 per sampler (10 plausible + 10 contrastive), ≤ 40 raw per prefix, **+1 oracle voter** |
| gate | `min_voters_ratio` 1.0 over sampled futures + oracle; top-k 6; min horizon 2; future window 1 |
| timing | 24 tasks × 2 L40S, 12 concurrent (24-GPU cap), 16 concurrent cases per worker, `--time-min 08:00:00`, preempt/requeue |
| post | SEGALE 24 shards → MetricX QE-MAX ≤ 3.0 → length ratio 0.7–1.5 → sample **12,500** (seed 42) → LoRA on [[qwen3-omni]] with the [[megatron-swift]] turn-end loss fix (same recipe as the v4 35k arm) → eval ACL 6060 dev + Simul-tst-COMMON, BLEU / XCOMET-XL / LongYAAL |
| jobs | timing 10410093, decode_gate 10410094, segale 10410095–10410097, qe 10410098–10410100, length_filter 10410101, convert 10410102, train_gate 10410103, train 10410104, eval_launcher 10410105 |
| output roots | `.../consensus_decoding_prod/v3json-oracle-probe-35k-20260912{,-segale}` ; experiment `gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4` |
| `decoder_settings` in every per-utterance JSON | `oracle_future_vote: true`, `oracle_future_audit: false`, `probe_temperature: 0.6`, `probe_top_p: 0.95`, `probe_top_k: 20` (verified on timed rows) |

Why not `lilab`: its A6000s are Ampere (sm_86) and all three models are FP8 (Ada/Hopper only), so
the run is pinned to the 24 preempt L40S. Recorded in [[babel-cluster]].

> **Correction (note 2026-12-20):** the FP8 reasoning above was wrong. FP8 checkpoints do run on A6000: vLLM serves them through a dequantising kernel, tested 2026-09-09 (job 10372018, `Qwen3.6-35B-A3B-FP8` healthy and translated correctly; [[babel-cluster]], lilab section). The real lilab costs are that every sbatch hardcodes `--gres=gpu:L40S:N` and that lilab jobs preempt labmates; a per-worker slowdown on A6000 was expected but not measured.

## What the pilots predicted

From [[2026-09-oracle-and-probe-pilots]]: the oracle voter changes ≈ 0.23 % of commits; the probe
change moves synthesis char-BLEU by −0.03 (95 % CI −0.54 … +0.49) with zero repetition in either
arm. So the trained result should sit within noise of the version-4 35k checkpoint unless the
rare oracle vetoes matter disproportionately after training. Early production sanity (first 300
timed utterances, both runs): write rate 48.1 % here vs 48.7 % in the v4 35k run; 19,595 oracle
vote lines, 0 vetoes logged (expected: under a live vote a refused token is simply not committed).

## What to compare against, and how

- Primary: the version-4 checkpoint trained with the same turn-end fix (w0.5): ACL BLEU
  45.03 / 46.75 / 48.95 / 48.40, XCOMET .7930 / .8005 / .8055 / .8091, LongYAAL 2182 / 2438 / 2796 / 3289;
  Simul-tst BLEU 43.09 / 46.09 / 46.09 / 45.25, XCOMET .8587 / .8664 / .8667 / .8589
  (seg 960 / 1920 / 2880 / 3840). Same 12,500-row training size, same recipe, same TSV; the only
  variables are the two flags.
- Rank by COMET ([[comet-vs-bleu-ranking]]); report all four latencies on both sets; run the
  Simul-tst loop census ([[2026-09-train-test-horizon-gap]]) before reading seg3840.
- Expected yield: the v4 run kept 14,656 of 127,332 SEGALE rows after QE (35.7 % timing→train);
  the train gate requires exactly 12,500, and if the pool is short the rule is to time more rows
  into the same root, not to train on fewer.

## Open questions this run can answer
1. Does an oracle veto rate of 0.2 % at synthesis time show up at all after training (COMET at
   any latency, LAAL)? If not, Change A is a no-op and can be dropped from the paper method.
2. Does the sampled probe distribution change downstream repetition or latency when the synthesis
   targets themselves are loop-free under both settings?
3. If either metric moves, the two flags are confounded; a one-flag ablation on the same 35k pool
   would be needed before attributing it.

## Related
- [[oracle-future-vote]], [[2026-09-oracle-and-probe-pilots]], [[consensus-method-evolution]],
  [[2026-09-suffix-icl-v3-50cases]] (v4 35k submission and its gates), [[megatron-swift]],
  [[babel-cluster]], [[scoreboard]].
