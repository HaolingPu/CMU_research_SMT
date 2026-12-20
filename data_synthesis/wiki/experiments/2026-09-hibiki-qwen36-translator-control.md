---
title: Hibiki rebuilt with Qwen3.6-35B — does the translator explain the consensus BLEU lead?
type: experiment
tags: [hibiki, control, translator, qwen36, bleu, xcomet]
sources:
  - /home/haolingp/slurm_runs/hibiki_qwen36_control_20260920/run_manifest.txt
  - /home/haolingp/slurm_runs/hibiki_qwen36_control_20260920/code/ (translate_subsentences.py, contextual_alignment_jieba.py, qwen36_patch.diff, build_matched_manifest.py, compare_with_hibiki.py)
  - /home/haolingp/slurm_runs/hibiki_qwen36_control_20260920/corpus_scores.tsv, final_table.py, sheet_rows_hibiki_qwen36.tsv
  - ../codes/gigaspeech/hibiki/code/translate_subsentences.py, contextual_alignment_jieba.py (the unchanged originals)
created: 2026-09-23
updated: 2026-12-20
---

# Hibiki rebuilt with Qwen3.6-35B (translator control)

> **Note (added 2026-12-20):** scores on this page come from the 2026-09 runs on the original unpadded audio, and headlines use chunk averages. Since 2026-11-17 / 2026-11-27 only the final audio (intro cut, 5 s end pad) is reported, with speech-only YAAL, and quality is compared per latency, so these numbers are not comparable with the December tables.

**Question.** Consensus v4/v5 gets its Chinese from `Qwen3.6-35B-A3B-FP8` (probe); Hibiki's targets come from
`Qwen3-30B-A3B-Instruct-2507-FP8` — first `translate_subsentences.py` (per sub-sentence, rolling English context,
greedy), then `contextual_alignment_jieba.py` scores log P(token | source prefix) with the *same* model to decide
timing and adds no text. Haoling's earlier Qwen3.6 teacher reruns of EAST-even / Simul-MuST-C
([[2026-09-east-qwen36-teacher-results]]) had gained up to +3.1 BLEU on EAST (+1.5…+3.1 on Simul-tst at 1920-3840 ms, 0.0 at 960 ms, −0.8…+1.0 on ACL; pre-NFKC-fix scores; corrected 2026-12-20 from "+1.5…+4.3": the EAST table gives at most +3.1, and the Simul-MuST-C swap has no historical row to compare), so the translator was a live explanation for the
consensus lead ([[2026-09-bleu-xcomet-gap-analysis]]).

**Design (2026-09-20 → 22).** Rebuild Hibiki's data with Qwen3.6 as *both* translator and alignment scorer, on the
same 12,500 utterances, chunk multipliers and audio clips as the Hibiki n12500 seed-42 baseline; train at
`empty_turn_end_w0.2` with the same recipe; evaluate identically. Only the text and its timing change.

Pipeline (run-local copies; repo untouched):
`translate.sbatch` (8 shards, 13,000 rows, Qwen3.6, 5.5–7 min/shard) → per-task merge + `align.sbatch`
(32 shards, made **resumable**: each record written on completion, existing records skipped) → `build_manifest.sbatch`
(gate: ≥12,250 rows, 0 thinking traces, timing within 0.1 of Qwen3-30B) → `submit_train_eval.sh` → eval chain.

Qwen3.6 gotchas found: chat template has thinking **on** by default (`enable_thinking=False` passed in both
`apply_chat_template` calls); needs the `gemma4` vLLM env (0.19.1rc1), which has no jieba (vendored under `pydeps/`);
`max_num_seqs=64` on a 46 GB L40S (Gated-DeltaNet state is per slot); transformers 5 needs `return_dict=False`.

**Data check (48-utterance smoke, then all 12,872):** 0 thinking traces, 0 empty targets, 14 texts identical to the
Qwen3-30B version, length ratio 1.013, emission profile matches (mean relative step 0.554 vs 0.561). Qwen3.6 adds
quotation marks around direct speech and prefers 绝非 / 而非 / 仅仅 phrasing. Manifest: 12,500 rows, sha256
`f0bec59c03bca3ba`. Export `gigaspeech-zh-hibiki-qwen36-n12500-seed42-s-bsz4-empty_turn_end_w0.2/v3-20260922-184244-hf`.

## Result — the translator does NOT explain the gap

Uniform corpus BLEU / XCOMET-XL / LongYAAL (ms), all w0.2 ([[checkpoint-evaluation]] NFKC-symmetric):

| Simul-tst | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| Hibiki-Qwen3.6 (new) | 46.0 / .847 / 1452 | 47.4 / .864 / 1922 | 48.1 / .867 / 2467 | 48.2 / .871 / 2901 |
| Hibiki-Qwen3-30B (n12500) | 45.2 / .850 / 1526 | 46.6 / .863 / 2010 | 47.3 / .867 / 2553 | 47.6 / .869 / 3011 |
| Consensus v5 | 49.7 / .858 / 1500 | 52.3 / .870 / 1988 | 53.3 / .868 / 2501 | 53.7 / .872 / 2998 |

| ACL 60/60 | 960 | 1920 | 2880 | 3840 |
|---|---|---|---|---|
| Hibiki-Qwen3.6 (new) | 48.6 / .785 / 2242 | 50.4 / .805 / 2199 | 51.7 / .813 / 2678 | 52.5 / .814 / 3224 |
| Hibiki-Qwen3-30B (n12500) | 47.0 / .775 / 2144 | 50.6 / .811 / 2273 | 51.3 / .815 / 2770 | 52.0 / .815 / 3260 |
| Consensus v5 | 50.8 / .790 / 1902 | 52.9 / .800 / 2258 | 54.3 / .807 / 3242 | 54.4 / .809 / 3280 |

- Swapping the translator buys Hibiki +0.6…+0.8 BLEU (Simul-tst; +0.75 / +0.75 / +0.80 / +0.64 from `corpus_scores.tsv`, corrected 2026-12-20 from "+0.8…+1.2") and −0.2…+1.6 (ACL); XCOMET within ±0.01.
- Consensus still leads the Qwen3.6 Hibiki by +3.7…+5.5 BLEU (Simul-tst) and +1.9…+2.6 (ACL) at matched latency
  with XCOMET within ±0.01 (ACL 1920: .800 vs Hibiki's .805, a tie). The EAST teacher-swap gain did not transfer.
- Sheet rows: `sheet_rows_hibiki_qwen36.tsv` (pre-fix BLEU column reconstructed vs raw references).

**Contradiction flagged:** the July note [[2026-07-consensus-register-forensics]] concluded the gap was "entirely a
property of the decode procedure, not the translator model" when consensus was *behind*; this control shows the same
holds now that consensus is *ahead* — the decode procedure, not the model, is what differs.

## Ops

Four training attempts were preempted (three on nodes shared with `general`; one node fault on `babel-x9-20`, now
excluded); the fifth completed and was preempted 14 s after the export finished — repaired by the
finished-then-preempted recipe in [[babel-cluster]]. Three of eight inference segments also ended that way.

## Sources
- [[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-east-qwen36-teacher-results]], [[consensus-method-evolution]],
  [[infinisst-omni]], [[megatron-swift]], [[vllm]], [[babel-cluster]]
