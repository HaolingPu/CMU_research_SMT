---
title: EAST-even and Simul-MuST-C regenerated with Qwen3.6 on the consensus source pool
type: experiment
tags: [east, simul-must-c, baseline, qwen36, consensus-pool, qe, metricx, generation, matched-utterances]
sources:
  - /home/haolingp/slurm_runs/east_simulmustc_pool35k_20260923/ (patch_generators.py, offline_check.py, code/, generate.sbatch, prepare.sbatch, finalize.sbatch, build_pool_manifest.py, submit_full.sh, submit_tail.sh, smoke_report.py, run_manifest.txt, head35k.tsv, head85k.tsv)
  - /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/qwen36_teacher_ablation/consensus_pool_20260923/ (smoke300b/, smoke300c/, east/, simul_must_c/)
  - teacher-r2 generators: /home/haolingp/slurm_runs/qwen36-teacher-baselines-20260906-qwen36-teacher-r2/generation_runtime/
created: 2026-09-24
updated: 2026-12-20
---

# EAST-even and Simul-MuST-C regenerated on the consensus source pool

**Status 2026-12-13: stopped 2026-09-26; this run never trained.** Simul-MuST-C fell short of the 12.5k gate (9,784 rows after QE ≤ 5.0, so finalize exited 3); EAST generation timed out on some tasks and its repair run was cancelled. Superseded on 2026-09-28 by a rerun of EAST and Simul-MuST-C on the three styles, then by the 2026-10-16 no-QE decision (v3c baselines, [[2026-10-east-simulmustc-v3c-diagnosis]]) and by the v6 baselines in [[2026-12-baselines-on-v6]].

*Original status (2026-09-24, historical): full run queued* behind the de/ja timing, at lower priority than
[[2026-09-hibiki-qwen36-matched]]. Nothing trained yet.

## Why

The Qwen3.6-teacher EAST / Simul-MuST-C baselines ([[2026-09-east-qwen36-teacher-results]], run
`qwen36-teacher-baselines-20260906-qwen36-teacher-r2`) were whole-corpus draws: only 122 (EAST) / 253 (Simul-MuST-C)
of their training utterances overlap the consensus 12,500 — chance level. Matching the utterances moved word-align by
+2.7…+4.8 BLEU (ACL +2.7…+4.0, Simul-tst +3.5…+4.8) ([[2026-09-wordalign-matched-utterances]]), so Haoling asked (2026-09-23) to regenerate both on the consensus
pool (rows 0–34,999 of `train_xl_case_robust_asr-filtered.tsv`, identical ids/order/text to the frozen manifest),
following each method's own pipeline with its QE filter, then sample 12.5k and train with the current recipe (NFKC eval
fix, `empty_turn_end_w0.2`).

## What was wrong with the teacher-r2 generation (rows 0–34,999)

| Stage | EAST | Simul-MuST-C |
|---|---|---|
| raw | 35,000 | 35,000 |
| after `fix_llm_raw` | 33,351 | 27,722 |
| streaming | 10,786 | 25,320 |
| QE-final | 1,411 utt / 2,425 keys (≤ 3.0) | 5,583 (≤ 5.0) |

EAST lost **21,155 rows (94 % of its MFA-gate rejections) to `len_mismatch`**: the schema asked for parallel `English`
and `Chinese` string arrays per latency level, which structured decoding cannot force to equal length. The generators
also ran **with Qwen3.6 thinking on** (`llm.chat` without `enable_thinking=False`), greedy (`temperature 0.0`,
`repetition_penalty 1.1`), no retry. Haoling: "definitely not acceptable".

## Final setup (decided with Haoling 2026-09-23)

- Qwen3.6-35B-A3B-FP8, **thinking off** (`chat_template_kwargs={"enable_thinking": False}` on every call).
- **Sampling identical to consensus v5's probe**: temperature 0.6, top-p 0.95, top-k 20, no repetition penalty
  (Haoling: "don't use greedy").
- **≤ 2 re-draws** of a sentence whose output fails validation, same sampling.
- **EAST: pair schema** — each latency level is a list of `{"English", "Chinese"}` objects (minLength 1), converted
  back to the parallel lists before validation, so saved JSON and all downstream scripts are unchanged. Prompt examples
  rewritten mechanically into the pair format; rule text otherwise unchanged.
- **EAST prompt = `build_prompt_refined_east`** (the repo's refined prompt, as in teacher-r2). Haoling checked it
  against the paper's Figure 19 GPT-4 prompt: the refined one is built on top of it, keep it; running EAST with the
  original prompt is a TODO for Haoling (the unused `build_prompt_east` flips Figure 19 to en→zh but keeps the Chinese
  word order in the example's English chunks and drops "Please take into consideration the example attached below:").
- **One-word English chunks kept** (Haoling): no retry for them; EAST `find_bad_json` runs with `--allow-one-word`
  (as Simul-MuST-C already did; run-local `prepare.sbatch`). The existing post-process still merges one-word chunks
  into neighbours.
- Simul-MuST-C prompt checked against the paper's Figure 2: matches the Chinese column verbatim (system prompt,
  Salami instructions, example pairs and output); only the literal `Language` placeholder in the JSON-format line is
  not substituted. Schema already pairs segments; strings gained minLength 1.
- **QE ≤ 5.0 for both** (MetricX-24 hybrid XL, as teacher-r2 used for Simul-MuST-C).
- **Sample 12,500, seed 42**; EAST-even = thirds by latency (4,166 / 4,166 / 4,168). Audio cut fresh the way each
  method's converter did (EAST low ×1, medium ×2, high ×3–12 of 960 ms; Simul-MuST-C ×1–11): the old pool manifests
  already hold audio for only 7,765 Simul-MuST-C / 352 low-EAST head utterances.
- **Gate: if fewer than 12,500 survive, stop — no training — and report** (finalize exits 3; train / eval use
  `--kill-on-invalid-dep`).

## Smoke (300 rows each, 2026-09-23)

| | EAST (v3, `smoke300c`) | Simul-MuST-C (v2, `smoke300b`) |
|---|---|---|
| raw / errors / think traces | 300 / 0 / 0 | 300 / 0 / 0 |
| English/Chinese count mismatch | **0** (was 63 %) | n/a |
| sentences first-try OK | 1,575 / 1,575 | 1,575 / 1,575 |
| after fix_llm_raw → MFA gate | 278 → 267 | 271 → 258 |
| QE ≤ 5.0 | low 15, medium 84, high 142 (of 267) | 126 (42 % of rows) |
| projected from 35k rows | low ~1,750 (need 4,166) → **short** | ~14.7k → OK |

EAST low-latency chunks come out word-by-word (median QE 8.85). Low needs ~83k rows at 5 % pass per row.
Haoling's idea "3 latencies per row → fewer rows" is right for medium/high (~15k rows suffice) but low is the binding
constraint, and one call yields all three latencies anyway. **Decision: EAST reads rows 0–84,999**; medium/high sampled
only from rows 0–34,999, low takes every passing key from rows 0–34,999 first, then tops up from 35k+
(`build_pool_manifest.py --primary-rows 35000 --top-up-latencies low`; dry run on the smoke verified top-up, the SHORT
exit and 0 audio/turn mismatches). Simul-MuST-C stays on rows 0–34,999.

Two smoke restarts: v1 Simul-MuST-C died on an ECC GPU fault (babel-p9-32, now excluded); v2 EAST was cancelled when the
prompt question came up.

## Full run (submitted 2026-09-23 22:25)

- Starts after the de/ja arrays (`afterany:10498500:10498501`, re-pointed on 2026-09-24 17:25 to `afterany:10554462:10554463:10554464`, RUN_BOARD.md:320); all jobs `nice=500` so the Hibiki rebuild goes first.
- Simul-MuST-C: gen `10545789` (24 tasks %8) → validate `10545790` → prepare `10545791` → MetricX `10545792` →
  finalize `10545793` → train `10545794` → eval launch `10545803` / guard `10545804`.
- EAST: gen `10545795` (24 tasks %12) → validate `10545796` → prepare `10545797` → `submit_east_tail` `10545805`
  submits MetricX → finalize → train → eval (deferred: preempt_qos allows 100 queued jobs per user).
- Exps `gigaspeech-zh-{east-even,simul-must-c}-pool35k-qwen36-n12500-seed42-s-bsz4-empty_turn_end_w0.2`.

## Ops lessons
- `/data` is compute-node only; CPU work must go through `sbatch -p preempt --qos=preempt_cpu_qos` (`srun` is not
  allowed on preempt, and `preempt_qos` without a GPU pends forever on `QOSMinGRES`).
- `preempt_qos` limits: 100 queued jobs per user (array tasks count individually) and **24 GPUs per user** — the GPU
  cap is enforced by Slurm itself.
- A fixed cost dominates `prepare` for small inputs (indexing 565,247 MFA TextGrids, ~35 min).

## Sources
- Run dir and output root above; [[2026-09-east-qwen36-teacher-results]], [[east-prompt-handling]], [[east]],
  [[2026-09-wordalign-matched-utterances]], [[2026-09-trained-model-significance]]

## Updates
- 2026-10-16: for the v3c comparison Haoling decided **no QE filter** (neither paper uses one; the ≤ 3.0 / ≤ 5.0 filters here are our pipeline's). This supersedes the plan above for v3c. See [[2026-10-east-simulmustc-v3c-diagnosis]].
