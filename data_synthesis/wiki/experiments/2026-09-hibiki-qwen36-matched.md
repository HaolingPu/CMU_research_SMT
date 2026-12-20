---
title: Hibiki-Qwen3.6 rebuilt on exactly the consensus 12,500 utterances
type: experiment
tags: [hibiki, qwen36, matched-utterances, baseline, consensus, word-align]
sources:
  - /home/haolingp/slurm_runs/hibiki_qwen36_matched_20260924/ (env.sh, prepare_inputs.py, code/, translate.sbatch, align.sbatch, build_manifest.sbatch, submit_chain.sh, wait_and_submit.sh, submit_train_eval.sh, run_manifest.txt, chain_submitted)
  - /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/hibiki_qwen36_matched_20260924/alignment
created: 2026-09-24
updated: 2026-12-20
---

# Hibiki-Qwen3.6 on the consensus 12,500 utterances

**Status 2026-12-13: done.** Trained 2026-09-25 (`v2-20260925-205723-hf`) and evaluated: ACL XCOMET .7838 / .8101 / .8127 / .8219, Simul-tst .8508 / .8646 / .8699 / .8728 (960 / 1920 / 2880 / 3840). It ties word-align matched; significance in [[2026-09-trained-model-significance]]. The later paper-consistent Hibiki rebuild (2026-10-06, spike removal + 2 s lag) replaced this model as the baseline. The "Next" section below is done.

**History, status 2026-09-24 17:15: data built, training queued.** Translation 23 min; alignment 8 tasks, 3–4 h each, done
16:55; build 16:58 → **12,400 rows** (gate ≥ 12,250). 100 utterances were skipped by the aligner on a source
sentence-group count mismatch (`len(source sentence groups) != len(src_text_full)`, ~1 %, as in the control's smoke).
32 rows have exactly word-align matched's text. Manifest sha256 `a461bb8b219a…`. Train `10551735` was waiting for GPUs then (trained 2026-09-25, see the status line above).

## Why

Word-align matched trains on the consensus 12,500; Hibiki-Qwen3.6 ([[2026-09-hibiki-qwen36-translator-control]]) trains
on 12,500 random rows from 0–12,999 and shares only 4,494 with consensus. Same audiobook domain, but consensus's
utterances were chosen by its QE filter and Hibiki's at random, so the comparison mixed method and utterance choice.
Haoling (2026-09-24): rebuild Hibiki on the consensus utterances so all three methods train on identical inputs.

## Setup

- **Recipe identical to the Hibiki-Qwen3.6 control**: Qwen3.6-35B-A3B-FP8, thinking off, greedy sub-sentence
  translation with rolling English context (the context resets per utterance, `translate_subsentences.py:187`, so
  translating a subset gives identical output), Qwen3.6 alignment scorer, jieba words. `code/` copied unchanged.
- **Reused**: 4,624 alignment records from the control (consensus ids inside rows 0–12,999; deterministic, so identical
  to a rerun). **New**: 7,876 utterances (`missing_consensus_utts.tsv`, frozen-TSV rows in order).
- **Template = the word-align matched manifest**: same audio clips and chunk multipliers as word-align matched, so the
  two train on identical audio. Same system prompt as Hibiki's; both converters draw the multiplier uniformly from 1–12.
  `build_matched_manifest.py` adapted to the word-align layout (`merge_multiplier`, clips at
  `<root>/<audio id>/<segment id>/<clip>.wav`). Dry run on the 4,624 reused records: all kept, 0 clip mismatches.
- **No QE filter** (Hibiki's pipeline has none; adding one would drop shared utterances and change the method). Only
  alignment failures can drop rows; the build gates on ≥ 12,250. Proposed diagnostic: MetricX QE of the
  Hibiki-matched data, report how many rows would fail ≤ 3.0 without dropping any. **Outcome (added 2026-12-20):** run 2026-09-25 (job 10565933 on the matched trio: MetricX QE 2.891 consensus / 3.174 Hibiki matched / 3.404 word-align matched; 50.5 % of Hibiki-matched rows pass ≤ 3.0 per RUN_BOARD.md:79), see [[2026-09-training-data-xcomet-scoring]].
- Footprint: 1 translation task + 8 resumable alignment tasks (not 8 + 32) because `preempt_qos` allows 100 queued jobs
  per user; a CPU submitter (`wait_and_submit.sh`, marker `chain_submitted`) submitted once slots freed.

## Jobs

translate `10551732` (done, 23 min) → align `10551733` (8 tasks, started ~12:40) → build `10551734` → train `10551735`
→ eval launch `10551736` → guard `10551737`. Exp `gigaspeech-zh-hibiki-qwen36-matched-s-bsz4-empty_turn_end_w0.2`.
Priority: the EAST / Simul-MuST-C regeneration ([[2026-09-east-simulmustc-pool-regeneration]]) runs at `nice=500`
so this run gets GPUs first.

## Next (done 2026-09-25/26)
- Add to [[2026-09-trained-model-significance]] (`systems.tsv` + `compare.py`) and to the LLM judge
  ([[llm-as-a-judge]]); the unmatched Hibiki-Qwen3.6 judge run was stopped at 362 / 468 for this.

## Sources
- Run dir above; [[2026-09-hibiki-qwen36-translator-control]], [[2026-09-wordalign-matched-utterances]]
