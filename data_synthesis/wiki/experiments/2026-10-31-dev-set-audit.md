---
title: Which data each design choice was made on, and material for a hard dev set
type: experiment
tags: [dev-set, test-leakage, hard-set, paper, emnlp2027]
sources:
  - raw/experiments/2026-10-31-dev-set-audit.json (22-agent audit of RUN_BOARD.md, this wiki and HANDOFF_2026-10-28; local docs only, BABEL not read)
created: 2026-10-31
updated: 2026-12-20
---

# Which data each design choice was made on, and material for a hard dev set

Question (Haoling, 2026-10-31): besides the method, the paper needs a hard **dev** set. The paper has none: only the
hard test sets (Chinese cleaned 222, German 224, Japanese 216) and the Chinese control set (100).

> **Outcome (added 2026-12-20):** the dev set was built afterwards, from in-distribution leftovers. Dev set v3 (200 Chinese
> leftover rows, 104 far / 96 near) exists since 2026-11-01 (RUN_BOARD, rho-sweep entry) and was used in
> [[2026-11-decoder-ablation-v4]]. The 400-item dev set `dev400_zh_pad5s_20261129` (200 synthesized from dev set v3, 104 far /
> 96 near, + 200 real-speech rows) decided version C on 2026-11-30 ([[2026-11-hard-set-v6-pipeline]]). The statements below
> ("no ready-made dev set", "Chinese leftover size not documented") are the state of 2026-10-31.

## Most timing choices were made on training rows
Chosen on training-pool rows (timing-level metrics, no trained model) or on ACL 60/60 / Simul-tst, with no hard-test items:
the vote rule, the samplers and scorer, the diversity filter, the sentence-end flush, single-token commits, 6 natural
futures, ambiguous-word detection, the reference-anchored vote, ratio 0.05 for natural futures, floor 0.02, the settled-chunk
close (S1), the reading hint, and the reference-stall filter. The working "dev" sets were test50 (50 training rows), x1k
(1,000 training rows) and x500 (its first 500 rows). The ST recipe won the x500 screen before any test eval.

## Choices that looked at hard-test items (verified by a second agent)
zh 222 is a subset of the 288 set (181 far from FAA v1 + 107 near), so a decision on the 288 set counts.
- **Two targeted futures per reading**: kept after the trained R8L (one per reading) lost sense accuracy on the 288 set
  (.549 vs .615, RUN_BOARD.md:3244-3248).
- **Keeping ST over R8**: the recipe was picked on x500, but it was kept (and R8 dropped) after test evals.
- **Targeted ratio 0.2**: the value was chosen on x1k training rows; the motivation came from an early-guess analysis on the 288 set.
- **Late-settle filter**: thresholds come from training timing runs; the motivation came from H4 / P0 truncation on the 288 set.
- **Thinking translator for references** (Qwen3.8 thinking): chosen by a translator check scored on the 288 set (283 v2.1 items).
- **Test cleaning 288 → 222** (cue ≤ 6 s, 17 reference fixes): decided minutes after all models were scored on the 288 set.
  The same cue ≤ 6 s rule was applied to the training rows.
- **Near-cue group**: added after looking at model wait lengths on FAA v1 (test design, not method).
- **Control set**: copies of near-cue test sentences.
- **Tie thresholds** (.01 XCOMET / 4 sense points): from reruns on zh 222 / ja 216. This is a noise estimate, not tuning.
- ACL 60/60 (officially a dev set) and Simul-tst COMMON were used for several choices (turn-end weight 0.2,
  unanimity vote) and are also reported as test sets.

## Material for a dev set
- **No ready-made dev set is built like the test sets.** Nothing dropped from the test sets is clean: the 66 cue > 6 s far
  items share 42 of their 50 lemmas with the test set; the 38 dropped near items restage test scenes; the German 43 / Japanese 6
  drops are Chinese test items.
- **In-distribution leftovers** (training pipeline, 24 voices, agent-read, timed): German 1,558 rows (14,058 − 12,500;
  verified test-disjoint), Japanese 1,576 rows (overlap check still to do), Chinese leftover size not documented locally
  (read the BABEL v4 README). Same lemmas as training.
- **Unused lemmas** (in neither training nor test): German about 540 (documented 584 candidates minus those used by the
  test extension), Chinese 1,526 (only ~236 ever gave a must-guess item to the Qwen writer), Japanese about 1,053 (derived).
- **Tooling** to build new items like the test sets: `data_synthesis/outputs/gigaspeech/eval_datasets/future_aware_ambiguity_draft/`
  (REPRODUCE_clean_222.md, build/near/, build/tts/, de_hard_test_224/build_extension/ with make_targets.py, ja_hard_test/build/).
  About 50-60 % of written items survive.

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard-set build (2026-11-18): decisions D1-D9 and which screens they rest on (the page now lists D1-D32)
