---
title: "Ideas: tried, dropped, open (Sep-Dec 2026)"
type: concept
tags: [ideas, decisions, history, ablation, baselines, timing, test-sets]
sources:
  - CMU_research_SMT/RUN_BOARD.md
  - CMU_research_SMT/ablation_composition_20261206/ (report_new4, report_Usil, report_Hlong, report_Usillong, report_UsilB,
    checks_20261209, period_check_20261210, long_rows_plan_20261212, long_rows_xl_20261213,
    multisent_20261208/joint_20261210/README.md and why_filtered/README.md, silence_C_20261208, diag_S_20261207)
  - CMU_research_SMT/archive/decoder_ablation_20261104/PLAN.md
  - CMU_research_SMT/archive/mustc_diagnosis_20261201/REPORT.md
  - CMU_research_SMT/archive/v4_vs_C_20261130/README.md
  - CMU_research_SMT/archive/research_notes/SimulST timing data and ambiguity work/recent_timing_synthesis.md
  - memory notes feedback_* and project_* (named in the table)
  - index.md "Key findings"; comparisons/consensus-method-evolution.md
created: 2026-12-13
updated: 2026-12-13
---

# Ideas: tried, dropped, open (Sep-Dec 2026)

One line per idea, in order of the date it was proposed. **Outcome**: *adopted* (now part of the pipeline or a standing
rule), *dropped* (decided against, mostly without a run), *negative* (tried, did not help), *open* (no decision yet or
still running). "Not recorded" means the sources give no date. Paths are under
`/Users/haolingpu/Desktop/research/CMU_research_SMT/`; "memory:" names a note in Claude's memory folder. Names used below:
**consensus-ST** = our method, [[consensus-timing]]; **C, S, H, U, Usil** = the Chinese v6 training arms
([[2026-12-v6-results-notes]]); **Gemma** = the Gemma 4 GEMBA-ESA judge (0-100); **hard-222** = the cleaned hard test set.

| Proposed | Idea | Outcome | Why | Evidence |
|---|---|---|---|---|
| 2026-06 to 2026-09 | Consensus method versions v1-v5: futures-200 → five-axis → ambiguity-ICL → sentence boundary → oracle future vote + sampled probe | **adopted** v5 + oracle as the canonical recipe, 2026-09-28 | each version and what it bought, at all four latencies, is on the linked page | [[consensus-method-evolution]], [[consensus-v5-oracle-recipe]] |
| 2026-09-06 | Fix the Simul-tst repetition loops inside the shared inference code (one method only) | **dropped**; rule since 2026-09-06, restated 2026-09-13 | the baselines use the same train-infer-eval chain, which the mentor wrote; a decoding-time patch would help only our method. Fixes go to the data side, or to the mentor first | [[2026-09-train-test-horizon-gap]]; memory: feedback_shared_pipeline_fairness |
| not recorded (page created 2026-10-03) | Fixed multiplier 1 (one 960 ms clip per training turn) instead of random 1-12 | **negative** | ties or wins at 960 ms, loses at 2,880 / 3,840 ms for every method, with lower BLEU and more latency | [[2026-10-even-mix-method-comparison]] |
| 2026-10-04 | 20,000 training rows instead of 12,500 for all three methods | **negative**, 2026-10-05 | more data does not widen consensus's talk-set gap | [[2026-10-even-mix-method-comparison]] (20k section) |
| not recorded (first seen 2026-10-05) | Paper-consistent Hibiki (spike removal + 2 s minimum lag) | **adopted** as the Hibiki baseline, 2026-10-06 | matches the Hibiki paper; best near-cue sense by waiting on every word, behind all at matched latency | [[hibiki-baseline-vs-paper]] |
| 2026-10-10 | Timing the fixed reference (design v3) instead of writing new target text | **adopted**, 2026-10-10 | the step since then only decides timing; all methods are reference-based | [[consensus-timing]], [[2026-10-ambiguity-sampler-v3]] |
| 2026-10-10 | Gemma as a future writer in design v3 | **dropped**, 2026-10-10 | it rarely blocks anything useful | [[2026-10-ambiguity-sampler-v3]] |
| 2026-10-15 | Report the hard set only on the cleaned 222 items | **adopted**, 2026-10-15 | mixing 288- and 222-item numbers confused the report | [[2026-10-v3c-retrain-results]]; memory: feedback_hard_set_222_only |
| legacy (old reference-free pipelines) | MetricX QE filter on hard-ambiguity training and test data | **dropped**, 2026-10-16 | all methods are reference-based now, so QE would only judge the reference; reference checks and audits do that job. MetricX stays as a metric | [[2026-10-east-simulmustc-v3c-diagnosis]]; memory: feedback_no_qe_filter_reference_based |
| not recorded | GigaSpeech reference-free line (LLM-written targets) | **dropped** (paused), 2026-10-16 | work moved to the hard-ambiguity dataset only | index.md "Key findings" |
| 2026-10-18 | Expand the German inventory (Wiktionary, lower zipf, German-only splits) | **dropped**, 2026-10-18 | Haoling: build from the 2,409 usable lemmas, whatever size that gives | [[2026-12-german-v6]] |
| 2026-10-20 | Thinking on (or a stronger translator) for one baseline's target synthesis (unitfree6) | **dropped**, 2026-10-20 | unfair: every baseline keeps Qwen3.6-35B-A3B with thinking off, so a gain comes from the method only | memory: feedback_baseline_translator_no_thinking |
| not recorded (case study 2026-10-21) | unitfree5 / SimulSense-Free baseline (reference-free interpreting units) | **dropped**, 2026-10-30 | weakest v3c baseline, the unitfree6 / unitfree7 fixes did not help, and its source paper is not public, so it cannot be cited | [[2026-10-simulsense-free-case-study]]; memory: project_unitfree5_dropped |
| 2026-10-22 | Seed-1 reruns of baselines (zh / de word-align and Simul-MuST-C, 2026-10-22 to 10-28) | **dropped**, 2026-10-29: one seed per method | the question was settled (Chinese failures were chance; German ones come from the TED intro music) | [[2026-10-retrain-results-notes]]; memory: feedback_v4_only_same_pipeline_all_languages |
| 2026-10-22 | German word-cut rechunk (chunks hold whole words) | **adopted**, 2026-10-22 | SimulEval joins chunks with a space; hard-set XCOMET .901 → .920 after the fix | [[2026-12-german-v6]] |
| 2026-10-29 | Same pipeline in every language (Chinese punctuation fix for German / Japanese EAST and Simul-MuST-C) | **adopted**, 2026-10-29 | a baseline must not look worse for reasons outside its method; decide each step for all languages in advance | [[2026-10-retrain-results-notes]]; memory: feedback_v4_only_same_pipeline_all_languages |
| 2026-10-29 | Retire the v3 / v3c hard-ambiguity data | **adopted**, 2026-10-29 | v4 replaces it (956 vs 3,521 lemmas); no more compute on v3 | [[2026-10-v3-retired]] |
| 2026-11-04 | Hard set v5 (WordNet lexicon, cue buckets by chunk, Claude WMT26 reference gate) | **negative**: replaced by v6, 2026-11-18 | v5 ST equals v4 ST on XCOMET (.809 vs .803-.810, three v4 runs) but loses sense on hard-222 (.559 vs .613-.658) | [[2026-11-hard-set-v6-pipeline]]; `archive/hard_set_v5_design_20261104/DESIGN.md` |
| 2026-11-04 | Timing-settings ablation on v4 data (natural futures, ε floor, min futures) and the detector ablation D0-D3 | **dropped**, 2026-11-04 20:08 | v5 was going to replace the data | `archive/decoder_ablation_20261104/PLAN.md`; RUN_BOARD.md (stopped entry); memory: project_hard_set_v5 |
| 2026-11-18 | Hard set v6: cross-sentence timing fix, new detection prompt, no prefix judge, one row check (D8) after timing | **adopted**, 2026-11-18 | fixes the suspected causes of v5's sense loss | [[2026-11-hard-set-v6-pipeline]]; `hard_set_v6_design_20261117/DESIGN.md` |
| 2026-11-22 | Methods train on the same rows: "mostly the same is enough" | **adopted**, 2026-11-22 | a row one method cannot time is still used by the others; one skipped Hibiki row had stopped a chain for ~40 min | memory: feedback_same_rows_mostly_is_enough |
| 2026-11-26 (frozen as an extra test) | MuST-C natural-ambiguity test set (643 items from MuST-C en-zh train) | **dropped**, 2026-12-01 | no rights to MuST-C (Siqi); tst-COMMON eval kept (2026-12-06) | `archive/mustc_diagnosis_20261201/REPORT.md`; memory: project_mustc_natural_ambig_testset |
| 2026-11-27 | 5 s end pad (was 2 s) and YAAL on the speech only (2026-11-28) | **adopted** | slow systems can finish; the pad must not lower YAAL | memory: feedback_no_test_set_changes_for_one_method, feedback_yaal_speech_only |
| 2026-11-29 | Hibiki lag 0 (no 2-chunk margin) as an extra baseline | **adopted** as a baseline; **negative** for lag 0 (Usil rows, 2026-12-10) | below consensus-ST on all 9 sets (Gemma +1.95 to +8.37 for consensus); same-latency win for consensus on hard-222 (+8.37); lag 0 wins none | `ablation_composition_20261206/report_UsilB/Usillag0_report.md`; [[2026-12-v6-results-notes]] |
| not recorded | Version C of the v6 Chinese set (12,000 rows: 10,716 synthesized + 1,284 real speech; judge p_full ≥ .8, ≥ .3 bit) | **adopted**, 2026-11-30 | D (12,942 rows) and the 14,000-row set were trained too; D failed check 1 of the dev comparison, the 14,000-row set all three | [[2026-12-v6-results-notes]]; `archive/v4_vs_C_20261130/README.md`; memory: project_hard_set_v6_design |
| 2026-11-30 | Blind label check of C (100 SAME + 100 DIFFERENT rows) | **dropped**, 2026-11-30 13:45 | Haoling: "先不做"; C stays unchanged | memory: project_hard_set_v6_design |
| 2026-12-07 | Silence chunks: 2 silent chunks after every row, 30 % of rows move the last target into the first one | **adopted**: Hsil best of four arms (2026-12-09); Usil = U + silence | fixes truncation at the 5 s end pad (U → Usil: 59 → 11 truncated outputs over five sentence sets); silence without moving the target truncates more (hard v2: 165 vs S's 50); Usil = Hsil quality at 36-122 ms lower speech-only YAAL | `diag_S_20261207/README.md`, `silence_C_20261208/README.md`, `report_new4/new4_report.md`, `report_Usil/Usil_report.md` |
| not recorded | More GigaSpeech mining (e.g. on Wilson's account) | **dropped**, 2026-12-08 ~15:54 | GigaSpeech XL is judged almost completely under the current lexicon and rules | memory: project_data_composition_ablation |
| 2026-12-08 | Long rows, step 1: H-long (Siqi's multi-sentence idea; added sentences translated alone, no review) | **negative**, 2026-12-09 | only 1,521 of 6,000 speech rows grew; truncation not fixed (46 vs H 50); hard v2 Gemma −1.37 (p .001); below Hsil everywhere | `report_Hlong/Hlong_report.md` |
| 2026-12-09 | Talk decode noise: rerun Hsil's talks with vLLM seeds 0 / 1 / 2 | **adopted** as the yardstick, 2026-12-10 | talk Gemma SD about 1.2 (ACL) / 0.1 (Simul-tst) / 0.8 (RealSI); a same-seed rerun is a new draw; no sentence-level paired tests on talks | `checks_20261209/FINDINGS.md` |
| 2026-12-10 | Missing final period: fix it to raise BLEU | **dropped**, 2026-12-10 | adding "。" gains at most +0.12 BLEU on hard v2 (Usil +0.05); talks end with a mark in 40 of 42 | `period_check_20261210/README.md`; `multisent_20261208/joint_20261210/README.md` |
| 2026-12-10 | Hard test v2 for new systems | **dropped**, 2026-12-10 (off the results page 2026-12-12) | keep one synthesized set (clean 222) and one real-speech set (GigaSpeech v3) | [[2026-12-v6-results-notes]]; memory: feedback_new_systems_hard_sets_222_v3 |
| 2026-12-10 | Long rows, step 2: Usil-long (grown rows translated as one text, Claude-reviewed) | **negative** (no clear gain), 2026-12-11 | 1,712 rows swapped; no Gemma gain survives Holm over 4 sets; only XCOMET on GigaSpeech v3 mn (+.0144) does; slower (+36 to +364 ms speech-only YAAL) | `report_Usillong/Usillong_report.md` |
| 2026-12-11 | Sentence-end release in consensus timing: write a sentence's pending text when its English sentence ends | **open** (a method change; Haoling's call) | the timing rule "reference" drops 31.5 % of grown rows, mostly because one never-agreed token blocks every later sentence; a release would keep net ~200-390 more aligned rows (estimate) | `multisent_20261208/joint_20261210/why_filtered/README.md`; related v6 TODO in [[2026-11-hard-set-v6-pipeline]] "Open" |
| 2026-12-12 | Training-noise seed runs (Usil and Usil-long, 2 more seeds each) | **dropped**, 2026-12-13 | Haoling: no tests on different GPUs; one training per arm, read against the decode noise | `long_rows_plan_20261212/PLAN.md` |
| 2026-12-12 | Talk-history analysis (talk quality by history length and start; plan step 1.1) | **dropped**, 2026-12-13 | dropped with the seed runs; only more and longer rows go on | `long_rows_plan_20261212/PLAN.md` |
| 2026-12-13 | Long rows, step 3: Usil-xl (grow rows to ≥ 30 s, ≤ 58 s; more rows than H's own) | **open** (running) | the talk history the model sees is 29-58 s; earlier grown rows stopped at 29.5 s. 10,292 grown rows built 2026-12-13 | `long_rows_xl_20261213/README.md`; RUN_BOARD 2026-12-13 03:00 |
| not recorded | Test-time future sampling (consensus over sampled futures at inference, inside the speech model) | **open**, not tried | a literature note found no work on test-time future prediction in an end-to-end speech LLM; any such change touches the shared inference code (row of 2026-09-06) | `archive/research_notes/SimulST timing data and ambiguity work/recent_timing_synthesis.md` (compiled 2026-11-21); [[consensus-method-evolution]] |

## Open now (2026-12-13)
- Sentence-end release in the timing (no run; needs a timing re-run to give a real count).
- Usil-xl: build running; one training and the usual evals follow.
- Test-time future sampling: an idea only.
- German v6 data: see [[2026-12-german-v6]] (timing wave `w_deu4` running).

## Standing rules behind several rows
- **Fairness.** Shared inference code, the baseline translator, the test audio and every pipeline step are the same for
  every method and language (rows of 2026-09-06, 2026-10-20, 2026-10-29, 2026-11-27).
- **One run per arm.** Seed runs were dropped twice (2026-10-29, 2026-12-13). Differences are read against the measured
  decode noise (row of 2026-12-09), and the reports say so.

## Related
[[consensus-method-evolution]] · [[consensus-v5-oracle-recipe]] · [[2026-12-german-v6]] · [[2026-12-v6-results-notes]] ·
[[2026-11-hard-set-v6-pipeline]] · [[2026-10-retrain-results-notes]] · [[2026-10-v3-retired]] ·
[[2026-10-simulsense-free-case-study]] · [[hibiki-baseline-vs-paper]] · [[2026-10-even-mix-method-comparison]] ·
[[consensus-timing]] · [[llm-as-a-judge]]
