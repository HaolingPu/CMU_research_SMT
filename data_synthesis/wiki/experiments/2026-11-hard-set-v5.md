---
title: Hard ambiguity set v5 (zh) — design, screens, runs, timing, eval
type: experiment
tags: [hard-ambiguity, dataset, synthesis, timing, v5, eval]
sources:
  - ../../archive/hard_set_v5_design_20261104/DESIGN.md
  - ../../archive/hard_set_v5_design_20261104/yield_report.txt
  - ../../hard_set_v5_pilot_20261104/report_v5p.txt
  - ../../hard_set_v5_pilot_20261104/OVERNIGHT_PLAYBOOK.md
  - ../../archive/hard_set_v5_screen_20261105/report_screen.txt
  - ../../archive/hard_set_v5_screen2_20261105/report_screen2.txt
  - ../../archive/real_speech_mine_20261105/PLAN.md
  - ../../archive/hard_set_v5_run_20261107/run_manifest.txt
  - ../../hard_set_v5_full_20261108/run_manifest.txt
  - ../../archive/hard_set_v5_far_20261109/far_requests_v5.py
  - ../../archive/hard_set_v5_far2_20261110/far_requests_v5y.py
  - ../../archive/hard_set_v5_mid_20261111/topup_requests_v5z.py
  - ../../archive/hard_set_v5_proven_20261112/proven_requests_v5q.py
  - ../../archive/hard_set_v5_wikt_20261112/wikt_lexicon_v5w.py
  - ../../archive/hard_set_v5_lowfreq_20261111/floor_main_v5c.py
  - ../../archive/hard_set_v5_timing_20261110/TIMING_QC_20261112.md
  - ../../archive/hard_set_v5_timing_20261110/TIMING_QC_20261114.md
  - ../../archive/hard_set_v5_timing_20261110/lemma_floor_estimate.md
  - ../../hard_set_v6_design_20261117/V5_CHAIN_MAP.md
  - ../../archive/results/v5_vs_v4_seg960_20261116.md
  - ../../archive/results/v5_hard_drop_diagnosis_20261117.md
  - ../../v6_eval_20261122/results/results_seg960_20261126.md
  - ../../v6s_arms_20261127/RESULTS_5s_20261128.md
  - ../../gigaspeech_hard_v3_eval_20261202/RESULTS_mn.md
  - ../../gigaspeech_hard_v3_eval_20261202/RESULTS_far.md
  - ../../RUN_BOARD.md
created: 2026-12-13
updated: 2026-12-20
---

# Hard ambiguity set v5 (zh) — design, screens, runs, timing, eval

v5 was the Chinese hard-ambiguity training set built 2026-11-04 to 2026-11-15 (frozen 2026-11-15 12:00; its eval ran to 11-16). Each row has an ambiguous English word early
and a later word (the cue) that settles its sense, and the two senses need different Chinese words. It was frozen at
**10,400 rows** (8,232 written by an LLM, 2,168 mined from real GigaSpeech speech). Trained with consensus timing, it matched
v4 on XCOMET but was **5-10 points lower on sense accuracy** on the clean 222 hard test set. The diagnosis led to v6
([[2026-11-hard-set-v6-pipeline]]). Terms: "timing" = the data step that times the Chinese reference; "decode" = model
inference only.

## Design (2026-11-04)
Source: `archive/hard_set_v5_design_20261104/DESIGN.md`.
- Two parts: A = synthetic rows (an LLM writes the English), B = checks on them. Requests mix 12 situations, 24 topics under
  Real SI's 10 domains, and 10 forms.
- Decisions at the 2026-11-04 meeting with Siqi: a WordNet lexicon; cue buckets by 960 ms chunk; a code check of the cue;
  literal dedup (datatrove); a reference review (B2) with the WMT26 GEMBA-ESA prompt, pass = score > 90; GigaSpeech voices.
- 2026-11-05: a sense pair needs two different words in zh, de or ja (union); 13 examples in the prompt. Lexicon: 6,566 entries,
  5,348 lemmas, 11,752 pairs (WordNet + wordfreq, zipf >= 3.5).
- Yield check on v4 data (`yield_report.txt`): of 830,076 judged sentences, 22,438 pass a >= 1 bit judge rise and 8,563 of those
  are must-guess (about 1.03 % per judged sentence). "Must-guess" = the word-align baseline (SimAlign + LaBSE) must write the
  word before the cue arrives.

## Pilot (2026-11-04 overnight)
Source: `hard_set_v5_pilot_20261104/report_v5p.txt`. 8,000 requests (2,000 pairs x 4, 930 lemmas). Funnel: code checks 5,513
-> 1 bit judge rise 271 -> cue at the jump 189 -> audio 147 -> A4 (Claude review of the English) 40 -> B2 37 -> must-guess 12
-> buckets 6 -> balance 3. That is 0.002 rows per request; 12,500 rows would need about 8.3M requests. A4's main drops: not
natural 71, form off 41. Deviations (`OVERNIGHT_PLAYBOOK.md`): a 2,200-pair sub-lexicon, Claude reviews by agents, zh only.

## Writer screens (2026-11-05)
Arms: S0 (one step, thinking off), SB (thinking on), SA (two steps: prefix, then ending), SAB (two steps + thinking).
Writer = Qwen3.6-35B-A3B. Judge = Qwen3.6 letter log-probs on prefix vs full row; the gate was lowered to a 0.5 bit rise.

| screen | S0 | SB | SA | SAB | source |
|---|---|---|---|---|---|
| 1: rows per call after must-guess | .0030 | .0060 | .0017 | .0082 | `archive/hard_set_v5_screen_20261105/report_screen.txt` |
| 2: must-guess rows per call | .0020 | .0090 | .0020 | .0127 | `archive/hard_set_v5_screen2_20261105/report_screen2.txt` |
| 2: writer GPU-h for 12.5k rows | 1,442 | 4,747 | 474 (8 rows) | 2,413 | same |

- Screen 1: S0 often decided the sense before the cue (37.8 % leak) vs 0.4 % for SAB. SAB still had 42.0 % wrong sense at the end.
- Screen 2 dropped 4 forms, wrote endings from every open prefix, and allowed 3 B2 tries. SAB was chosen, but its 2,413 GPU-h
  sat above the plan's "> 2,000 rethink" line. So real-speech mining started the same day (`archive/real_speech_mine_20261105/PLAN.md`).

## The runs (parts of the frozen set)
Source: `hard_set_v6_design_20261117/V5_CHAIN_MAP.md` section 0 and the per-step lists. All synthetic parts use arm SAB.
Steps: writer -> judge gate (0.5 bit, p_full >= .9, cue at the jump, cue word gives >= half the rise) -> Qwen3.8 translates x3
-> must-guess -> B2 (Claude Opus 5.5 via `claude -p` on the Mac; GEMBA-ESA, no major error, score > 90, planned sense)
-> MOSS-TTS + [[mfa]] -> merge (end-time chunk gap 1-6, dedup).

| part | what | requests | gate items | must-guess | B2 pass | final rows |
|---|---|---|---|---|---|---|
| v5f | main run (`run_20261107` 13,853 + `full_20261108` 30,865) | 44,718 | 13,308 | 10,187 | 5,067 | 3,223 |
| v5x | far trial (`far_20261109`) | 2,000 | 628 | 542 | 287 | 153 |
| v5y | far scale-up (`far2_20261110`) | 15,000 | 3,948 | 3,578 | 1,855 | 932 |
| v5z | middle + far top-up (`mid_20261111`) | 17,766 | 3,652 | 3,191 | 1,626 | 949 |
| v5q | proven pairs (`proven_20261112`) | 16,890 | 5,785 | 4,672 | 2,416 | 1,410 |
| v5w | Wiktionary lexicon (`wikt_20261112`) | 3,732 | 1,267 | 972 | 584 | 349 |
| v5cm | low frequency, zipf [3.2, 3.5) (`lowfreq_20261111`) | 10,504 | 3,360 | 2,646 | 1,241 | 745 |
| v5cl | low frequency, zipf [3.0, 3.2) (same run) | 6,452 | 2,269 | 1,753 | 794 | 471 |
| **S total** | | **117,062** | **34,217** | **27,541** | **13,870** | **8,232** |

- v5f launched 2026-11-07 23:26 (`archive/hard_set_v5_run_20261107/run_manifest.txt`, 2,367 lemmas, 16 shards) and 2026-11-08 01:05
  (`hard_set_v5_full_20261108/run_manifest.txt`, 7,720 pairs, 48 shards).
- Far runs (`far_requests_v5.py`, `far_requests_v5y.py`): v5f had only 616 far rows of 4,601; 1,501 of 2,018 lemmas had none.
  Far = cue 5-6 chunks after the word. v5y added `avoid_cues` (83 of 234 trial rows repeated a known (lemma, cue)).
- v5z (`topup_requests_v5z.py`): goal >= 10k rows after the timing rules (`decoder_rules_v5.py`); buckets by end-time chunk gap (near 1-2, middle 3-4,
  far 5-6). v5q (`proven_requests_v5q.py`): pairs that already gave a kept row yield 0.160 kept rows per request vs 0.058.
- v5w (`wikt_lexicon_v5w.py`): Wiktionary senses for lemmas with no v5 row. Low frequency (`floor_main_v5c.py`): a first read
  found [3.0, 3.2) rows contrived, but a blind control (contrived 8 vs 9 of 30) did not; Haoling put the band back 2026-11-13.
  `lemma_floor_estimate.md` had estimated about 840 usable new lemmas and about 2,100 rows before rules from zipf 3.0.
- Cost: 499,217 writer calls (60.6 per final row), about 738 writer GPU-h, 14.2 requests per final row. B2 cost: not recorded.
- Mined speech (v5s, `archive/real_speech_mine_20261105`): 4,370,412 occurrences judged -> 81,992 pass (1.88 %) -> 51,641 candidates
  -> 11,623 merged -> must-guess 6,455 -> B2 4,588 -> 3,714 merged -> rules 2,820 -> **1,690 final**.
- v5se: 1,200 short v5s rows got the next sentence(s): 858 extended -> 728 B2 -> 679 timed -> 518 rules -> **478 final**.

## Timing, quality checks, freeze
- Detection of the ambiguity list (prompt byte-identical in `code_v27` and `code_v30`, 115.7 GPU-h), then consensus-ST
  timing with `code_v27` and `--sentence-end-completion` (80.2 GPU-h), then `decoder_rules_v5.py` (V5_CHAIN_MAP T2-T4).
  The rules kept 12,011 rows (v5e 6,262 / 8,556; v5q 1,627 / 2,188).
- QC 2026-11-12 (`TIMING_QC_20261112.md`, 6,262 v5e rows): ST writes before the cue 22.9 % vs v4 29.7 %; cue in the last chunk
  13.4 % vs 1.0 %. A 100-row read: about 1 in 5 rows not a real ambiguity; verdict "timing is good".
- QC 2026-11-14 (`TIMING_QC_20261114.md`, 7,246 rows): 8.3 % of rows dump >= 80 % of the text at the end vs 1.2 % in v4;
  965 speech rows have only 2-4 chunks. Options A / B / D; Haoling chose D (RUN_BOARD 2026-11-15 12:00).
- Freeze (`freeze_v5.py`, job 11161028): 16,659 items -> rules 12,011 -> v5se swap 11,493 -> filter D (drop <= 4 chunks: 674;
  ST >= 80 % at the last chunk: 323) 10,496 -> caps 16 per lemma, 3 per (lemma, cue) -> **10,400 rows, 3,105 lemmas;
  near 4,903 / middle 3,778 / far 1,719.**

## Eval: v5 vs v4 (consensus-ST, 960 ms chunks)
Final audio + 2 s (`v6_eval_20261122/results/results_seg960_20261126.md`), the setting of the 2026-11-18 decision:

| set | system | Gemma | XCOMET-XL | MetricX | sense correct | YAAL (2 s-padded source) / LongYAAL (ms) |
|---|---|---|---|---|---|---|
| clean 222 | v5 consensus-ST | 75.40 | .8087 | 2.752 | .559 | 1,040 |
| clean 222 | v4 consensus-ST | 76.08 | .8028 | 2.819 | .613 | 1,189 |
| control 100 | v5 / v4 consensus-ST | 84.79 / 84.95 | .8707 / .8683 | | | 822 / 1,005 |
| ACL 60/60 | v5 / v4 | 75.67 / 75.05 | | | | 1,702 / 1,814 |
| Simul-tst | v5 / v4 | 77.65 / 76.40 | | | | 1,418 / 1,599 |
| RealSI | v5 / v4 | 69.30 / 70.03 | | | | 1,659 / 1,898 |

- The claim holds on this audio. v4's three runs score XCOMET .803 / .810 / .808 and sense .613 / .653 / .658, so v5's .809 ties
  on XCOMET and is 5.4-9.9 points lower on sense, below all three runs (RUN_BOARD 2026-11-18). Against one v4 run the sense
  gap is not significant (p 0.118).
- v5 is also faster on every set, so these are not matched-latency comparisons.
- Other audio, kept apart: original audio (`archive/results/v5_vs_v4_seg960_20261116.md`): v5 lower on XCOMET too (.801 vs .817) and
  sense .545 vs .631. 5 s audio (`v6s_arms_20261127/RESULTS_5s_20261128.md` sections 3, 7, 8): Gemma 74.41 vs 77.28, XCOMET
  .7954 vs .8154, sense .554 vs .653; speech-only YAAL 1.93 vs 2.06 s.
- GigaSpeech hard v3 (real speech, 5 s): mn Gemma 71.16 vs 72.33, sense .587 vs .629, speech-only YAAL 1.93 vs 2.46 s
  (`RESULTS_mn.md`); far Gemma 69.50 vs 73.05, sense .452 vs .500, YAAL 2.10 vs 2.60 s (`RESULTS_far.md`).

## Why sense dropped -> v6
Source: `archive/results/v5_hard_drop_diagnosis_20261117.md`.
- Test side (clean 222, original audio): v5 consensus-ST writes the sense word before the cue in .685 of items vs .595 for v4;
  median write time -1005 vs -585 ms against the cue end.
- 25 items go correct -> wrong. In 20 of them v5 writes word-align's prior guess, only earlier.
- Main cause, in the training targets: the cue sits in a later sentence in 25.6 % of v5 rows vs 4.5 % in v4. Timing wrote at
  the sentence end without futures (`--sentence-end-completion`), so 79 % of those rows write the word early. They are 2,108
  of the 3,238 early v5 rows (65 %), vs 515 of 3,552 in v4.
- Other factors named: the word missing from the detection list (38 % of v5 early rows with the cue in the same sentence,
  32 % of v4); a smaller set
  (10,400 vs 12,500 rows, shorter rows, about 29 % fewer training chunks).
- Fix for v6: timing code `code_v30` (= `code_v27` + the cross-sentence patch), arm SX = ST + `--hold-across-sentences`.
  Smoke test (job 11188432): all 16 cross-sentence rows with the word listed now write at or after the cue (0 / 16 before);
  mean write chunk +0.45 (about 430 ms).
  > **Outcome (added 2026-12-20):** the same flag switched sentence-end completion off in every v6 arm (found 2026-12-17: a non-final
  > sentence was finished at its own full stop at only 29.0-46.5 % of sentence ends, cue in a later / the same sentence;
  > `trunc_sentence_check_20261215/sentence_end_finish.txt`). The diagnosis file already
  > noted the unflushed first sentence of a cross-sentence row (its "ribbon" case, +1.8 chunks). Later recipe: completion on,
  > last clip padded to 960 ms; see [[2026-12-progress-since-1215-meeting]].

## Related
[[2026-11-hard-set-v6-pipeline]] · [[2026-11-test-sets-and-eval-rules]] · [[2026-10-retrain-results-notes]] ·
[[2026-12-v6-results-notes]] · [[2026-10-ambiguity-sampler-v3]] · [[consensus-timing]] · [[gigaspeech]] · [[mfa]] ·
[[llm-as-a-judge]] · [[acl-6060]] · [[simul-tst-common]] · [[2026-09-realsi-eval]] · [[babel-cluster]]
