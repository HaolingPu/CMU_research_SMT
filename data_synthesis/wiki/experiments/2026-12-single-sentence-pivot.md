---
title: "Single-sentence pivot (zh, 2026-12-15 onward): truncation check, phase 0/1 arms, natural long rows, test-set split and top-up"
type: experiment
tags: [hard-ambiguity, truncation, cross-sentence, phase1, test-set, gigaspeech, zh, status]
sources:
  - ../../trunc_sentence_check_20261215/REPORT_zh.md
  - ../../trunc_sentence_check_20261215/ASSEMBLY_zh.md
  - ../../trunc_sentence_check_20261215/DATA_PLAN_v2_zh.md
  - ../../trunc_sentence_check_20261215/PLAN_20261215_after_meeting.md
  - ../../trunc_sentence_check_20261215/phase1_20261216/DESIGN.md
  - ../../trunc_sentence_check_20261215/phase1_20261216/PHASE0_RESULTS.md
  - ../../trunc_sentence_check_20261215/phase1_20261216/PHASE1_RESULTS.md
  - ../../trunc_sentence_check_20261215/long_rows_20261215/README.md
  - ../../trunc_sentence_check_20261215/test_topup_20261216/README.md
  - ../../trunc_sentence_check_20261215/baselines_20261215/WILSON_MESSAGE.md
  - ../../single_item_audit_20261220/README.md
  - ../../gap2_main_20261220/README.md
  - ../../RUN_BOARD.md
created: 2026-12-16
updated: 2026-12-20
---

# Single-sentence pivot (zh, from 2026-12-15)

Status page for the work that started with the 2026-12-15 meeting of Haoling and 思琦 (Siqi Ouyang). It is kept up to date
by the hourly overnight checks (Haoling, 2026-12-16 ~02:00: "进展记在 wiki page 里面，我到时候会让 Codex 来检查"). Paths
are relative to `CMU_research_SMT/`. `TSC/` = `trunc_sentence_check_20261215/` (Mac); BABEL twin
`~/slurm_runs/trunc_sentence_check_20261215/`. Earlier ablations: [[2026-12-data-composition-ablation]] (Usil = the
tentative main arm), [[2026-12-long-rows]] (grown rows). Pipeline: [[ambiguity-data-synthesis]], [[timing-pipeline]]. Test rules:
[[2026-11-test-sets-and-eval-rules]].

Summary of everything since the 12-15 meeting (changes, new data, pipeline, classification, results): [[2026-12-progress-since-1215-meeting]]. This page keeps the day-by-day record.

Reading order: the log below is an append log whose entries are not in strict time order (sections 3 and 5 mix ascending and
descending runs; the 12-20 entries start at "12-20 ~12:10 PST"). Older entries keep their original wording; where a later
decision or rule overtook them, an "Outcome" or "Superseded" note was added on 2026-12-20. Start with the block below.

## Current state (2026-12-20)

- Main system: Usil, tentatively (Haoling 2026-12-14). NoX-Pad has been the open alternative since 2026-12-17; no later decision is recorded. New training rows use the NoXCp timing recipe (sentence-end completion on, last clip zero-padded to 960 ms; Haoling 2026-12-19 ~23:15 PST), and the gap-2 main set (`gap2_main_20261220/README.md`, tentative arm v6f5sG2Cp, started 2026-12-20) is built on NoXCp's 12,389 rows.
- Gap-2 set (Haoling 2026-12-20): near = gap 2 only, in test and training; the cue must end after 2.88 s (the first write at inference) in test only (Haoling 12-20 ~14:20 PST let training keep early cues: a training row's first turn is one chunk); the arm v6f5sG2Cp trains consensus ST only, its word-align / Hibiki wait for a /data cleanup (15:45 EST). Census 15:51 EST: 12,536 rows by the rules (near 3,195 / middle 5,578 / far 3,763; NoXCp 10,651 + v7 middle / far 1,885 before the v7 filters), screen-hard 7,918 (63 %). Haoling (12-20 ~13:10 PST): hard rows only, ~8,000 is enough: at most 7,918 rows (near 1,808 / middle 3,715 / far 2,395; real speech 1,006 = 13 %, synthesized 6,912); the 834 v7 near gap-2 rows are not added. Open: whether to time and add the untimed pool's hard speech (`gap2_main_20261220/README.md`, `g2_mix.py`). Targets (Haoling 12-20 ~13:40 PST): all hard; synthesized 2/3, speech 1/3; far and middle first, near a bit less: about 9,200 rows once the pool's hard speech is timed (`gap2_main_20261220/README.md`; ~12,400 with part_b, near ~33 %). Haoling 12-20 ~14:05 PST: "开始timing 只要是hard case 就timing": wave wpool, the 1,942 hard pool rows training can use (near gap 2 1,182, 358 of them with an early cue / middle 459 / far 301; `pool_retime_20261220/`). Test items: 1-3 sentences, mean length near training's (24.3 words on whole rows; ~27 at 2 : 1); plan in `test_cut_plan_20261220/PLAN.md` (GigaSpeech v3: keep the ambiguous sentence and the next one when the two have <= 30 words, 25.6 words, recommended; or the ambiguous sentence only, 22.7). Haoling 12-20 ~14:10 PST: "然后你也去同时 cut 一下 test cases": cut B; scripts in `test_cut_plan_20261220/build/` (being drafted). Test near gap 2: 115 part_a rows passed the blind reading; the item build (translation, must guess, B2, audio) comes before the Opus passes, as in v3.
- Test rules: Headline test numbers use single + same-sentence items only (from 2026-12-18: clean 222 -> 218 items, control 100, GigaSpeech v3 mn 317 of 402, far 85 of 166); cross-sentence items are a separate ablation. From 2026-12-20 the clean-222 headline is the 176-item hard subset (`single_item_audit_20261220/hard_subset_ids.txt`; 42 weak / not-hard items removed by id; item files unchanged).
- German and Japanese: German and Japanese jobs were held 2026-12-15 and cancelled 2026-12-18 12:16 PST; they restart only with new submissions after the zh direction is fixed, and only on Haoling's word.
- wv7r (v7r kept rows after TTS + MFA): timed 2026-12-20, FINAL_REPORT 1,136 rows (near 613 / middle 388 / far 135).
- v7w: Sonnet screen + naturalness read done 2026-12-20 ~01:50 PST, kept 6,570 (near 3,276 / middle 1,864 / far 1,430; `data_audit_20261216/v7w_post/README.md`); wave wv7w merged 2,692 rows (near 1,330 / middle 984 / far 378) and its timing is running (detection 85 of 85; timing 2 of 34 at 15:51 EST).
- Test top-up part_b detection at 2026-12-20 15:51 EST: 783 shards done on our side (counts include shards copied from the other account), run B (雨林) 419 of 882.
- Natural arm NatCp (wave wnat2, 12,000 rows): word-align baseline trained and scored on 2026-12-20, NatCp ahead on every set; Hibiki baseline training still pending (Priority); it stays queued (Haoling 2026-12-20). Not on the hard-row arms' level on hard222 (70.60 vs NoXCp 75.77, Usil 77.41).
- Phase 1: draw 2 was scored 2026-12-16 22:40 EST; its gate was never run (phase 1 on hold since 12-16 19:05 PST); the noise unit for arms without a draw 2 is still open.
- Open: end-of-source token (not built); wms1 (1,943 rows pass, 2,500 wanted); cutting the 633 own-sentence cross-screen rows; the part_b test pick; the speech scan for 思琦.

## 1. Decisions (2026-12-15 / 16)
- **Main message first, zh only.** German and Japanese jobs were put on `scontrol hold` on 12-15 until Haoling says the zh
  message is fixed. **Outcome (added 2026-12-20):** all of them were cancelled on 2026-12-18 12:16 PST (RUN_BOARD line 6711);
  they restart only with new submissions, on Haoling's word. The release command that stood here no longer applies.
- **Single-sentence setting.** The paper drops cross-sentence ambiguity (the cue is in a later sentence than the word) from
  the main claim and names it as a limitation. Haoling: "可以单句、可以多句，但不能跨句" for training.
- **Cross-sentence data is kept, not deleted** (Haoling 2026-12-15 late and 2026-12-16): in training as an ablation arm
  (B below; the 5,295 cross rows stay in the Usil release), in the test sets as a separate cross-sentence folder (section 5).
- **Truncation fix candidates:** an end-of-source token (Siqi's preference) or the silence step; phase 1 tests whether
  removing cross rows alone already stops the unfinished ends.
- **Outside baselines** (Siqi, Slack 2026-12-15): Hy-SimulMT and Babelfish-SimulST on our test sets, run by Wilson from
  LeiLiLab/Open-LiveTranslate PR 231 (`TSC/baselines_20261215/`; Haoling sends `WILSON_MESSAGE.md`). **Outcome (added
  2026-12-20):** nothing has run; both Wilson eval jobs failed twice with no scores, and on 12-19 the models were only written
  up (research, no download or job): recommendation to self-host both on BABEL, waiting for Haoling's choices D1-D5
  (`baseline_models_20261219/README.md`; RUN_BOARD line 6797).
- ACL deadline 2027-01-04.

## 2. Truncation check (2026-12-15, `TSC/REPORT_zh.md`)
- Word-align never truncates; lag-2 Hibiki without silence and without a test pad truncates.
- Usil rows are 54 % multi-sentence (speech 99 %: the miner adds the sentence after the cue's sentence; synthesized 31 %).
- In v6 consensus targets a sentence is finished at its end chunk only 29-48 % of the time (word-align 99.5 %): code_v31
  turns sentence-end completion off whenever `--hold-across-sentences` is on (`TSC/ASSEMBLY_zh.md`).

## 3. Phase 0 (existing outputs) and phase 1 (four new arms)
Design: `TSC/phase1_20261216/DESIGN.md` (reviewed). Phase 0 results: `PHASE0_RESULTS.md`.
- P0-1: arms with the silence step and the last target moved into it leave 5-9 % of single / same-sentence items unfinished;
  arms without it 12-33 %. Ssil0 (silence, nothing moved) writes nothing in the pad and truncates 32 items.
- P0-3: Usil's Gemma gain over T (~2-3 points) is general, not tied to the end failures. P0-4: 25 of 30 of U's outputs
  without a final mark lose no content.

| arm | name | rows | what it tests |
|---|---|---|---|
| A | `v6f5sNoX` | 12,705 | every Usil row that is not cross-sentence, U targets, no silence |
| A + silence | `v6f5sNoXsil` | 12,705 | the same rows with Usil's silence version |
| B | `v6f5sSwapX` | 12,705 | A with same-sentence multi rows swapped for 2,347 cross rows per cell |
| A + sil0 | `v6f5sNoXsil0` | 12,705 | A + 2 all-zero chunks, nothing moved (Haoling asked, 2026-12-15 19:18) |

State 2026-12-16 01:10 (`TSC/phase1_20261216/run_manifest.txt`):
- All four trainings finished. The NoXsil0 training was preempted twice; its last attempt found the export done.
- Evals launched for every arm: ACL, tst-COMMON, RealSI, clean 222, control 100, GigaSpeech v3 mn + far.
- Done by 01:10: ACL / RealSI / ctrl / v3 for NoX, NoXsil and SwapX (NoX hard too). tst and the remaining hard / ctrl were
  running or queued.
- Repairs at 01:10:
  - NoXsil0 ACL and RealSI failed on babel-w9-28 (vLLM engine start) and were relaunched as infer 11528047 / 11528050.
  - `~/slurm_runs/v3_train_20261010/launch_final_960.sh` now excludes babel-w9-28 (copy of the old file:
    `.before_w928_20261216`).
  - NoX's v3 mn shard 0 hit its 45-minute limit (201 items at ~17 s) and runs again as 11528053 with 1:30, score 11528054.
    The partial output was moved to `shard0.timeout_11526400`.
- Check 2026-12-16 02:40:
  - NoX has every eval done (v3 mn shard 0 rerun 11528053 + score 11528054 COMPLETED).
  - NoXsil0: everything done except tst (running, 2.5 h of its 4.5 h limit). Its ACL eval skipped as "already scored";
    the inference job had scored at 01:48, after its output at 01:44, so the score is current.
  - NoXsil: tst running, hard queued. SwapX: hard running; its tst scoring was preempted and requeued by itself.
  - No failures to repair.
- Check 03:40: SwapX is now done too (hard and tst scored).
  - NoXsil: tst running again after a preemption (the inference resumes), and hard was preempted and requeued itself.
  - NoXsil0: tst at 3.5 h of its 4.5 h limit; the inference resumes if it times out.
  - No failures.
- Check 04:40: NoXsil is done too (tst and hard scored).
  - NoXsil0's tst inference (11527568) timed out at 4:30 with 24 of 27 talks written. Its marker was moved to
    `.timeout_11527568.txt`, and `launch_final_960.sh` relaunched it (infer 11529055, eval 11529056, verify 11529057; the
    resume script runs the last 3 talks).
  - Every sentence set of all four arms is scored, so `end_completion_diag.py` (unchanged) runs on every system into
    `phase1_out/` (job 11529060).
- Check 05:40: NoXsil0's tst finished (resume 22 min, scored), so **all four arms have every eval scored**.
  - The follow-up chain started at 05:40:
    - Gemma inputs 11529233, then Gemma on the 5 s sets and the talks 11529234 (array 0-3);
    - GigaSpeech v3 inputs 11529235, then Gemma 11529236;
    - speech-only YAAL 11529237;
    - read job 11529238.
  - The diagnostic job 11529060 failed at once: the command I wrote contained the bash word `done`. It was resubmitted as
    11529239.
- **Draw 2** (DESIGN s.3: a second decode of the four sentence sets for A, B and T; its gap is the noise unit of the s.5
  rule). Nothing had launched it yet. `TSC/phase1_20261216/launch_draw2.sh` (written 05:55; two review rounds GO, rerun-safe):
  - per system, a folder of symlinks to draw 1's export (evaluation/ left out), named `<EXP>-draw2`;
  - the eval name `<system>_draw2`, so the unchanged launchers write draw 2 apart from draw 1;
  - a plain rerun is a new draw (a seed-0 rerun of the Hsil talks shared only 2-9 % of its sentences).
  - Submitted as job 11529250 (~06:10).
- **07:40 check.** Nodes: 102 drained, 30 still draining.
  - Our 16 waiting jobs (not de/ja) are now `JobHeldAdmin`: the admins held the queue for the maintenance. A user cannot release an admin hold.
  - On 12/17: if they are still `JobHeldAdmin` after service returns, draft a #babel-babble message for Haoling to send (drafts only). Do not resubmit duplicates.
  - de/ja: 21 `JobHeldUser`, unchanged.
- **Phase-1 result scripts (written during the outage, 07:xx; review GO with changes, all applied and re-tested).** All are in `TSC/phase1_20261216/report_phase1/`; run order:
  1. `bash fetch_phase1.sh` (one ssh; after the Gemma, YAAL, read and diagnostic jobs);
  2. `python3 -I gemma_phase1.py` (Gemma first: per set, per class, paired, the Gemma guardrail >= -2.0);
  3. `python3 -I compare_phase1.py` (primary endpoint: not finished_1 on the 720 single + same-sentence items, McNemar, 90 % CI,
     the s.5 reading with the draw-2 noise unit once draw 2 is scored, class splits, D1, sense guardrail >= -.04);
  4. `python3 -I build_table_phase1.py` (BLEU / COMET-22 / XCOMET / sense / truncated / speech-only YAAL; T and Usil checked
     against their published tables).
  Each was smoke-tested on phase-0 systems as stand-ins: compare's table equals PHASE0_RESULTS.md P0-1, and the T / Usil checks pass.
  Review fixes:
  - reading order: the +-2 equivalence test is reported beside the significance status, not before it;
  - noise unit for pairs with an undrawn checkpoint (see below);
  - YAAL guardrail (<= +100 ms per set) and XCOMET by item class added to build_table;
  - one-use helpers inlined.
  md5 (first 12): fetch_phase1.sh 5055037132a8;compare_phase1.py 5695a37c2a40;gemma_phase1.py 28100a192ada;build_table_phase1.py 4439742f9653 (12-16, after the doc's final check: a docstring-only
  fix gives 572b5c38c897; its print and table are byte-identical).
  After draw 2 is scored, run the diagnostic again so that `phase1_out/items.tsv` holds the `<system>_draw2` rows. Keep the first
  run as `phase1_out_draw1/`. compare_phase1.py reads the gaps from there.
  - **Open for Haoling (noise unit).** DESIGN s.3 gives a draw 2 to A, B and T only. s.5's noise unit is "the larger draw gap of
    the two checkpoints", but A + silence, A + silence nothing moved and Usil have no draw 2. compare_phase1.py gives such a
    checkpoint the largest gap of A, B and T. Without that, the stop-rule pair A + silence vs Usil never gets a noise unit.
    The alternative is a draw 2 of A + silence and Usil as well: launch_draw2.sh with two more systems, about 4 short eval jobs
    each.
- **06:40 check: BABEL maintenance, nothing runs until 12/17.**
  - Slack #babel-babble: the cluster is offline all day 12/16 from 9:00, and service returns 12/17.
  - Every node has been draining since 05:17 (reason `Cluster_Reboot_Maintenance_20261216`), so no job of ours started after 05:10.
  - Waiting (37 jobs, list in `TSC/phase1_20261216/queue_before_maintenance_20261216.txt` on BABEL):
    - phase-1 follow-ups 11529233-38;
    - diagnostic 11529239;
    - ms1c_filter 11529240;
    - draw2_launch 11529250;
    - scan driver 11529152 (part_a 47/157 shards done);
    - de/ja 21 tasks (held).
  - After the maintenance, check that the queue is still there. If it is gone, resubmit:
    - follow-ups: `submit_followups_phase1.sh`;
    - diagnostic: `phase1_diag` (`end_completion_diag.py phase1_out <arms>`);
    - `ms1c_filter.sbatch`;
    - `launch_draw2.sh`;
    - scan: `bash detect_drive.sh part_a start`;
    - de/ja: see the resume line in the de/ja pause note.
  - The maintenance moves hf_cache storage, so check that the first Gemma job finds its model.
- **14:49 PST check (17:49 EST): BABEL is back, and the queue survived the maintenance** (jobs restarted 17:42 EST).
  - Phase-1 follow-ups COMPLETED: Gemma inputs 11529233 / 11529235, speech-only YAAL 11529237, read job 11529238,
    diagnostic 11529239. Gemma 11529234 (5 s sets + talks) and 11529236 (v3) are running, so the Gemma model was found after
    the storage move (v3 task 0 finished in 6 min).
  - Draw 2 (11529250) linked the exports of A, B and T and queued their sentence-set evals (hard / control 11529523-36,
    GigaSpeech v3 mn / far 11529539-50). They wait on the preempt GPU cap; the scan's shards have nice 100, so these go first.
  - Scan part_a: 48 of 157 shards complete, 8 running (11529524_48-55).
  - ms1c_filter 11529240 failed in 1 s at its test-signature gate: `md5sum -c` cannot read `test_signature.md5`, which holds
    the bare hash. The gate now compares the hash the way `ms_draw.sbatch` and `xl_build.sbatch` do (md5 151ff5c5; the old
    copy is `ms1c_filter.sbatch.before_md5fix_20261216`). A review runs before the resubmit.
- **15:40 PST check (18:40 EST).**
  - ms1c_filter resubmitted as 11529876 (the md5-gate fix had review GO from two lenses).
  - Every phase-1 follow-up is done: Gemma on the 5 s sets and the talks (11529234, 10-13 min per task) and on v3
    (11529236, about 6 min). Next: fetch, then `gemma_phase1.py`, `compare_phase1.py`, `build_table_phase1.py`.
  - Draw 2 is about half scored. Its SwapX hard inference (11529529_1) failed after 2.5 min on babel-p9-24, and its score job was
    cancelled with it. It is relaunched at the next call with p9-24 excluded.
  - Scan part_a: 58 of 157 shards complete.
- **12-17 08:40 PST check (11:40 EST).**
  - Natural translation COMPLETE: every selected row is translated. The driver submits nat2_decode next. Two shards timed
    out at 25 min; the driver's later passes covered them.
  - NoX-Pad follow-ups: YAAL, read, inputs and diag COMPLETED; the diag has 890 rows for each of the 10 systems.
    - Both Gemma judge jobs (11535429_0, 11535431_0) show FAILED in 1 s on babel-w9-26. Yet the check finds NoX-Pad's 7
      Gemma output files and 5 summary rows, so its READY is not trusted yet.
    - To check at 09:10: the attempts (`sacct -D`) and the output line counts.
  - wnoxc: 9 timing tasks (11535605_0-8) FAILED in 1 s, all on babel-w9-26. Reported to the forked session, which owns them;
    I do not resubmit them.
  - Scan part_a 129/157, waiting for room.
- **12-19 ~00:10 PST: night supervision widened.** Haoling sent YULIN_PROMPT.md to 雨林 at 00:03 PST (雨林 is starting
  A + B; the Sonnet pass on 雨林's Mac keeps running). The hourly check (cron 73ca6511, ~:51) now also reads
  `wilson_v7w/progress_check_v7w.sh` in the same ssh (雨林's v7w writer and run B), the Slack DM with 雨林 (read-only, for
  `v7r_sonnet_answers.tar.gz`), and the cross-sentence screen session's report. 雨林's runs are 雨林's to fix: the check
  only writes down what Haoling should ask.
- **12-18 ~23:50 PST: v7w + part_b 500-1381 move from Wilson to 雨林.** Haoling: "wilson的job 现在跑不了, 改给yulin 跑一下吧".
  Wilson (`wilsonz`) never started (no jobs, no files in either shared `out/`). New message for 雨林 (`yulinx`, in
  `leili_group` + `li_lab`, no jobs): `data_audit_20261216/wilson_v7w/YULIN_PROMPT.md` (Sonnet review GO; its fixes
  applied: full stop commands incl. `scancel`, 2-3 days). Recipes unchanged (both use `${USER}`); our part_b driver copies
  shards 500-1381 from the shared folder whatever account writes them. `WILSON_PROMPT.md` marked superseded;
  `progress_check_v7w.sh` now reads `yulinx` and run B's `drive_status_yulinx.txt`. Haoling sends it, and tells Wilson
  not to start. Same turn: the Sonnet screen of all cross-sentence rows (~9,500) went to its own session.
- **12-21 17:02 EST check (`night_1700.sh`, night_1600.sh cut down to the queue, failures and tail; Sonnet review GO):
  nothing left to watch; the hourly check is stopped.**
  - Our queue empty, no failure since 15:55, 0 GPUs; yulinx no jobs; 思琦's scan out/ still 0 files.
  - Every item of the hourly check is finished:
    - natural arm with word-align and Hibiki and their evals;
    - 雨林's v7w and part_b, and the tarball (steps 1-4);
    - the cross-sentence screen (verified 12-19);
    - the data-volume arms.
  - So, as its prompt says, cron a7afd856 was deleted at 17:03 EST. Waiting for Haoling: G2Cp v2 or stop (and part_b
    timing), v7r steps 5-6, wms1, the test pick.
- **12-21 15:58 EST check (`night_1600.sh`, Sonnet review GO): all four data-volume arms are in; the per-set noise unit is
  about 2 Gemma; rule 2 says more rows of this kind do not pay; exact count: 911 G2Cp rows are re-screen gap 1.**
  - Queue empty, no failure since 14:55. NoXCps2's v3 Gemma rerun 11586994 COMPLETED (4:36 on babel-s5-32).
  - Fetched: the 49 files of the four arms (`gap2_main_20261220/report_volume/fetch_1600/`, tar sha256 14e95021...) and G2Cp's
    manifest rows.tsv (`gap2_main_20261220/g2cp_rows_1600/`, sha256 06396a1b...).
  - NoXCps2 (seed 2 of NoXCp's rows):
    - Gemma: hard 176 74.54, headline 218 76.55, control 86.20, v3 mn 72.35, v3 far 73.01;
    - talks: 75.18 / 78.01 / 70.26.
  - Noise unit |NoXCps2 - NoXCp|: hard 176 1.95, control 2.00, v3 mn 1.53, v3 far 1.55, ACL 1.96, tst-COMMON 0.27,
    RealSI 1.76, cut B mn 2.15, cut B far 0.97. On hard 176 this is more than the whole spread of the Cp arms (0.59).
  - Rule 2, on the hard sets pooled (hard 176 + v3, 578 items; with cut B, 979):
    - G85Cp - G2Cp +1.31 / +1.10;
    - GallCp - G2Cp +0.02 / +0.26.

    GallCp does not beat G2Cp, so volume does not help by the rule. Rule 3: the main set stays Usil (or NoX-Pad).
  - G2Cp re-screen gap-1 rows, exact: NoXCp part 652 of 4,557, pool part 259 of 820. Together 911 = 13.9 % of 6,538 rows;
    609 of them are speech rows (32 % of G2Cp's 1,902 speech rows).
  - Details: `gap2_main_20261220/MORNING_REPORT_20261221.md`, S0 items 2-3.
- **12-21 15:01 EST check (`night_1505.sh`, Sonnet review GO): GallCp's full Gemma is in; NoXCps2's v3 Gemma is rerun;
  part_b2 is screened; Codex's finding on G2Cp's labels is verified.**
  - Queue empty at 15:01:40, no failure since 14:25.
  - NoXCps2's v3 Gemma 11586378_0 had stalled in vLLM start-up on babel-s5-24: its log ends at NCCL init at 14:01:43, and
    the job was killed at 14:21. Rerun 11586994 (array 0-0, limit 0:30, babel-s5-24 excluded; manifest line).
  - Fetch: 37 files of RndCp, G85Cp and GallCp (tar sha256 96b97622..., in `gap2_main_20261220/report_volume/fetch_1505/`).
    GallCp:
    - Gemma: hard 176 73.18 (sense 52 %), headline 218 75.72, control 85.47, v3 mn 72.83, v3 far 71.95;
    - talks: 77.57 / 78.26 / 70.45;
    - speech-only YAAL: 2.03 / 1.81 / 2.24 / 2.44 s.

    Every Cp arm lies within 72.6-73.2 on hard 176.
  - part_b2 Sonnet screen (14:32-14:48 EST, $9.01, 36 batches): 496 of 1,237 rows pass.
    - Hard under the gap-2 rule: 329 (near gap 2 72, middle 194, far 63).
    - part_b + part_b2: 1,975 hard rows (near gap 2 455, middle 1,206, far 314).
  - Codex (relayed by Haoling ~15:05 EST): `build_g2cp.sbatch` part A keeps a row by the Sonnet re-screen's "wait", but
    buckets it, and drops near gap 1, by the old cue. Verified on the local files:
    - 4,641 NoXCp rows reach the mix; 1,685 of them change bucket, and 672 have re-screen gap 1 (588-672 are in G2Cp).
    - The pool rows used the old gap too: 630 of the 1,942 timed pool rows have re-screen gap 1.
    - G2Cp and RndCp also differ in distance mix (by the re-screen, middle + far 69 % against 28 %), so the pair is not a
      clean test of selection.

    Details: `gap2_main_20261220/MORNING_REPORT_20261221.md`, S0.
  - The cut-B README has its 22-system bullet (section 8).
- **12-21 14:31 EST check (`night_1431.sh`): NoXCp joins cut B, giving the first v6 training-noise unit; NoXCps2's v3 Gemma
  timed out; part_b's final files are fetched and the part_b2 screen runs.**
  - Cut B with 22 systems (report job 11586712; local copy `test_cut_plan_20261220/RESULTS_cutB_22sys_20261221.md`). NoXCp:
    mn 75.26 / far 75.58 Gemma (YAAL 2.32 / 2.44 s).
    - Noise unit |NoXCps2 - NoXCp|: mn 2.15, far 0.97.
    - So the Cp arms' cut B mn gaps (G85Cp - G2Cp +0.68, GallCp +0.08, RndCp -1.09) are within about one unit. GallCp's far
      +2.61 is about 2.7 units, on 84 items.
  - Follow-ups: GallCp 5 of 5 done. NoXCps2's gemma_v3 11586378_0 TIMEOUT (20:03, babel-s5-24); rerun at 15:01 without
    that node. The four-arm fetch waits.
  - part_b final merge fetched: candidates.tsv 46,538 lines, sha256 d441ed092b07; list_settled.tsv 44,213 lines, sha256
    0021d30bd9a6.
    - `part_b_rest_rows.py` (Sonnet review GO): 7,907 rows the early screen has not seen (far 272, far (7) 71, middle 894,
      near 6,670).
    - Screen rows: 1,237, giving 1,795 items in 36 batches.
    - `run_screen.sh part_b2_screen 6` started ~14:35 EST, with the tools unchanged (md5 as part_b).
  - Haoling ~14:45 EST asked for one summary of all these runs for Codex: `gap2_main_20261220/MORNING_REPORT_20261221.md`,
    section "Full summary for Codex" (arms, results, noise unit, her question why hard rows do not help, pending).
- **12-21 14:00 EST check (`night_1400.sh`): every eval of the four data-volume arms is done; their last Gemma / YAAL
  follow-ups are submitted; NoXCp joins cut B as system 22; part_b's final candidates are counted.**
  - The queue was empty at 14:00:31. All the repairs finished:
    - GallCp hard rerun 11586085: 15:10 on babel-q9-20, scored;
    - GallCp RealSI rerun 11586088: 25:37, eval and verify done;
    - NoXCps2 tst-COMMON: 1:25:34 on babel-p9-24 (within the other arms' 1:22-2:17), eval done.
  - Follow-ups (Gemma on the 5 s sets and talks, Gemma on GigaSpeech v3, speech-only YAAL): GallCp 11586370-11586374, NoXCps2
    11586375-11586379. Once they finish, one fetch takes all four arms' files for the decision rules.
  - Cut B: NoXCp (export v0-20261218-180341-hf) is line 11 of the three lists (22 lines, equal). results_{mn,far}_cutB.py went
    21 -> 22 (md5 8225809f / 3ec5b467), and the 21-system tables are kept as RESULTS_{mn,far}_cutB_21sys.md.
    cutB_launch 11586368 and cutB_followups 11586369 were submitted.
  - part_b final merge (all 1,382 shards), candidate rows, early merge -> final:
    - far 1,249 -> 1,521 (+272);
    - far (7) 240 -> 311 (+71);
    - middle 4,511 -> 5,405 (+894);
    - near 32,630 -> 39,300 (+6,670).

    At the early screen's rates the 1,237 new far / far (7) / middle rows give about 340 hard rows: far ~58, middle ~204,
    near gap 2 ~79.
  - Haoling ~14:03 EST: "帮我把雨林的那个 part_b 拿过来，然后我们自己筛选吧". The 14:31 check fetches the final
    candidates.tsv and list_settled.tsv. Then `part_b_rest_rows.py` (new, Sonnet review) keeps the rows the early screen has
    not seen, and they get the same Sonnet screen under the name part_b2.
- **12-21 13:30 EST check (`night_1329.sh`): GallCp's hard and RealSI runs on babel-n9-32 both TIMEOUT and are relaunched;
  every 12:59 repair finished; cut B has its 21-system tables; part_b is done (merge and candidates).**
  - GallCp's RealSI 11585386_1 hit its 1:15 limit by itself (13:08) on babel-n9-32. The other arms' RealSI runs take at most
    20 min. Relaunches, with babel-n9-32, babel-x9-32 and babel-p9-24 excluded:
    - hard: infer 11586085 -> score 11586086;
    - RealSI: infer 11586088 -> eval 11586089 (held) -> verify 11586090. The old held eval and verify (11585387 / 11585388)
      were cancelled.
  - The 12:59 repairs: GallCp v3 mn shard 1 COMPLETED (29:45, its score is pending); GallCp and NoXCps2 control COMPLETED and
    scored (5:50 / 6:15).
  - NoXCps2: only tst-COMMON is left. Its inference 11585629_1 runs on babel-p9-24 (1:17 at 13:30). The 14:00 check cancels
    and relaunches it if it runs over twice the other arms' longest tst-COMMON inference.
  - Cut B, 21 systems: `test_cut_plan_20261220/RESULTS_cutB_21sys_20261221.md`, with a reading in
    `test_cut_plan_20261220/eval/README.md` section 8. Gemma, mn_cutB 317 / far_cutB 84:

    | system | mn_cutB | far_cutB | speech-only YAAL, s (mn / far) |
    |---|---|---|---|
    | Usil | 77.09 | 76.12 | 2.36 / 2.43 |
    | G2Cp | 73.86 | 74.13 | 2.34 / 2.46 |
    | RndCp | 72.77 | 73.93 | 2.09 / 2.17 |
    | G85Cp | 74.54 | 75.36 | 2.32 / 2.50 |
    | GallCp | 73.94 | 76.74 | 2.25 / 2.35 |
    | NoXCps2 | 73.11 | 74.61 | 2.23 / 2.39 |

    G85Cp is +0.7 / +1.2 over G2Cp at the same latency. Usil stays highest of the consensus-ST systems on mn.
  - NoXCp (seed 1) is not on cut B, so the noise unit (decision rule 1) and RndCp's comparison with its parent cannot be read
    there. The 14:00 check adds NoXCp as system 22 (Sonnet review). That is a run missing from the agreed comparison.
  - part_b: the merge finished and the driver wrote the candidates (DONE). Counts are read at 14:00. Timing still waits on
    decision rule 2.
- **12-21 12:59 EST check (`night_1259.sh`): G85Cp's first numbers; the four repairs from 12:29 submitted; GallCp's hard
  set also timed out on babel-n9-32; part_b's last shards are in and merging; cut B scored for all four arms.**
  - G85Cp (9,549 lines, 85 % hard), Gemma, single + same items. Files: `gap2_main_20261220/report_volume/`
    `quick_gemma_volume_print.txt` and `hard176_volume_print.txt`.

    | set | G85Cp | G2Cp | RndCp | NoXCp | NoX-Pad | Usil |
    |---|---|---|---|---|---|---|
    | hard 176 | 72.83 | 72.63 | 73.02 | 72.59 | 75.76 | 75.45 |
    | headline 218 | 75.63 | 74.81 | 74.61 | 75.77 | 77.44 | 77.41 |
    | control 100 | 85.57 | 85.97 | 86.01 | 88.20 | 88.89 | 87.91 |
    | GigaSpeech v3 mn, single + same 317 | 75.27 | 72.66 | 72.98 | 73.88 | 75.34 | 75.51 |
    | GigaSpeech v3 far, single + same 85 | 72.41 | 73.62 | 72.08 | 74.56 | 76.41 | 76.34 |
    | ACL / tst-COMMON / RealSI | 75.66 / 77.95 / 70.32 | 75.70 / 77.04 / 69.45 | 76.78 / 77.03 / 69.17 | 77.14 / 78.28 / 72.02 | 77.97 / 78.97 / 70.62 | 78.25 / 79.77 / 71.09 |
    | speech-only YAAL hard 222 / control / v3 mn / v3 far (ms) | 2096 / 1823 / 2251 / 2467 | 2070 / 1826 / 2280 / 2540 | 1908 / 1707 / 2006 / 2202 | 2018 / 1907 / 2270 / 2365 | 2121 / 1845 / 2371 / 2527 | 1977 / 1764 / 2297 / 2326 |

    G85Cp and G2Cp write at about the same latency: YAAL within 3-73 ms. G85Cp - G2Cp:
    - hard 176: +0.20; headline 218: +0.82;
    - GigaSpeech v3 mn: +2.61 (G85Cp is level with NoX-Pad and Usil there); v3 far: -1.21 (85 items);
    - control: -0.40; ACL / tst / RealSI: -0.04 / +0.91 / +0.87.

    Sense right on hard 176: 50 % (G2Cp 54 %). There is no noise unit yet (NoXCps2's evals are still running), so no
    verdict under decision rule 2.
  - Repairs submitted at 12:59:
    - GallCp v3 mn shard 1: infer 11585961 -> score 11585962;
    - GallCp control: 11585964 -> 11585965;
    - NoXCps2 control: 11585967 -> 11585968.

    The old markers are kept as `launched_<arm>_ctrl_final.txt.infer_<id>_<state>_<node>`. babel-n9-32, babel-x9-32 and
    babel-p9-24 are excluded. GallCp's held ACL eval had already run by then (11585381 COMPLETED).
  - New failure: GallCp hard inference 11585389_1 TIMEOUT (1:00:14) on babel-n9-32. GallCp's RealSI 11585386_1 is still
    running there (since 11:53).
  - Pattern in the failures: our failed or stuck vLLM jobs started in the same second as other 2-GPU jobs of ours on the
    same node.
    - babel-n9-32: all three GallCp jobs there started in the same second. Its control job needed 23 min to start vLLM;
      a normal control run takes 5-7 min in total.
    - babel-p9-24: both failed jobs started in the same second as another 2-GPU job of ours. Single jobs there finished.
    - babel-x9-32 was a single job of ours, so the pattern does not cover every case.

    The hard set and, if it is still stuck, RealSI are rerun at 13:30.
  - Cut B: GallCp and NoXCps2 inference and scoring all COMPLETED. Gemma is done for RndCp and G85Cp and running for
    GallCp and NoXCps2 (11585959). The 21-system report follows by itself.
  - part_b: all 1,382 shards are complete (the last 11 were copied from the other account). The driver submitted merge job
    11585867. yulinx: no jobs.
- **12-21 12:29 EST check (`night_1227.sh`): NoXCps2 was not trained again (correction); all four arms are trained and
  every eval is launched; cut B now has 21 systems; G85Cp's Gemma and YAAL started; four repairs set for 12:59.**
  - Correction to the 11:58 entry: NoXCps2's export had finished before the 11:52 preemption (`EXPORT_DONE` in
    `v1-20261222-001236-hf`). The requeue found it and exited in 3 s at 12:12. Eval waiter 11583529 then launched every
    eval at 12:12.
  - G85Cp: the far shard-0 rerun 11585497_0 COMPLETED (7:52, babel-n9-28), and so did score 11585498. Every eval is now
    scored. Follow-ups submitted at 12:29:
    - Gemma inputs for the 5 s sets + talks: 11585749 -> gemma_pad5s 11585750;
    - GigaSpeech v3 Gemma inputs: 11585751 -> gemma_v3 11585752;
    - speech-only YAAL: 11585753.
  - Cut B, 19 -> 21 systems:
    - GallCp and NoXCps2 were put after G85Cp in the three lists.
    - `results_{mn,far}_cutB.py` 17 -> 21 systems (asserts only). The 17-system tables are kept as
      `RESULTS_{mn,far}_cutB_17sys.md`.
    - Submitted: cutB_launch 11585755 and cutB_followups 11585756.
  - The GallCp mn shard repair stopped on its own guard, and nothing was submitted. mn's score line (submit_eval.sh line 56)
    has no command-line `--exclude`, unlike far's (md5 b65ed84e, not b5830356). For 12:59 the guard and the new score job
    follow mn's line.
  - New failures:
    - GallCp control-100 inference 11585391_1: TIMEOUT (30:08, babel-n9-32). This node also failed jobs on 12-17..20 and is
      in cut B's exclude list.
    - NoXCps2 control-100 inference 11585637_1: FAILED (2:44, babel-x9-32).
    - GallCp's ACL eval job: held by Slurm ("user env retrieval failed requeued held") after it started.

    The 12:59 check repairs all three: launch_final_960.sh ctrl again (marker renamed), plus `scontrol release`.
  - babel-p9-24, our jobs there today: 3 COMPLETED, 2 FAILED at vLLM start (G85Cp far shard 0, GallCp mn shard 1), 1
    running. In both failures another of our 2-GPU jobs ran on the node too. The 12:59 check prints start times to see
    whether they started together.
  - part_b: 1,371 of 1,382 shards are done; 11 wait on the other account. yulinx: 11 tpb_detect running. Our GPUs: 16.
    Fairshare 0.031.
- **12-21 11:58 EST check (`night_1156.sh`): RndCp's first numbers; GallCp trained and its evals launched; NoXCps2 preempted
  again during its export; G85Cp's far shard rerun; a second failed shard on babel-p9-24.**
  - RndCp (6,538 random NoXCp rows), Gemma, headline = single + same items (`gap2_main_20261220/report_volume/`
    `quick_gemma_volume_print.txt`, `hard176_volume_print.txt`):

    | set | RndCp | G2Cp | NoXCp | NoX-Pad | Usil |
    |---|---|---|---|---|---|
    | hard 176 | 73.02 | 72.63 | 72.59 | 75.76 | 75.45 |
    | headline 218 | 74.61 | 74.81 | 75.77 | 77.44 | 77.41 |
    | control 100 | 86.01 | 85.97 | 88.20 | 88.89 | 87.91 |
    | GigaSpeech v3 mn, single + same 317 | 72.98 | 72.66 | 73.88 | 75.34 | 75.51 |
    | GigaSpeech v3 far, single + same 85 | 72.08 | 73.62 | 74.56 | 76.41 | 76.34 |
    | ACL / tst-COMMON / RealSI | 76.78 / 77.03 / 69.17 | 75.70 / 77.04 / 69.45 | 77.14 / 78.28 / 72.02 | 77.97 / 78.97 / 70.62 | 78.25 / 79.77 / 71.09 |
    | speech-only YAAL hard 222 / control (ms) | 1908 / 1707 | 2070 / 1826 | 2018 / 1907 | 2121 / 1845 | 1977 / 1764 |

    RndCp equals G2Cp and NoXCp on hard 176. It is below NoXCp on control (-2.2), the talks (-0.4 / -1.3 / -2.9) and
    GigaSpeech v3, at lower latency (-110 ms hard 222, -200 ms control): one operating point each, latency not matched. No
    noise unit yet (NoXCps2).
  - GallCp 11583526: preempted 11:46 after its export was complete; the requeue found `EXPORT_DONE` and exited (11:52). Export
    `v1-20261222-001032-hf`. Its eval waiter 11583527 launched every eval at 11:52.
  - NoXCps2 11583528: preempted at 11:52 during the export (training was finished), so no `EXPORT_DONE`; the requeue trains
    again from the start. Pending (priority 2,691).
    **Wrong (12:29 entry): the export had finished; NoXCps2 did not train again.**
  - G85Cp far shard 0 rerun: infer 11585497 (array 0, without babel-p9-24) -> score 11585498.
  - New failure: GallCp GigaSpeech v3 mn shard 1 11585393_1 on babel-p9-24, 3 min (same node as G85Cp's far shard). Repair
    at 12:29.
  - Cut B: RndCp and G85Cp inference and scoring all COMPLETED (11585051-58).
  - part_b: 1,354 of 1,382 shards done; 28 wait on the other account.
- **12-21 11:28 EST login (`night_1127.sh`): GallCp and NoXCps2 are training again; RndCp's Gemma and YAAL are done; cut-B
  evals of RndCp and G85Cp launched; the shard repair stopped once more.**
  - GallCp 11583526 restarted 11:10 (babel-z9-24), NoXCps2 11583528 at 11:12 (babel-l9-32).
  - RndCp follow-ups all COMPLETED: Gemma 5 s sets + talks 11585045 (12 min), GigaSpeech v3 11585047 (5 min), YAAL 11585048.
  - Cut B: `cutB_launch` 11585049 launched RndCp (mn infer 11585051 -> score 11585052, far 11585053 -> 11585054) and G85Cp
    (mn 11585055 -> 11585056, far 11585057 -> 11585058); LAUNCH_DONE.
  - Shard repair: line 54 of the far `submit_eval.sh` has `--time=00:45:00`, which the reconstructed line lacked, so the md5
    check stopped it. Now copied exactly; runs at 11:58.
  - Prepared: `report_volume/fetch_volume_quick.sh`, `quick_gemma_volume.py`, `hard176_volume.py` (copies of report_g2cp's for
    the four arms; tested on G2Cp's files renamed; in review).
  - part_b: 1,339 of 1,382 shards done.
- **12-21 10:57 EST check (`night_1056.sh`): RndCp's evals are done and its Gemma is running; RndCp and G85Cp are in cut B;
  the shard repair stopped on a wrong check and runs at 11:28.**
  - RndCp: every eval done (35 RndCp / G85Cp eval jobs COMPLETED since 09:00; the one failure is G85Cp's far shard).
    `report_volume/submit_followups_volume.sh` submitted Gemma inputs 11585044 -> Gemma 11585045 (5 s sets + talks),
    GigaSpeech v3 inputs 11585046 -> Gemma 11585047, and speech-only YAAL 11585048 (`report_volume/yaal_speech_rndcp.tsv`).
  - G85Cp: only tst-COMMON still running (eval held, verify pending). Its follow-ups wait.
  - Cut B: RndCp and G85Cp are systems 18 and 19 (after G2Cp, in `systems_cutB.tsv` and both parts' `systems.tsv`; Sonnet
    review GO). Launch waiter `cutB_launch` 11585049 submitted. The results asserts stay at 17 and no followups waiter runs until
    GallCp and NoXCps2 are added (21 systems); back up `RESULTS_{mn,far}_cutB.md` on BABEL before that report.
  - Shard repair: the failed shard's root cause is `NCCL error: unhandled system error` at vLLM start, 3 times, on
    babel-p9-24. The block stopped before submitting: sacct lists the score job before the array tasks, so its state string
    did not match. Fixed (sorted); runs at the 11:28 login.
  - GallCp 11583526 / NoXCps2 11583528: preempted 10:08:56 after 13 min, pending (priority 2,693).
  - part_b: 1,331 of 1,382 shards done (51 wait on the other account). No failure since 10:25.
- **12-21 10:27 EST login (`night_1027.sh`): the failed shard is a vLLM start failure; GallCp and NoXCps2 were preempted and
  requeued; the follow-up files are on BABEL.**
  - 11584671_0 (G85Cp, GigaSpeech v3 far, shard 0): the vLLM engine failed to start in all 3 of the script's retries on
    babel-p9-24. Other jobs ran fine on that node. Repair: shard 0 again without babel-p9-24, plus a new score job (the old
    one, 11584672, was cancelled with it). It runs at the 10:56 check, after review.
  - GallCp 11583526 and NoXCps2 11583528 were preempted at ~10:09 (iteration 190 of 413 / 479) and are pending again. They
    start over. The eval waiters take the newest `v*-hf` export, so the partial attempt does not matter.
  - RndCp and G85Cp: only tst-COMMON is still running (with its held eval and verify jobs). No other failure since 09:55.
  - `report_volume/` copied to BABEL (md5 checked). RndCp's Gemma starts when its tst-COMMON eval is done.
  - part_b: 1,309 of 1,382 shards done.
- **12-21 09:56 EST check (`night_0956.sh`): RndCp and G85Cp trained and in their evals; GallCp and NoXCps2 training; one
  eval shard failed.**
  - RndCp 11583398 COMPLETED in 26 min (babel-z9-24, export v0-20261221-214837-hf). Waiter 11583399 launched every eval at
    09:14. At 09:57 only tst-COMMON (27 talks) was still running.
  - G85Cp 11583523 COMPLETED in 34 min (09:15-09:48). Waiter 11583524 launched every eval at 09:48.
  - GallCp 11583526 and NoXCps2 11583528 started 09:55 on babel-z9-24.
  - FAILED: G85Cp's GigaSpeech far inference shard 0 (11584671_0) after 3 min on babel-p9-24. Its score job waits on it.
    Repair at the next login (log, then a resubmit).
  - 21 of our GPUs running. part_b: 1,302 of 1,382 shards complete, 80 wait on the other account.
  - Prepared: `gap2_main_20261220/report_volume/` (Gemma + speech-only YAAL per arm, copies of report_g2cp's; in review).
- **12-21 08:56 EST check (`night_0856.sh`): RndCp's training is running; no failures.**
  - RndCp 11583398 started 08:48 EST on babel-z9-24: iteration 90 of 253 at 3.53 s/it, so about 10 min of steps were left.
    Its eval waiter 11583399 starts the evals when it ends.
  - G85Cp 11583523, GallCp 11583526 and NoXCps2 11583528 still pend on priority (about 1,703).
  - part_b: 1,274 of 1,382 shards complete, 108 wait on the other account (0 of its tasks running, 1 pending; its driver
    is queued). 思琦's scan: 0 files.
  - Morning report for Haoling: `gap2_main_20261220/MORNING_REPORT_20261221.md`.
- **12-21 08:13 EST: part_b's Sonnet screen is done: 1,646 real-speech rows are hard under the gap-2 rule.**
  - 6,000 rows screened (every far, far (7) and middle row of the early merge): 2,431 pass (41 %). All 178 batches were
    answered and checked; $45.62 at list price, claude-sonnet-5-5 only, on the Claude plan.
  - By the screen's own gap (1,000 ms chunks): 0: 271, 1: 504, 2: 383, 3-4: 1,012, 5-7: 251, 8+: 10. Hard under the gap-2
    rule (gap 2-7): 1,646 rows from 1,620 sentences and 827 recordings: near gap 2 383, middle 1,012, far 251.
  - First drop reasons: decided at the word 1,813; one Chinese word 922; the sentence uses the other meaning 649.
  - Table and next steps: `trunc_sentence_check_20261215/test_topup_20261216/README.md`, "part_b Sonnet screen on the early
    merge". Next, not started: the test pick (far is scarce, so most far rows likely go to the test); then the leftovers go
    to training after timing (about 35 GPU-h for about 1,300 rows).
- **12-21 07:56 EST check (`night_0756.sh`): no failures; the four trainings still wait for GPUs.**
  - RndCp 11583398 (submitted 04:49), G85Cp 11583523, GallCp 11583526 and NoXCps2 11583528 pend on priority (about 1,700;
    fairshare factor 156; 0 of our GPUs running). Time limits are left at 2:30: a 12k-row training took about 1 h 15 min with
    the export (11-30, 12-12), so a shorter limit would risk a timeout.
  - part_b screen: 138 of 178 batches answered at 07:57 EST (154 calls, 11 second or third tries).
  - part_b: 1,238 of 1,382 shards complete, 144 wait on the other account (12 of its detection tasks running). 思琦's scan: 0
    files.
- **12-21 06:56 EST check (`night_0656.sh`): no failures; part_b's Sonnet screen started on the Mac.**
  - The check fetched the early merge's candidates.tsv (38,630 rows, sha256 b8fb60d3) and list_settled.tsv (36,672
    sentences, sha256 be2cf6ab). `decode_fetch.py` (new; Sonnet review GO) wrote them into
    `test_topup_20261216/part_b_screen/input/` after checking BABEL's line count, byte count and sha256. Their headers equal
    part_a's.
  - Screen with part_a's tools unchanged: every far (1,249), far (7) (240) and middle (4,511) row, no near. That is 6,000 rows,
    8,859 items in 178 batches. `run_screen.sh part_b_screen 6` (claude-sonnet-5-5, effort high, Claude login) started
    06:58 EST.
  - The four trainings still pend on priority (0 of our GPUs running). part_b: 1,200 of 1,382 shards complete, 182 wait
    on the other account (8 of its detection tasks running). 思琦's scan: 0 files.
- **12-21 05:57 EST check (`night_0556.sh`): both data-volume builds and the part_b early merge are done; no failures.**
  - v6f5sG85Cp (build 11583522): 9,549 lines, md5 7bd2f9c3. Hard 8,117 (85.0 %) = G2Cp's 6,538 + 1,579 left-out near.
    Easy 1,432 = every passing speech line (1,218) + 214 synthesized. Speech 32.7 %; near 26.3 %, middle 43.8 %, far 29.9 %.
  - v6f5sGallCp (build 11583525): 10,494 lines, md5 f7fc3f4d. Hard 77.3 %, easy 2,377 (all that pass: speech 1,218,
    synthesized 1,159). Speech 29.7 %; near 24.0 %, middle 45.2 %, far 30.8 %. The Mac estimate was about 10,650: the
    listed-word test took about 160 of the 2,540.
  - Shared text with the 890 test items + arm H's signature: 12 NoXCp rows, all 8-word pieces (no shared sentence). 8 are
    G2Cp's own lines, so they are in G2Cp, G85Cp and GallCp. 2 easy lines were not taken. No left-out near line had shared
    text.
  - Trainings RndCp 11583398, G85Cp 11583523, GallCp 11583526, NoXCps2 11583528 pend on priority (about 1,694; fairshare
    factor 156; 0 of our GPUs running).
  - part_b early merge 11583446: EARLY_MERGE_OK 05:30 EST, on 1,146 of 1,382 shards (36,672 sentences, 32,257 with a listed
    word). Candidates: far 1,249, far (7) 240, middle 4,511, near 32,630
    (`/data/user_data/haolingp/data_synthesis/outputs/test_topup_20261216/part_b_early_20261221/candidates.tsv`). Next: the
    Sonnet screen on every far, far (7) and middle row with part_a's tools unchanged (`test_topup_20261216/README.md`).
  - part_b: 1,176 of 1,382 shards complete; 206 wait on the other account (11 of its detection tasks running). 思琦's scan: 0
    files.
- **12-21 05:16 EST check (`night_0540.sh`, review GO): the three data-volume arms are submitted; nothing failed.**
  - v6f5sG85Cp: build 11583522 -> train 11583523 -> evals 11583524. v6f5sGallCp: build 11583525 -> train 11583526 -> evals
    11583527. v6f5sNoXCps2: train 11583528 -> evals 11583529. On BABEL, each train script differed from NoXCp's only in the
    expected lines.
  - The first review was NO-GO. The test-overlap assert in `build_gfill.py` would have stopped both builds: 12 NoXCp lines
    (S release, synthesized) share a template opener with arm H's signature, e.g. "what surprised me was how we managed to".
    These lines are in NoXCp and in the arms built from it. Fixed: a new line with shared text is not taken, and G2Cp's own
    lines are counted (the build prints the count). Re-check GO.
  - Queue: RndCp's training 11583398 and the new trainings pend on priority (0 of our GPUs running, fairshare 0.031). The
    part_b early merge 11583446 is running: 1,146 of 1,382 shards complete (36,672 of 44,212 sentences). part_b is at 1,154
    complete, 228 waiting on the other account (9 of its detection tasks running). 思琦's scan: 0 files.
- **12-21 ~02:00 PST (04:58-05:15 EST): part_b early merge submitted; plan to raise the training-data volume.**
  - 04:58 ssh (`night_0520.sh`): no failures since 04:45. RndCp's build COMPLETED (6,538 of NoXCp's lines: 1,931 speech /
    4,607 synthesized, every audio file present, manifest md5 a973bb50); its training 11583398 pends on priority.
  - part_b early merge: review NO-GO, then fixed (3 h limit, create-only `mkdir`, a shard's lines counted before they are
    parsed, complete lines only) and GO; job 11583446 (lilab) submitted 04:58.
  - Haoling, before sleeping: 6-7k rows is too few; mine, generate, or allow ~85 % hard? Propose, verify with 2 agents, and
    run the best way if it is good. Plan: `gap2_main_20261220/DATA_VOLUME_PLAN_20261221.md`.
    - Verifier 1 (numbers): G2Cp's 2 : 1 rule dropped all 1,579 hard synthesized near rows (not ~1,700); an 85 % arm from
      existing lines is ~9,550 rows; asked for the listed-word test on the fill and a test-overlap check on every NoXCp line.
    - Verifier 2 (strategy): the core claim already stands on Usil / NoX-Pad with their baselines; add an arm near 12k and a
      second NoXCp training (v6 training noise was never measured); easy rows in middle / far only ("near 全部都是 hard").
    - Chosen, all from existing lines (no new timing): v6f5sG85Cp (~9,550, 85 % hard), v6f5sGallCp (~10,650, ~76 % hard,
      every easy line of the rule), v6f5sNoXCps2 (NoXCp, `--seed 2 --data_seed 2`). Mining and generation are too slow for
      tonight; the part_b early merge is the insurance. Decision rules written before any result (plan, last section).
    - Scripts (`build_gfill.py`, 3 arm files, 3 train scripts, `launch_arm_evals.sh`) in Sonnet review.
- **12-21 ~01:50 PST (04:49 EST): random control RndCp started; part_b's finished shards to be merged early.**
  - Haoling asked whether G2Cp's loss is just its size (6,538 rows) and whether its outputs are cut off. Answer:
    - partly size: G2Cp ties NoXCp on hard 176 but is 1-2.6 below it elsewhere;
    - the 3 points below Usil / NoX-Pad come mostly from NoXCp's recipe (NoXCp itself is 3.2 below NoX-Pad on hard 176
      at about the same size);
    - no cut-off problem: no empty output on any set, at most one output shorter than 70 % of its reference per original
      set, cut B 4 of 317 / 1 of 84 (Usil-xl 4 / 2), no repetition loop on the talks.
  - "那就做一下A": v6f5sRndCp = 6,538 of NoXCp's 12,389 lines drawn uniformly (seed 20261221). It has G2Cp's size and
    NoXCp's recipe, but no selection; the draw keeps NoXCp's make-up (speech 29.5 %; near / middle / far 39.9 / 34.0 /
    26.1 %).
    - Sonnet review GO.
    - Build 11583397 -> train 11583398 -> eval waiter 11583399, submitted 04:49 EST.
    - Cut B (18th system) and the Gemma / YAAL follow-ups by hand, as for G2Cp.
    - `gap2_main_20261220/README.md`, "Random control RndCp".
  - "partB还没做完吗？ 能不能先把做好的行给process了？": part_b is 1,146 of 1,382 shards at 04:49 (236 wait on the other
    account, 5 tasks running there). The package's merge has a per-shard mode, so
    `trunc_sentence_check_20261215/test_topup_20261216/part_b_early_merge.sbatch` merges the complete shards into a new
    folder (`part_b_early_20261221`), then runs candidates.py. The final merge is untouched. In review.
  - 04:49 check: no failures since 03:56; our queue = the part_b driver + RndCp's 3 jobs; fairshare 0.031297; 思琦's scan 0
    files.
- **12-21 ~01:25 PST (04:25 EST): G2Cp's baselines wait for the second version.** Haoling read the summary of 12-20 13:00 PST
  onward and answered "等第二版": no word-align / Hibiki on the first version (6,538 rows), although the disk cleanup
  (`disk_cleanup_20261220/README.md`, 98 % -> 58 %) unblocked them; both train on the second version, with part_b's rows.
  Still open: which pair of "our two newly added baselines" runs on cut B (NoX-Pad's 12-18 or NatCp's 12-20).
- **12-21 03:56 EST check (`night_0356.sh`, review GO): nothing failed; cut B is split by the new near rule.** Our queue holds
  only the part_b driver (pending); 0 of our GPUs run. part_b: 1,120 of 1,382 shards done (262 wait on 雨林's account, 6 copied
  this run); yulinx: 7 tpb_detect running, tpb_drive pending. Fairshare 0.031; 思琦's scan: 0 files. The 34 cut-B Gemma outputs
  came back as one tar; `test_cut_plan_20261220/eval/cutB_near_rule.py` (review GO, and GO again after its fixes) matches
  RESULTS in all 68 checked cells. New near (gap 2, cue after 2.88 s; 49 items), sense right / Gemma: Usil 65 % / 77.0, Usil
  word-align 57 % / 73.7 (0.7 s faster), Usil Hibiki 69 % / 78.6 (1.5 s slower), Usil-long 71 % / 78.6, G2Cp 55 % / 71.9.
  Table: `test_cut_plan_20261220/eval/README.md` section 8; its YAAL is the old near's (the 49 are not computed apart yet).
- **12-21 03:27 EST fetch (`fetch_0327.sh`, review GO): G2Cp (first version, 6,538 rows) is no better than NoXCp on the hard
  items and lowest on the talks.** Gemma on clean-222 hard 176: G2Cp 72.63 (sense 54 %), NoXCp 72.59, NoX-Pad 75.76, Usil 75.45,
  NatCp 67.61; GigaSpeech v3 new near (49): 72.4 against NoXCp 73.8, NoX-Pad 78.7, Usil 75.3; talks ACL / tst-COMMON / RealSI:
  75.70 / 77.04 / 69.45, the lowest of the five (Usil 78.25 / 79.77 / 71.09); cut B 73.86 / 74.13 against Usil 77.09 / 76.12; speech-
  only YAAL about equal (clean 222: 2.07 s, NoXCp 2.02, Usil 1.98). G2Cp has half of NoXCp's rows, so selection and size are
  confounded. Tables: `gap2_main_20261220/README.md`, "G2Cp results, first version". The v3 Gemma job's 2 s was a third attempt:
  the second wrote both outputs (402 / 166 lines) at 02:18, ten seconds before its preemption.
- **12-21 02:56 EST check (`night_0256.sh`): cut B done for all 17 systems; G2Cp's Gemma and YAAL done, its fetch waits on a guard fix.**
  No failures since 01:56. Cut B (test_cut_plan_20261220): the followups waiter judged G2Cp (Gemma 11582335) and wrote the report
  (11582434, 02:07): `test_cut_plan_20261220/eval/RESULTS_mn_cutB.md` / `RESULTS_far_cutB.md` (copied to the Mac; 11,470 / 4,538
  bytes, equal to BABEL's); 34 Gemma outputs, each as long as its input. Gemma mean (0-100), mn all 317 / far 84 items, then
  speech-only YAAL (s, mn / far): Usil 77.09 / 76.12 (2.36 / 2.43); Usil-long 76.36 / 76.56 (2.41 / 2.66); Usil-xl 76.89 / 76.20
  (2.39 / 2.69); **G2Cp 73.86 / 74.13 (2.34 / 2.46)**; H 73.95 / 75.04 (2.40 / 2.46); C 72.67 / 72.25 (2.41 / 2.49); S 68.24 /
  69.33 (2.43 / 2.55); baselines: Usil Hibiki 78.79 / 78.08 (3.83 / 3.77), C Hibiki 77.52 / 76.21 (3.97 / 3.96), Usil word-align
  71.12 / 71.37 (1.62 / 1.68), C word-align 66.73 / 66.42 (1.62 / 1.67), lag-0 Hibiki and the two punctuation baselines lower.
  The report's near group is the old one (gap 1 + 2, 181 items); the rule-3 near (gap 2, cue after 2.88 s) is not split out for
  cut B yet (cut B keeps the clip's first sentence, so the cue times and the rule carry over by id). Hibiki has no YAAL on 44 / 35
  of 317 mn items (C / Usil). G2Cp follow-ups: all 5 COMPLETED (gemma_pad5s 14 min 37 s; gemma_v3's last attempt 2 s: a requeue
  after its outputs were written, to be confirmed). The fetch did not run: its guard took G2Cp's 3 empty repetition_failed lists
  for missing files (an empty list means no talk looped; NatCp's are empty too); fixed in `fetch_0327.sh`. part_b: 1,101 of
  1,382 (our shards done; 281 wait on 雨林's account). GPUs running: ours 0, yulinx 7 (tpb_detect).
- **12-21 01:56 EST check (`night_0156.sh`): every G2Cp eval scored; its Gemma follow-ups submitted; cut B 16 of 17 judged.**
  No failures since 00:56. G2Cp: tst inference done (2 h 12 min) and scored, so all 7 eval jobs are COMPLETED; its cut-B
  inference and scoring are done in both parts. The hourly step (fixed sacct check, review GO) submitted its follow-ups at
  01:56: Gemma inputs 11582329 -> gemma_pad5s 11582330 (5 s sets + talks), v3 inputs 11582331 -> gemma_v3 11582332, speech-only
  YAAL 11582333 (all 5 submitted). Cut B: XCOMET and sense scored for 17 of 17 systems in both parts; Gemma outputs for 16
  (32 files, every one with as many lines as its input, including the two judged by tasks that were preempted right after
  writing); G2Cp's cut-B Gemma comes next from the waiter, then the report. Found: `sacct -s CD -S <t>` without `-E` returns
  nothing on BABEL (0 rows against 91 with `-E now`). part_b: 1,078 of 1,382 (our shards done, 304 on 雨林's account).
  GPUs running: ours 0 before the submit, yulinx 8 (10 tpb_detect).
- **12-21 00:56 EST check (`night_0056.sh`): G2Cp evals all scored except tst; cut B 12 of 17 systems Gemma-judged.** No
  failures (only the planned cancel of the old cut-B waiter). G2Cp: ACL, RealSI, hard, ctrl and GigaSpeech v3 mn + far scored;
  tst inference still running (1 h 33 min, 27 talks); its cut-B inference waits on Priority. Its Gemma / speech-only YAAL
  follow-ups (`gap2_main_20261220/report_g2cp/`) were copied to BABEL (md5 match); the hourly step that submits them read
  `sacct -s CD` as empty, so it waited although 6 of 7 evals were done (safe side; tst is not done anyway): fixed for 01:56
  (State column instead of `-s`; in review). Cut B: 17 of 17 launched in both parts, XCOMET 14 (mn) / 15 (far); Gemma
  outputs for 12 systems: v6f5sH by its rerun at 23:40 (that task was preempted 51 s after writing; the requeued task
  found nothing to judge), v6f5sC_hibikilag0 likewise after three preemptions, v6f5sUsil_wordalign; v6f5sUsil_hibiki
  queued. part_b: our shards done (1,062 of 1,382 complete; 320 wait on 雨林's account). GPUs running: ours 2 (the rest
  pend on Priority, fairshare 0.031), yulinx 4.
- **12-20 23:56 EST check (`night_2356.sh`): G2Cp launched on cut B; its first talk evals scored.** No failures since 23:27.
  G2Cp: ACL inference done (26:54) and scored, RealSI done (18:57) and scored, tst inference running (33 min), hard running,
  ctrl pending, GigaSpeech v3 mn / far shard 0 done, shard 1 running. Cut B: eval_cap 30 -> 33 (room for the main system's
  5 jobs); G2Cp launched by hand (mn 11581497 -> 11581498, far 11581499 -> 11581500); followups waiter restarted on 17 systems
  (11579647 -> 11581501); launch waiter LAUNCH_DONE at 23:23; 11 of 17 systems scored per part, the Usil baselines wait on
  Priority; Gemma: v6f5sC_eastpunct judged, v6f5sC_hibikilag0 (11581075, requeued), v6f5sC_simulmustcpunct (11581343) and the
  v6f5sH rerun (11581263) pending. G2Cp's own Gemma / YAAL follow-ups (`gap2_main_20261220/report_g2cp/`, copies of NatCp's)
  written, in review; they run once its evals are scored. part_b 1,038 of 1,382 (cap 24; driver: no room, account 60 jobs;
  雨林's account 333 waiting, 3 tasks running). GPUs running: ours 9, yulinx 3; fairshare 0.031. 思琦's scan: 0 files.
- **12-20 23:27 EST extra ssh (`night_2327.sh`): G2Cp trained and all its evals launched; G2Cp is cut B's 17th system;
  natural Hibiki in the quick table.** No failures since 22:56. Training 11580176 COMPLETED 23:17:36 (28:54 with the export;
  export v0-20261221-114910-hf, 15 safetensors like Usilxl's); waiter 11580177 launched acl, tst, realsi, hard, ctrl and
  GigaSpeech v3 mn + far at 23:17:41 (ACL / tst / RealSI inference running). Cut B (`test_cut_plan_20261220/eval/README.md`
  section 7; Sonnet review GO after two NO-GO rounds): lists and results scripts now 17 systems; the launch by hand waited
  (own 28 + 5 > cap 30) and the followups restart waited (v6f5sC_eastpunct scored, not built): both retry at the next check.
  v6f5sH Gemma rerun 11581263 (0:40; the 0:20 task died in vLLM start on babel-o5-20). part_b: cap 24, 13 shards submitted.
  Found and fixed: the hourly script's `srun` read the rest of the script from the ssh's stdin, so its last section never ran
  at 21:56 / 22:56 (`< /dev/null` now). Natural arm, Gemma single + same, NatCp vs its Hibiki baseline (speech-only YAAL):
  hard222 70.60 vs 77.49 (1.79 vs 3.67 s), control 84.70 vs 88.34 (1.71 vs 3.90 s), gsv3mn 72.25 vs 77.37 (1.88 vs 3.49 s),
  gsv3far 73.82 vs 76.47 (2.00 vs 3.54 s); talks equal (ACL 78.54 vs 79.07, tst 80.34 vs 80.25, RealSI 71.16 vs 71.03). Hibiki
  waits 1.5-2.2 s longer: not comparable at one point each (`natural_arm_20261217/README.md`).
- **12-20 22:56 EST check (`night_2256.sh`): G2Cp training running; caps raised; NatCp Hibiki fully judged; one cut-B Gemma
  TIMEOUT.** Training 11580176 started 22:48:42 EST on babel-z5-16: 256 iterations (6,538 rows packed, global batch 4),
  3.77 s/it, 47 GiB per GPU, ~16 min; eval waiter 11580177 afterok. With the training running and the wpool timing done:
  part_b queue_cap 8 -> 24 and cut-B eval_cap 10 -> 30 (Haoling 12-20 ~14:40 PST "partb 等等cap 变成24，就是让他用满gpu").
  NatCp Hibiki follow-ups all COMPLETED (Gemma pad5s 11580442 17:48, Gemma v3 11580444 4:26, YAAL 11580445): Gemma outputs
  for acl, tst, realsi, hard222, control, gsv3mn, gsv3far. Cut B: mn 10 / far 9 systems launched, 8 scored in each; Gemma
  judged C, C word-align, S (and more); FAILED: cutB_gemma 11580378_0 (v6f5sH) TIMEOUT at its 0:20 limit on babel-o5-20
  (other tasks ~4 min; judge.py writes only at the end, so no partial output; the followups waiter does not resubmit a
  built system): rerun by hand at the next ssh. part_b 1,016 of 1,382 (20 to submit on ours; 雨林's 345 waiting, 9 tasks
  running). No other failure.
- **12-20 21:56 EST check (`night_2156.sh`): why the pool gave 820 rows; NatCp Hibiki follow-ups in; eval cap 10.** No
  failures since 21:26. Build log (`logs/g2cp_build_11579915.out`), wpool 1,942 rows -> 820 passing; first failing step:
  empty detection list 63, S's filters (ST silence of 6+ chunks 83, filter D 25, timing rule "late" 437, "late,reference"
  44, ...). Steps 1-2 kept near 569 of 1,182, middle 183 of 459, far 115 of 301; then 540 / 176 / 104 pass. The same
  filters keep 323 of wv7r's 1,136 and 838 of wv7w's 2,692 rows (v7 near rows are left out by design, README.md: "The 834
  v7 near gap-2 hard rows are not added"). The planned ~9,200 counted every pool row before these filters. Finish profile of the 1,981 new rows: mean
  last-chunk share .289 timed -> .287 finished (v6 C .324, v6 frozen .457): no text held to the end; 78 rows (3.9 %)
  changed by the finish. Mix: synthesized wanted 3,804 = 2 x 1,902 speech, but NoXCp's synthesized middle + far (3,475)
  and v7 (1,161) already exceed it, so 0 synthesized near rows were drawn (the builder never cuts middle / far).
  Training 11580176 still pending (Priority: waits for 2 GPUs of RTX_PRO_6000 / H100 / H200); eval waiter 11580177
  afterok. Cut-B eval_cap 6 -> 10 (part_b stays 8 until the training runs; then part_b 24, eval 30). NatCp Hibiki
  follow-ups (`report_natcpB/submit_followups_natcpB.sh v6f5sNatCp_hibiki`): Gemma inputs 11580441 -> gemma_pad5s
  11580442, v3 inputs 11580443 -> gemma_v3 11580444, speech-only YAAL 11580445. Cut B: v6f5sH scored in both parts
  (Gemma 11580378 running; v6f5sC, v6f5sS judged), v6f5sUsil running. part_b 975 of 1,382 (38 to submit on ours; 雨林's
  account 367 waiting, 6 tasks running). 思琦's scan: 0 files.
- **12-20 21:27 EST extra ssh (`night_2127.sh`): gap-2 arm built (6,538 rows, below the ~9,200 planned), training submitted.**
  `build_g2cp.sbatch` (job 11579915) passed its gate at 20:58 EST: manifest
  `/data/group_data/li_lab/haolingp/data_synthesis/gigaspeech/v6/train_s_zh-v6f5sG2Cp-consensus-ST.jsonl` (md5 d38ccf85,
  6,538 lines: NoXCp part 4,557, pool 820, v7 1,161). Speech 1,902 (near 936 / middle 623 / far 343), synthesized 4,636
  (near 0 / middle 2,734 / far 1,902): near 14.3 %, middle 51.3 %, far 34.3 %; synthesized : speech = 2.44 : 1. The plan
  (README.md, "Haoling's targets") was ~9,200 rows with near ~25 %: it counted all 1,942 pool rows, but only 820 passed
  (63 dropped for an empty detection list; the rest at S's filters and the gap rule: to read in the build log). With
  speech at 1,902, synthesized middle + far alone (4,636) exceed 2 x speech, so the mix drew no synthesized near row.
  Training `train_v6f5sG2Cp_consensus-ST` 11580176 (the natural arm's line: preempt, 2 x RTX_PRO_6000 / H100 / H200,
  2:30) and eval waiter `launch_g2cp_evals.sh` 11580177 (afterok; Sonnet review: NO-GO on a draft that also added the
  system to cut B, whose results scripts assert 16 systems; GO 21:10 EST without it) submitted 21:26:52 EST, both pending.
  NatCp Hibiki: every eval done (tst inference 21:15, tst eval 21:21, hard 21:02 + score 21:06). Its ACL / RealSI score
  files are complete (14 lines, as word-align's): ACL XCOMET 0.801 vs word-align 0.779 at LongYAAL (CU) 2,631 vs 1,438 ms;
  RealSI 0.701 vs 0.668 at 2,447 vs 1,570 ms (Hibiki waits ~1 s longer). Cut B: v6f5sC, v6f5sS scored in both parts
  (v6f5sC Gemma 11579919 done), v6f5sH running. Our account 10 GPUs running.
- **12-20 20:56 EST check (`night_2056.sh`): wpool timing done, gap-2 build submitted, cut-B evals running.** No failures
  since 20:26. wpool: timing 25 of 25, `FINAL_REPORT.txt` 20:52 EST, so `build_g2cp.sbatch` went in as job 11579915
  (running). Cut B: both smoke tests passed (mn 11579644, far 11579645: reference sense_correct 1.0, wrong sense_wrong
  1.0); the launch waiter sent v6f5sC_consensus_ST (mn infer 11579652 -> score 11579653, far 11579654 -> 11579655, all
  ended) and v6f5sS_consensus_ST mn (infer 11579829, 2 shards running); own cap 6. NatCp Hibiki's ACL / RealSI evals
  that skipped as already scored are real: `sacct -D` shows earlier attempts (ACL 18:23 requeued, 18:30-18:31 preempted;
  RealSI 18:35-18:36 preempted) that wrote `segmentation_output/scores.tsv` at 18:31 / 18:36 (285 / 281 bytes, the same
  size as word-align's 285 / 280). ACL BLEU 48.47 vs NatCp word-align 45.56; RealSI 25.46 vs 26.85 (XCOMET in the next
  read). tst inference wrote `instances.log` at 20:51, then the task was requeued (pending); hard running. Our account 11
  GPUs running; part_b 931 of 1,382 (cap 8); 雨林's part_b 7 tasks running (nice 2000).
- **12-20 20:27 EST extra ssh (`night_2026.sh`): cut-B evals set up.** The half-made `mn_cutB` (make_eval_v3.py's 10 script
  copies, empty logs) was removed, the reviewed fix staged (`make_eval_cutB.py` 8763665e, `setup_cutB.sh` 92e0882b), and setup
  made both eval folders (16 systems, 10 pairs, submit_eval.sh nice 50 + the bad-node excludes). Smoke tests 11579644 (mn) and
  11579645 (far); waiters `cutB_launch` 11579646 and `cutB_followups` 11579647 wait on them (afterok); own cap 6, account cap 70.
  Queue: wpool timing 6 running (12 GPUs), our account at 21 of 24 GPUs; 雨林's part_b tasks 0 running (nice 2000).
  NatCp Hibiki's ACL / RealSI evals ended in 3-4 s: the log says `[SKIP] already scored` (scores.tsv existed when it
  started). Likely a preempted first attempt that had scored, then a requeue; checked at the next hourly ssh (`sacct -D`,
  scores.tsv time and content) before its follow-ups run. tst and hard inference running.
- **12-20 19:56 EST check (`night_1956.sh`):** no failures since 18:56 (one part_b task preempted; its driver resubmits).
  - wpool timing: 9 of 25 tasks done, 3 running, 9 waiting (cap 12; this account runs 10 of its 24 GPUs). part_b 911 of
    1,382 complete (cap 8, nice 100). 雨林's part_b tasks still at nice 2000 (4 running): the cap-24 / nice-100 draft is unsent
    or not applied yet. 思琦's scan: 0 files.
  - NatCp Hibiki: realsi, ctrl and GigaSpeech v3 mn + far scored, ACL done; tst inference running, hard pending, so its
    follow-ups (Gemma first, speech-only YAAL) wait. The held `final_tst_eval` job is by design (verify releases it).
  - Gap-2 builder staged in `~/slurm_runs/gap2_main_20261220` (MD5SUMS ok, `build_g2cp.sbatch` 6f56d8a1); it is submitted
    when wpool's FINAL_REPORT.txt exists.
  - Test cut B evals staged in `~/slurm_runs/test_cut_plan_20261220/eval`; every read-only check passed (items 317 / 84,
    audio sha256, all 16 systems' weights present after the cleanup, evaluation env). Setup then stopped: unchanged
    `make_eval_v3.py` asserts that hard v2's 5 s `systems.tsv` has 19 systems, and systems were added to it after 12-02.
    Fix: `make_eval_cutB.py` = make_eval_v3.py without that last step (setup writes the cut lists itself); review running.
    Setup runs again at ~20:30 EST after removing the half-made `mn_cutB` folder (scripts only). `eval_cap.txt` = 6.
  - Haoling ~19:30 EST: also run "our two newly added baselines" on the cut sets. Asked which pair: NoX-Pad word-align +
    Hibiki (12-18) or NatCp word-align + Hibiki (12-20). All their weights are present.
- **12-20 18:56 EST check (`night_1856.sh` + the builder's `babel_check_1856.sh`):** no failures since 18:28.
  - wpool timing: 1 of 12 queued tasks running, 11 waiting on priority (~1,692; this account uses 8 of its 24 GPUs, so
    the cap is not the limit: 2-GPU L40S / A6000 slots are). 0 of 25 tasks done. part_b 884 of 1,382 complete (cap 8).
  - NatCp Hibiki training is complete: v2 ran to iter 506 (`iter_0000506`, last log line 20 s before the end, then the eval
    loss); v0 / v1 were the preempted starts. Its evals: control, RealSI, GigaSpeech mn and far scored; tst-COMMON
    running, hard set queued. Follow-ups (Gemma) once every eval is scored.
  - Builder facts: the three decode tables share the 12 column names (wpool's header line differs in md5 only; the
    builder reads columns by name); wnoxc lists cover all 12,389 NoXCp ids, 480 empty; the 84 pool rows with a
    `v6/clips/<id>` folder come from earlier releases (zh_f5, zh_f5sD14k, zh_f80, zh_f5sC, de_f5sH) with the same audio and
    the right wav count, so the manifest step reuses them. Census and pool_rows md5 match. Builder redrafted (empty lists
    out in every part; same-audio pool rows out); Sonnet review running.
  - 雨林's `v7r_sonnet_answers.tar.gz` at /data/group_data/li_lab/yulinx/ (2,241,896 bytes, Dec 19 04:06) is the file
    already copied and processed on 12-19 at 05:56 EST (`data_audit_20261216/v7r_post/README.md`, steps 1-4 done; same
    size). Nothing to do; steps 5-6 wait for Haoling.
    思琦's scan: 0 files.
- **12-20 18:28 EST check (`night_1826.sh`):** no failures since 17:56.
  - **Test cut B built** (job 11577736, `BUILD_DONE`): near + middle `gsv3_mn_cutB_20261220` 317 items (85 cross-sentence
    items left out), far `gsv3_far_cutB_20261220` 84 items (81 left out); all 401 items single-sentence or same-sentence;
    kept words mean 25.1 / 27.4 (max 60 / 46; training rows 24.3), clip seconds mean 9.0 / 10.0 (max 21.6 / 18.6); 107 + 11
    items keep two sentences; hand cuts 14 + 4; SYN0079003383_0 moved to cross-sentence. Next: `make_eval_v3.py`, the set
    names in the result scripts, then every zh system on the new sets (Gemma first), after the wpool timing.
  - wpool timing started 18:01 (cap 10 -> 12; 10 tasks pending on priority, none run yet). part_b: our driver now submits
    at nice 100 (installed, md5-checked; 20 pending tasks moved to nice 100, priority ~1,590) and its cap went 24 -> 8 while
    the 2-GPU timing tasks need the GPUs (1-GPU tasks at the 24-GPU cap would take each freed GPU first); back to 24 after.
    part_b 863 of 1,382 shards complete.
  - NatCp Hibiki training 11568369: 3 attempts preempted, the third wrote `v2-20261221-053801-hf/EXPORT_DONE` (the script
    exports only after a successful run); the 4th start found it and exited. Its evals run (tst, RealSI, GigaSpeech far).
  - Builder inputs on /data: wv7r/wv7w word-align 16 shards, all 11 timing_v3.jsonl, list_settled headers equal. Two
    surprises for the builder: wpool/decode.tsv has another header than the wv7 tables, and 84 pool rows already have a
    clip under `gigaspeech/v6/clips/` (both under study). Builder decisions: drop empty-list rows in every part, drop pool
    rows with the same audio as a kept speech row (12-15 rule).
- **12-20 17:56 EST check (`night_1756.sh`):** no failures since 17:25.
  - wv7w timing 34 of 34 tasks, ALL DONE; its last driver run is queued. The wpool chain (11577004) passed setup (decode.tsv
    1,942 rows) and starts the timing once that driver leaves the queue. 63 of the 1,942 wpool rows have an empty detection
    list (no word held in the timing): the builder must handle them.
  - Test cut B: env checked (`conda activate evaluation`), build job 11577736 submitted.
  - part_b: 849 of 1,382 shards complete (our 0-499: 93 to submit; 雨林's 500-1381: 458 of 882). Our cap 12 -> 24. But the
    tasks run at nice 2000: priority 1 (ours) and 24 (雨林's) among 691 pending preempt jobs (median 1,469), so only 5 + 3
    ran. Planned: nice 100 on our side (still under our nice-0 jobs at ~1,690; review running); a draft for 雨林 (cap 24,
    nice 100) in `data_audit_20261216/wilson_v7w/DRAFT_yulin_partb_cap24.md`, for Haoling to send.
  - NatCp Hibiki training ended and its evals started (~17:30: control done; ACL and GigaSpeech mn inference running); its
    attempts are checked at the next check. Our running GPUs: 9 of 24. 思琦's scan: 0 files. Disk 59 %.
- **12-20 ~14:40 PST (17:40 EST): train the ~9,200-row set first; part_b and the timing at full GPU.**
  - Haoling: "可以先训一板，反正partb 还有2天，你可以把partb 等等cap 变成24，就是让他用满gpu". So v6f5sG2Cp (consensus ST only) trains on the ~9,200 hard rows (2 : 1) once wave wpool is timed;
    a second version with part_b's speech (~12,400) can follow.
  - Queue caps: part_b (our shards 0-499) 12 -> 24 detection tasks; wave wpool 10 -> 12 timing tasks (2 GPUs each = the
    24-GPU preempt cap). Both at the 17:56 EST check. 雨林's part_b shards (500-1381) keep their own cap 12 (their run).
  - Builder rework drafted next (`gap2_main_20261220/build_g2cp.sbatch`): hard rows only, near gap 2 with early cues kept, the
    pool rows as a new part, the 2 : 1 mix (all far and middle, a seeded draw of NoXCp synthesized near rows); then a review.
- **12-20 17:25 EST check (`night_1725.sh`, run early to stage both runs):** no failures since 16:57.
  - Wave wpool staged and submitted: build_wave 11577003 (running), chain 11577004 (waits on it, then on wv7w's timing).
  - Test cut B staged; checks passed (frozen items equal the plan's copies, by-class 402, wavs 402 / 166) except the env check
    (wrong hard-coded python path in the check); submitted at the next check with a `conda activate` check.
  - wv7w timing 28 of 34 tasks; part_b 839 of 1,382 (yulinx run B 449 of 882); 思琦 scan 0 files; NatCp Hibiki training
    11568369 back to PENDING (requeued after it had started ~16:37); fairshare 0.031; disk 59 %.
- **12-20 ~14:20 PST (17:20 EST): training keeps rows whose cue is heard before 2.88 s; test does not.**
  - Haoling: "training data 包含一些3s 前听到的case没关系，主要是inference不可以 也就是 test case不可以，你觉得呢". Agreed: only inference waits `--min-start-sec 2` (first write after chunk 2); a
    training row's first turn is one chunk, so a hard row with its cue in chunk 1-2 still teaches waiting. Near stays gap 2 only.
  - New training rows (hard, near gap 2, cue in chunk 0-2): NoXCp speech 118 and synthesized 106 (both timed), pool 358 (added
    to wave wpool: 1,584 -> 1,942 rows, re-reviewed GO). Mix at 2 : 1: ~9,200 rows (speech 3,066), near ~25 % / middle ~45 % /
    far ~29 %; with part_b ~12,400 (all 7,852 synthesized rows used), near ~33 %.
  - Test sets keep the 2.88 s cue rule (near items with an early cue or gap 1 are reported apart); clean 222 / hard 176 cues all
    end at 3.46 s or later.
  - Haoling asked whether ~7,600 rows is too few: answered with the supply table (speech limits a 2 : 1 mix; ~11,600 ceiling
    before the early-cue rows). Open: train on the ~9,200 now or wait ~2 days for part_b.
- **12-20 ~14:10 PST (17:10 EST): pool speech timing and the test cut, both approved.**
  - Haoling, to "time the pool's hard speech rows now?": "开始timing 只要是hard case 就timing". Wave wpool (`pool_retime_20261220/`): the pool's
    hard rows (screen "wait") that the gap-2 rule can keep, timed with NoXCp's recipe (detection reused, sentence-end
    completion): 1,584 rows, near gap 2 824 / middle 459 / far 301; left out cue in chunk 0-2 1,228, near gap 1 541 (the
    rule drops them anyway). About 10 GPU-h; it starts when wv7w's timing ends (one wave at a time). With it the 2 : 1 mix
    is ~7,770 rows (speech 2,590, near ~14 % / middle ~51 % / far ~35 %).
  - Haoling: "然后你也去同时 cut 一下 test cases": cut B of `test_cut_plan_20261220/PLAN.md` (ambiguous sentence + the next one when the two have
    <= 30 words; 401 v3 same-sentence items, 25.6 words). Scripts drafted in `test_cut_plan_20261220/build/`, then reviewed.
- **12-20 16:57 EST check:** no failures since 15:51; wv7w timing 24 of 34 tasks (was 2; the gap-2 builder waits for it); wv7r final stage done (1,136 rows timed, 17.6 GPU-h); NatCp Hibiki training 11568369 running since ~16:37; part_b detection 821 of 1,382 shards (yulinx run B 442 of 882); speech scan for 思琦 not started; nothing repaired.
- **12-20 ~13:40 PST (16:40 EST): targets for the training mix, and shorter test items.**
  - Haoling: "最好全是 hard case。合成的占 2/3，speech 占 1/3。距离方面，能有 far 就有 far，能有 middle 就有 middle，near 的占比稍微少一点". Speech limits the size: at synthesized 2 : speech 1, the timed rows allow ~3,000 rows;
    with the pool's hard speech timed (~12 GPU-h) ~8,100 (near ~15 % / middle ~52 % / far ~33 %); with part_b's surplus
    middle speech ~11,600 (near ~28 %). Table in `gap2_main_20261220/README.md`.
  - Test length: GigaSpeech hard v3 items average 41.8 (near + middle) and 47.2 (far) words; clean 222, the top-up items and
    training rows average 24.3 words (synthesized ~22, one sentence; real speech 36.9, two short sentences; corrected 16:55 EST
    after the review: the first count used the ambiguous sentence only and gave 22.3). The v3 clips start at the ambiguous sentence and run
    1-3 sentences on. Plan (re-review GO): keep the ambiguous sentence and the next one when the two have <= 30 words (B: 25.6
    words, 118 of 401 items keep two sentences; recommended, as training is 24.3 and ~27 at 2 : 1), or the ambiguous sentence
    only (A: 22.7). References: 383 of 401 cut at a matching 。, 18 by hand (review fix: closing quotes). SYN0079003383_0 is
    really cross-sentence ("etc."), so far same-sentence = 84. Every system re-run (`test_cut_plan_20261220/PLAN.md`,
    `length_census.py`; the first version's review was NO-GO, fixed).
- **12-20 ~13:10 PST (16:10 EST): gap-2 set = hard rows only.** Haoling: "合计 8000 条，我觉得够用了，这么多完全够用。就用这些真的 hard case，near 全部都是 hard".
  - The set keeps screen-hard rows only: at most 7,918 (near 1,808 / middle 3,715 / far 2,395), before the v7 rows' filters.
    The 4,618 not-hard NoXCp rows leave; the 834 v7 near gap-2 rows are not added, so near stays ~1,800.
  - Real speech: 1,006 rows (13 %; near 298 / middle 456 / far 252). Synthesized: 6,912 (old NoXCp 5,027, new v7 1,885).
  - Speech is few: only 1,353 of NoXCp's 3,714 speech rows are screen-hard, and the gap rule drops 347 of them (cue before
    2.88 s 252, near gap 1 95).
  - More hard speech is screened but not timed: 3,353 pool rows (`data_audit_20261216/pool_screen_20261218/pool_labels_v1.tsv`).
    By their measured gaps: gap 1 1,411 (out), near gap 2 1,182 (~79 % pass the cue check), middle 459, far 301. Asked Haoling
    whether to time and add them.
  - The builder's Sonnet review came back GO with 3 small fixes; the hard-only filter is added next, then a re-review.
- **12-20 ~13:00 PST (16:00 EST): results page on the 176-item hard subset.** The "Hard set" card of `results_v6.html` now
  shows each model on the 176 hard items (`hard_subset_page_20261220/`, live version 1797800321-fb1a, sha256 checked).
  - Every model drops 1-3 Gemma points.
  - Usil consensus leads Usil word-align by 12.5 Gemma (75.45 vs 62.94; it was 11.6 on all 222).
  - The cron's 15:56 fire was covered by the 15:51 check, so there was no extra ssh.
- **12-20 12:51 PST check (15:51 EST; `night_1557.out`).**
  - No failure since 15:27.
  - The gap census (11575599) is DONE. Copy: `gap2_main_20261220/gap_census_11575599.tsv`, md5 9bb44960.
    - The rules keep 12,536 rows: near 3,195 (all gap 2) / middle 5,578 / far 3,763.
    - That is NoXCp's 10,651 plus v7 middle / far 1,885, before S's filters, the finish and the caps.
    - Screen-hard rows: 7,918 (63 %). NoXCp's kept rows are 57 % hard (speech 34 %); the v7 rows are all hard.
    - These hard counts come from `g2_mix.py`, which is under review.
  - v7 word-align alignment: 16 of 16 tasks COMPLETED.
  - hard176_cells per-system rerun (11575598): COMPLETED, 315 lines.
  - wv7w timing: 2 of 34.
  - part_b: 783 complete.
  - NatCp Hibiki training: pending.
  - A `disk_survey` job is running; this session did not start it.
- **12-20 ~12:45 PST (15:45 EST): decision, consensus first.** Haoling: "先只训 consensus，基线等磁盘清完再跑".
  - The gap-2 arm (v6f5sG2Cp) trains consensus ST only.
  - Its word-align and Hibiki trainings wait until `/data/user_data/haolingp` is cleaned: it is 98 % full with 212 G free,
    and a training takes ~73 GB.
  - The NatCp Hibiki training already queued (the natural arm's agreed comparison) stays as it is. With it and the gap-2
    training, about 66 G stay free.
- **12-20 12:27 PST check (15:27 EST; `night_1556.out`).**
  - The cron's 14:56 fire was queued during a long turn, so this ssh came 4 minutes after the 15:23 one. The 15:23 one only
    placed the scripts: `ls` of absent files under `pipefail` stopped it before its sbatch lines.
  - No failure since 14:56.
  - Submitted:
    - hard176_cells, per-system rerun: 11575598. All 16 page systems have their input, log, Gemma file and item scores.
    - gap census: 11575599.
    - word-align alignment of wv7r and wv7w: 11575600 / 11575601 (8 tasks each, 4 at a time). wordalign_align.sbatch md5
      4706ba9b equals the local ref.
  - wv7w: detection 85 of 85 and the merge are done; timing 0 of 34, 10 tasks pending.
  - NatCp Hibiki training is pending.
  - part_b: ours 768, run B 409 / 882 (drive status 15:10).
  - /data: 212 G free.
- **12-20 ~12:20 PST (15:20 EST): near gap-2 test items, screen + blind reading** (`TSC/test_topup_20261216/README.md`, "Near gap 2").
  - The Sonnet screen took 711 part_a rows (near, gap 2, cue in sentence chunk 4 or later); 265 passed, 151 of them with
    screen gap 2. Cost $4.51 at list price.
  - `near2_select.py` (review GO) sent 170 rows to the two blind readers: 147 from this screen and 23 from the first one.
  - ok for both: 115; 85 of these have gap 2 for both readers, in 1,000 ms chunks.
  - Next: the Opus passes (being prepared, not run), my own reading, then the item build with the exact 960 ms / 2.88 s check.
- **12-20 ~12:10 PST (15:10 EST): gap-2 main set and the 2.88 s cue rule.** Haoling: "你直接去做吧，把这三个都做好".
  Design: `gap2_main_20261220/README.md`. Gap is counted in 960 ms chunks of word ends.
  - The 2.88 s: our evals pass `--min-start-sec 2`, so the first write comes after 3 chunks.
  - Training, out: near rows of gap 1, and rows whose cue ends in chunk 0-2 (heard before the first write).
  - Training, in: v7 rows (wv7r, wv7w) of middle / far with cue chunk 3 or later, no cross rows.
  - Training, base and arm: NoXCp's 12,389 rows; arm v6f5sG2Cp (tentative).
  - Test, rule: near = gap 2 with the cue's end after 2.88 s; gap-1 items are reported apart.
  - Test, GigaSpeech v3: it keeps 49 single / same-sentence near items under the rule (`v3_near_rule.py`; review GO 2026-12-20, `gap2_main_20261220/README.md`).
  - Test, new near items: part_a near gap-2 rows with settled chunk 4 or later, 711 rows / 1,015 items, in the Sonnet screen
    since 14:58 EST.
  - BABEL jobs: the census (`gap_census.py`, review GO after 2 fixes) and the word-align alignment of wv7r / wv7w go out with
    the 15:25 ssh.
  - Word-align / Hibiki on the new rows wait for disk (98 % full; cleanup is Haoling's call).
- **12-20 11:56 PST check (14:56 EST; `night_1456.out`).**
  - part_b 11574351_343 was preempted; the driver requeues it.
  - hard176_cells 11574943 FAILED after 20 s, on system 7. C word-align's item scores sit in `faa_zh_pad5s_20261127/item_scores/`,
    outside the glob. Fixed: the glob is wider, and the job runs one system at a time. Review GO after fixes; resubmit 15:25.
  - wv7w: detection 79 of 85, timing 0 of 34.
  - NatCp Hibiki training is still pending.
  - part_b: ours 746, run B 407 / 882 (since 12-19 "ours" counts every complete shard of the 1,382 in our folder, including
    shards copied from run B's output, so it is not "of 500").
  - /data: 212 G free.
- **12-20 10:56 PST check (13:56 EST; `night_1356.out`).** One part_b preemption only. The three part_b tasks that failed at
  12:40 on babel-o9-28 logged "vLLM not healthy" (add o9-28 to the bad-node list for new vLLM jobs); the driver resubmitted
  them, given up 0. wv7w: detection 62 of 85, timing 0 of 34. Hibiki training still pending. part_b ours 723, run B 392 / 882.
- **12-20 ~12:00 PST (15:00 EST): hard subset of clean 222 (Haoling: "drop the weak and not-hard items").** 176 of the 218
  headline items stay (`single_item_audit_20261220/hard_subset_ids.txt`; 42 removed, `removed_easy.tsv`); test files
  unchanged, GigaSpeech v3 not cut. Gemma on the 176: NatCp 67.61, NoXCp 72.59, NoX-Pad 75.76, Usil 75.45, NoX-Pad Hibiki
  77.56, word-align 61.22 (NatCp rows) / 62.44 (NoX-Pad rows). NoX-Pad − NatCp grows from +6.84 to +8.14; NoX-Pad −
  word-align from +12.19 to +13.31. The results page still shows the 218-item numbers. The tables of this page that say
  "hard222 (218 ...)" (for example the NatCp table of the 12-20 04:17 PST entry) are 218-item numbers; the headline is the
  176-item subset from 2026-12-20.
- **12-20 ~11:30 PST (14:30 EST): are the single test items really hard? (Haoling)** A Sonnet reading blind to system outputs
  and build-time hardness labels of the 218 single items (readers saw the correct sense and the reference; one reader per item,
  so labels are not checked; `single_item_audit_20261220/README.md`, rules written first): 176 hard, 26 weak, 16 not hard;
  no wrong label or reference was found (every reader answered yes on label and reference, so this pass does not test them).
  The 42 weak + not-hard count can be off in either direction: a blind prefix-only reading would settle it. Sense right on the hard items: NatCp (natural rows) 38 %, its word-align baseline 31 %, NoXCp 52 %, NoX-Pad
  59 %, Usil 56 %; on the 42 weak + not-hard items every consensus arm is at 79-83 %. The natural-rows model loses exactly
  on the items that need waiting. On GigaSpeech hard v3 the Gemma gap looks small because v3 passages are long (a wrong
  sense costs ~13 Gemma points there, ~30 on hard222), not because v3 is easy: NatCp gets fewer v3 senses right too
  (mn 186 of 317 vs 210-213). Only 3 v3 items are single.
- **12-20 09:56 PST check (12:56 EST; `night_1256.out`).** Failures: 3 part_b detection tasks (11573458_322-324) FAILED after
  59 s, all on babel-o9-28; the part_b driver resubmits a failed shard (up to 8 submissions; given up 0), so nothing to do
  now; the 13:56 check reads their logs and counts failures per node. wv7w: detection 39 of 85 shards, timing 0 of 34.
  Hibiki training still pending. part_b ours 686, run B 374 / 882. 雨林's v7w writer stays COMPLETE (no jobs). `/data/user_data/haolingp`
  98 % full, 212 G free, unchanged since 08:56 EST.
- **12-20 09:26 PST (12:26 EST): natural arm, first word-align look.** Gemma single + same-sentence, NatCp vs word-align on
  the same 12,000 natural rows: hard222 70.60 vs 63.77, control 84.70 vs 80.78, gsv3mn 72.25 vs 68.66, gsv3far 73.82 vs 68.61;
  talks ACL 78.54 vs 73.62, Simul-tst 80.34 vs 75.87, RealSI 71.16 vs 65.47. Word-align 230-425 ms lower speech-only YAAL. Gap
  on hard222 is +6.8, about half the NoX-Pad rows' +12.0, because NatCp is lower there. Details:
  `natural_arm_20261217/README.md`, print `report_natcp/quick_gemma_natcp_print.txt`. Hibiki still to train.
- **12-20 08:56 PST check (11:56 EST; `night_1156.out`).** No failures (one wv7w detection task cancelled by its driver, the
  normal re-queue). wv7w: detection 17 of 85 shards, timing 0 of 34. NatCp word-align: gemma_pad5s (requeued after the
  preemption) ended COMPLETED in 4 s; its outputs are checked when fetched (~12:26 EST) for the word-align column of
  `report_natcp/quick_gemma_natcp.py` (edit in review). Hibiki training still pending. part_b ours 646, run B 355 / 882.
- **12-20 07:56 PST check (10:56 EST; `night_1056.out`).** Failures: one preemption (word-align gemma_pad5s, requeued).
  **wv7r timed:** FINAL_REPORT 1,136 rows, 1,136 with a detection answer and a timing result, nothing given up, 17.6
  GPU-hours (67 attempts, 23 preempted); output `/data/user_data/haolingp/v6_share/final_out/haolingp/wv7r`. Using its rows
  (which old rows they replace, the arm build) waited for Haoling; settled the same day by the gap-2 main set (12-20 ~12:10
  PST entry above: v7 middle / far rows join NoXCp's 12,389 rows). **wv7w timing started:** `go` at 10:57 EST (only the [SX]
  line and the two --exclude lines changed), driver 11572712. NatCp word-align: Gemma v3 and YAAL done, Gemma on the 5 s
  sets + talks requeued; Hibiki training still pending. part_b ours 620, run B 331 / 882.
- **12-20 07:14 PST (10:14 EST): NatCp word-align Gemma submitted; wv7w set up.** `report_natcpB/` staged (review GO; YAAL
  limit 0:20 as report_noxpadB): Gemma inputs 11572425 -> gemma_pad5s 11572426, v3 inputs 11572427 -> gemma_v3 11572428,
  speech-only YAAL 11572429. wv7r: driver wrote "ALL DONE", report job 11572228, last driver pass 11572229. wv7w: SETUP_OK;
  `go` refused as designed while wv7r's driver is queued; the 10:56 EST check runs it again.
- **12-20 06:56 PST check (09:56 EST; `night_0956.out`).** No failures (3 timing tasks cancelled by the wv7r driver, its
  normal re-queue). wv7r: timing 15 of 15, "ALL DONE. Next: report" (the driver writes the report on its last pass).
  wv7w: wave table `WAVE_OK wv7w: 2692 rows`; `start_wv7w_final.sh` staged and `setup` run (check job 11572188); `go` once
  SETUP_OK and wv7r's driver has left the queue. NatCp word-align: every eval ended; its Gemma + YAAL follow-ups
  (`natural_arm_20261217/report_natcpB/submit_followups_natcpB.sh <baseline>`, copy of report_natcp's taking the baseline
  as argument) in Sonnet review. Hibiki training still pending (Priority, 2 GPUs). part_b ours 585, run B 318 / 882.
- **12-20 06:26 PST (09:26 EST): wv7w audio merged; wave table submitted.** The repaired TTS part wv7w1 finished (shards
  7, 8, MFA, merge COMPLETED): MFA timed 3,301 of 3,323 rows, merge kept 2,692 (near 1,330 / middle 984 / far 378; 1,918
  lemmas). `make_wave_whole.sbatch wv7w ... wv7w1` job 11571936. `wv7w/start_wv7w_final.sh` (wv7r's start script, ROWS
  2,692) in review; its `go` waits until wv7r's timing (9 of 15 tasks done) ends. NatCp Hibiki training pending (Priority).
- **12-20 05:56 PST check (08:56 EST; `night_0856.out`).** Failures: 2 preemptions only (drivers handle). wv7r: detection
  36 / 36, merge done, timing 8 of 15 tasks running (0 done yet). wv7w repair jobs (11571284-6) left the queue; their merge
  is read at the 09:26 EST ssh, which then submits the wv7w wave table. NatCp word-align evals running (tst), Hibiki
  training pending. part_b ours 564, run B 306 / 882.
- **12-20 05:29 PST (08:29 EST): wv7w TTS repaired.** `repair_synth78_20261220.sh` (review GO after two fixes: squeue read
  before the check, the manifest line tying array 11570463 to wv7w1) resubmitted shards 7 and 8 (11571284), MFA 11571285
  and merge 11571286, with babel-p5-16, w9-26, n9-32, x5-32 and w9-20 excluded. wv7r: detection done; its driver submits
  the merge and timing next.
- **12-20 04:56 PST check (07:56 EST; `night_0756.out`).** wv7w TTS: synthesis shards 7 and 8 (array 11570463) FAILED in
  1 s on babel-p5-16 ("No space left on device" making /tmp/sgo_haolingp_tmp_7: the node's /tmp is full), so MFA 11570464
  and merge 11570465 were cancelled by their afterok; shards 0-6 COMPLETED. Repair script
  `hard_set_v6_build_20261118/tts_wv7w/repair_synth78_20261220.sh` (shards 7, 8 only, then MFA and merge as tts_v6.sbatch,
  p5-16 and this week's bad nodes excluded) in Sonnet review. NatCp word-align baseline: training done, evals started
  (tst running); Hibiki training pending. wv7r detection 26 of 36. part_b ours 530 (0-499 done), run B 288 / 882.
- **12-20 04:17 PST (07:17 EST): natural arm NatCp, first Gemma look (seg960).** `v6f5sNatCp_consensus_ST`: 12,000 natural
  GigaSpeech rows (6,000 long + 6,000 short), sentence-end completion. Table: `natural_arm_20261217/report_natcp/
  quick_gemma_natcp.py` (Sonnet review; the crash it found on control's empty cross row fixed; on the reference files it
  reproduces gemma_nocp.tsv's NoX / NoXCp cells), output `quick_gemma_natcp_print.txt`. Headline items = single +
  same-sentence (cross apart). References trained on hard rows (NoXCp, NoX-Pad, Usil), so this is context, not the arm's
  test; the arm's test is against its own word-align and Hibiki baselines (training now; **outcome 12-20:** word-align trained and
  scored, NatCp ahead on every set, see the 12-20 09:26 PST entry; Hibiki training still pending).

  | set (items) | NatCp Gemma / YAAL ms | NoXCp | NoX-Pad | Usil |
  |---|---|---|---|---|
  | hard222 (218 single + same) | 70.60 / 1789 | 75.77 / 2018 | 77.44 / 2121 | 77.41 / 1977 |
  | control (100) | 84.70 / 1709 | 88.20 / 1907 | 88.89 / 1845 | 87.91 / 1764 |
  | GigaSpeech v3 mn (317 single + same) | 72.25 / 1881 | 73.88 / 2270 | 75.34 / 2371 | 75.51 / 2297 |
  | GigaSpeech v3 far (85 single + same) | 73.82 / 2004 | 74.56 / 2365 | 76.41 / 2527 | 76.34 / 2326 |
  | ACL talk | 78.54 | 77.14 | 77.97 | 78.25 |
  | Simul-tst talk | 80.34 | 78.28 | 78.97 | 79.77 |
  | RealSI talk | 71.16 | 72.02 | 70.62 | 71.09 |

  YAAL = speech-only YAAL of the whole set (not split by class): it includes cross items (hard222 222 items, gsv3 402 / 166),
  while the Gemma cells use the 218 / 100 / 317 / 85 single + same items; on hard222 the no-cross YAAL differs by about 10 ms
  (NoX-Pad 2130 vs 2121, Usil 1988 vs 1977; `nocross_20261218/RESULTS.md`). Reading: NatCp writes earlier on every sentence set (55-523 ms
  below the hard-row arms; only 55 ms on control against Usil, 198-389 ms against NoXCp) and is lower on the hard and control sets (hard222 -5.2 vs NoXCp, -6.8 vs Usil, at lower latency,
  so not a matched-latency comparison). Talks: Simul-tst +0.57 over Usil (above 2.5 noise units, 0.45) and +2.06 over NoXCp;
  ACL and RealSI within noise.
- **12-20 03:56 PST check (06:56 EST; `night_0656.out`).** Failures: 3 preemptions only (part_b detection twice, wv7r
  detection task 7), handled by the drivers. NatCp: no eval or follow-up job queued any more (Gemma + YAAL ended; read
  next); word-align training running, Hibiki training pending (its alignment and build done). wv7r: detection 9 of 36
  shards, timing 0 of 15. wv7w: TTS (part wv7w1) queued. part_b ours 497 (of 1,382, including copied shards; not "of 500"), run B 266 / 882.
- **12-20 03:54 PST (06:54 EST): wv7w B2 done, TTS submitted.** B2 passed 3,323 of 4,395 (76 %): near 1,549 / mid 970 /
  far 804. TTS part wv7w1 (block 47, one part of 3,323 rows), stage job 11570459.
- **12-20 03:24 PST (06:24 EST): wv7r timing started; NatCp Gemma / YAAL submitted; wv7w B2 started.** (1) wv7r final stage
  `go`: only the [SX] line (hold flag off: sentence-end completion) and the two --exclude lines changed; driver 11570164
  (detection, then timing, queue cap 10). (2) NatCp: every eval scored (guard passed): Gemma inputs 11570165 ->
  gemma_pad5s 11570166, GigaSpeech v3 inputs 11570167 -> gemma_v3 11570168, speech-only YAAL 11570169
  (`natural_arm_20261217/report_natcp/`). (3) wv7w: must-guess kept 4,395 of 6,570 (near 2,034 / mid 1,305 / far 1,056);
  B2 running on the Mac.
- **12-20 02:56 PST check (05:56 EST; `night_0556.out`).** No failures. NatCp evals: only tst-COMMON still queued (the
  others ended, none failed); the Gemma + YAAL follow-ups go in once it is scored. Baselines: Hibiki alignment 8 tasks
  running, both trainings pending their builds. wv7r: `WAVE_OK wv7r: 1136 rows`; `start_wv7r_final.sh` staged (review GO)
  and `setup` run (check job 11569856); `go` (hold flag off, bad nodes excluded, driver) once SETUP_OK. wv7w: translation
  66 / 66 (6,570 rows), must-guess 11569854. part_b ours 454 / 500, run B 247 / 882.
- **12-20 02:23 PST (05:23 EST): wv7r audio merged; wave table submitted.** MFA timed 1,374 of 1,382 rows; the merge gates
  kept 1,136 (near 613 / middle 388 / far 135, buckets from the real chunks; 43 rows dropped for a gap > 6 chunks).
  `make_wave_whole.sbatch wv7r` job 11569501. Final-stage start with the NoXCp edit: `hard_set_v6_build_20261118/wv7r/
  start_wv7r_final.sh` (copy of start_wnoxc.sh; detection runs; newer bad nodes on the exclude lines), in review. wv7w
  translation 21 / 66 shards done, rest submitted. NatCp follow-ups staged on BABEL (review GO).
- **12-20 01:56 PST check (04:56 EST; `night_0456.out`).** Failures: one part_b detection task preempted (driver resubmits).
  **Natural 12k training done; evals running** (eval waiter: acl / tst inference running, GigaSpeech v3 mn inference
  running, hard 222 + control and scoring queued); word-align and Hibiki trainings wait for their builds (Hibiki alignment 8
  tasks running). Gemma + speech-only YAAL follow-ups for NatCp written (`natural_arm_20261217/report_natcp/`, copies of
  NoXCp's report_nocp Gemma / YAAL steps; review running), to submit once every NatCp eval is scored. wv7r: TTS synthesis
  done (9 shards); MFA / merge checked next. wv7w staged, translation submitted (11569264, 46 of 66 shards; the rest as room
  frees). part_b ours 435 / 500, run B 231 / 882.
- **12-20 01:40 PST (04:40 EST): wv7r B2 done, TTS submitted; wv7w scripts GO.** B2 passed 1,382 of 1,677 (82 %; v6t_far
  79.6 %): near 772 / mid 360 / far 250. `tts_wv7r/submit_wv7r_audio.sh`: one part wv7r1 (id block 46), stage job
  11569063 (synthesis, MFA, merge). The wv7w copies (66 translation shards, 8 must-guess tasks, B2 folder, TTS blocks 47-48)
  passed review; staged with the 04:56 EST check.
- **12-20 ~01:50 PST: v7w Sonnet pass done; 6,570 kept rows.** Screen 234 / 234 (v7w.40 / .41 passed on a rerun), $66.86;
  naturalness $19.47; all claude-sonnet-5-5. Wait 7,458 of 11,690 same-sentence rows (64 %, v7r 45 %: 2,793 of 6,259; the v7w README says 41 %); kept (wait, not
  BROKEN): near 3,276 / mid 1,864 / far 1,430 = 6,570 (`data_audit_20261216/v7w_post/README.md` Result). They go
  downstream as wave wv7w (`hard_set_v6_build_20261118/wv7w/`, scripts = the wv7r copies renamed; review running).
  wv7r B2 at try 3 (1,348 of 1,677 passed after tries 1-2).
- **12-20 01:24 PST (04:24 EST): wv7r B2 started.** Must-guess done; `tools/b2_input_v5.py` kept 1,677 of 2,584 rows (near
  933 / 1,463, mid 438 / 684, far 306 / 437; v6t_far kept 78 %); the other 907 have no translation that word-align would
  have to guess. B2 (Opus 5.5, effort high from settings.json, as every earlier wave) runs on the Mac:
  `hard_set_v6_build_20261118/reviews_wv7r/run_all.log`. v7w screen 221 / 234; v7w.40 / .41 gave no valid answer in 3
  attempts (rerun after the pass, as for v7r).
- **12-20 00:56 PST check (03:56 EST; `night_0356.out`).** No failures. Natural 12k: training v6f5sNatCp RUNNING; eval
  waiters queued; step 9 submitted both baselines on the same 12,000 rows (word-align build 11568364 -> train 11568365;
  Hibiki alignment 8 tasks running on lilab, then build and train). wv7r: all 26 translation shards complete (2,584 rows);
  must-guess submitted (11568613, 4 tasks). part_b ours 408 / 500, run B 213 / 882 (status 03:36). v7w screen 191 / 234.
- **12-19 23:59 PST check (02:59 EST; `night_0256.out`).** No failures (only the waiting driver pass 11567388 I cancelled for
  the 12k restart). Natural 12k: training 11567787 pending. wv7r translation: 4 tasks running, rest queued. part_b ours
  404 / 500, 雨林's run B 212 / 882 (driver alive, status 02:56). v7w Sonnet screen on the Mac 128 / 234. wv7r B2 and audio
  scripts: review GO after one fix (`reviews_wv7r/b2_prompt.txt` still named the old wave's keys folder). 思琦's speech scan
  `out/` empty. /data 97 % (372 GB free).
- **12-19 ~23:58 PST (02:58 EST): wv7r started; natural filter passed.** (1) wv7r = the 2,584 v7r kept rows (near 1,463 /
  mid 684 / far 437), wave folder `hard_set_v6_build_20261118/wv7r/` (README there lists the 7 steps); scripts are copies of
  the v6t_far ones with names changed (translation, `reviews_wv7r/` B2, `tts_wv7r/` audio, id block 46); Sonnet review GO.
  Translation submitted (job 11568007, 26 tasks); the night check runs `wv7r_translate.sh` hourly (resubmits, then
  must-guess). (2) Natural arm, 12,000 rows: filter 11567522 passed its gate; training job 11567787 submitted; the driver
  adds the eval waiter and the baselines.
- **12-19 ~23:15 PST decisions (Haoling, before sleeping; question card).** (1) "v7 rows downstream": v7r's 2,584 kept rows
  now and v7w's kept rows after its screen go through translation, must-guess, B2, TTS + MFA, detection and timing tonight,
  with the v6 wave scripts, so the new synthesized rows are timed for the 12,000-row main set. (2) Their timing recipe:
  **NoXCp** (sentence-end completion: every sentence's Chinese finished at its own full stop; padded last clip at training;
  no silence), chosen over NoX-Pad. Not chosen: the speech scan on our account (stays with 思琦).
- **12-19 ~23:00 PST decision (Haoling): training sets of ~12,000 rows.** The natural arm v6f5sNatCp trains on 12,000
  rows ("纯 natural 的要不训练 12,000 行吧 ... 抽个 12,000 行训练就行了"), its word-align and Hibiki baselines on the same
  12,000 rows; the main and downstream sets are to be ~12,000 rows too ("因为我们之前跑那个 NoXCp，它不也就 12,000 行，
  其实效果也不错"). Taken as 6,000 long + 6,000 short (her earlier "最好各占一半"; 7,444 long and 8,345 short pass), the first
  passing rows in the draw's seeded order; no wnat3 top-up. Supporting data: NoX-Pad (12,705 rows) ties Usil (~18,000) on Gemma
  (+0.08); NoXCp's -1.59 against NoX-Pad is not explained by its size (12,389 rows) but is confounded: completion and a new
  timing draw are mixed (11,004 of 12,389 targets differ; `report_nocp/RESULTS.md`, "Caveat: two changes"). Change:
  `natural_arm_20261217/nat2_filter.sbatch` (DRAW_ROWS_PER_KIND 8000 -> 6000, its 16000 checks -> 12000) and
  `build_baselines_NatCp.sbatch` (ROWS 16000 -> 12000); Sonnet review GO (6,000 + 6,000 is a prefix of the 8,000 draw;
  nothing else depends on the count; stale comments only). Installed 02:02 EST with a hash check, backups in
  `~/slurm_runs/natural_arm_20261217/jobfile_backups_20261219/`; step 8 restart as the README says (`filter/` and
  `state/filter.jobid` moved there); the waiting driver pass 11567388 cancelled; `nat2_drive.sh start` -> pass 11567518, which
  submits the filter again; training, eval waiter and the baselines follow by themselves.
- **12-19 22:57 PST check (01:57 EST; `night_0156.sh`). The natural filter stopped on its row count: only 7,444 long
  rows pass (target 8,000 per kind).** Word-align finished (25,999 trajectories, 0 dropped); `nat2_filter.sbatch` job
  11567389 then stopped by design after 2:40 min: `STOP: only 7444 long rows pass: top up with wave wnat3`. Of the 25,999
  wave rows 15,789 pass (long 7,444 of 13,999, short 8,345 of 12,000); the long rows lose most to the timing rules (late
  1,797) and ST silence (595). Haoling's spec (PLAN.md): "保证最后 filter 出来的至少有 16000 条", "最好各占一半". README's
  answer is a top-up wave wnat3 from `select/reserve_items.jsonl` (not automated: new wave, translation, timing,
  word-align; hours). Nothing written past `filter/`; the driver will stop at its next pass. **Waits for Haoling:** wnat3
  top-up, or train on the 15,789 passing rows (or 7,444 + 7,444). Other: no failure; part_b our shards 395 (+31), 雨林's
  run B 201 of 882 (+16). v7w Sonnet pass: naturalness 293 of 293 done ($19.47); screen 60 of 234 ($17.73, ~$0.26 per
  batch); batches v7w.40 and v7w.41 failed all 3 attempts on the check (word number / settled word, as v7r.26 / .35), to be
  run again after the pass. Speech scan `out/` still empty.
- **12-19 21:59 PST check (00:59 EST; `night_0056.sh`). wnat2 timing done; the natural chain moved on by itself.** The
  driver is at step 7: word-align (`wordalign_align.sbatch` on wnat2, job 11566833; `v6nat2_wa_align` running) and a
  report job 11566794 (`~/v6_final/wnat2/FINAL_REPORT.txt`). No repair: 4 never-started timing tasks cancelled by the
  driver, 2 part_b tasks preempted (driver resubmits); the one FAILED job, 11566875 `v7w_items`, is my own first items
  try (SIGPIPE, rerun at once). part_b: our shards 364 (+24), 雨林's run B 185 of 882 (+20). v7w Sonnet pass on the Mac:
  screen 1 of 234, naturalness 7 of 293 after 2 min, all calls claude-sonnet-5-5. `kept_v7w.py` review (Sonnet, high):
  GO; its one style note (a helper used once) applied. Speech scan `out/` still empty. `/data/user_data/haolingp` 97 %.
- **12-19 ~22:00 PST: v7w step 6 started on Haoling's word** ("用我的跑吧": the Sonnet pass on Haoling's own Claude
  Code login). Folder `data_audit_20261216/v7w_post/` (README there), done as for v7r. Items (BABEL srun, 00:53 EST):
  14,037 rows (0.47 per request, as v7r). Same sentence: 11,690 kept (83.3 %): near 5,671, mid 3,383, far 2,636. Gates:
  6 of 9, the same opener failures as v7r (a report). Batches: screen 234, naturalness 293. Trial passed
  (claude-sonnet-5-5, $0.34); the full pass runs on the Mac, 3 + 3 at once, about $116 expected. `kept_v7w.py` (copy of
  `kept_v7r.py`) in review. Also checked 雨林's Slack note (relayed by Haoling) on v7r.26 / v7r.35: the two screen batches
  his machine could not answer, already rerun here on 12-19 (both pass the check; all 126 batches answered). Nothing
  wrong with his run.
- **12-19 20:57 PST check (23:57 EST; `night_2356.sh`).** No repair. One wnat2 timing task (11565786_261) reached its
  30-minute limit on babel-x5-20; the final-stage driver submits it again, as on 12-18. One never-started task cancelled by
  the driver. No new failure on babel-p5-16; its 22:47 EST part_b task log says `[ERROR] vLLM not healthy`, which confirms
  the exclusion. wnat2 timing 296 of 325 (+42), so the natural chain (word-align, filter, training, evals) should start in
  the next hours. part_b: our shards 340 (+22), 雨林's run B 165 of 882 (+12). v7w step 6 waits for Haoling. Speech scan
  `out/` still empty. `/data/user_data/haolingp` 97 % (372 GB free).
- **12-19 19:57 PST check (22:57 EST; `night_2256.sh`). Repair: babel-p5-16 excluded from part_b detection.** Since
  21:56 EST 7 `tt_detect_part_b` tasks failed in 13-14 s, all on babel-p5-16 (exit 1; the node failed part_b and wnat2
  vLLM tasks on 12-18 too, and wnat2's job files have excluded it since then). Same edit as for n9-32 / x5-32 on 12-18:
  `,babel-p5-16` appended to the `#SBATCH --exclude` line of
  `~/slurm_runs/trunc_sentence_check_20261215/test_topup_20261216/detect_part_b/fs_detect.sbatch` (diff: that one line),
  `job_files.sha256` rewritten (`sha256sum -c` OK), backups in `~/slurm_runs/natural_arm_20261217/jobfile_backups_20261219/`
  (`repair_p516_2256.sh`). The one pending part_b task (11563298_165) got p5-16 added to its ExcNodeList. The driver
  resubmits the failed shards (most attempts on any shard: 2; given up 0). Other: 3 never-started wnat2 timing tasks
  cancelled by the driver, 1 part_b task preempted. wnat2 timing 254 of 325 (+26), 9 running. part_b: our shards 318 (+18),
  雨林's run B 153 of 882 (+14). v7w step 6 waits for Haoling. Speech scan `out/` still empty. `/data/user_data/haolingp` 97 %.
- **12-19 18:57 PST check (21:57 EST; `night_2156.sh`). 雨林's v7w writer is COMPLETE** (`V7W_REPORT.txt` in
  `/data/user_data/haolingp/v6_share/v7w/out`): 30,151 first halves for 30,151 requests, endings judged 83,089 (first pass)
  + 6,017 (second pass), 0 replies aborted by a server stop, 166 MB. 254.0 GPU-h; 817 attempts (660 requeued by the task
  itself, 58 preempted, 67 failed and run again, none at the limit); first start 03:21, last end 21:10 EST. Writer sha256
  883f725d and examples e3164314, the v7c files v7r ran. Next is wilson_v7w README step 6 (items, same-sentence filter,
  gates, Sonnet screen and naturalness read, then translations, TTS + MFA, timing), on Haoling's account: waits for
  Haoling. Ours: no failure, no cancel. wnat2 timing 228 of 325 (+26), 3 running. part_b: our shards 300 (+20), 雨林's run
  B 139 of 882 (+18). Speech scan `out/` still empty. `/data/user_data/haolingp` 97 % (372 GB free).
- **12-19 17:57 PST check (20:57 EST; `night_2056.sh`).** No failure and no cancel since 19:56 EST. wnat2 timing 202 of
  325 (+32), 8 running. part_b: our shards 280 (+19), 雨林's run B 121 of 882 (+18). 雨林's v7w: 38 of 40 shards finished,
  39 in their last step, one write task completing, no report yet. Speech scan `out/` still empty.
  `/data/user_data/haolingp` 97 % (372 GB free).
- **12-19 16:57 PST check (19:57 EST; `night_1956.sh`).** No failure to repair (7 never-started wnat2 timing tasks
  cancelled by the driver). wnat2 timing 170 of 325 (+26), 5 running. part_b: our shards 261 (+17; the driver waits for room
  under its cap of 12), 雨林's run B 103 of 882 (+15). 雨林's v7w: 38 of 40 shards finished (+2), 2 running, no report yet.
  Speech scan `out/` still empty. `/data/user_data/haolingp` 97 % (372 GB free).
- **12-19 15:57 PST check (18:57 EST; `night_1856.sh`).** No failure to repair (1 wnat2 timing task preempted, 2
  never-started tasks cancelled by the driver). wnat2 timing 144 of 325 (+20; status of 18:32 EST), 4 running. part_b: our
  shards 244 (+16), 雨林's run B 88 of 882 (+14). 雨林's v7w: 36 of 40 shards finished, one write task completing, one
  running, one pending; 54,426 endings judged; no report yet. Speech scan `out/` still empty. `/data/user_data/haolingp` 97 %.
- **12-19 14:57 PST check (17:57 EST; `night_1756.sh`).** No failure to repair (2 never-started wnat2 timing tasks
  cancelled by the driver). wnat2 timing 124 of 325 (+32), 6 running. part_b: our shards 228 (+37), 雨林's run B 74 of 882
  (+24). 雨林's v7w: still 36 of 40 shards finished, 4 running, 51,720 endings judged (+2,731), no report yet. Speech scan
  `out/` still empty. `/data/user_data/haolingp` 97 % (373 GB free).
- **12-19 13:57 PST check (16:57 EST; `night_1656.sh`).** No failure to repair: since 15:44 EST one wnat2 timing task was
  preempted (11561925_92, the driver resubmits) and 4 never-started tasks were cancelled by the driver. wnat2 timing 92 of
  325 tasks (+29 since 15:44 EST), 9 running, 4 pending. part_b: our shards 191 complete (+36), 雨林's run B 50 of 882 (+25).
  雨林's v7w writer: 36 of 40 shards finished, every first half written (30,151), 48,989 endings judged, 4 shards running,
  no V7W_REPORT.txt yet. Speech scan share `out/` empty: 思琦 has not started. `/data/user_data/haolingp` 97 % full
  (373 GB free); fairshare 0.51.
- **12-19 ~13:25 PST, Haoling: speech far may stay smaller ("Accept fewer far").** Training buckets are not filled to equal
  size with weak speech rows. Of the far-labelled speech rows that fail the screen, only the 235 cross-sentence waits (Usil
  110 + pool 125; conditions 1 and 2 met, settled in the next sentence) wait far, and cross rows stay ablation-only; the
  others (own chunk 101, decided at the word 531, one Chinese word 957) get a timing target that writes at once, so they
  are not far rows (reasoned from the timing rule, not measured). Far comes mostly from synthesized rows (old 1,061 + v7r
  437 + v7w ~1,000) plus speech 237 + the speech scan and part_b surplus; if equal buckets are wanted, near / middle are
  drawn down instead. Same turn: speech scan input built (job 11561845; 50,000 sentences from 12,531 recordings) and
  branch `speech-scan-detect` pushed (5bed93b5); ready for Haoling to send to 思琦.
- **12-19 12:44 PST check (15:44 EST; run early with the speech scan's build, so the :51 cron adds no second ssh).**
  No failure since 14:55 EST (3 never-started wnat2 timing tasks cancelled by the driver). wnat2 timing 63 of 325 (7
  running). part_b: our shards 155 complete, 雨林's run B 25 of 882. 雨林's v7w writer 34 of 40 shards finished (first
  halves 30,018 of 30,151), no V7W_REPORT yet. Speech scan: files staged in `~/slurm_runs/speech_scan_20261219/`, input
  build job 11561845 (lilab) pending. `/data/user_data/haolingp` is 97 % full (373 GB free).
- **12-19 ~12:40 PST, Haoling: part_a / part_b rows past the test quota go to training; a new speech scan for training.**
  (1) "多出来的是可以拿去训练的": the test needs only about 100-200 items per bucket, so every screen-passing part_a / part_b
  row not picked for the test may become a training row; the leak rule becomes per chosen test item's recording
  (`TSC/test_topup_20261216/README.md`, last section). (2) The data inventory of 13:40
  (`data_audit_20261216/DISTRIBUTION_20261219.md`) shows speech middle (715) and far (237) hard rows short, so Haoling
  wants 思琦 to run our Qwen3.8 detection on 50,000 more GigaSpeech sentences for training middle / far rows. Package in
  `data_audit_20261216/speech_scan_20261219/` (builder `make_scan_sentences.py`: leaves out the test tenth, test / dev
  recordings, every recording of a mined speech row, sentences overlapping a cut row (wms1 / wnat2 / natural draw) in
  time, test text; keeps sentences of 9+ chunks, where part_a passed about 10 far per 1,000 against 1 at 6 chunks) and
  the handoff `data/recipes/speech_scan_detect/` (Open-LiveTranslate branch `speech-scan-detect`). Estimate: about 350-450
  GPU-h, 1-3 days on 20 preempt GPUs; expected about 2,000 middle and 500 far screen-passing rows (far rests on 23 part_a
  rows). In review; not started.
- **12-19 ~12:05 PST, Haoling: keep the old not-hard synthesized rows for now, tag old vs new.** Done:
  `data_audit_20261216/mix_A_20261218/synth_v1/synth_rows.tsv` (`tag_synth_rows.py`, review GO): old_v6 8,698 rows (hard near
  2,588 / middle 2,010 / far 1,061; not hard 3,039), new_v7r 6,259 (hard 1,463 / 684 / 437). Nothing dropped. No new writer
  run proposed before v7w's screen: with v7w (~middle +1,350, far +1,000) the hard synthesized rows alone reach about
  middle 4,040 / far 2,500, against the old NoX sizes 2,940 / 2,380.
- **12-19 11:57 PST check (14:57 EST; the hourly cron, 7 min after the early check).** No failure since 14:50 EST, no
  repair. wnat2 timing 55 of 325, 5 running; part_b 145; 雨林 v7w 34 of 40 shards finished, 5 running; run B 15 of 882.
- **12-19 ~12:10 PST, Haoling's decisions.** Cross-sentence set = the 4,030 true-cross wait rows
  (`data_audit_20261216/cross_screen_20261219/cross_set_v1_ids.txt`), ablation only. The 633 own-sentence waits are hard,
  so they are kept and go to the single-sentence pool after a cut at the sentence end (not done yet; near 510, middle 67,
  v7r 56). Hard rows now (speech + old synthesized + v7r, not BROKEN): middle 3,409, far 1,735 (plus not-hard speech
  893 / 632); v7w should add about middle 1,350 / far 1,000 (`data_audit_20261216/mix_A_20261218/README.md`).
- **12-19 11:50 PST check (14:50 EST; run early, Haoling awake).** No repair (2 never-started tasks cancelled by the
  driver). wnat2 timing 55 of 325 (+11), 3-5 running. part_b 145 of 1,382 in all. 雨林: v7w finished 34 of 40 shards,
  4 running + 2 pending; run B 15 of 882.
- **12-19 10:56 PST check (13:56 EST).** No repair (4 never-started wnat2 timing tasks cancelled by the driver). wnat2
  timing 44 of 325 (+6), 4 running. part_b (ours) 139 (4 shards of 雨林's copied). 雨林: v7w finished 33 of 40 shards,
  7 running, no V7W_REPORT.txt yet; run B 10 of 882 (more room now that the writer winds down). After v7w's COMPLETE line,
  wilson_v7w README step 6 (items, filters, Sonnet screen, ...) is Haoling's account and waits for Haoling.
- **12-19 09:56 PST check (12:56 EST).** No repair: one wnat2 timing task preempted after 12 min (the driver requeues it).
  wnat2 timing 38 of 325, 3 running. part_b (ours) 135. 雨林: v7w finished 18 of 40 shards (all 40 started, 28,136 first
  halves), 17 running; run B 5 of 882.
- **12-19 08:56 PST check (11:56 EST).** No failure, no repair. wnat2 timing still 35 of 325 (none ran this hour; 20
  pending on Priority): since 02:56 PST it went 16 -> 35, ~3.5 tasks an hour, so ~3.5 days for the other 290 at this pace.
  part_b (ours) 132, 3 running. 雨林: v7w finished 5 of 40 shards (47,618 judged lines; its driver also leaves babel-w9-20
  out: "GPU does not answer"); run B 5 of 882.
- **12-19 07:56 PST check (10:56 EST).** No failure, no repair (one never-started wnat2 timing task cancelled by the driver).
  wnat2 timing 35 of 325 (+5), nothing running at the check, 20 pending on Priority. part_b (ours) 131. 雨林: v7w 37,346
  judged lines, 23 running; run B 4 of 882.
- **12-19 06:56 PST check (09:56 EST).** No new failure (the one FAILED row, 11558519_38 at 08:50 EST, is the babel-w9-20
  task excluded last hour). A correction line went into natural's `run_manifest.txt` (the two per-task updates of
  08:59 EST found the tasks already excluded; nothing was changed by hand). wnat2 timing 30 of 325, 2 running; part_b (ours)
  131. 雨林: v7w 20,479 first-pass endings judged (27,139 first halves), 20 running; run B 4 of 882.
- **12-19 05:56 PST check (08:56 EST).** Repair: 3 wnat2 timing tasks failed on babel-w9-20 (A6000) at 08:47-08:50 EST in
  11-38 s, "[ERROR] qwen38 launcher exited"; other users' jobs fail there too. The node worked earlier (8 detection tasks,
  1 timing task). Added to the `--exclude` line of the wnat2 work copies of `fs_decode.sbatch` / `fs_detect.sbatch` and to
  the 9 pending arrays (`natural_arm_20261217/exclude_w920_20261219.py`, a copy of the reviewed 12-18 p5-16 script,
  Sonnet review GO); the driver resubmits the 3 tasks. wnat2 timing 28 of 325 (+6), 2 running. part_b (ours) 131.
  雨林: v7w 27,139 of 30,151 first halves, 3,445 first-pass endings judged (the judge step began); run B 4 of 882.
- **12-19 04:56 PST check (07:56 EST).** No repair: the only non-completed rows are 2 wnat2 timing tasks
  (11556094_15, _16) that the driver cancelled before they started (0 s, no node), which it resubmits itself. wnat2
  timing 22 of 325 (+5 this hour; 1 task running). part_b (ours) still 131 of 1,382. 雨林: v7w 27,070 of 30,151 first
  halves, 23 running, 36 of 40 shards started; run B 4 of 882; drivers ran at 07:40 / 07:41 EST.
- **12-19 03:56 PST check (06:56 EST).** No failure, no repair, but our account got almost no preempt GPU this hour:
  every task of ours pends on Priority (fairshare 0.516); wnat2 timing 16 -> 17 of 325, part_b 131 -> 131. Nothing to move:
  `fs_decode.sbatch` excludes both lilab nodes (babel-n5-20, babel-w9-28) and our account has no `normal` QoS. At this
  pace the 325 timing tasks take days; Haoling to weigh this (e.g. against 雨林's 24 preempt GPUs on v7w). 雨林: v7w
  26,474 of 30,151 first halves, 23 running; run B 4 of 882 (waits behind the writer).
- **12-19 02:56 PST check (05:56 EST).** No failure, no repair. wnat2 timing 16 of 325; part_b (ours) 131 of 1,382; 雨林
  v7w 23,252 first halves of 30,151 (36 of 40 shards started), run B 4 of 882. **雨林's Sonnet pass fetched and scored**
  (`data_audit_20261216/v7r_post/README.md`, "Result of 雨林's pass"): v7r screen 2,793 of 6,259 wait (45 %); 2 batches
  rerun here ($0.55); naturalness drops 209 wait rows as BROKEN; **kept 2,584 = near 1,463 / mid 684 / far 437** (word
  buckets, before TTS), against ~3,800 expected; mid and far below v7r's 987 / 729. Old wait rows: 382 of 7,374 BROKEN.
  Steps 5-6 (replacing old rows) wait for Haoling.
- **12-19 01:56 PST check (04:56 EST).** No failure, no repair. wnat2 timing 12 of 325. part_b (ours) 129 of 1,382.
  雨林: v7w 36 of 40 shards started, 14,129 first halves (of 30,151); run B 4 of 882 shards done. 雨林's Sonnet tarball is
  in place (`/data/group_data/li_lab/yulinx/v7r_sonnet_answers.tar.gz`, 2,241,896 bytes, written 04:06 EST, readable by
  haolingp; no PACKED note on Slack). The next check fetches it if the size is unchanged, then v7r_post steps 1-4.
  Cross-sentence screen done (9,498 rows; recounted from `cross_screen_20261219/cross_labels_v1.tsv`: 4,663 wait,
  4,030 settle in a later sentence; ~$53); the 633 own-sentence rows wait for Haoling.
- **12-19 00:56 PST check (03:56 EST).** No failure, no repair. wnat2: detection 813/813, merge done, timing 7 of 325.
  part_b (ours) 122 of 1,382; first shard of the other account copied. 雨林 started both runs: v7w 24 tasks running, 34 of
  40 shards started, 4,897 first halves; run B 12 queued (waits behind the writer, by design). 雨林's Sonnet tarball not
  in `/data/group_data/li_lab/yulinx` yet. Watch: `/data/user_data/haolingp` is 97 % full (374 GB free).
- **12-18 23:40 PST check (02:40 EST 12-19).** No repair. wnat2 detection 810 of 813 (02:03 EST) and its timing job is
  queued. part_b 115 of 1,382; one part_b task failed after 18 s on babel-p5-16 (its driver resubmits; check the node if it
  repeats). Wilson's account still has no jobs.
- **12-18 22:40 PST check (01:40 EST 12-19).** No failure: three never-started wnat2 tasks cancelled by their driver,
  one preempted (the driver resubmits it). wnat2 detection 771 of 813 (01:00 EST); part_b still 112 of 1,382 (12 queued,
  waiting for preempt room); Wilson's account still has no jobs.
- **12-18 21:40 PST check (00:40 EST 12-19).** No failure (one never-started wnat2 task cancelled by its driver). wnat2
  detection 741 of 813 (00:13 EST); part_b 112 of 1,382; Wilson's account still has no jobs.
- **12-18 ~22:00 PST: mix A, speech rows chosen** (`data_audit_20261216/mix_A_20261218/README.md`). Haoling: count the
  "not that hard" speech rows by tier and add them only to middle and far, then "按 A 出清单". Mix A = every hard (screen: wait)
  speech row in middle and far, 2,000 hard near rows, and, as a separate not-hard group, the old middle / far rows the screen
  called no wait because the meaning is decided at the word or settled in its own chunk. Rows whose meanings share one Chinese
  word are a reserve (middle 1,023, far 957), not drawn. Result `speech_v1/` (review GO): 4,477 speech rows, near 2,000 hard;
  middle 715 hard + 893 not hard; far 237 hard + 632 not hard. With the estimated synthesized rows (~2,000 / ~2,950 / ~2,390)
  each tier stays about 80 % hard and the set about 11,800 rows, ~87 % hard (a pre-v7w estimate of 12-18; the 12-19 inventory
  is in `data_audit_20261216/DISTRIBUTION_20261219.md`, and from 12-20 the ~12,000-row main set is the gap-2 set built on
  NoXCp's rows plus v7 middle / far rows). Synthesized rows are drawn after the v7r / v7w
  screens, continuing `caps_used.tsv`. No audio overlap: every row is from a different GigaSpeech segment.
- **12-18 ~22:05 PST: v7 on the pipeline web page** (artifact KoL6Fpxq7BZn6acSwj57JN, live version 1797660344-1163).
  Haoling asked to put the Sonnet "is it really hard" screen on the page, highlighted in yellow as added, with the other v7
  changes and their counts. New page `v7_pipeline.html` (synthetic and speech tabs; yellow = new in v7, the screen marked
  "key step"; yellow edge = changed, with the v6 and v7 rule side by side), a v7 section on `index.html`, a v7 tab on every
  page. Built by `pipeline_page_v7_20261218/build_v7_page.py live_all out_v4`. A Sonnet review (high) found 5 wrong or
  unsupported claims, fixed before publishing: the plan is a new draw (3 per pair, new seed), not v6's; most garbled rows
  are a cue jammed into an open slot (25 of 31), not lists; v7r + v7w are sized for the 8,730 old single / same-sentence
  rows; 83-89 % hard is on the 136 easier rows (real mix about 72-83 %; the word-level screen for new rows is not
  validated); 46 % must-wait is where both readers agree (39-54 %; either reader 60 %). All 9 file hashes checked.
- **12-18 20:40 PST check (23:40 EST).** Repairs: two bad nodes excluded from the job files (sbatch reads them at submit, so
  only new submissions change; no wnat2 task was pending).
  - babel-n9-32 (reviewed edit, GO): appended to the `--exclude` line of `~/v6_final/wnat2/fs_detect.sbatch`,
    `fs_decode.sbatch` and `detect_part_b/fs_detect.sbatch`; part_b's `job_files.sha256` rewritten.
  - babel-x5-32, same edit: since 23:08 EST it failed 9 wnat2 detection tasks in 11-35 s each (`[ERROR] vLLM not
    healthy`; 17 FAILED, 1 TIMEOUT, 11 COMPLETED there today). It shares the node with other users' vLLM servers.
  - Backups of every file before each edit: `~/slurm_runs/natural_arm_20261217/jobfile_backups_20261218/`.
  - wnat2 detection 708 of 813 (23:11 EST). part_b 110 of 1,382 (1 of our tasks running). Wilson's account: still no
    jobs (checked 20:29 PST: none submitted since 17:00 EST).
- **12-18 19:40 PST check (22:40 EST).** No new failure (one never-started wnat2 task cancelled by its driver). babel-n9-32
  confirmed bad for vLLM: all 4 wnat2 detection tasks there today ended at 25 min (3 with `[ERROR] vLLM not healthy`, 1
  TIMEOUT), 0 completed; other nodes completed 19-25 each. Prepared: append babel-n9-32 to the `--exclude` line of
  `~/v6_final/wnat2/fs_detect.sbatch`, `fs_decode.sbatch` (timing) and `detect_part_b/fs_detect.sbatch` (backups first;
  part_b's `job_files.sha256` rewritten); Sonnet review running, install at the next check. wnat2 detection 668 of 813
  (22:08 EST). part_b 110 of 1,382 (882 waiting for Wilson's account, which has no jobs yet).
- **12-18 18:40 PST check (21:40 EST).** No repair yet. babel-n9-32 ended 3 more wnat2 detection tasks at the 25-min mark
  (11552610_612 and _615 FAILED, 11553234_638 TIMEOUT; 11552206_594 there at the last check): it looks like a node where
  the model server does not start. The driver resubmits them elsewhere; the next check reads their logs, and if the server
  hung there, babel-n9-32 goes into the detection exclude list (a reviewed edit). 11553097 FAILED in 3 s is my own install
  srun (its last `ls` found no serve_logs), not a pipeline job. wnat2 detection 628 of 813 (21:05 EST). part_b 110 of
  1,382; the new driver line works ("other account: 882 waiting"). Wilson's account has no jobs yet.
- **12-18 17:40 PST check (20:40 EST).** No repair: wnat2 task 11552206_594 FAILED after 25 min on babel-n9-32 and its
  resubmit was preempted (the driver handles both); one never-started task cancelled by the driver. wnat2 detection 605 of
  813 (19:57 EST). part_b 110 of 1,382 (cap 12, waits behind wnat2).
- **12-18 ~17:00-17:45 PST: part_b split with Wilson's account** (Haoling: "Add it"). Wilson's account (`wilsonz`) will
  run part_b shards 500-1381 (28,212 sentences, ~200 GPU-h) from `data/recipes/topup_partb_detect/` on Open-LiveTranslate
  branch `hard-set-v7w-writer` (commit 23addd61, pushed; Sonnet review GO after fixes), at nice 2,000 so the v7w writer
  on that account goes first. Input staged at `/data/user_data/haolingp/v6_share/topup_partb/decode.tsv` (sha256 82d91a5c,
  equal to ours); answers to `v6_share/topup_partb/out/`. Our `detect_drive.sh` (installed 20:40 EST, sha256 eceed3b3)
  reads `detect_part_b/elsewhere.txt` (`500 1381 <that out folder>`): it never submits those shards, copies each one once
  complete, and merges after all 1,382. Our account keeps shards 0-499. `WILSON_PROMPT.md` now starts both runs; not sent
  yet (Haoling sends it). Details: `trunc_sentence_check_20261215/test_topup_20261216/README.md`, "part_b on a second account".
- **12-18 ~16:50 PST: unused speech pool screened** (`data_audit_20261216/pool_screen_20261218/README.md`; Haoling: "剩下的
  这些之前没筛选过的一万四千多条，全部跑"). Pool 21,840 reviewed speech rows of w3 / w4 / w5 / wft1 / wft2; minus H's 6,000,
  621 reserved, 2,941 test or top-up-tenth recordings, 2 test starts, 2,959 cross rows = 9,317 screened with the unchanged
  NoX screen ($43.19). Called wait 3,353 (36 %): new near 2,840 / middle 400 / far 113. Not wait: one Chinese 3,221, decided
  at the word 2,001. With NoX's speech rows called wait, all hard real-speech rows are near 3,838 / middle 715 / far 237
  (caps drop 3). For a 12k arm at 2,000 speech per bucket: middle short ~1,300, far ~1,750; only part_b can add (~1,400
  middle, ~250 far by part_a's rates). Write-up: `data_audit_20261216/DATA_STATUS_20261218_zh.md`.
- **12-18 16:40 PST check (19:40 EST).** No repair (one wnat2 detection task preempted after 20 min, one cancelled by the
  driver's resubmit; the driver handles both). wnat2 detection 578 of 813 (19:09 EST). part_b 110 of 1,382. Pool speech
  screen: 172 of 187 batches answered, $39.94 so far.
- **12-18 15:40 PST check (18:40 EST).** No repair (one wnat2 detection task cancelled by its driver's resubmit). wnat2
  detection 536 of 813 (18:05 EST, ~37 per hour). part_b still 109 of 1,382 (cap 12, waits behind wnat2). New since the last
  check: the Sonnet screen on the unused speech pool runs on the Mac (`data_audit_20261216/pool_screen_20261218/README.md`:
  9,317 single + same-sentence rows of the five speech waves that are not in H, not from a test or top-up recording; review
  GO; ~$0.23 per 50-item batch, 187 batches).
- **12-18 14:40 PST check (17:40 EST).** No repair: one wnat2 detection task timed out on babel-x5-32 after 25 min
  (11550932_513; the node failed wnoxc tasks on 12-17) and one was preempted; the final-stage driver resubmits both. To
  watch: if x5-32 fails wnat2 again, add it to the wave's detection exclude line (reviewed edit). wnat2 detection 499 of 813
  (17:02 EST, ~40 per hour). part_b still 109 of 1,382. Also this afternoon: v7w writer package for Wilson staged
  (`data_audit_20261216/wilson_v7w/`), data status write-up `data_audit_20261216/DATA_STATUS_20261218_zh.md`.
- **12-18 13:40 PST check (16:40 EST).** Nothing to repair: one wnat2 detection task was preempted (requeued by its
  driver), one never-started task cancelled by the driver. wnat2 detection 459 of 813 (16:00 EST; about 38 per hour, 16
  running), so detection should end around 22:00-23:00 PST; then 325 timing tasks. part_b unchanged at 109 of 1,382.
  Haoling 12-18 ~13:00 PST: the clean completion control is not run for now; the natural arm comes first.
- **12-18 12:40 PST check (15:40 EST).** No failed job of this line: 3 pending wnat2 detection tasks were cancelled
  by its driver before starting (0 s, normal requeue); v7r_items 11550013 (the v7r session's job) failed in 1 s and was
  redone by that session. wnat2 detection 421 of 813 shards (14:58 EST), timing 0 of 325. part_b still 109 of 1,382
  (cap 12, waiting on preempt priority; wnat2 holds the 13 running GPUs, consensus first).
- **12-18 afternoon: no cross-sentence items in test numbers; GigaSpeech cross-sentence set; by-class comparison.** Haoling
  (firm): test numbers never pool cross-sentence items; cross is an ablation only. New set
  `test/gigaspeech_cross_sentence_20261218/` (166 GigaSpeech items, speech only; near 18 / middle 67 / far 81; audio list
  `eval_datasets/gigaspeech_cross_sentence_pad5s_20261218_audio/`, v3 wavs). Scored from the v3 outputs (no new decoding):
  `completion_retime_20261217/nocross_20261218/RESULTS.md`. Gemma on the 720 no-cross items: Usil 77.91, NoX-Pad 77.98, NoXCp
  76.52, NoX 76.34; cross set: 77.37 / 76.59 / 74.36 / 76.20. Her hypothesis (no-cross arms better on single items, Usil
  better on cross items): the first is not seen (NoX-Pad ties, NoX / NoXCp lower); the second only in direction (gap shift
  not significant). Baselines without cross: consensus beats word-align everywhere (Holm); vs Hibiki only Usil on gsv3mn is
  behind (-3.72); NoX-Pad ties Hibiki on all four sets; Hibiki 1.2-2.4 s slower.
- **12-18 ~12:10 PST: test top-up step 2 (blind reading of part_a) done.** Two blind Sonnet readers (4 agents in rooms,
  v3's reader prompt and rule 1 unchanged; scripts reviewed) read part_a's 266 selected rows. Room check clean (0 calls
  outside the rooms). **222 of 266 pass both readers.** Provisional groups (1,000 ms chunks; final from MFA 960 ms in step 4):
  far/far 23, middle/middle 123, near/near 50, mixed 17, a group "none" 9. Far stays the short bucket (about 23-26 against the
  +115 wanted). Files: `trunc_sentence_check_20261215/test_topup_20261216/part_a_reading/`. Next: Opus passes 1-2 and my reading.
- **12-18 11:40 PST check (14:40 EST).** Nothing failed. wnat2 detection 393 of 813 shards. part_b still 109 of 1,382: its
  8 queued shards wait on preempt priority (the cluster is full; 9 of my GPUs run). Test top-up step 2 (two blind Sonnet
  readers on part_a's 266 selected rows) is being prepared: the input converter and a reading plan, from v3's
  make_reading.py / rooms; review before any reader runs.
- **12-18 10:40 PST check (13:40 EST): NoX-Pad baselines result.** Nothing failed; the Hibiki Gemma v3 rerun finished.
  Report `nox_pad_20261217/baselines_20261218/report_noxpadB/RESULTS.md` (word-align and Hibiki trained on NoX-Pad's rows,
  against consensus-ST on the same rows; scripts reviewed, every consensus-ST cell asserted equal to report_noxpad).
  - vs word-align: Gemma +12.02 / +7.38 / +6.00 / +6.86 (hard222 / control / gsv3mn / gsv3far), all hold under Holm;
    word-align is 308-820 ms faster (speech-only YAAL). XCOMET agrees. Sense on hard222 0.640 vs 0.401. Pooled with cross
    items (superseded by the no-cross rule of 2026-12-18); no-cross: +12.19 / +7.38 / +6.24 / +7.00, all hold.
  - vs Hibiki: Gemma -1.96 / -0.57 / -2.07 / +1.67, only gsv3mn holds (Holm .025); Hibiki is 1.3-2.4 s slower (a lower
    bound: 32 / 22 / 7 / 3 items have no YAAL). XCOMET: no difference. Sense 0.640 vs 0.649. Pooled with cross items
    (superseded by the no-cross rule of 2026-12-18); no-cross: -1.90 / -0.57 / -1.85 / +0.78 with no set holding (gsv3mn
    Holm .13), so NoX-Pad ties Hibiki on every set (see the 12-18 afternoon entry).
  - Talks: consensus-ST has the best Gemma on all three (vs word-align +1.8 / +16.2 / +2.4 noise units, vs Hibiki +0.6 /
    +6.2 / +2.5).
  - Sentence ends (720 items): not finished_0 7.6 % / 7.8 % / 13.3 % (vs Hibiki real); not finished_1 2.5 % / 3.6 % / 4.0 %
    (noise, proxy noise unit).
  - Same picture as on Usil's rows (report_UsilB): the lead over word-align is a little larger, the gap to Hibiki a little
    smaller. No matched-latency comparison.
  - wnat2 detection 356 of 813 shards; part_b 109 of 1,382.
- **12-18 09:40 PST check (12:40 EST).** One repair: Gemma on GigaSpeech v3 for the Hibiki baseline (11547775_1) hung at
  NCCL start on babel-p5-24 and timed out; resubmitted off that node (11548245). Every other baseline follow-up is done
  (YAAL, talk copies, clean-222, 5 s + talk Gemma, end_completion_diag.py on 12 systems). The comparison scripts (consensus-ST vs
  word-align vs Hibiki on NoX-Pad's rows) are being written; fetch and tables next check. wnat2 detection 320 of 813; part_b
  102 of 1,382.
- **12-18 ~09:00 PST: NoXCp result** (NoX-Pad + sentence-end completion, 12,389 rows; report by the session that owns it,
  `completion_retime_20261217/report_nocp/RESULTS.md`, numbers traced by a review agent; headline numbers checked there).
  - Completion works on timing: the first full stop is on time for 296 of 380 same-sentence GigaSpeech v3 items (NoX-Pad
    247, NoX 229); paired "late" vs NoX-Pad -12.93 points, p < .001. Speech-only YAAL vs NoX-Pad -103 / +62 / -101 / -162 ms
    (hard222 / control / gsv3mn / gsv3far).
  - But quality drops: Gemma vs NoX-Pad -1.79 / -0.69 / -1.47 / -2.39; pooled 790 items -1.75, lower bound -2.70 (needs
    >= -2.0): **fails**. vs NoX -0.48 holds; vs Usil -1.99 fails. These are pooled with cross items (superseded by the
    no-cross rule of 2026-12-18). No-cross values (`nocross_20261218/RESULTS.md`): vs NoX-Pad -1.67 / -0.69 / -1.45 / -1.85,
    pooled hard222 + gsv3 (620 items) -1.59, lower bound -2.65: still **fails**; vs Usil -1.65 (bound -2.73): still fails.
    XCOMET agrees (hard222 -0.0174, p .010). Clean-222 sense
    0.577 vs NoX-Pad 0.640. Simul-tst talk fails vs all three.
  - Not finished_1 on 720: 4.6 % vs NoX-Pad 2.5 % (noise).
  - Caveat: 11,004 of 12,389 targets differ from NoX-Pad's (a fresh timing run), so completion and the new timing draw are mixed.
  - Standing: NoX-Pad stays the main candidate; whether completion is worth a cleaner test (same draw) is Haoling's call.
    **Outcome (added 2026-12-20):** on 12-19 ~23:15 PST Haoling chose the NoXCp timing recipe for the new v7 rows and the
    ~12,000-row main set; the gap-2 main set (tentative arm v6f5sG2Cp, 12-20) is built on NoXCp's 12,389 rows. The paper's main
    system is still Usil, tentatively, with NoX-Pad the open alternative.
- **12-18 08:40 PST check (11:40 EST).** Nothing failed.
  - **NoX-Pad baselines: every eval scored** (Hibiki tst done). Their follow-ups were submitted (Gemma first: inputs 11547772
    -> judge 11547773, GigaSpeech v3 11547774 -> 11547775; speech-only YAAL 11547776; talk copies + clean-222 11547777;
    end_completion_diag.py 11547778). Scripts `nox_pad_20261217/baselines_20261218/report_noxpadB/` (copied from NoX-Pad's,
    review GO).
  - wnat2 detection 278 of 813 shards (11:00 EST); part_b 86 of 1,382.
- **12-18 07:40 PST check (10:40 EST).** Nothing failed.
  - **NoXCp: all 7 evals scored** (hard set 11545757 + score 11545758 done). The fork that owns NoXCp was told; it runs
    Gemma, speech-only YAAL and truncation vs NoX-Pad and NoX.
  - Baselines: **word-align 7 of 7 scored**; Hibiki 6 of 7 (tst inference running). Their follow-ups (Gemma first, speech-only
    YAAL, talk copies, clean-222 scores, end_completion_diag.py) are being copied from NoX-Pad's
    (`nox_pad_20261217/baselines_20261218/report_noxpadB/`, review next); submit once Hibiki's tst is scored.
  - wnat2 detection 237 of 813 shards (09:58 EST); part_b 82 of 1,382.
- **12-18 06:40 PST check (09:40 EST).** Nothing failed since 08:45 EST (none on babel-w9-26 or babel-p5-16).
  - NoXCp: 6 of 7 evals done; the hard set inference 11545757 still waits on cluster priority.
  - Baseline evals: word-align 6 of 7 (hard set done; tst running); Hibiki 4 of 7 (v3 mn done; tst, hard, control running).
  - wnat2 detection 208 of 813 shards (09:09 EST, ~30 an hour); part_b 70 of 1,382.
- **12-18 05:40 PST check (08:40 EST).** No job landed on babel-w9-26 since the launcher patch.
  - **NoXCp evals 6 of 7 done** (tst done); the hard set inference was preempted and waits again.
  - **NoX-Pad baselines:** Hibiki training 11545290 COMPLETED (42 min). Evals done so far: word-align acl, realsi, control,
    v3 mn + far; Hibiki acl, realsi, v3 far. Running or pending: both tst, both hard sets, Hibiki control and v3 mn.
  - **New bad node babel-p5-16**: vLLM does not come up there ("vLLM not healthy"); 8 wnat2 detection tasks failed in ~46 s
    (final.sh resubmits them, limit 40 tries). Added to the exclude line of wnat2's detection and timing job files
    (`natural_arm_20261217/exclude_p516_20261218.py`, reviewed).
  - wnat2 detection 176 of 813 shards (08:04 EST); part_b running again at cap 12 (66 of 1,382).
- **12-18 04:40 PST check (07:40 EST).**
  - **NoXCp evals: 5 of 7 done** (acl, realsi, control, GigaSpeech v3 mn + far, all after the w9-26 repair); tst and hard
    set inference running.
  - **NoX-Pad baselines:** word-align training 11545287 COMPLETED (42 min), evals launched; Hibiki training 11545290 running.
    part_b back to cap 12 (both baseline trainings had started; auto rule, logged in test_topup_20261216/run_manifest.txt).
  - **Repair: babel-w9-26 again** (it still fails every job in 0 s and stays in service): 4 word-align eval jobs lost there
    (acl, realsi inference; v3 mn shard 0, far shards 0-1). Fixed for good rather than job by job: babel-w9-26 is now
    excluded in the shared eval launchers (launch_final_960.sh, the eval / score sbatch headers, v3 submit_eval.sh;
    `nox_pad_20261217/baselines_20261218/patch_w926_launchers.py`, reviewed; scheduling only). The lost jobs were
    resubmitted, and Hibiki's eval waiter was held until the patch was in (README of baselines_20261218 has the ids).
  - wnat2 detection 137 of 813 shards (07:01 EST).
- **12-18 03:40 PST check (06:40 EST).** NoXCp training 11544533 COMPLETED (43 min); its evals were launched.
  - **Repair: six NoXCp eval jobs failed in 0-1 s on babel-w9-26**, a node that still fails every job: verify acl 11545750,
    verify realsi 11545756, GigaSpeech v3 mn inference 11545762 (2 shards), far inference 11545764 (2 shards); their score
    jobs were cancelled with them. Resubmitted from their own submit lines (sacct) with babel-w9-26 excluded:
    verify acl 11546017, verify realsi 11546018 (they released the held talk evals; acl eval running), mn inference 11546019
    + score 11546039, far inference 11546040 + score 11546041. babel-w9-26 was also added to the excluded nodes of every
    pending preempt job of mine (de/ja held jobs untouched). Scripts `~/slurm_runs/repair_w926_20261218.py` and
    `~/slurm_runs/finish_w926_20261218.py` (both reviewed); ids in
    `~/slurm_runs/completion_retime_20261217/repair_w926_20261218.txt`.
  - NoXCp evals done: acl inference, realsi inference, control set + score. Pending: tst inference (running), hard set,
    talk scoring, GigaSpeech v3 mn / far.
  - NoX-Pad baselines: both trainings still pending (priority); part_b stays at cap 0 until both start.
  - wnat2 detection 99 of 813 shards (05:57 EST).
- **12-18 02:40 PST check (05:40 EST).** Nothing to repair (one wnat2 detection task preempted; final.sh resubmits it).
  - **NoXCp training 11544533 RUNNING** since ~05:03 EST (babel-m9-32); its eval waiter follows.
  - **NoX-Pad baselines built** (04:45 EST, checks passed): word-align 12,705 / 12,705 rows, Hibiki 12,687 (18 untimed). Target
    profile vs NoX-Pad consensus-ST on the same rows: first write 1.5 % / 39.9 % / 5.8 % of the chunks, last chunk 20.4 % /
    42.5 % / 30.6 % of the characters (word-align / Hibiki / consensus). Trainings pending on cluster priority.
  - part_b stays paused (cap 0) until the two baseline trainings start too (they need the same large GPUs as NoXCp's, and a
    full 24-job count blocks them the same way); then back to 12. Eval jobs need no pause: part_b's nice 2000 puts them after.
  - wnat2 detection 74 of 813 shards (05:07 EST; ~40 an hour at cap 20, was ~20 at cap 10).
- **12-18 ~01:20 PST: baselines also no silence + pad** (Haoling: "baseline 也改成不加 silence、加 pad"). Word-align and Hibiki
  on NoX-Pad's rows: U's baseline files (the Usil baselines before their silence step) cut to NoX's 12,705 rows, with NoX-Pad's
  audio (padded last clip), targets unchanged; untimed rows drop for that baseline only. `nox_pad_20261217/baselines_20261218/`
  (review GO after one fix). Submitted 04:43 EST: word-align 11545286 -> 11545287 -> 11545288, Hibiki 11545289 -> 11545290 ->
  11545291 (build -> train -> eval waiter). **part_b paused** at the same time (queue_cap 12 -> 0) so NoXCp training is not
  held by our 24-running-job limit; back to 12 once it starts. Checkpoint disk: 592 GB free before the three trainings
  (NoXCp + two baselines, ~150 GB each), so natural's three trainings will need room later.
- **12-18 01:40 PST check (04:40 EST).** All 24 of the account's preempt running-job slots are in use (preempt_qos allows 24
  running jobs): natural detection 16 + part_b 7 + its driver. **NoXCp training 11544533 now pends on
  QOSMaxJobsPerUserLimit**, i.e. on our own limit (before: Priority). Plan: pause part_b (queue_cap 12 -> 0, the scan is the lowest
  priority, nice 2000) in the next ssh, together with the baseline submit, until NoXCp training starts, then back to 12.
  Natural at cap 20 + its driver leaves 2-3 slots for NoXCp training, its evals and the new baselines.
  Failures: one wnat2 detection task (25 min, babel-n9-32) and one part_b task (TIMEOUT, babel-n9-32); both drivers resubmit them.
  wnat2 detection 33 of 813 shards (04:04 EST); part_b running 7.
- **12-18 00:57 PST: natural queue cap 10 -> 20** (Haoling: "natural cap 调到20吧"): `~/v6_final/wnat2/queue_cap.txt`,
  logged in natural's run_manifest.txt; no script changed. wnat2 detection 29 of 813 shards at 03:48 EST (~20 shards an hour at
  cap 10). Natural's tasks use L40S-class GPUs and NoXCp training RTX_PRO_6000 / H100 / H200, so they share only the account's
  24-GPU preempt limit (13 in use at 03:57 EST); the hourly check watches that NoXCp training is not held back by it.
- **12-18 00:40 PST check (03:40 EST).** Nothing of mine to repair: one part_b shard hit its 25-min limit (TIMEOUT; the
  part_b driver submits it again), one wnat2 detection task was a leftover that final.sh cancelled (by design).
  - NoXCp (fork's): build 11544364 COMPLETED (12,389 rows); train 11544533 PENDING (priority), eval waiter 11544534 waits on it.
  - Natural wnat2 final stage: detection 12 of 813 shards (02:59 EST status), then 325 timing tasks; queue cap 10 (final.sh
    tops it up every 15 min). At about 45 shards an hour at best, detection alone takes most of a day.
  - part_b 36 of 1,382 complete, 8 running (cap 12, nice 2000).
- **12-17 23:40 PST check (02:40 EST 12-18).** Nothing failed since 01:40 EST.
  - **wnoxc (NoXCp timing) done:** `~/v6_final/wnoxc/FINAL_REPORT.txt` 01:46 EST: 12,705 of 12,705 rows with a timing result,
    81.1 GPU-h, 222 attempts (48 preempted), nothing given up. Told the NoXCp fork (build, target-timing profile to Haoling,
    then training and evals).
  - **Natural step 5 done 02:10 EST:** wnat2's work copy of fs_decode.sbatch has the hold flag off (sentence-end completion)
    and babel-w9-26 excluded; final stage driver started (queue cap 10); detection tasks running.
  - part_b 27 of 1,382 complete, 11 queued (cap 12).
- **12-17 22:40 PST check (01:40 EST 12-18).** Nothing to repair (one part_b shard preempted, requeued by Slurm). wnoxc: no
  timing task queued any more (144 COMPLETED today), only its driver (next run 11543770); no FINAL_REPORT.txt yet, so the
  driver's next status / report calls should write it. Natural step 5 waits until the wnoxc driver leaves the queue. part_b
  22 of 1,382 complete, 11 queued (cap 12).
- **12-17 22:05 PST check (01:05 EST 12-18; run 25 min late to keep the ssh gap after the 21:37 login).** Nothing to repair.
  The wnoxc tasks "CANCELLED by +" at 0 s are cancelled by this account (uid 2720333) through final.sh's own `scancel` of
  leftover pending tasks (final.sh lines 143 / 312): by design, not a fault. wnoxc timing: 140 COMPLETED, 2 running, 2 pending.
  Natural step 5 waits. part_b: cap 12 in effect, 11 shards queued (pending on priority, cluster busy), 21 of 1,382 complete.
- **12-17 ~21:50 PST: no Usil-Pad** (Haoling in the forked NoXCp session, relayed): Usil-Pad and baselines-pad dropped;
  `nox_pad_20261217/README.md` Decision. Open: whether the baselines also move to no-silence + pad if the main system does.
- **12-17 21:37 PST: part_b queue_cap 4 -> 12** (Haoling: "调到12吧"). At cap 4 the scan did about 4 shards an hour, about two
  weeks for the 1,360 left; part_b is about 310 GPU-h and shares the account's 24 preempt GPUs with the natural timing (about
  460 GPU-h). --nice 2000 is unchanged, so consensus jobs still start first.
- **12-17 20:40 PST check (23:40 EST).** Nothing to repair. wnoxc timing: 126 tasks COMPLETED today, 2 running, 1 pending;
  3 more pending tasks were cancelled at 0 s (the same pattern as last hour; progress goes on, so the next check reads who
  cancels them). Natural step 5 waits for wnoxc. part_b 20 of 1,382.
- **12-17 19:40 PST check (22:40 EST).** No failed job of mine to repair: one part_b shard was preempted (Slurm requeued it)
  and two pending wnoxc timing tasks were cancelled before they started (0 s; wnoxc is the fork's wave, its driver submits
  again what is missing). wnoxc timing: 110 tasks COMPLETED today, 4 running, 1 pending. Natural step 5 still waits for wnoxc.
  part_b 16 of 1,382.
- **12-17 18:40 PST check (21:40 EST).** Nothing failed since 20:40 EST. Natural: wnat2 setup check 11540604 COMPLETED,
  SETUP_OK; step 5 waits for wnoxc (its driver runs every 15 min again; 3 timing tasks pending, cluster busy). part_b 15 of
  1,382 shards, 0 given up; it waits for room (cap 4) behind the consensus jobs, so at this rate it takes days.
- **12-17 17:43 PST check (20:43 EST).** Nothing failed since 20:40 EST. Natural: the 20:40 EST pass found no wnoxc job in
  the queue (its driver had died) and ran step 4, `final.sh wnat2 setup` (check job 11540604; setup only). Step 5, the start
  of wnat2's final stage, waits while `v6_drive_wnoxc` is queued, so the two waves do not run at once. wnoxc: the restarted
  driver ran (11540634), next run 11540643; 1 timing task pending. part_b 9 of 1,382 shards, 0 given up. Phase 1 on hold.
- **12-17 ~17:30 PST: natural is a pure baseline; no silence step; renamed v6f5sNsil -> v6f5sNatCp.** Haoling: natural =
  future-consensus timing + (1) the last speech clip padded to 960 ms + (2) every sentence finished at its full stop, "其他的东西、
  我们之前的一些 ablation version 都不要加太多东西"; "Turn it off" (the 30 % move), then "这个2个静音块也去掉, 不要加静音!". So the arm
  and its word-align / Hibiki baselines have no silent chunk after the speech (no add_silence.py); the recipe is NoXCp's on
  natural rows. Changed in `natural_arm_20261217/` (nat2_filter.sbatch, build_baselines_NatCp.sbatch, arm files, the renamed
  scripts, PLAN.md section "Change 2026-12-17 ~17:30 PST"); nothing was built under the old name. Review GO (fixes applied:
  README restart steps, two redundant checks dropped). Installed on BABEL 20:43 EST with the driver pass held: nat2_drive.sh
  616814c0, nat2_filter.sbatch e601fb6d, build_baselines_NatCp.sbatch d85727bf; old files in superseded_nsil_20261217/.
- **12-17 17:30 PST check (20:30 EST).** wnoxc (NoXCp timing): driver run 11540028 FAILED in 0 s on babel-w9-26 (~20:06 EST),
  so the wnoxc driver chain ended; 1 timing task running, 1 pending. Fix: final_drive.sh's own job options now exclude
  babel-w9-26 (review GO); installed 20:42 EST (md5 89afb7cc; old file kept as final_drive.sh.before_w926_20261217) and
  `final_drive.sh wnoxc start`: driver 11540634 pending with ExcNodeList=babel-w9-26. Natural waits at step 4 (wnoxc tasks queued). part_b
  9 of 1,382 shards complete, 0 given up. Phase 1 on hold, nothing failed. de/ja held.
- **12-17 17:20 PST: Sonnet screen on part_a done ($10.84 at API list prices; used the Claude plan's quota, no dollars).**
  - 1,430 rows / 2,102 items. Passed: far 70 of 158, far (7) 17 of 31, middle 289 of 641, near 249 of a 600-row sample.
  - Selected after the screen's own gap, one row per sentence, at most 2 per word: **far 29, middle 177, near 60**.
  - Far shrinks because the screen's settling word often comes earlier than detection's settled chunk.
  - Projection with part_b: about 280 far rows before the blind readers, below the 345 planned; middle and near are
    covered.
  - Details: `TSC/test_topup_20261216/README.md`, "part_a Sonnet screen". Next: two blind readers on the 266 selected
    rows.
- **12-17 16:40 PST check (19:40 EST).**
  - part_b runs: 1,382 shards, 4 complete, 3 running, 1 queued.
  - The Sonnet screen on part_a started on the Mac (`test_topup_20261216/part_a_screen/`).
    - Fetched from /data: `candidates.tsv` (md5 c16cf25d) and `list_settled.tsv` (md5 5b6d7516).
    - `screen_subset.py` (review GO) picked 1,430 of the 5,298 rows: every far (158), far (7) (31) and middle (641) row,
      plus 600 near rows (seed 20261217).
    - `make_screen.py` made 2,102 items (one per other reading) in 43 batches. The screen is the one calibrated on 12-16
      (Sonnet 5.5, effort high); expected cost ~$10.
  - wnoxc: timing tasks up to #102 have been submitted; only 1 is running, the rest wait on cluster Priority. Natural waits.
  - No failures.
- **12-17 15:40 PST check (18:40 EST): scan part_a DONE; part_b started.**
  - part_a candidates (5,000 sentences; gap in 1,000 ms trajectory chunks):
    - near: 4,468 words in 3,296 sentences;
    - middle: 641 words in 620 sentences;
    - far: 158 words in 151 sentences;
    - far (7): 31 words in 31 sentences.
  - Not candidates: 1,320 never settled, 463 more than once in the sentence, 108 gap 0, 51 gap 8 or more. Details are in
    `trunc_sentence_check_20261215/test_topup_20261216/README.md`, "part_a candidates".
  - part_b started: 44,212 sentences, ~310 GPU-h, driver 11539552. It runs with queue_cap 4 at --nice 2000, so the
    consensus timing waves keep their GPUs.
  - Next: the Sonnet screen (reviewed and calibrated 12-16) on part_a's far, far (7) and middle rows, plus a seeded sample
    of near. That needs candidates.tsv fetched from /data at the next ssh.
  - wnoxc timing continues (4 running, 4 pending); natural waits. No failures.
- **12-17 ~14:45 PST: Usil-Pad + baselines-pad approved, queued after natural.** Haoling: "可以跑，但是先不着急 … 先把 natural 给跑了，然后再跑别的". It starts once the natural arm and its baselines are trained and evaluated (RUN_BOARD, TODO for Haoling). **Superseded
  (note 2026-12-20):** at 21:50 PST the same day Haoling said "不做 Usil-Pad" (see the 21:50 PST entry above; RUN_BOARD line 6786).
- **12-17 14:40 PST check (17:40 EST).**
  - Scan part_a: all 157 shards complete, none given up. The merge job 11538730 was submitted at 17:24 EST and has left
    the queue. The next driver run, 11538731, writes candidates.txt and prints DONE.
  - At the next check, if part_a says DONE: its counts go into the README and here, and part_b starts (44,212 sentences,
    ~310 GPU-h). part_b runs with queue_cap 4 and --nice, so the consensus timing waves keep their GPUs.
  - wnoxc: timing continues (3 running, 5 pending). Shard 149 of part_a hit its 25-min limit once; it completed on retry.
  - Natural at step 4, waiting behind wnoxc.
- **12-17 13:40 PST check (16:40 EST).**
  - Scan part_a: 154 of 157 shards complete; 2 tasks queued and 1 waiting for the driver.
  - babel-x5-32 may be a second bad node. Since 15:40 EST, 3 wnoxc timing tasks failed there in 11-34 s, and so did 1 scan
    task (14 s); 2 scan tasks also failed there at 01:33-01:35 EST. It is not in the 17-node exclude list.
    - The fork running wnoxc confirmed it (16:41 EST): the .err files say only "qwen38 launcher exited". Slurm drained
      the node itself at 16:34 EST (reboot: GPU count mismatch), and another user's job failed there too. The fork
      added babel-x5-32 to wnoxc's fs_decode exclude line.
    - The scan's lists are left as they are: the node takes no jobs while drained, and only 3 shards remain.
  - wnoxc timing, per the fork: 48 tasks done, ~9 per hour, so it should end ~05:00 EST 12-18. Natural step 4 starts
    after that, by itself.
    - babel-w9-24 (one failure last hour) had no further failures.
  - Natural at step 4, waiting behind wnoxc (4 timing tasks running, 1 pending).
- **12-17 12:40 PST check (15:40 EST).**
  - Scan part_a runs again: 145 of 157 shards complete (129 at 11:40). 3 shards are running, 4 queued, and 5 not yet
    submitted. One shard (139) failed at its 25-minute limit and was resubmitted by the driver; it resumes.
  - wnoxc: timing continues (2 running, 2 pending). One task failed in 1 s on babel-w9-24 (one case; watching whether
    that node is turning bad as well); final.sh retries it.
  - Natural at step 4, waiting behind wnoxc.
  - No other failures.
- **12-17 11:40 PST check (14:40 EST).**
  - Scan part_a restarted. `detect_drive.sh` (md5 c7a8d156) now keeps babel-w9-26 out of the driver's own jobs, the
    detection array (the job file's 17-node list plus w9-26) and the merge job. The review found one gap (the merge) and
    it was fixed. The BABEL copy was checked against the reviewed before-copy, then replaced. Driver 11537350 is pending
    (Priority); 129 of 157 shards are complete.
  - Natural at step 4, waiting behind wnoxc (3 timing tasks running, 3 pending).
  - No new failures; no attempts on babel-w9-26 since 11:40 EST.
- **12-17 10:40 PST check (13:40 EST).**
  - Scan part_a stopped. The driver's successor run 11535658 FAILED in 0 s on babel-w9-26 at 11:30 EST, and nothing is
    queued since. Still 129 of 157 shards complete.
  - Fix: `detect_drive.sh` adds babel-w9-26 to the driver's own jobs and to the detection array's `--exclude` (the job
    file's list plus the node; the job file itself is unchanged). A review runs first; then the install and
    `detect_drive.sh part_a start`, at the next ssh (~11:10 PST).
  - Natural at step 4, waiting behind wnoxc.
  - wnoxc: only 2 timing tasks running, the rest pending on Priority (the cluster is busy).
  - No failures on babel-w9-26 since 11:40 EST.
- **12-17 10:05 PST check (13:05 EST).**
  - Natural, completion + pad installed on BABEL: 11 files (md5s in `natural_arm_20261217/run_manifest.txt`). Before the
    install the BABEL copies were the reviewed "before" versions, and no driver pass was running.
    - The wave table (`decode.tsv`) is done (11536062): WAVE_OK, 25,999 rows (1 without a usable sample). 15,275 rows have one sentence;
      of 10,724 multi-sentence rows, 923 had their reference merged into one piece.
    - Step 4 waits behind wnoxc (one final-stage wave at a time).
    - BABEL confirmed the agent's assumptions:
      - make_manifest_m1.py (md5 9385e5ed) writes no .rows.tsv;
      - a completion-timed record (wms1) has hold_across_sentences False and sentence_end_completion True;
      - the natural word times are `{id, audio_s, token_times: [[s, e], ...]}`.
  - NoX-Pad RESULTS.md reviewed: GO, 0 mismatches, reading fixes applied (`nox_pad_20261217/report_noxpad/RESULTS.md`).
  - wnoxc (fork's): timing runs; one task preempted (normal); no new failures on babel-w9-26 since its exclusion.
  - Scan part_a 129/157. Its driver's successor 11535658 is not in the queue and wrote no log; to check at 10:40.
  - Phase 1 on hold; wms1 waits on Haoling; de/ja held.
- **12-17 09:40 PST: NoX-Pad result, draw 1.** Source: `nox_pad_20261217/report_noxpad/*_print.txt`; RESULTS.md is being
  filled. The six analysis scripts ran with rc 0 after READY (121 files fetched).
  - End of speech, 720 primary items, NoX-Pad vs NoX:
    - not finished_0: 7.6 % vs 34.6 % (Usil 37.2 %, NoXsil 31.4 %);
    - not finished_1: 2.5 % vs 22.6 % (Usil 8.9 %);
    - no final mark 9 vs 119 items; truncated 1 vs 12; content not finished 10 vs 50;
    - end offset P95 960 vs 2880 ms.
    - All are "real" under the noise rule, with a proxy noise unit.
  - By zero fill: NoX was 20.9 points worse with >= 480 ms of zeros in the last chunk. NoX-Pad's gap is -6.7, and its
    >= 480 ms group is 1.3 %. So the short training last chunk was the cause of that gap.
  - By class, not finished_0: single 36.2 % -> 1.6 %; same-sentence 33.3 % -> 12.4 %. The first full stop inside an item is
    not earlier: same-sentence late -2.76 points, p .36. That is what completion (NoXCp) targets.
  - Gemma:
    - pooled clean 222 + GigaSpeech v3: +1.27 vs NoX (lower bound +0.34, holds); -0.24 vs Usil (holds); these are pooled with
      cross items (superseded by the no-cross rule of 2026-12-18). No-cross values (`nocross_20261218/RESULTS.md`): NoX-Pad
      - Usil -0.07 (lower bound -1.15, holds) on hard222 + GigaSpeech v3 (620 items); on the 720 single + same items NoX-Pad
      77.98 vs NoX 76.34 (+1.64) and vs Usil 77.91 (+0.08);
    - per set, pooled with cross items: hard222 77.33 (NoX 76.51, Usil 77.37), control 88.89 (86.64 / 87.91), gsv3mn 75.63
      (74.28 / 76.07), gsv3far 76.43 (74.75 / 76.44). No-cross, NoX-Pad (Usil): hard222 (218) 77.44 (77.41), control 88.89
      (87.91), gsv3mn (317) 75.34 (75.51), gsv3far (85) 76.41 (76.34);
    - talks: ACL +1.45 and RealSI +1.79 vs NoX; Simul-tst -0.80 vs Usil (-4.4 noise units).
  - Sense accuracy, GigaSpeech v3 single + same: guardrail FAILS. It is -0.032 vs NoX and vs Usil (lower bound -0.07); gsv3far
    0.476 vs NoX 0.554. hard222 sense is higher: 0.64 vs 0.608.
  - Latency:
    - speech-only YAAL vs NoX: +4 / -70 / -67 / -139 ms (holds);
    - vs Usil: +144 on hard222 and +201 on gsv3far (FAILS the +100 ms rule);
    - LongYAAL: ACL 1910 vs 1845, Simul-tst 1509 vs 1498, RealSI 1739 vs 1647 ms.
  - Plan rule: with a clear gain, Haoling decides on Usil-Pad and the baselines. Asked.
- **12-17 09:07 PST: NoX-Pad Gemma is complete; READY holds.**
  - Both judge jobs finished their judging: pad5s on babel-p5-24 at 11:17 EST, v3 on babel-q5-24 at 11:03 EST.
  - Slurm marked those attempts PREEMPTED anyway and requeued them. The requeues landed on babel-w9-26 and failed in 1 s.
  - Every NoX-Pad output has as many lines as its input: acl 468, control 100, hard222 222, realsi 346, tst 2853, gsv3far
    166, gsv3mn 402. summary.tsv has the 5 rows.
  - Next: `fetch_noxpad.sh` at ~09:37 PST, then the Mac analysis.
- **12-17 08:05 PST: NoXCp started.** Haoling OKed it at ~07:50 PST: "我们要做 noxpad 然后加句末补全, 看看效果, 可能需要重新 timing,
  没问题的". The forked session (local_b9eddd8c) owns it; design in `completion_retime_20261217/DESIGN.md`.
  - What it is: arm v6f5sNoXCp = NoX-Pad's lines with new targets. Wave wnoxc re-times the NoX rows with
    --hold-across-sentences off; the detection is reused.
  - Jobs: build_wave 11535578 -> wnoxc_chain 11535579, which runs setup and then final_drive.sh wnoxc. Queue cap 10 tasks
    (20 GPUs). About 159 timing tasks, ~160 GPU-h, 8-13 h (estimate).
  - wnoxc's final_out is a link to /data/group_data/li_lab/haolingp/v6_final_out_group/haolingp/wnoxc.
  - After FINAL_REPORT: `submit_arm.sh build`, which writes a target-timing profile vs NoX and is read before training. Then
    training + the NoX-Pad eval set. Eval system name `v6f5sNoXCp_consensus_ST`.
  - The natural wave wnat2 waits at its driver's step 4 while wnoxc's driver is queued. Natural stays on the old version
    (hold on, no completion).
- **12-17 07:40 PST check (10:40 EST).** No failures of ours.
  - One translation shard was preempted (11535222_117); the driver resubmits it.
  - NoX-Pad: every eval is scored; tst took 2:52.
    - The step-4 follow-ups were submitted at 10:40 EST: Gemma inputs 11535428 -> gemma_pad5s 11535429; v3 inputs
      11535430 -> gemma_v3 11535431; speech-only YAAL 11535432; read job 11535433; end_completion_diag 11535434.
    - Next: `report_noxpad/fetch_noxpad.sh` once `check_followups_noxpad.sh` prints READY, then the Mac analysis.
  - Natural translation: pass 5; 23 unfinished shards queued.
  - Scan part_a: 129/157. It waits for account room (71 jobs queued), behind the consensus jobs.
- **12-17 06:40 PST check (09:40 EST).** No failures.
  - NoX-Pad: every eval is scored except tst (final_tst running 2:10 of 4:30).
    - The step-4 report scripts (`nox_pad_20261217/report_noxpad/`; review GO, fixes applied) are copied to BABEL; the md5s
      match the Mac.
    - `submit_followups_noxpad.sh` was held by its guard ("NoX-Pad jobs still queued or running"). It runs at the next check
      after tst.
  - Natural translation is running. Some shards wait on the preempt GPU cap (QOSMaxGRESPerUser).
  - Scan part_a: 129/157 complete, 8 queued, 20 to submit.
- **12-17 05:40 PST check (08:40 EST).** No failures.
  - NoX-Pad evals:
    - Done: acl (32 min), realsi, hard, ctrl, GigaSpeech v3 mn + far inference. Their score jobs have left the queue.
    - tst is still running (1:09 of 4:30).
  - Natural arm select (08:15 EST) is done. Select md5 f4db4bd1; the reserve has 3,782 rows (`select/reserve_items.jsonl`).
    - Translation is running: 53 shards, array 11534653, preempt.

    | kind  | MFA passed       | kept   | reserve | median length | sentences (median) |
    |-------|------------------|--------|---------|---------------|--------------------|
    | long  | 16,414 of 20,000 | 14,000 | 2,414   | 15.0 s        | 2                  |
    | short | 13,368 of 15,000 | 12,000 | 1,368   | 6.5 s         | 1                  |

    Most MFA losses were "a word part not aligned": 3,454 long and 1,570 short rows.
  - Scan part_a: 123/157 shards complete, 34 to submit, 0 given up.
- **12-17 04:40 PST check (07:40 EST).** No failures.
  - NoX-Pad training 11533915 COMPLETED (54 min, babel-aa9-24). The eval waiter launched every step-4 eval at 07:21 EST: acl,
    tst, realsi, hard, ctrl, GigaSpeech v3 mn + far. acl and tst are running, the rest pending.
  - Natural arm: the cut 11534389 COMPLETED and cut 35,000 of 35,000 clips. MFA 11534412 is running on babel-n5-20, and
    select 11534413 waits on it. The driver is at step 1.
  - Scan part_a: 108/157 shards complete, 4 running, 48 to submit, 0 given up.
- **12-17 03:40 PST check (06:40 EST).**
  - NoX-Pad training 11533915 is RUNNING (babel-aa9-24, preempt; 13 min in at the check). Eval waiter 11533916 waits on it.
  - Natural arm: the cut 11533564 did not stop on the disk check. It failed on a bug in `nat2_audio.sbatch`: `df -P --output=...`
    is refused by GNU df ("options -P and --output are mutually exclusive"). Nothing was written. The fix is `df -k`, in review;
    after the GO the cut is resubmitted and the driver restarted.
  - 04:06 PST: fix GO; the cut was resubmitted as 11534389 (nat2_audio.sbatch sha256 08082867) and the driver restarted (pass 11534390).
  - Scan part_a resumed (`detect_drive.sh part_a start`, driver 11534251); the driver releases the 8 held tasks itself.
  - /data/user_data/haolingp: 711 GB and 1.49 B inodes free.
- **12-17 02:40 PST check (05:40 EST).**
  - The forked session's cleanup v2 (11533562) deleted 93 adapter folders. /data/user_data/haolingp now has 667 GB
    available, and df reports 1.49 B inodes free (it read 0 of 29.0 M before).
  - NoX-Pad training submitted: train 11533915 (pending, Priority), eval waiter 11533916 (afterok). This is NoX's sbatch
    line with the NoX-Pad manifest (md5 093fe3a7).
  - Natural arm: the draw is done, 11533527, 2:52. It has 35,000 items: 20,000 long rows (11,335 recordings, median 16.0 s,
    44 words) and 15,000 short rows (9,177 recordings, median 6.6 s, 20 words), md5 d1e16da2. No recording is in both
    kinds. The cut job 11533564 failed after 6 s at 04:47 EST, two minutes before the cleanup ended, so the cause is
    probably the disk check. The driver stopped at step 1. Next check: read the error, then resubmit the cut and restart
    the driver.
- **12-17 01:40 PST check (04:40 EST).** No new failures.
  - NoX-Pad build 11533215 COMPLETED (8:50). Manifest `.../gigaspeech/v6/train_s_zh-v6f5sNoXpad-consensus-ST.jsonl`, 12,705
    rows, md5 093fe3a73d8c6f7d9c87594a85b25496.
    - Token check on every line: the last span has 12 audio tokens. No line goes over max_length 2048 in either file.
    - On 423 rows compared with NoX (24 from step 1 + 400 drawn), every other span, the text, the labels and the loss_scale
      are unchanged.
    - In that sample, NoX's last chunk had 1-12 tokens (12 in 98 of 423 rows).
  - NoX-Pad training is still blocked. /data/user_data/haolingp: 0 bytes and 0 of 29.0M inodes free.
    - NoX's checkpoint folder is 183 files, so the training gate was lowered from 200k inodes to 5,000 (in review).
    - The forked session's cleanup v2 (~01:47 PST) frees ~1.5 TB but only ~15-20k inodes. Its inode census 11533378 is
      running.
  - Natural arm v6f5sNsil (first named v6f5sGsil; later renamed v6f5sNatCp, see the 12-17 ~17:30 PST entry) started: draw 11533527 and driver pass 11533528, both pending on lilab. Its cut needs 60 GB and
    300k inodes on /data/user_data, so it will stop there until more inodes are freed; that is Haoling's call.
  - Phase 1 on hold; scan part_a paused (quota); de/ja held.
- **12-17 00:53 PST check (03:53 EST).** No new failures since the 23:52 check. The only new ended jobs belong to the forks:
  their v7c_write was cancelled by its owner, and disk_cleanup 11533053 stopped at its own gate and deleted nothing.
  - NoX-Pad build 11533215 passed the data checks on all 12,705 rows. 9,908 last clips (78.0 %) were padded, and 2,797
    rows are byte for byte NoX's. Every last clip is 15,360 samples, the original samples are unchanged, the pad is all
    zeros, and the turns and targets are NoX's. The token check over every row is running.
  - Phase 1: every eval is in, for 44 systems in the four eval folders; still on hold. Scan part_a stays paused (quota),
    101 / 157. de/ja held.
- **12-17 00:50 PST (03:50 EST): NoX-Pad started; natural arm kept on the old version.**
  - Haoling paused the completion + pad decision she gave the natural-arm fork at 00:24 PST (her pasted plan came at 00:31) and pasted a NoX-Pad plan written with Codex. NoX-Pad is NoX with one
    change: the last speech clip of every row is zero-padded to 960 ms (15,360 samples), as inference already does.
    Folder `nox_pad_20261217/` (README.md).
  - Step 1, done: with the real ms-swift template, a 160 / 320 / 480 / 640 / 800 ms last clip gives 2 / 4 / 6 / 8 / 10 audio
    tokens in training and 12 once padded. Training never pads on its own. 78 % of NoX rows end on a short clip.
    So the train-inference mismatch is real.
  - Build + token check: job 11533215 (lilab CPU), writing to group_data only. The training waits until /data/user_data has
    150 GB and 200k inodes free; nothing is deleted to make room.
  - Natural arm `v6f5sNsil` (`natural_arm_20261217/`): Haoling, "3个natural的训练, 就按照老的版本继续跑, 不用改". So it uses
    Usil's timing and the unpadded last clip, for consensus, word-align and Hibiki alike. **Superseded (note 2026-12-20):**
    on 12-17 ~17:30 PST the arm was renamed v6f5sNatCp and rebuilt with sentence-end completion, a padded last clip and no
    silence. Two review agents are running;
    nothing is submitted yet, and it also needs /data/user_data room.
- **23:52 PST check (02:52 EST).** No new failures since the pause (the last part_a failure ended 02:03 EST).
  - Scan part_a stays paused: 101 of 157 shards complete, 8 tasks held, driver stopped.
  - The /data quota is still the blocker. Deleting anything waits for Haoling.
  - Forked session's v7c writer test: 1 task running; it cancelled task 0 itself.
  - NoX relabel finished on the Mac: `data_audit_20261216/relabel/nox_labels_v1.tsv`, 12,653 of 12,705 rows.
  - de/ja still held.
- **23:12 PST: scan part_a paused for the full /data quota.**
  - What happened: `/data/user_data/haolingp` is at its 11 TB quota (EDQUOT). The natural-arm session saw df at 100 % at
    23:08 PST.
  - Every part_a detection failure since 01:08 EST is `Disk quota exceeded`: the vLLM serve log or the output file could
    not be written. So the "bad node" reading of the 22:40 check was wrong, and no node exclusion was applied.
  - Actions (`test_topup_20261216/ops/hold_scan_quota_2320.sh` + `diag_detect_fail_2310.sh`, two reviews; output in
    `ops/hold_2312_output.txt`):
    - the part_a driver was stopped;
    - the 8 pending tasks are held;
    - most submissions spent by any shard: 3 of 8.
  - Resume once space is freed: `bash detect_drive.sh part_a start`. It releases the held tasks itself.
  - What uses the space (from the natural-arm session): `ckpts/infinisst-omni` holds 8.0 TB. Of that, 7.24 TB are -hf
    exports and 1.51 TB are Megatron checkpoints. What to delete is Haoling's decision; nothing was deleted.
- **22:40 PST check (01:40 EST).** Scan part_a: 101 of 157 shards complete (+2), 8 queued, 51 to submit, none given up.
  - Six part_a detection tasks FAILED this hour:
    - in 1-32 s on babel-u9-24 (84, 98, 104) and babel-x5-32 (97, 105);
    - after 14 min on babel-n9-32 (102).
  - The driver resubmits a failed shard itself, up to 8 submissions. A one-off diagnosis that also keeps the queued tasks
    off the two nodes (`test_topup_20261216/ops/diag_detect_fail_2310.sh`) is in review and runs about 23:10 PST.
  - Forked sessions: two FAILED lilab jobs on babel-n5-20 (ta12k_post 11532258, bash 11532225) were reported to the
    natural-arm session, not touched. v6nat_drive 11532232 waits on BeginTime. v7t_write task 2 was cancelled by its owner.
  - Label correction: 167 of 255 screen batches answered, $46.46 so far.
  - de/ja still held.
- **21:40 PST check (00:40 EST).** No failures, no repairs.
  - Scan part_a: 99 of 157 shards complete (+3 in the hour), 7 queued on preempt in Priority, 53 to submit. The driver
    submitted shard 104 as 11531920; next driver 11531921.
  - The natural arm's select job (v6nat_select 11531472, forked session) left the queue with no failure.
  - The forked session's writer tests are running: the draft arm (v7t_write 11531597) and the revised arm (v7b_write
    11531875_[0-3]), each followed by an items job on lilab. `data_audit_20261216/PLAN.md` "Ownership" has the details.
  - Label correction: the unchanged Sonnet screen is running on the Mac over all 12,705 NoX rows
    (`data_audit_20261216/relabel/run_full/`).
  - de/ja still held.
- **20:40 PST check (23:40 EST).** No failures, no repairs.
  - The draw-2 `end_completion_diag.py` job 11531015 left the queue with no failure. Phase 1 stays on hold, so its
    output is not written up.
  - Scan part_a: 96 of 157 shards complete (+1 in the hour), 8 queued on preempt in Priority, 55 to submit; next driver
    11531567. The tasks are not moved to lilab: the only usable lilab node (babel-n5-20) serves the forked session's
    natural GigaSpeech arm v6f5sGsil (`natural_arm_20261216/PLAN.md`; its v6nat_select waits on a dependency; Gsil was the
    first, wrong-design draft, replaced by v6f5sNsil and then v6f5sNatCp on 12-17), and
    consensus work comes first.
  - The forked sessions own their own jobs: v6f5sGsil, and the ~100-request v7 writer test
    (`data_audit_20261216/PLAN.md`, "Ownership"). de/ja still held.
- **19:40 PST check (22:40 EST).** No failures, no repairs.
  - Draw 2 is scored: both hard-set inferences ran (A's 11529523_1 on babel-p5-32, B's 11529964_1 on babel-s5-28) and
    their scores 11529525 / 11529965 completed. The check script then started the draw-2 run of
    `end_completion_diag.py` (unchanged, sha256 6b55f8e4253de928) on every system: job 11531015, draw-1 output kept
    in `phase1_out_draw1/`. Phase 1 is on hold since ~19:05 PST (Haoling: understand the training data first), so the
    draw-2 numbers wait in `phase1_out/` and are not written up yet.
  - Scan part_a: 95 of 157 shards complete, 8 queued, 55 to submit; next driver 11530964. de/ja still held.
- **18:40 PST check (21:40 EST).** No failures, no repairs.
  - A's draw-2 hard-set inference (11529523_1), restarted on babel-t5-24 at 20:31 EST, was preempted again. A's and
    B's (11529964_1) both wait in the preempt queue (Priority); like draw 1 they need two L40S on one node. Moving them
    to lilab's A6000s would put a GPU change into the draw gap, so they stay. The scan's shards already run at nice
    2000, behind these evals. The draw-2 run of `end_completion_diag.py` still waits on both scores.
  - Scan part_a: 90 of 157 shards complete, 7 queued; next driver 11530635. de/ja still held.
- **17:33 PST check (20:33 EST).** No failures, no repairs.
  - Both draw-2 hard-set inferences were preempted from babel-n9-32. A's (11529523_1) restarted on babel-t5-24; B's
    (11529964_1) waits in the preempt queue. Their scores wait, so the draw-2 run of `end_completion_diag.py` has not
    started. The check script starts it only when both scores are done, every file it reads is there (three draw-2
    systems per set) and the diagnostic is unchanged (sha256 6b55f8e4253de928); it keeps draw 1 as `phase1_out_draw1/`.
  - Scan part_a: 83 of 157 shards complete. de/ja still held.
- **16:47 PST check (19:47 EST).** No failures, no repairs.
  - Draw 2: A's v3 mn score 11529542 finished, so control and v3 mn + far are scored for A, B and T, plus T's hard set.
    A's and B's hard sets were decoding (11529523_1, 11529964_1); their scores 11529525 / 11529965 wait on them.
  - B's rows checked on BABEL (closes the row-level check of the local rebuild): `train_s_zh-v6f5sSwapX-consensus-ST.jsonl.rows.tsv`
    has 8,312 single, 2,046 same-sentence multi and 2,347 cross rows. The sha256 of the sorted cross ids (LF-joined, no
    final LF) is 45d6b853...56fa, the same as the local rebuild of `select_rows.py`'s draw.
  - Scan part_a: 75 of 157 shards complete; shard 71 was preempted and requeued itself; next driver 11530114. de/ja still
    held.
- **16:10 PST check (19:10 EST).**
  - Draw-2 SwapX hard repaired. 11529529_1 had failed at vLLM start-up on babel-p9-24 (engine core init, NCCL, 3 tries).
    Its marker was renamed `.infer_11529529_failed_p9-24`, and `launch_final_960.sh` ran again from a lilab srun: infer
    11529964 (babel-p9-24 added to its ExcNodeList), score 11529965. Logged in `TSC/phase1_20261216/run_manifest.txt` (BABEL).
  - The rest of draw 2: control and v3 far scored for A, B and T; v3 mn scored for B and T, A's score 11529542 running;
    T's hard set scored; A's hard set 11529523_1 pending (Priority) with its score 11529525.
  - ms1c_filter 11529876 stopped before its draw: 1,943 of 4,998 rows pass, fewer than 2,500 (section 4). Waits on Haoling.
  - Draw 1 fetched (170 files, tar md5 33b994cc) and the three result scripts run (exit 0, T / Usil checks pass):
    `TSC/phase1_20261216/PHASE1_RESULTS.md`.
  - Scan part_a: 66 of 157 shards complete, 7 more submitted (11529939), next driver 11529940. de/ja still held.
- **~06:10: both lilab nodes (babel-n5-20, babel-w9-28) are draining.** The pending CPU jobs were moved in place to
  preempt / preempt_qos with one GPU each: follow-up inputs 11529233 / 11529235, YAAL 11529237, diagnostic 11529239,
  ms1c_filter 11529240, draw2_launch 11529250. Until lilab returns, /data reads need a preempt job, not a lilab srun.
- Follow-up scripts are ready in `TSC/phase1_20261216/report_phase1/` (written 2026-12-16 ~02:00, review GO; the YAAL limit was raised to 10 min). They are
  name-only copies of the Usil-xl chain for the four arms: Gemma on the 5 s sets, the talks and v3; speech-only YAAL; the read
  job with clean-222 scoring. Run `submit_followups_phase1.sh` once every eval of all four arms is scored.
- After the evals: Gemma first, speech-only YAAL, and `end_completion_diag.py`. Every sentence-set number is split by item
  class (DESIGN s.3). Decision table: DESIGN s.5.
- **Phase-1 results, draw 1, revision 2 (`TSC/phase1_20261216/PHASE1_RESULTS.md`, 2026-12-16).** Revision 1 was checked
  by three independent passes. The new `secondary_phase1.py` had two review rounds. Revision 2 had a final check (3 number
  errors and about a dozen over-strong readings, all fixed) and a re-check of those fixes (one more double rounding, one
  noise limit, a few over-strong readings and the missing hard222 COMET-22 SD / CV, all fixed). Draw 2 (the noise unit) is
  not scored yet, so no s.5 verdict is final; every gap below is draw 1. **Outcome (added 2026-12-20):** draw 2 was scored
  the same evening (12-16 22:40 EST, diag job 11531015) but its gate was never run, because phase 1 went on hold at
  ~19:05 PST; every gap below stays draw 1 and the noise unit for arms without a draw 2 is still open.
  - Taking cross rows out does not make the model finish. Pooled on the 720 single + same-sentence items, A (NoX) and
    B (SwapX) leave about the same share unfinished (22.6 vs 22.5 %, p 1.0); equality is not shown either. By class
    they split: A worse on single-sentence items (+6.9 points, p .017) and better on same-sentence ones (-5.2, p .031). Class
    and set coincide (single = clean 222 + control, same = GigaSpeech v3), so this may come from the sets.
  - A lacks the final mark more (+3.5, p .025). B writes content late, in the pad, more (B's 74 content-not-finished items
    are 7 truncated + 67 late; A's 50 are 12 + 38). This is s.5's "finished_1 and no final mark disagree" row: the hand
    read says why.
  - Inside items, A writes the first full stop late more often than B (+10.4 points, p < .001) and T (+11.9, p < .001).
    Joined sentences can count as late (the converse of s.3's split caveat). A writes fewer (but some) full stops than
    the reference more often than both (94 of 380 items; B 73, T 70), so joined sentences may add to its lateness against
    both. On items where both outputs have exactly the reference's count, A - T holds (+10.4, p .024) and A - B is not
    shown (+5.1, p .31; its CI still contains the full-set +10.4).
  - A and B are not shown to differ from U (A - U +0.4, p .87; B - U +0.3, p .94), and equality is not shown either (CIs
    wider than +-2). T finishes better than all three (A - T +5.8, p .001; T - U -5.4, p .003, draw 1 only). T is a seeded
    12,000-row subset of U; with one training seed per arm, size, row draw and training noise cannot be told apart. s.5 has no row for this case, so phase 2 step 1 is Haoling's call, not an s.5 next step.
  - Silence stays once the gate is applied: A + silence -13.2 points against A. Zeros with nothing moved (A + sil0) are
    not better than A (+6.4 pooled; the sign flips on control), so the moved last target does the work, as Ssil0 showed in
    phase 0.
  - A + silence does not replace Usil. No difference is shown on finishing (+0.6, p .77; equality is not shown either), and
    it fails the Gemma, sense and GigaSpeech v3 far YAAL guardrails. Usil stays the main system. **Superseded (note
  2026-12-20):** this is the 12-16 reading. Main system: Usil, tentatively (Haoling 2026-12-14); NoX-Pad has been the open
  alternative since 2026-12-17 (see "Current state").
  - Still to come:
    - the draw-2 gate, for the primary and for the secondaries (`secondary_phase1.py` needs the per-measure draw gap); draw 2 is
      scored since 12-16 22:40 EST, the gate is not run;
    - the noise unit of the arms without a draw 2 (Haoling);
    - the hand read of 30 no-final-mark outputs per arm.

## 4. Natural long rows, wave wms1 (`TSC/long_rows_20261215/README.md`)
- 4,998 natural GigaSpeech rows (3+ sentences, 15-29.5 s) from Siqi's `train_xl_case_sent_robust-1000ms_asr-filtered.tsv`.
- They are re-timed with sentence-end completion on and the hold flag off (`start_wms1c.sh`). Detection 157/157 and the
  merge (4,998 rows) are done. Timing stood at 11 of 63 tasks on 2026-12-16 00:16. The queue cap was raised from 4 to 8 at
  00:58 (Haoling).
- Filter `ms1c_filter.sbatch` (reviewed). Rules in first-failure order:
  1. timing rules;
  2. sentence end not a unit end (511 one-unit rows + `done=False` rows);
  3. cross sentence (`cross_rows.py`: 1,218 rows);
  4. test overlap;
  5. **same audio as one of the 6,000 real-speech training rows of zh_f5sH**;
  6. filter D;
  7. ST silence.
  Then a seeded draw of 2,500 rows makes release `zh_ms1c`.
- Same-audio rule (Haoling 2026-12-15: "只去同一段音频", not the whole recording; `speech_overlap.py`, two reviews GO):
  - Speech spans come from the waves' item files (3,236 by row id, 2,764 by orig_rid).
  - A row counts as same audio if it is on the same recording with the clips overlapping in time (CUT_PAD 0.4 s), or it
    shares text with a speech row (a 5+ word sentence or an 8-word piece).
  - 61 rows match. 39 of them are among the 3,411 rows left after rules 2 and 3, which leaves 3,372; about 2,700 are
    expected after the timing rules.
- If fewer than 2,500 rows pass: ask Haoling (take all passing rows, or top up with a second wave).
- **Timing finished 2026-12-16 05:02** (`~/v6_final/wms1/FINAL_REPORT.txt`): 4,998 of 4,998 rows have a detection answer
  and a timing result; 92.7 GPU-h; 256 attempts, 45 preempted; nothing given up. `ms1c_filter.sbatch` (md5 ffe857ac136a, the
  reviewed version) runs as job 11529240.
- **Filter result (2026-12-16 18:40 EST, job 11529876, after the md5-gate fix): 1,943 of 4,998 rows pass, so the job
  stopped before the draw** (2,500 needed). Nothing released.
  - Gates passed: all 4,998 timing records complete at sentence ends; word-align covers every row; 0 rows share text or a
    recording with the 890 test items or arm H's signature.
  - Left out, by first failing filter: timing rules 1,894 (reference 1,154, late 627, both 113); cross sentence 610; sentence
    end not a unit end 337; ST silence of 6+ chunks 192; same audio as a speech row 22.
  - The timing rules fail 37.9 % of rows, where the forecast assumed about 20 %; that is the shortfall.
  - Open for Haoling: top up with wms2 (about 1,450 new rows for the missing 557 at this pass rate, about 27 GPU-h of timing),
    release the 1,943 rows, or change a filter.

## 5. GigaSpeech test set: split by class, and the top-up
**Split** (`TSC/test_topup_20261216/split_testset.py`, rule of `TSC/assembly_census.py`). The frozen v3 folders and their
audio stay as they are. Every system decodes the whole set, and scoring reads the class lists.

| v3 | near | middle | far |
|---|---|---|---|
| same sentence (main; 3 of these are single-sentence clips) | 181 | 136 | 85 |
| cross sentence (ablation folder) | 18 | 67 | 81 |

Almost every v3 clip runs on to the sentence after the cue's sentence (the miner's cut rule), so a "same sentence" item is
still a multi-sentence clip. Clean 222: 215 single, 3 same, 4 cross. Control 100: all single.
Output folder: `/data/user_data/haolingp/data_synthesis/hard_ambiguity_dataset/test/gsv3_by_class_20261216/`, with
`same_sentence/`, `cross_sentence/`, `ids.tsv`, `counts.txt`, `SHA256SUMS` and a README. It was written on 2026-12-16 at 01:39
(review GO, two small fixes applied), and `test/README.txt` gained one line pointing to it.

**Top-up** to about 200 same-sentence items per bucket (+20 near, +65 middle, +115 far):
- The lexicon miner of v3 is used up for far: 16.56 M uses judged, and round 3 gave 1 far item
  (`gigaspeech_hard_v3_20261201/README.md`).
- Siqi's long table is the same GigaSpeech XL audio and the same sentences; only the windows differ. A correction on
  2026-12-16: mining "the long table" gives no new sentences by itself.
- Haoling 2026-12-16: drop the lexicon. Run our detection step (Qwen3.8, code_v31: ambiguous words, heard chunk, settled
  chunk) on single sentences, then filter with Claude Sonnet. The word and its cue must be in one sentence. Scan a tenth
  first ("要不做1/10 看看").
- Quarter-0 census (`sentence_pool_census.py`): 117,017 sentences long enough for far.
- Tenth (`make_sentences.py`, recordings with md5 % 10 == 0, training and test recordings left out):
  - 47,042 rows give 117,676 sentences, of which 49,212 span 5 or more chunks (median 8 chunks), from 2,147 recordings.
  - Part a = the first 5,000 sentences after a seeded shuffle; part b = the other 44,212.
  - After the review fixes the script was run again (job 11528289), and all three output files are byte-identical.
  - Each detection row holds one sentence only, so every settled chunk is in the word's sentence.
- Cost: about 7 GPU-hours per 1,000 rows (thinking dominates), so part a ≈ 35 GPU-h and the whole tenth ≈ 340 GPU-h.
- Review round 1: GO with changes, all applied.
  - The settled chunk must lie inside the sentence.
  - The word must occur once as whole words, and its heard chunk is recomputed from that occurrence.
  - Failed sbatch calls are retried, held tasks are released, the merge is tracked by job id, the plan is frozen.
  - Nice is 2000.
  BABEL's MaxArraySize is 10000, so part b's ~1,400 shards fit.
- Review round 2: GO with changes, all applied 2026-12-16 ~02:20.
  - Words are matched with the detection's own token rule (`locate()` in ambiguity_list.py: exact whole-word matches,
    quotes and ’ handled, hyphenated words split), so a word is no longer dropped for its spelling.
  - candidates.txt counts not-found and repeated words separately.
  - The driver handles failed squeue / sbatch calls (with a 60 s timeout), a merge that ends without MERGE_OK, and a held
    driver run.
  - The driver's first run (01:40) found 157 shards and queued 6.
  - 02:40: 5 of 157 shards complete after the first hour; the queue cap was raised from 6 to 8.
  - 03:40: 17 of 157 shards complete.
  - 04:40: 30 of 157 shards complete.
  - 05:40: 40 of 157 shards complete (14-20 min per task).
- **Part a started 2026-12-16 ~01:40** (driver 11528304, queue cap 6).
- Driver `detect_drive.sh`: uses wms1's detection and merge job files unchanged; job names `tt_*`, so wms1's queue cap is
  not used up; nice 100, so consensus jobs go first. Then `candidates.py` (gap = settled - heard; near 1-2, middle 3-4,
  far 5-6, plus 7 because the gap is measured again on our own 960 ms clip with MFA).
- **Sonnet screen, written during the maintenance (2026-12-16 ~13:30; `TSC/test_topup_20261216/README.md`, "Sonnet screen").**
  - Delta was checked first (Haoling: move the work to Delta?). It cannot help during the outage: every input (phase-1 outputs,
    the three draw-2 exports of 66 GB each, the scan's sentence table) is on BABEL and cannot be copied while BABEL is down;
    Delta holds only the base models, Gemma 4 and XCOMET. Part b's detection (~310 GPU-h) is also more than Delta's balance
    (192 h).
  - The screen asks v3's blind-reader questions word for word, but about the marked word's sentence only. It runs on the Mac
    with `claude -p --model sonnet` (Sonnet 5.5), and every answer file passes v3's `check_reading.py`.
  - Review GO with changes, all applied (~14:00): answers of two words of one sentence were mixed (the key now holds the word);
    the calibration read v3's 0-based `position` as 1-based; one row per sentence in the selection; model id, effort and
    settings pinned (project settings only: no user CLAUDE.md or hooks in the screen's context).
  - Calibration on v3's E set with the final settings (598 items, all past v2's Opus gate): it keeps 247 of v3's 261
    same-sentence items (95 %), with v3's exact settling word for 85 % of them, and drops 209 of the 337 others (62 %; 69 %
    of those v3 dropped for reasons other than timing). Cost $2.89. A first run with user settings gave 93 % and 66 %.
- **Checked on the NoX cue audit: it fails (2026-12-16 14:24-15:50; `nox_cue_audit_20261216/claude_review/screen_check/`).**
  Haoling's plan: the unchanged screen on the 136 rows both audits agree on (68 hard, 68 not hard), aligned to the 960 ms chunk
  ends; it passes with at least 90 % of the hard rows kept and 80 % of the not-hard rows filtered. Files and scoring were frozen
  before the first model call (`run_nox180/pre_registered/`).
  - Two draws: hard kept 54 and 52 of 68 (62 needed); not hard filtered 61 and 57 (55 needed). Cost $0.93 + $0.81.
  - Why (`FAILURE_ANALYSIS.md`, 11 agents plus a critic; every number re-derived):
    1. on 17 of the 68 hard rows the lexicon's gloss pair is not what the audits weighed: the live reading is neither gloss;
    2. where the pair does match (51 hard rows), it still misses 6 and 9: one-Chinese judgement in both directions, the
       UNCLEAR rule, later words used at the word, draw noise.
    Either part alone fails the bar, and no re-scoring of the saved answers passes both bars.
  - The v3 calibration could not show this: its truth came from readers with the same prompt and the same two glosses.
  - Proposed, not applied: ask for every reading still open at the chunk end with its Chinese; a cover-word Chinese test; a
    sealed prefix; then one check on 300 fresh NoX rows. Until then the screen should not be the only judge of new test items.
- Next steps (as planned on 12-16):
  1. Run the screen on part a's candidates (`make_screen.py candidates`, `run_screen.sh`, `score_screen.py`); waits on
     Haoling's call on the screen (section 7).
  2. Cut the clips, MFA, measure the gap again.
  3. Overlap rule against every training row (A, B, wms1).
  4. Add the passing items to `same_sentence/`.

  **Outcome (added 2026-12-20):** step 1 ran on 12-17 (1,430 rows / 2,102 items, $10.84; selected far 29 / middle 177 / near 60),
  then two blind Sonnet readers on the 266 selected rows on 12-18 (222 pass both; `test_topup_20261216/README.md`). Steps 2-4
  are still to do after the Opus passes. On 12-20 a new near gap-2 screen started on part_a (711 rows / 1,015 items) for the
  gap-2 test rule (`gap2_main_20261220/README.md`).

## 6. Training-side cross rows
Usil holds 5,295 cross-sentence rows (3,270 synthesized, 2,025 speech; `TSC/usil_rows.tsv`: cue_sentence > word_sentence).
They stay in the Usil release, and arm B uses 2,347 of them. Nothing is deleted. The id list is
`TSC/usil_cross_rows_20261216.tsv`. wms1's 1,218 cross rows stay in the wave's output; `ms1c_filter.sbatch` lists them
under their first-failure reason.

**Sonnet screen of every cross row (2026-12-19, `data_audit_20261216/cross_screen_20261219/README.md`).** Haoling asked
(12-19 ~00:05 PST) for the same "is it really hard" screen on the cross rows. 9,498 rows: Usil synthesized 3,270, Usil speech
2,025, unused speech pool 2,959 (the pool screen of 12-18 skipped them), v7r synthesized 1,244 (no audio yet). The item is a
passage from the start of the word's sentence to the end of the cue's sentence (prompt = the same-sentence prompt with
"sentence" changed to "passage" only). Review GO; 212 Sonnet attempts, $53.27. A wait is "true cross" when the settling word
lies in a later sentence.

| source | rows | called wait | true cross | settled in own sentence |
|---|---:|---:|---:|---:|
| synthesized (Usil 3,270 + v7r 1,244) | 4,514 | 3,309 (73 %) | 3,094 | 215 |
| speech (Usil 2,025 + pool 2,959) | 4,984 | 1,354 (27 %) | 936 | 418 |
| all | 9,498 | 4,663 (49 %) | 4,030 | 633 |

Same-sentence rows under the same screen: synthesized 68 % wait, speech 36 %. True-cross waits by new bucket (near / middle /
far): Usil synthesized 547 / 875 / 839, Usil speech 109 / 173 / 110, pool 230 / 189 / 125; v7r after TTS. Labels:
`cross_labels_v1.tsv`. Cross stays an ablation only.

## 7. Open for Haoling (status 2026-12-20)

Still open:
- Phase-1 noise unit for checkpoints without a draw 2 (A + silence, A + silence nothing moved, Usil; NoX-Pad and NoXCp use the proxy unit). Option 1: the largest A / B / T gap (as coded now). Option 2: a draw 2 of A + silence and Usil as well. Details under Phase 0/1.
- wms1: fewer than 2,500 passing rows (1,943)?
- The end-of-source token (Siqi) is not built yet.
- Paper main system: Usil (tentative since 12-14) or NoX-Pad? (The new 12k set already uses the NoXCp timing recipe.)
- The 633 own-sentence cross-screen rows: decided 12-19 (cut to their sentence, go to the single-sentence pool); the cut is not done.
- The part_b test pick and the list of leftover rows for training; the speech scan for 思琦.

Resolved (original questions kept, with the outcome added 2026-12-20):
- Sonnet screen after the NoX check: revise it (fixes 1-4 of `screen_check/FAILURE_ANALYSIS.md`) and check it once on 300
  fresh NoX rows? Who reads those rows' truth is open: the blind Claude reread was stopped by safeguards on 2026-12-16, and Codex
  is the one independent reader so far. **Outcome:** not revised; Haoling accepted about 80 % hard among kept rows (12-16), and
  the unchanged screen then ran on the NoX rows, the unused speech pool, the cross rows, v7r, v7w and part_a.
- Phase 1 verdict, once the evals and Gemma are in (DESIGN s.5). **Outcome:** the draw-1 verdict is in `PHASE1_RESULTS.md`
  (12-16); phase 1 itself has been on hold since 12-16 19:05 PST.
- Whether to scan part b of the tenth: the plan is yes unless part a's yield is broken (her word: "1/10 继续做"). **Outcome:**
  part_b started 2026-12-17 15:40 PST; 746 of our shards + 407 of 882 of the other account's by 12-20 14:56 EST.
- Cross screen: 633 rows called wait settle inside the word's own sentence (their old cue lies in a later sentence). Cut them to that sentence and use them as same-sentence rows, or leave them in the cross ablation? **Outcome:** kept as hard and cut to their sentence (Haoling 12-19 ~12:10 PST; see above).

## Sources
- [[2026-12-data-composition-ablation]], [[2026-12-long-rows]], [[2026-12-baselines-on-v6]], [[ambiguity-data-synthesis]],
  [[timing-pipeline]], [[2026-11-test-sets-and-eval-rules]], [[gigaspeech]]
