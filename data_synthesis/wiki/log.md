# Wiki Log

Append-only. See [[WIKI.md]] for format.

## [2026-06-01] init | wiki bootstrapped
- added: [[future-sampling]], [[consensus-timing]], [[gigaspeech]], [[la-n-vs-wait-k]], [[comet-vs-bleu-ranking]]
- seeded from existing memory facts

## [2026-06-01] ingest | codes/gigaspeech (synthesis side)
- source: `../codes/gigaspeech/` (synthesis methods + pipeline), mapped via read-only scan
- added: [[synthesis-pipeline]], [[east]], [[salami]], [[thinking-policy]], [[majority-vote]], [[segale-alignment]], [[min-p-sampling]], [[metricx]], [[mfa]], [[vllm]]
- updated: [[future-sampling]] (b1/b2/final/thinking variants), [[consensus-timing]] (dualbase, token-id-level variants), [[gigaspeech]] (manifest + downstream links)
- contradictions: none

## [2026-06-01] ingest | scripts/ (training/inference/eval side)
- source: `scripts/` (train/infer/debug), mapped via read-only scan
- added: [[streaming-inference]], [[latency-quality-tradeoff]], [[checkpoint-evaluation]], [[east-prompt-handling]], [[dataset-conversion-pipeline]], [[megatron-swift]], [[simuleval]], [[qwen3-omni]], [[acl-6060]], [[infinisst-omni]]
- updated: [[la-n-vs-wait-k]] (trained LA_s/PA_s counterparts), [[comet-vs-bleu-ranking]] (eval pipeline links)
- contradictions: none

## [2026-06-01] ingest | ckpts/ (trained models + performance)
- source: `ckpts/infinisst-omni/` — 22 trained experiments + their `evaluation/.../scores.tsv` (deterministic bash extract, not transcribed)
- added: [[scoreboard]] (COMET/BLEU/chrF/LongYAAL for ~20 evaluated checkpoints across zh/ja/de × 4 seg)
- updated: [[infinisst-omni]] (ckpts layout + scoreboard link), [[checkpoint-evaluation]] (results location), [[comet-vs-bleu-ranking]] (live BLEU≠COMET example), raw/README (ckpts as referenced source)
- contradictions: none. Note: LA-40k-s and LA-40k-seg13 have no eval output at the standard path.

## [2026-06-07] ingest | Consensus "other approaches" — 5-axis vs soft-vote vs scaling vs futures=200
- source: trained ACL6060 en-zh eval of `consensus-{topk5, top5-axis5, top5-axis5-sv, fut100, fut100_n100}` ckpts; `scripts/train/convert2swift_consensus.py` (baseline provenance: futures200-segale qe3-lr-aligned-full → topk5)
- added: [[2026-06-consensus-axis5-vs-futures200]]
- updated: [[consensus-timing]], [[future-sampling]], [[scoreboard]], [[comet-vs-bleu-ranking]], [[min-p-sampling]], [[majority-vote]], [[latency-quality-tradeoff]], [[2026-06-consensus-post-edit-bleu]]; index.md Experiments section (also indexed the previously-unlisted post-edit page)
- contradictions: none. Finding: directed diversity (5-axis, 20 futures) is the consensus quality lever — beats 200 undirected futures; soft-vote (looser commit) and 100-future scaling both fail to help.

## [2026-06-20] ingest | Babel HPC Cluster (SLURM usage + job submission)
- source: https://wiki.babel.cs.cmu.edu/index.php/BABEL (user-pasted; SSO-gated) + live `sinfo`/`scontrol show partition`/`sacctmgr show qos`
- added: [[babel-cluster]] (partitions+MaxTime, QoS limits, GPU gres types, storage/quota, AutoFS gotcha, job-submission rules)
- updated: index.md (Entities/Tools); [[megatron-swift]], [[streaming-inference]], [[checkpoint-evaluation]], [[synthesis-pipeline]] (link [[babel-cluster]])
- contradictions: none. Motivated by two real mistakes this session — `--time=3d` on `general` (max 2d → PartitionTimeLimit stall) and preempt evictions breaking an afterok chain.

## [2026-06-27] ingest | new-asr regression + period-fix ablation
- source: ckpts `consensus-FULL40k-win3[-nopfix]`, `top5-axis5[-qwenasr[-fixed]]`; codes `period_fix_traj_nested.py`, `submit_J40k_post.sh`, `convert2swift_consensus.py`
- added: [[2026-06-qwenasr-asr-regression-periodfix]]
- updated: [[consensus-timing]], [[2026-06-consensus-axis5-vs-futures200]], [[scoreboard]], [[segale-alignment]], [[metricx]], [[dataset-conversion-pipeline]], [[gigaspeech]], [[infinisst-omni]], [[index]]
- key facts: 5-axis `top5-axis5` = canonical OLD-asr+QE baseline; new qwenasr regresses -4..-6 BLEU / -0.05 COMET across win3 AND 5-axis methods; controlled period-fix ablation (identical 12,446 instances) = +1.2 BLEU avg only; QE-MAX rescues collapse but not the ASR gap
- contradictions: corrects the earlier working hypothesis that the chunk-start 。 artifact was the regression's main driver — ablation shows it is minor; ASR/segmentation data quality is the root cause

## [2026-06-28] ingest | split-fix (④) result + boundary-leakage root cause
- source: ckpt `consensus-FULL40k-win3-splitfix-s-bsz4` (eval 8857769); codes `split_src_text_full_spacy.py` (`_merge_short`); 401-utt old-vs-new ASR audit
- updated: [[2026-06-qwenasr-asr-regression-periodfix]], [[index]]
- key facts: split-fix (_merge_short min_words=2) recovers +0.7/+2.5 BLEU & +.019 COMET at seg2880/3840 (narrows seg3840 −5.9→−3.4) but leaves −3.4..−4.6 vs 5-axis baseline; residual gap is NOT transcription (qwenasr WER ~2.7% vs old, better casing) — it is segmentation boundary leakage: ~1.47x finer mid-clause cuts, HEAD-leak 15% / TAIL-leak 21% dangling fragments, 9.7% adjacent-pair 2-word boundary duplication; min_words=2 only kills visible 1-word frags, mid-clause cut+dup survive
- next: re-segment on sentence-final punctuation only (drop mid-clause cc-cuts) or merge ≤3-word boundary frags + de-dup overlap
- contradictions: none (extends the page; refines finding #4 from "audit data quality" to the specific boundary-leakage mechanism)

## [2026-06-30] ingest | clause-split ⑤b trained-eval result (negative)
- source: ckpts/.../gigaspeech-zh-consensus-FULL40k-win3-clausesplit-s-bsz4 (v0-20260630-060135), eval 8882005
- updated: [[2026-06-qwenasr-asr-regression-periodfix]] (added ⑤b row 29.4/34.3/34.2/33.1, clause-split section, refuted granularity hypothesis, findings 5-7 rewritten, new "Open: win1 vs win3" section), [[index]]
- finding: clause-split matched old-asr granularity (5.3 vs 5.1 units/utt) yet regressed −1..−3.6 BLEU vs spaCy split-fix and stayed −5.5..−7.0 vs ① → segmentation/granularity refuted as root cause; last confound is decode window win1(①) vs win3(new-asr)
- contradictions: corrects prior finding #6 (which said re-segment on sentence-final punct would close the gap) — it did not
## [2026-07-10] query+backfill | Qwen3.5-122B sampler: 40k scaling
- question: how to run the Qwen3.5-122B thinking future sampler over the 40k old-ASR rows, faster/scalable
- measured: thinking = ~150k sampler-output tok/row (~25 calls × ~6k CoT) vs 6.4k no-think; 4×L40S server only ~315 tok/s aggregate at concurrency 8 → 40k ≈ 6.1B tokens ≈ 225 server-days as-is
- added: [[qwen35-122b-sampler]] (serving configs, cost table, A100 TP=2×DP=4 farm plan, ~3–6 day estimate)
- new code: `serve_qwen35_122b_a100_dp.sbatch` (8×A100 farm, dp/multi modes), `scripts/qwen35/run_qwen35_40k_array.sbatch` (8-task array client, endpoint sharding)
- updated: [[future-sampling]], index
- contradictions: none
- 2026-07-11: added [[simul-tst-common]] (NAIST monotonic eval set rebuild: src 103/107, GPT drift → ~27% fidelity, MFA yaml); caveat added to [[comet-vs-bleu-ranking]] (hibiki COMET tied, not won)

## [2026-07-11] ingest | Simul-tst-COMMON re-scoring results (jobs 9214519-22/9214529)
- added: [[2026-07-simul-tst-common-rescore]]
- updated: [[simul-tst-common]] (results section replaces "how to read"), [[comet-vs-bleu-ranking]] (open question answered: deficit real), index.md (fidelity 27%→37%, new experiment line)
- contradictions: none — prediction "EAST-even should crater" was falsified and is noted as such, not overwritten

## [2026-07-11] update | qwen35 sampler c64 saturation test validated (jobs 9213060/9213089)
- updated: [[qwen35-122b-sampler]] — new FOOTGUN section (server max-model-len ≥ 16384, else silent futureless fallback with calls=0; preflight guard now in run_qwen35_common.sh), validated c64 measurements (205 s/row, 888 tok/s median, 160k out tok/row, quality unchanged), 40k projection now measured: 95/N days for N× 4-L40S replicas
- contradictions: none — old "225 days @315 tok/s" estimate superseded by measurement, kept as the c=8 baseline row

## [2026-07-11] update | qwen35 sampler: code map + hyperparameters + verdict
- updated: [[qwen35-122b-sampler]] — added code-map table (serve/client scripts, LLM call site sample_source_futures_chat at consensus_decoding_token_id_level_gpt.py:1102, max_tokens math at :857), full hyperparameter table (nf=20, ft=20, max_steps=32, top_k=5, thinking ON, effort=medium hardcoded, temp=1.0, numbered format), and the user's verdict that 205 s/row is still not good enough with ranked speed levers (effort medium→low first)

## [2026-07-11] ingest | Sentence-level forensics: consensus vs hibiki on Simul-tst-COMMON
- added: (section in) [[2026-07-simul-tst-common-rescore]]
- updated: [[consensus-timing]] (refinement: gap ≈ candidate-style, not only future-blindness)
- contradictions: partially contradicts the pure "structural future-blind cost" framing — both claims kept; post-edit negative results stand, in-loop canonical prior is the new untested lever

## [2026-07-11] ingest | Deep register forensics: root cause of consensus BLEU deficit
- added: [[2026-07-consensus-register-forensics]]
- updated: [[consensus-timing]] (root-cause section), index.md
- contradictions: refines (does not overturn) the "structural future-blind cost" claim — post-edit negatives stand; the deficit is now attributed to the soft-vote's formal-register selection + off-manifold prefix drift, with a concrete in-loop fix proposed (rank-by-present)

## [2026-07-12] ingest | Anchor-and-veto smoke sweep results (A/B/C/D)
- added: [[2026-07-anchor-smoke500-sweep]]
- updated: [[2026-07-consensus-register-forensics]], [[consensus-timing]], [[future-sampling]], [[synthesis-pipeline]], [[latency-quality-tradeoff]], [[scoreboard]], index.md (6 content pages — fewer than 15 relevant exist for this narrow result)
- contradictions: none — confirms forensics fix plan #1's prediction (strict gate: char-BLEU 60→67, target 65+ met; 4-gram 0.58 vs target 0.6 near-miss); new caveat logged: anchor LAAL +1.8 vs consensus track, latency-matching deferred to trained-model eval

## [2026-09-05] ingest | Ambiguity future-set 40k run (decode 40k → SEGALE → QE → train → eval on ACL 6060 + Simul-tst-COMMON)
- source: run manifest `slurm_runs/ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831/run_manifest.txt`; ckpt `…-ambiguity-…-s-bsz4/v0-20260906-013823-hf/evaluation/`; `ambiguity_sampler_prompt.py`; 100-case viewer bundle + verbose logs `_1059`, `_1011`, `_1125`
- added: [[2026-09-ambiguity-fsetv2-40k]], [[ambiguity-future-set]]
- updated: [[scoreboard]] (zh rows + new Simul-tst table), [[consensus-timing]], [[future-sampling]], [[simul-tst-common]], [[comet-vs-bleu-ranking]], [[2026-07-consensus-register-forensics]], [[2026-07-present-propose-gate]], [[2026-07-anchor-smoke500-sweep]], [[synthesis-pipeline]], [[acl-6060]], [[latency-quality-tradeoff]], index.md
- key facts: BLEU 37.0/45.7/47.2/47.8 (ACL) and 20.8†/42.8/45.0/45.9 (tst); XCOMET .748/.787/.796/.798 and .769†/.840/.857/.860; QE survivors 17,326, length filter 17,306, trained on all 17,306; tst seg960 degenerate
- contradictions: FLAGGED — "BLEU deficit is structural / honest cost of future-blindness" ([[2026-06-consensus-post-edit-bleu]], [[consensus-timing]]) vs this run closing the gap while ref-free and future-blind; both claims kept, the narrower "not recoverable post-hoc" survives

## [2026-09-05] ingest | Chunk-level BLEU / StreamLAAL results table (user-provided) + ambiguity-run SimulEval scores
- source: Haoling's results table (EAST, Refined-EAST, Simul-MuST-C, Word-Alignment, Hibiki, Consensus top-k 5/10; 12.5K, ACL 6060 dev); `<ckpt>/evaluation/*/en-zh/seg*/scores.tsv` of the ambiguity run
- added: [[chunk-bleu-streamlaal-scoreboard]]
- updated: [[scoreboard]], [[checkpoint-evaluation]], [[2026-09-ambiguity-fsetv2-40k]], index.md
- key facts: chunk-level BLEU ≈ longform BLEU + 5 (Hibiki 51.85 vs 46.76 @3840); StreamLAAL ≈ LongYAAL(CU); ambiguity run chunk BLEU 46.45/54.76/56.56/57.23 on ACL (+5.4 over Hibiki @3840)
- contradictions: none

## [2026-09-06] ingest | Sentence-boundary carry-over profiling (100-case traces) + viewer consensus trace
- source: viewer bundle `data/consensus/*.json` (parsed verbose logs, 100 cases); LLM annotation of 73 carry-over events (sonnet annotators + 2 second reads each)
- updated: [[2026-09-ambiguity-fsetv2-40k]] (new Profiling section)
- key facts: 15/169 sentence-end commits end on a comma; 73 carry-over events → 62 grounded / 8 next-sentence / 3 ungrounded (`_1015` 碎了一地, `_1169` 全部招认, `_1186` 陷入极度焦虑之中); vote strength does not predict the failure, an unclosed sentence does
- contradictions: none

## [2026-09-07] ingest | Completed EAST Qwen3.6 teacher control on both test sets
- added: [[2026-09-east-qwen36-teacher-results]] with all 24 score rows for historical EAST, new EAST and corrected ambiguity, plus teacher deltas and empty counts.
- updated: index.md; root and child BABEL run manifests; existing three-hour monitor.
- verified: 12,500 rows, 4,166/4,166/4,168 strata, unchanged training-script hash, complete raw recordings and matched reference hashes for both sets.
- key facts: new EAST BLEU improves at larger chunks, not 960ms; XCOMET decreases at all eight points. Teacher pipeline retained 6,386 template rows and replaced 6,114 after unchanged filtering, so this is not a fixed-training-ID causal ablation.
- operations: Simul generation raised to 16 after EAST finished; exact-ID coverage gate 10344933 replaces old count/schema gate 10331846; prepare rewired safely. No historical scores overwritten or Google Sheet edits.
- contradictions: the strong claim that the teacher alone explains ambiguity BLEU is not established by this comparison; dataset membership and method remain confounded.

## [2026-09-07] experiment | Same-50-case suffix-ICL prompt rerun
- added: [[2026-09-suffix-icl-v3-50cases]], immutable old bundle archive (416 SHA256-verified files), isolated v3 runtime and submission10345238/report10345239.
- updated: trajectory viewer with Experiments tab, same-ID aligned chunk deltas/actual prefixes/futures and full score table; existing three-hour monitor also publishes new results after verification.
- preserved: old data/raw/audio, fixed input selection, models, boundary settings and training recipe. Missing new results are explicitly pending, never zero scores.
- validation: prompt-version resume guard, strict publication checks, desktop/mobile and negative-score browser fixtures. No new 40K or training job.

## [2026-09-07] audit | Ref-based results and pending scheduling recheck
- updated: [[2026-09-east-qwen36-teacher-results]] with a fresh compute-node audit, all computation-aware latency values, raw schema/MetricX selection counts, and pending Simul progress.
- verified: all 24 score-file hashes, 12,500-row training-manifest hash and training-script hash unchanged; no reference/recording/timing consistency errors. Simul has 565,640 unique input IDs and 294,687 raw files at the snapshot, not final validated results.
- repaired: stale pending MetricX/train exclusions and propagation to both scoring jobs; launcher10345373 replaces pending10344232, gate10329394 safely rewired. No training/procedure/score changes; both test sets retained; cap24 preserved.
- limitations: XCOMET regresses at all eight EAST points, final training rows are not all matched, CA latency remains high, and no new Simul-MuST-C final results exist yet.

## [2026-09-11] query | Why does repetition survive the turn-end fix — data, training, or inference?
- added: [[2026-09-train-test-horizon-gap]]
- updated: [[megatron-swift]], [[consensus-method-evolution]], [[chunk-bleu-streamlaal-scoreboard]]
- key facts: training data is NOT the cause (0 whole-row degenerate rows in both v2 and v4; v4's
  boundary flags cut the longest target turn 175→117 chars without changing the loop rate; target
  emission rate 4.35–4.43 chars/audio-second matches the test reference's 4.37). Cause is a
  horizon mismatch: `src_trajectory` is hard-capped at 30 turns / 28.8 s audio while evaluation
  runs 88–1481 decode steps over 3.6–23.7 min, and the KV-cache trim at `infinisst_omni.py:362`
  fires at step 60, never reached in training. Two repetition modes separated: ① opening runaway
  (char 0, 2.9–9.6 s, ×1250–8526) is eliminated by the fix; ② long-horizon runaway (79–97 % of the
  reference, ×24–176) survives it. Cache-trim-as-trigger hypothesis tested and REJECTED (onset
  distance from last trim scattered 1–27; 26–30/30 steps before onset were emitting). hibiki gained
  only +0.33 BLEU because total output = steps × chars-per-step and the fix only touches the first:
  all no-fix models speak on 83–86 % of steps, but hibiki commits 5.5 chars/step (p90 11) against
  consensus's 8.2 (p90 20, 9.4 % of steps cut off at the `--max-new-tokens 30` wall, 9.8 % of steps
  carrying 36.4 % of output) — hibiki's ratio was already 1.04 and had nothing to repair.
  `w0.2` now beats `w0.5` on Simul-tst longform BLEU at all four latencies (supersedes the earlier
  reading). `v3json-boundary` is 1st in only 4 of 16 cells, all at seg960. `35k`/`40k` in
  checkpoint names are decode-pool sizes, not training sizes.
- contradictions: (a) the earlier "w0.5 is the better weight" conclusion is reversed on this corpus
  — recorded in [[megatron-swift]]; (b) `choose_consensus_token`'s `min_voters_ratio` default is
  **0.75** and `_run_J_40k_common.sh` passes `${MIN_VOTERS_RATIO:-0.75}`, while the wiki records
  production as 1.0 strict intersection — which value `top5-axis5` actually ran is UNRESOLVED, it
  needs the run manifest; (c) `entities/acl-6060.md` says "TED-talk derived" but the talk ids are
  ACL Anthology papers (`2022.acl-long.117`) — it is ACL 2022 conference recordings, not TED.

## [2026-09-12] ingest | Method lineage (five versions) + oracle-vote / probe-sampling pilots + running v5 35k run
- source: BABEL run manifests `oracle-future-audit-50cases-20260910`, `oracle-n1-50cases-20260911{,r2}`, `oracle-5veto-20260911`, `probe500-20260911s`, `v3json-oracle-probe-35k-20260912` (+ `logs/babysit_notes.md`, `~/submit35k.sh`); per-utterance JSONs and verbose logs on `/data` (via browse node); local decoder diff (`--oracle-future-vote`, `--probe-temperature/top-p/top-k`, BABEL commit cb8503f); prior-session analysis (`an500.py`, `cmp_ab5.py`); v1 config `scripts/topk/run_topk5_25k_futures200_half.sbatch`, v2 config `_run_J_40k_common.sh`; mentor doc rev 2 (Google Doc 1U1so3q4…) for the five-axis definitions
- added: [[oracle-future-vote]], [[2026-09-oracle-and-probe-pilots]], [[2026-09-v3json-oracle-probe-35k]]
- updated: [[consensus-method-evolution]] (rewritten as the five-version lineage with the all-latency table, Change 0 and Change 3, the five axes spelled out), [[consensus-timing]] (lineage section), [[ambiguity-future-set]] (v3 prompt / JSON / resolves / oracle successors), index.md
- key facts: v1 samplers were base `gemma-4-E2B` + `Qwen3-4B-Base` (200 futures = 100+100, top-k 5, probe Qwen3-30B-A3B-Instruct-2507-FP8); v2 samplers were instruct `gemma-4-E2B-it` + `Qwen3-30B-A3B-Instruct-2507-FP8` via targeted prefill (not base models); oracle audit 5/2,141 = 0.23 % would-veto; probe sampling 500 rows −0.03 char-BLEU (CI −0.54…+0.49), 0/491 repetition both arms; v5 35k decode 16,027/35,000 at 14:20 EDT; first 300 utts write rate 48.1 % vs 48.7 % (v4)
- contradictions: (a) the mentor doc rev 2 says the five-axis run used "the same two base models" as futures-200 — the shared worker script shows instruct models (`gemma4-it` + `qwen3-instruct`), recorded in the lineage table; (b) `oracle-future-audit-50cases-20260910` job 10387570 completed in 2 s and its JSONs carry no audit — the usable audit is the `probesample` arm of `oracle-n1-50cases-20260911`; (c) `oracle-5veto-20260911` arms were unseeded and are retired in favour of `ab5veto-20260911`; (d) v2 `min_voters_ratio` production value still unresolved (0.75 in `_run_J_40k_common.sh` default vs 1.0 in the wiki), carried forward from the 2026-09-11 entry

## [2026-09-23] ingest | 2026-09-14 → 23 session: BLEU/XCOMET gap analysis, word-align retrain, Hibiki-Qwen3.6 control, matched word-align, training-data scoring, LLM judge
- source: BABEL run manifests `wordalign_turnend_20260914`, `hibiki_qwen36_control_20260920`, `wordalign_matched_20260922`, `data_quality_20260922`, `llm_judge_20260923`; `scripts/analysis/case_profiler/` (corpus_scores.py, per-sentence XCOMET ref-based + QE, gap diagnostics, profiler artifact v4); `scripts/analysis/llm_judge/`; OmniSTEval editable checkout + lab PR #70; Open-LiveTranslate `data/scripts/s2t/build_word_alignment.py`; Lavie et al. WMT25 findings (2025.wmt-1.24); the run board `RUN_BOARD.md`
- added: [[2026-09-bleu-xcomet-gap-analysis]], [[2026-09-wordalign-turnend-retrain]], [[2026-09-hibiki-qwen36-translator-control]], [[2026-09-wordalign-matched-utterances]], [[2026-09-training-data-xcomet-scoring]], [[llm-as-a-judge]]
- updated: [[comet-vs-bleu-ranking]] (sign of the BLEU bias flipped, rule unchanged), [[2026-07-consensus-register-forensics]] (follow-up), [[2026-09-east-qwen36-teacher-results]] (teacher effect does not transfer to hibiki), [[checkpoint-evaluation]] (NFKC fix, corpus BLEU, uniform re-scoring, SoftSegmenter), [[metricx]] (filter asymmetry), [[gigaspeech]] (row regions per training set, frozen reference provenance), [[acl-6060]] (468 slots), [[simul-tst-common]] (current results), [[megatron-swift]] (finished-then-preempted export), [[infinisst-omni]] (new checkpoint families), [[consensus-method-evolution]], [[scoreboard]], [[babel-cluster]] (rules 6–12), index.md
- key facts: every stored BLEU is corpus BLEU; NFKC asymmetry cost 4–8 BLEU per system before 2026-09-14; consensus v5 w0.2 leads hibiki by +4.0/+5.7/+6.1/+6.7 (Simul-tst) and +3.3/+2.8/+2.9/+2.6 (ACL) corpus BLEU with XCOMET within ±0.01, 76–90 % of the extra 4-grams carry grammar characters, reference-free XCOMET −0.002 (Simul-tst) / −0.009 (ACL); Hibiki-Qwen3.6 gains only +0.8…+1.2 / −0.2…+1.6; word-align matched on the consensus ids gains +2.6…+4.0 on ACL; training-data XCOMET (QE) consensus 0.626 vs hibiki 0.579 paired; LLM judge $15.4 per 1,000 calls at API defaults (thinking ~1,500 tok/call), pilot mean 75.8 / median 95
- contradictions: (a) [[comet-vs-bleu-ranking]] said BLEU is biased *against* consensus — reversed since the Qwen3.6 probe, recorded in place; (b) [[scoreboard]] "hibiki tops zh BLEU" predates the fix and the v5 probe — annotated; (c) [[2026-07-consensus-register-forensics]] attributed the July deficit to the decode procedure, not the model — the 2026-09 control confirms the model is not the lever in either direction; (d) the published word-align arm's utterances came from the whole corpus, not the head, so all earlier word-align comparisons were confounded by corpus slice — recorded in [[gigaspeech]]; (e) Notion interview page section 8 lists Qwen3-30B for the GigaSpeech EAST LLM step from the script default; Haoling says that is wrong and the actual model is unconfirmed

## [2026-09-24] ingest | Significance on XCOMET + MetricX, Hibiki matched rebuild, EAST/Simul-MuST-C pool regeneration, judge status, TODO merge
- source: BABEL run manifests `significance_20260924`, `hibiki_qwen36_matched_20260924`, `east_simulmustc_pool35k_20260923`; `scripts/analysis/llm_judge/scores/`; `RUN_BOARD.md`
- added: [[2026-09-trained-model-significance]], [[2026-09-hibiki-qwen36-matched]], [[2026-09-east-simulmustc-pool-regeneration]]
- updated: [[llm-as-a-judge]] (consensus result, Hibiki partial + stopped, word-align running, key spend limit), [[2026-09-training-data-xcomet-scoring]] (data XCOMET vs trained XCOMET)
- key facts: per-sentence XCOMET reproduces the official corpus COMET to 0.00005. XCOMET: consensus > Hibiki-Qwen3.6 / word-align matched on Simul-tst (+0.004 / +0.003, Holm p 0.001 / 0.008), entirely at seg960/1920; ACL n.s. MetricX-24 ref: consensus worse than word-align matched on ACL (+0.118, Holm p 0.016, at seg2880/3840); Simul-tst within 0.04. No quality effect replicates across metrics; consensus's robust edge is BLEU. The expected MetricX bias toward consensus (its data was MetricX-QE-selected) did not appear. EAST teacher-r2 lost 94 % of rejections to parallel-array length mismatch and ran with thinking on; the pair schema gives 0 mismatches; EAST low latency passes QE ≤ 5 for ~5 % of rows, so EAST reads rows 0–84,999. `preempt_qos` enforces 24 GPUs and 100 queued jobs per user. RESEARCH_TODO.md merged into RUN_BOARD.md (archive in docs/archive/).
- contradictions: none new; the "all tied within 0.01" reading of trained XCOMET is refined — Simul-tst low-latency XCOMET gaps are significant but do not replicate on MetricX.

## [2026-09-24] update | Training data: three methods on identical utterances
- source: `/home/haolingp/slurm_runs/data_quality_20260922/report.txt` (job 10554457)
- updated: [[2026-09-training-data-xcomet-scoring]] (three-way block), [[2026-09-hibiki-qwen36-matched]] (data built: 12,400 rows)
- key facts: on 12,400 identical utterances reference-free XCOMET is consensus 0.633 > Hibiki matched 0.606 > word-align matched 0.583; Hibiki's data XCOMET rises 0.535 → 0.606 when moved onto the consensus utterances (utterance choice was part of consensus's lead).

## [2026-09-26] ingest | In-domain GigaSpeech check (does the data advantage survive training?)
- source: `/home/haolingp/slurm_runs/gigaspeech_indomain_20260926/` (report.txt, run_manifest.txt), dataset `/data/user_data/haolingp/datasets/gigaspeech_heldout300/`
- added: [[2026-09-gigaspeech-indomain-check]]
- key facts: 300 held-out audiobook utterances from 196 recordings disjoint from training; in-domain XCOMET QE consensus 0.520 > Hibiki matched 0.495 > word-align matched 0.484 (all pairs significant), MetricX QE 4.251 / 4.388 / 4.429; relative to the offline translation consensus keeps +0.036 of its +0.050 data lead over word-align and +0.025 of +0.027 over Hibiki → the data advantage survives training in-domain and does not transfer to talk test sets. Consensus ~400 ms slower; latency-matched it ties Hibiki at 2.0 s and leads by +0.015–0.025 from 2.5 s.
- contradictions: refines [[2026-09-trained-model-significance]] "training absorbs the data gap" — the gap is preserved in-domain; the tie is domain transfer.

## [2026-09-26] update | Key finding recorded: (B) data advantage survives training, lost on talk-style speech
- added: [[data-quality-and-domain-transfer]] (concept page; also a "Key findings" section at the top of index.md)
- updated: [[2026-09-gigaspeech-indomain-check]] (conclusion box), [[2026-09-training-data-xcomet-scoring]] (two earlier "training erases it" readings struck through and marked superseded), [[2026-09-trained-model-significance]] (audit section points to the resolution)
- key facts: Haoling asked to keep this as an important conclusion: training preserved consensus's data advantage (in-domain it holds), and it is lost only when moving to talk-style speech (ACL 60/60, Simul-tst).
- contradictions: resolved — the earlier reading "better training text does not buy better meaning" is superseded.

## [2026-09-26] ingest | RealSI en2zh eval of the three matched models
- source: `/home/haolingp/slurm_runs/realsi_eval_20260926/` (significance_report.txt, run_manifest.txt)
- added: [[2026-09-realsi-eval]]; updated: [[data-quality-and-domain-transfer]] (RealSI follow-up)
- key facts: XCOMET avg consensus .725 / word-align matched .733 / Hibiki matched .725; MetricX ref 3.68 / 3.43 / 3.63 (word-align significantly best); BLEU 28.2–28.9 / 26.6–29.5 / 26.6–27.8; word-align lowest latency. Consensus's advantage does not transfer to spontaneous speech, not even as BLEU.

## [2026-09-27] ingest | Talk-domain error analysis (XCOMET spans, latency, blind labels)
- source: `/home/haolingp/slurm_runs/xcomet_error_analysis_20260927/` (results/, labels/, run_manifest.txt); TASER ACL 1920 result from Haoling (Hibiki matched 81.78 / word-align matched 81.21 / consensus 81.01, n.s.)
- added: [[2026-09-talk-error-analysis]]; updated: [[data-quality-and-domain-transfer]] (latency factor)
- key facts: consensus training targets lag +0.54 s vs word-align, +0.22 s vs Hibiki; its model is 235–730 ms (mean ~420 ms) slower than word-align on ACL (corrected 2026-12-20) and trails at equal latency by 0.01–0.017 XCOMET; per-sentence deltas correlate ~0.1 across chunk sizes (noise); English-term errors ~1/3 of ACL lost points, equal for all; blind labels: ~2/3 of major spans not real errors, real errors 36 / 35 / 28 of 120.
- contradictions: none; refines the (B) reading — on talks the tie also reflects latency and metric noise, not only domain.

## [2026-09-28] ingest | Even-mix model stall / English-collapse profiling
- source: `/home/haolingp/slurm_runs/consensus_v5_even3src_20260928/profiling/REPORT.md` (workflow wf_cb052201-8d8)
- added: [[2026-09-even-mix-stall-profiling]]
- key facts: ACL stalls > 10 s even_mix 28 vs consensus_v5 3 (seg960+1920: 25 vs 2); pauses start before Latin terms in both consensus models but only even_mix fails to resume (MH p=1.1e-4); even_mix POD/YOU targets: mid-row waits >= 7.68 s 163 vs 52 rows; one English lock-in (0 Chinese in context after 55 empty calls); vLLM engine seed is 0 (driver seed never reaches it); no truncation, no training instability.
- contradictions: none; talk-level evidence is weak (5 talks, one decode each).

## [2026-09-28] update | Canonical recipe: consensus v5 oracle
- added: [[consensus-v5-oracle-recipe]] (Haoling: the v5 oracle version is the default for every consensus run and the paper)
- key facts: the 2026-09-26 podcast + YouTube decode lacked --oracle-future-vote and probe sampling (per-utterance settings oracle_future_vote false, probe_temperature 0.0); re-decoded as consensus-v5oracle-podyou-26k-20260928.

## [2026-09-28] update | The Latin hold (verbose trace of the consensus targets)
- added: [[2026-09-latin-hold-ascii-filter]]; follow-up sections in [[2026-09-even-mix-stall-profiling]] and a known-issue note in [[consensus-v5-oracle-recipe]]
- key facts: ASCII-letter probe tokens are removed before the vote → English terms can never be committed by the vote; podcast/YouTube long waits are mostly these holds; the oracle re-decode has the same rate (paired); even_mix also stalls more on TED once shared audio pauses are removed
- contradictions: corrects "even_mix does not stall more on TED" (board §12, 2026-09-28 16:47)

## [2026-09-29] update | English tokens allowed by default; all three styles re-decoded
- updated: [[2026-09-latin-hold-ascii-filter]] (§4d), [[consensus-v5-oracle-recipe]] (block_latin_tokens false is now canonical; Latin hold marked fixed)
- key facts: BABEL commit 4de99ed; smoke writes CDC / B1 in the chunk that hears them; full runs consensus-v5oracle-latin-aud-35k-20260929 and consensus-v5oracle-latin-podyou-26k-20260929 submitted with an automatic chain to the even-mix model

## [2026-09-30] update | P1 retrain test supports the Latin hold
- updated: [[2026-09-latin-hold-ascii-filter]] (§4c': latinswap ACL silences > 10 s 2/0/0/0 vs randswap 15/4/6/2, even-mix 19/6/2/1, v5 2/0/1/0)
- key facts: removing only the 713 Latin-hold rows gives v5-like stalls and latency; removing 713 random rows does not; one seed

## [2026-10-03] update | v5 + English-terms even-mix model on Simul-tst; baselines rebuilt on its utterances
- updated: [[2026-09-latin-hold-ascii-filter]] (§4e: Simul-tst XCOMET .8625 / .8733 / .8775 / .8775, above consensus v5 at every chunk at the same latency; BLEU 1.2–2.3 lower; Simul-tst gaps > 10 s alike for every system)
- key facts: word-align and Hibiki-Qwen3.6 rebuilt on the same 12,500 utterances with the consensus rows' audio clips and multipliers (BABEL slurm_runs/wordalign_v5latin_even3src_20261003, hibiki_qwen36_v5latin_even3src_20261003, compare_v5latin_even3src_20261003); fixed multiplier 1 ablation in consensus_v5latin_even3src_mult1_20261003

## [2026-10-03] create | Method comparison on the even-mix utterances + fixed-multiplier ablation
- created: [[2026-10-even-mix-method-comparison]]
- key facts: identical audio clips and multipliers for consensus / Hibiki-Qwen3.6 / word-align (12,500 / 12,391 / 12,500 rows); consensus − word-align Simul-tst XCOMET avg +.0112 (every chunk significant), ACL tie; consensus − Hibiki Simul-tst XCOMET avg +.0030 (p .003), MetricX n.s., ACL mixed (Hibiki stalls on ACL talk 0 at 1920, wins 3840); BLEU consensus highest everywhere; multiplier fixed at 1: no overall gain (better at 960, worse at 2880 / 3840)

## [2026-10-03] update | Hibiki pipeline audit: no English filter; the argmax-of-gain + cumulative-max rule holds English names
- updated: [[2026-10-even-mix-method-comparison]] (pipeline audit, token-level debug of two holds, dose-response table: holds ending in English per 1,000 rows vs model ACL gaps)
- key facts: Hibiki holds ~3 % of English terms in old and new data (word-align 0.3 %, consensus with English allowed 1.4 %, consensus with the Latin ban 19 %); a certain BPE piece of a copied name gets gain ±0.02 at every step so argmax picks noise, and transliterated names never jump; the even mix has 10x more English terms, hence the ACL stalls

## [2026-10-04] create | Disagreement-wait mining in the consensus training data
- created: [[2026-10-disagreement-wait-mining]]
- key facts: 21,615 v5 oracle + English-terms survivors; 22,915 long waits (≥ 3 disagreement READs) in 14,529 rows, length mean 3.70 / SD 1.20 / CV 0.32; 47 % start a sentence or utterance; vs word-align 72 % consensus-only; hand labels of 40 consensus-only waits: word order 23, word sense 7, synonyms 5, guessing 3, syntax 2; next step proposed (LLM-judge labels → sense-targeted swap/oversample → consensus-only training), not started

## [2026-10-04] update | In-domain test on three GigaSpeech sources
- updated: [[2026-10-even-mix-method-comparison]] (new section: 300 held-out utterances per source, reference-free)
- key facts: all 900 XCOMET-QE consensus .6055 / Hibiki .5961 / word-align .5743 (consensus − word-align +.031, − Hibiki +.009, both Holm-significant; MetricX consensus − Hibiki n.s.); consensus clearly best on audiobook (also latency-matched), ties Hibiki on podcast / YouTube and trails it at matched latency at 2880; even mix did not hurt consensus on audiobook

## [2026-10-05] update | 20k training rows for all three methods + future-aware v2 (near-cue) results
- updated: [[2026-10-even-mix-method-comparison]] (20k section)
- key facts: more data does not widen the talk-set gap (Simul-tst XCOMET consensus − word-align +.0112 → +.0045, − Hibiki +.0030 → +.0034; BLEU still +4–6); one repetition loop (consensus 20k, Simul-tst 1920, talk 7) breaks that cell; loops are rare (2 in 48 runs); v2 near-cue sense accuracy consensus 20k .589 vs word-align .523 / Hibiki .519 (Holm-7 .10 / .043; within-trio .033 / .018), it writes the sense word before a near cue less often and still wins at equal latency; far cue: no differences

## [2026-10-05] create | Investigation: why no meaning gain, why loops, training setup audit
- created: [[2026-10-investigation-why-no-meaning-gain]]
- key facts: setup consistent (prompt, template, loss plugin, no dropped rows, normal convergence); inference contexts up to 115-230 s vs ≤ 29 s training rows; loops self-copy at the 30-token cap with no repetition penalty; consensus training targets: 0 structural defects but more literal-sense errors (14 vs 9 / 13 of 60 rows); Simul-tst XCOMET differences ≈ noise, BLEU lead on XCOMET-tied sentences; hard-set near-cue errors ~35 % timing / ~40 % knowledge

## [2026-10-05] update | 20k trio: second sampled run (seed 1) and 2-run means
- updated: [[2026-10-even-mix-method-comparison]] (20k section, "Two sampled runs")
- key facts: consensus Simul-tst 1920 talk-7 loop recurs with seed 1 (different unit, list-like speech); 2-run Simul-tst XCOMET consensus − word-align +.0061 *, − Hibiki +.0037 *; ACL 4-chunk tie (−.0010 / +.0012), consensus ahead at 960, behind at 2880 / 3840; BLEU lead +4–6 unchanged; matched latency: Simul-tst ahead, ACL level to slightly behind

## [2026-10-05] update | Compare per latency, not on chunk averages (Haoling)
- updated: [[2026-10-even-mix-method-comparison]] ("Two sampled runs" rewritten: matched-latency table first, per-chunk tests second, 4-chunk averages only for the record; note under the seed-0 20k table)
- key facts: at matched latency all XCOMET gaps on the talk sets are within ±.008 (Simul-tst +.003 to +.007, ACL −.008 to +.005) = no practical meaning difference; BLEU +3.4 to +6.2 is the only consistent separation. Hard-set sense accuracy must be read the same way (matched latency, not the chunk average).

## [2026-10-05] create | Our Hibiki baseline vs the Hibiki paper
- created: [[hibiki-baseline-vs-paper]]
- key facts: core rule identical (argmax of log-likelihood gain, same model translates and scores, no quality filter — the paper avoids filtering); differences: no 2 s minimum lag (ours ~2 s more aggressive), no spike removal (cumulative max carries spikes → the English-term holds), MADLAD-3B → Qwen3.6, per-sentence 960 ms chunks instead of utterance-level words; open choices: per-token argmax + word max, first-chunk baseline log p = 0

## [2026-10-06] update | Control set: is consensus's delay ambiguity-specific?
- updated: [[2026-10-investigation-why-no-meaning-gain]] (follow-up section)
- key facts: consensus waits ~0.2–0.4 s longer on ambiguous than unambiguous words at 2880 (all four consensus models; word-align ~0), but the consensus-vs-baseline difference is inconsistent across chunk sizes and n.s.; most of consensus's extra delay is general; the near-cue sense lead cannot be claimed as ambiguity-targeted waiting

## [2026-10-06] update | Loop guard on all six models
- updated: [[2026-10-investigation-why-no-meaning-gain]] (loop-guard follow-up)
- key facts: fixes the 20k consensus Simul-tst 1920 loop (XCOMET .8616 → .8751, BLEU 46.1 → 52.1, LongYAAL 4,174 → 2,052 ms); all other cells within noise (A6000-vs-L40S runs differ by GPU numerics alone); ≥3× trigger also cuts faithful repetitions → use a stricter trigger for all methods, mentor's OK needed

## [2026-10-06] update | Rows vs steps control (final)
- updated: [[2026-10-investigation-why-no-meaning-gain]] (rows-vs-steps follow-up)
- key facts: only 20k×1,033 loops (talk 7) — neither more rows nor more steps alone does; talk-set XCOMET unchanged by either; more steps raise near-cue sense (+.05–.08 at 2880/3840) and BLEU a little, more rows do not

## [2026-10-06] update | Paper-consistent Hibiki: final numbers; RealSI as a standard test set
- updated: [[hibiki-baseline-vs-paper]] (rebuild section), [[2026-09-realsi-eval]] (8-model section)
- key facts: new Hibiki is +0.3–1.0 s slower; best near-cue sense but no ambiguity-specific wait (control set); behind every system at matched latency (XCOMET −.001 to −.034) and worst at 2880 / 3840 on every set; drops its last ~2 s (no end signal); word-align best on RealSI at 2880 / 3840

## [2026-10-06] update | Padded hard set: the new Hibiki's cut endings are the missing end signal
- updated: [[hibiki-baseline-vs-paper]] (endings bullet)
- key facts: 2 s of appended silence → new Hibiki XCOMET +.10 (960) / +.055–.069 (2880 / 3840), unfinished outputs 28–61 % → 1–4 %; other six models unchanged; still behind at matched latency where curves overlap

## [2026-10-10] ingest | Ambiguity-aware future sampling, design v3
- created: [[2026-10-ambiguity-sampler-v3]]
- key facts: vote tests V0–V6 (thinking buys sense only by end-dumping); futures' sense coverage V0 64 % / V5 59 % / V6 95 % / U2u 82 %; finding the word without an inventory: chunked trajectory + few-shot + 3,000-token thinking budget then forced answer lists it in 76 % of samples (87 % over 3) with 0.36 extra words per sentence; Gemma natural futures rarely block anything useful → Qwen3.8 natural ×6; v3 wired into the decoder (--future-roles list), 50-case decode arms and the 12.5k detection running overnight

## [2026-10-10] update | Design v3 in the decoder: reference-anchored ratio vote (R8) chosen
- updated: [[2026-10-ambiguity-sampler-v3]] (decode table L1–L11, R1–R9; causes of the end-dump; ratio vote; decision)
- key facts: better futures alone ≈ V0 (the non-thinking probe ignores them); a reading note to the probe makes the decoder wait at the ambiguous word, but the word must be closed when resolved (separate greedy per-chunk check); writing the verified reference with the true continuation as the yardstick (P(token | future) ≥ 0.05 · P(token | oracle), floor 0.02) gives correct+waited .62 (V0 .26, ta12k V1 .36), sense .92, last-step .338, LAAL 5.9 s, no anticipation; full 12.5k re-decode launched

## [2026-10-10] update | Full 12.5k re-decode with R8 finished
- updated: [[2026-10-ambiguity-sampler-v3]] (section 6, open items)
- key facts: 12,500 / 12,500 rows, same reference text as word-align / Hibiki v3 (timing-only difference); last-step .383 (old ta12k consensus .501, Hibiki .382, word-align .200); anticipation 0.29 %; training waits for Haoling

## [2026-10-10] update | v3 evals, slow release after the cue → H4, full H4 decode
- updated: [[2026-10-ambiguity-sampler-v3]] (sections 7, 8, open items)
- key facts: trained on the same R8 text, consensus ≈ Hibiki quality at half the latency (padded hard set .792 / 1.47 s vs .798 / 2.98 s), word-align fastest but guesses the ambiguous word (sense .392); late release came from the "still possible" check question and the ratio floor; H4 (decide check + no floor) cuts last-chunk-only rows 16 → 2 and LAAL 7.4 → 5.5 source words (unit corrected 2026-12-20; RUN_BOARD 3175); full 12.5k H4 decode launched 15:33; short eval sets get 2 s trailing silence

## [2026-10-15] ingest | Hibiki paper §3.2 (data synthesis), walkthrough
- added: [[hibiki-contextual-alignment-walkthrough]]
- updated: [[hibiki-baseline-vs-paper]] (link only), index.md
- contradictions: none (the paper's 2 s lag, 25 % spike rule, argmax of the log-likelihood increase and our +2-chunk implementation agree with the existing page; the paper gives no reason for 2 s beyond "to reduce the impact of errors")

## [2026-10-16] ingest | EAST / Simul-MuST-C v3c diagnosis, both papers' data sections, punctuation-fix rerun
- added: [[2026-10-east-simulmustc-v3c-diagnosis]]
- updated: [[east]], [[salami]], [[metricx]], [[comet-vs-bleu-ranking]], [[simul-tst-common]], [[synthesis-pipeline]], [[2026-09-east-simulmustc-pool-regeneration]], [[2026-09-east-qwen36-teacher-results]], [[2026-10-ambiguity-sampler-v3]], index.md (9 related pages; no others found relevant)
- contradictions: [[2026-09-east-simulmustc-pool-regeneration]] (2026-09-23) regenerated the baselines "with each method's own QE filter"; the papers (EAST arXiv 2504.09570 §3.1, Simul-MuST-C EMNLP 2024 §3) use no QE filter, and the 2026-10-16 decision is no QE filter for v3c. Both kept, newer decision noted on the old page.

## [2026-10-16] update | Why no QE on the hard set; MetricX added as an evaluation metric
- updated: [[2026-10-east-simulmustc-v3c-diagnosis]] (QE section), [[metricx]]
- key facts: GigaSpeech era kept the MetricX QE filter because the method was reference-free (LLM-written targets); the hard-ambiguity methods are reference-based (target = the cleaned reference), so no QE layer; baselines follow their papers (no QE). The v3c pipeline has no MetricX filter. MetricX-24 now scored on all test sets for the v3c systems (array 10831272).

## [2026-10-16] update | Project direction: GigaSpeech reference-free line paused, hard dataset only, no QE
- updated: [[2026-10-east-simulmustc-v3c-diagnosis]] (QE section), index.md (Key findings)
- key facts: Haoling pauses the GigaSpeech line (reference-free, MetricX QE-filtered targets); all current work is on the hard-ambiguity dataset with reference-based methods, so the pipeline has no QE layer.

## [2026-10-16] ingest | v3c retrain results with MetricX-24
- added: [[2026-10-v3c-retrain-results]]
- updated: [[metricx]], [[2026-10-ambiguity-sampler-v3]], [[2026-10-east-simulmustc-v3c-diagnosis]], [[scoreboard]], [[consensus-timing]], [[hibiki-baseline-vs-paper]], index.md (6 related pages)
- contradictions: none

## [2026-10-17] update | Punctuation-fixed EAST / Simul-MuST-C results
- updated: [[2026-10-east-simulmustc-v3c-diagnosis]], [[2026-10-v3c-retrain-results]]
- key facts: Simul-MuST-C + punct fix ACL .727 / Simul-tst .807 / RealSI .658 / hard .716 / control .834 (+.017 to +.026); EAST + punct fix ≈ unchanged (.702 / .777 / .622 / .672 / .791); both still last; results page now reports the fixed rows

## [2026-10-21] ingest | SimulSense-Free case study (100 training rows) + paper check
- added: [[2026-10-simulsense-free-case-study]]
- updated: [[2026-10-v3c-retrain-results]] (link), index.md
- contradictions: none; corrects the earlier in-chat hypothesis that "guessing ahead" was the main cause (run-ahead rows 0.5 %); the main cause is adequacy loss from early commitment on short prefixes

## [2026-10-21] update | SimulSense: training uses ground-truth references
- updated: [[2026-10-simulsense-free-case-study]] (correction section)
- contradictions: earlier claim "SimulSense is reference-free" corrected — inference only; training on ground-truth parallel data, units only on the source side; unitref is the faithful adaptation, unitfree resembles the EASiST-style interleaved data the paper criticises

## [2026-10-28] ingest | Retrain results page, detailed notes moved to the wiki
- added: [[2026-10-retrain-results-notes]]
- updated: index.md
- contradictions: none (text moved unchanged from the results page, version 44)

## [2026-10-29] update | Chinese v4 supplementary audio + Gemma on the talks; Japanese hard set
- updated: [[2026-10-retrain-results-notes]] (new section "Chinese v4: Gemma on the talk sets, + 2 s silence and TED intro cut"; Japanese hard-set table; stale "no Gemma on talks / Japanese" lines replaced)
- key facts: ranking unchanged under + 2 s and intro cut; + 2 s only moves Hibiki where it was truncated (control Gemma 46.5 → 83.4, still below ST 85.0); intro cut mostly lowers latency; Japanese hard set (216) ST .802 / sense .560 > word-align .760 / .431, Hibiki truncates 106 (padded: best sense .704, XCOMET .793 < ST .806). Same numbers as results page v52.
- contradictions: none

## [2026-10-29] update | German final audio on tst-COMMON / Simul-tst
- updated: [[2026-10-retrain-results-notes]] (German section: final-audio table, intro cut + 2 s in one run, all five systems with MetricX and Gemma; the replaced separate + 2 s and intro-cut-only rows kept in a second table; Hibiki / EAST added to the intro-cut table)
- key facts: the final audio removes the English start on the intro music (word-align 10 → 1 of 27 talks, Simul-MuST-C 6 → 0; Simul-MuST-C tst-COMMON XCOMET .767 → .873, 17.9 → 1.8 s); Hibiki > ST on every metric at 2.4× ST's latency; Hibiki ACL + 2 s MetricX 3.08 / Gemma 67.1. Same numbers as results page v66. EAST / Simul-MuST-C are still the unfixed-punctuation models.
- contradictions: none

## [2026-10-29] create | v3 / v3c retired, disk cleanup
- created: [[2026-10-v3-retired]] (why v4 replaces v3: 956 vs 3,521 lemmas; what v3c showed; what was deleted on 2026-10-29 with paths and sizes, what was kept)
- updated: index.md (new entry)
- key facts: cleanup job 10980487 deleted 23 v3 / v3c, 5 German pre-word-cut / v3, 4 seed-1 and 3 ta12k checkpoints, Qwen3.5-122B, 848 GB of git tmp_pack files, the September oracle-probe checkpoint and YODAS-Granary (622 GB); v3 / v3c data kept (about 6 GB). User data 91 % → 59 %, group data 100 % → 89 %.
- contradictions: none

## [2026-10-29] update | Japanese EAST / Simul-MuST-C with the punctuation fix
- updated: [[2026-10-retrain-results-notes]] (Japanese section: punctuation-fixed EAST / Simul-MuST-C scores, punctuation check, unfixed rows kept for comparison; the "missing punctuation" explanation corrected)
- key facts: the fix raised sentence-final marks in the outputs (17 % → 62–70 %) but not the scores (Simul-MuST-C XCOMET ACL .578 → .550, Simul-tst .684 → .708, hard .679 → .670, sense .407 → .407); the cause is English word order (verb before object) in the chunk-by-chunk targets. Results page v67.
- contradictions: the 10:10 note "Japanese Simul-MuST-C is low because its outputs have almost no punctuation" was wrong; corrected in place.

## [2026-10-30] update | Japanese Simul-MuST-C-punct hard + 2 s; exit-time requeue rescue
- updated: [[2026-10-retrain-results-notes]] (Simul-MuST-C-punct hard + 2 s: XCOMET .672, sense .398, Gemma 53.4; Simul-tst final finished 27/27, requeued at exit, output checked and backed up)
- key facts: results page v68; the Simul-tst final cell follows once its scoring and metrics finish.
- contradictions: none

## [2026-10-30] update | Japanese results complete
- updated: [[2026-10-retrain-results-notes]] (Simul-MuST-C-punct Simul-tst final: XCOMET .703, MetricX 5.77, Gemma 51.5)
- key facts: results page v69 has every Japanese cell for all five systems (original + final audio, four metrics).
- contradictions: none

## [2026-10-30] update | Japanese Simul-tst BLEU vs reference reordering
- updated: [[2026-10-retrain-results-notes]] (why the Salami BLEU advantage appears in Chinese but not Japanese: chunk order kept in 78 % of Chinese vs 40 % of Japanese references)
- key facts: results page v71 (Japanese key point added; Chinese BLEU-reversal key point added in v70).
- contradictions: none

## [2026-10-30] update | ST hard-set noise check (+ 2 s drop)
- updated: [[2026-10-retrain-results-notes]] (three runs per audio: page run, seed-0 rerun, seed 1; the + 2 s sense drop is run-to-run noise, Chinese XCOMET at most a small drop; seed 0 deterministic on the original audio but not on the + 2 s audio, under check)
- key facts: zh sense + 2 s .613 / .653 / .658 vs original .631 (x3); ja sense .537 / .574 / .593 vs .560 / .560 / .588; not on the results page.
- contradictions: none

## [2026-10-30] update | Japanese baseline target timing
- updated: [[2026-10-retrain-results-notes]] (profile_ja_punct.txt: Japanese EAST / Simul-MuST-C timing matches the Chinese v4 data; Japanese word-align holds 39 % of characters to the last step)
- key facts: last-step share EAST .236 (zh .229), Simul-MuST-C .285 (zh .256), word-align .386 (zh .208, de .153).
- contradictions: none

## [2026-11-04] lint | rename the data-synthesis step "decode" to "timing" (Haoling: "rename this process to timing … in the wiki as well")
- renamed: `consensus-decoding` -> [[consensus-timing]] (new "Name" section: since design v3 the step times the fixed reference and generates no target text; before it was a real reference-free decoder); every link updated, including the link targets in older log entries (their text is unchanged)
- updated: prose in 54 pages (251 lines): decode / decoded / re-decode / decoder -> timing / timed / re-time / timing step; `updated` set on the 47 pages with frontmatter (5 experiment pages have none); WIKI.md gets a Terminology section
- kept: "decode" for model inference (eval decoding, decode steps, loop guard), LLM text generation (JSON-guided / structured / greedy decoding, Hibiki's translation), the July register comparison of text-generation modes, `UnicodeDecodeError`, a quoted commit message; code, path, flag and job names unchanged
- contradictions: none

## [2026-11-18] ingest | hard ambiguity dataset v6 pipeline (DESIGN.md, V5_CHAIN_MAP.md, hard_set_v6_build_20261118, RUN_BOARD 11-18)
- added: [[2026-11-hard-set-v6-pipeline]]
- updated: [[consensus-timing]], [[2026-10-ambiguity-sampler-v3]], [[2026-10-retrain-results-notes]], [[2026-10-v3-retired]], [[2026-10-31-dev-set-audit]], [[hibiki-baseline-vs-paper]], [[synthesis-pipeline]], [[gigaspeech]], [[mfa]], [[babel-cluster]], [[llm-as-a-judge]], [[vllm]] (See also links)
- key facts: v5 ST vs v4 ST on final audio, clean 222: XCOMET .809 vs .803, sense .559 vs .613–.658; control set equal (.871 vs .868). v6 = 119,110 writer requests (160 shards; half 1 = 0–79 on Haoling's account), mining pass 2.4 %; decisions D1–D9; next: items → translate → must-guess → B2 → audio → merge → detection code_v31 → timing SX → D8 → caps.
- contradictions: the wiki had no v4 / v5 hard-set pages; [[2026-10-ambiguity-sampler-v3]] still reads "in progress" (superseded by v4 / v5 builds, not edited); an 11-17 test found no gain from the code_v31 detection prompt, Haoling chose it anyway (noted on the page).

## [2026-11-18] update | v6 pipeline: measured yield + design review
- updated: [[2026-11-hard-set-v6-pipeline]] (yield 0.262 gate items per request on 8 finished shards, corrected estimate ~11k synthetic rows; review section)
- key facts: retry 0.048 vs first try 0.119 items per ending call; 25 % of items are minimal pairs; 20 % of common-pair items on a v5-SAME sense pair; far rows ~5 % estimated.
- contradictions: the page's first estimate (13–14k synthetic rows) used the pair screen's 0.33 rate; replaced.

## [2026-11-18] update | v6 cue = settle word (D15)
- updated: [[2026-11-hard-set-v6-pipeline]] (new section "Cue rule since 2026-11-18 noon")
- key facts: cue = first word from which P(intended) stays ≥ .8 to its sentence end, both sources; 2,108 → 2,486 rows on 11 shards (0.303 per request); labelled cue ≠ settle word in 37 % (v5) / 47 % (v6 pilot) of rows.
- contradictions: replaces D3's "cue at the biggest jump + half the rise" on the same page (kept in the Decisions list as history).

## [2026-11-18] update | v6 pilot review; B2 = Opus 5.5, no major error, score ≥ 85 (D17)
- updated: [[2026-11-hard-set-v6-pipeline]] (step 7 row; new section "Pilot review, 2026-11-18 afternoon")
- key facts: 1,919 pilot rows, three tries: 749 pass with "> 90" (39.0 %), 986 with "≥ 90" (51.4 %) → about 12,100 vs 16,000 synthetic rows before audio / gap / caps; on the same 240 rows Sonnet high passes 30.8 % and v5's Opus 44.6 %, so the lower rate is the reviewer's score scale.
- contradictions: three earlier choices of the same afternoon are superseded (Sonnet high "> 90", Sonnet high "≥ 90", Opus "> 90"); the Yield section's "~11k synthetic rows" used v5's B2 rate of 50 %, the new rule passes about 70 %.

## [2026-12-08] update | results page simplified; its notes moved here
- added: [[2026-12-v6-results-notes]]
- updated: index.md
- contradictions: none

## [2026-12-12] update | results page: EAST and Simul-MuST-C on Usil rows added
- updated: [[2026-12-v6-results-notes]] (model table now lists Hibiki lag 0 (Usil), v6 Usil-long, EAST (Usil), Simul-MuST-C (Usil); build section lists the three later build scripts)
- contradictions: the page notes said "three Usil models"; there are now seven on the page (four baselines + three consensus)
- [2026-12-12] update | results page: hard test v2 removed (7 sets left); [[2026-12-v6-results-notes]] says so, old scores stay in the reports and results.html

## [2026-12-13] lint | coverage gaps since 2026-11-18 (report only, nothing edited)
Haoling asked whether the wiki holds the current state, earlier ideas, both pipelines (consensus timing; ambiguous-data
synthesis) and every ablation. Finding: pages stop at 2026-11-18 except [[2026-12-v6-results-notes]]. Not in the wiki:
- timing pipeline as run now: the v6 final stage (detection + consensus timing), the timing rule "reference", the filters
  (decoder_rules_v5 / candidates / stall / D8), the "still waits" check; the decoder ablation (natural futures, epsilon,
  min-futures, 2026-11-04) and the detection ablation;
- synthesis pipeline as run now: hard set v5 (design, screens, far / mid / low-frequency runs, why v5 < v4 on sense),
  real-speech mining from GigaSpeech, v6 decisions D10-D32 (DESIGN.md), v6t, version C chosen 2026-11-30, top-ups, near quality,
  German waves (w_deu1-4) and Japanese status;
- ablations: data composition (S, H, U, silence arms, Usil, H-long, Usil-long), baselines on C and on Usil (word-align, Hibiki
  lag 2 / 0, EAST, Simul-MuST-C), seed and decode noise (checks_20261209), the long-row plan;
- test sets: hard test v2 (dropped 2026-12-12), GigaSpeech hard v3, the clean-222 audit, MuST-C dropped, speech-only YAAL.
Proposed fix: one page per item above plus index / Key findings; waits for Haoling's go.

## [2026-12-13] lint | fact check of the six new pages against their sources
About 280 numbers checked on [[timing-pipeline]], [[2026-11-decoder-ablation-v4]], [[ambiguity-data-synthesis]],
[[2026-11-hard-set-v6-pipeline]] (sections added 12-13), [[2026-11-hard-set-v5]] and [[2026-11-test-sets-and-eval-rules]].
Fixed: final-stage cost vs canary (15.6 vs about 14 GPU-h per 1,000 rows, not "twice"); arm D's cue rule (.7 instead of .8,
.5 bit instead of .3); what `--draw-first` does; reserved ids 1,855 -> 1,857 after two rows were added; the 38 % detection-list
share is of same-sentence early rows. Source paths not changed (many folders moved to archive/ the same day).

## [2026-12-13] ingest | backfill: both pipelines, v5, v6, ablations, test sets, German, ideas (Haoling: "Yes, fill them in")
Fills every gap of the 2026-12-13 lint entry. Six writers, then two fact checkers (about 650 numbers checked, 16 fixed).
- new concepts: [[timing-pipeline]], [[ambiguity-data-synthesis]], [[idea-log]]
- new experiments: [[2026-11-decoder-ablation-v4]], [[2026-11-hard-set-v5]], [[2026-11-test-sets-and-eval-rules]],
  [[2026-12-data-composition-ablation]], [[2026-12-long-rows]], [[2026-12-baselines-on-v6]], [[2026-12-seed-and-decode-noise]],
  [[2026-12-german-v6]]
- updated: [[2026-11-hard-set-v6-pipeline]] (D10-D32, the arms, version C chosen 2026-11-30, v6t, near quality, bug hunt;
  old claims marked, not deleted), [[consensus-timing]] and [[synthesis-pipeline]] (pointers to the current pipelines),
  [[2026-12-v6-results-notes]] (see-also links), index.md (new "start here" line under Key findings; 11 new entries)
- contradictions flagged on the pages, not resolved: Usil-long's "reference" removals 937 (rows whose only flag is "reference",
  Usillong_report.md) vs 938 (grown rows flagged "reference", why_filtered); a seed-0 rerun said to repeat the draw in older
  notes but shares only 2-9 % of sentences (checks_20261209); score_exclude_20261130 excludes a broken node, not items.
- open, not decided: whether Usil is the paper's main system; which ρ Haoling picked (not recorded).
- paths: 54 finished folders moved to CMU_research_SMT/archive/<name> on 2026-12-12 (archive/README.md); 145 local paths
  in 10 pages now point there. BABEL paths keep their old form.

## [2026-12-13] lint | stale statuses, Mac / BABEL guide, wave names
Done after two cold-read tests (one repo-only, one that had to reach BABEL and read a real case).
- updated: index.md (8 stale index lines: Usil-xl (two lines), design v3, German, [[2026-09-hibiki-qwen36-matched]],
  [[2026-09-east-simulmustc-pool-regeneration]], [[2026-09-v3json-oracle-probe-35k]], [[2026-09-suffix-icl-v3-50cases]];
  the outcomes come from RUN_BOARD and the later pages each line now names)
- updated: those four pages plus [[2026-10-ambiguity-sampler-v3]] (adopted; not the v3 data release retired 10-29),
  [[2026-12-long-rows]] (Usil-xl at 14:01: 7,535 rows reviewed, timing running; 10,292 is the grown count before MFA and
  review), [[2026-12-german-v6]] (all four waves timed, freeze passed, Usil-de built, training released), [[consensus-method-evolution]] (v5 35k done)
- updated: [[timing-pipeline]] (new section "Wave names and where each row's files are": wave table, per-row file paths,
  `SYN` ids in every wave, verbose-log markers), [[babel-cluster]] (log in with `ssh babel` = login2 only; login-node
  etiquette; `/data` only from a job)
- paths: the Mac base path `/Users/haolingpu/Desktop/research/CMU_research_SMT/` became `CMU_research_SMT/` in 6 pages.
- repo: AGENTS.md got "Where things are: Mac, BABEL login node, BABEL compute node" (paths checked on BABEL 2026-12-13);
  its audio / latency rules now separate talks (2 s pad, LongYAAL) from sentence sets (5 s pad, speech-only YAAL).
- not changed: the lag-0 vs lag-2 comparison and the talk p-value contradiction are already in [[2026-12-baselines-on-v6]].

## [2026-12-16] ingest | Single-sentence pivot (status page)
- new: [[2026-12-single-sentence-pivot]] (sources: TSC/REPORT_zh.md, ASSEMBLY_zh.md, DATA_PLAN_v2_zh.md, PLAN_20261215_after_meeting.md, phase1_20261216/DESIGN.md + PHASE0_RESULTS.md, long_rows_20261215/README.md, test_topup_20261216/README.md, RUN_BOARD)
- updated: index.md; back-links in [[2026-12-long-rows]] and [[2026-12-data-composition-ablation]]
- Haoling asked for it (2026-12-16 ~02:00) so Codex can check the progress; the hourly checks keep it current.
- correction recorded: Siqi's long table is the same GigaSpeech XL audio as the v3 miner's pool (no new sentences by itself).
- 06:40 update: BABEL maintenance 12/16 (offline all day, back 12/17); waiting jobs and the after-maintenance checks recorded on the page.
- ~13:30 update: Delta checked (no inputs there, nothing moved); top-up Sonnet screen written and calibrated on v3's E set (93 % of v3's same-sentence items kept); ~14:30: review GO with changes applied, re-calibrated with pinned settings: 95 %.
- ~13:28 update: second reader (Claude) on Codex's NoX cue audit (nox_cue_audit_20261216/claude_review/REVIEW.md): speech far 0/30 must wait to the labelled cue under both readers; loss is in the labels (cue late, other sense not live), not in ST timing; 5+ chunk waits only in synthetic far (7/30); proposed a labels-only minimal-change plan, nothing run.
- 14:49 update: BABEL back after the maintenance, queue intact; phase-1 follow-ups done, Gemma running; draw 2 queued; scan part_a 48/157; ms1c_filter failed at its md5 gate (bare-hash file), fix under review.
- 15:40 update: ms1c_filter resubmitted (11529876); phase-1 Gemma done; draw 2 half scored, SwapX hard failed on babel-p9-24 (relaunch next call); scan part_a 58/157.
- 15:50 update: Sonnet screen on the NoX cue audit (136 agreed rows): fails in both draws (hard kept 54 / 52 of 68, 62 needed; not hard filtered 61 / 57, 55 needed). Causes in nox_cue_audit_20261216/claude_review/screen_check/FAILURE_ANALYSIS.md: the gloss pair is not the audits' question on 17 hard rows; Chinese judgement both ways. Fixes proposed, not applied.
- 16:10 update: draw-2 SwapX hard relaunched (11529964/65, babel-p9-24 excluded); ms1c_filter stopped: 1,943 of 4,998 rows pass (< 2,500, timing rules fail 37.9 %), waits on Haoling; phase-1 draw 1 fetched and scored (PHASE1_RESULTS.md, being checked); scan part_a 66/157.
- 16:47 update: no failures; draw 2 waits only on A's and B's hard sets (decoding); B's SwapX rows match the local rebuild (2,347 cross rows, same sha256); scan part_a 75/157; secondary_phase1.py fixed after review round 1 (D1 split into late / no full stop), round 2 running.
- 17:33 update: no failures; both draw-2 hard inferences were preempted (A's restarted, B's queued), so the draw-2 diagnostic waits; scan part_a 83/157; PHASE1_RESULTS.md revision 2 built, its final check found 3 number errors and over-strong readings, being fixed.
- 17:46 update: PHASE1_RESULTS.md revision 2 got its final-check fixes (3 number errors, ~14 over-strong readings; new reviewed-pending script extra_checks_phase1.py for T - U, the content split and s.3's D1 caveat). Results entry added to [[2026-12-single-sentence-pivot]] section 3; index line updated. Re-check of the fixes running (wf_cfdd2e08-a0c).
- 18:40 update: no failures; A's draw-2 hard inference was preempted again, so A's and B's both wait in the preempt queue (the draw-2 diagnostic waits); scan part_a 90/157. PHASE1_RESULTS.md re-check (wf_cfdd2e08-a0c) done: 21 of 22 findings confirmed and applied (A - B +5.2 -> +5.1, noise limits in items, equality with U not shown, the D1 "against B" reading dropped, hard222 COMET-22 SD / CV computed by extra_checks_phase1.py); review of these changes running (wf_c27af9b1-12a).
- 18:44 update: review of the re-check fixes (wf_c27af9b1-12a, code + document lenses with second readers, both GO with changes; no number wrong, the six hard222 COMET-22 values recomputed blind). The results entry in [[2026-12-single-sentence-pivot]] section 3 is replaced by the re-checked one (A - B exact-count +5.1, equality with U not shown, joined sentences "may add" to A's lateness against B and T alike, not stated as fact). The page's md5 line for build_table_phase1.py now notes its docstring-only change (572b5c38c897; edited 18:21, logged here).
- 19:40 update: no failures; draw 2 scored (A, B hard sets done), the check script started the draw-2 `end_completion_diag.py` run (11531015); Phase 1 on hold (data audit first, `data_audit_20261216/`), so its draw-2 numbers are not written up; scan part_a 95/157.
- 20:40 update: no failures; draw-2 diagnostic 11531015 done (Phase 1 on hold); scan part_a 96/157 (slow: preempt Priority; not moved to lilab, which serves the forked session's natural arm v6f5sGsil). Data audit: `data_audit_20261216/PLAN.md` (46 % of NoX hard by both readers; 80 % of synthetic rows open with a FORMS phrase); label correction with the unchanged Sonnet screen being built.
- 21:40 update: no failures; scan part_a 99/157; natural-arm select done (forked session); the forked session runs v7 writer tests (draft + revised arms); Sonnet relabel screen of the 12,705 NoX rows running on the Mac (`data_audit_20261216/relabel/`).
- 22:40 update: scan part_a 101/157; 6 detection tasks failed fast on babel-u9-24 / babel-x5-32 (driver resubmits; diagnosis + node exclusion in review); two forked-session lilab failures reported to it; relabel screen 167/255 batches.
- 23:12 update: /data/user_data/haolingp at its 11 TB quota; all scan failures were EDQUOT (not bad nodes); part_a driver stopped and 8 tasks held (max 3/8 submissions spent); deletion decision pending Haoling.
- 23:45 data audit: NoX relabel done with the unchanged Sonnet screen, 12,653 / 12,705 rows (`data_audit_20261216/relabel/nox_labels_v1.tsv`, $71.25): wait on 68 % of synthetic and 36 % of speech rows; 2,761 synthetic rows not called wait; template openers equally common among kept and not-kept rows (82 % / 81 %).
- 23:52 update: no new failures; scan part_a paused (quota), 101/157; relabel done; deletion decision pending Haoling.
- 12-17 00:50 update: NoX-Pad step 1 done (train-inference mismatch confirmed: a short last clip gets 2-10 audio tokens in training, 12 at inference); build job 11533215 (`nox_pad_20261217/`, Haoling + Codex plan); training waits for /data/user_data room. Natural arm v6f5sNsil keeps the old version (Usil timing, unpadded); in review.
- 12-17 00:53 check: no new failures; NoX-Pad build passed its data checks on all 12,705 rows (9,908 padded), token check running; scan paused (quota).
- 12-17 01:40 check: NoX-Pad built + token check passed (md5 093fe3a7); training waits for inodes (0 free); natural arm started (draw 11533527, driver 11533528); no new failures.
- 12-17 02:40 check: cleanup v2 done (667 GB free); NoX-Pad training 11533915 + eval waiter 11533916 submitted; natural draw done (35,000 items), cut 11533564 failed before the cleanup ended, resubmit next check.
- 12-17 03:40 check: NoX-Pad training running; natural cut failed on a df flag bug (fix in review); scan part_a resumed.
- 12-17 04:40 check: NoX-Pad trained, evals launched; natural cut done (35,000 clips), MFA running; scan part_a 108/157.
- 12-17 05:40 check: NoX-Pad evals all but tst done; natural select 26,000 rows, translation running; scan part_a 123/157.
- 12-17 06:40 check: NoX-Pad waits on tst only; step-4 scripts copied, follow-ups held; natural translating; scan part_a 129/157.
- 12-17 07:40 check: NoX-Pad evals all scored; step-4 follow-ups 11535428-34 submitted; natural translating; scan 129/157.
- 12-17 08:05: NoXCp (wave wnoxc) started by the forked session after Haoling's OK; natural keeps the old version.
- 12-17 08:40 check: natural translation complete; babel-w9-26 failed NoX-Pad Gemma jobs and 9 wnoxc timing tasks in 1 s (checking / reported).
- 12-17 09:40 NoX-Pad draw 1: end-of-speech failures 34.6 % -> 7.6 %, Gemma +1.27; sense on GigaSpeech v3 -0.032 (guardrail fails); YAAL vs Usil +144/+201 ms on two sets.
- 12-17 10:05 check: natural completion + pad installed; natural decode table done (25,999 rows); NoX-Pad RESULTS.md reviewed GO; scan driver successor to check.
- 12-17 10:40 check: scan part_a driver died on babel-w9-26; exclude fix in review, restart next ssh. Natural waits behind wnoxc.
- 12-17 11:40 check: scan part_a restarted (w9-26 excluded for driver, detection, merge); natural waits behind wnoxc; no new failures.
- 12-17 12:40 check: scan part_a 145/157; wnoxc timing continues; natural waits; one 1-s failure on babel-w9-24 (watch).
- 12-17 13:40 check: scan part_a 154/157; babel-x5-32 suspect (4 fast failures), wnoxc fork told; natural waits.
- 12-17 14:40 check: scan part_a all 157 shards complete, merge done; part_b at the next check (cap 4). Natural waits behind wnoxc.
- 12-17 ~14:45: Usil-Pad + baselines-pad approved by Haoling, queued after natural.
- 12-17 15:40 check: scan part_a DONE (far 158 + far(7) 31, middle 641, near 4,468); part_b started (cap 4); Sonnet screen next.
- 12-17 16:40 check: part_b running (4/1,382); Sonnet screen on part_a started (2,102 items); wnoxc slow, natural waits.
- 12-17 17:20: Sonnet screen on part_a done; selected far 29 / middle 177 / near 60; far is short.
## [2026-12-17] update | natural: no silence step, renamed v6f5sNatCp; wnoxc driver died on babel-w9-26, final_drive.sh excludes it
## [2026-12-17] update | natural NatCp + final_drive.sh exclude installed on BABEL; wnoxc driver restarted
## [2026-12-17] check | 17:43 PST: no failures; natural step 4 setup started, step 5 waits for wnoxc
## [2026-12-17] check | 18:40 PST: no failures; wnat2 SETUP_OK; natural waits for wnoxc; part_b 15/1,382
## [2026-12-17] check | 19:40 PST: nothing to repair; wnoxc 4 tasks running; natural waits; part_b 16/1,382
## [2026-12-17] check | 20:40 PST: nothing to repair; wnoxc 126 done; natural waits; part_b 20/1,382
## [2026-12-17] update | part_b queue_cap 4 -> 12 (Haoling)
## [2026-12-17] check | 22:05 PST: nothing to repair; wnoxc cancels are by design; part_b cap 12 in effect; no Usil-Pad recorded
## [2026-12-17] check | 22:40 PST: nothing to repair; wnoxc timing tasks all done, report pending; part_b 22/1,382
## [2026-12-17] check | 23:40 PST: wnoxc FINAL_REPORT (12,705 timed); natural wnat2 final stage started; part_b 27/1,382
## [2026-12-18] check | 00:40 PST: nothing to repair; NoXCp train pending; wnat2 detection 12/813; part_b 36/1,382
## [2026-12-18] change | natural wnat2 queue cap 10 -> 20 (Haoling)
## [2026-12-18] check | 01:40 PST: 24/24 preempt running slots; NoXCp training blocked by our own limit -> part_b pause planned
## [2026-12-18] submit | NoX-Pad baselines (word-align, Hibiki; no silence + pad); part_b paused for NoXCp training
## [2026-12-18] check | 02:40 PST: NoXCp training running; NoX-Pad baselines built; wnat2 detection 74/813
## [2026-12-18] check | 03:40 PST: NoXCp training done; 6 NoXCp eval jobs failed on babel-w9-26, resubmitted; wnat2 detection 99/813
## [2026-12-18] check | 04:40 PST: word-align baseline trained; w9-26 excluded in the eval launchers; NoXCp evals 5/7; wnat2 137/813
## [2026-12-18] check | 05:40 PST: Hibiki baseline trained; babel-p5-16 excluded for wnat2; NoXCp evals 6/7; wnat2 176/813
## [2026-12-18] check | 06:40 PST: nothing to repair; NoXCp 6/7; baselines 6/7 and 4/7; wnat2 208/813
## [2026-12-18] check | 07:40 PST: NoXCp evals 7/7 (fork told); word-align 7/7, Hibiki 6/7; wnat2 237/813
## [2026-12-18] check | 08:40 PST: baselines all scored, follow-ups (Gemma, YAAL, diag) submitted; wnat2 278/813
## [2026-12-18] result | NoXCp: full stops on time (+12.9 points) and faster, but Gemma -1.75 vs NoX-Pad (guardrail fails)
## [2026-12-18] check | 09:40 PST: Hibiki Gemma v3 resubmitted off babel-p5-24; other baseline follow-ups done; wnat2 320/813
## [2026-12-18] result | NoX-Pad baselines: consensus-ST beats word-align everywhere; ~equal to Hibiki on sentence sets (Hibiki 1.3-2.4 s slower), best on all talks
## [2026-12-18] check | 11:40 PST: nothing failed; wnat2 393/813; part_b stalled on priority; top-up step 2 prep started
## [2026-12-18] top-up | part_a blind reading: 222 of 266 pass both readers (far 23, middle 123, near 50 provisional)
## [2026-12-18] analysis | Usil / NoX-Pad / NoXCp recomputed on no-cross items (completion_retime_20261217/nocross_20261218): NoX-Pad = Usil in Gemma (-0.07), NoXCp -1.65 (bound -2.73)
## [2026-12-18] test set | GigaSpeech cross-sentence set (166, speech only) built; all arms + baselines scored by class without cross items (nocross_20261218/RESULTS.md)
## [2026-12-18] check | 12:40 PST: nothing failed; wnat2 detection 421/813; part_b 109/1,382 waiting
## [2026-12-18] check | 13:40 PST: nothing to repair; wnat2 detection 459/813 (~38/h); part_b 109/1,382
## [2026-12-18] data | v7w: second v7 writer run packaged for Wilson (30,151 requests, 40 shards); staged; message for Haoling to send
## [2026-12-18] check | 14:40 PST: no repair (wnat2 TIMEOUT on x5-32, driver resubmits); wnat2 detection 499/813
## [2026-12-18] check | 15:40 PST: no repair; wnat2 detection 536/813; pool speech screen (9,317 rows) running
## [2026-12-18] check | 16:40 PST: no repair; wnat2 detection 578/813; pool screen 172/187
## [2026-12-18] result | unused speech pool screened: 9,317 rows, wait 3,353 (near 2,840 / middle 400 / far 113); all hard speech 3,838 / 715 / 237
## [2026-12-18] check | 17:40 PST: no repair; wnat2 detection 605/813; part_b 110/1,382
## [2026-12-18] data | part_b detection split: Wilson's account takes shards 500-1381 (recipe pushed 23addd61); our driver's elsewhere rule installed
## [2026-12-18] check | 18:40 PST: no repair; babel-n9-32 failed 3 more wnat2 detection tasks (diagnose next check); wnat2 detection 628/813
## [2026-12-18] check | 19:40 PST: no new failure; babel-n9-32 confirmed bad (4/4 vLLM not healthy), exclude edit in review; wnat2 detection 668/813
## [2026-12-18] check | 20:40 PST: babel-n9-32 and babel-x5-32 added to the wnat2 / part_b job files' exclude lists; wnat2 detection 708/813; wilsonz not started
## [2026-12-18] build | mix A speech rows: 4,477 (near 2,000 hard; middle 715 hard + 893 not hard; far 237 hard + 632 not hard), review GO
## [2026-12-18] check | 21:40 PST: no failure; wnat2 detection 741/813; part_b 112/1,382; wilsonz not started
## [2026-12-18] page | v7 on the pipeline web page (v7_pipeline.html + index v7 section, yellow = new); review fixes 5 claims; version 1797660344-1163
## [2026-12-18] check | 22:40 PST: no failure; wnat2 detection 771/813; part_b 112/1,382; wilsonz none
## [2026-12-18] check | 23:40 PST: no repair; wnat2 detection 810/813, timing queued; part_b 115/1,382 (1 fail on p5-16, driver retries)
## [2026-12-18] update | v7w writer + part_b 500-1381 move from Wilson to 雨林 (YULIN_PROMPT.md, review GO); cross-sentence Sonnet screen handed to its own session
## [2026-12-19] update | night supervision: hourly check adds 雨林's v7w + part_b runs, 雨林's Sonnet pass (Slack DM), cross-sentence screen
## [2026-12-19] check | 12-19 00:56 PST check: no repair; wnat2 timing 7/325; part_b 122/1,382; 雨林 v7w 24 running (34/40 shards started, 4,897 first halves), run B queued; tarball not yet; /data/user_data/haolingp 97 % full (374 GB free).
## [2026-12-19] audit | Sonnet screen of all 9,498 cross-sentence rows: 4,663 wait (49 %), 4,030 true cross (synthesized 3,094 of 4,514, speech 936 of 4,984); $53.27; data_audit_20261216/cross_screen_20261219
## [2026-12-19] check | 12-19 01:56 PST check: no repair; wnat2 timing 12/325; part_b 129/1,382; 雨林 v7w 14,129/30,151 first halves, run B 4/882; 雨林's tarball in place (2,241,896 B, 04:06 EST), fetch next check; cross screen verified (4,663 wait / 4,030 true cross).
## [2026-12-19] check | 12-19 02:56 PST check: no repair; wnat2 timing 16/325; part_b 131/1,382; 雨林 v7w 23,252/30,151 first halves. 雨林's Sonnet pass fetched + scored: v7r wait 2,793/6,259, kept after naturalness 2,584 (near 1,463 / mid 684 / far 437) vs ~3,800 expected; old wait rows 382/7,374 BROKEN; v7r_post/README.md. Steps 5-6 wait for Haoling.
## [2026-12-19] check | 12-19 03:56 PST check: no repair; our preempt tasks all wait on Priority (timing 17/325, part_b 131/1,382, no gain this hour; lilab excluded by fs_decode.sbatch, no normal QoS: nothing to move); 雨林 v7w 26,474/30,151 first halves, run B 4/882.
## [2026-12-19] check | 12-19 04:56 PST check: no repair (2 never-started wnat2 timing tasks cancelled by the driver); wnat2 timing 22/325; part_b 131/1,382; 雨林 v7w 27,070/30,151 first halves, run B 4/882.
## [2026-12-19] check | 12-19 05:56 PST check: repair: babel-w9-20 excluded from wnat2 timing/detection (3 tasks failed in 11-38 s, qwen38 launcher exited; exclude_w920_20261219.py, review GO; 9 pending arrays updated); wnat2 timing 28/325; part_b 131/1,382; 雨林 v7w 27,139/30,151 first halves, 3,445 judged; run B 4/882.
## [2026-12-19] check | 12-19 06:56 PST check: no new failure, no repair; manifest correction appended (w9-20 per-task updates were no-ops); wnat2 timing 30/325; part_b 131/1,382; 雨林 v7w 20,479 judged, run B 4/882.
## [2026-12-19] check | 12-19 07:56 PST check: no repair; wnat2 timing 35/325; part_b 131/1,382; 雨林 v7w 37,346 judged lines, run B 4/882.
## [2026-12-19] check | 12-19 08:56 PST check: no repair; wnat2 timing stuck at 35/325 this hour (Priority; ~3.5 tasks/h since 02:56 PST); part_b 132/1,382; 雨林 v7w 5/40 shards finished, run B 5/882.
## [2026-12-19] check | 12-19 09:56 PST check: no repair (1 preemption); wnat2 timing 38/325; part_b 135/1,382; 雨林 v7w 18/40 shards finished, run B 5/882.
## [2026-12-19] check | 12-19 10:56 PST check: no repair; wnat2 timing 44/325; part_b 139/1,382; 雨林 v7w 33/40 shards finished, run B 10/882.
## [2026-12-19] check | 12-19 11:50 PST check: no repair; wnat2 timing 55/325; part_b 145/1,382; 雨林 v7w 34/40 shards finished, run B 15/882.
## [2026-12-19] decision | 12-19 ~12:10 PST Haoling: cross set = 4,030 true-cross waits (cross_set_v1_ids.txt); 633 own-sentence waits kept (hard) -> single-sentence pool after a sentence cut (not done); middle/far hard counts in mix_A README (3,409 / 1,735).
## [2026-12-19] check | 12-19 11:57 PST check: no failure, no repair; wnat2 timing 55/325 (5 running); part_b 145; 雨林 v7w 34/40, run B 15/882.
## [2026-12-19] decision | 12-19 ~12:05 PST Haoling: do not drop old not-hard synthesized rows yet; tagged old vs new in mix_A_20261218/synth_v1/synth_rows.tsv (review GO); no new writer run before v7w's screen.
## [2026-12-19] update | 12-19 ~12:15 PST: data distribution (training + test, near/middle/far x synthesized/speech) in data_audit_20261216/DISTRIBUTION_20261219.md; main-system question: NoX-Pad (ties Usil, no 2 s silence) not NoXCp (Gemma -1.6); far short in training (hard 1,735) and test (GigaSpeech same-sentence far 85 vs 200).
## [2026-12-19] update | 12-19 ~12:25 PST: DISTRIBUTION_20261219.md rewritten as a data inventory (Haoling: not per training set). Hard rows: speech 3,838 / 715 / 237, old synthesized 2,588 / 2,010 / 1,061 (not hard 1,241 / 1,049 / 749, 278 of them BROKEN), v7r 1,463 / 684 / 437; v7w ~+2,400 / 1,350 / 1,000 to come. New Qwen speech scan estimate from part_a (5,000 sentences -> 181 middle, 31 far, 35 GPU-h): 50k sentences ~350 GPU-h -> ~1,800 middle, ~310 far. Haoling considers asking Siqi to run one; part_b's surplus (~1,600 middle, ~270 far vs test need ~65 / ~115) could feed training if the test exclusion became per chosen item (her call).
## [2026-12-19] decision | 12-19 ~12:40 PST Haoling: part_a / part_b screen-passing rows past the test quota (~100-200 per bucket) go to training (leak rule per chosen test item's recording); new 50k-sentence GigaSpeech speech scan for training middle / far, run by 思琦 (package data_audit_20261216/speech_scan_20261219/, recipe data/recipes/speech_scan_detect/; in review, not started)
## [2026-12-19] check | 12:44 PST: no failure; wnat2 timing 63/325; part_b ours 155, 雨林 25/882; v7w 34/40; speech scan input build 11561845 pending; /data/user_data/haolingp 97 % full
## [2026-12-19] update | 13:20 PST: speech scan input built (50,000 sentences, 12,531 recordings) and branch speech-scan-detect pushed; ready to send to 思琦. Haoling asks whether speech far must match near/middle; answered (weak 1+2 rows: own-chunk 101 = no wait; cross far 235 = real waits but cross is ablation-only)
## [2026-12-19] decision | ~13:25 PST Haoling: "Accept fewer far": speech far stays smaller; no weak rows counted as far; cross rows stay ablation-only; far mostly synthesized
## [2026-12-19] ingest | Progress since the 2026-12-15 meeting (Haoling: write everything since the meeting into the wiki)
- added: [[2026-12-progress-since-1215-meeting]]
- updated: [[2026-12-single-sentence-pivot]] (link at the top), [[2026-12-data-composition-ablation]] (link under Sources), index.md
- contradictions: none found; numbers copied from the sources listed in the page's frontmatter
## [2026-12-19] lint | fact check of [[2026-12-progress-since-1215-meeting]] (Sonnet agent, ~120 claims): 8 fixed (BROKEN 382 includes speech, word-align / Hibiki ranges per system, 15 writer examples, NoXCp 12,389 rows, wnat2 draw 20,000 + 15,000, screen 79-89 % over three draws, top-up includes some near)
## [2026-12-19] check | 13:57 PST (16:57 EST): no repair (1 preemption, 4 driver cancels); wnat2 timing 92/325; part_b ours 191, 雨林 run B 50/882; v7w 36/40 shards finished, all 30,151 first halves; speech scan out/ empty (思琦 not started); /data 97 %
## [2026-12-19] check | 14:57 PST (17:57 EST): no repair; wnat2 timing 124/325; part_b ours 228, 雨林 run B 74/882; v7w 36/40 finished (4 running); speech scan not started
## [2026-12-19] check | 15:57 PST (18:57 EST): no repair; wnat2 timing 144/325; part_b ours 244, 雨林 run B 88/882; v7w 36/40 finished; speech scan not started
## [2026-12-19] check | 16:57 PST (19:57 EST): no repair; wnat2 timing 170/325; part_b ours 261, 雨林 run B 103/882; v7w 38/40 finished; speech scan not started
## [2026-12-19] check | 17:57 PST (20:57 EST): nothing failed; wnat2 timing 202/325; part_b ours 280, 雨林 run B 121/882; v7w 38/40 finished; speech scan not started
## [2026-12-19] check | 18:57 PST (21:57 EST): 雨林's v7w writer COMPLETE (30,151/30,151 first halves, 0 aborted, 254 GPU-h, writer 883f725d = v7c); step 6 (items, filters, Sonnet screen) waits for Haoling. Ours: nothing failed; wnat2 timing 228/325; part_b ours 300, 雨林 run B 139/882; speech scan not started
## [2026-12-19] check | 19:57 PST (22:57 EST): repair: babel-p5-16 (7 part_b detection failures in 13-14 s) appended to part_b fs_detect.sbatch --exclude (+ job_files.sha256, backup, pending task ExcNodeList); wnat2 timing 254/325; part_b ours 318, 雨林 run B 153/882; speech scan not started
## [2026-12-19] check | 20:57 PST (23:57 EST): no repair (1 wnat2 timing TIMEOUT on x5-20, driver resubmits); p5-16 log = vLLM not healthy; wnat2 timing 296/325; part_b ours 340, 雨林 run B 165/882; speech scan not started
## [2026-12-19] update | v7w step 6 started (Haoling: Sonnet pass on Haoling's login): items 14,037, same sentence 11,690 (near 5,671 / mid 3,383 / far 2,636), gates as v7r, 234 + 293 batches running; v7r.26 / v7r.35 note from 雨林 = already rerun 12-19
## [2026-12-19] check | 21:59 PST (00:59 EST): wnat2 timing done, natural chain at word-align (11566833); no repair; part_b ours 364, 雨林 run B 185/882; v7w Sonnet pass started (screen 1/234, natural 7/293); kept_v7w.py review GO
## [2026-12-19] check | 22:57 PST (01:57 EST): natural filter 11567389 stopped by design: only 7,444 long rows pass (8,000 per kind; 15,789 in all, short 8,345); wnat3 top-up vs train on what passes waits for Haoling; v7w naturalness 293/293, screen 60/234 (v7w.40/.41 to rerun); part_b ours 395, 雨林 201/882
## [2026-12-19] decision | Haoling: training sets ~12,000 rows; natural arm 6,000 long + 6,000 short (no wnat3), word-align + Hibiki on the same rows; main and downstream sets ~12,000 too
## [2026-12-19] decision | Haoling: v7r + v7w kept rows go downstream tonight (translation -> timing); timing recipe NoXCp (sentence-end completion)
## [2026-12-20] check | 02:59 EST: no failures; natural 12k training pending; wv7r translating; part_b 404 + 212; v7w screen 128/234
## [2026-12-20] check | 03:56 EST: natural 12k training running, both baselines submitted; wv7r translated, must-guess submitted; v7w screen 191/234
## [2026-12-20] result | v7w Sonnet pass: 6,570 kept rows (near 3,276 / mid 1,864 / far 1,430), $86 total; wave wv7w set up
## [2026-12-20] check | 04:56 EST: natural 12k training done, evals running; wv7r TTS synthesized; wv7w translating; part_b 435 + 231
## [2026-12-20] check | 05:56 EST: NatCp evals all but tst done; wv7r final setup; wv7w translated, must-guess; part_b 454 + 247
## [2026-12-20] run | 06:24 EST: wv7r timing (NoXCp) started; NatCp Gemma + YAAL submitted; wv7w must-guess 4,395 -> B2
## [2026-12-20] check | 06:56 EST: only preemptions; NatCp follow-ups ended; word-align training running; wv7r detection 9/36; wv7w TTS queued
## [2026-12-20] result | NatCp (natural 12k) first Gemma: lower on hard/control at ~200-400 ms lower YAAL; Simul-tst +0.57 over Usil; baselines pending
## [2026-12-20] check | 07:56 EST: wv7w TTS shards 7-8 failed on babel-p5-16 (/tmp full), repair in review; NatCp word-align trained, evals running
## [2026-12-20] repair | 08:29 EST: wv7w TTS shards 7-8 resubmitted (11571284) + MFA 11571285 + merge 11571286
## [2026-12-20] check | 08:56 EST: only preemptions; wv7r timing running (0/15 done); wv7w TTS repair jobs ended; NatCp word-align evals running
## [2026-12-20] run | 09:26 EST: wv7w merged 2,692 rows (near 1,330 / mid 984 / far 378); wave table 11571936; wv7r timing 9/15
## [2026-12-20] check | 09:56 EST: wv7r timing 15/15 done; wv7w setup; NatCp word-align evals done, Gemma follow-ups in review
## [2026-12-20] run | 10:14 EST: NatCp word-align Gemma + YAAL submitted (report_natcpB); wv7r report job; wv7w SETUP_OK, go after wv7r's driver
## [2026-12-20] check | 10:56 EST: wv7r fully timed (1,136/1,136); wv7w detection + timing started (driver 11572712); word-align Gemma v3 done
## [2026-12-20] check | 11:56 EST: no failures; wv7w detection 17/85; word-align Gemma ended (check on fetch); Hibiki training pending
## [2026-12-20] result | 12:26 EST: natural arm word-align Gemma: consensus-ST +6.8 on hard222 (single+same), +3.6 to +5.2 elsewhere, talks +4.5 to +5.7; WA 230-425 ms faster
## [2026-12-20] check | 12:56 EST: 3 part_b detect tasks failed on babel-o9-28 (driver resubmits); wv7w detection 39/85; Hibiki pending
## [2026-12-20] audit | single test items: 176 hard / 26 weak / 16 not hard; NatCp 38 % vs 52-59 % right on hard, equal on easy
## [2026-12-20] check | 13:56 EST: babel-o9-28 vLLM not healthy (part_b retried); wv7w detection 62/85; Hibiki pending
## [2026-12-20] decision | clean 222 hard subset: 176 headline items kept, 42 weak / not-hard removed (id list; files unchanged)
## [2026-12-20] check | 14:56 EST: hard176_cells failed (item-score glob), fixed to run per system; part_b 1 preemption; wv7w detection 79/85; Hibiki pending
## [2026-12-20] decision | gap-2 main set: near gap 1 + cue before 2.88 s leave training, v7 middle/far join; test near = gap 2 with cue after 2.88 s
## [2026-12-20] result | near gap-2 test top-up: screen 711 -> 265 pass; 170 read blind, 115 ok for both (85 gap 2 for both)
## [2026-12-20] check | 15:27 EST: no failures; census, page rerun, v7 word-align submitted; wv7w timing queued (0/34)
## [2026-12-20] decision | consensus first: the gap-2 arm trains consensus ST only; its word-align / Hibiki wait for a /data cleanup (Haoling)
## [2026-12-20] lint | wiki audit: ~290 issues fixed on ~90 pages (272 audit rows + 9 mechanical + 20 from two review passes)
- audit: 10 Sonnet readers against a dated facts sheet (`wiki_audit_20261220/`, Mac only, gitignored): REPORT.md, findings_G1..G10.md (each ends with a fix status), FIX_RULES.md
- current state: index.md gets a "Current state (2026-12-20)" block; the pivot and progress pages get one too; one wording on every page for the main system (Usil tentative, NoX-Pad open, NoXCp recipe for new rows, gap-2 set), the test rules (single + same-sentence, 218 / 176) and de/ja (cancelled 12-18)
- updated hubs: idea-log (rows 12-14 to 12-20), timing-pipeline (completion-off consequence, 12-17 recipe, new waves), test-sets rules (headline items, 176 subset, gap-2 near rule), long-rows (Usil-xl result, cache ablation), german-v6 (12-14 report, cancelled), babel-cluster (QoS, quota, VPN)
- numbers corrected: fsetv2 latency cells were LongLAAL under a LongYAAL label; sampler-v3 LAAL is in source words; v3c ranking; translator-control +0.6…+0.8; word-align matched +2.7…+4.8; EAST teacher +1.5…+3.1; data-quality 235–730 ms; 29.0–46.5 % of sentence ends; NoXCp vs NoX-Pad −1.59 without cross items; Qwen3.5-122B dropped 2026-07-19
- old pages: dated outcome / superseded notes (history kept); frontmatter added to six September pages; four pages added to the index; broken links fixed (`shared-pipeline-fairness` → plain text, `synthesis-bleu-not-predictive` → [[comet-vs-bleu-ranking]])
- left open: values only on BABEL (e.g. Hibiki 3326 vs 3430, control MetricX 1.97 vs 1.98) are flagged in place, not changed; no page merged or deleted
## [2026-12-20] result | gap-2 set census: 12,536 rows (near 3,195 gap 2 / middle 5,578 / far 3,763); screen-hard 7,918 (63 %), NoXCp part 57 %, v7 all hard
## [2026-12-20] result | results page: Hard set on the 176-item subset (live 1797800321-fb1a); Usil consensus vs word-align 75.45 vs 62.94 Gemma
## [2026-12-20] decision | gap-2 set = hard rows only (at most 7,918; real speech 1,006 = 13 %); adding untimed pool hard speech asked
## [2026-12-20] plan | training mix targets (all hard, synthesized 2/3 : speech 1/3, far / middle first) -> ~8,100 rows with the pool's speech timed; test cut plan (v3: ambiguous sentence only, 22.7 words vs training 22.3)
## [2026-12-20] fix | length census review: training 24.3 words on whole rows (not 22.3); test cut now B = ambiguous sentence + next one when <= 30 words (25.6) recommended, A = ambiguous only (22.7); references 383 of 401 auto, 18 by hand; SYN0079003383_0 cross-sentence
## [2026-12-20] check | 16:57 EST: no failures since 15:51; wv7w timing 24 of 34 tasks (was 2; the gap-2 builder waits for it); wv7r final stage done (1,136 rows timed, 17.6 GPU-h); NatCp Hibiki training 11568369 running since ~16:37; part_b detection 821 of 1,382 shards (yulinx run B 442 of 882); speech scan for 思琦 not started; nothing repaired
## [2026-12-20] decision | pool speech timing approved (wave wpool, 1,584 hard rows the gap-2 rule keeps; 2 : 1 mix ~7,770 rows); test cut B approved (v3 same-sentence items, 25.6 words)
## [2026-12-20] decision | training keeps early-cue near gap-2 rows (Haoling ~14:20 PST; test keeps the 2.88 s rule); wave wpool 1,942 rows; 2 : 1 mix ~9,200 rows (~12,400 with part_b)
## [2026-12-20] check | 17:25 EST: wave wpool submitted (11577003 / 11577004); test cut B staged, submit at 17:56 (env check path fixed); wv7w 28/34; NatCp Hibiki requeued
## [2026-12-20] decision | train v6f5sG2Cp on ~9,200 rows once wpool is timed (Haoling ~14:40 PST); part_b cap 24, wpool cap 12 (24 GPUs)
## [2026-12-20] check | 17:56 EST: wv7w timing done, wpool next; test cut B job 11577736; part_b cap 24 but nice 2000 keeps it at the queue's bottom (nice 100 planned, draft for 雨林); NatCp Hibiki evals running
## [2026-12-20] check | 18:28 EST: test cut B built (mn 317 / far 84, words 25.1 / 27.4); wpool timing started; part_b nice 100 + cap 8 during the timing; Hibiki NatCp exported
## [2026-12-20] check | 18:56 EST: wpool timing 1 of 12 running (2-GPU slots scarce); NatCp Hibiki training complete (iter 506), evals mostly scored; builder inputs checked, review running
## [2026-12-20] check | 19:56 EST: no failures; wpool timing 9 of 25; gap-2 builder staged; cut-B evals staged, checks passed, setup stopped on make_eval_v3.py's 19-system assert (fix make_eval_cutB.py in review); NatCp Hibiki tst/hard still running
## [2026-12-20] run | 20:27 EST: cut-B evals set up (make_eval_cutB.py fix): smoke 11579644/45, waiters cutB_launch 11579646 + cutB_followups 11579647 (afterok), own cap 6; NatCp Hibiki ACL/RealSI evals skipped as already scored (to verify)
## [2026-12-20] check | 20:56 EST: wpool timing done (FINAL_REPORT 20:52); g2cp_build 11579915 submitted; cut-B smoke tests passed, v6f5sC done, v6f5sS running; NatCp Hibiki ACL/RealSI scores written by preempted attempts (sizes match word-align)
## [2026-12-20] run | 21:27 EST: v6f5sG2Cp built (6,538 rows; pool 820 of 1,942 passed; near 14 %), training 11580176 + eval waiter 11580177 submitted; NatCp Hibiki evals all done (ACL XCOMET 0.801 at +1.2 s LongYAAL vs word-align)
## [2026-12-20] check | 21:56 EST: pool 820 of 1,942 pass (S's late-timing rule 437, ST silence 83, empty list 63); new rows' last-chunk share .289 (v6 C .324); G2Cp training pending (Priority); cut-B eval cap 10; NatCp Hibiki Gemma + YAAL submitted
## [2026-12-20] check | 22:56 EST: G2Cp training running (256 it, ~16 min); part_b cap 24, cut-B eval cap 30; NatCp Hibiki Gemma + YAAL done; cut-B Gemma v6f5sH TIMEOUT (rerun next ssh)
## [2026-12-20] check | 23:27 EST extra ssh: G2Cp trained (23:17) + evals launched; G2Cp = cut B's 17th system (launch and waiter restart retry next check); v6f5sH Gemma rerun; natural Hibiki +2.6..+6.9 Gemma over NatCp on sentence sets at +1.5..2.2 s; srun stdin bug fixed
## [2026-12-20] check | 23:56 EST: G2Cp launched on cut B (eval_cap 33), followups waiter on 17; G2Cp ACL + RealSI scored, rest running; G2Cp Gemma follow-ups in review
## [2026-12-21] check | 00:56 EST: G2Cp evals scored except tst; G2Cp follow-ups on BABEL, submit step fixed (sacct -s CD read as empty); cut B 12 of 17 systems judged; part_b our shards done
## [2026-12-21] check | 01:56 EST: G2Cp all evals scored, Gemma + YAAL follow-ups submitted (11582329-33); cut B 16 of 17 judged, outputs line-checked; sacct -s needs -E
## [2026-12-21] check | 02:56 EST: cut B done for 17 systems (RESULTS_*_cutB.md); G2Cp Gemma + YAAL done, fetch guard fix (empty repetition lists)
## [2026-12-21] result | 03:27 EST: G2Cp first version = NoXCp on hard 176 (72.63), 3 below NoX-Pad / Usil, lowest on talks
## [2026-12-21] check | 03:56 EST: no failures; cut B split by the new near rule (49 items: Usil 77.0, word-align 73.7, G2Cp 71.9)
## [2026-12-21] decision | G2Cp's word-align / Hibiki wait for the second version (Haoling: "等第二版")
## [2026-12-21] run | 04:49 EST: random control RndCp (6,538 random NoXCp rows) submitted; part_b early merge prepared
## [2026-12-21] plan | 05:15 EST: more training rows: 85 %-hard and all-eligible gap-2 arms + a second NoXCp seed (2 verifiers); part_b early merge submitted
## [2026-12-21] run | 05:16 EST: data-volume arms G85Cp, GallCp, NoXCps2 submitted (review NO-GO fixed: 12 NoXCp lines share a template opener with the test signature)
## [2026-12-21] run | 05:57 EST: G85Cp 9,549 / GallCp 10,494 lines built; part_b early merge OK (36,672 sentences; candidates far 1,249, far(7) 240, middle 4,511)
## [2026-12-21] run | 06:58 EST: part_b Sonnet screen started on the early merge's 6,000 far / far(7) / middle rows (8,859 items)
## [2026-12-21] check | 07:56 EST: no failures; four trainings still pend on priority; part_b screen 138 of 178 batches
## [2026-12-21] result | 08:13 EST: part_b Sonnet screen: 2,431 of 6,000 pass; 1,646 hard under the gap-2 rule (near gap 2 383, middle 1,012, far 251)
## [2026-12-21] check | 08:56 EST: RndCp training running; three data-volume trainings pend; morning report written
## [2026-12-21] check | 09:56 EST: RndCp, G85Cp trained (evals running); GallCp, NoXCps2 training; G85Cp gsv3 far shard 0 failed
## [2026-12-21] check | 10:27 EST: far shard 0 = vLLM start failure (repair next); GallCp, NoXCps2 preempted and requeued; report_volume staged
## [2026-12-21] check | 10:57 EST: RndCp evals done, Gemma + YAAL submitted; cut B 17 -> 19 (RndCp, G85Cp); far shard repair postponed to 11:28 (guard order)
## [2026-12-21] check | 11:28 EST: GallCp, NoXCps2 training again; RndCp Gemma done; cut-B RndCp, G85Cp launched; far shard repair at 11:58
## [2026-12-21] check | 11:58 EST: RndCp quick Gemma (hard 176 = G2Cp = NoXCp; below NoXCp on control and talks); GallCp trained; NoXCps2 retrains; G85Cp far shard rerun; GallCp mn shard failed on babel-p9-24
## [2026-12-21] check | 12:29 EST: NoXCps2 not retrained (correction; evals launched 12:12); G85Cp evals done, Gemma + YAAL started; cut B to 21 systems; GallCp mn shard, two control evals and a held ACL eval to repair at 12:59
## [2026-12-21] check | 12:59 EST: G85Cp quick Gemma (hard 176 = G2Cp; v3 mn +2.6, v3 far -1.2, same latency); repairs submitted; GallCp hard timed out on babel-n9-32 (rerun 13:30); part_b all shards in, merging
## [2026-12-21] check | 13:30 EST: GallCp hard + RealSI timed out on babel-n9-32, relaunched; cut B 21-system tables (G85Cp +0.7 / +1.2 over G2Cp, same latency); NoXCp joins cut B at 14:00; part_b DONE
## [2026-12-21] check | 14:00 EST: all data-volume evals done, follow-ups submitted; NoXCp joins cut B (22 systems); part_b final +272 far / +71 far (7) / +894 middle rows over the early merge; rest screen asked by Haoling
## [2026-12-21] check | 14:31 EST: NoXCp joins cut B, first v6 training-noise unit (cut B mn 2.15, far 0.97); NoXCps2 v3 Gemma timed out (rerun); part_b final fetched, part_b2 screen of 1,237 rows started
## [2026-12-21] check | 15:01 EST: GallCp full Gemma (hard 176 73.18, as every Cp arm); NoXCps2 v3 Gemma rerun 11586994; part_b2 screen 329 hard rows (part_b total 1,975); Codex's G2Cp label finding verified (672 re-screen gap-1 rows, distance mix differs from RndCp)
## [2026-12-21] check | 15:58 EST: four data-volume arms complete; noise unit |NoXCps2 - NoXCp| ~2 Gemma per set (hard 176 1.95); rule 2: GallCp = G2Cp on pooled hard sets, so no volume gain; G2Cp has 911 re-screen gap-1 rows (13.9 %)
## [2026-12-21] check | 17:02 EST: queue empty, no failures; every watched item finished -> hourly check cron a7afd856 deleted (its own stop rule)
## [2026-12-21] decision | hard 176 frozen (Haoling): clean-222 headline = 12-20 hard 176, final; Sonnet-screen check 181 hard / 176 / both 167, agree 195 of 218 (gs_test150_20261221/clean222_screen/compare_1220_print.txt)
## [2026-12-21] decision | GigaSpeech 150-per-group test list frozen: main far / near / middle 150 each (450 recordings), spares 30 / 150 / 128; step 4 on BABEL still to run (gs_test150_20261221/README.md)
## [2026-12-21] result | GigaSpeech 150-per-group: Opus blind reading of the 581 unread rows, 515 pass ($8.96); 32 failed main rows replaced by spares, main still 150 / 150 / 150 (gs_test150_20261221/final_after_reading.tsv)
## [2026-12-21] decision | GigaSpeech hard test is now 388 items (near 127 / middle 150 / far 111), every item passes the strict check; the 433-item eval stopped and replaced (gs150_replacements_20261221/README.md)
## [2026-12-22] ingest | today's experiments for the P0 goal (training signal for ambiguous words)
- added: [[2026-12-training-signal]]
- updated: [[2026-12-progress-since-1215-meeting]], [[idea-log]], [[2026-11-test-sets-and-eval-rules]], index
- contradictions: "sense rate" is called term accuracy from 2026-12-22; older pages keep the old name
## [2026-12-23] ingest | today's findings: hard test rule, loss weight, errors left at weight 1 (Haoling: "都记录进这个 wiki page 里")
- added: [[2026-12-test-rule-and-weight-findings]]
- updated: [[2026-12-training-signal]], [[2026-11-test-sets-and-eval-rules]], [[idea-log]], index
- contradictions: the 2026-12-22 page gives w1 - held 1 = +7.1 on 114 real-speech items; 39 of them break the present cue or gap rule and 3 have no word times, on the 72 others it is +5.9 (-1.2 to 13.0). Set 1 counts 203 / 192 / 81 are superseded by 60. The new page lists every corrected number

## [2026-12-23] ingest | the four fixed test sets (Haoling: "定好以后就不要再碰了")
- added: [[2026-12-fixed-test-sets]]
- updated: [[2026-12-test-rule-and-weight-findings]] (pointer; its synthesized numbers are on the first 121 of now 200 items), index

## [2026-12-24] update | The four fixed test sets
- First results on sets 1 and 2 added (Babelfish, natural word alignment / Hibiki / held, hard data weight 1); Hy-SimulMT pending.
- Set 3 (317) added: natural word alignment and Hibiki next to future consensus, hard data weight 1, Babelfish, Hy-SimulMT.

## [2026-12-25] update | The four fixed test sets
- R11 (new hard set, real speech : synthesized 1 : 1) on sets 1 and 2: 56.6 / 55.1, against natural consensus 40.5 / 17.8; checks against models that only wait longer and by known words.

## [2026-12-25] update | The four fixed test sets
- Haoling: items the original Qwen3-Omni cannot translate with the whole sentence leave. Set 1 215 -> 157, set 2 200 -> 119, set 3 317 -> 296; new scores, removed items as training rows, refill count.
- Final (Haoling): 157 / 119 / 296, no refill, removed items not used for training.

## [2026-12-25] update | The four fixed test sets
- Two tables for the final sets 1 (157) and 2 (119): six natural 10,000-row models and R11 with term accuracy by Sonnet and Qwen, Gemma, MetricX, XCOMET, COMET-22, BLEU, chrF and delay.
- Babelfish-SimulST and Hy-SimulMT added to both tables (Qwen term accuracy, BLEU, chrF, delay new).
- Section on R11 against the natural model at the same speed (is it only waiting?): +6.5 on set 1, +23.9 on set 2.
- Section on the six natural models at the same speed: consensus = Hibiki lag 2 on hard words; the four faster models need a run with a hold.
- Section on why the lead on the talks is small (explanation for the paper): words that need waiting are rare, consensus waits only where futures disagree; what the paper can and cannot say.
- Label for the two evaluation settings (old start: no writing in the first 2.88 s; new start: from the first chunk on, all evaluations since 2026-12-25 17:25 PST) with the new-start term accuracy.
- Open problem recorded: word alignment is unstable on the talks (10,000 against 12,000 natural rows; breakdowns on Simul-tst); set aside until the four-latency results.
- [[timing-pipeline]]: the detection step is dropped; targeted futures come from the label of the source (`no_detection_20261225/PLAN.md`).

## [2026-12-26] ingest | Everything since the call with Siqi of 2026-12-25: 36 models at four latencies (Haoling: "更新到我们的 wiki 里面")
- added: [[2026-12-36-models-four-latencies]]
- updated: [[timing-pipeline]], [[2026-12-fixed-test-sets]], [[2026-11-test-sets-and-eval-rules]], [[2026-12-german-v6]], [[2026-12-training-signal]], [[idea-log]], index
- contradictions: scores from before 2026-12-25 17:25 PST use the old 2.88 s start and are not comparable with the new ones; the index gave the test-set sizes of 12-23 (215 / 200 / 317), now 157 / 119 / 296
