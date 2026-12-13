# Wiki Index

Master catalog. See [[WIKI.md]] for conventions.

## Key findings
- **Start here for the current work (added 2026-12-13):** the two pipelines as run now, [[ambiguity-data-synthesis]] (data side) and
  [[timing-pipeline]] (timing side); the v6 set and why version C (12,000 rows) was chosen, [[2026-11-hard-set-v6-pipeline]];
  the December ablations, [[2026-12-data-composition-ablation]] (S / H / U / silence: Usil is the best arm) and
  [[2026-12-long-rows]] (H-long, Usil-long; Usil-xl timing running 2026-12-13); baselines on the same rows, [[2026-12-baselines-on-v6]]; how big
  a difference must be, [[2026-12-seed-and-decode-noise]]; every idea with its outcome, [[idea-log]].
- **2026-10-16 direction:** GigaSpeech reference-free line (LLM-written targets, MetricX QE filter) paused; work only on the hard-ambiguity dataset, all methods reference-based → no QE layer; MetricX-24 kept as an evaluation metric. See [[2026-10-east-simulmustc-v3c-diagnosis]].
- [[consensus-v5-oracle-recipe]] — **canonical (paper) consensus recipe, decided by Haoling 2026-09-28**: v5 timing step WITH `--oracle-future-vote` and probe sampling 0.6/0.95/20, all 18 timing settings, filters, training and eval settings; check a per_utt decoder_settings after every launch
- [[data-quality-and-domain-transfer]] — **(B): consensus's better training data survives training in-domain (held-out GigaSpeech: XCOMET 0.520 vs 0.495 / 0.484, significant at every chunk) and is lost only on talk-style speech (ACL / Simul-tst tie on meaning).** Not training erasing it (A); ~400 ms latency caveat. Marked important by Haoling 2026-09-26.
- [[2026-10-investigation-why-no-meaning-gain]] — 5-agent investigation (2026-10-05): no training bug; consensus data trades structural errors for literal-sense errors (agreement ≠ correctness), BLEU lead = literal wording; loops = self-copying capped turns + no repetition guard + inference contexts far longer than training rows; near-cue edge = ~1-chunk delay, not targeted waiting
- [[2026-10-even-mix-method-comparison]] (20k section, 2026-10-05) — **first meaning-level win for consensus: on near-cue ambiguity items (cue 1–3 s after the ambiguous word) it waits and picks the right sense more often (.589 vs .523 / .519), also at equal latency**; more training data (20k) does not widen the talk-set gap
- [[2026-10-disagreement-wait-mining]] — consensus data waits a lot (47 % of chunks are disagreement READs; 67 % of rows have a ≥ 2.9 s wait; 72 % of those waits are consensus-only vs word-align), but by hand count only ~1 in 6 long waits is about word sense, ~6 in 10 are Chinese word order; upweighting must target sense waits (2026-10-04)

- [[2026-11-hard-set-v6-pipeline]] — **hard ambiguity dataset v6 (2026-11-18; version C, 12,000 rows, chosen 2026-11-30)**: v5 ST = v4 ST on XCOMET but 5–10 points lower sense on clean 222 → rebuild with the cross-sentence timing fix, new detection prompt, no prefix judge, uncommon pairs, D8 single post-timing check; zh ≥ 12.5k rows, two sources (Qwen3.6-written + mined GigaSpeech), stop at timing

- [[2026-10-ambiguity-sampler-v3]] — **design v3 (2026-10-10, adopted: R8 timing on 12.5k trained and evaluated the same day; became the standard timing step, see [[consensus-timing]]; not the v3 data release retired 10-29)**: the model finds the ambiguous word itself from the chunked source trajectory (few-shot, budgeted thinking: 76 % per sample / 87 % over 3), Qwen3.8 writes per-reading futures of the whole prefix plus ~6 natural ones (Gemma dropped: it rarely blocks anything useful); sense coverage of the futures V0 64 % → V6 95 % (word given) → U2u 82 %

## Concepts

### Synthesis methods
- [[synthesis-pipeline]] — end-to-end EAST/SALAMI/future synthesis stages
- [[east]] — LLM segmentation into low/med/high latency levels
- [[salami]] — segmented-pairs synthesis format
- [[future-sampling]] — online READ/WRITE policy via base+instruct+align+judge
- [[consensus-timing]] — consensus timing (formerly "consensus decoding"): after which chunk each target token is written; writes the fixed reference since design v3 (2026-10-10), a reference-free timing step that chose the words before
- [[thinking-policy]] — reasoning model decides READ/WRITE
- [[majority-vote]] — commit the most common candidate
- [[segale-alignment]] — token-to-segment alignment for prefix truncation
- [[min-p-sampling]] — min-p/top-k diversity-control ablations
- [[ambiguity-future-set]] — generic plausible+contrastive future prompt, two instruction-tuned samplers, post-filter (2026-09 production sampler)
- [[ambiguity-data-synthesis]] — **current data pipeline (v6, as run)**: lexicon, synthesized sentences + TTS, GigaSpeech mining, cue / gap rules, translation, must guess, Claude review, MFA, timing, filters, caps, release; yields per stage; German differences
- [[timing-pipeline]] — **current timing pipeline (v6 final stage)**: detection list, consensus timing with the cross-sentence fix and the settings in effect, word-align / Hibiki on the same rows, every filter (D8, filter D, stall, the rule "reference", still waits), cost, known failures
- [[idea-log]] — dated table of ideas Sep-Dec 2026: adopted, dropped, negative, open, each with its evidence
- [[oracle-future-vote]] — method v5: true source continuation votes as future N+1 (+ audit mode), probe distribution sampled 0.6/0.95/20 instead of greedy

### Training / inference / eval
- [[dataset-conversion-pipeline]] — synthesis JSONL → SWIFT/Megatron training instances
- [[streaming-inference]] — simuleval + vLLM streaming agent
- [[east-prompt-handling]] — EAST vs Standard prompt gotcha at infer time
- [[checkpoint-evaluation]] — simuleval → normalize → omnisteval scoring
- [[latency-quality-tradeoff]] — quality vs LongYAAL Pareto analysis
- [[llm-as-a-judge]] — WMT25-style Gemini 2.5 Pro judge (verbatim Appendix A prompt, reference-free, per ACL sentence): harness, cost ($15/1k calls at defaults), status
- [[hibiki-contextual-alignment-walkthrough]] — Hibiki's data synthesis step by step: offline scoring of a known translation, argmax of the log-likelihood *jump* per target word, the paper's verbatim 2 s lag + spike rule, a worked example, and how our chunk-level code maps it

## Entities

### Datasets
- [[gigaspeech]] — primary speech corpus (synthesis source)
- [[acl-6060]] — held-out dev eval set (zh/ja/de refs)
- [[simul-tst-common]] — NAIST monotonic-reference SMT eval set (rebuilt 2026-07-11; GPT drift → diagnostic-grade, 37% tgt-edit fidelity)

### Tools / frameworks
- [[babel-cluster]] — CMU SLURM cluster: partitions/QoS/quotas + job-submission rules
- [[metricx]] — reference-free QE model + filter
- [[mfa]] — Montreal Forced Aligner (audio↔text)
- [[vllm]] — inference engine (local + served)
- [[megatron-swift]] — LoRA training framework
- [[simuleval]] — streaming speech-to-text eval harness

### Models
- [[qwen3-omni]] — multimodal base model fine-tuned for all checkpoints
- [[qwen35-122b-sampler]] — local Qwen3.5-122B thinking future sampler: serving configs, measured token cost, 40k scaling plan
- [[infinisst-omni]] — the streaming agent + trained checkpoint family

## Experiments
- [[2026-12-long-rows]] — grown multi-sentence rows: H-long (no gain), Usil-long (GigaSpeech v3 +1.5 / +2.6 Gemma, not Holm-clear, slower), why the rule "reference" drops long rows, the 2026-12-12 plan and the 12-13 change, Usil-xl (grown 30-58 s rows: 10,292 grown, 7,535 pass review; timing running 2026-12-13, training and evals not started)
- [[2026-12-data-composition-ablation]] — arms C, B, S, H, T, U and the silence arms: silence works only with the last target moved; real speech helps real-speech sets; Usil = Hsil quality and faster
- [[2026-12-baselines-on-v6]] — word-align, Hibiki lag 2 / 0, EAST, Simul-MuST-C on C's and Usil's rows: consensus-ST leads the sentence sets on Gemma but writes later; no overall same-latency claim
- [[2026-12-seed-and-decode-noise]] — SD of a difference of two decodes per talk set (Gemma ACL 1.70 / Simul-tst 0.18 / RealSI 1.17), why talks get no sentence-level test, the 2.5x reading rule
- [[2026-12-german-v6]] — German v4 and the German Usil build (waves w_deu1-4, timing split with Wilson; all four waves timed and frozen 2026-12-13; Usil-de built, training released), next steps; Japanese status (paused)
- [[2026-11-test-sets-and-eval-rules]] — clean 222, hard test v2 (dropped 2026-12-12), GigaSpeech hard v3, MuST-C not usable, final audio and pad rule, speech-only YAAL, which sets new systems run
- [[2026-11-hard-set-v5]] — v5 design to eval: funnel per part, freeze at 10,400 rows, why v5 < v4 on sense (led to v6)
- [[2026-11-decoder-ablation-v4]] — natural futures / epsilon / min-futures and the detection check (2026-11-04): no setting changed
- [[2026-11-hard-set-v6-pipeline]] — v6 hard-ambiguity dataset: why (v5 < v4 on sense), decisions D1–D32, two-source pipeline, the arms (v6s, D, D14k, swap), version C (12,000 rows) chosen 2026-11-30, v6t far top-ups, near quality, bug hunt
- [[2026-10-simulsense-free-case-study]] — SimulSense-Free (unitfree5) is the weakest v3c baseline (ACL .650 / Simul-tst .691 / RealSI .503): not punctuation or English but adequacy (100-row case study: −1 point vs EAST / Simul-MuST-C); early commitment on a short prefix gives wrong senses, invented completions, early-closed clauses; unitfree6 / unitfree7 fixes did not help; what the paper does and does not say
- [[2026-10-v3c-retrain-results]] — v3c retrain at 960 ms: ST > WT > WA-hold > word-align on every set; XCOMET / BLEU / latency, cleaned hard-222 (sense, before cue, after cue, truncation), control, and MetricX-24 (ST best: ACL 2.80, hard 2.67, control 1.98; how to read the 0–25 scale)
- [[2026-10-v3-retired]] — v3 / v3c hard-ambiguity data retired 2026-10-29 (956 lemmas vs v4's 3,521; zh 1,759 / de 1,825 / ja 1,868 used); v3 / v3c, seed-1, ta12k and pre-word-cut German checkpoints deleted (list with sizes), data kept
- [[2026-10-31-dev-set-audit]] — which data each design choice was made on (most on training rows; two targeted futures, keeping ST, thinking translator, 288→222 cleaning touched hard-test items) and material for a hard dev set (none ready; German / Japanese leftovers in-distribution only; build new items on held-out lemmas)
- [[2026-12-v6-results-notes]] — notes behind the simplified v6 results page (moved 2026-12-08): models C / S / H + baselines on C, the 9 test sets (real vs synthesized), latency and empty-output rules, C vs baselines and S vs H findings
- [[2026-10-retrain-results-notes]] — full notes behind the retrain results page (moved 2026-10-28): Chinese v4 findings, Gemma 4 judge, + 2 s silence hard sets, German (intro music, word-cut, seed test, matched latency), Chinese v3c MetricX / punctuation cases, Japanese
- [[2026-10-east-simulmustc-v3c-diagnosis]] — why EAST / Simul-MuST-C score last on v3c (monotone targets by design, weaker generator than GPT-4/4o, SALAMI punctuation lost by segment concatenation); papers use no QE filter (decided: none); punctuation-fix rerun training
- [[2026-09-bleu-xcomet-gap-analysis]] — **why consensus v5 has +3–11 corpus BLEU at tied XCOMET**: all BLEU is corpus BLEU; NFKC fix; 76–90 % of the lead is grammar-character n-grams; reference-free XCOMET equal; translator and corpus slice each explain ≤ 4 points; paper framing
- [[2026-09-wordalign-turnend-retrain]] — word-align baseline retrained with the empty-turn fix at w0.5 / w0.2, sheet rows on both sets; later found to sample a different corpus slice
- [[hibiki-baseline-vs-paper]] — our Hibiki vs the paper: same core rule and no quality filter; missing the 2 s minimum lag and spike removal (the spike → the English-term holds); Qwen3.6 translator; per-sentence 960 ms chunks; 2026-10-06 paper-consistent rebuild (spike removal + 2 s lag) = confirmed baseline: best near-cue sense by waiting on every word, behind all at matched latency
- [[2026-09-hibiki-qwen36-translator-control]] — Hibiki rebuilt with Qwen3.6 as translator + scorer on the same 12.5k: only ~1 BLEU gained, consensus still +3.7…+5.5 → **the translator does not explain the gap**
- [[2026-09-wordalign-matched-utterances]] — word-align rebuilt (repo stage 7, SimAlign/LaBSE) on exactly the consensus 12,500 ids: +2.5…+4.8 BLEU over the original arm on both sets, still 3–7 below consensus
- [[2026-09-training-data-xcomet-scoring]] — reference-free XCOMET + corpus BLEU on the training manifests themselves: consensus data beats hibiki's on meaning (0.626 vs 0.579 paired); BLEU vs the frozen reference is provenance, not quality; a 0.22 data-XCOMET spread becomes < 0.01 after training
- [[2026-10-even-mix-method-comparison]] — **consensus vs Hibiki vs word-align on the same 12,500 even-mix utterances (same audio clips + multipliers)**: consensus beats word-align on Simul-tst (XCOMET avg +.0112, MetricX, BLEU) and ties it on ACL; small XCOMET-only edge over Hibiki on Simul-tst (+.0030, p .003); Hibiki stalls on one ACL talk; fixed multiplier 1 gives no gain
- [[2026-09-trained-model-significance]] — paired per-sentence significance on XCOMET-XL and MetricX-24 (ref) for consensus v5 / Hibiki-Qwen3.6 / word-align matched: XCOMET favours consensus on Simul-tst at 960/1920 only, MetricX favours word-align on ACL at 2880/3840 only → **no robust quality difference**; consensus's robust edge is BLEU
- [[2026-09-gigaspeech-indomain-check]] — **in-domain the data advantage survives training**: on 300 held-out GigaSpeech utterances consensus beats Hibiki / word-align matched on XCOMET at every chunk (+0.025 / +0.036 avg) and on MetricX; it just does not transfer to ACL / Simul-tst talks; ~400 ms latency caveat
- [[2026-09-realsi-eval]] — RealSI en2zh (spontaneous real-world speech, 10 domains): consensus has no advantage — XCOMET .725 vs .733 / .725, MetricX worse than word-align matched, no BLEU lead; consistent with (B); 2026-10-06 standard test set, 8 models: word-align best at 2880 / 3840, new Hibiki slowest and worst there
- [[2026-09-talk-error-analysis]] — **why the talk tie**: consensus's training data waits longer (lag 3.88 vs 3.33 / 3.65 s) so its model is slower and at equal latency trails on ACL (−0.01…−0.017 XCOMET); per-sentence differences are mostly noise; ~1/3 of ACL lost points are English terms for all; ~2/3 of XCOMET major spans are not real errors; ablations proposed
- [[2026-09-even-mix-stall-profiling]] — the even 1/3-source consensus model **fails to end pauses** (ACL stalls > 10 s: 28 vs 3 for consensus v5, mostly at 960/1920 ms), stalls start right before an English term that consensus targets hold back; its podcast/YouTube targets have a heavier tail of long waits; one 108 s stall ended in English transcription; fixes: filter long-wait rows, release Latin terms on time, stall breaker / seeds as agreed diagnostics
- [[2026-09-latin-hold-ascii-filter]] — **why podcast/YouTube consensus targets wait before English terms**: the timing step deletes ASCII-letter tokens before the vote, so an English term can never be voted in and the timing step holds to a chunk-aligned sentence end / utterance end; ~61 % of even_mix's podcast/YouTube long waits (audiobook 7.7 %); the oracle does not change it; 25/28 ACL stalls start before English terms; fixes proposed (P1 row-swap test, P2 timing fix)
- [[2026-09-hibiki-qwen36-matched]] — **done 2026-09-25** (trained and evaluated; ties word-align matched, consensus ahead only on Simul-tst at 960 / 1920, see [[2026-09-trained-model-significance]]): Hibiki-Qwen3.6 rebuilt on exactly the consensus 12,500 (word-align matched audio + multipliers; 4,624 records reused, 7,876 new), top priority
- [[2026-09-east-simulmustc-pool-regeneration]] — **stopped 2026-09-26, superseded** (this run never trained: Simul-MuST-C short of the 12.5k gate, 9,784 after QE ≤ 5; EAST generation incomplete; superseded 2026-09-28 by the three-style rerun, then by the no-QE v3c baselines and [[2026-12-baselines-on-v6]]): EAST-even + Simul-MuST-C regenerated with Qwen3.6 on the consensus pool (thinking off, consensus sampling, EAST pair schema, QE ≤ 5, EAST low topped up to row 84,999, 12.5k gate)
- [[2026-09-v3json-oracle-probe-35k]] — **done 2026-09-13**: method-v5 35k production run (v4 flags + oracle vote + sampled probe) trained at w0.2 and evaluated; became the canonical recipe [[consensus-v5-oracle-recipe]] (2026-09-28)
- [[2026-09-oracle-and-probe-pilots]] — oracle audit (5/2,141 committed steps = 0.23 % would be vetoed), 50-case and 500-case probe-sampling tests (−0.03 BLEU, CI −0.54…+0.49, 0 repetition either arm), seeded 5-case oracle-vote A/B, min-horizon filter tax
- [[2026-09-suffix-icl-v3-50cases]] - same-50-case v3 prompt rerun, frozen old archive and paired Experiments viewer; complete 2026-09-07: v3 commits earlier (word LAAL 5.62 vs 6.23) at −2.07 char-BLEU; the v3-JSON variant shipped as the v4 35k run.
- [[2026-09-east-qwen36-teacher-results]] - EAST 12.5K teacher control complete on both sets: higher-chunk BLEU improves, XCOMET regresses; 6,114 training-row replacements limit causal attribution. Full unfiltered tables and Simul control status.
- [[2026-09-source-only-boundary-50cases]] - completed paired synthesis pilot and exact per-chunk sampler-input review; not speech evaluation.
- [[2026-09-train-test-horizon-gap]] — why repetition survives the turn-end fix: training rows cap at 30 decode steps / 28.8 s while evaluation runs 88–1481 steps; two repetition modes; why hibiki gained +0.33 where consensus gained +11.4
- [[2026-09-ambiguity-12500-tst-failure-audit]] - complete 12.5K ambiguity results, repetition/latency failure analysis and training-filter audit.
- [[2026-06-consensus-axis5-vs-futures200]] — 5-axis (20 directed futures) beats the futures=200 baseline at every latency; soft-vote and 100-future scaling don't help
- [[2026-06-consensus-post-edit-bleu]] — LLM post-edit (soft-vote / re-translate / polish) all regress vs raw consensus; the BLEU gap is structural
- [[2026-06-qwenasr-asr-regression-periodfix]] — new Qwen-ASR regresses −4–6 BLEU vs the old-asr 5-axis baseline; period-fix ~+1 BLEU, spaCy split-fix +0.7/2.5 at long latency. But a clause-split (⑤b) matching old-asr granularity exactly does NOT help (−1..−3.6 vs split-fix, still −5.5..−7.0 vs ①) → **segmentation/granularity refuted as the cause**; last uncontrolled confound is timing window (baseline win1 vs new-asr win3) — testing qwenasr@win1

- [[2026-07-simul-tst-common-rescore]] — monotonic-ref re-score: consensus-vs-hibiki BLEU gap persists (6.5–8.3, COMET tied) → real, not reference-style bias; EAST-even canary didn't crater on BLEU but has worst COMET
- [[2026-07-consensus-register-forensics]] — root cause of the ~7 BLEU: same Qwen3-30B translator, three decode modes; soft-vote selects future-proof formal register (所以→因此 catalog), −19% 4-gram recall with content preserved; fix = rank-by-present canonical anchor
- [[2026-07-anchor-smoke500-sweep]] — anchor-and-veto smoke A/B/C/D: strict gate (0.05/5/1.0) wins +6.98 paired char-BLEU, register normalized, quality monotone in strictness; LAAL +1.8 caveat; variant A promoted to anchor_40k prod timing (9239309/9239310)
- [[2026-07-refsel-bestof5]] — CLOSED NEGATIVE: bestof5 (+10.9 oracle → ~0 trained) AND bestof4 (negative every cell, tst timing blow-ups) — per-utt selection conclusively does not transfer
- [[2026-07-present-rank-winner]] — NEGATIVE (−2.15 paired char-BLEU, hygiene clean): strict gate leaves the winner rule no freedom; register bias enters at the GATE, not the winner
- [[2026-07-present-propose-gate]] — successor: present distribution proposes candidates, futures verify by majority; smoke500 vs J_40k

- [[2026-09-ambiguity-fsetv2-40k]] — ambiguity future set + Qwen3.6 probe, 40k,
  strict gate: **17,306-example uncontrolled exploratory checkpoint** (BLEU 47.8
  @ACL-3840, 45.9 @tst; COMET −0.01…−0.04). Do not use as the fair primary comparison;
  matched 12,500-example rerun is jobs 10328626–10328628. Tst seg960 is degenerate.

## Comparisons
- [[scoreboard]] — measured COMET/BLEU/chrF/latency of all trained checkpoints (ACL 6060 dev)
- [[consensus-method-evolution]] — the five consensus versions (futures-200 → five-axis → ambiguity-ICL → sentence boundary → oracle+sampled probe): configs, the five axes, all-latency results, what each change bought
- [[chunk-bleu-streamlaal-scoreboard]] — pre-June chunk-level SimulEval BLEU + StreamLAAL table for EAST / Refined-EAST / Simul-MuST-C / word-align / Hibiki / consensus, plus the 2026-09 ambiguity run in the same metric
- [[la-n-vs-wait-k]] — rule-based LA/wait-k/PA offline policies + trained counterparts
- [[comet-vs-bleu-ranking]] — why we rank by COMET, not BLEU
