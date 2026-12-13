# Future-consensus SimulST data synthesis — the five method versions (paper notes)

Written 2026-09-12 for the Notion paper-notes page. Every number is from a checkpoint evaluation
directory or a run manifest; wiki pages named in brackets hold the evidence
(`data_synthesis/wiki/`). Rank by XCOMET, report all four latencies, never only the good one.

## 0. Constants across all versions

- **Task.** Reference-free, future-blind synthesis of streaming en→zh translation trajectories
  (READ/WRITE + committed Chinese per audio chunk) from GigaSpeech-XL text; trajectories LoRA-train
  Qwen3-Omni-30B (InfiniSST-Omni agent); eval on ACL 6060 dev (5 conference talks) and
  Simul-tst-COMMON (27 TED talks) at segment sizes 960 / 1920 / 2880 / 3840 ms.
- **Core mechanism (all versions).** For each new source chunk, sample N possible English
  continuations ("futures"); glue each onto the observed prefix; ask an instruct translator
  ("probe") for the next-token distribution of the Chinese translation under each future; commit
  only tokens present in the intersection of every future's candidate set (top-k, p ≥ 0.1);
  otherwise READ. Ambiguity ⇒ disagreement ⇒ wait. Unanimity gate `min_voters_ratio = 1.0`
  (the 0.75 majority variant was worse).
- **Source manifest, identical for every generation:**
  `/data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv`
  (case-restored, ASR-filtered GigaSpeech-XL text + frozen whole-document LLM reference; v1 read the
  sibling `manifest/…_subsentence_ref.tsv` variant of the same text). ASR is a first-order variable:
  swapping in Qwen-ASR with sub-sentence splitting costs 4–6 BLEU regardless of decode method
  [2026-06-qwenasr-asr-regression-periodfix].
- **Post-processing, identical:** SEGALE alignment → MetricX QE-MAX ≤ 3.0 (the decisive filter,
  keeps ~35–45 %) → length ratio 0.7–1.5 → downsample to 12,500 rows (seed 42) → LoRA train →
  eval. Training size is therefore not a confound between v2–v5 (v1: 12,764).
- **Naming trap.** "35k"/"40k" in run names = decoded pool size, not training size.
- **Reproducibility.** Identical decoder configs decoded twice agree on only 2/10 predictions
  (probe logprob jitter flips low-margin unanimous votes); 50-case synthesis differences of ~1
  char-BLEU are noise. Synthesis-time BLEU is not predictive of trained eval; only trained
  COMET counts.
- **Training-side bug fixed 2026-09-09 (affects v4, v5 and all retrained baselines):** ms-swift
  3.9.1 gave zero loss to empty assistant turns (23 % of turns), so "wait" was never supervised.
  Fix = turn-end loss-scale plugin (w = 0.5 production, w = 0.2 better on the v3 corpus). Removes the
  Simul-tst repetition collapse; over-waits on ACL for the v3 corpus, not for v4.

## 1. Version 1 — "futures-200" (`consensus-topk5`, 2026-05/06)

- **What.** Two *base* LMs (`google/gemma-4-E2B`, `Qwen3-4B-Base`) free-sample 100 futures each
  = 200 undirected continuations per step, 20 future tokens; probe `Qwen3-30B-A3B-Instruct-2507-FP8`
  (greedy); top-k 5 intersection; 20 consensus steps max. Siqi's pipeline
  (`scripts/topk/run_topk5_25k_futures200_half.sbatch`).
- **Why.** First instantiation of the idea: brute-force sample the future, commit only what
  survives everything.
- **Result (ACL, 960/1920/2880/3840).** BLEU 32.44 / 35.21 / 34.73 / 37.42; XCOMET .7773 / .7965 /
  .7986 / .8059; LongYAAL 1319 / 1883 / 2378 / 2855 ms. Trained on 12,764 rows.
- **Lesson.** 200 random futures agree too easily and wastefully; the sample count is not the lever.

## 2. Version 2 — "five-axis" (`consensus-top5-axis5`, run `J_40k`, 2026-06)

- **What.** 20 *directed* futures: two *instruct* models (`gemma-4-E2B-it`,
  `Qwen3-30B-A3B-Instruct-2507-FP8` = the probe model itself) each produce ~4 continuations under
  each of five explicit instructions (targeted prefill, `--use-targeted-instruct-sampling`):
  1. `subject_continues` — same subject, different action/predicate/outcome; no new actor, no scene shift.
  2. `named_actor_enters` — a new *named* entity becomes subject of the next clause; vague
     placeholders ("a shadow", "someone") banned.
  3. `time_pivot` — flash-forward / flashback / habitual, with explicit temporal phrasing.
  4. `direct_speech` — quoted speech or speech-act report, with a speech verb.
  5. `factual_aside` — date / measurement / cited document; reads like a footnote.
  Axes 2–5 split from one generic "focus shifts" axis after both samplers collapsed onto the same
  cliché ("in the corner, a shadow…").
- **Why.** Diversity of *reading*, not quantity of samples, is what makes the intersection
  informative.
- **Result (ACL).** BLEU 34.91 / 39.61 / 40.12 / 40.14; XCOMET .7867 / .8083 / .8117 / **.8174**;
  LongYAAL 1461 / 2176 / 2745 / 3107. Simul-tst: BLEU 27.5 / 32.1 / 34.1 / 34.2, XCOMET .831 / .859 /
  .867 / .872. Δ vs v1: BLEU +2.5 / +4.4 / +5.4 / +2.7, COMET +.009 / +.012 / +.013 / +.012 with 10×
  fewer futures; v2 @1920 beats v1 @3840 ~680 ms sooner.
- **Ablations (all negative):** soft-vote 0.75 majority worse (.812 vs .817 @3840); 100 directed
  futures ties at higher cost. Still the COMET leader at seg1920–3840 as of 2026-09-12.
- **Dead ends between v2 and v3 (do not rerun):** LLM post-edit of committed text (soft-vote /
  re-translate / polish), anchor-and-veto register fix, best-of-4/5 reference selection (+10.9
  oracle at synthesis → ~0 trained), present-rank, present-propose gate. Forensics: the ~7 BLEU
  deficit vs hibiki was formal-register selection by the vote (因此 over 所以) + prefix drift, not
  future-blindness per se [2026-07-consensus-register-forensics].
- **Open:** whether v2 ran `min_voters_ratio` 0.75 (script default) or 1.0 (wiki) — check the
  original run manifest before writing the paper table.

## 3. Version 3 — "ambiguity-ICL" (`ambiguity-q38-gemma-q36-fsetv2-prefixnorm-strict-40k-r1-20260831`, 2026-08-31 → 09-06)

- **What.** One generic prompt (`future_set_v2_two_groups`) asks each sampler for a coordinated
  list: 10 *plausible* continuations (strongest local reading) + 10 *contrastive* ones (realistic
  continuations that resolve a lexical / syntactic / referential / discourse / attachment
  ambiguity differently), planned jointly so the set does not duplicate itself; in-context guidance
  on ambiguity types. New models: samplers `gemma-4-E2B-it` + `Qwen3.8-27B-FP8`, probe
  `Qwen3.6-35B-A3B-FP8`. New candidate filter: reject futures that repeat the observed prefix,
  per-model/group dedupe (opening word ≤ 1, Jaccard ≥ 0.65), case-insensitive prefix
  normalization. top-k 6, min consensus horizon 2, sampler window = current `src_text_full` unit.
- **Why.** Replace the hand-written "what could come next" with a model-generated one, and force
  every committed token to survive a deliberately opposed reading.
- **Result (ACL, matched 12,500, no turn-end fix).** BLEU 40.78 / 47.41 / 48.48 / 48.42; XCOMET
  .7671 / .7906 / .8027 / .7987; LongYAAL 1431 / 2126 / 2756 / 3243. Δ vs v2: BLEU +5.9 / +7.8 / +8.4 /
  +8.3, COMET −.020 / −.018 / −.009 / −.019. Simul-tst (no fix): 23.92 / 31.80 / 39.87 / 42.20 BLEU,
  .8000 / .8280 / .8303 / .8455 — dragged by 1–5 runaway repetition talks; with the turn-end fix
  w0.2: 42.70 / 44.88 / 45.86 / 45.42, .8566 / .8614 / .8633 / .8646. Full-pool 17,306-row checkpoint
  is uncontrolled (37.05 / 45.69 / 47.16 / 47.81) — do not use as the primary comparison.
- **Reading.** BLEU up, COMET down = more literal, less paraphrased output; the gap to hibiki
  closed while staying ref-free and future-blind (falsifies the earlier "structural cost" claim).
  Six things changed at once (prompt, both samplers, probe, filter, top-k/horizon) — **no
  ablation isolates the cause.**
- **Failure modes found in the 100-case audit:** sampler window reset mid-sentence loses
  antecedent/gender/negation (case 71 他/她; case 83 negation); probe prior overrides diversity
  (case 9 它们, 36/36 futures agree); invented content at an unclosed sentence boundary
  (`_1015` 碎了一地, 3/100 cases). READ rate ~56 %; the exact true continuation appears among
  the futures in 23 % of steps — the set needs to *span* alternatives, not be right.
- **Sampler capacity note.** Gemma-4-E2B keep rate 70 % vs Qwen3.8 90 %; Qwen produced the
  cue-carrying futures at ambiguity steps. Gemma-replacement ablation still open.

## 4. Version 4 — "sentence boundary" (`v3json-boundary-q38-gemma-q36-strict-35k-20260908`, 2026-09-08 → 09-11)

- **What.** Two flag families on top of v3:
  - Boundary: sampler sees **source only** (no committed Chinese), window **anchored at the current
    English sentence**; at a recognized sentence end the decoder **skips future sampling and asks the
    translator to complete the sentence directly**, closing with the punctuation the source used
    (conservative boundary detector; abbreviations/initials/digits deferred).
  - Prompt `future_set_v3_suffix_icl`: prefix is immutable speech to continue; literal suffix fit
    (prefix + space + suffix must read); five in-context ambiguity demonstrations (bank; her
    possessive/object; with instrument/modifier; knew + relative clause; reduced passive); groups may
    be shorter than 10 (no padding); response requested as a vLLM JSON schema
    `{"plausible": [...], "contrastive": [...]}` after the text format crashed on short prefixes.
    The optional `resolves` note per contrastive item was piloted and is **not** in this run.
- **Why.** Diagnostic case `AUD0000000003_1015`: the v3 window reset mid-sentence and the model
  invented "碎了一地" (not in the source). Anchoring + direct completion: 24.15 → 66.02 char-BLEU on
  that case.
- **Synthesis pilot (same 50 cases; char-BLEU / word LAAL):** baseline 45.02 / 7.33 → boundary
  only 46.95 / 6.23 → v3 text 44.88 / 5.62 → v3 JSON (shipped) 45.73 / 5.38. Shipped arm is 1.2
  BLEU below boundary-only but earliest; chosen as a quality-for-latency trade.
- **Result (ACL, 12,500 rows, turn-end fix w0.5).** BLEU **45.03** / 46.75 / **48.95** / 48.40;
  XCOMET **.7930** / .8005 / .8055 / .8091; LongYAAL 2182 / 2438 / 2796 / 3289. Simul-tst: BLEU
  43.09 / 46.09 / 46.09 / 45.25; XCOMET .8587 / .8664 / .8667 / .8589; LongYAAL 1557 / 2032 / 2509 /
  3504. Δ vs v3 (ACL): COMET +.026 / +.010 / +.003 / +.010, BLEU +4.25 / −0.66 / +0.47 / −0.02.
- **Reading.** Invented continuations are semantic errors that COMET punishes and BLEU barely
  sees — removing them is where COMET was hiding. Gain is not bought with waiting (LAAL down).
- **Caveats.** (1) Carries the turn-end fix, so v3→v4 mixes two variables; the fix alone wrecks
  the v3 corpus on ACL (40.78 → 28.81 @960) but not v4, so the decode change likely carries the gain
  — an inference. (2) COMET still .008–.013 below v2 at seg1920–3840. (3) Ranks 1st in only 4/16
  cells, all at seg960; hibiki leads XCOMET from seg1920 up; 2–3 of 27 Simul-tst talks still loop at
  every segment size (train/test horizon gap: training rows cap at 30 steps / 28.8 s, eval runs
  88–1481 steps).
- **Yield.** 34,999 decoded (1 row dropped: translator repetition loop on a subject-less fragment)
  → 127,332 SEGALE rows → 14,656 after QE → 14,631 after length → 12,500 trained (35.7 %).

## 5. Version 5 — "oracle vote + sampled probe" (`v3json-oracle-probe-35k-20260912`, running)

- **What.** v4 flags unchanged, plus:
  - `--oracle-future-vote`: the **true source continuation** (text of `src_text_full` after the
    observed prefix, crossing unit boundaries, cut at the sampler's 200-char budget) is probed in
    the same batch and counted as **future N+1** in the unanimity gate. Under intersection it can
    only *veto* a token the sampled futures would have committed, never inject one.
  - `--probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20`: the translator probe's
    reported next-token distribution is no longer greedy (max_tokens is still 1; the decoder reads
    top-logprobs, never a drawn token — the flags reshape the distribution the vote sees).
- **Why.** (A) Concern that the sampled future set can miss the reading that would have blocked
  an early commit (`_1015`: "And the fork flew" → 飞 committed, source continued "into a dozen
  pieces"); adding the actual continuation makes the set span it, cheaply. (B) Mentor's position
  that a greedy translator repeats itself; production inference already uses 0.6 / 0.95 / 20.
- **Pilots (synthesis-level, 2026-09-10/11):**
  - Oracle *audit* (shadow voter, commits unchanged), 50 cases, 2,141 committed steps: the true
    continuation would have vetoed **5 = 0.23 %**; p(committed token | oracle) mean 0.726, median
    0.824; worst case 2.4 %. ⇒ sampled futures almost never miss the real ambiguity; the vote
    should change ≈ 0.2 % of commits (≈ 5 of 50 utterances diverge somewhere).
  - Probe sampling, same 50 cases: +0.51 char-BLEU (95 % CI −1.09 … +2.11), 47/50 predictions
    changed; underpowered (needs ~491 cases).
  - Probe sampling, **500 rows, seed fixed**: char-BLEU −0.03 (CI −0.54 … +0.49), LAAL −0.03,
    **repetition 0/491 in both arms**. "Greedy probe ⇒ repetition" is not visible in synthesized
    targets; the eval-time loops are the horizon gap.
  - Seeded 5-case oracle-vote A/B on the five veto cases (`ab5veto`): control 41.28 → oraclevote
    43.73 → both 45.02 char-BLEU (n=5, mechanism check only). Earlier unseeded 5-case arms retired.
  - Side finding: `--min-consensus-horizon 2` drops single-token consensus on 13–15 % of chunks
    (pronouns, connectives, commas); ~3/4 are then committed unchanged 1.33 chunks later, 8–16 %
    are replaced (real early-commit avoided). Kept as is.
- **Risk recorded.** The oracle is one draw from the continuation distribution but carries the
  same veto power as the whole sampled set; an atypical true continuation teaches the student to
  over-wait for something it cannot see from the prefix. Softer veto (only when
  p(token | oracle) < ε) proposed, not implemented.
- **Decision (Haoling, 2026-09-11).** Run "both" at 35k despite the null pilots. Submitted
  2026-09-12 01:02 EDT, BABEL commit `cb8503f`, jobs 10410093 → 10410105, 24 preempt L40S (lilab
  A6000 cannot run FP8), 2-hourly automated babysit. Decoded 16,027 / 35,000 at 14:20 EDT.
  Early sanity: write rate 48.1 % vs 48.7 % (v4) on the first 300 utterances.
- **How to read it when scored.** Compare to v4 + w0.5 at all four latencies on both sets (same
  recipe, same 12,500 rows, same fix); rank by COMET; loop census first. The two flags are
  confounded with each other — one-flag ablation on the same pool before attributing any move.
  Expectation from the pilots: within noise of v4.

## 6. Baselines to keep in the table

- hibiki (reference-based, word-aligned frozen offline LLM translation): ACL 43.02 / 45.70 / 46.25 /
  46.76 BLEU, .7800 / .8122 / .8139 / .8202 XCOMET; Simul-tst 38.32 / 40.36 / 40.82 / 41.05,
  .8376 / .8608 / .8655 / .8691. Leads XCOMET from seg1920 up on both sets.
- EAST-even, Simul-MuST-C (Qwen3.6 teacher controls), all loop-free on Simul-tst.
- Chunk-level SimulEval BLEU ≈ longform BLEU + 5 (second metric family, StreamLAAL ≈ LongYAAL).

## 7. What still needs an answer before the paper

1. Which of the six v2→v3 changes carried the +8 BLEU (probe swap vs contrastive futures vs filter).
2. Whether v5's two flags do anything after training; if yes, which one.
3. COMET debt of .008–.013 to v2 at seg1920–3840; the v4/v5 advantage is a low-latency story.
4. Simul-tst residual loops (2–3 talks) — horizon mismatch between 28.8 s training rows and
   4–24 min test talks; data-side fix vs agent-side brake is a fairness question for the mentor.
5. v2 production `min_voters_ratio` (0.75 vs 1.0) from the original manifest.
6. Gemma-4-E2B vs larger second sampler (capacity ablation on an ambiguity-stratified set).
