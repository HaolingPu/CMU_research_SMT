---
title: The Latin hold — why podcast/YouTube consensus targets wait before English terms (verbose-trace study)
type: experiment
tags: [consensus, timing, ascii-filter, latin-terms, even-mix, stall, acl-6060, verbose, oracle-future-vote, key-finding]
sources:
  - /home/haolingp/slurm_runs/consensus_v5_even3src_20260928/profiling/verbose/ (parse_verbose.py, stage_verbose.sbatch, index/, parsed/, agents/, REPORT_zh.md)
  - /home/haolingp/slurm_runs/consensus_v5_even3src_20260928/profiling/agents2/ (aggregate style-vs-decoder study, REPORT_zh.md)
  - data_synthesis/codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py (run commit cb8503f; same code for the functions below)
created: 2026-09-28
updated: 2026-12-20
---

# The Latin hold: why podcast/YouTube consensus targets wait before English terms

**Question (Haoling, 2026-09-28).** consensus_v5 (12,500 audiobook rows) is fine; even_mix (1/3 audiobook, 1/3 podcast,
1/3 YouTube) stalls on ACL 60/60 ([[2026-09-even-mix-stall-profiling]]). Is it the timing mistake (podcast/YouTube timed
without the oracle), the speech style, or high-latency training data? Instruction: do not only look at outputs — open the
verbose trace of each problem row and find which futures / which vote step caused it.

**Answer.** Mostly neither the missing oracle flags nor "bad futures": it is a **timing token filter × speech style**
interaction. Before the vote, every probe distribution loses all tokens that contain ASCII letters
(`_disallowed_generation_token_reason`, rule `ascii_letters`, l.813; applied in `filter_distribution_token_ids`). When the
next Chinese output should be a Latin term (B1, CDC, Ceph, iPhone, Transformer), **every** voter — the oracle included —
loses that token, no token is eligible under `min_voters_ratio 1.0`, the vote stops at step 0 with `intersection=[]`, and
the timing step READs until a chunk boundary coincides with a sentence end (sentence-end completion) or the utterance ends
(final flush). The vote itself never commits Latin (0 Latin deltas written by the vote in 24,371 rows). Podcast/YouTube
targets contain far more Latin terms (brands, acronyms, tech words) and more mid-chunk sentence ends, so they hold far more
often and longer. **Status:** the data mechanism is strong (code + traces + counts); that it causes the ACL stall is
moderate (stall positions and controls fit; no intervention yet).

## Setup

- Verbose logs (`--compact-verbose`: futures, stop-step `intersection`, oracle audit; no per-future probabilities) parsed by
  `profiling/verbose/parse_verbose.py` (job `10597008`) into one record per utterance: 12,500 audiobook training rows
  (v3json-oracle-probe-35k-20260912, = consensus_v5 rows; even_mix's 4,166 audiobook rows are a subset), 10,753
  podcast/YouTube non-oracle rows (consensus-v5-podyou-26k-20260926: the 8,334 even_mix rows + all rows the oracle re-timing
  had finished), 3,537 oracle rows (consensus-v5oracle-podyou-26k-20260928, first finished). Parsed actions/deltas equal the
  per_utt outputs for every row; an independent re-parse of 450 raw logs matched with zero differences.
- Two workflows: aggregate style vs timing step vs latency (4 lenses + 2 skeptics, `profiling/agents2/`), and verbose trace
  (wait taxonomy, Latin hold, future blockers, 30+30 case studies, 3 skeptics, `profiling/verbose/agents/`).

## 1. Timing step vs style

Paired, same 3,261–3,537 podcast/YouTube utterances, oracle minus non-oracle: long-wait rows +0.8 pts (oracle more), lag
+0.10 s (oracle later), Latin-hold waits +0.014 per row [-0.024, +0.050], rows with a strict hold 308 both (discordant 51 vs
40, McNemar p = 0.29). **The oracle does not help** — it is filtered in the same batch; under a unanimous vote an extra voter
can only add a veto. Style (both oracle, podcast/YouTube minus audiobook): long-wait rows 2.04 % → 5.70 % / 6.75 %; Latin-kept
terms per hour 5.2 → 33 / 30. Speech rate, sentence length and question rate are the same across styles; disfluency is higher
but does not predict waits (AUC 0.49–0.50).

## 2. Wait taxonomy (per 100 speech chunks; rules applied in order)

latin_hold = next non-punctuation character of the final output is an ASCII letter; horizon_drop = one-token consensus
dropped by min_horizon 2; synonym_split = 2–4 tokens in the step-0 intersection; divergent = ≥ 5 tokens; too_few = ≤ 3 futures.

| cause | audiobook (consensus_v5, 282,918 chunks) | even_mix podcast/YouTube (non-oracle, 145,719) | oracle re-timing (3,537 rows) |
|---|---|---|---|
| all waits | 52.71 | 54.14 | 55.01 |
| latin_hold | 0.13 (0.3 %) | 2.43 (4.5 %) | 2.77 (5.0 %) |
| horizon_drop / divergent / synonym_split | 14.8 / 31.4 / 5.2 | 16.6 / 29.2 / 5.0 | 16.4 / 29.4 / 5.4 |
| **long waits (runs ≥ 8 chunks)** | 0.99 | 2.24 | 2.98 |
| of which latin_hold | **0.08 (7.7 %)** | **1.37 (61 %)** | **1.47 (49 %)** |

- Total wait rates are equal across styles; the excess is in long waits, and latin_hold is ~100 % of it (+1.29 of +1.26 per
  100; 75–100 % under other run definitions). Share of waits that end with Latin by run length (podcast/YouTube): 3–4 chunks
  2.7 %, 8–11 65.5 %, 12–15 39/41, ≥ 16 39/40 (audiobook 5.5 % at 8–11).
- Signature in the trace: step-0 `intersection=[]` has Latin next in 99.3 % (podcast/YouTube) / 97.6 % (audiobook); non-Latin
  stops almost never show [] (6 / 141,262 audiobook). [] alone finds ~72 % of Latin-hold waits.
- Holds per 1,000 rows: audiobook 6.2, even_mix podcast/YouTube 73.4, oracle 93.3; the term had already been heard when the
  hold began in 529 / 612 (podcast/YouTube). Released only by the final chunk: 36 % / 43 % / 49 %. Mid-chunk sentence ends
  (no completion): 12.8 % vs 31.5 % / 34.3 % of non-final sentence ends.
- Per encounter the risk is similar (≥ 8-chunk hold after a Latin-start write: 21.7 % audiobook vs 21.8 %); the difference is
  the number of encounters (Latin-start writes 0.08 % vs 1.34 % of writes, ~17x; brand / tech / acronym holds ~100x).
- Hold shapes: direct (next word is the term, 94 %); parenthetical (the vote itself writes "美国疾病控制与预防中心（" and the
  bracket can only hold the English name, ~20 %); near-Latin (one agreed token such as "您的" or "（" then [] and the token is
  dropped by the horizon filter — counted as horizon_drop, so latin_hold is a lower bound).
- Non-Latin waits have the same mechanisms and rates in both styles: short sentence-initial prefixes and head-final
  structures ("the X of Y"), futures ending in despite / due to / if / when that the probe fronts in Chinese (~10 % of step-0
  failures, not re-verified), synonym splits at step 1 (能够 / 具备 / 有能力). Contrastive vs plausible, gemma vs Qwen,
  number of futures, raw-filter drops, disfluency: no style difference. Each extra future adds a veto (+0.3–1.0 pt).

## 3. Cases (futures and votes)

- **YOU0000013417_16** "The edge of B one is in a little bit from the edge of A one." Before "B one" the step-0 intersection
  is ordinary divergence (futures about rivers, cliffs, tables → 河岸 / 悬崖 / 桌子); after it, [] in every chunk; the oracle's
  best allowed token 第一 stays < 0.1. The sentence end falls mid-chunk, so no completion: both timing runs wait chunks 8–29
  (~21 s) and flush "B1的边缘比A1的边缘稍微靠里一点。…" at the end.
- **POD0000010240_48** the vote writes "此外，美国疾病控制与预防中心（" itself, then [] for 19 chunks (~18 s) while futures
  move on ("went home immediately"); the last chunk writes "CDC）收集数据的方法…" plus two more sentences.
- **POD0000005992_30** "does your ceph …": all voters agree on 您的, step 1 is [], the one token is dropped by the horizon
  filter, 4 chunks; released when "get managed?" ends on a chunk boundary.
- **POD0000000044_16** after "弗兰克·劳埃德·赖特" the vote agrees on "（" and then [] for 19 chunks; the final chunk writes
  "（Frank Lloyd Wright）…".
- **POD0000003086_20** "NPR health correspondent …": intersection ['美国'] for 6 chunks — some voters keep 美国…, others'
  top token NPR is deleted (the ~22 % of hold chunks with a non-empty intersection).
- Contrast **AUD0000000035_705**: a 13-chunk non-Latin wait (他早已 → [暗自, 想着, 考虑, …]) ends mid-sentence by the vote
  (暗自思量…); 60 % of audiobook non-Latin long waits end that way, a Latin hold never can.

## 4. Link to the test-set stalls

- even_mix ACL stalls > 10 s: 25 / 28 start before an English term (18 resume with the term, 7 drop it, e.g. NQ after 96 s);
  24 / 26 after removing stalls shared with the baselines; consensus_v5 has 3.
- **Correction:** "even_mix does not stall more on TED" is wrong — raw counts were dominated by ~140 audio pauses every model
  shares. Removing shared ones: even_mix 11 vs consensus_v5 0, 10 / 11 before English terms (iPad, MINI Cooper, DigiNotar);
  sign test over 7 talks p = 0.008.
- Only Latin: writes starting with a digit (not filtered) show no pre-wait (TED 0 / 73 with ≥ 5 s gap); Chinese-start writes
  have the same pre-wait rate for even_mix and consensus_v5 (ACL 1.9 % vs 1.9 %).
- Partly explained: ACL has 3.6x more Latin-bearing reference sentences per hour than TED, but the per-sentence stall risk is
  also 3.4x higher (4.66 % vs 1.38 %, CI 1.6–7.3) — candidates: repeated new acronyms in one talk, unstable ASR spelling,
  non-native speakers (untested).
- Not proven causal: 5 ACL talks, one training and one decode per model. nolongwait kept ~86 % of the Latin holds (holds at
  row start and inside 11.52 s turns are untouched by the ≥ 7.68 s rule), and its stalls are still 15 / 16 before English
  terms — but it has fewer holds and more stalls than even_mix (15 vs 9 at 1920–3840: 6 / 6 / 3 vs 6 / 2 / 1), so run-to-run noise may be ~2x.
- Training timing of terms: mean delay from hearing to writing a Latin term — even_mix 4.66 s (31 % held to the last turn),
  consensus_v5 3.20 s, Hibiki 1.67 s, word-align 0.46 s. Average lag is not higher: even_mix vs consensus_v5 +0.03 s.

## 4b. Probe replay: futures or probe? (2026-09-28, job `10599164`)

Haoling asked whether the wait comes from the future sampling or from the probe (e.g. no Chinese name for CDC), and to judge
honestly whether the no-English rule should change. 500 chunks were re-sent to the same Qwen3.6 probe with the timing step's own
prompt / payload / vote code (`/home/haolingp/slurm_runs/probe_replay_latin_20260928/`: `build_cases.py`, `replay_probe.py`,
`results.jsonl`; analysis workflow outputs under the local scratchpad `probe_replay/agents/`). The replay is faithful: under
today's rule it reproduces the logged outcome (hold chunks fail 200/200, 59/60, 60/60; passing controls pass 98/100 with the
same first token).

- **It is the filter.** At hold chunks the probe confidently wants English: 4,154 / 4,319 voters' top-1 is an ASCII token,
  median p 0.91; the best allowed (Chinese) token has median p 0.004. Voters agree: top-1 identical across all voters in
  253 / 320. The true continuation voting alone passes today's rule in 23 / 259 and in 259 / 259 with English allowed — so
  better futures cannot fix it. (At ordinary failed votes voters really split: unanimous 1 / 80.)
- Without the ASCII rule 304 / 320 hold chunks pass; the 16 left are real future disagreement (11) or probe uncertainty (5).
  297 / 304 commits start with exactly the term the timing step wrote later (today via final flush 165 or sentence-end
  completion 138, median 3 chunks later).
- Controls: 100 / 100 passing votes keep the same first token; 0 / 79 ordinary failed votes start passing.
- **The rule is applied twice**: today's commit step (`sanitize_pending_token_ids`) would strip the English from 304 / 304
  relaxed commits, leaving broken text ("1的边缘比1的边缘") — vote and commit must change together.
- "Heard-word only" (S2) adds little: it blocks 4 correct terms whose ASR spelling differs (HTML5 from "H T M L", ABC,
  PostgreSQL from "postgressql", MBTI) and catches 1 bad word (supposedly); 1–2-letter pieces pass its check anyway.
- By term type (offline reference keeps English): tech terms 23/23, letters / codes 18/19, initials 15/15, acronyms without a
  common Chinese name 25/28, brands 62/72 → English is right; person names 1/8, places 1/4, titles 0/11 → the reference writes
  Chinese. CDC has a standard Chinese name: 68 / 320 holds are a **gloss** — the vote already wrote "美国疾病控制与预防中心（"
  / "麻省理工学院（" and waits for the English inside the bracket (every voter wants MIT, p = 1.000); the timing step writes such
  glosses 4–6x more often than the reference.
- Costs of relaxing (devil's advocate, confirmed): ~2–6 / 320 ordinary English words (supposedly, cottage — already present in
  today's final output); pure-English turns 28 / 304 releases; glosses would be written on time rather than removed.
- Side observation (to verify; still not verified as of 2026-12-20, no result in the wiki or RUN_BOARD): the probe temperature / top-p may not change the returned logprobs (vLLM returns raw logprobs
  by default), which would explain why the oracle and non-oracle timing runs look alike.

> **Outcome (added 2026-12-20):** the pilot ran (section 4c) and the recommendation was adopted as option C (section 4d).

**Recommendation (inference, pending a pilot; done, see the outcome above):** remove the `ascii_letters` rule in `_disallowed_generation_token_reason`
(used by both the vote and the commit), keep the other filters and the unanimous vote; no heard-word restriction; no special
rule for person names (a token rule cannot create a Chinese name; decide name policy separately); handle glosses at commit
(drop a "（English）" gloss right after its Chinese name, do not commit a lone "（" at a chunk end); apply the same gloss /
spacing handling to sentence-end completion and the final flush. The lab-repo timing step (feat-consensus-de-ja) has the same
rule and a test `test_japanese_probe_drops_latin_letters_like_chinese` to update. Pilot: re-time 1,000 podcast/YouTube rows
(500 with holds, 500 random) with the new vs old rule; accept if holds wait ≥ 2 chunks less, latency down, COMET not lower,
≤ 1 % rows with new English not in the reference, gloss rate near the reference, 50 pure-English turns look fine.

**Pilot (approved 2026-09-28 23:40; finished, result in section 4c):** `/home/haolingp/slurm_runs/consensus-v5oracle-latinfix-pilot-20260928/`
— the same 1,000 podcast/YouTube rows timed with the v5 oracle recipe, old rule vs `--allow-latin-tokens` (run-local
timing copy; the flag relaxes both the vote filter and the commit sanitize), paired futures via a fixed sampler seed;
result in `summary.txt`.

## 4c. Pilot result: allow English tokens + the QE filter (option C, 2026-09-29)

Same 1,000 podcast/YouTube rows (500 with an earlier Latin hold, 500 random), v5 oracle recipe, old rule vs
`--allow-latin-tokens` (vote and commit keep ASCII tokens), then the canonical SEGALE → MetricX QE ≤ 3.0 → length filter
(`/home/haolingp/slurm_runs/consensus-v5oracle-latinfix-pilot-20260928/`: `summary.txt`, `qe_report.txt`).

| | old rule | allow English (C) |
|---|---|---|
| hold rows: Latin-hold chunks / row | 6.81 | 0.67 |
| hold rows: English term written after it is heard | 7.0 chunks | 1.7 chunks |
| hold rows: laal | 10.45 | 5.70 |
| tech100 (100 longest holds): hold chunks / laal | 16.65 / 18.2 | 1.25 / 4.9 |
| XCOMET, all rows (hold / random) | .7070 / .7527 | .7018 / .7499 |
| XCOMET, QE survivors (hold / random) | .7735 / .8172 | .7733 / .8135 |
| rows surviving QE + length | 556 / 1,000 | 546 / 1,000 |
| rows copying English (kept by QE) | 3 (0) | 5 (0) |
| Latin share of characters after QE | 7.54 % | 7.84 % |

The latency gain is large and the quality cost small (−0.004 XCOMET overall before QE, −0.002 after); QE removes every
row that copies English, and after QE the English share is essentially unchanged. The fixed sampler seed did not pair the
futures (identical futures in 304 / 5,559 chunks), so the comparison is paired by row, not by future. A narrower
"terms" rule built from the reference translations was dropped as reference-dependent (Haoling), and shape-only rules (B)
are kept as the fallback if C turns out not to be enough.

## 4c'. P1 result: removing the Latin-hold rows removes the stalls (2026-09-30)

Retrain test, no re-timing: latinswap = the even mix with its 713 Latin-hold rows replaced by clean same-source spares;
randswap = 713 random non-hold rows replaced by the same spares (control). Same recipe (w0.2, 4 L40S, one seed).
ACL 60/60 silences > 10 s at 960 / 1920 / 2880 / 3840 ms: latinswap **2 / 0 / 0 / 0**, randswap 15 / 4 / 6 / 2, even-mix
19 / 6 / 2 / 1, consensus v5 (audiobook only) 2 / 0 / 1 / 0. Decision rule (≤ 6 at 960 + 1920 for latinswap while the
control keeps ~19) → **supports the Latin-hold story**. BLEU / XCOMET / LongYAAL ms:

| chunk | latinswap | randswap | even-mix | consensus v5 |
|---|---|---|---|---|
| 960 | 49.45 / .7876 / 2059 | 46.47 / .7696 / 4634 | 48.07 / .7738 / 2364 | 50.86 / .7901 / 1902 |
| 1920 | 52.80 / .7987 / 2240 | 53.03 / .8012 / 2735 | 49.91 / .7762 / 5144 | 53.01 / .8003 / 2258 |
| 2880 | 54.73 / .8019 / 2765 | 54.35 / .8120 / 3326 | 54.48 / .8087 / 3012 | 54.41 / .8070 / 3242 |
| 3840 | 55.22 / .8062 / 3234 | 54.79 / .8135 / 4054 | 54.82 / .8056 / 4178 | 54.48 / .8086 / 3280 |

At equal latency the two arms are about level on XCOMET (latinswap 2880: .8019 at 2765 ms; randswap 1920: .8012 at
2735 ms). randswap on Simul-tst also stalls more at 1920 (38 silences > 10 s vs v5 24) and writes ~6 % less, so its
Simul-tst LongYAAL (934 ms at 1920) is not a usable latency. Run dir
`/home/haolingp/slurm_runs/consensus_v5_even3src_latinswap_20260928/`.

latinswap on Simul-tst COMMON (2026-10-01): BLEU 48.48 / 51.79 / 53.37 / 52.85, XCOMET .8534 / .8679 / .8693 / .8720,
LongYAAL 1447 / 1947 / 2488 / 2971 ms — level with consensus v5 (.8575 / .8700 / .8678 / .8715 at 1500 / 1988 / 2501 /
2998 ms). Silences > 10 s per chunk size: latinswap 27 / 25 / 25 / 24, v5 26 / 24 / 26 / 26, randswap 28 / 38 / 27 / 28
(TED talks have long audio pauses, so the floor is ~25). So on both test sets the model without the Latin-hold rows
behaves like the audiobook-only v5 model.

## 4d. Adopted: English tokens allowed by default, all three styles re-timed (2026-09-29)

Haoling (2026-09-29 22:20): adopt option C as the timing default and re-run all three GigaSpeech styles with the full chain.
BABEL commit `4de99ed`: `BLOCK_LATIN_TOKENS = False` (`--block-latin-tokens` restores the old rule; per-row
`decoder_settings.block_latin_tokens`), Qwen tag tokens (`<think>`, `<|im_end|>` …) still blocked explicitly, the space
between two English words kept at the sentence-end completion join. Smoke (4 rows): POD0000010240_48 writes
美国疾病控制与预防中心（CDC） in the chunk that hears "CDC is collecting"; YOU0000013417_16 writes B1 at chunk 10 / 30.
Full runs (submitted 22:50): `consensus-v5oracle-latin-aud-35k-20260929` (35,000 audiobook rows) and
`consensus-v5oracle-latin-podyou-26k-20260929` (26,000 podcast + YouTube rows), canonical SEGALE → MetricX QE ≤ 3.0 →
length 0.7–1.5 → convert, then an even mix (4,166 / 4,167 / 4,167, plain seed-42 draw per source) → train w0.2 → ACL +
Simul-tst. Pipeline and job ids: `/home/haolingp/slurm_runs/consensus_v5latin_even3src_20260929/`, board §12. P2 (a)–(c)
below are superseded by C.

## 4e. Result: the v5 + English-terms even-mix model (2026-10-02 ACL, 2026-10-03 Simul-tst)

Even mix 4,166 audiobook / 4,167 podcast / 4,167 YouTube from the re-timing runs with English tokens allowed (survivors 6,146 /
7,563 / 7,906), trained like every w0.2 model (12,375 rows after the 1 % split). ACL 60/60: **no silence > 10 s at any
chunk size** (longest gap 9 s; old even mix 19 / 6 / 2 / 1, consensus v5 2 / 0 / 1 / 0). XCOMET mean / SD / CV and BLEU ±
bootstrap SD at 960 / 1920 / 2880 / 3840: .7893 / .160 / .203 — 49.10 ± 0.87; .8129 / .141 / .174 — 53.10 ± 0.89; .8153 /
.149 / .183 — 54.57 ± 0.85; .8114 / .145 / .179 — 54.02 ± 0.82 (BLEU from scores.tsv, SD from the bootstrap; corrected 2026-12-20 from 54.45 / 53.99, which come from the bootstrap table); LongYAAL 1767 / 2245 / 2793 / 3293 ms. Paired XCOMET vs
consensus v5: 4-chunk average +0.0057 [+0.0015, +0.0099], p 0.009; 1920 +0.0126 (p 0.0009); 960 / 3840 not significant.
So fixing the Latin hold turns the diverse-source mix from worse than audiobook-only into slightly better on ACL, at the same
latency. Table: board §12; scores `…/consensus_v5latin_even3src_20260929/segment_scores_20261002/`.

Simul-tst COMMON (eval scores.tsv) at 960 / 1920 / 2880 / 3840: BLEU 47.38 / 50.82 / 51.70 / 52.49, XCOMET .8625 / .8733 /
.8775 / .8775, LongYAAL 1456 / 1989 / 2533 / 3009 ms, vs consensus v5 49.7 / 52.3 / 53.3 / 53.7, .858 / .870 / .868 / .872,
1500 / 1988 / 2501 / 2998 ms: **XCOMET higher at every chunk size (+.003 to +.010) at the same latency, BLEU 1.2–2.3
lower** (highest XCOMET of all w0.2 models on Simul-tst; figure `scripts/plots/out/final_comparison_even_20260930/`).
Gaps > 10 s on Simul-tst are alike for every system (26 / 22 / 24 / 28 here, v5 26 / 24 / 26 / 26, old even mix 30 / 25 /
26 / 30): they follow the talks' own pauses. (Note 2026-12-20: these raw counts include about 25 audio pauses every model shares, so they
cannot show whether a model stalls more; section 4 shows the old even mix does stall more on TED once the shared pauses are
removed, and that count was not redone for this model.) Per-sentence XCOMET mean / SD / CV
on Simul-tst: .8625 / .143 / .166, .8733 / .135 / .155, .8775 / .134 / .153, .8775 / .134 / .153 (v5: .8575 / .144 / .168,
.8700 / .135 / .155, .8678 / .139 / .160, .8715 / .138 / .158); paired XCOMET vs v5 +.0050 / +.0033 / +.0096 / +.0060,
4-chunk average **+.0060 [+.0042, +.0077], p .0001**, every level significant after Holm (1920 weakest, p .044); BLEU
bootstrap SD ~0.36, so its 1.2–2.3 drop is real (`segment_scores_20261002/summary_simul_tst_common.tsv`).
Word-align and Hibiki-Qwen3.6 rebuilt on exactly these 12,500 utterances (same audio clips and multipliers):
[[2026-10-even-mix-method-comparison]] — consensus beats word-align on Simul-tst and ties it on ACL, and has a small
XCOMET-only edge over Hibiki on Simul-tst; fixing the multiplier at 1 gives no gain.

## 5. Proposed fixes and tests (status 2026-09-29: C adopted, P1 A/B still running; outcomes added 2026-12-20 in the table)

| # | what | cost | decision rule |
|---|---|---|---|
| P0 | nolongwait ACL seg960 (queued as `10596391`) | 1 inference | size of run-to-run noise |
| P1 | cheapest decisive test, no re-timing: A = even_mix with its ~713 Latin-hold rows replaced by clean same-source spares; B = the same number of random non-hold rows replaced (control) | 2 trainings + ACL 960/1920 + TED 960 | supports: A ≤ 6 stalls > 10 s while B ≥ ~15; refutes: A still ≥ 15, before English terms; 7–14 → another seed |
| P2 | timing fix (data side): (a) allow a token with ASCII letters if its letters are a case-insensitive substring of an English word already heard; (b) run sentence-end completion also for mid-chunk sentence ends; (c) recognize "shouldn't." / "no." as ends. Pilot: re-time ~300 hold rows with full verbose | pilot ≈ one timing task; full re-timing ≈ the oracle re-timing | (a) could release 90–98 % of holds (term heard in 590 / 612); (b) shortens long holds ~1.35x. Accept if ≥ 80 % of holds end within 1 chunk of hearing the term, [] stops < 0.5 % of READs, no leaked "the / a", BLEU not lower. Risks: case / subword splits (Kubernetes vs kubernetes, B1 vs B-1), ASR spellings |
| P3 | keep the oracle re-timing running as a test | running | predicted: Latin holds unchanged and the oracle even mix still stalls before English terms; if it does not, the Latin story weakens |

> **Outcomes (added 2026-12-20).** P0 done: nolongwait ACL silences > 10 s 15 / 6 / 6 / 3 vs even mix 19 / 6 / 2 / 1, so the long-wait filter did not help and run-to-run noise looked large (RUN_BOARD 2026-09-28 21:00, 2026-09-29 03:00). P1 done: supports the Latin-hold story (section 4c'). P2 superseded: option C, English tokens allowed, adopted 2026-09-29 (section 4d) and verified (section 4e). P3: the oracle re-timing was paused 2026-09-29 at 14,561 / 26,000 rows and replaced by the English-allowed run ([[consensus-v5-oracle-recipe]], "Runs that follow this recipe"); its paired result is in section 1.

Also recommended by the aggregate study: extra training seeds for even_mix and consensus_v5 (needs a training-seed option),
and an audiobook-only control with even_mix's hours / steps (71.7 h / 644 steps vs 82.7 h / 742).

## Ruled out or corrected

"The oracle re-timing fixes it" (refuted, §1); "bad futures cause the Latin waits" (refuted for [] chunks — all 12–13
voters lose the term, futures are often unrelated to it); "podcast/YouTube futures are harder / contrastive is worse /
disfluency / future count / raw filter" (no style difference); "dropping ≥ 7.68 s rows fixes it" (refuted); "holds last to
the sentence end" (corrected: to a chunk-aligned sentence end or the utterance end); "audiobook hides many parenthetical
holds" (refuted: 204 / 208 are Chinese quotation marks); "even_mix does not stall more on TED" (refuted, §4).

## Sources
- [[2026-09-even-mix-stall-profiling]], [[consensus-v5-oracle-recipe]], [[data-quality-and-domain-transfer]],
  [[2026-09-talk-error-analysis]]
