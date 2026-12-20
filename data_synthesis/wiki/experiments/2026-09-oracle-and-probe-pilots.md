---
title: Oracle-future audit, oracle vote A/B, and probe-sampling pilots (2026-09-10 … 09-11)
type: experiment
tags: [synthesis, consensus, oracle, probe, pilot, method-v5, negative-result]
sources:
  - /home/haolingp/slurm_runs/oracle-future-audit-50cases-20260910/run_manifest.txt
  - /home/haolingp/slurm_runs/oracle-n1-50cases-20260911/run_manifest.txt
  - /home/haolingp/slurm_runs/oracle-n1-50cases-20260911r2/run_manifest.txt
  - /home/haolingp/slurm_runs/oracle-5veto-20260911/run_manifest.txt
  - /home/haolingp/slurm_runs/probe500-20260911s/run_manifest.txt
  - /data/user_data/haolingp/data_synthesis/outputs/gigaspeech/consensus_decoding_prod/{oracle-n1-50cases-20260911,oracle-5veto-20260911,probe500-20260911s,ab5veto-20260911}
  - ../codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py
created: 2026-09-12
updated: 2026-12-20
---

# Oracle-future audit, oracle vote A/B, and probe-sampling pilots

The synthesis-only pilots that preceded the version-5 production run
[[2026-09-v3json-oracle-probe-35k]]. Concept: [[oracle-future-vote]]. All arms use the frozen
version-4 timing (`v3json-boundary`: v3 suffix-ICL prompt with JSON schema, source-only sampler
context, sentence-anchor window, sentence-end completion, `MIN_VOTERS_RATIO=1.0`, samplers
`gemma-4-E2B-it` + `Qwen3.8-27B-FP8`, probe `Qwen3.6-35B-A3B-FP8`) and the frozen input TSV
`/data/group_data/li_lab/haolingp/consensus_handoff/train_xl_case_robust_asr_filtered_frozen_llm_reference.tsv`.
Metrics are synthesis-time char-BLEU against the frozen LLM reference and word-based text LAAL —
**not** trained-model results, and per [[comet-vs-bleu-ranking]] not the decision metric.

## 1. Oracle audit — does the sampled future set miss the real ambiguity? (2026-09-10/11)

Question: among tokens the strict intersection committed, how many would the **true source
continuation** have refused? (`--oracle-future-audit`, commits unchanged.)

The dedicated audit job `10387570` (run `oracle-future-audit-50cases-20260910`) exited after 2 s
and its per-utterance JSONs carry no audit field; the usable audit came from the `probesample` arm
of `oracle-n1-50cases-20260911` (job 10402843), which ran the audit alongside the probe change on
the same 50 cases as the archived `v3json-50cases-20260907` control.

| quantity | value |
|---|---|
| cases / committed steps audited | 50 / **2,141** |
| steps the true continuation would veto | **5 = 0.23 %** |
| p(committed token \| oracle future): mean / median | 0.726 / 0.824 |
| steps with that probability < 0.1 | 71 = 3.3 % |
| worst single case | 2.4 % (1 of 41 steps) |
| per-step `[ORACLE]` lines in the verbose logs (all steps, incl. rejected) | 3,105; 5 `would_veto` |

The five vetoed steps, all with `committed_prob_under_oracle` = 0.0:

| case | step | committed | oracle top token |
|---|---|---|---|
| `AUD0000000278_1` | 4 | ， | 是错误的 |
| `AUD0000000309_18` | 1 | ， | 或 |
| `AUD0000000014_274` | 1 | 过去 | ， |
| `AUD0000000193_250` | 1 | 德的 | ， |
| `AUD0000000366_729` | 1 | 缓解 | 让她 |

**Reading.** Twenty sampled futures under a unanimity gate are already almost as strict as
adding the ground truth. Early commitment in this method is therefore *not* mainly a sampling-
coverage problem; letting the source vote changes ≈ 0.2 % of commits (≈ 9 % of utterances touched
somewhere, matching the 5/50 observed). Note the earlier 100-case figure "the real continuation
appears among the futures in 23 % of steps" measures something else (exact presence, not vote
agreement).

## 2. Probe sampling on the same 50 cases (`probesample`, job 10402843)

Probe request `temperature 0.6 / top_p 0.95 / top_k 20` instead of greedy, everything else frozen.

| arm | mean char-BLEU | mean word LAAL |
|---|---|---|
| control `v3json-50cases-20260907` (probe T=0.0) | 45.73 | 5.38 |
| probesample (T=0.6 / 0.95 / 20) | 46.24 | 5.22 |
| paired Δ (95 % CI) | **+0.51 (−1.09 … +2.11)** | −0.16 (−0.58 … +0.25) |

47/50 predictions differ, per-case swing −20.75 … +12.94 (sd 5.77). Power calculation: ≈ 491
cases needed for +0.51 to reach significance ⇒ section 4.

## 3. Oracle vote A/B on the five veto cases (`ab5veto-20260911`, job 10404773)

The first attempts to let the oracle vote crashed: jobs 10402842/10402844 and their retry
10403923/10403924 all FAILED after ~4 min with an `IndexError` (`futures[i]` ran off the end once
the oracle became voter N+1; fixed with `voter_labels`). A second set, `oracle-5veto-20260911`
(jobs 10404271–10404273, control 41.28 / oraclevote 43.73 / both 45.02 char-BLEU), ran **without a
fixed sampler seed**, so the three arms drew different futures and were retired as
non-attributable (still listed in the viewer as `veto5_*`, marked 作废). **Note (2026-12-20):** [[oracle-future-vote]] and the 09-12 notes file (`data_synthesis/reports/consensus_method_versions_notes_2026-09-12.md`) give the same three numbers (41.28 / 43.73 / 45.02) to the seeded `ab5veto` run, so the two sources disagree on which run they belong to; the BABEL manifests were not checked and the numbers are left as they were. The attributable run is
`ab5veto` (seed 1015 on all arms, full per-future distributions, `COMPACT_VERBOSE=0`):

| arm | oracle | probe | notes |
|---|---|---|---|
| `ab5_control` | audit only | greedy | shares the sampled futures with the other arms (verified byte-identical candidate lists) |
| `ab5_oraclevote` | **votes** | greedy | `[ORACLE] {"voted": true, ...}` on every step |
| `ab5_both` | **votes** | 0.6 / 0.95 / 20 | the version-5 configuration |

Under a live vote `would_veto` is 0 by construction (338/338 steps voted, 0 vetoes in the log),
because a token the oracle refuses is never committed. Five cases only, chosen because they are
the ones the oracle disagrees on, so their BLEU means are a mechanism check, not an estimate.
Viewer (was a local server during the 2026-09 session, not live now): `http://127.0.0.1:8768/ab5_both/index.html#case=AUD0000000014_274`
(bundle root `/private/tmp/trajectory-viewer-source-only50-20260907`).

## 4. Powered probe test: greedy vs sampled on 500 rows (`probe500-20260911s`, jobs 10404698/10404699)

Rows 0–499 of the frozen TSV, sampler seed fixed at 1015 (the first submission had `seed=None`
and was cancelled while pending because it would have measured sampler noise). Primary metric:
repetition inside the synthesized targets, the thing the greedy-probe hypothesis predicts.
`sampled` task 3 hit TIMEOUT, so 491 of 500 pairs are complete (the missing nine are
`AUD0000000003_85…_874`).

| metric (paired, n=491) | greedy | sampled | Δ (95 % CI) |
|---|---|---|---|
| turns with an in-turn repeat (unit ×3+) | 0.00 | 0.00 | 0 |
| adjacent identical turns | 0.00 | 0.00 | 0 |
| worst repeat multiplier | 0.00 | 0.00 | 0 |
| cases with any repetition | **0 / 491** | **0 / 491** | — |
| char-BLEU | 46.94 | 46.91 | **−0.03 (−0.54 … +0.49)** |
| word LAAL | 5.53 | 5.50 | −0.03 (−0.13 … +0.07) |
| output chars / non-empty turns / chars per turn | 104.4 / 13.1 / 8.08 | 104.3 / 13.2 / 8.05 | all within noise |
| byte-identical predictions | 45 / 491 (9.2 %) | | |

**Reading.** The probe change alters almost every trajectory and changes nothing measurable.
There is no repetition in the synthesized targets under either setting, so "greedy probe causes
repetition" is not a synthesis-level effect; the repetition seen at evaluation time is explained
by the training/test horizon mismatch in [[2026-09-train-test-horizon-gap]].

## 5. Side finding: the min-consensus-horizon filter is a latency tax

While reading the traces: `--min-consensus-horizon` (default 2) discards a step whose consensus
produced exactly one token and turns it into READ. It fires on 10–15 % of chunks (ab5_control
10.1 %, p16 arms 12.9–15.0 %, probe_t06 13.7 %), almost always on pronouns, connectives and commas
(她×11, 他×9, 直到×9, 我×7, ，×5 …). Fate of the dropped token (probe_t06 / p16_greedy /
p16_sampled): committed unchanged later **77.5 / 79.6 / 73.7 %** (mean delay 1.33 chunks),
replaced by something else 8.3 / 14.3 / 15.8 %, never committed 14.2 / 6.1 / 10.5 %. So the
filter buys one avoided lock-in for roughly three unnecessary waits. Not changed; a token-class-
aware rule was suggested and parked.

## 6. Decision

Haoling saw the null 500-case result and the 0.23 % audit and decided to run the combined
configuration ("both") at production scale anyway, on the argument that the source candidate is
cheap insurance against sampler misses and that the mentor's inference-side setting should also be
the synthesis-side setting. Recorded in [[2026-09-v3json-oracle-probe-35k]] together with the CI
so the eventual trained result can be read against it.

## Related
- [[oracle-future-vote]], [[2026-09-v3json-oracle-probe-35k]], [[consensus-method-evolution]],
  [[2026-09-suffix-icl-v3-50cases]] (the control arm and the reproducibility caveat: identical
  configs agree on 2/10 predictions, so 50-case ~1 BLEU differences are noise),
  [[2026-09-train-test-horizon-gap]], [[comet-vs-bleu-ranking]].
