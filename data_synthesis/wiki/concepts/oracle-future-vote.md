---
title: Oracle Future Vote (true source continuation as future N+1) and probe-distribution sampling
type: concept
tags: [synthesis, consensus, future-sampling, oracle, probe, method-v5]
sources:
  - ../codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py
  - ../codes/gigaspeech/future_sampling/tests/test_oracle_future_audit.py
  - /home/haolingp/submit35k.sh
  - /home/haolingp/slurm_runs/v3json-oracle-probe-35k-20260912/run_manifest.txt
created: 2026-09-12
updated: 2026-12-20
---

# Oracle Future Vote and probe-distribution sampling (method version 5)

> **Superseded in the current timing step (note 2026-12-20):** this page describes the September 2026 v5 vote. In the anchored ratio vote that the timing step has used since design v3 (ST, `code_v27`) the true continuation does not vote; it is only the yardstick max(P_true, ε) (see Updates 2026-10-31 and [[timing-pipeline]]).

Two timing changes layered on top of the version-4 `v3json-boundary` method
([[consensus-method-evolution]]). Both are opt-in flags of
`consensus_decoding_token_id_level_instruct.py`, default off, so every earlier run is untouched.
Production run: [[2026-09-v3json-oracle-probe-35k]]. Pilots: [[2026-09-oracle-and-probe-pilots]].

## Change A — the true source continuation votes as future N+1 (`--oracle-future-vote`)

**Idea (Haoling, 2026-09-09).** The futures are only a sample of what the sentence could become.
If none of the 20 sampled futures contains the reading that would block a token, the strict
intersection passes and the timing step commits early (case `AUD0000000003_1015`: "And the fork flew"
→ 飞 committed, then "into a dozen pieces" arrived and the sentence closed as 叉子飞成了十几块碎片).
Adding the *actual* continuation from `src_text_full` as one more candidate future makes the
sampled set span at least the reading that really happens. It is not a leak into the training
target: the oracle is one voter among N+1, it can only vote, and under the strict gate it can only
**veto** a token that the sampled futures would have committed — it can never supply a token the
others did not propose (`consensus.py:66` is an intersection).

**Mechanism.**
- `oracle_future_suffix(source_units, source_observed_full)` = the text of `src_text_full` after
  the observed prefix, **crossing unit boundaries** and cut at the sampler's own character budget
  (`MAX_SUFFIX_CHARS` = 200), backing off to a word boundary. The first implementation stopped at
  the `src_text_full` unit boundary; because 279/537 units end on a comma, that gave the oracle a
  systematically shorter view than the sampled futures and would have under-vetoed (commit
  `69fbf2e`). The horizon must match the sampler's, not the segmentation's.
- The oracle is appended to `full_sources`, probed in the **same batch** as the sampled futures
  (no extra round trip), and — only with `--oracle-future-vote` — counted in `n_voting`, so under
  `min_voters_ratio=1.0` the true continuation must also agree before a token commits.
- `--oracle-future-audit` (commit `8f03cf0`) is the shadow form: same probe, but the oracle is
  sliced off before `distributions` is built, so commits are byte-identical to the frozen method and
  the log records per step `would_veto` and `committed_prob_under_oracle`. Tests pin that the slice
  happens before the vote and that `choose_consensus_token` never sees the oracle.
- Verbose log: `[Selected candidates] [ORACLE] source continuation | oracle | model=oracle ... count=1`
  plus one machine-parseable `[ORACLE] {json}` line per step; the trajectory-viewer builder
  accepts the `oracle` group (`build_review_bundle.py` `GROUP_RE`).

**What the audit said before the vote was switched on** (50 cases, 2,141 committed steps): the
true continuation would have vetoed **5 steps = 0.23 %**; mean probability of the committed token
under the oracle 0.726, median 0.824; 3.3 % of steps below 0.1; worst single case 2.4 % (1/41).
The sampled futures almost never miss the real ambiguity, so the vote is expected to change
about 0.2 % of commits (≈ 5 of 50 utterances diverge). See [[2026-09-oracle-and-probe-pilots]].

**Known risk, recorded not resolved.** The oracle is one draw from the continuation distribution
but under `ratio=1.0` it carries the same veto power as the whole sampled set. When the real
continuation is *atypical*, its veto punishes a commit that was the right bet given the prefix,
and teaches the student to over-wait for bad luck it cannot see. The student only ever sees the
prefix, so an oracle-justified wait is not predictable from its input. `RESEARCH_TODO.md`
(2026-09-09) argued for keeping it a labeled diagnostic/ceiling arm; Haoling chose to let it vote
in production anyway (2026-09-11), so the 35k run was a live test of whether the ≈ 0.2 % of vetoed
commits matter downstream. **Outcome (added 2026-12-20):** the 35k run finished and was evaluated; v5 vs v4 at w0.2 is small and mixed (ACL XCOMET .7901 / .8003 / .8070 / .8086 vs .7813 / .7982 / .8088 / .8039; Simul-tst .8575 / .8700 / .8678 / .8715 vs .8519 / .8638 / .8665 / .8645), and the flags stay confounded ([[2026-09-v3json-oracle-probe-35k]]). The softer design (veto only when `committed_prob_under_oracle` < ε) was never built as such; the later anchored ratio vote has an ε floor on the yardstick instead ([[timing-pipeline]], [[2026-11-decoder-ablation-v4]]).

## Change B — the probe distribution is sampled, not greedy (`--probe-temperature/top-p/top-k`)

**Idea (Siqi via Haoling, 2026-09-11).** The translator probe has always been requested with
`temperature 0.0`; the mentor's claim is that a greedy translation model repeats itself and that
production inference should use `temperature 0.6, top_p 0.95, top_k 20`. The new flags send those
values on the `/completions` probe request.

**What actually changes.** The probe emits `max_tokens=1` and the timing step consumes `top_logprobs`,
never the drawn token, so the probe does not "sample" a token; temperature/top-p/top-k reshape the
**reported distribution** that `_select_candidates` reads (candidate set = top-k 6 tokens with
p ≥ 0.1). Verified live: with the same seed and inputs, 47 of 50 predictions change, so vLLM
applies the scaling before returning logprobs.

**Measured effect at synthesis level: none.** 500-case paired test, sampler seed fixed at 1015 so
both arms see identical futures: char-BLEU −0.03 (95 % CI −0.54…+0.49), word LAAL −0.03, output
length and turns unchanged, **repetition in the synthesized targets 0/491 in both arms**. The
claim it was meant to test (greedy probe ⇒ repetition) is not visible in the synthesized data at
all; the Simul-tst repetition loops are a train/test horizon issue
([[2026-09-train-test-horizon-gap]]). Downstream effect after training: small and mixed, see the outcome note above.

## How the two combine ("both")

`--oracle-future-vote --probe-temperature 0.6 --probe-top-p 0.95 --probe-top-k 20` on top of the
full version-4 flag set. Five-case seeded A/B (the five audit cases where the oracle vetoed):
control 41.28 / oraclevote 43.73 / both 45.02 mean char-BLEU, LAAL 4.60 / 5.12 / 4.81 (the 09-12 notes file `data_synthesis/reports/consensus_method_versions_notes_2026-09-12.md` credits these to the seeded `ab5veto` run; [[2026-09-oracle-and-probe-pilots]] gives the same numbers to the retired unseeded `oracle-5veto`, see its note). n=5, chosen
*because* they diverge, so this is a mechanism check, not an effect size.

## Related
- [[consensus-timing]], [[ambiguity-future-set]], [[consensus-method-evolution]],
  [[2026-09-oracle-and-probe-pilots]], [[2026-09-v3json-oracle-probe-35k]],
  [[2026-09-ambiguity-fsetv2-40k]] (the `_1015` and `_1011` diagnostic cases),
  [[2026-07-refsel-bestof5]] (earlier lesson: per-utterance oracle selection did not transfer to
  the trained model).

## Updates
- 2026-10-31: **under the reference-anchored ratio vote (ST, code_v27) the true continuation does not vote**, although ST passes `--oracle-future-vote`: with `--anchor-reference` and `--anchor-ratio` > 0 the step returns early into `anchor_ratio_commit` (consensus_decoding_token_id_level_instruct.py:2284-2289), which splits off the oracle's scores (:2199) and runs the all() over the sampled futures only (:2211). The oracle is only the yardstick max(P_true, 0.02), computed on at most 200 characters of the true continuation; an empty true continuation gives `no_oracle` and nothing is written. READ when fewer than 4 sampled futures (natural + targeted) survive the diversity filter. Verified by the paper session (two checkers) against code_v27.
