---
title: LA-N vs Wait-k
type: comparison
tags: [synthesis, policy, baseline]
sources:
  - ../codes/gigaspeech/rule-based-SMT/
  - scripts/train/convert2swift_LA.py
created: 2026-06-01
updated: 2026-12-20
---

# LA-N vs Wait-k

> **Status (note 2026-12-20):** an early (2026-06) exploration, not used since: no later page evaluates LA, wait-k or PA, and the page holds no wait-k result or LA-vs-wait-k comparison (only the LA-40k / PA-40k rows on [[scoreboard]]). The reference-based baselines of the current work are word-align, Hibiki, EAST and Simul-MuST-C ([[2026-12-baselines-on-v6]]).
> **Code note:** `rule-based-SMT/` and `convert2swift_{LA,PA}.py` are no longer on `main`; recover them with `git show archive/main-20261212:<path>` or `archive/mac-feature-home-checkout-20261212:<path>` (README "Old code").
> **Ranking rule superseded (2026-12-08):** the Gemma 4 judge (WMT26 GEMBA-ESA, no reasoning) leads every table, XCOMET second; compare at each latency, never averaged over chunk sizes; report mean / SD / CV. See [[2026-11-test-sets-and-eval-rules]].

Rule-based simultaneous-MT policies under `../codes/gigaspeech/rule-based-SMT/` — **local-agreement
(LA-N)**, **wait-k**, and **prefix-alignment (PA)**. They are **offline synthesis policies** (with
quality eval), not merely baselines, and each has a trained counterpart (`LA_s`, `PA_s`) via
[[dataset-conversion-pipeline]] → [[megatron-swift]] → [[infinisst-omni]].

LA conversion uses random chunk-size multipliers (1–12×) to simulate latency regimes. On the
latency axis, LA degenerates to burst mode at seg960 (skipped in [[latency-quality-tradeoff]]
plots).

## Gotchas
- LA-N's weak eval is a **data/policy** issue, not infra: zh runs use bundled Megatron, train
  loss (~1.03) is non-predictive ([[megatron-swift]]).
- Synthesis-time BLEU does not predict trained-model eval BLEU — rank by COMET ([[comet-vs-bleu-ranking]]).

## Related
- [[east]], [[consensus-timing]], [[latency-quality-tradeoff]].

## Sources
- code: `../codes/gigaspeech/rule-based-SMT/`, `scripts/train/convert2swift_{LA,PA}.py`
