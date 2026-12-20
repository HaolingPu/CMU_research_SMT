---
title: Min-p / Top-k Sampling
type: concept
tags: [synthesis, sampling, ablation]
sources:
  - ../codes/gigaspeech/future_sampling/scripts/minp/
  - ../codes/gigaspeech/future_sampling/scripts/topk/
created: 2026-06-01
updated: 2026-12-20
---

# Min-p / Top-k Sampling

> **Code note (2026-12-20):** `scripts/minp/` and `scripts/topk/` are no longer on `main`; recover them with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/future_sampling/scripts/minp/<file>` (README "Old code"). A 2026-06 diversity ablation of the 5-axis era; the current sampler is described in [[timing-pipeline]].

Diversity-control ablations for the base model's future candidate set in [[future-sampling]] and
[[consensus-timing]]. Min-p sweeps thresholds (1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.3); a parallel
top-k family exists. The candidate set feeds the consensus / min-p selection of the committed
token.

What matters for trained quality is *where* the diversity comes from, not raw sample count:
directed 5-axis sampling with 20 futures beats 200 undirected futures, and scaling 5-axis to 100
futures adds nothing — see [[2026-06-consensus-axis5-vs-futures200]].

Files: `../codes/gigaspeech/future_sampling/scripts/minp/` (sweep infra, `run_minp_common.sh`,
MetricX QE sbatches), `scripts/topk/`.

## Related
- [[future-sampling]], [[consensus-timing]], [[metricx]], [[2026-06-consensus-axis5-vs-futures200]].

## Sources
- code: `../codes/gigaspeech/future_sampling/scripts/minp/`, `scripts/topk/`
