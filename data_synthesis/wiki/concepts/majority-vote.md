---
title: Majority Vote
type: concept
tags: [synthesis, ensemble]
sources:
  - ../codes/gigaspeech/future_sampling/llm_future_sampling_majority_vote.py
created: 2026-06-01
updated: 2026-12-20
---

# Majority Vote

> **Status (note 2026-12-20):** an early (2026-06) variant; no trained result of the majority-vote script is recorded in the wiki and no later page uses it. The code is no longer on `main`; recover it with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/future_sampling/<path>` (README "Old code").

Simple ensemble selection inside [[future-sampling]]: sample multiple LLM outputs per chunk and
commit the most common translation. A baseline alternative to [[consensus-timing]]'s
distribution-level agreement and to the [[thinking-policy]] judge.

Separate from that script, the **soft-vote** token gate of the consensus decoder (relaxing the hard
token-intersection to a majority, `--min-voters-ratio 0.75`) was tried and **lost** to the hard 5-axis
consensus at trained eval (BLEU −1.4 to −4.0) — see [[2026-06-consensus-axis5-vs-futures200]]. Looser
commitment does not help.

Files: `../codes/gigaspeech/future_sampling/llm_future_sampling_majority_vote.py` and a `_v2`.

## Related
- [[future-sampling]], [[consensus-timing]], [[2026-06-consensus-axis5-vs-futures200]].

## Sources
- code: `../codes/gigaspeech/future_sampling/llm_future_sampling_majority_vote*.py`
