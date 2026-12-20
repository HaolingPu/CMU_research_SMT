---
title: SALAMI
type: concept
tags: [synthesis, segmentation]
sources:
  - ../codes/gigaspeech/salami/llm_output_salami.py
  - ../codes/gigaspeech/salami/pipeline.sh
created: 2026-06-01
updated: 2026-12-20
---

# SALAMI

> **Current use (note 2026-12-20):** SALAMI output is still a baseline, called Simul-MuST-C, but not as described below (the 2026-06 GigaSpeech pipeline). In the December work Qwen3.6-35B-A3B-FP8 writes it with the paper prompts, one refill round and the `fix_llm_raw` punctuation fix, on the same v6 rows as the other methods; training arm `simulmustcpunct` (`scripts/train/README.md`). The punctuation rerun noted under Updates was done there: [[2026-12-baselines-on-v6]].
> **Code note:** `salami/` is no longer on `main`; recover it with `git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/<path>` (README "Old code").

Synthesis method that emits a **segmented-pairs** format — a list of `[source, target]` pairs —
instead of [[east]]'s per-latency arrays. Produced by `../codes/gigaspeech/salami/llm_output_salami.py`
(8-GPU array), then run through the shared [[synthesis-pipeline]] with SALAMI-specific stages:

- `fix_llm_raw.py --sync_zh_punct` — restore punctuation, sync Chinese punctuation across boundaries.
- `map_salami_to_offline_gigaspeech.py` — convert segmented pairs to the offline trajectory layout.
- `find_bad_json_gigaspeech.py --allow-one-word` — relaxed [[mfa]] alignment check.

Output: `../outputs/gigaspeech/train_xl_salami/`.

## Related
- [[east]], [[synthesis-pipeline]], [[gigaspeech]].

## Sources
- code: `../codes/gigaspeech/salami/`

## Updates
- 2026-10-16: the paper's target is the joined `output`; our trajectories concatenate the segment translations, which drops most punctuation (61 % of v3c targets end in 。？！). Rerun with the `fix_llm_raw` punctuation sync, no row dropped. See [[2026-10-east-simulmustc-v3c-diagnosis]].
