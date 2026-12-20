---
title: InfiniSST-Omni (agent + checkpoints)
type: entity
tags: [model, agent, checkpoints]
sources:
  - scripts/infer/infinisst_omni.py
  - scripts/infer/ckpts.txt
created: 2026-06-01
updated: 2026-12-20
---

# InfiniSST-Omni (agent + checkpoints)

Two linked things under one name:

1. **The agent** `scripts/infer/infinisst_omni.py` — the [[simuleval]] `SpeechToTextAgent`
   wrapping [[vllm]] for [[streaming-inference]] (prompt types in [[east-prompt-handling]]).
2. **The checkpoint family** trained by [[megatron-swift]] from [[qwen3-omni]], stored at
   `ckpts/infinisst-omni/<exp>/v<N>-<date>-hf/` and listed in `scripts/infer/ckpts*.txt`.

Notable trained variants (en→zh): `s_origin` (= word-align baseline, sees the reference),
`hibiki`, EAST / refined-EAST / EAST-latency2mult, Simul-MuST-C, LA, PA, and consensus-top5
families. Latest zh as of 2026-06-01: `gigaspeech-zh-consensus-top5-axis5-fut100_n100-s-bsz4`.
*(Note 2026-12-20: that is the June state. Current zh checkpoints are the v4 / v5 / v6 families named
`gigaspeech-zh-<arm>-<method>-m1-s-bsz4-empty_turn_end_w0.2`, e.g. `gigaspeech-zh-v6f5sUsil-consensus-ST-m1-s-bsz4-empty_turn_end_w0.2`
(Usil arm); results in [[2026-12-v6-results-notes]] and [[2026-12-baselines-on-v6]]. The v3 / v3c checkpoints were deleted on
2026-10-29: [[2026-10-v3-retired]].)*
New-asr regression runs (2026-06): `gigaspeech-zh-consensus-FULL40k-win3[-nopfix]-s-bsz4` and
`…-top5-axis5-qwenasr[-fixed]-s-bsz4` — all below the old-asr `top5-axis5` baseline, see
[[2026-06-qwenasr-asr-regression-periodfix]].

About 22 trained experiments lived under `ckpts/infinisst-omni/<exp>/v<N>-<date>-hf/` as of 2026-09 (the count has changed
since: 23 v3 / v3c checkpoints and 12 older ones were deleted 2026-10-29, and many v4-v6 models were added); each holds the
HF weights plus an `evaluation/acl_6060/` tree of `scores.tsv`. Measured performance for all of
them is tabulated in the **[[scoreboard]]**.

## Checkpoint families added 2026-09-14 → 23
- `gigaspeech-zh-s_origin-bsz4-empty_turn_end_w{0.5,0.2}` — word-align, turn-end fix ([[2026-09-wordalign-turnend-retrain]])
- `gigaspeech-zh-hibiki-qwen36-n12500-seed42-s-bsz4-empty_turn_end_w0.2` — Hibiki with a Qwen3.6 translator
  ([[2026-09-hibiki-qwen36-translator-control]])
- `gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2` — word-align on the consensus utterances
  ([[2026-09-wordalign-matched-utterances]])
All under `/data/user_data/haolingp/ckpts/infinisst-omni/`, scored uniformly in [[2026-09-bleu-xcomet-gap-analysis]].

## Related
- [[scoreboard]], [[streaming-inference]], [[checkpoint-evaluation]], [[megatron-swift]],
  [[qwen3-omni]], [[la-n-vs-wait-k]], [[2026-06-qwenasr-asr-regression-periodfix]].

## Sources
- code: `scripts/infer/infinisst_omni.py`; checkpoints `ckpts/infinisst-omni/`; list `scripts/infer/ckpts*.txt`
