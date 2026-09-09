---
title: Megatron-LM / SWIFT (training)
type: entity
tags: [tool, training, framework]
sources:
  - scripts/train/train_EAST_s.sh
  - scripts/train/launch_container.sh
created: 2026-06-01
updated: 2026-09-09
---

# Megatron-LM / SWIFT (training)

The training framework: SWIFT's Megatron CLI fine-tuning [[qwen3-omni]] with **LoRA** (rank 32,
alpha 32), MoE-aware configs. Standard hyperparameters across the ~23 variants: micro-batch 1 /
global-batch 4 on 4×L40S, LR 1e-4 (warmup 5%, min 1e-5), 1 epoch, save/eval every 200 steps,
audio chunks 15360 samples (960ms), max len 2048, full gradient checkpointing.

Runs in a Docker/modelscope image (`scripts/train/launch_container.sh`). Scripts:
`scripts/train/train_*.sh` (EAST, refined-EAST, Simul-MuST-C, LA, PA, consensus, hibiki, …).
Checkpoints export to `ckpts/infinisst-omni/<exp>/v<N>-…-hf/` (see [[infinisst-omni]]).

Note: zh runs use the **bundled** Megatron (no `MEGATRON_LM_PATH`); weak LA eval is data/policy,
not infra (train loss ~1.03 is non-predictive across runs).

## Known bug: empty assistant turns get **no loss at all** (ms-swift ≤ 3.9.1 and current `main`)

Reported by Siqi Ouyang in `#simulsst-will-siqi-jiaxuan` on 2026-09-07 15:47 EDT:

> cc貌似发现了ms swift的一个bug，如果text delta是空，那么这个turn的im_end是没有loss的。如果真是这个情况，
> 那也就能解释为啥之前m=1的效果这么烂了，因为学不会要等
> […] m>=1受影响小是因为text delta是空的情况比m=1的时候少很多

Verified against `swift/llm/template/base.py` at tag `v3.9.1` — the exact version baked into the
container our `train_*.sh` scripts run (`…-swift3.9.1`).

**Mechanism.** Three steps compose into the hole:

1. `_swift_encode` gives every non-final turn's `chat_sep` (`<|im_end|>\n`) `ContextType.OTHER`,
   so it is masked to `-100`. Only `{{RESPONSE}}` spans are labeled. This much was reported
   upstream as [ms-swift#4732](https://github.com/modelscope/ms-swift/issues/4732).
2. ms-swift's remedy is `_add_dynamic_eos`, which walks the labels and re-labels an `<|im_end|>`
   that sits **at the start of a masked gap**.
3. Its gap-start test is `if labels[i - 1] >= 0 and labels[i] == -100: start = i` — it requires a
   **labeled token immediately before** the `<|im_end|>`.

An empty assistant turn contributes **zero tokens** (`'{{RESPONSE}}'` is appended verbatim in
`_concat_context_list`, and `""` tokenizes to nothing). Its `<|im_end|>` therefore never sits at a
gap start — it is buried mid-run inside an already-masked stretch — and is never restored.

Net effect: **an empty turn contributes zero supervised tokens.** It is not that the model learns
the wrong thing; the WAIT action is entirely invisible to the loss. The model is never taught to
open an assistant turn and immediately close it.

**Upstream is not fixed.** Diffing `v3.9.1` against current `main` (`swift/template/base.py` after
the v4 refactor, commit `67ae6076`): `_add_dynamic_eos` is unchanged except for an
end-of-sequence guard (`i == len(labels)`). The `labels[i - 1] >= 0` gap-start condition — the
actual hole — is identical. The `add_eos` option added in #6613 controls the *final* suffix only
and does not touch intermediate turns.

**Why the multiplier matters.** `convert2swift_*.py` draws `multiplier = rng.integers(1, 13)`
(uniform 1–12) and merges `m` consecutive trajectory steps into one turn, so a turn is empty only
when all `m` steps are empty. Small `m` → many empty turns → most of the wait supervision is lost.
That is exactly Siqi's m=1 observation.

**Measured exposure** (job 10372629, read-only census of the Swift manifests):

| manifest | rows | turns | empty turns | empty % | rows w/ ≥1 empty | longest empty run |
|---|---:|---:|---:|---:|---:|---:|
| `consensus-…-fsetv2-…-n12500-seed42` (ours) | 12,500 | 84,896 | 19,545 | **23.0%** | 29.5% | 23 |
| `EAST-even12500` | 12,500 | 71,920 | 24,431 | 34.0% | 66.4% | 29 |
| `consensus-east-even-qwen36-teacher-…` | 12,500 | 53,325 | 19,846 | 37.2% | 62.6% | 29 |
| `Simul-MuST-C-fixed_v2_origin` | 12,500 | 68,942 | 15,746 | 22.8% | 25.0% | 23 |
| `hibiki` | 12,872 | 89,336 | 17,267 | 19.3% | 26.1% | 14 |
| `hibiki_maxm1` (m=1 only) | 12,872 | 330,424 | 154,276 | **46.7%** | 100.0% | 17 |

Empty-rate by multiplier for our set: m=1 53%, m=2 27%, m=3 13%, m=4 8%, … m=12 1%.

`hibiki_maxm1` is the clean confirmation of Siqi's diagnosis: pinning m=1 puts **46.7% of all
turns — in 100% of rows — outside the loss**, which is why that arm was so bad.

**What this does and does not explain.** It is a real, quantified defect: ~23% of our training
turns carried no gradient, and long non-speech stretches (up to 23 consecutive empty turns)
were trained with no signal whatsoever. That is a plausible driver of the
[[2026-09-ambiguity-12500-tst-failure-audit]] repetition loops — the model was never taught to
emit nothing on the TED intro jingle and applause. But it does **not** by itself explain why only
consensus checkpoints loop: `EAST-even12500` (34.0% empty) and the Simul-MuST-C sets have equal or
worse exposure and are loop-free. The bug hits every arm through the same converter and the same
container.

### The lab's response: there is no fix — waiting is imposed as policy

Located 2026-09-09 in **`LeiLiLab/Open-LiveTranslate`, branch `exp/m1-wait-gate`**
(5 commits 2026-09-06→07, tip `f378b53`, **not merged into `main`**, archived as tag
`archive/exp-m1-wait-gate`). Siqi did **not** patch ms-swift — `patches/` in that repo holds
fixes for MOSS-TTS, s2s-latency, SEGALE and SimulEval, and nothing for the swift template.
Independent confirmation of the diagnosis, from `finetune/README.md` on that branch:

> One measured fact decides what "waiting" is here: ms-swift gives an intermediate empty
> assistant turn **no loss** — its `<|im_end|>` is not labelled, and only the non-empty turns
> plus the final turn's end token are trained. So waiting is never supervised in any of these
> checkpoints; the gate is an external policy at training time and at test time, and the corpus
> only changes WHICH turn carries which text.

What the branch actually adds:
- `data/scripts/s2t/wait_gate_manifest.py` — re-times a Swift chat manifest so only every N-th
  turn may speak; a gate-closed turn **still emits the empty string**, and the next open turn
  emits everything held back. Turn count, audio, user turns and the concatenation of assistant
  turns are unchanged. It does not touch the loss hole.
- A matching inference-time `WAIT_GATE` in `eval/scripts/agents/cascade_s2st.py` and
  `eval/scripts/serving/thinker_client.py`, so training and inference release on the same calls.

Measured on ACL 60/60 `dev`, 5 talks, thinker-only (`TTS_STUB=1`), en→zh, 2×L40S:

| cond | thinker | chunk | gate | BLEU | XCOMET-XL | LongYAAL CU |
|---|---|---|---|---:|---:|---:|
| A2 | phrase 10278289 | 0.96 s | 1 | 34.87 | 0.7135 | 1,041 ms |
| C | phrase 10278289 | 0.96 s | **2** | 40.68 | 0.7655 | 1,851 ms |
| B2 | phrase 10278289 | **1.92 s** | 1 | 42.20 | 0.7815 | 1,904 ms |
| D | **wait2 10341206** | 0.96 s | **2** | 41.80 | 0.7749 | 1,941 ms |
| **D_ungated** | **wait2 10341206** | 0.96 s | 1 | **35.70** | 0.7242 | 1,185 ms |
| D_192 | wait2 10341206 | **1.92 s** | 1 | 41.91 | 0.7797 | 1,947 ms |

**`D_ungated` is the control that matters.** Trained on the wait-gated corpus but run without the
gate, the checkpoint behaves like A2 (+0.83 BLEU, 18.5% empty steps) — "which is what the
unsupervised empty turn predicts: the corpus moved which step carries which text and could not
teach a waiting policy." And **no latency is won**: C and D consume source every 0.96 s but
commit every 1.92 s, so their latency sits at the 1.92 s level.

The 2026-09-07 follow-up (`f378b53`) closes the other escape route: fresh LoRA SFT on **all-m=1**
rows (12.5k and 125k) leaves empty calls at **14–15% against 55% in the data** and mean delta near
5 chars against 9.3 — more m=1 data moves the quality/latency trade-off, not the release policy.

**Bottom line:** under ms-swift as it ships, a model cannot learn when to wait. Either patch the
template, or impose the wait as an external gate at both train and test time — and the second
buys quality by spending latency, not by teaching the policy.

**Fixing it is a training-framework change, not a decode-time patch**, so it does not conflict with
[[shared-pipeline-fairness]] — but it changes every arm, so every existing checkpoint would need
retraining before the numbers are comparable again. That is a mentor decision.

## Related
- [[qwen3-omni]], [[infinisst-omni]], [[dataset-conversion-pipeline]], [[la-n-vs-wait-k]], [[babel-cluster]] (runs as 4×L40S `general` sbatch — mind the 2-day MaxTime).

## Sources
- code: `scripts/train/train_*.sh`, `launch_container.sh`
