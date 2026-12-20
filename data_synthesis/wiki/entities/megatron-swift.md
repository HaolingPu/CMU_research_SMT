---
title: Megatron-LM / SWIFT (training)
type: entity
tags: [tool, training, framework]
sources:
  - scripts/train/train_EAST_s.sh (archived: tag archive/consensus-v3-r8-st-20261212)
  - scripts/train/launch_container.sh (archived: tag archive/consensus-v3-r8-st-20261212)
created: 2026-06-01
updated: 2026-12-20
---

# Megatron-LM / SWIFT (training)

The training framework: SWIFT's Megatron CLI fine-tuning [[qwen3-omni]] with **LoRA** (rank 32,
alpha 32), MoE-aware configs. Standard hyperparameters across the ~23 variants: micro-batch 1 /
global-batch 4 on 4×L40S, LR 1e-4 (warmup 5%, min 1e-5), 1 epoch, save/eval every 200 steps,
audio chunks 15360 samples (960ms), max len 2048, full gradient checkpointing.

> **Current setup (note 2026-12-20):** since late November 2026 the trainings run on 2 GPUs of at least 80 GB (RTX_PRO_6000, H100 or H200) with expert parallel 2 and a 2 h limit (2-GPU smoke test 2026-11-24; 2 h limit and the 80 GB GPU filter from 2026-11-29), same global batch 4; since 2026-11-25 many also run on Modal (2 x H100). Only `scripts/train/train_v6f5sUsil_consensus-ST_s_2gpu.sh` is left on main (other `train_*.sh` are in `archive/*-20261212` tags). LoRA rank 32 / alpha 32, LR 1e-4, min LR 1e-5, save / eval every 200 steps and max length 2048 are unchanged. The 4×L40S figures in this page are the September 2026 setup. All current runs use the empty-turn-end loss weight (`empty_turn_end_w0.2` in every experiment name), see "Superseded: on the 12.5k corpus `w0.2` beats `w0.5`" below.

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
the shared-pipeline fairness rule (no method-specific fixes to the shared train / infer / eval chain) — but it changes every arm, so every existing checkpoint would need
retraining before the numbers are comparable again. That was a mentor decision. **Outcome (added 2026-12-20):** the empty-turn-end loss weight (`empty_turn_end_w<w>`, plugins in `scripts/train/plugins/`) was adopted; every experiment since September carries `empty_turn_end_w0.2` and all arms use it.

### Result: the loops drop by two orders of magnitude, but do not reach zero (2026-09-10)

Direct census of every checkpoint's hypotheses, counting lines that contain any **1-40 character**
unit repeated four or more times. The first pass used a 1-8 character window and missed four
cells, one of them badly: a talk repeating `系列的《印第安纳·琼斯》` (12 characters) **474 times**
was reported clean. Any census of this kind needs a window wider than the repeating unit, and
degenerate units are not always short.

**Simul-tst-COMMON, 27 talks:**

| checkpoint | seg960 | seg1920 | seg2880 | seg3840 | worst unit seen |
|---|---|---|---|---|---|
| consensus 12.5k, **stock** | **26/27** | 22/27 | 11/27 | 12/27 | `嘘！` x **8,526** |
| consensus 12.5k + `w0.5` | 2/27 | 2/27 | 3/27 | 3/27 | — |
| consensus 12.5k + `w0.2` | not recorded | 4/27 | 2/27 | 4/27 | `。谢谢` x 169 |
| 35k + `w0.5` | 3/27 | 3/27 | 1/27 | **4/27** | `，直到我们关心人权和基本尊严` x **176** |
| hibiki, **stock** | **24/27** | 13/27 | 18/27 | 8/27 | `嘘！` x 17 |
| hibiki + `w0.5` | 1/27 | 2/27 | 2/27 | 1/27 | — |
| EAST-even, stock -> fix | 4 -> 3 | 2 -> 2 | 1 -> 0 | 1 -> 1 | x4 |
| Simul-MuST-C + `w0.5` | 2/27 | 2/27 | 2/27 | 1/27 | — |

**ACL 6060, 5 talks:** every cell is 0/5 except `w0.2` seg1920 (1/5, the x474 case above) and
`smc-fix` seg960 (1/5).

**What this supports, stated at the strength the data allows.** The fix takes the worst arms from
**25-26 of 27 talks looping, worst unit repeated 8,526 times**, down to **1-4 of 27, worst unit
repeated ~176 times**. Two orders of magnitude, on every arm, including the reference-based ones.
It does **not** eliminate repetition: the 35k arm still has a x176 run at seg3840 and `w0.2` has a
x169 run, so "the loops are gone" overstates it. The stock arm's failures are also more varied than
first reported -- seg3840's worst is `mygod,oh,` x375, English left untranslated, not a Chinese
degeneration.

**The clean ablation.** Same 12,500 rows, same seed, only the loss scale differs, on the segment
where the collapse was worst:

| matched-12,500, Simul-tst seg960 | looping talks | chunk BLEU | worst unit |
|---|---|---|---|
| stock | 26/27 | 31.87 | `嘘！` x 8,526 |
| `empty_turn_end_w0.5` | **2/27** | **52.42** | x4 |

**+20.6 BLEU** from one variable. Supervising the empty turn's end token is what stops the
runaway loops.

### The end-token weight is the brake, and both ends fail (2026-09-10)

All three failure modes appear **on the same talk** (ACL 6060 dev talk 4, `2022.acl-long.117`),
which makes the mechanism legible:

| weight | hypothesis / reference length | failure |
|---|---|---|
| stock (no end-token loss) | 0.95-1.04 on ACL | cannot stay silent -> `嘘！` x 8,526 on non-speech audio |
| `w0.5` | **0.52** at seg960 | brake too tight -> emits 52 % of the talk |
| `w0.2` | **3.02** at seg1920 | brake too loose -> `系列的《印第安纳·琼斯》` x 474 |

The w0.2 blow-up is a knife-edge, not a property of that latency: talk 4 is fine in 11 of the 12
(weight x segment) cells, and breaks only at w0.2 + seg1920. The trigger is a genuine near-repeat
in the **source** -- *"the Indiana Jones franchise ... which Indiana Jones ..."*. The model
translates the first, meets the second, and the context now contains two copies of the phrase,
which makes a third more likely still. It broke 138 s into a 729 s talk and emitted the same unit
for the remaining 9 min 50 s. Whether a given chunk boundary lands inside that trap is what
decides if it fires, which is why only one segment size shows it.

Two consequences. A scalar weight alone cannot hold both ends: 0.5 under-generates, 0.2 cannot
brake a runaway. And ACL 6060 dev has only **5 talks**, so one blown talk moves a whole segment by
20 % -- segment-level ACL numbers need that caveat, while Simul-tst's 27 talks are far steadier.
A decode-time repetition circuit-breaker (force `<|im_end|>` after N repeats of a unit) would cover
the failure a weight cannot, but it lives in `scripts/infer/`, shared with the baselines, so it is
a mentor decision (working rule: shared-pipeline fairness, no method-specific fixes to the shared train / infer / eval chain).

### Superseded: on the 12.5k corpus `w0.2` beats `w0.5` everywhere (2026-09-11)

With the Simul-tst longform pass finally complete (it took five preemptions), `w0.2` wins longform
BLEU at **all four latencies** and is faster at three of them:

| Simul-tst longform BLEU | `w0.5` | `w0.2` | Δ |
|---|---|---|---|
| seg960 | 41.03 | **42.70** | +1.67 |
| seg1920 | 44.19 | **44.88** | +0.69 |
| seg2880 | 45.44 | **45.86** | +0.42 |
| seg3840 | 45.11 | **45.42** | +0.31 |

LongLAAL @seg960 is **1719 ms vs 3006 ms**. COMET splits 2–2 within 0.005. On [[acl-6060]] `w0.2`
also wins three of four — its only loss is the seg1920 cell where one talk loops ×474. This
**reverses** the earlier reading (taken from the lab's own sweep) that `w0.5` was the better
policy: on this corpus it is not. The weight is also **not transferable** — the same `w0.5`
produces a 76.4 % wait rate on the 12.5k ambiguity corpus and 55.5 % on `v3json-boundary`, so the
12.5k sweep does not settle the weight for the model we would actually submit.

### The fix kills one repetition mode and leaves another (2026-09-11)

Locating every loop onset from the per-character `delays` array separates two failures that the
`loops n/27` count had been conflating:

| | mode ① opening runaway | mode ② long-horizon runaway |
|---|---|---|
| onset | character **0**, step 1–5, **2.9–9.6 s** | 79–97 % of the reference, step 69–365 |
| worst repeat | ×1250 – **8526** | ×24 – 176 |
| after the fix | **gone — zero cases** | **still present** |

Mode ① is this bug and the fix removes it outright. Mode ② is a train/test horizon problem: every
training row is ≤30 decode steps over ≤28.8 s of audio, while evaluation runs 88–1481 steps over
3.6–23.7 minutes, and the KV-cache trim at `scripts/infer/infinisst_omni.py:362` fires at step 60,
which no training row ever reached. Full diagnosis, including the rejected cache-trim hypothesis
and why hibiki gained only +0.33 BLEU where consensus gained +11.4, in
[[2026-09-train-test-horizon-gap]].

Two reporting consequences. The **training data is not the cause** — 0 whole-row degenerate rows in
both the v2 and v4 corpora, and v4's boundary flags did shorten the longest target turn 175 → 117
chars without changing the loop rate. And **`maxrep` is not a severity metric**: the same
"one talk repeats hundreds of times" costs −26.8 BLEU on ACL's 5 talks and −0.95 BLEU on
Simul-tst's 27.

## Exit-time preemption after a finished export (2026-09)
A training job that has written `Successfully saved HF model weights` can still be preempted during process exit,
and Slurm's `--requeue` then retrains from scratch into a new version dir (swift reloads the pretrained model; there is
no resume). Recipe: hold the requeued job, validate the `-hf` dir against a finished sibling (same 28 files, safetensors
headers end at file size, 28,010 tensors = index, config/tokenizer md5 identical), clear `afterok` on the launcher
*before* cancelling (kill-on-invalid-dep), cancel. Applied in [[2026-09-wordalign-turnend-retrain]],
[[2026-09-hibiki-qwen36-translator-control]] and [[2026-09-wordalign-matched-utterances]]; details in [[babel-cluster]].

## Related
- [[qwen3-omni]], [[infinisst-omni]], [[dataset-conversion-pipeline]], [[la-n-vs-wait-k]], [[2026-09-train-test-horizon-gap]], [[babel-cluster]] (September 2026: 4×L40S `general` sbatch, mind the 2-day MaxTime; from 2026-11-24 see the "Current setup" note above).

## Sources
- code: `scripts/train/train_*.sh`, `launch_container.sh`
