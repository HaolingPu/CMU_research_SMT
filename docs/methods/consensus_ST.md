# Consensus ST — the decoding method

This note describes the v5 arm on `code_v27`. The v6 data ran `code_v31` (cross-sentence fixes added); see `data_synthesis/wiki/concepts/timing-pipeline.md`.

Input: an English utterance cut into 960 ms source chunks, and a fixed Chinese reference translation.
Output: a target trajectory — one Chinese string per chunk whose concatenation is exactly the reference.
Consensus decides only WHEN each reference token is written; the text never changes.
All futures come from Qwen3.8 (`--future-roles list`, `--list-natural qwen`); the Gemma-4 server that decode.sbatch
starts is not used by this arm. Code: BABEL `/home/haolingp/slurm_runs/ambiguity_v3_20261010/code_v27`, `decode.sbatch` arm `ST`.

## Step 1. Offline ambiguity detection (once per utterance, before decoding)

Qwen3.8-27B-FP8 with thinking (3,000 tokens) reads the whole English utterance (3 samples, merged) and lists up to
2 ambiguous words. For each word:
- the word and the chunk where it is heard;
- its possible readings (e.g. bank: financial institution / river bank);
- **settled_chunk**: the chunk after which the reading is fixed (the chunk of the cue).

Detection does not say which reading is right; the reference decides that.

## Step 2. Chunk-by-chunk decoding with the ratio vote

At chunk t (English heard so far = prefix), for the next reference token y:

1. **Futures** — plausible continuations of the English after the prefix:
   - natural: 6 samples from Qwen3.8 (no thinking);
   - targeted: for every listed word not yet closed, 2 futures per still-possible reading, generated with a note
     "In this text, X means …" (Qwen3.8, no thinking);
   - one future per opening is kept; fewer than 2 left → read the next chunk.
2. **Scoring** — Qwen3.6-35B-A3B-FP8 gives P(y | prefix + future, Chinese written so far) for each future, and
   P_true = P(y | prefix + the true continuation).
3. **Vote** — write y iff for every future P(y | future) ≥ ρ · max(P_true, 0.02),
   ρ = 0.05 for natural futures and 0.2 for targeted futures; exact token match, one token ahead.
4. Repeat for the next token; at the first blocked token, read the next chunk.
5. **Flushes** — at a sentence end the rest of that sentence is written; at the last chunk, everything left.

## Step 3. Closing an ambiguous word (what makes it ST)

While the word is open, the targeted futures of the other readings keep its translation blocked.
At its settled_chunk the word is **closed**: its targeted futures stop and only the natural futures vote, so the word is
usually written right away. Readings already ruled out are skipped earlier.

ST vs R8:

| | R8 | ST |
|---|---|---|
| when a word is closed | a per-chunk thinking check (Qwen3.8) decides | at the detection settled_chunk |
| ratio for targeted futures | 0.05 | 0.2 |

Same quality as R8 at lower latency (ACL 2.0 s vs 2.9 s on the v3 data).

## Settings

| | |
|---|---|
| Chunk | 960 ms |
| Detection | Qwen3.8 thinking 3,000 tokens, 3 samples, ≤ 2 words, readings + settled_chunk |
| Natural futures | 6, Qwen3.8 no thinking |
| Targeted futures | 2 per open reading, probe note, Qwen3.8 no thinking |
| Scorer | Qwen3.6-35B-A3B-FP8 |
| Vote | anchored to P_true; ρ 0.05 natural / 0.2 targeted; floor 0.02; exact match; 1 token ahead |
| Flushes | sentence end, last chunk |

Why the reference must be clean: the vote is anchored to the reference, so content the English does not support
(an added word, reordered content) gets low probability under every future and blocks everything after it.
