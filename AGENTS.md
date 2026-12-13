# AGENTS.md: start here

This file is for an agent (or a person) opening this repo with no other context. It says what to read first, what you can and cannot see from here, and the rules every result in this project follows.

## What this project is

Simultaneous speech translation (SimulST), English to Chinese first. German and Japanese are in progress. A model, Qwen3-Omni, listens in fixed-size chunks (960 ms in the training data; evaluation runs several chunk sizes) and writes the translation while the speaker talks. The research question is how to build training targets that write early when the meaning is clear and wait when a word is ambiguous until the speech that settles it arrives.

The method is **consensus-ST**. At each chunk, an LLM samples several possible continuations ("futures") of the source so far. The target then writes only the part of the reference translation that a vote over those futures supports. It is compared against word-align, Hibiki, EAST and Simul-MuST-C targets that are built on the same rows.

## Read in this order

1. `README.md`: what is in this repo, and where everything else lives (lab repo, BABEL, Overleaf).
2. `data_synthesis/wiki/index.md`, section "Key findings". Its first bullet lists the current pages:
   - the data pipeline, `concepts/ambiguity-data-synthesis.md`;
   - the timing pipeline, `concepts/timing-pipeline.md`;
   - the v6 hard set, `experiments/2026-11-hard-set-v6-pipeline.md`;
   - the December ablations and baselines;
   - the noise floor, `experiments/2026-12-seed-and-decode-noise.md`;
   - every idea and its outcome, `concepts/idea-log.md`.
3. `data_synthesis/wiki/WIKI.md`: the wiki's conventions and terminology.
4. `data_synthesis/wiki/experiments/2026-11-test-sets-and-eval-rules.md`: which test sets count and how they are scored.
5. `data_synthesis/wiki/log.md`: what changed and when, newest at the bottom.

History: `concepts/idea-log.md` (dated table of ideas), `comparisons/consensus-method-evolution.md` (how the method changed), `experiments/2026-10-investigation-why-no-meaning-gain.md`, and the experiment pages, which are named by month.

## What you cannot see from this repo

- **Experiment folders.** The wiki's `sources:` lines point at `../../<name>_YYYYMMDD/...` and `../../archive/<name>/...`. Those folders live on Haoling's Mac next to this repo and on BABEL in `~/slurm_runs/<name>`. They are not in git, so the wiki page is the record. The current v6 build scripts are in one of them, `hard_set_v6_build_20261118/`.
- **The lab repo.** LeiLiLab/Open-LiveTranslate is private. It holds the training, inference and evaluation chain, plus the hard-set recipes in `data/recipes/hard_ambiguity_v6*`.
- **Data, checkpoints and raw scores.** These are on BABEL `/data/...` (compute nodes only). The wiki quotes the numbers; the newest are in the December experiment pages. The published results page is not in the repo.
- **Environments.** The conda / venv definitions are in the lab repo (`data/envs/`); this repo has no requirements file.
- **Removed code.** Code removed on 2026-12-12 is in the `archive/*-20261212` tags (README, "Old code"). A wiki link to a file that is not on `main` usually resolves with `git show archive/mac-feature-home-checkout-20261212:<path>`.
- **The run log** `RUN_BOARD.md` and the Claude session memory. Both are on the Mac only. The rules below repeat what they hold that matters for reading results.

## Rules every result follows

- **Same audio for every system.** Evaluation uses only the final audio: the TED intro is cut and 5 s of silence is padded at the end (2 s before 2026-11-27). A test set is never changed for one method.
- **Latency.** Report YAAL on the speech only: the source length is the wav minus the 5 s pad (`yaal_unpadded.py`), plus the end offset. Never quote the padded YAAL.
- **Compare at each latency.** Compare at each chunk size or at matched latency. Never average over chunk sizes. Report mean, SD and CV per system and chunk size.
- **Metrics.** The Gemma 4 judge (WMT26 GEMBA-ESA prompt, no reasoning, 0-100) leads every table, because WMT26 ranks this judge first on en-zh; never show XCOMET alone. On talks, one decode to the next moves ACL Gemma by an SD of 1.2. A gap counts as real only above 2.5 noise units (ACL about 4.3 Gemma, RealSI 2.9, Simul-tst 0.45; `experiments/2026-12-seed-and-decode-noise.md`). About .005 XCOMET is no difference.
- **Hard ambiguity sets.** Report only the cleaned 222 items, never the 288-item version. From 2026-12-10, new systems run clean 222 plus the GigaSpeech v3 hard set. Hard v2 is dropped.
- **Baselines.** The baseline translator is Qwen3.6 with thinking off. Every baseline step is identical for zh, de and ja. A row that one method cannot time is still used by the others.
- **Data rights.** MuST-C is not used for anything new, because there are no rights to it. The `mustc` eval is skipped. The Simul-tst COMMON eval (built on tst-COMMON) is kept.
- **Shared pipeline.** No method-specific fixes go into the lab repo's train, inference or eval chain.
- **Words.** "Timing" is the synthesis step that decides after which chunk each target token is written. "Decode" means model inference only (`WIKI.md`, "Terminology").

## Code in this repo

- `data_synthesis/codes/gigaspeech/future_sampling/consensus_decoding_token_id_level_instruct.py`: the consensus timing step, version v3 R8 ST (BABEL's checkout until 2026-12). The runner next to it uses a frozen copy (`README.md`, "Layout").
- **The code that built the v6 data is not this copy.** v6 detection and timing ran BABEL `~/slurm_runs/ambiguity_v3_20261010/code_v31`, launched by `fs_detect.sbatch` / `fs_decode.sbatch` in `hard_set_v6_build_20261118/final_stage/`; German and Japanese use `code_v31_de` / `code_v31_ja`. `code_v31` = the v5 timing code `code_v27` + the cross-sentence hold fix + the cross-sentence detection prompt (`concepts/timing-pipeline.md`). `docs/methods/consensus_ST.md` describes the v5 arm on `code_v27`.
- `scripts/train/train_v6f5sUsil_consensus-ST_s_2gpu.sh`: trains consensus-ST on the Usil rows, the best arm of the December composition ablation. Which arm the paper reports as its main system is still open. `scripts/train/README.md` lists the two lines each baseline changes.
- `scripts/infer/`: the streaming inference agent and the delay re-expansion after NFKC normalization.
- `data_synthesis/codes/metricx/`: vendored MetricX.
