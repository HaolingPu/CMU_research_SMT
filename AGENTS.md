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

- **Experiment folders.** The wiki's `sources:` lines point at `../../<name>_YYYYMMDD/...` and `../../archive/<name>/...`, i.e. folders in this checkout's root on Haoling's Mac that `.gitignore` keeps out of git, so the wiki page is the record. Their BABEL twins are `~/slurm_runs/<name>`. A twin can differ from the Mac copy, and trainings since 2026-11-25 often ran on Modal (`modal_train.py`, 2 x H100), so their training logs are on neither; the folder's README says where each step ran. The current v6 build scripts are in `hard_set_v6_build_20261118/`.
- **The lab repo.** LeiLiLab/Open-LiveTranslate is private. It holds the training, inference and evaluation chain, plus the hard-set recipes in `data/recipes/hard_ambiguity_v6*`.
- **Data, checkpoints and raw scores.** These are on BABEL `/data/...`, readable from compute nodes only (next section). The wiki quotes the numbers; the newest are in the December experiment pages. The published results page is not in the repo.
- **Environments.** The conda / venv definitions are in the lab repo (`data/envs/`); this repo has no requirements file.
- **Removed code.** Code removed on 2026-12-12 is in the `archive/*-20261212` tags (README, "Old code"). A wiki link to a file that is not on `main` usually resolves with `git show archive/mac-feature-home-checkout-20261212:<path>`.
- **The run log** `RUN_BOARD.md` and the Claude session memory. Both are on the Mac only. The run log is appended at the bottom, so its last lines are the current state; the header and its "Active runs" table are old. The rules below repeat what they hold that matters for reading results.

## Where things are: Mac, BABEL login node, BABEL compute node

There are three places, and each sees different files. Run `hostname` when unsure: the login node prints `login2`, a compute node prints `babel-<rack>-<n>`, and the Mac has home `/Users/haolingpu`.

| place | how to get there | what is there | what to do there |
|---|---|---|---|
| Mac | the local shell | this repo; in its root, untracked: the dated experiment folders (`<name>_YYYYMMDD/`), `archive/`, `RUN_BOARD.md` | read, edit, commit; push only to the `personal` remote |
| BABEL login node | `ssh babel` (an `~/.ssh/config` alias for `login2.babel.cs.cmu.edu`, with ControlMaster) | home `/home/haolingp`: `~/slurm_runs/<name>_YYYYMMDD/` (the BABEL twin of each dated folder: sbatch scripts, `logs/`, `run_manifest.txt`), the checkout `~/CMU_research_SMT`, `squeue` / `sacct` | read files under home, read job logs, submit jobs. `/data` is **not** mounted here. No heavy work, no loops |
| BABEL compute node | a Slurm job started from the login node: `sbatch`, or a short `srun -p lilab` | `/data/user_data/haolingp/...` and `/data/group_data/li_lab/haolingp/...`: data, checkpoints, eval outputs, per-row timing files | read data, run jobs |

BABEL rules:
- Use only `ssh babel` (login2; `ssh babel3` if login2 is busy). Never `login.babel.cs.cmu.edu`, which round-robins over the login nodes.
- Gather everything in one ssh call (`ssh babel 'bash -s' <<'EOF' ... EOF`). Automated polling is at most one call per about 30 minutes, with no loops or waiters on the login node: agents took the login nodes down on 2026-10-19.
- Never ssh from the login node into a compute node. To read `/data`, run a short CPU job from the login node, inside the same ssh call: `srun -p lilab --qos=lilab_qos -c 1 --mem=1G -t 00:05:00 --immediate=180 -x babel-w9-28 bash -s <<'IN' ... IN`.
- New sbatch scripts set `--mail-type=NONE`.
- Read only unless Haoling asks for more. Never cancel or change a job you did not start, never touch Japanese jobs, and never touch another user's jobs or files (part of the German timing runs under a collaborator's account).

Where the data and the cases are (compute nodes only; checked 2026-12-13):
- **Training rows** (zh v6): `/data/group_data/li_lab/haolingp/data_synthesis/gigaspeech/v6/train_s_zh-v6f5sUsil-<method>.jsonl`, with `<same name>.jsonl.rows.tsv` next to each. One file per target method (`consensus-ST`, `hibiki`, `hibikilag0`, `eastpunct`, ...).
- **The v6 hard-set release**: `/data/group_data/li_lab/haolingp/data_synthesis/hard_ambiguity_v6/<part>/` (`zh`, `zh_f5`, ..., `de_f5sS`, `de_f5sH`).
- **One case, i.e. one row's timing**: `/data/user_data/haolingp/v6_share/final_out/haolingp/<wave>/timing/SX/per_utt/<utt_id>.json`. It holds the source and target trajectories, the write/read actions, the prediction, the reference and metrics. **Why** a row came out the way it did is in `.../timing/SX/verbose/verbose_<utt_id>.log` (the futures and the vote at each chunk). Read the verbose log, not only the output. Each wave folder has a `FINAL_REPORT.txt`, and its `list.tsv` / `decode.tsv` list the rows. Ids start with `SYN` in every wave, real speech included; the wave says which speech it is. The verbose log's markers (`[Step 1-1]` futures, `[Step 4-5]` vote, `[Step 6-7]` what is written) are explained in the same page. What each wave (`w1`, `w3b`, `w6tfb`, ...) holds: `data_synthesis/wiki/concepts/timing-pipeline.md`, "Wave names". The other account's share is under `final_out/second/` (read only).
- **Checkpoints**: `/data/user_data/haolingp/ckpts/infinisst-omni/<EXP>/`, where EXP is `gigaspeech-zh-<arm>-<method>-m1-s-bsz4-empty_turn_end_w0.2` (e.g. `gigaspeech-zh-v6f5sUsil-consensus-ST-m1-s-bsz4-empty_turn_end_w0.2`). The newest export is `ls -td <EXP>/v*-hf | head -1`.
- **Eval outputs**: `<export>/evaluation/<test set>/en-zh/seg<chunk ms>/`. `instances.log` holds the streamed output and its delays per talk or item. `scores.tsv` there has only SimulEval BLEU / LAAL / AL; a talk's XCOMET and LongYAAL (CU) are in `segmentation_output/scores.tsv` under the same folder. The report folders copy them (`<dated folder>/report_<arm>/talks/`), next to the Gemma file `gemma_<arm>.tsv` and the table `<arm>_report.md`. The folder names keep history (`acl_6060_pad2s`, `simul_tst_common_final`, `realsi_en2zh_pad2s`, `gsv3_mn_pad5s_20261202`, `gsv3_far_pad5s_20261204`, ...). The hard-set folder holds more items than the clean 222. Its raw `scores.tsv` is never reported: scoring keeps the 222 with the fixed references (`score_clean.py` from `faa_eval_clean_20261013/`; a Mac copy is in `hard_test_v2_20261122/ref_faa_zh_pad2s/`). Gemma judge scores are not in these folders; each wiki page names the results file it quotes.
- **Test-set inputs**: `/data/user_data/haolingp/data_synthesis/hard_ambiguity_dataset/test/` (`clean_222`, `control_100`, `gsv3_mn_20261202`, `gsv3_far_20261204`; `README.txt`).

## Rules every result follows

- **Same audio for every system.** Evaluation uses only the final audio. TED talks have the intro music cut. Talks (ACL, RealSI, Simul-tst) end with 2 s of silence. Sentence sets (hard, control, GigaSpeech v3) end with 5 s since 2026-11-27 (2 s before), and 2 s and 5 s numbers are never mixed. A test set is never changed for one method.
- **Latency.** On sentence sets, report YAAL on the speech only: the source length is the wav minus the 5 s pad (`yaal_unpadded.py`). Next to it, report the end offset, the share of characters written after the speech, and the "no YAAL" count. Never quote the padded YAAL. Talks keep LongYAAL (computation-unaware) on the 2 s audio.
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
- `tools/`: `modal_train.py` (training on Modal, 2 x H100), and `b2_input_v5.py` / `tts_items_v5.py` (hard-set build steps). The dated folders reach them through links at their old paths.
- `data_synthesis/codes/metricx/`: vendored MetricX.
