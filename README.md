# CMU_research_SMT

Simultaneous speech translation, English to Chinese (German and Japanese in progress). The training targets come from **future consensus**: at each 960 ms chunk, a model samples several possible continuations of the source, and the target writes only the text that a vote over those continuations supports.

This repo holds the consensus decoder, the training script, a few files live jobs load, and the project wiki. The rest of the pipeline is elsewhere (see "Where the rest lives").

## Layout

| path | what |
|---|---|
| `data_synthesis/codes/gigaspeech/future_sampling/` | The consensus decoder (`consensus_decoding_token_id_level_instruct.py`, v3 R8 ST) and its helpers (`ambiguity_list.py`, `ambiguity_sampler_prompt.py`, `sentence_boundary_helpers.py`). Also the BABEL runner `run_ambiguity_q38_gemma_q36_{preempt.sbatch,worker.sh}` and the two model servers it starts (`scripts/qwen36/`, `scripts/qwen38/`); the runner's `REPO` points at the frozen code snapshot `~/slurm_runs/consensus_think_20261006/code`, not at this checkout. Tests in `tests/` (run them from `future_sampling/`) |
| `data_synthesis/codes/gigaspeech/fix_llm_raw.py` | Moves or inserts Chinese segment-end punctuation to match the English; imported by the EAST trajectory builders |
| `data_synthesis/codes/metricx/` | Vendored google-research MetricX (versions 23 and 24); the score jobs run it from here |
| `data_synthesis/simul_tst_common/` | How the Simul-tst COMMON test set was built (scripts, NAIST edits in `repo/`, references) |
| `data_synthesis/wiki/` | The project wiki: concepts, experiments, comparisons (rules in `wiki/WIKI.md`) |
| `data_synthesis/reports/` | September reports (consensus versions, training audits, BLEU/XCOMET and transfer diagnoses) |
| `scripts/train/` | The 2-GPU training script and its plugins and CA bundle; see `scripts/train/README.md` |
| `scripts/infer/` | `infinisst_omni.py` (the SimulEval agent for streaming inference) and `normalize_instances.py` (re-expands per-character delays after NFKC normalization) |
| `tools/` | Helpers the Mac's dated folders call: `modal_train.py` (training on Modal, 2 x H100; it runs the body of a BABEL training script), and `b2_input_v5.py` / `tts_items_v5.py` (the B2 review input and the TTS items of the v5 and v6 hard-set builds). Their old paths, `modal_train_20261125/modal_train.py` and `hard_set_v5_full_20261108/{b2_input_v5,tts_items_v5}.py`, are links to these files on the Mac |
| `datasets/` | ACL 60/60 dev source (with the Japanese reference) and Simul-tst COMMON text (with the patched Chinese reference) |
| `external/` | The local SEGALE patch and pinned versions of external tools |
| `docs/` | Method note, prompts, and an archived TODO list |

## Paths live jobs load (do not move)

BABEL jobs read these from the checkout `/home/haolingp/CMU_research_SMT` by absolute path:

- `scripts/train/plugins/`
- `scripts/train/cacert.pem`
- `scripts/infer/infinisst_omni.py`
- `scripts/infer/normalize_instances.py`
- `data_synthesis/codes/metricx/`
- `data_synthesis/codes/gigaspeech/fix_llm_raw.py`

## Where the rest lives

| what | where |
|---|---|
| Hard-set build (v6), timing, eval recipes, baseline target builders | LeiLiLab/Open-LiveTranslate |
| Experiment folders (`<name>_YYYYMMDD/`) | on the Mac next to this repo, and on BABEL in `~/slurm_runs/<name>`; not in git |
| Run log | `RUN_BOARD.md` on the Mac; not in git |
| Synthesized data | BABEL `/data/user_data/haolingp/data_synthesis/` and `/data/group_data/li_lab/haolingp/data_synthesis/` (compute nodes only) |
| Checkpoints | BABEL `/data/user_data/haolingp/ckpts/infinisst-omni/<EXP>/` |
| Paper | Overleaf |
| Secrets | `~/.keys/*` on BABEL; never in this repo |

## Old code

Everything removed on 2026-12-12 is kept in tags, one per former branch:

| tag | former branch |
|---|---|
| `archive/main-20261212` | `main` (July) |
| `archive/mac-feature-home-checkout-20261212` | the Mac's `feature/home-checkout`, uncommitted September work included |
| `archive/feature-home-checkout-20261212` | `feature/home-checkout` as pushed |
| `archive/consensus-v3-r8-st-20261212` | `consensus-v3-r8-st` (BABEL's branch until 2026-12) |
| `archive/pipeline-consensus-v5-refactored-20261212` | `pipeline/consensus-v5-refactored` |
| `archive/feature-llm-wiki-20261212`, `archive/refactor-20261212`, `archive/refactor-consensus-20261212` | older branches |

The removed code includes:

- the earlier decoders (v1 / v2, anchor, hybrid, text level) and pre-consensus samplers;
- the SALAMI, EAST, Hibiki, wait-k and local-agreement baseline code;
- the September train and eval scripts, and the old EMNLP draft.

To read or restore a file:

```bash
git show archive/mac-feature-home-checkout-20261212:data_synthesis/codes/gigaspeech/salami/pipeline.sh
git checkout archive/mac-feature-home-checkout-20261212 -- scripts/infer/eval_all_ckpts.sh
```

Wiki pages written before 2026-12-12 may link to removed files; those files are in the same tags.
