# Training

`train_v6f5sUsil_consensus-ST_s_2gpu.sh` trains consensus-ST on the Usil rows (the best arm of the December composition ablation): Qwen3-Omni with consensus-ST targets, on 2 GPUs (80 GB or more), for 2 hours at most. Submit it from this folder with `sbatch`; its logs go to `slurm_logs/`, which git ignores, so in a fresh clone run `mkdir -p slurm_logs` first.

Each baseline of the paper uses this same script with only two lines changed:

| model | `EXP_NAME` | `TRAIN_DATASET` (under `/data/group_data/li_lab/haolingp/data_synthesis/gigaspeech/v6/`) |
|---|---|---|
| consensus-ST (the method) | `gigaspeech-zh-v6f5sUsil-consensus-ST-m1-s-bsz4` | `train_s_zh-v6f5sUsil-consensus-ST.jsonl` |
| word-align | `gigaspeech-zh-v6f5sUsil-wordalign-m1-s-bsz4` | `train_s_zh-v6f5sUsil-wordalign.jsonl` |
| Hibiki, lag 2 | `gigaspeech-zh-v6f5sUsil-hibiki-m1-s-bsz4` | `train_s_zh-v6f5sUsil-hibiki.jsonl` |
| Hibiki, lag 0 | `gigaspeech-zh-v6f5sUsil-hibikilag0-m1-s-bsz4` | `train_s_zh-v6f5sUsil-hibikilag0.jsonl` |
| EAST | `gigaspeech-zh-v6f5sUsil-eastpunct-m1-s-bsz4` | `train_s_zh-v6f5sUsil-eastpunct.jsonl` |
| Simul-MuST-C | `gigaspeech-zh-v6f5sUsil-simulmustcpunct-m1-s-bsz4` | `train_s_zh-v6f5sUsil-simulmustcpunct.jsonl` |

The script reads two things from this folder by absolute path on BABEL (`/home/haolingp/CMU_research_SMT/scripts/train/`):

- `plugins/`: the turn-end loss plugins (`PLUGIN_DIR`).
- `cacert.pem`: a public CA bundle (`SSL_CERT_FILE`). It holds certificates only, no key.

The W&B key is read from `~/.keys/wandb` at run time.
