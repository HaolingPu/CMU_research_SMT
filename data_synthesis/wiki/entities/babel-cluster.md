---
title: Babel HPC Cluster (SLURM)
type: entity
tags: [infra, slurm, cluster, hpc, jobs]
sources:
  - https://wiki.babel.cs.cmu.edu/index.php/BABEL
  - live config — sinfo / scontrol show partition / sacctmgr show qos (2026-06-20)
created: 2026-06-20
updated: 2026-12-20
---

# Babel HPC Cluster (SLURM)

The CMU LTI cluster everything in this project runs on. SLURM **24.05.1**. Login with Andrew ID
(**not** SCS creds) through the `~/.ssh/config` alias **`ssh babel`** = `login2.babel.cs.cmu.edu` with ControlMaster
(`ssh babel3` = login3 if login2 is busy). Never use the bare `login.babel.cs.cmu.edu`: it round-robins over 4 login
nodes, and on 2026-12-08 login4 reset four of five connections while login2 worked.

**Login-node etiquette** (agents took the login nodes and NAS down on 2026-10-19; admin page
wiki.babel.cs.cmu.edu/index.php/Agent_etiquette): one ssh call that gathers everything; automated polling at most once per
about 30 min; no loops or waiters on the login node; never ssh from the login node into a compute node (start a short
`srun -p lilab` CPU job instead). `/data` is not mounted on the login nodes: read it from a job. The three places (Mac,
login node, compute node) and where the data and per-row cases are: `AGENTS.md` at the repo root.

> **Off campus (note 2026-12-20).** From 2026-12-18 CMU blocks incoming connections from off campus, so `ssh babel` from the
> Mac needs the campus VPN (announced by the BABEL admin in #babel-babble, 2026-12-15; not checkable from the repo). If
> `ssh babel` times out, suspect the VPN first and do not retry in a loop. BABEL had a maintenance day on 2026-12-16 (offline
> from the morning; back about 17:40 EST the same day, queue intact; RUN_BOARD 2026-12-16 14:49 PST).

All training/synthesis/eval jobs here are `sbatch`
(see [[megatron-swift]], [[synthesis-pipeline]], [[streaming-inference]], [[checkpoint-evaluation]]).

## Partitions — MaxTime is a HARD ceiling (the #1 footgun)

| Partition | MaxTime | DefaultTime | MaxGPU | MaxCPU | QoS | Notes |
|---|---|---|---|---|---|---|
| `general`* | **2-00:00:00** (2 d) | 6 h | 8 | 128 | `normal` | default; sbatch only, no interactive |
| `preempt` | 31-00:00:00 | 3 h | 24 | 256 | `preempt_qos` | **jobs get evicted anytime**; sbatch only |
| `cpu` | 2-00:00:00 | 6 h | 0 | 128 | `cpu_qos` | CPU-only; sbatch only |
| `array` | 12-00:00:00 | 6 h | 8 | 256 | `array_qos` | array jobs; sbatch only |
| `debug` | 12:00:00 | 1 h | 2 | 64 | `debug_qos` | **no array jobs**; interactive OK |

**If `--time` > the partition MaxTime, the job is parked forever as `(PartitionTimeLimit)` and
never schedules** — it is NOT clamped. A script written for `preempt` (`--time=3-00:00:00`)
submitted to `general` (max 2 d) hangs silently. **Always set `--time` ≤ partition MaxTime**, and
when overriding a preempt script's partition, override `--time` too. (This exact mistake stalled
the `top5-axis5-qwenasr` QE rerun — fixed with `scontrol update jobid=<id> TimeLimit=01:00:00`.)

> **Not for this project's account (note 2026-12-20).** Haoling's account (`leili`) has only `lilab_qos`, `preempt_qos` and
> `preempt_cpu_qos`: no `normal` QoS, so the `general` partition is refused ("Invalid qos specification"; RUN_BOARD
> 2026-12-02 11:10: "no `normal` QoS"), and the `cpu_qos` / `array_qos` / `debug_qos` rows below are not available to it
> either. In practice every job goes to `preempt` (24 GPUs) or `lilab` (8 GPUs). CPU-only jobs go to `lilab` or to
> `preempt_cpu_qos`, not to `preempt_qos` without a GPU.

## QoS limits (per user)

| QoS | MaxGPU (TRESPU) | MaxJobsPU (running) | MaxSubmitPU | MaxCPU | preemptable by |
|---|---|---|---|---|---|
| `normal` | 8 | 10 | 50 | 128 | array_qos, preempt_qos |
| `preempt_qos` | 24 | 24 | 100 | 256 | — |
| `cpu_qos` | 0 | 10 | 50 | — | preempt_qos |
| `array_qos` | 8 | 100 | 10000 | 256 | preempt_qos |
| `debug_qos` | 2 | 10 | 12 | 64 | preempt_qos |

`MaxSubmitPU` caps queued+running; large `afterok` fan-outs can hit it. Lab QoS also exist
(`maxlab_qos` gpu=16, `rl_qos` gpu=32, `dlab_qos` gpu=24, …) via the right `--account`.

## GPU request syntax

`--gres=gpu:<type>:<n>`. Types present: **L40S** (most common here, 46 GB), L40, A6000, 6000Ada,
RTX_PRO_6000, A100_40GB, A100_80GB, H200, H100. In 2026-09 to 10 this project's runs used `gpu:L40S` (train 4×,
synthesis/timing 2×, QE/MetricX 1× per shard). *Since 2026-11-24 (note 2026-12-20):* trainings use 2 GPUs of at least 80 GB; since 2026-11-29 with
`--gres=gpu:2 --constraint="RTX_PRO_6000|H100|H200" --time=02:00:00` (2 x L40S runs out of memory; A100_80GB is left out;
`scripts/train/train_v6f5sUsil_consensus-ST_s_2gpu.sh`), some trainings ran on Modal (2 x H100). FP8 Qwen3.8 vLLM jobs
(translation) must avoid H100 / H200 / RTX_PRO_6000 (they die at start): `--constraint="L40S|L40|6000Ada|A6000|A100_80GB"`.

## Storage / quota (the AutoFS gotcha)

| Path | Size | Scope |
|---|---|---|
| `/home/<user>` | **100 GB** | all nodes |
| `/data/user_data/<user>` | **500 GB default; Haoling's quota is 10-11 TB** (note 2026-12-20) | **only compute nodes with an active job** |
| `/data/datasets`, `/data/models` | community | compute nodes |
| `/scratch` | local SSD/NVMe | per-node; **files >28 d auto-expunged when >65 % full** |
| `/compute/<node>` | — | each node's scratch, exported cluster-wide |
| `/data/group_data/<group>` | per-group | group share (e.g. `li_lab/siqiouya/datasets/gigaspeech`) |

**AutoFS = on-demand mount: you must `stat` the full path to trigger the mount**, else the dir
looks empty / `df` reports nonsense. This explains the transient "Disk quota exceeded / avail=0"
seen mid-session that later showed 2.8 TB free — and why `/data/user_data` is invisible off-node.
The frozen-reference TSVs and consensus outputs live under `/data/user_data/haolingp/...`; the
source manifests under `/data/group_data/li_lab/siqiouya/...` ([[gigaspeech]]).

*Full disk (note 2026-12-20).* `/data/user_data/haolingp` hit its 10 TB quota on 2026-11-23 (an export died with "Disk quota
exceeded", RUN_BOARD 2026-11-23 11:37) and its 11 TB quota on 2026-12-16 (EDQUOT; every `tt_detect_part_a` failure since
01:08 EST was "Disk quota exceeded", not a bad node; RUN_BOARD 2026-12-16 23:12 PST). On 2026-12-20 it was 98 % full with 212 G
free; a training needs about 73 GB, and any cleanup is Haoling's call. When tasks fail fast, check quota (and inodes) before
blaming a node.

## Job-submission rules of thumb (learned here)

1. **`--time` ≤ partition MaxTime**, every time. Overriding `--partition` ⇒ override `--time`.
2. **preempt is for long, requeue-safe jobs** (`--requeue` + skip-existing/sentinel resume). For
   short, critical, afterok-gated steps (a finalize, a merge, a few-minute QE shard), prefer
   `general`/`cpu` so an eviction doesn't break the dependency chain.
3. **`afterok` is unforgiving**: if any array task ends non-`COMPLETED` (preemption → CANCELLED),
   the dependent job goes `DependencyNeverSatisfied` and the whole downstream chain stalls. Rerun
   the failed shards, then `scontrol update jobid=<finalize> dependency=afterok:<rerun>` to release
   it (re-pointing keeps the rest of the chain intact).
4. **Unique ports per co-located task**: base server ports on `SLURM_ARRAY_TASK_ID` (spaced ≥2),
   not `JOB_ID%100` — adjacent array tasks sharing a node otherwise collide (bit the J40k timing).
5. No interactive sessions on general/preempt/cpu/array — use `debug` (`srun`/`salloc`); no array
   jobs on `debug`.

## Lessons from the 2026-09-14 → 23 runs (word-align retrain, Hibiki-Qwen3.6, word-align matched)

6. **Exit-time preemption of a finished job.** Inference tasks and trainings regularly complete their output
   (`instances.log` with all talks + `scores.tsv`; or the HF export) and are then preempted during process exit;
   `--requeue` restarts them and the restart *truncates* the finished output (`infer_slurm_simultst.sh` retries only
   when the log is empty; swift retrains from scratch). Recipe, in this order: `scontrol hold` the requeued task →
   validate the output (distinct talk indices = 5 ACL / 27 Simul-tst, or the `-hf` checks in [[megatron-swift]]) →
   copy to a `backup_*` dir and `cmp` → `scontrol update JobId=<downstream> Dependency=` on every job that named the
   task (kill-on-invalid-dep would otherwise cancel them) → `scancel` the held task. Never release a guarded eval by
   hand: run the `verify_release_simultst.sh` gate (it re-checks every segment) and let it release.
7. **`scontrol update` on a running array task leaves a `RESIZING` accounting row**, which is not `COMPLETED`, so
   `afterok:<array>` becomes unsatisfiable when the last task finishes and kill-on-invalid-dep cancels the chain.
   Re-size only pending tasks, or resubmit the dependents without the array dependency.
8. **Write shard outputs incrementally.** A shard that writes only at the end loses everything on each preemption
   (the Hibiki alignment lost 75 min on one 92 %-done shard). Append per record (tmp + rename), skip existing records
   on restart; then preemption costs minutes, not hours.
9. **Preempt CPU queue stalls for hours** (`preempt_cpu_qos`, 60–70 pending CPU jobs, no backfill estimate). Short
   CPU steps (launcher, guard, verify, manifest build) run at once on `lilab` when
   `sbatch --test-only --partition=lilab --qos=lilab_qos` shows **no `Preempts:` line**; a lilab *GPU* request on a
   full `babel-n5-20` evicts 4–6 other users' borrowed jobs, so check `--test-only` first and treat that as a
   decision for Haoling. A 1-GPU job with a ≤ 2 h limit on preempt backfills within minutes, while the same script
   with a 24 h limit is estimated days out — always lower inherited limits (`scontrol update TimeLimit=`).
10. **`--export=ALL,VAR=a,b,c` splits on commas** — one value per job.
11. **Account priority, not hardware, is the usual wait** (2026-09 snapshot; the fairshare factor later fell to 0.026 (2026-11-19) and its priority term
    was 194 of 5000 (2026-12-02), RUN_BOARD 2026-12-02 11:10): with fairshare at ~0.73 and ~40 of Haoling's own de/ja array
    tasks ahead in the queue, a 4-GPU training sat 20+ h; widening the GPU constraint did not move the estimate.
    `QOSMaxGRESPerUser` (24 GPUs) shows up as the reason only when the account itself is full.
12. `babel-x9-20` (6000Ada): all 4 ranks died in the first `broadcast_object_list` with a UnicodeDecodeError
    (2026-09-21) — added to the training exclude list. Runs there and on `babel-p9-32` (shared with `general`) were
    preempted within minutes 12 times in one evening.

## Sources
- [[megatron-swift]], [[synthesis-pipeline]], [[streaming-inference]], [[checkpoint-evaluation]],
  [[metricx]], [[gigaspeech]]
- code: every `*.sbatch` / `submit_*.sh` under `../codes/` and `scripts/`

## Private lab partition `lilab` (confirmed 2026-09-09)

The Babel admin bot DM'd Haoling on 2026-09-08: our lab has priority scheduling, used as
`--partition=lilab --qos=lilab_qos`. Verified against Slurm the next day.

| property | lilab | preempt (what every run has used so far) |
|---|---|---|
| nodes | `babel-n5-20`, `babel-w9-28` | ~120 shared |
| GPUs | 16 × **A6000** (48 GB, Ampere) | L40S (48 GB, Ada) |
| GPUs per user | **8** (`MaxTRESPU`) | 24 |
| jobs per user | 10 (50 queued) | 24 |
| QoS priority | **20000** | 1000 |
| preemptible by others | **no** (it preempts *down* the chain) | yes, constantly |
| max wall time | 20 days | 31 days |
| interactive `srun --pty` | allowed | not allowed |
| account / QoS | `leili` / `lilab_qos` | `preempt_qos`, `preempt_cpu_qos` |

Verified with `sbatch --test-only`: a 2-GPU A6000 job starts immediately and lists
`Preempts: <jobid>`; 8 GPUs is accepted; 10 GPUs is rejected; a CPU-only job is accepted but is
queued behind GPU work rather than preempting.

**Three things to know before moving work there.**

1. **Every sbatch in this repo hardcodes `--gres=gpu:L40S:N`** (212 files). On lilab that request
   fails with `Requested node configuration is not available`, because the nodes carry A6000. Use
   `--gres=gpu:A6000:N`, or drop the type and write `--gres=gpu:N`.
2. **FP8 weights: tested, and they work.** A6000 is Ampere (compute capability 8.6) with no native
   FP8, but vLLM serves the FP8 checkpoints anyway through a dequantising kernel. Verified on
   2026-09-09 (job 10372018, `babel-s9-16`, an A6000 node in `preempt` so no labmate was evicted):
   `Qwen3.6-35B-A3B-FP8` came up healthy at `GPU_MEM_UTIL=0.85` and returned a correct translation,
   `叉子飞散成十几块碎片。` Server readiness took 147 s versus 78 s for the same script on an L40S
   (job 10371576), so expect it to be slower, but it is not blocked.
3. **Our jobs preempt labmates.** The test showed a lilab submission evicting another member's
   running job. Coordinate before taking all 8 GPUs for a long run.

**Speed.** L40S is the stronger card on paper: same 48 GB, but ~864 vs ~768 GB/s of memory
bandwidth and roughly 2.3x the BF16 tensor throughput, plus native FP8 that the A6000 lacks. Our
timing is prefill-heavy (13 probe prompts of ~400 tokens per consensus step), which is the
compute-bound direction, so expect a noticeable slowdown per worker on A6000. Not yet measured
end to end.

**Where lilab clearly wins today:** interactive sessions with `/data` mounted, which the login
nodes cannot give (`srun --partition=lilab --qos=lilab_qos --cpus-per-task=4 --mem=16G
--time=04:00:00 --pty bash`), and any stage that must not be preempted. The 24-GPU timing fan-out
does not fit inside the 8-GPU cap, so large timing runs stay on `preempt`.

## Bad nodes (2026-09-10 census)

Six nodes accounted for **all 12 inference failures** of the turn-end retrain; the other 17
nodes returned **36 completions and zero failures**. This is hardware, not our code.

| node | completions | failures |
|---|---:|---:|
| `babel-o5-32` | **0** | 4 + 2 hangs |
| `babel-o5-20` | 0 | 3 |
| `babel-p5-28` | 0 | 2 |
| `babel-q5-28` | 0 | 1 |
| `babel-p5-16` | 0 | 1 |
| `babel-o9-20` | 1 | 1 |

**Symptom.** A corrupt `/dev/shm`. vLLM logs `No available shared memory broadcast block found
in 60 seconds` once a minute forever; the job processes **zero** instances (`generate()` count
stays 0) and the wrapper's 5400 s watchdog burns 90 minutes before killing it. Its three retries
then die on `Free memory on device cuda:N (12.96/44.42 GiB)` because the hung engine never
released the GPU. Total cost per hit: ~5 h x 2 GPUs. The same nodes produced the NCCL
`unhandled system error` and `/dev/shm/nccl-<garbage>` failures that killed three training jobs
on 2026-09-09.

**Triage rule.** Count `^generate: ` in the task log. Zero after ~30 min means hung — a healthy
segment reaches thousands of calls within 15 minutes and finishes in 10-20. That test separates
an infra hang from a genuine model stall, which would show a non-zero count that then stops.

These six are excluded in `scripts/infer/infer_slurm.sh`, `infer_slurm_simultst.sh` and
`INFER_EXCLUDE` in `scripts/submit_v3json_35k.sh`. Worth reporting to `#babel-babble`: corrupt
shared memory hits any multi-GPU job on the cluster, not only ours.

### Bad nodes since 2026-11 (added 2026-12-20; not a census)
Nodes that failed our jobs quickly (vLLM "not healthy", launcher exited, GPU / driver errors) and were added to exclude lists
(`ExcNodeList`, job files; sources are RUN_BOARD lines of the date):

| node | what happened | RUN_BOARD |
|---|---|---|
| `babel-w9-28` (lilab) | fails vLLM jobs at start-up ("WorkerProc initialization failed", 3 retries); exclude it from anything moved to lilab; a job whose ExcNodeList holds lilab's only nodes is cancelled at once (BadConstraints) | 2026-12-08 (memory `reference_babel_lilab_partition`); `launch_final_960.sh` excludes it, 2026-12-16 |
| `babel-w9-26` | NoX-Pad Gemma jobs and 9 wnoxc timing tasks failed in 1 s; driver died there | 2026-12-17 |
| `babel-x5-32` | 3 wnoxc timing tasks and 1 scan task failed in 11-34 s; node drained 16:34 EST (GPU count mismatch) | 2026-12-17 |
| `babel-n9-32` | 4 of 4 wnat2 detection tasks "vLLM not healthy" / timeout | 2026-12-18 19:40 PST |
| `babel-w9-20` | 3 wnat2 timing / detection tasks failed in 11-38 s, launcher exited | 2026-12-19 05:56 PST |
| `babel-p5-16` | part_b detection failures in 13-14 s; wv7w TTS shards failed with `/tmp` full | 2026-12-19 19:57 PST, 2026-12-20 07:56 EST |
| `babel-o9-28` | part_b detection "vLLM not healthy" | 2026-12-20 12:56 / 13:56 EST |

lilab's other node, `babel-n5-20`, was fine for the same vLLM jobs. Moving a vLLM job to lilab therefore means adding
`babel-w9-28` to its ExcNodeList first, so it can only land on `babel-n5-20`.

## See also
- [[2026-11-hard-set-v6-pipeline]] — v6 hard set (2026-11): group-data package for a second account; /data invisible on the login node, so sbatch scripts live in home
