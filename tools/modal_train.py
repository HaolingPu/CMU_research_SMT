"""SMT LoRA training on Modal, 2 x H100 (2026-11-25, Haoling: "主要是把训练任务放在 modal 上 ... 那要不就 H100 吧").
The training command is NOT rewritten here: train() runs the body of a BABEL training script (the text between its
"  bash -c '" line and its closing "'" line, i.e. megatron sft + swift export) unchanged, inside the same docker image
the BABEL script runs under apptainer, with the same environment variables the script passes. Every path in the script
and in the training jsonl (audio) is the BABEL path:
  smt-user-data   mounted at /data/user_data/haolingp    (ckpts/pretrained/llm/...-mcore, models/Qwen3-Omni-30B-A3B-Instruct,
                                                            ckpts/infinisst-omni/<EXP_NAME> outputs)
  smt-group-data  mounted at /vol/smt-group-data; train() first unpacks every staging/v6_audio*.tar (v6_audio.tar, and
                  since 2026-11-29 the clips that D and the 14,000-row set add, upload_D_14k.sbatch), copies the v6 jsonl
                  files to the container's LOCAL disk at /data/group_data/li_lab/haolingp, and stops before training if
                  a clip of the dataset is missing there (the two sets need clips that v6_audio.tar lacks). Reading the
                  clips straight from the volume made the smoke 16.5 s/it (BABEL 3.5): io_test.py measured 78 ms per
                  clip cold (0.3 ms warm) with 8 threads, and every step reads hundreds of new clips.
The loss plugins and cacert.pem are copied from this repo's scripts/train/ (the same files as BABEL's checkout) to their
BABEL paths in the image.
Differences from BABEL, none of which changes the training math beyond GPU-type numerics:
  - GPU: H100 instead of the BABEL pool (2 GPUs, EP 2, global batch 4 as train_v4_consensus-ST_s_2gpu.sh);
  - no apptainer, no in-job start-up retry (that retry was for a BABEL /dev/shm NCCL glitch), wandb off;
  - --nccl-p2p sets NCCL_P2P_DISABLE=0 (BABEL: 1) so the two H100s talk over NVLink; it changes only the transport of
    the same collectives, not what is computed (smoke 3 tests whether it explains 9.3 s/it vs BABEL 3.5);
  - nvidia-smi prints each GPU's load every 30 s during training;
  - MODELSCOPE_CACHE is the container's own /root/.cache/modelscope (BABEL: /home/haolingp/.cache/modelscope); the
    image's own env points MEGATRON_LM_PATH at the Megatron-LM tree baked into the image on both, so this changes no code.
  - HF_HOME / HF_HUB_CACHE / HF_DATASETS_CACHE are set to the BABEL values (~/.bashrc exports them and apptainer passes
    the host env); the dirs are empty on Modal, the model is loaded from its local dir on both.
EXP_NAME / LOSS_SCALE / CACHE_TOKENIZED follow the BABEL script: a non-default LOSS_SCALE is appended to EXP_NAME and
turns the tokenized cache off; an existing EXPORT_DONE means the run is done and is not retrained.
--smoke replaces "--max_epochs 1" with "--train_iters 40" (as train_smoke_2gpu_s.sh) and keeps the export, so the EP-2
export is tested too; it only runs on a script whose EXP_NAME starts with "smoke" (so a 40-step export can never take a
real experiment's name).
Only the v6 jsonl files (and their audio) are on smt-group-data (upload_to_modal.sbatch); train() asserts the dataset is.
Setup (done 2026-11-25): `modal volume create --version 2 smt-user-data` and `... smt-group-data`, then
upload_to_modal.sbatch on BABEL (it puts the audio tar at staging/v6_audio.tar; keep it there).
usage (from the Mac; --detach + spawn so the run survives a sleeping or closed laptop, see main()):
  modal run --detach modal_train.py::main --script <BABEL training script>.sh [--loss-scale <LOSS_SCALE>] [--smoke]
    --loss-scale defaults to empty_turn_end_w0.2, the LOSS_SCALE every v6 chain passes; it must match the chain's.
The trained run is on smt-user-data at ckpts/infinisst-omni/<EXP_NAME>/; download_from_modal.sbatch (to be written after
the smoke) copies it to the same BABEL path, where the usual eval chain (launch_when_trained.sh) picks it up.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent  # resolve(): modal_train_20261125/modal_train.py links to this file
TRAIN_FILES = "/home/haolingp/CMU_research_SMT/scripts/train"
USER_ROOT = "/data/user_data/haolingp"
GROUP_ROOT = "/data/group_data/li_lab/haolingp"
GROUP_VOLUME_ROOT = "/vol/smt-group-data"

train_image = (
    modal.Image.from_registry(
        "modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/modelscope:"
        "ubuntu22.04-cuda12.8.1-py311-torch2.8.0-vllm0.11.0-modelscope1.31.0-swift3.9.1"
    )
    .add_local_dir(REPO / "scripts/train/plugins", f"{TRAIN_FILES}/plugins")
    .add_local_file(REPO / "scripts/train/cacert.pem", f"{TRAIN_FILES}/cacert.pem")
)
user_volume = modal.Volume.from_name("smt-user-data", version=2)
group_volume = modal.Volume.from_name("smt-group-data", version=2)
app = modal.App("smt-train")


@app.function(image=train_image, gpu="H100:2", cpu=16, memory=196608, timeout=24 * 3600,
              volumes={USER_ROOT: user_volume, GROUP_VOLUME_ROOT: group_volume})
def train(script_text: str, loss_scale: str, smoke: bool, nccl_p2p: bool) -> str:
    exp_name = re.search(r"^EXP_NAME=(\S+)$", script_text, re.M).group(1)
    train_dataset = re.search(r"^TRAIN_DATASET=(\S+)$", script_text, re.M).group(1)
    lines = script_text.split("\n")
    body_start = lines.index("  bash -c '") + 1
    body_end = lines.index("'", body_start)
    body = "\n".join(lines[body_start:body_end])
    assert "NPROC_PER_NODE=2 \\" in body and "--expert_model_parallel_size 2 \\" in body, "not a 2-GPU script"
    # all v6 clips and jsonl files to local disk at their BABEL paths (one sequential tar read instead of a cold network
    # read per clip during training)
    copy_start = time.time()
    os.makedirs(f"{GROUP_ROOT}/data_synthesis/gigaspeech/v6", exist_ok=True)
    for audio_tar in sorted(glob.glob(f"{GROUP_VOLUME_ROOT}/staging/v6_audio*.tar")):
        print(f"unpacking {audio_tar}", flush=True)
        subprocess.run(["tar", "-xf", audio_tar, "-C", GROUP_ROOT], check=True)
    for jsonl in glob.glob(f"{GROUP_VOLUME_ROOT}/data_synthesis/gigaspeech/v6/*.jsonl"):
        shutil.copy(jsonl, f"{GROUP_ROOT}/data_synthesis/gigaspeech/v6/")
    print(f"audio + jsonl copied to local disk in {time.time() - copy_start:.0f} s", flush=True)
    assert os.path.exists(train_dataset), f"{train_dataset} is not on smt-group-data"
    with open(train_dataset, encoding="utf-8") as dataset_file:
        clips = {clip for line in dataset_file for clip in json.loads(line)["audios"]}
    missing_clips = sorted(clip for clip in clips if not os.path.exists(clip))
    assert not missing_clips, f"{len(missing_clips)} of {len(clips)} clips are missing: {missing_clips[:3]}"
    if smoke:
        assert exp_name.startswith("smoke"), exp_name
        assert body.count("--max_epochs 1 \\") == 1
        body = body.replace("--max_epochs 1 \\", "--train_iters 40 \\")
    else:
        pass
    if loss_scale != "default":
        exp_name = f"{exp_name}-{loss_scale}"
        cache_tokenized = "false"
    else:
        cache_tokenized = "true"
    exported = glob.glob(f"{USER_ROOT}/ckpts/infinisst-omni/{exp_name}/v*-hf/EXPORT_DONE")
    if exported:
        return f"export already complete ({exported[0]}); not retraining"
    else:
        print(f"no completed export of {exp_name}; training {train_dataset} (loss scale {loss_scale}, smoke {smoke})",
              flush=True)
    # GPU type and /dev/shm size (NCCL_P2P_DISABLE=1 puts NCCL on shared memory, plus 2 x 8 dataloader workers)
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv && df -h /dev/shm", shell=True, check=True)
    environment = dict(os.environ)
    environment.update({
        "HF_HOME": f"{USER_ROOT}/hf_cache",
        "HF_DATASETS_CACHE": f"{USER_ROOT}/hf_cache/datasets",
        "HF_HUB_CACHE": f"{USER_ROOT}/hf_cache/hub",
        "MODELSCOPE_CACHE": "/root/.cache/modelscope/",
        "NCCL_P2P_DISABLE": "0" if nccl_p2p else "1",
        "NCCL_IB_DISABLE": "1",
        "WANDB_API_KEY": "",
        "WANDB_MODE": "disabled",
        "HF_TOKEN": "",
        "EXP_NAME": exp_name,
        "train_dataset": train_dataset,
        "SSL_CERT_FILE": f"{TRAIN_FILES}/cacert.pem",
        "LOSS_SCALE": loss_scale,
        "PLUGIN_PATHS": f"{TRAIN_FILES}/plugins/assistant_turn_end.py {TRAIN_FILES}/plugins/weighted_turn_end.py",
        "CACHE_TOKENIZED": cache_tokenized,
        "MASTER_PORT": "29600",
    })
    # GPU load every 30 s during training, to tell waiting-for-data / communication from compute
    gpu_monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader",
                                    "-l", "30"])
    subprocess.run(["bash", "-c", body], env=environment, check=True)
    gpu_monitor.terminate()
    user_volume.commit()
    exported = glob.glob(f"{USER_ROOT}/ckpts/infinisst-omni/{exp_name}/v*-hf/EXPORT_DONE")
    assert exported, f"training finished but no EXPORT_DONE for {exp_name}"
    return f"done: {exported[0]}"


@app.local_entrypoint()
def main(script: str, loss_scale: str = "empty_turn_end_w0.2", smoke: bool = False, nccl_p2p: bool = False) -> None:
    # spawn, not remote (2026-11-29): both detached .remote() calls of the v6f5sC EAST / Simul-MuST-C runs were cancelled
    # 88 s after the Mac went to sleep (09:43:19 -> "Received a cancellation signal" 09:44:47; EAST was saving its last
    # step). A spawned call does not wait on this client: with --detach the app keeps running after main returns. The
    # training log is no longer streamed here; poll the call with
    #   python -c "import modal, sys; print(modal.FunctionCall.from_id(sys.argv[1]).get(timeout=0))" <call id>
    # (TimeoutError = still running, "done: ..." = exported, any other error = the run failed).
    function_call = train.spawn(Path(script).read_text(encoding="utf-8"), loss_scale, smoke, nccl_p2p)
    print(f"spawned call: {function_call.object_id}")
