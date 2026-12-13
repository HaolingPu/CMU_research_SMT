#!/usr/bin/env bash

##SBATCH --nodelist=babel-4-23
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --gres=gpu:2
#SBATCH --constraint=RTX_PRO_6000|H100|H200
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --requeue
#SBATCH --exclude=babel-p9-32,babel-p5-24,babel-t9-16
#SBATCH --time=02:00:00
##SBATCH --dependency=afterok:job_id
##SBATCH --account=siqiouya
#SBATCH --mail-type=NONE
#SBATCH -e slurm_logs/%j.err
#SBATCH -o slurm_logs/%j.out

# 2 GPUS (2026-11-24, Haoling: "换成两张卡，按大显存提交"): copy of train_v4_consensus-ST_s.sh with only NPROC 2, CUDA 0,1, EP 2 and the header GPU request changed (2 GPUs of >= 80 GB: 2xL40S OOMs, smoke 11268509; 2xRTX_PRO_6000 47 GiB, 3.5 s/it, smoke 11268510). Same global batch 4, so only the batch composition differs from the 4-GPU runs (like another seed). Chains must pass --gres=gpu:2 --constraint="RTX_PRO_6000|H100|H200" --time=02:00:00 on the sbatch line (2026-11-29; the 2 hours are Haoling's request, A100_80GB is left out because 2 x A100 may need more).
# v3c CLEANED HARD SET (2026-10-13: no reference stalls, no late settles, cue <= 6 s, 12,500 rows; copy of train_v3_consensus_ST_s.sh with only EXP_NAME and the dataset changed). v3 HARD SET, MULTIPLIER 1 (2026-10-10, v3_train_20261010: decode_v3 timing; consensus = the ST decode (2026-10-12, Haoling: "可以全量跑 ST"; R8 + close each listed word at the detection settled_chunk instead of the per-chunk check + ratio 0.2 for the other-reading targeted futures); word-align / Hibiki rebuilt on the same timing). Copy of ta12k_train_20261007/train_ta12k_consensus_s.sh with only EXP_NAME and the dataset changed; that script: 12.5k SYNTHETIC HARD-AMBIGUITY SET (2026-10-07, ta12k_train_20261007): consensus. Only EXP_NAME and the dataset differ from hibiki_paper_20261006/train_hibiki_paper_even3src_s.sh.
# (that script:) HIBIKI MADE CONSISTENT WITH THE PAPER (2026-10-06, hibiki_paper_20261006): hibiki_paper_even3src. Only EXP_NAME and the
# dataset differ from hibiki_qwen36_v5latin_mix20k_20261004/train_hibiki_qwen36_v5latin_mix20k_s.sh, whose notes follow.
# HIBIKI-QWEN3.6 REBUILT ON THE EVEN-MIX UTTERANCES (2026-10-03): the v5 + English-terms even-mix train script with only
# EXP_NAME and the dataset changed (Hibiki targets on the same 12,500 rows, audio clips and multipliers). That script:
# Even 1/3-source consensus, v5 oracle + English terms allowed (2026-09-29): copy of
# consensus_v5_even3src_20260928/train_consensus_v5_even3src_s.sh (itself the matched-baselines recipe); only EXP_NAME and
# the dataset differ. Dataset: 4,166 audiobook + 4,167 podcast + 4,167 YouTube rows from the v5 oracle + English-terms
# decodes (build_even_mix.py, seed 42). Also as in consensus_multilingual_train_20260926/train_consensus_lang_s.sh: a failed
# megatron sft stops the job instead of exporting its last periodic save; a finished export is marked EXPORT_DONE and a
# requeue that finds the mark exits instead of retraining; torchrun's port comes from the job id (MASTER_PORT).
# Produces ckpt at /data/user_data/haolingp/ckpts/infinisst-omni/${EXP_NAME}

WANDB_API_KEY=$(cat /home/haolingp/.keys/wandb 2>/dev/null || echo "")
HF_TOKEN=$(cat /home/haolingp/.keys/huggingface 2>/dev/null || echo "")
WANDB_MODE=${WANDB_API_KEY:+online}
WANDB_MODE=${WANDB_MODE:-disabled}

EXP_NAME=gigaspeech-zh-v6f5sUsil-consensus-ST-m1-s-bsz4
TRAIN_DATASET=/data/group_data/li_lab/haolingp/data_synthesis/gigaspeech/v6/train_s_zh-v6f5sUsil-consensus-ST.jsonl

# Stock ms-swift gives an empty assistant turn no loss at all: its <|im_end|> is
# never labelled, so "wait" is never supervised (wiki/entities/megatron-swift.md).
# LOSS_SCALE selects one of Siqi's plugins, vendored under scripts/train/plugins/:
#   assistant_turn_end   every assistant end token at weight 1
#   empty_turn_end_w<w>  only an EMPTY turn's end token at w (ends after content stay 1)
#   turn_end_w<w>        every assistant end token at w        (w in .1 .2 .25 .5 .75)
# Use empty_turn_end_w0.5 unless you have a reason not to: weight 1 over-waits in
# their m=1 sweep. Default keeps the stock (buggy) behaviour.
LOSS_SCALE="${LOSS_SCALE:-default}"
PLUGIN_DIR="${PLUGIN_DIR:-/home/haolingp/CMU_research_SMT/scripts/train/plugins}"
PLUGIN_PATHS="${PLUGIN_PATHS:-${PLUGIN_DIR}/assistant_turn_end.py ${PLUGIN_DIR}/weighted_turn_end.py}"
# A non-default loss_scale changes the LABELS, not just the weights. Re-use of a
# tokenized cache built under the stock scale would silently train the old labels
# and make the fix a no-op, so a non-default scale always re-tokenizes.
CACHE_TOKENIZED="${CACHE_TOKENIZED:-true}"
if [[ "${LOSS_SCALE}" != "default" ]]; then
  EXP_NAME="${EXP_NAME}-${LOSS_SCALE}"
  CACHE_TOKENIZED=false
fi

MASTER_PORT="${MASTER_PORT:-$(( 29600 + SLURM_JOB_ID % 300 ))}"
EXPORTED=$(ls -d /data/user_data/haolingp/ckpts/infinisst-omni/${EXP_NAME}/v*-hf/EXPORT_DONE 2>/dev/null | head -n 1)
if [[ -n "${EXPORTED}" ]]; then
  echo "export already complete (${EXPORTED}); this requeue does not retrain"
  exit 0
else
  echo "no completed export of ${EXP_NAME}; training (MASTER_PORT=${MASTER_PORT})"
fi

# In-job retry (2026-09-28): two starts died within 40 s on an NCCL shared-memory attach error with a garbled segment
# name (/dev/shm/nccl-<junk>); the same glitch hit 10519548 and 10410104_2 and a plain retry passed. So a launch that
# fails within 5 min is re-run on the same allocation (at most 3 attempts); a failure later in training ends the job
# as before. Training itself is unchanged; each attempt writes a new v*/ dir and the export takes the newest.
attempt=1
attempt_start=$(date +%s)
until apptainer exec \
  --nv \
  --env "MODELSCOPE_CACHE=/home/haolingp/.cache/modelscope/" \
  --env "NCCL_P2P_DISABLE=1" \
  --env "NCCL_IB_DISABLE=1" \
  --env "WANDB_API_KEY=${WANDB_API_KEY}" \
  --env "WANDB_MODE=${WANDB_MODE}" \
  --env "HF_TOKEN=${HF_TOKEN}" \
  --env "EXP_NAME=${EXP_NAME}" \
  --env "train_dataset=${TRAIN_DATASET}" \
  --env "SSL_CERT_FILE=/home/haolingp/CMU_research_SMT/scripts/train/cacert.pem" \
  --env "LOSS_SCALE=${LOSS_SCALE}" \
  --env "PLUGIN_PATHS=${PLUGIN_PATHS}" \
  --env "CACHE_TOKENIZED=${CACHE_TOKENIZED}" \
  --env "MASTER_PORT=${MASTER_PORT}" \
  docker://modelscope-registry.us-west-1.cr.aliyuncs.com/modelscope-repo/modelscope:ubuntu22.04-cuda12.8.1-py311-torch2.8.0-vllm0.11.0-modelscope1.31.0-swift3.9.1 \
  bash -c '
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NPROC_PER_NODE=2 \
CUDA_VISIBLE_DEVICES=0,1 \
ENABLE_AUDIO_OUTPUT=False \
megatron sft \
    --load /data/user_data/haolingp/ckpts/pretrained/llm/Qwen3-Omni-30B-A3B-Instruct-mcore/ \
    --dataset ${train_dataset} \
    --external_plugins ${PLUGIN_PATHS} \
    --loss_scale ${LOSS_SCALE} \
    --split_dataset_ratio 0.01 \
    --load_from_cache_file ${CACHE_TOKENIZED} \
    --train_type lora \
    --lora_rank 32 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --vit_gradient_checkpointing false \
    --packing true \
    --expert_model_parallel_size 2 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 \
    --global_batch_size 4 \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr 1e-4 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-5 \
    --weight_decay 0.01 \
    --clip_grad 1.0 \
    --max_epochs 1 \
    --save /data/user_data/haolingp/ckpts/infinisst-omni/${EXP_NAME} \
    --log_interval 10 \
    --eval_interval 200 \
    --save_interval 200 \
    --max_length 2048 \
    --num_workers 8 \
    --dataset_num_proc 8 \
    --no_save_optim true \
    --no_save_rng true \
    --attention_backend flash \
    --wandb_project gigaspeech_zh \
    --wandb_exp_name ${EXP_NAME}
sft_status=$?
if [ $sft_status -ne 0 ]; then
    echo "megatron sft failed (exit $sft_status); not exporting a partial checkpoint"
    exit $sft_status
else
    echo "megatron sft finished"
fi

BASE_DIR=/data/user_data/haolingp/ckpts/infinisst-omni/${EXP_NAME}
LATEST_CKPT=$(ls -td "$BASE_DIR"/v*-* 2>/dev/null | grep -v -- "-hf$" | head -n 1)

if [ -z "$LATEST_CKPT" ]; then
    echo "Warning: No checkpoint found for ${EXP_NAME}"
    exit 1
fi

echo "Exporting checkpoint: $LATEST_CKPT"

swift export \
    --mcore_adapters "${LATEST_CKPT}/" \
    --to_hf true \
    --torch_dtype bfloat16 \
    --output_dir "${LATEST_CKPT}-hf/" && touch "${LATEST_CKPT}-hf/EXPORT_DONE"
'
do
  elapsed=$(( $(date +%s) - attempt_start ))
  if (( elapsed > 300 || attempt >= 3 )); then
    echo "training failed after ${elapsed} s on attempt ${attempt}; not retrying"
    exit 1
  else
    echo "start-up failure after ${elapsed} s on attempt ${attempt}; retrying on the same allocation"
    attempt=$(( attempt + 1 ))
    attempt_start=$(date +%s)
  fi
done
