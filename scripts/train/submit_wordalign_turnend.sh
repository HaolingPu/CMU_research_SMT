#!/usr/bin/env bash
# Word-alignment (s_origin) baseline, retrained with the empty-turn loss fix at w0.5 and w0.2, then ACL 6060 dev and
# Simul-tst-COMMON inference and evaluation. Same chain as the 2026-09-14 w0.2 baseline retrains
# (slurm_runs/turnend_retrain_20260909): train -> run_infer_after_train_generic.sbatch (RUN_SIMULTST=1) -> eval guard.
# Evaluation uses the evaluation conda env, whose OmniSTEval is the NFKC-symmetric patched copy
# (/data/user_data/haolingp/code/OmniSTEval; references and hypotheses both NFKC-normalized, verified 2026-09-14).
#
# Usage (BABEL login node):
#   bash scripts/train/submit_wordalign_turnend.sh plan   [RUN_TAG]
#   bash scripts/train/submit_wordalign_turnend.sh submit [RUN_TAG]
set -euo pipefail

MODE="${1:-plan}"
RUN_TAG="${2:-wordalign_turnend_20260914}"
REPO=/home/haolingp/CMU_research_SMT
RUN_DIR=/home/haolingp/slurm_runs/${RUN_TAG}
read -r -a WEIGHTS <<< "${WEIGHTS:-0.5 0.2}"

BASE_EXP=gigaspeech-zh-s_origin-bsz4
TRAIN_DATASET=/data/group_data/li_lab/siqiouya/datasets/gigaspeech/manifests/train_s_zh_origin.jsonl
TRAIN_SCRIPT=${REPO}/scripts/train/train_wordalign_s.sh
LAUNCHER=${REPO}/scripts/infer/run_infer_after_train_generic.sbatch
GUARD=${REPO}/scripts/infer/guard_arm_evals.sh
VERIFY=${REPO}/scripts/infer/verify_release_simultst.sh
PLUGIN_DIR=${REPO}/scripts/train/plugins

TRAIN_PARTITION="${TRAIN_PARTITION:-preempt}"
TRAIN_QOS="${TRAIN_QOS:-preempt_qos}"
TRAIN_GRES="${TRAIN_GRES:-gpu:L40S:4}"
# Script header nodes plus every node that killed a training job with an NCCL /dev/shm or rendezvous error.
TRAIN_EXCLUDE="${TRAIN_EXCLUDE:-babel-p9-32,babel-p5-24,babel-t9-16,babel-o9-28,babel-o9-32,babel-o5-32,babel-n5-24}"
# Inference exclusions from the 2026-09-14 w0.2 chain plus babel-n5-24 (NCCL error at vLLM WorkerProc start).
INFER_EXCLUDE="${INFER_EXCLUDE:-babel-p9-32,babel-p9-28,babel-m5-32,babel-o5-24,babel-q5-16,babel-q5-20,babel-n5-32,babel-o5-16,babel-n5-28,babel-q5-32,babel-s5-24,babel-q5-24,babel-o5-28,babel-p5-20,babel-p5-24,babel-o9-24,babel-o9-28,babel-q9-32,babel-t5-28,babel-v9-28,babel-o5-32,babel-o5-20,babel-p5-28,babel-q5-28,babel-p5-16,babel-o9-20,babel-o9-32,babel-n5-24}"
GPU_CAP=24
TRAIN_GPUS_PER_ARM=4

die() { echo "ERROR: $*" >&2; exit 1; }

for f in "${TRAIN_SCRIPT}" "${LAUNCHER}" "${GUARD}" "${VERIFY}" "${PLUGIN_DIR}/assistant_turn_end.py" "${PLUGIN_DIR}/weighted_turn_end.py"; do
  [[ -s "${f}" ]] || die "missing ${f}"
done
grep -qF "TRAIN_DATASET=${TRAIN_DATASET}" "${TRAIN_SCRIPT}" || die "${TRAIN_SCRIPT} does not train on ${TRAIN_DATASET}"
grep -qF "EXP_NAME=${BASE_EXP}" "${TRAIN_SCRIPT}" || die "${TRAIN_SCRIPT} EXP_NAME is not ${BASE_EXP}"
for w in "${WEIGHTS[@]}"; do
  grep -qE "WEIGHTS = \(.*\b${w}\b" "${PLUGIN_DIR}/weighted_turn_end.py" || die "plugin has no weight ${w}"
done

running_gpus=$(squeue -u "${USER}" -h -t R -o "%b %D" | awk '{n=split($1,a,":"); g=a[n]+0; s+=g*$2} END {print s+0}')
needed=$(( ${#WEIGHTS[@]} * TRAIN_GPUS_PER_ARM ))

echo "run tag      : ${RUN_TAG}"
echo "run dir      : ${RUN_DIR}"
echo "dataset      : ${TRAIN_DATASET}"
echo "weights      : ${WEIGHTS[*]} (loss_scale empty_turn_end_w<w>)"
echo "experiments  :"; for w in "${WEIGHTS[@]}"; do echo "  ${BASE_EXP}-empty_turn_end_w${w}"; done
echo "train        : ${TRAIN_PARTITION}/${TRAIN_QOS} ${TRAIN_GRES}, exclude ${TRAIN_EXCLUDE}"
echo "infer/eval   : preempt/preempt_qos, RUN_SIMULTST=1, ACL 6060 dev + Simul-tst-COMMON, 960/1920/2880/3840"
echo "GPUs running : ${running_gpus}; training adds ${needed}; cap ${GPU_CAP} (QOS queues anything above it)"
if (( running_gpus + needed > GPU_CAP )); then
  echo "NOTE: training will queue until GPUs free up under the ${GPU_CAP}-GPU cap"
fi

[[ "${MODE}" == "plan" ]] && { echo "plan only, nothing submitted"; exit 0; }
[[ "${MODE}" == "submit" ]] || die "mode must be plan or submit"
command -v sbatch >/dev/null || die "run on a BABEL login node"
[[ -e "${RUN_DIR}" ]] && die "${RUN_DIR} already exists; pick a new RUN_TAG"
for w in "${WEIGHTS[@]}"; do
  exp=${BASE_EXP}-empty_turn_end_w${w}
  [[ -e /data/user_data/haolingp/ckpts/infinisst-omni/${exp} ]] 2>/dev/null && die "checkpoint dir for ${exp} already exists"
done

mkdir -p "${RUN_DIR}/logs"
manifest=${RUN_DIR}/run_manifest.txt
{
  echo "run=${RUN_TAG}"
  echo "created=$(date -Is)"
  echo "purpose=word-alignment (s_origin) zh baseline retrained with the empty-turn loss fix, two weights"
  echo "git_commit=$(git -C "${REPO}" rev-parse --short HEAD)"
  echo "train_dataset=${TRAIN_DATASET}"
  echo "train_dataset_rows=12500 sha256=ff42ce0c568bc14e71cf7cfbc9f146ef3d60bbfd50aaa78f22b17f5caf527953 (identical copy in manifests_rag/)"
  echo "audio_check=2026-09-14 compute node: 1052 clips in first 200 rows, 0 missing, 0 unreadable"
  echo "recipe=train_Simul-MuST-C_s.sh with only EXP_NAME and TRAIN_DATASET changed; megatron LoRA r32, gbs 4, 1 epoch, lr 1e-4"
  echo "plugins=${PLUGIN_DIR}/assistant_turn_end.py ${PLUGIN_DIR}/weighted_turn_end.py"
  echo "evaluation=omnisteval from the evaluation env = /data/user_data/haolingp/code/OmniSTEval with the 2026-09-14 NFKC reference fix (load_reference and load_text_segmentation call unicode_normalize)"
  echo "train_exclude=${TRAIN_EXCLUDE}"
  echo "infer_exclude=${INFER_EXCLUDE}"
  for f in "${TRAIN_SCRIPT}" "${LAUNCHER}" "${GUARD}" "${VERIFY}" "${PLUGIN_DIR}/weighted_turn_end.py" "${PLUGIN_DIR}/assistant_turn_end.py" "$0"; do
    echo "sha256 $(sha256sum "${f}" | cut -c1-16) ${f}"
  done
} > "${manifest}"

for w in "${WEIGHTS[@]}"; do
  loss_scale=empty_turn_end_w${w}
  exp=${BASE_EXP}-${loss_scale}
  arm=wordalign_w${w/./}
  pipeline=${RUN_DIR}/pipeline_${arm}.txt

  train_jid=$(sbatch --parsable --job-name=train_${arm} \
    --partition="${TRAIN_PARTITION}" --qos="${TRAIN_QOS}" --gres="${TRAIN_GRES}" --requeue \
    --exclude="${TRAIN_EXCLUDE}" \
    --output="${RUN_DIR}/logs/train_${arm}_%j.out" --error="${RUN_DIR}/logs/train_${arm}_%j.err" \
    --export="ALL,LOSS_SCALE=${loss_scale}" \
    "${TRAIN_SCRIPT}")

  launcher_jid=$(sbatch --parsable --dependency=afterok:${train_jid} --kill-on-invalid-dep=yes \
    --partition=preempt --qos=preempt_cpu_qos --requeue --job-name=launch_${arm} \
    --output="${RUN_DIR}/logs/eval_launcher_${arm}_%j.out" --error="${RUN_DIR}/logs/eval_launcher_${arm}_%j.err" \
    --export="ALL,EXP=${exp},CHILD_PARTITION=preempt,CHILD_GPU_QOS=preempt_qos,CHILD_EXCLUDE_ENCODED=${INFER_EXCLUDE//,/;},RUN_SIMULTST=1,CKPTS_FILE=${RUN_DIR}/ckpts_${arm}.txt,CKPTS_SIMULTST_FILE=${RUN_DIR}/ckpts_${arm}_simultst.txt,PIPELINE_MANIFEST=${pipeline}" \
    "${LAUNCHER}")

  guard_jid=$(sbatch --parsable --dependency=afterok:${launcher_jid} --kill-on-invalid-dep=yes \
    --partition=preempt --qos=preempt_cpu_qos --requeue --cpus-per-task=1 --mem=2G --time=00:10:00 \
    --job-name=guard_${arm} \
    --output="${RUN_DIR}/logs/guard_${arm}_%j.out" --error="${RUN_DIR}/logs/guard_${arm}_%j.err" \
    "${GUARD}" "${pipeline}" "${exp}" "${RUN_DIR}" "${arm}")

  {
    echo "--- ${arm} ---"
    echo "exp=${exp} loss_scale=${loss_scale}"
    echo "train=${train_jid} partition=${TRAIN_PARTITION} gres=${TRAIN_GRES}"
    echo "eval_launcher=${launcher_jid} dependency=afterok:${train_jid} pipeline_file=${pipeline}"
    echo "eval_guard=${guard_jid} dependency=afterok:${launcher_jid}"
  } | tee -a "${manifest}"
done
echo "manifest: ${manifest}"
