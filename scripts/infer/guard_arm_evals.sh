#!/usr/bin/env bash
# Runs right after run_infer_after_train_generic.sbatch for one arm: holds that arm's ACL 6060 and Simul-tst-COMMON
# evals and queues verify_release_simultst.sh, so each eval is released only once every segment's instances.log holds
# all talks (5 ACL, 27 Simul-tst). Generalized from /home/haolingp/refactor_check_20260913/guard_arm_evals.sh, which
# hardcoded a "_w02" suffix into job and log names.
# Usage: guard_arm_evals.sh <arm pipeline file> <EXP> <run dir> <arm name>
set -eu
pipeline_file=$1; exp=$2; run_dir=$3; arm=$4
verify=/home/haolingp/CMU_research_SMT/scripts/infer/verify_release_simultst.sh
hf=$(basename "$(ls -td /data/user_data/haolingp/ckpts/infinisst-omni/${exp}/v*-hf | head -1)")
infer_jid=$(grep '^infer=' "${pipeline_file}" | tail -1 | cut -d= -f2)
eval_jid=$(grep '^comet_eval=' "${pipeline_file}" | tail -1 | cut -d= -f2)
tst_infer_jid=$(grep '^simultst_infer=' "${pipeline_file}" | tail -1 | cut -d= -f2)
tst_eval_jid=$(grep '^simultst_eval=' "${pipeline_file}" | tail -1 | cut -d= -f2)
scontrol hold "${eval_jid}" "${tst_eval_jid}"
verify_args=(--parsable --kill-on-invalid-dep=yes --partition=preempt --qos=preempt_cpu_qos --requeue --cpus-per-task=1 --mem=2G --time=00:15:00)
acl_verify_jid=$(sbatch "${verify_args[@]}" --dependency=afterok:${infer_jid} --job-name=verify_acl_${arm} \
  --output=${run_dir}/logs/verify_acl_${arm}_%j.out \
  "${verify}" "${exp}/${hf}" acl_6060 5 "${eval_jid}")
tst_verify_jid=$(sbatch "${verify_args[@]}" --dependency=afterok:${tst_infer_jid} --job-name=verify_simultst_${arm} \
  --output=${run_dir}/logs/verify_simultst_${arm}_%j.out \
  "${verify}" "${exp}/${hf}" simul_tst_common 27 "${tst_eval_jid}")
{
  echo "guard_held_evals=${eval_jid},${tst_eval_jid} hf=${hf}"
  echo "verify_acl=${acl_verify_jid} dependency=afterok:${infer_jid}"
  echo "verify_simultst=${tst_verify_jid} dependency=afterok:${tst_infer_jid}"
} >> "${pipeline_file}"
echo "held ${eval_jid} ${tst_eval_jid}; verify jobs ${acl_verify_jid} ${tst_verify_jid}"
