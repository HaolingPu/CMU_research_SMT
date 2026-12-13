#!/usr/bin/env bash
#SBATCH --job-name=q36_east_low_prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --requeue
#SBATCH --time=12:00:00

set -euo pipefail
: "${CODE_DIR:?}" "${FINAL_ROOT:?}" "${POOL_MANIFEST:?}"
: "${AUDIO_ROOT:?}" "${OUTPUT_MANIFEST:?}" "${BUILD_REPORT:?}"
PYTHON=${PYTHON:-/home/haolingp/miniconda3/envs/SMT/bin/python}
"${PYTHON}" "${CODE_DIR}/build_east_lowonly_manifest.py" \
  --final-root "${FINAL_ROOT}" --pool-manifest "${POOL_MANIFEST}" \
  --audio-root "${AUDIO_ROOT}" --output "${OUTPUT_MANIFEST}" \
  --report "${BUILD_REPORT}" --sample-size 12500 --seed 42 \
  --workers "${SLURM_CPUS_PER_TASK:-8}"
