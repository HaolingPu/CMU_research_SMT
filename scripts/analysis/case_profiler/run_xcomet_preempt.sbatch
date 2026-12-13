#!/usr/bin/env bash
#SBATCH --job-name=xcomet_per_sentence
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40S:1
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --requeue
#SBATCH --time=06:00:00
#SBATCH -o /home/haolingp/slurm_runs/wordalign_turnend_20260914/logs/xcomet_%j.out
#SBATCH -e /home/haolingp/slurm_runs/wordalign_turnend_20260914/logs/xcomet_%j.err
set -e
source /home/haolingp/miniconda3/etc/profile.d/conda.sh
conda activate evaluation
export HF_TOKEN=$(cat /home/haolingp/.keys/huggingface 2>/dev/null || echo "")
python /home/haolingp/slurm_runs/wordalign_turnend_20260914/per_sentence_xcomet.py "${SEGS:-1920}"
