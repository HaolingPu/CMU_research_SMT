#!/usr/bin/env bash
#SBATCH --job-name=browse
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /home/haolingp/slurm_logs/browse_%j.out
#SBATCH -e /home/haolingp/slurm_logs/browse_%j.err
#
# A long-lived, CPU-only holding job whose whole purpose is to give you a shell on a
# compute node, because /data is mounted there and NOT on the login node.
#
# Deliberately asks for no GPU: a GPU here would count against the 24-card preempt_qos
# budget and sit idle while real work queues behind it.
#
# Submit:   sbatch scripts/utils/browse_node.sbatch
# Find it:  cat ~/browse_node.txt        (or: squeue -u $USER -n browse)
# Enter:    ssh $(cut -d' ' -f1 ~/browse_node.txt)
#
# On preempt this job can be evicted; --requeue brings it back, but on a DIFFERENT
# node, and any shell you had open dies with it. ~/browse_node.txt is rewritten on
# every start, so re-read it rather than remembering the hostname.

STAMP=$(date "+%F %T")
echo "$(hostname) jobid=${SLURM_JOB_ID} started=${STAMP} ends=$(date -d '+2 days' '+%F %T')" > /home/haolingp/browse_node.txt
echo "[${STAMP}] browse node up on $(hostname) as job ${SLURM_JOB_ID}"
echo "  /data visible: $(ls -d /data >/dev/null 2>&1 && echo yes || echo NO)"
echo "  enter with:    ssh $(hostname)"

# Sleep in short hops so the log shows the job is alive and a `scancel` lands promptly.
END=$(( $(date +%s) + 2*24*3600 - 120 ))
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 300
done
echo "[$(date '+%F %T')] browse node exiting cleanly"
