#!/usr/bin/env bash
# Release a held SimulEval eval only when every segment's instances.log holds exactly the expected distinct instances.
# Copied verbatim from /home/haolingp/refactor_check_20260913/verify_release_simultst.sh (used by the 2026-09-14 w0.2 retrains).
# Usage: verify_release_simultst.sh <EXP>/<HF export> <test-set dir> <expected instances> <eval job id>
set -u
exp=$1; test_set=$2; expected=$3; eval_jid=$4
complete=1
for seg in 960 1920 2880 3840; do
  log=/data/user_data/haolingp/ckpts/infinisst-omni/${exp}/evaluation/${test_set}/en-zh/seg${seg}/instances.log
  counts=$(python3 - "${log}" <<'PY'
import json, os, sys
path = sys.argv[1]
if not os.path.exists(path):
    print("0 0")
else:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    print(len(rows), len({row.get("index", i) for i, row in enumerate(rows)}))
PY
)
  read -r lines distinct <<< "${counts}"
  echo "seg${seg}: lines=${lines} distinct=${distinct} expected=${expected}"
  if [[ ${lines} -ne ${expected} || ${distinct} -ne ${expected} ]]; then
    complete=0
  fi
done
if [[ ${complete} -eq 1 ]]; then
  scontrol release "${eval_jid}" && echo "released eval ${eval_jid}"
else
  echo "INCOMPLETE: eval ${eval_jid} stays held"
  exit 1
fi
