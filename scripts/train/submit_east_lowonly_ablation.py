#!/usr/bin/env python3
"""Submit a separately staged EAST-low-only ablation without altering old jobs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


TRAIN_SHA256 = "7bc6668c1522612b69ebbec7860c4544b3bc768c15e65f1f61dacc6c3d1dc9aa"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--exclude", required=True)
    parser.add_argument("--pilot-job", required=True)
    parser.add_argument("--prior-eval-gate", required=True)
    parser.add_argument("--allowed-existing-gpu-jobs", required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.variant):
        parser.error("variant must be a path-safe identifier")
    for job in (args.pilot_job, args.prior_eval_gate):
        if not job.isdigit():
            parser.error("dependency IDs must be numeric")
    root = args.run_root.resolve()
    code = root / "code/scripts"
    train = code / "train/train_consensus_s.sh"
    if hashlib.sha256(train.read_bytes()).hexdigest() != TRAIN_SHA256:
        raise RuntimeError("Frozen training script checksum mismatch")
    source = Path("/data/user_data/haolingp/data_synthesis/outputs/gigaspeech/"
                  "qwen36_teacher_ablation/20260906-qwen36-teacher-r2/east/final_jsonl_east")
    manifests = Path("/data/group_data/li_lab/siqiouya/datasets/gigaspeech/manifests")
    audio = Path("/data/user_data/haolingp/data_synthesis/outputs/gigaspeech/east_lowonly") / args.variant
    dataset = manifests / f"train_s_zh-consensus-{args.variant}.jsonl"
    exp = f"gigaspeech-zh-consensus-{args.variant}-s-bsz4"
    manifest = root / "run_manifest.txt"
    configuration = {
        "run_root": str(root), "variant": args.variant, "experiment": exp,
        "method": "EAST-low-only-mult1to12", "sample_size": 12500, "seed": 42,
        "teacher": "/data/user_data/haolingp/models/Qwen3.6-35B-A3B-FP8",
        "metricx_threshold": 3.0, "final_root": str(source), "audio_root": str(audio),
        "dataset": str(dataset), "train_sha256": TRAIN_SHA256,
        "exclude": args.exclude, "pilot_job": args.pilot_job,
        "prior_eval_gate": args.prior_eval_gate, "evaluation_sets": ["ACL6060", "Simul-tst-COMMON"],
        "segment_ms": [960, 1920, 2880, 3840], "training_recipe_changed": False,
        "multiplier_policy": "fixed_per_utterance_uniform_1_to_12_seed42",
        "gpu_plan": "Pilot <=8 + Simul generation <=16; then new training4 + existing chain <=16; new evaluation16 waits for old evaluation gate and new training.",
    }
    print(json.dumps(configuration, indent=2), flush=True)
    if not args.submit:
        return
    if manifest.exists():
        raise RuntimeError("Manifest already exists; inspect its job IDs instead of double-submitting")
    snapshot = subprocess.check_output(
        ["squeue", "-h", "-r", "-u", "haolingp", "-o", "%i|%T|%b|%E"], text=True)
    allowed = set(args.allowed_existing_gpu_jobs.split(","))
    for line in snapshot.splitlines():
        job, state, resource, dependency = line.split("|", 3)
        if "gpu" in resource and job.split("_", 1)[0] not in allowed:
            raise RuntimeError(f"Unaccounted GPU job; re-audit capacity: {line}")
    configuration["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
    configuration["staged_sha256"] = {
        str(p.relative_to(root / "code")): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "code").rglob("*") if p.is_file() and "__pycache__" not in p.parts
    }
    with (root / "submission_configuration.json").open("x") as f:
        json.dump(configuration, f, indent=2)
    with (root / "queue_before.txt").open("x") as f:
        f.write(snapshot)
    with manifest.open("x") as f:
        for key, value in configuration.items():
            f.write(f"{key}={json.dumps(value) if isinstance(value, (dict, list)) else value}\n")
    (root / "logs").mkdir(exist_ok=True)
    jobs = []

    def submit(stage, script, environment, dependency=None, gpu=False):
        command = ["sbatch", "--parsable", "--hold", "--requeue", "--partition=preempt",
                   "--qos=" + ("preempt_qos" if gpu else "preempt_cpu_qos"),
                   f"--exclude={args.exclude}", f"--job-name=east_low_{stage}",
                   f"--output={root}/logs/{stage}_%A_%a.out",
                   f"--error={root}/logs/{stage}_%A_%a.err", "--export=ALL"]
        if dependency:
            command.append(f"--dependency={dependency}")
        command.append(str(script))
        job = subprocess.check_output(command, env={**os.environ, **environment}, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch response: {job}")
        jobs.append(job)
        with manifest.open("a") as f:
            f.write(f"{stage}={job}\n{stage}_dependency={dependency or 'none'}\n")
        print(f"{stage}={job} held dependency={dependency}", flush=True)
        return job

    prep = submit("prepare", code / "train/run_build_east_lowonly.sbatch", {
        "CODE_DIR": str(code / "train"), "FINAL_ROOT": str(source),
        "POOL_MANIFEST": str(manifests / "train_xl_case_robust_asr-filtered_zh-EAST-latency2mult.jsonl"),
        "AUDIO_ROOT": str(audio), "OUTPUT_MANIFEST": str(dataset),
        "BUILD_REPORT": str(root / "manifest_build_report.json"),
    })
    training = submit("train", train, {"VARIANT_TAG": args.variant},
                      f"afterok:{prep},afterany:{args.pilot_job}", gpu=True)
    launch = submit("eval_launcher", code / "infer/run_infer_after_train_generic.sbatch", {
        "EXP": exp, "RUN_SIMULTST": "1", "CHILD_PARTITION": "preempt",
        "CHILD_GPU_QOS": "preempt_qos", "CHILD_EXCLUDE_ENCODED": args.exclude.replace(",", ";"),
        "CKPTS_FILE": str(root / "ckpts.txt"), "CKPTS_SIMULTST_FILE": str(root / "ckpts_simultst.txt"),
        "PIPELINE_MANIFEST": str(manifest),
    }, f"afterok:{training}:{args.prior_eval_gate}")
    submit("eval_gate", code / "infer/wait_for_manifest_evaluations.sbatch",
           {"PIPELINE_MANIFEST": str(manifest)}, f"afterany:{launch}")
    # No job can run before every stage ID has been durably recorded.
    for job in reversed(jobs):
        subprocess.run(["scontrol", "release", job], check=True)
    with manifest.open("a") as f:
        f.write("initial_chain_released=true\n")
    print("Released the recorded dependency chain", flush=True)


if __name__ == "__main__":
    main()
