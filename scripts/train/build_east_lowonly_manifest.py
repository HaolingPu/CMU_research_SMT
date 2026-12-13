#!/usr/bin/env python3
"""Regroup filtered EAST-low trajectories into a seeded 1..12 chunk mixture."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import zlib

import numpy as np

from build_teacher_ablation_manifest import build_valid_pool, load_trajectories


BASE_SAMPLES = 15360
SAMPLE_RATE = 16000


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def publish(path, content):
    """Install a complete artifact without replacing a different existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_bytes(content)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Refusing to overwrite a different artifact: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def per_id_multiplier(utt_id, seed):
    checksum = zlib.crc32(utt_id.encode()) & 0xFFFFFFFF
    return int(np.random.default_rng(seed + checksum).integers(1, 13))


def select_low(valid, count, seed):
    keys = sorted(key for key in valid if key[1] == "low")
    if count <= 0 or len(keys) < count:
        raise ValueError(f"Need {count} unique low rows; available {len(keys)}")
    return random.Random(seed).sample(keys, count)


def validate_row(utt_id, row):
    if not re.fullmatch(r"[A-Za-z0-9]+_[0-9]+", utt_id):
        raise ValueError(f"Unsafe utterance ID: {utt_id}")
    if row.get("multiplier") != 1:
        raise ValueError(f"Expected ungrouped multiplier=1 low trajectory: {utt_id}")
    audios, messages = row["audios"], row["messages"]
    if not audios or len(messages) != 1 + 2 * len(audios):
        raise ValueError(f"Audio/message count mismatch: {utt_id}")
    if messages[0].get("role") != "system":
        raise ValueError(f"Missing historical system prompt: {utt_id}")
    targets = []
    for index in range(len(audios)):
        user, assistant = messages[1 + 2 * index:3 + 2 * index]
        if user != {"role": "user", "content": "<audio>"}:
            raise ValueError(f"Unexpected historical audio message: {utt_id}")
        if assistant.get("role") != "assistant" or not isinstance(assistant.get("content"), str):
            raise ValueError(f"Invalid target: {utt_id}")
        targets.append(assistant["content"])
    if not any(target.strip() for target in targets):
        raise ValueError(f"All-empty target: {utt_id}")
    return targets


def regroup(utt_id, original, root, seed):
    import soundfile as sf

    targets = validate_row(utt_id, original)
    multiplier = per_id_multiplier(utt_id, seed)
    output = copy.deepcopy(original)
    output["multiplier"] = multiplier
    output["audios"] = []
    output["messages"] = [copy.deepcopy(original["messages"][0])]
    directory = Path(root) / "low" / utt_id / f"multiplier_{multiplier}"
    directory.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(targets), multiplier):
        chunks = []
        for index in range(offset, min(offset + multiplier, len(targets))):
            source = original["audios"][index]
            info = sf.info(source)
            if (info.samplerate != SAMPLE_RATE or info.channels != 1
                    or info.subtype != "PCM_16" or not 0 < info.frames <= BASE_SAMPLES
                    or (index < len(targets) - 1 and info.frames != BASE_SAMPLES)):
                raise ValueError(f"Unexpected original audio format or base chunk size: {source}")
            audio, sr = sf.read(source, dtype="int16")
            if sr != SAMPLE_RATE or len(audio) != info.frames:
                raise ValueError(f"Short audio read: {source}")
            chunks.append(audio)
        waveform = np.concatenate(chunks)
        path = directory / f"{offset // multiplier}.wav"
        if not path.exists():
            temporary = path.with_suffix(".tmp.wav")
            sf.write(temporary, waveform, SAMPLE_RATE, subtype="PCM_16")
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
            finally:
                temporary.unlink(missing_ok=True)
        actual, sr = sf.read(path, dtype="int16")
        if sr != SAMPLE_RATE or not np.array_equal(actual, waveform):
            raise ValueError(f"Existing/created audio does not match the original waveform: {path}")
        output["audios"].append(str(path))
        output["messages"].extend([
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "".join(targets[offset:offset + multiplier])},
        ])
    if "".join(targets) != "".join(m["content"] for m in output["messages"] if m["role"] == "assistant"):
        raise AssertionError(f"Regrouping changed target text: {utt_id}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-root", required=True, type=Path)
    parser.add_argument("--pool-manifest", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=12500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    trajectories, duplicate_count = load_trajectories(args.final_root)
    if duplicate_count:
        raise ValueError(f"Duplicate filtered trajectory keys: {duplicate_count}")
    valid, rejected, pool_total = build_valid_pool(args.pool_manifest, "east-even", trajectories)
    keys = select_low(valid, args.sample_size, args.seed)
    root = args.audio_root.resolve()
    for key in keys:
        validate_row(key[0], valid[key])
        if any(Path(p).resolve().is_relative_to(root) for p in valid[key]["audios"]):
            raise ValueError("Output audio root overlaps historical inputs")
    selection_hash = hashlib.sha256(b"".join(encoded([key, valid[key]]) for key in keys)).hexdigest()
    plan = {
        "method": "EAST-low-only", "sample_size": args.sample_size, "seed": args.seed,
        "multiplier_policy": "per_id_crc32_numpy_uniform_inclusive_1_12",
        "selection_sha256": selection_hash, "selected_ids": [key[0] for key in keys],
        "pool_manifest": str(args.pool_manifest.resolve()), "pool_sha256": digest(args.pool_manifest),
        "final_root": str(args.final_root.resolve()), "audio_root": str(root),
        "output": str(args.output.resolve()), "script_sha256": digest(__file__),
    }
    plan_file = root / "selection.json"
    if root.exists() and any(root.iterdir()) and not plan_file.exists():
        raise ValueError(f"Nonempty unclaimed output root: {root}")
    publish(plan_file, encoded(plan))
    print(json.dumps({"selected": len(keys), "low_pool": sum(k[1] == "low" for k in valid),
                      "selection_sha256": selection_hash}), flush=True)
    def convert(key):
        return regroup(key[0], valid[key], root, args.seed)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(convert, keys):
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f"Validated audio and targets: {len(rows)}/{len(keys)}", flush=True)
    content = b"".join(encoded(row) for row in rows)
    publish(args.output, content)
    report = {
        **plan, "selected_ids": plan["selected_ids"], "rows": len(rows),
        "filtered_low_trajectories": sum(k[1] == "low" for k in trajectories),
        "valid_low_pool": sum(k[1] == "low" for k in valid), "historical_pool_rows": pool_total,
        "pool_rejections": dict(rejected), "output_sha256": hashlib.sha256(content).hexdigest(),
        "multipliers": dict(sorted(Counter(row["multiplier"] for row in rows).items())),
        "audio_clips": sum(len(row["audios"]) for row in rows),
        "waveforms_verified_sample_exact": True, "concatenated_targets_preserved": True,
        "final_size_verified": len(rows) == args.sample_size,
    }
    publish(args.report, encoded(report))
    print(json.dumps({key: value for key, value in report.items() if key != "selected_ids"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
