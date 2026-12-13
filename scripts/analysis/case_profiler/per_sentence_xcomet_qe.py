#!/usr/bin/env python3
"""Reference-free XCOMET-XL: judge each hypothesis against the English source alone.

Same model and same sentences as the reference-based run, with the reference withheld. If the systems still tie here,
reference style is fully excluded as an explanation for the equal adequacy scores.
"""
import json, os, unicodedata, sys, time

ROOT = "/data/user_data/haolingp/ckpts/infinisst-omni"
OUT = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/xcomet_qe_per_sentence"
SYSTEMS = [
    ("v5_w02", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf"),
    ("v4_w02", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2/v0-20260913-234138-hf"),
    ("hibiki_w02", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf"),
    ("wordalign_w02", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf"),
    ("smc_w02", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf"),
    ("east_w02", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf"),
]
TESTS = {
    "simul_tst_common": "/data/user_data/haolingp/datasets/simul_tst_common/tst.en",
    "acl_6060": "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.en.txt",
}
SEGS = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1920"])]
nf = lambda s: unicodedata.normalize("NFKC", s)

from comet import download_model, load_from_checkpoint
print("loading Unbabel/XCOMET-XL for reference-free scoring", flush=True)
model = load_from_checkpoint(download_model("Unbabel/XCOMET-XL"))
print("loaded", flush=True)
os.makedirs(OUT, exist_ok=True)

for test, src_path in TESTS.items():
    srcs = open(src_path, encoding="utf-8").read().splitlines()
    for seg in SEGS:
        for key, export in SYSTEMS:
            out_path = f"{OUT}/{test}_{seg}_{key}.json"
            if os.path.exists(out_path):
                print(f"[skip] {out_path} exists", flush=True)
                continue
            resegd = f"{ROOT}/{export}/evaluation/{test}/en-zh/seg{seg}/segmentation_output/instances.resegmented.jsonl"
            recs = [json.loads(l) for l in open(resegd, encoding="utf-8") if l.strip()]
            if len(recs) != len(srcs):
                print(f"[skip] {key} {test} seg{seg}: {len(recs)} rows vs {len(srcs)} sources", flush=True)
                continue
            data = [{"src": srcs[i], "mt": nf(r["prediction"])} for i, r in enumerate(recs)]
            t0 = time.time()
            pred = model.predict(data, batch_size=16, gpus=1, progress_bar=False)
            spans = getattr(getattr(pred, "metadata", None), "error_spans", None)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"test": test, "seg": seg, "system": key, "export": export, "mode": "reference-free",
                           "system_score": float(pred.system_score), "scores": [float(v) for v in pred.scores],
                           "error_spans": spans if spans is not None else []}, f, ensure_ascii=False)
            print(f"[ok] {key} {test} seg{seg}: system {pred.system_score:.4f}, {len(pred.scores)} segments, {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
