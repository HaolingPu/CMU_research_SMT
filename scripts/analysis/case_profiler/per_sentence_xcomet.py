#!/usr/bin/env python3
"""Per-sentence XCOMET-XL for the key systems, with the error spans XCOMET predicts.

The eval computes these per segment and keeps only the system average; this recovers the segment scores so the
BLEU-vs-XCOMET disagreement can be examined sentence by sentence. Averaging the segment scores must reproduce the
XCOMET already stored in scores.tsv, which is the validation check.
"""
import json, os, unicodedata, sys, time

ROOT = "/data/user_data/haolingp/ckpts/infinisst-omni"
OUT = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/xcomet_per_sentence"
SYSTEMS = [
    ("v5_w02", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf"),
    ("v4_w02", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2/v0-20260913-234138-hf"),
    ("hibiki_w02", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf"),
    ("wordalign_w02", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf"),
    ("smc_w02", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf"),
    ("east_w02", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf"),
]
TESTS = {
    "simul_tst_common": ("/data/user_data/haolingp/datasets/simul_tst_common/tst.en",
                         "/data/user_data/haolingp/datasets/simul_tst_common/tst.zh"),
    "acl_6060": ("/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.en.txt",
                 "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.zh.txt"),
}
# Every job computes every chunk size whose output is still missing (existing files are skipped), so whichever queued
# job starts first finishes the whole set. The argument is kept for the submit scripts but no longer narrows the work.
SEGS = [960, 1920, 2880, 3840]
nf = lambda s: unicodedata.normalize("NFKC", s)

from comet import download_model, load_from_checkpoint
print("loading Unbabel/XCOMET-XL", flush=True)
model = load_from_checkpoint(download_model("Unbabel/XCOMET-XL"))
print("loaded", flush=True)
os.makedirs(OUT, exist_ok=True)

for test, (src_path, ref_path) in TESTS.items():
    srcs = open(src_path, encoding="utf-8").read().splitlines()
    refs = [nf(x) for x in open(ref_path, encoding="utf-8").read().splitlines()]
    for seg in SEGS:
        for key, export in SYSTEMS:
            out_path = f"{OUT}/{test}_{seg}_{key}.json"
            if os.path.exists(out_path):
                print(f"[skip] {out_path} exists", flush=True)
                continue
            resegd = f"{ROOT}/{export}/evaluation/{test}/en-zh/seg{seg}/segmentation_output/instances.resegmented.jsonl"
            if not os.path.isfile(resegd):
                print(f"[skip] no output: {key} {test} seg{seg}", flush=True)
                continue
            recs = [json.loads(l) for l in open(resegd, encoding="utf-8") if l.strip()]
            if len(recs) != len(refs):
                print(f"[skip] {key} {test} seg{seg}: {len(recs)} rows vs {len(refs)} refs", flush=True)
                continue
            data = [{"src": srcs[i], "mt": nf(r["prediction"]), "ref": refs[i]} for i, r in enumerate(recs)]
            t0 = time.time()
            pred = model.predict(data, batch_size=16, gpus=1, progress_bar=False)
            spans = getattr(pred, "metadata", None)
            spans = getattr(spans, "error_spans", None) if spans is not None else None
            payload = {"test": test, "seg": seg, "system": key, "export": export,
                       "system_score": float(pred.system_score), "scores": [float(x) for x in pred.scores],
                       "error_spans": spans if spans is not None else []}
            tmp_path = out_path + f".tmp{os.getpid()}"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, out_path)
            print(f"[ok] {key} {test} seg{seg}: system {pred.system_score:.4f}, {len(pred.scores)} segments, "
                  f"spans {'yes' if spans else 'no'}, {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
