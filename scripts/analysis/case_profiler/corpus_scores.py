#!/usr/bin/env python3
"""One uniform corpus-level scoring of every zh checkpoint.

For each export x test set x chunk size: corpus BLEU (sacrebleu, zh tokenizer) and corpus chrF, with the reference
and the hypothesis both NFKC-normalized, scored against the canonical reference file so every system faces exactly the
same references. XCOMET and LongYAAL (CU) are carried over from the eval's own scores.tsv. Also reports the BLEU already
stored in segmentation_output/ and segmentation_output_nfkc/ so pre-fix and post-fix files can be told apart.
"""
import os, json, unicodedata, sys, time
from sacrebleu.metrics import BLEU, CHRF

ROOT = "/data/user_data/haolingp/ckpts/infinisst-omni"
OUT = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/corpus_scores.tsv"
SEGS = (960, 1920, 2880, 3840)
REFS = {"acl_6060": "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.zh.txt",
        "simul_tst_common": "/data/user_data/haolingp/datasets/simul_tst_common/tst.zh"}
nf = lambda s: unicodedata.normalize("NFKC", s)
bleu = BLEU(tokenize="zh")
chrf = CHRF()
refs = {t: [nf(x) for x in open(p, encoding="utf-8").read().splitlines()] for t, p in REFS.items()}

def scores_tsv(path):
    if not os.path.isfile(path):
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 2 and parts[0] != "metric":
            out[parts[0]] = parts[1]
    return out

rows = []
exports = []
for exp in sorted(os.listdir(ROOT)):
    if not exp.startswith("gigaspeech-zh-"):
        continue
    d = os.path.join(ROOT, exp)
    for hf in sorted(os.listdir(d)):
        if hf.endswith("-hf") and os.path.isdir(os.path.join(d, hf, "evaluation")):
            exports.append((exp, hf))
print(f"{len(exports)} zh exports with evaluation dirs", flush=True)

t0 = time.time()
for exp, hf in exports:
    for test in REFS:
        ref = refs[test]
        for seg in SEGS:
            base = os.path.join(ROOT, exp, hf, "evaluation", test, "en-zh", f"seg{seg}")
            resegd = os.path.join(base, "segmentation_output", "instances.resegmented.jsonl")
            if not os.path.isfile(resegd) or os.path.getsize(resegd) == 0:
                continue
            try:
                recs = [json.loads(l) for l in open(resegd, encoding="utf-8") if l.strip()]
            except Exception as e:
                print(f"[skip] {exp}/{hf} {test} seg{seg}: unreadable ({e})", flush=True)
                continue
            if len(recs) != len(ref):
                print(f"[skip] {exp}/{hf} {test} seg{seg}: {len(recs)} rows, reference has {len(ref)}", flush=True)
                continue
            hyps = [nf(r["prediction"]) for r in recs]
            same = sum(1 for i, r in enumerate(recs) if nf(r["reference"]).replace(" ", "") == ref[i].replace(" ", ""))
            b = bleu.corpus_score(hyps, [ref])
            c = chrf.corpus_score(hyps, [ref])
            orig = scores_tsv(os.path.join(base, "segmentation_output", "scores.tsv"))
            nfkc = scores_tsv(os.path.join(base, "segmentation_output_nfkc", "scores.tsv"))
            rows.append({
                "export": f"{exp}/{hf}", "test_set": test, "chunk_ms": seg, "sentences": len(ref),
                "corpus_BLEU": round(b.score, 2), "corpus_chrF": round(c.score, 2),
                "BP": round(b.bp, 3), "len_ratio": round(b.sys_len / b.ref_len, 3),
                "XCOMET": orig.get("COMET", ""), "LongYAAL_CU": (round(float(orig["LongYAAL (CU)"]), 1) if "LongYAAL (CU)" in orig else ""),
                "BLEU_in_segmentation_output": orig.get("BLEU", ""), "BLEU_in_segmentation_output_nfkc": nfkc.get("BLEU", ""),
                "ref_rows_matching_canonical": f"{100*same/len(ref):.1f}%",
            })
    print(f"  {exp}/{hf}: {len([r for r in rows if r['export']==f'{exp}/{hf}'])} cells  ({time.time()-t0:.0f}s)", flush=True)

cols = list(rows[0].keys())
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(str(r[c]) for c in cols) + "\n")
print(f"\nwrote {OUT}: {len(rows)} rows over {len(set(r['export'] for r in rows))} exports in {time.time()-t0:.0f}s", flush=True)

# consistency check: does the uniform recomputation agree with what the eval stored?
import statistics
diffs_post, diffs_pre = [], []
for r in rows:
    if r["BLEU_in_segmentation_output_nfkc"]:
        diffs_pre.append(abs(r["corpus_BLEU"] - float(r["BLEU_in_segmentation_output_nfkc"])))
    elif r["BLEU_in_segmentation_output"]:
        diffs_post.append(abs(r["corpus_BLEU"] - float(r["BLEU_in_segmentation_output"])))
if diffs_post:
    print(f"agreement with post-fix stored BLEU (no _nfkc folder): n={len(diffs_post)} max |diff| {max(diffs_post):.3f} median {statistics.median(diffs_post):.3f}")
if diffs_pre:
    print(f"agreement with the _nfkc re-score:                      n={len(diffs_pre)} max |diff| {max(diffs_pre):.3f} median {statistics.median(diffs_pre):.3f}")
