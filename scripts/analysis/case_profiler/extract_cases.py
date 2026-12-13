#!/usr/bin/env python3
"""Per-sentence case data for the case profiler: source, reference, every system's hypothesis, sentence chrF / BLEU
(both sides NFKC, zh tokenizer, matching the fixed corpus scoring) and an approximate per-sentence LAAL from emission_cu."""
import ast, json, os, re, sys, time, unicodedata
from sacrebleu.metrics import BLEU, CHRF

ROOT = "/data/user_data/haolingp/ckpts/infinisst-omni"
OUT = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/case_profiler_data"
SEGS = (960, 1920, 2880, 3840)
SYSTEMS = [
    ("v5_w02", "Consensus v5", "w0.2", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729-hf"),
    ("v5_w05", "Consensus v5", "w0.5", "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.5/v0-20260913-224726-hf"),
    ("v4_w02", "Consensus v4", "w0.2", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2/v0-20260913-234138-hf"),
    ("v4_w05", "Consensus v4", "w0.5", "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.5/v0-20260910-042255-hf"),
    ("hibiki_w02", "Hibiki", "w0.2", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2/v0-20260914-130309-hf"),
    ("hibiki_w05", "Hibiki", "w0.5", "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.5/v0-20260910-030435-hf"),
    ("wordalign_w02", "Word-align", "w0.2", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2/v0-20260915-091217-hf"),
    ("wordalign_w05", "Word-align", "w0.5", "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.5/v1-20260915-235838-hf"),
    ("smc_w02", "Simul-MuST-C", "w0.2", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2/v0-20260914-135918-hf"),
    ("smc_w05", "Simul-MuST-C", "w0.5", "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.5/v0-20260910-070836-hf"),
    ("east_w02", "EAST-even", "w0.2", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2/v0-20260914-130613-hf"),
    ("east_w05", "EAST-even", "w0.5", "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.5/v0-20260910-063020-hf"),
]
TESTS = {
    "acl_6060": ("ACL 60/60 dev",
                 "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.en.txt",
                 "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.zh.txt",
                 "/data/group_data/li_lab/siqiouya/datasets/acl_6060/dev.yaml"),
    "simul_tst_common": ("Simul-tst COMMON",
                         "/data/user_data/haolingp/datasets/simul_tst_common/tst.en",
                         "/data/user_data/haolingp/datasets/simul_tst_common/tst.zh",
                         "/data/user_data/haolingp/datasets/simul_tst_common/tst.yaml"),
}
chrf_metric = CHRF()
bleu_metric = BLEU(tokenize="zh", effective_order=True)


def nfkc(text):
    return unicodedata.normalize("NFKC", text)


def approx_laal(emissions, source_ms, ref_len):
    n = len(emissions)
    if n == 0 or source_ms <= 0:
        return None
    denom = max(n, ref_len)
    tau = n
    for i, e in enumerate(emissions):
        if e >= source_ms:
            tau = i + 1
            break
    return sum(emissions[i] - i * source_ms / denom for i in range(tau)) / tau


def wav_names(yaml_path):
    names = []
    for line in open(yaml_path, encoding="utf-8"):
        m = re.search(r"wav:\s*([^\s,}\]]+)", line)
        if m:
            names.append(m.group(1))
    docs = []
    for name in names:
        if not docs or docs[-1] != name:
            docs.append(name)
    return names, docs


os.makedirs(OUT, exist_ok=True)
for test_key, (label, en_path, zh_path, yaml_path) in TESTS.items():
    src_lines = open(en_path, encoding="utf-8").read().splitlines()
    ref_lines = open(zh_path, encoding="utf-8").read().splitlines()
    per_line_wav, docs = wav_names(yaml_path)
    assert len(src_lines) == len(ref_lines) == len(per_line_wav), (len(src_lines), len(ref_lines), len(per_line_wav))
    n = len(src_lines)
    refs_norm = [nfkc(r) for r in ref_lines]
    for seg in SEGS:
        t0 = time.time()
        data = {"test": test_key, "label": label, "seg": seg, "n": n, "docs": docs,
                "src": src_lines, "ref": refs_norm, "src_ms": [None] * n, "doc": [None] * n, "sid": [None] * n,
                "systems": [], "hyp": {}, "chrf": {}, "bleu": {}, "laal": {}}
        for key, family, weight, export in SYSTEMS:
            path = f"{ROOT}/{export}/evaluation/{test_key}/en-zh/seg{seg}/segmentation_output/instances.resegmented.jsonl"
            if not os.path.exists(path):
                print(f"[skip] {key} {test_key} seg{seg}: no resegmented output", flush=True)
                continue
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            if len(rows) != n:
                print(f"[skip] {key} {test_key} seg{seg}: {len(rows)} rows, expected {n}", flush=True)
                continue
            mism = sum(1 for i, r in enumerate(rows) if int(r["index"]) != i or nfkc(r["reference"]) != refs_norm[i])
            if mism:
                print(f"[warn] {key} {test_key} seg{seg}: {mism} rows with index/reference mismatch", flush=True)
            hyps, chrfs, bleus, laals = [], [], [], []
            for i, r in enumerate(rows):
                hyp = nfkc(r["prediction"])
                hyps.append(hyp)
                chrfs.append(round(chrf_metric.sentence_score(hyp, [refs_norm[i]]).score, 1))
                bleus.append(round(bleu_metric.sentence_score(hyp, [refs_norm[i]]).score, 1))
                try:
                    emis = ast.literal_eval(r["emission_cu"]) if isinstance(r["emission_cu"], str) else list(r["emission_cu"])
                except Exception:
                    emis = []
                la = approx_laal([float(x) for x in emis], float(r["source_length"]), len(refs_norm[i]))
                laals.append(None if la is None else int(round(la)))
                if data["src_ms"][i] is None:
                    data["src_ms"][i] = int(round(float(r["source_length"])))
                    data["doc"][i] = int(r["docid"])
                    data["sid"][i] = int(r["segid"])
            data["systems"].append({"key": key, "family": family, "weight": weight, "export": export})
            data["hyp"][key] = hyps; data["chrf"][key] = chrfs; data["bleu"][key] = bleus; data["laal"][key] = laals
            print(f"[ok] {key} {test_key} seg{seg} mean chrF {sum(chrfs)/n:.2f} mean sBLEU {sum(bleus)/n:.2f}", flush=True)
        out_path = f"{OUT}/{test_key}_{seg}.js"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("window.CASEDATA=window.CASEDATA||{};window.CASEDATA[" + json.dumps(f"{test_key}/{seg}") + "]=")
            f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            f.write(";\n")
        print(f"[wrote] {out_path} {os.path.getsize(out_path)/1e6:.2f} MB in {time.time()-t0:.0f}s", flush=True)
print("ALL DONE", flush=True)
