#!/usr/bin/env python3
"""Merge per-sentence XCOMET (with reference), reference-free XCOMET, the XCOMET error spans and whole-test-set corpus
BLEU into the profiler's data files, and drop sentence BLEU. Re-run whenever more XCOMET files arrive."""
import csv, json, os
SEV = {"minor": 1, "major": 2, "critical": 3}
EXPORT = {"v5_w02": "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2",
          "v5_w05": "gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.5",
          "v4_w02": "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.2",
          "v4_w05": "gigaspeech-zh-consensus-v3json-boundary-q38-gemma-q36-strict-35k-20260908-s-bsz4-empty_turn_end_w0.5",
          "hibiki_w02": "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.2", "hibiki_w05": "gigaspeech-zh-hibiki-s-bsz4-empty_turn_end_w0.5",
          "wordalign_w02": "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.2", "wordalign_w05": "gigaspeech-zh-s_origin-bsz4-empty_turn_end_w0.5",
          "smc_w02": "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.2", "smc_w05": "gigaspeech-zh-Simul-MuST-C-fixed-v2-s_origin-bsz4-empty_turn_end_w0.5",
          "east_w02": "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.2", "east_w05": "gigaspeech-zh-EAST-even-s-bsz4-empty_turn_end_w0.5"}
corpus = {}
for r in csv.DictReader(open("corpus_scores.tsv", encoding="utf-8"), delimiter="\t"):
    corpus[(r["export"].split("/")[0], r["test_set"], r["chunk_ms"])] = (float(r["corpus_BLEU"]), float(r["corpus_chrF"]), r["XCOMET"])
for fn in sorted(os.listdir("data")):
    if not fn.endswith(".js"): continue
    raw = open(f"data/{fn}", encoding="utf-8").read()
    head, body = raw.split("]=", 1)
    d = json.loads(body.rstrip().rstrip(";"))
    test, seg = d["test"], d["seg"]
    d.pop("bleu", None)
    d["xcomet"], d["qe"], d["spans"], d["corpus"] = {}, {}, {}, {}
    dropped = 0
    for s in d["systems"]:
        k = s["key"]
        c = corpus.get((EXPORT[k], test, str(seg)))
        if c: d["corpus"][k] = {"bleu": c[0], "chrf": c[1], "xcomet": float(c[2]) if c[2] else None}
        p = f"xcomet/{test}_{seg}_{k}.json"
        if os.path.exists(p):
            x = json.load(open(p, encoding="utf-8"))
            d["xcomet"][k] = [round(v, 4) for v in x["scores"]]
            spans = []
            for i, sp in enumerate(x["error_spans"]):
                keep = []
                for e in sp:
                    if e.get("text") and d["hyp"][k][i][e["start"]:e["end"]] == e["text"]:
                        keep.append([e["start"], e["end"], SEV.get(e.get("severity"), 1)])
                    else:
                        dropped += 1
                spans.append(keep)
            d["spans"][k] = spans
        q = f"xcomet_qe/{test}_{seg}_{k}.json"
        if os.path.exists(q):
            d["qe"][k] = [round(v, 4) for v in json.load(open(q, encoding="utf-8"))["scores"]]
    open(f"data/{fn}", "w", encoding="utf-8").write(head + "]=" + json.dumps(d, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{fn:28s} xcomet {len(d['xcomet']):2d} systems, reference-free {len(d['qe']):2d}, corpus {len(d['corpus']):2d}, spans dropped {dropped}, {os.path.getsize('data/'+fn)/1e6:.2f} MB")
