#!/usr/bin/env python3
import json, unicodedata
from collections import Counter
try:
    import jieba; jieba.setLogLevel(60); cut = lambda s: [w for w in jieba.cut(s) if w.strip()]
except Exception:
    cut = None
DATA = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/case_profiler_data"
def load(test, seg):
    t = open(f"{DATA}/{test}_{seg}.js", encoding="utf-8").read()
    return json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";"))
def is_punct(c): return unicodedata.category(c).startswith("P")
def words(s): return [w for w in (cut(s) if cut else list(s)) if not all(is_punct(c) or c.isspace() for c in w)]

d = load("simul_tst_common", 1920); n = d["n"]; refs = d["ref"]
SYS = {"v5_w02": "Consensus v5", "hibiki_w02": "Hibiki", "wordalign_w02": "Word-align"}
ref_c = Counter(w for r in refs for w in words(r))
print("jieba available:", cut is not None, "| reference word tokens:", sum(ref_c.values()))
freq = {k: Counter(w for h in d["hyp"][k] for w in words(h)) for k in SYS}
ref_tot = sum(ref_c.values())
for k, name in SYS.items():
    tot = sum(freq[k].values()); f = freq[k]
    # per-1000-token rates; words overused vs reference (>=25 occurrences) and reference words this system underuses
    over = sorted(((f[w] / tot - ref_c[w] / ref_tot) * 1000, w) for w in f if f[w] >= 25)
    under = sorted(((ref_c[w] / ref_tot - f[w] / tot) * 1000, w) for w in ref_c if ref_c[w] >= 25)
    print(f"\n== {name}: words used MORE than the reference (per 1000 tokens: system / reference)")
    print("   " + "  ".join(f"{w}({f[w]/tot*1000:.1f}/{ref_c[w]/ref_tot*1000:.1f})" for _, w in over[::-1][:18]))
    print(f"== {name}: reference words used LESS (reference / system)")
    print("   " + "  ".join(f"{w}({ref_c[w]/ref_tot*1000:.1f}/{f[w]/tot*1000:.1f})" for _, w in under[::-1][:18]))
    # how much of the reference vocabulary is covered, by word (type) frequency band
    for lo, hi, lab in ((1, 2, "rare (1-2 in refs)"), (3, 20, "mid (3-20)"), (21, 10**9, "common (>20)")):
        band = [w for w in ref_c if lo <= ref_c[w] <= hi]; tok = sum(ref_c[w] for w in band)
        hit = sum(min(ref_c[w], f[w]) for w in band)
        print(f"   reference-word recall, {lab}: {100*hit/max(1,tok):.1f}%")

print("\n== examples: same content, different wording (length ratio 0.85-1.15 for all three, Hibiki char recall >= 60%, v5 sBLEU - Hibiki sBLEU >= 35)")
def chars(s): return [c for c in s if not is_punct(c) and not c.isspace()]
picked = 0
order = sorted(range(n), key=lambda i: -(d["bleu"]["v5_w02"][i] - d["bleu"]["hibiki_w02"][i]))
for i in order:
    r = refs[i]; ok = True
    for k in SYS:
        h = d["hyp"][k][i]; ok &= (len(r) >= 12 and 0.85 <= len(h) / max(1, len(r)) <= 1.15)
    if not ok: continue
    hc, rc = Counter(chars(d["hyp"]["hibiki_w02"][i])), Counter(chars(r))
    if sum((hc & rc).values()) / max(1, sum(rc.values())) < 0.6: continue
    if d["bleu"]["v5_w02"][i] - d["bleu"]["hibiki_w02"][i] < 35: continue
    print(f"\n#{i}  {d['src'][i]}")
    print(f"   ref        {r}")
    for k, name in SYS.items():
        print(f"   {name:12s} {d['hyp'][k][i]}   (chrF {d['chrf'][k][i]}, sBLEU {d['bleu'][k][i]})")
    picked += 1
    if picked >= 6: break
