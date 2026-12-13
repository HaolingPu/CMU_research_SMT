#!/usr/bin/env python3
"""Does the consensus BLEU lead depend on the reference style? Score whole talks against the monotonic Simul-tst COMMON
references and against the original offline MuST-C tst-COMMON references, and split the monotonic set into interpreter-corrected
vs raw GPT-4o lines."""
import json, re, unicodedata
from collections import Counter
from sacrebleu.metrics import BLEU
DATA = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/case_profiler_data"
S = "/data/user_data/haolingp/datasets/simul_tst_common"
M = "/data/group_data/li_lab/siqiouya/datasets/must-c/v2.0/en-zh/data/tst-COMMON/txt"
SYS = {"v5_w02": "Consensus v5", "v4_w02": "Consensus v4", "hibiki_w02": "Hibiki", "wordalign_w02": "Word-align", "smc_w02": "Simul-MuST-C", "east_w02": "EAST-even"}
nf = lambda s: unicodedata.normalize("NFKC", s)
bleu = BLEU(tokenize="zh")
def is_punct(c): return unicodedata.category(c).startswith("P")
def chars(s): return [c for c in s if not is_punct(c) and not c.isspace()]
def wavs(yaml_path):
    return [re.search(r"wav:\s*([^\s,}\]]+)", l).group(1) for l in open(yaml_path, encoding="utf-8") if "wav:" in l]
def load(test, seg):
    t = open(f"{DATA}/{test}_{seg}.js", encoding="utf-8").read()
    return json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";"))

mono = [nf(x) for x in open(f"{S}/tst.zh", encoding="utf-8").read().splitlines()]
unpatched = [nf(x) for x in open(f"{S}/tst.unpatched.zh", encoding="utf-8").read().splitlines()]
orig = [nf(x) for x in open(f"{M}/tst-COMMON.zh", encoding="utf-8").read().splitlines()]
w_ours, w_orig = wavs(f"{S}/tst.yaml"), wavs(f"{M}/tst-COMMON.yaml")
assert len(w_ours) == len(mono) == len(unpatched) and len(w_orig) == len(orig)
talks = []
for w in w_ours:
    if not talks or talks[-1] != w: talks.append(w)
assert set(talks) == set(w_orig), (set(talks) ^ set(w_orig))
def by_talk(lines, wl):
    out = {}
    for l, w in zip(lines, wl): out.setdefault(w, []).append(l)
    return out
mono_t, orig_t = by_talk(mono, w_ours), by_talk(orig, w_orig)
ratios = [len("".join(orig_t[t])) / len("".join(mono_t[t])) for t in talks]
print(f"27 talks; original/monotonic reference length ratio per talk: min {min(ratios):.2f} median {sorted(ratios)[13]:.2f} max {max(ratios):.2f}")
mono_docs = ["".join(mono_t[t]) for t in talks]; orig_docs = ["".join(orig_t[t]) for t in talks]
print(f"how different are the two reference styles? BLEU of monotonic refs scored against original refs, talk level: {bleu.corpus_score(mono_docs, [orig_docs]).score:.1f}")
def charf1(hyps, refs):
    tp = fp = fn = 0
    for h, r in zip(hyps, refs):
        ch, cr = Counter(chars(h)), Counter(chars(r)); i = sum((ch & cr).values()); tp += i; fp += len(chars(h)) - i; fn += len(chars(r)) - i
    p, r_ = tp / (tp + fp), tp / (tp + fn); return 100 * 2 * p * r_ / (p + r_)
edited = [i for i in range(len(mono)) if mono[i] != unpatched[i]]; raw = [i for i in range(len(mono)) if mono[i] == unpatched[i]]
print(f"monotonic lines: {len(edited)} interpreter-corrected, {len(raw)} raw GPT-4o\n")
for seg in (1920, 3840):
    d = load("simul_tst_common", seg)
    assert d["docs"] == talks
    print(f"=== seg {seg} ms: whole-talk scoring, 27 talk documents ===")
    print(f"{'system':14s} {'BLEU vs mono':>13s} {'BLEU vs orig':>13s} {'charF1 mono':>12s} {'charF1 orig':>12s}")
    for k, name in SYS.items():
        ht = {}
        for i in range(d["n"]): ht.setdefault(d["doc"][i], []).append(d["hyp"][k][i])
        hd = ["".join(ht[j]) for j in range(len(talks))]
        print(f"{name:14s} {bleu.corpus_score(hd, [mono_docs]).score:13.1f} {bleu.corpus_score(hd, [orig_docs]).score:13.1f} {charf1(hd, mono_docs):12.1f} {charf1(hd, orig_docs):12.1f}")
    print(f"--- sentence-level gap on interpreter-corrected vs raw GPT lines (mean sBLEU / chrF difference) ---")
    for other in ("hibiki_w02", "wordalign_w02"):
        for lab, ix in (("corrected", edited), ("raw GPT", raw)):
            gb = sum(d["bleu"]["v5_w02"][i] - d["bleu"][other][i] for i in ix) / len(ix)
            gc = sum(d["chrf"]["v5_w02"][i] - d["chrf"][other][i] for i in ix) / len(ix)
            print(f"   v5 minus {SYS[other]:11s} on {lab:9s} lines (n={len(ix)}): {gb:+.2f} sBLEU, {gc:+.2f} chrF")
    print()
