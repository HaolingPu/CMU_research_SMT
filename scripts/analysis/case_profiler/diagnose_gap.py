#!/usr/bin/env python3
"""Why do Hibiki / word-align trail consensus on BLEU at similar XCOMET? Counterfactual re-scoring over every sentence."""
import json, re, sys, unicodedata
from collections import Counter
from sacrebleu.metrics import BLEU

DATA = "/home/haolingp/slurm_runs/wordalign_turnend_20260914/case_profiler_data"
SYS = ["v5_w02", "v4_w02", "hibiki_w02", "wordalign_w02", "smc_w02", "east_w02"]
NAMES = {"v5_w02": "Consensus v5", "v4_w02": "Consensus v4", "hibiki_w02": "Hibiki", "wordalign_w02": "Word-align", "smc_w02": "Simul-MuST-C", "east_w02": "EAST-even"}

def load(test, seg):
    t = open(f"{DATA}/{test}_{seg}.js", encoding="utf-8").read()
    return json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";"))

def is_punct(c):
    return unicodedata.category(c).startswith("P") or c in "。，、！？：；“”‘’（）《》—…·"
def strip_punct(s):
    return "".join(c for c in s if not is_punct(c))
def chars(s):
    return [c for c in s if not c.isspace() and not is_punct(c)]
def lcs_len(a, b):
    if not a or not b: return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]

bleu4 = BLEU(tokenize="zh"); bleu1 = BLEU(tokenize="zh", max_ngram_order=1); bleu2 = BLEU(tokenize="zh", max_ngram_order=2)

for test in ("simul_tst_common", "acl_6060"):
    for seg in (1920, 3840):
        d = load(test, seg); refs = d["ref"]; n = d["n"]
        print(f"\n################ {d['label']}  seg {seg} ms  ({n} sentences) ################")
        rows = {}
        for k in SYS:
            if k not in d["hyp"]: continue
            hyps = d["hyp"][k]
            r = {}
            b = bleu4.corpus_score(hyps, [refs]); r["BLEU"] = b.score; r["BP"] = b.bp; r["p1"], r["p2"], r["p3"], r["p4"] = b.precisions
            r["len_ratio"] = b.sys_len / b.ref_len
            r["BLEU-1"] = bleu1.corpus_score(hyps, [refs]).score
            r["BLEU-2"] = bleu2.corpus_score(hyps, [refs]).score
            r["BLEU no punct"] = bleu4.corpus_score([strip_punct(h) for h in hyps], [[strip_punct(x) for x in refs]]).score
            # talk-level: join each talk's sentences into one string (removes re-segmentation boundary effects)
            th, tr = {}, {}
            for i in range(n):
                th.setdefault(d["doc"][i], []).append(hyps[i]); tr.setdefault(d["doc"][i], []).append(refs[i])
            docs = sorted(th)
            r["BLEU talk-level"] = bleu4.corpus_score(["".join(th[x]) for x in docs], [["".join(tr[x]) for x in docs]]).score
            r["BLEU talk-level no punct"] = bleu4.corpus_score([strip_punct("".join(th[x])) for x in docs], [[strip_punct("".join(tr[x])) for x in docs]]).score
            # order-free vocabulary overlap and order agreement
            tp = fp = fn = 0; order = []; near_empty = 0; overlong = 0; no_end = 0; end_match = 0; start_punct = 0
            for i in range(n):
                h, rf = hyps[i], refs[i]
                hc, rc = chars(h), chars(rf)
                ch, cr = Counter(hc), Counter(rc)
                inter = sum((ch & cr).values()); tp += inter; fp += len(hc) - inter; fn += len(rc) - inter
                if inter >= 4: order.append(lcs_len(hc, rc) / inter)
                if len(rc) >= 5 and len(hc) < 0.3 * len(rc): near_empty += 1
                if len(rc) >= 5 and len(hc) > 1.5 * len(rc): overlong += 1
                hs = h.strip(); rs = rf.strip()
                if hs and not is_punct(hs[-1]): no_end += 1
                if hs and rs and is_punct(rs[-1]) and hs[-1] == rs[-1]: end_match += 1
                if hs and is_punct(hs[0]): start_punct += 1
            prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
            r["char P"] = 100 * prec; r["char R"] = 100 * rec; r["char F1"] = 100 * 2 * prec * rec / max(1e-9, prec + rec)
            r["order (LCS/shared)"] = 100 * sum(order) / len(order)
            r["near-empty %"] = 100 * near_empty / n; r["overlong %"] = 100 * overlong / n
            r["no final punct %"] = 100 * no_end / n; r["final punct matches ref %"] = 100 * end_match / n; r["starts with punct %"] = 100 * start_punct / n
            rows[k] = r
        keys = list(next(iter(rows.values())).keys())
        print(f"{'metric':28s}" + "".join(f"{NAMES[k]:>14s}" for k in rows))
        for m in keys:
            print(f"{m:28s}" + "".join(f"{rows[k][m]:14.3f}" if m in ("BP", "len_ratio") else f"{rows[k][m]:14.1f}" for k in rows))
        # where does the sentence-level gap concentrate? v5 vs hibiki and vs word-align
        for other in ("hibiki_w02", "wordalign_w02"):
            gaps = sorted(((d["bleu"]["v5_w02"][i] - d["bleu"][other][i]), i) for i in range(n))
            total = sum(g for g, _ in gaps); pos = [g for g, _ in gaps if g > 0]; neg = [g for g, _ in gaps if g < 0]
            top10 = sum(g for g, _ in gaps[-n // 10:])
            short = [i for i in range(n) if len(refs[i]) <= 12]; mid = [i for i in range(n) if 12 < len(refs[i]) <= 30]; long_ = [i for i in range(n) if len(refs[i]) > 30]
            def mg(ix, m): return sum(d[m]["v5_w02"][i] - d[m][other][i] for i in ix) / max(1, len(ix))
            print(f"-- v5 minus {NAMES[other]}: mean sBLEU gap {total/n:+.2f}; v5 ahead in {len(pos)} sentences, behind in {len(neg)}; top 10% of sentences carry {100*top10/max(1e-9,total):.0f}% of the summed gap")
            print(f"   mean gap by reference length: <=12 chars {mg(short,'bleu'):+.2f} sBLEU / {mg(short,'chrf'):+.2f} chrF (n={len(short)}); 13-30 {mg(mid,'bleu'):+.2f} / {mg(mid,'chrf'):+.2f} (n={len(mid)}); >30 {mg(long_,'bleu'):+.2f} / {mg(long_,'chrf'):+.2f} (n={len(long_)})")
