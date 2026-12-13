"""Exploratory talk-level sensitivity analysis of existing TASER judgments; no new model calls."""
import collections
import csv
import itertools
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).parent
rows = list(csv.DictReader((ROOT / 'evidence/taser_comparison_segments.csv').open()))
assert len(rows) == 468
assert len({(r['doc_id'], r['seg_id']) for r in rows}) == 468
systems = ['consensus_v5', 'hibiki_matched', 'wordalign_matched']
groups = collections.defaultdict(list)
for r in rows:
    groups[r['doc_id']].append(r)
talks = []
for doc, rs in sorted(groups.items()):
    talks.append({'doc_id': doc, 'n': len(rs), **{s: statistics.fmean(float(r[s + '_score']) for r in rs) for s in systems}})
def quantile(xs, p):
    xs = sorted(xs)
    at = p * (len(xs)-1)
    lo = int(at)
    hi = min(lo + 1, len(xs)-1)
    return xs[lo] + (xs[hi] - xs[lo]) * (at - lo)
pairs = []
for a, b in itertools.combinations(systems, 2):
    ds = [float(r[a + '_score']) - float(r[b + '_score']) for r in rows]
    by_talk = [sum(float(r[a + '_score']) - float(r[b + '_score']) for r in rs) for _, rs in sorted(groups.items())]
    sizes = [len(rs) for _, rs in sorted(groups.items())]
    observed = statistics.fmean(ds)
    boot = [sum(by_talk[i] for i in sample) / sum(sizes[i] for i in sample)
            for sample in itertools.product(range(len(groups)), repeat=len(groups))]
    perms = [sum(s*d for s, d in zip(signs, by_talk)) / len(rows)
             for signs in itertools.product((-1, 1), repeat=len(groups))]
    pairs.append({'a': a, 'b': b, 'difference': observed,
        'mean_absolute_sentence_difference': statistics.fmean(map(abs, ds)),
        'sentences_abs_difference_at_least_10': sum(abs(d) >= 10 for d in ds),
        'sentences_abs_difference_at_least_20': sum(abs(d) >= 20 for d in ds),
        'sentence_wins_ties_losses': [sum(d>0 for d in ds), sum(d==0 for d in ds), sum(d<0 for d in ds)],
        'talks_wins_ties_losses': [sum(d>0 for d in by_talk),sum(d==0 for d in by_talk),sum(d<0 for d in by_talk)],
        'talk_bootstrap_percentile_95': [quantile(boot, .025), quantile(boot, .975)],
        'talk_exact_signflip_p_unadjusted': sum(abs(v) >= abs(observed) - 1e-12 for v in perms)/len(perms),
        'leave_one_talk_out_mean_difference': [(sum(by_talk)-by_talk[i])/(len(rows)-sizes[i]) for i in range(len(groups))]})
result = {'scope': 'ACL 1920 ms, existing one-run TASER judgments', 'talks': talks, 'pairs': pairs,
          'method': 'All 5^5 ordered talk resamples; ratio of sums retains sentence weighting. All 2^5 talk sign flips. Exploratory only; five talks are insufficient for precise cluster inference. No judge/decoding repeat uncertainty included.'}
(ROOT/'taser_talk_sensitivity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
