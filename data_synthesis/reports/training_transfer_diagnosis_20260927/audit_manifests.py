"""Read-only CPU audit; writes only a new summary, never modifies training artifacts."""
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path('/data/user_data/haolingp/ckpts/infinisst-omni')
RUNS = {
    'consensus_v5': 'gigaspeech-zh-consensus-v3json-oracle-probe-35k-20260912-s-bsz4-empty_turn_end_w0.2/v0-20260913-224729',
    'wordalign_matched': 'gigaspeech-zh-wordalign-matched-s-bsz4-empty_turn_end_w0.2/v2-20260923-220256',
    'hibiki_matched': 'gigaspeech-zh-hibiki-qwen36-matched-s-bsz4-empty_turn_end_w0.2/v2-20260925-205723',
}
all_rows, summary = {}, {'systems': {}, 'pairs': {}}
for name, rel in RUNS.items():
    args = json.loads((ROOT / rel / 'args.json').read_text())
    paths = args['dataset']
    assert len(paths) == 1
    path = Path(paths[0])
    data = {}
    for line in path.open():
        r = json.loads(line)
        audio = r['audios']
        m = re.search(r'/(AUD\d+)/(\d+)/', audio[0])
        assert m, audio[0]
        key = '_'.join(m.groups())
        assert key not in data, key
        a = [x['content'] for x in r['messages'] if x['role'] == 'assistant']
        assert all(isinstance(x, str) for x in a)
        data[key] = {'m': r.get('multiplier', r.get('merge_multiplier')), 'turns': len(a),
                     'empty': sum(x == '' for x in a), 'chars': sum(map(len, a)),
                     'audio': audio, 'target': ''.join(a)}
    all_rows[name] = data
    def stats(rows):
        rows = list(rows)
        low = [r for r in rows if r['m'] <= 4]
        return {'n': len(rows), 'turns': sum(r['turns'] for r in rows),
                'empty_turns': sum(r['empty'] for r in rows), 'target_characters': sum(r['chars'] for r in rows),
                'low_m_row_share': len(low) / len(rows),
                'low_m_turn_share': sum(r['turns'] for r in low) / sum(r['turns'] for r in rows),
                'low_m_character_share': sum(r['chars'] for r in low) / sum(r['chars'] for r in rows),
                'multiplier_counts': dict(sorted(collections.Counter(r['m'] for r in rows).items()))}
    log = [json.loads(x) for x in (ROOT / rel / 'logging.jsonl').read_text().splitlines() if x.strip()]
    keep = ['iteration', 'iter', 'global_step', 'lm loss', 'eval_lm loss', 'grad_norm', 'learning_rate', 'epoch']
    safe_log = [{k: r[k] for k in keep if k in r} for r in log]
    summary['systems'][name] = {'manifest': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'all': stats(data.values()), 'training_log': safe_log,
        'final_iteration': (ROOT / rel / 'latest_checkpointed_iteration.txt').read_text().strip()}
common = set.intersection(*(set(d) for d in all_rows.values()))
summary['common_n'] = len(common)
for name, data in all_rows.items():
    summary['systems'][name]['common'] = stats(data[k] for k in common)
names = list(all_rows)
for i, a in enumerate(names):
    for b in names[i+1:]:
        da, db = all_rows[a], all_rows[b]
        ks = set(da) & set(db)
        summary['pairs'][a + '__' + b] = {'common_n': len(ks),
            'same_multiplier': sum(da[k]['m'] == db[k]['m'] for k in ks),
            'same_turn_count': sum(da[k]['turns'] == db[k]['turns'] for k in ks),
            'same_audio_paths': sum(da[k]['audio'] == db[k]['audio'] for k in ks),
            'same_concatenated_target': sum(da[k]['target'] == db[k]['target'] for k in ks),
            'mean_abs_multiplier_difference': statistics.fmean(abs(da[k]['m'] - db[k]['m']) for k in ks)}
output = Path(__file__).parent / 'manifest_audit.json'
assert not output.exists(), 'Refusing to overwrite a previous audit'
output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(summary, indent=2, ensure_ascii=False))
