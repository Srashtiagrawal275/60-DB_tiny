"""Review archived V5 predictions and training word exposure. No transcript exports."""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
from audit_v5_languages import align

root = Path(__file__).resolve().parents[1]
reports = root / 'reports'
out = reports / 'phase1'
out.mkdir(exist_ok=True)

def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

def records(path):
    with path.open(encoding='utf8') as f:
        yield from map(json.loads, f)

def main():
    pilot = {d['id'] for d in records(reports/'model2_v5_pilot250/pilot.jsonl')}
    pool, subset = Counter(), Counter()
    locations = Counter()
    seen = set()
    for d in records(root/'data/manifests/model2_v5_train_manual_filtered.jsonl'):
        words = d['text_norm'].split()
        pool.update(words)
        locations[d['pcm_set'], d['offset'], d['n']] += 1
        if d['id'] in pilot:
            subset.update(words)
            seen.add(d['id'])
    assert seen == pilot and len(seen) == 12000
    counts = defaultdict(Counter)
    for r in rows(reports/'model2_v5_averaged_qualification/paired_scores.csv'):
        lang = r['lang'] if r['source'].startswith('vaani') else 'extra-en'
        ops = align(r['reference'].split(), r['average'].split())
        assert sum(op!='M' for op,*_ in ops) == int(r['average_edits'])
        for op,w,_,_ in ops:
            if op == 'I':
                counts[lang]['insertions'] += 1
                continue
            for key,yes in [('all',True),('unseen',not pool[w]),('frequent',pool[w]>=100),
                            ('absent_pilot',not subset[w]),('seen_pilot',bool(subset[w]))]:
                if yes:
                    counts[lang][key+'_words'] += 1
                    counts[lang][key+'_SD'] += int(op!='M')
    result = dict(repeated_pcm_locations=locations.total()-len(locations),archived=counts)
    (out/'exposure.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__ == '__main__':
    main()
