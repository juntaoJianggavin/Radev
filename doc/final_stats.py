"""Per-split documentation stats for the released IID files (read-only).

Sources: data/iid/train_val.json + data/iid/test.json; study->split comes from the
release keep lists (question_keep.tsv / newq_keep.tsv). Writes doc/final_stats.json.
"""
import csv, json, os, collections

ROOT = os.environ.get('RADEV_RELEASE_ROOT', '.')
OUT = os.path.join(ROOT, 'doc')


def fam_of(qid):
    for p, f in (('finding_', 'finding'), ('organ_', 'organ'), ('score_', 'score'),
                 ('side_', 'side'), ('triage_', 'triage'), ('newq_', 'newq')):
        if qid.startswith(p):
            return f, qid[len(p):]
    return 'other', qid


def infer_type(user_text, ans):
    if ans in ('1', '2', '3', '4', '5'): return 'score'
    if 'a = No, b = Yes' in user_text: return 'noul'
    return 'choice'


def keep_rows():
    rows = []
    for fn in ('question_keep.tsv', 'newq_keep.tsv'):
        with open(os.path.join(ROOT, fn), encoding='utf-8') as f:
            rows += list(csv.DictReader(f, delimiter='\t'))
    return rows


st_split = collections.defaultdict(set)
for r in keep_rows():
    st_split[r['study_id']].add(r['split'])
multi = {s: sorted(v) for s, v in st_split.items() if len(v) > 1}
assert not multi, f'study appears in multiple splits: {sorted(multi)[:5]}'
study2split = {s: next(iter(v)) for s, v in st_split.items()}

te = json.load(open(os.path.join(ROOT, 'data/iid/test.json'), encoding='utf-8'))
tv = json.load(open(os.path.join(ROOT, 'data/iid/train_val.json'), encoding='utf-8'))

# train_val carries no 'type' field: infer it, and validate the inference on test
mism = [it['id'] for it in te if infer_type(it['question'], it['answer']) != it['type']]
print('type-inference mismatches on test:', len(mism), '/', len(te))
assert not mism, mism[:5]

unmapped = sorted({it['id'].split('::', 1)[0] for it in tv} - set(study2split))
assert not unmapped, f'{len(unmapped)} train_val studies absent from keep lists: {unmapped[:5]}'

agg = {sp: {'total': 0, 'type': collections.Counter(), 'fam': collections.Counter(),
            'organ': collections.Counter(), 'disease': collections.Counter(),
            'fd': collections.Counter(), 'fd_pos': collections.Counter(),
            'studies': set()} for sp in ('train', 'val', 'test')}


def add(sid, qid, ty, sp, ans):
    a = agg[sp]; a['total'] += 1; a['type'][ty] += 1
    f, key = fam_of(qid); a['fam'][f] += 1; a['studies'].add(sid)
    if f == 'organ': a['organ'][key] += 1
    elif f in ('score', 'side', 'newq'): a['disease'][key] += 1
    elif f == 'finding':
        a['fd'][key] += 1
        if ans == 'b': a['fd_pos'][key] += 1


for it in te:
    sid, qid = it['id'].split('::', 1)
    add(sid, qid, it['type'], 'test', it['answer'])
for it in tv:
    sid, qid = it['id'].split('::', 1)
    u = [m['content'] for m in it['messages'] if m['role'] == 'user'][0]
    a = [m['content'] for m in it['messages'] if m['role'] == 'assistant'][0]
    add(sid, qid, infer_type(u, a), study2split[sid], a)

res = {}
for sp, a in agg.items():
    res[sp] = {'total': a['total'], 'n_studies': len(a['studies']),
               'type': dict(a['type']), 'fam': dict(a['fam']),
               'organ': dict(a['organ'].most_common()),
               'finding_disease': dict(a['fd'].most_common()),
               'finding_pos': dict(a['fd_pos'].most_common()),
               'other_topic': dict(a['disease'].most_common())}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'final_stats.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

for sp in ('train', 'val', 'test'):
    a = res[sp]
    print('\n==', sp, 'total', a['total'], 'studies', a['n_studies'])
    print('  type', a['type'])
    print('  fam', a['fam'])
    print('  organ', a['organ'])
    print('  finding_pos_sum', sum(a['finding_pos'].values()),
          'finding_total', sum(a['finding_disease'].values()))
print('\nGRAND total', sum(res[s]['total'] for s in res))