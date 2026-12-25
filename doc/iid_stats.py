"""IID release integrity + distribution stats (read-only).

Sources: question_keep.tsv / newq_keep.tsv (release keep lists) and
data/iid/{train_val,test}.json (released files). Writes doc/iid_stats.json.

A = keep-list composition, B = released-file distributions,
C = keep-list vs released-file reconciliation, D = split leakage checks.
The upstream label-verification gate (factory totals, drop reasons, reader votes)
is documented in doc/DATASET_DOC.md; its inputs are not part of the release.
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


def load_keep(fn):
    with open(os.path.join(ROOT, fn), encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


qk = load_keep('question_keep.tsv')
nq = load_keep('newq_keep.tsv')
rows = qk + nq

# ---------- A) release keep lists ----------
st_split = collections.defaultdict(set)
for r in rows:
    st_split[r['study_id']].add(r['split'])
multi = {s: sorted(v) for s, v in st_split.items() if len(v) > 1}
org = collections.Counter(); dis = collections.Counter()
pos = collections.Counter(); neg = collections.Counter()
for r in rows:
    f, key = fam_of(r['question'])
    if f == 'organ': org[key] += 1
    elif f in ('finding', 'score', 'side', 'newq'): dis[key] += 1
    if f == 'finding':
        if r['rule_class'] in ('asserted_positive', 'hedged_positive'): pos[key] += 1
        else: neg[key] += 1
A = {
    'question_keep_rows': len(qk),
    'newq_keep_rows': len(nq),
    'total': len(rows),
    'question_keep_by_split': dict(collections.Counter(r['split'] for r in qk)),
    'newq_keep_by_split': dict(collections.Counter(r['split'] for r in nq)),
    'by_prefix': dict(collections.Counter(r['prefix'] for r in qk)),
    'by_family': dict(collections.Counter(r['family'] for r in nq)),
    'by_rule_class': dict(collections.Counter(r['rule_class'] for r in qk)),
    'n_studies': len(st_split),
    'studies_in_multiple_splits': len(multi),
    'multi_split_examples': dict(list(multi.items())[:10]),
    'studies_by_split': dict(collections.Counter(next(iter(v)) for v in st_split.values())),
    'organ_dist': dict(org.most_common()),
    'disease_dist': dict(dis.most_common()),
    'finding_pos': dict(pos.most_common()),
    'finding_neg': dict(neg.most_common()),
}

# ---------- B) released files ----------
study2split = {s: next(iter(v)) for s, v in st_split.items()}


def load_final(fn):
    with open(os.path.join(ROOT, 'data/iid', fn), encoding='utf-8') as f:
        return json.load(f)


final = {'test': load_final('test.json'), 'train_val': load_final('train_val.json')}
B = {'type_mismatch': [it['id'] for it in final['test']
                       if infer_type(it['question'], it['answer']) != it['type']]}
split_type = collections.defaultdict(collections.Counter)
split_fam = collections.defaultdict(collections.Counter)
split_org = collections.defaultdict(collections.Counter)
split_dis = collections.defaultdict(collections.Counter)
_ss = collections.defaultdict(set)
final_ids = set()
for fname, items in final.items():
    for it in items:
        sid, qid = it['id'].split('::', 1)
        sp = 'test' if fname == 'test' else study2split[sid]
        final_ids.add(it['id'])
        if fname == 'test':
            ty = it['type']
        else:
            u = [m['content'] for m in it['messages'] if m['role'] == 'user'][0]
            a = [m['content'] for m in it['messages'] if m['role'] == 'assistant'][0]
            ty = infer_type(u, a)
        split_type[sp][ty] += 1
        f, key = fam_of(qid)
        split_fam[sp][f] += 1
        if f == 'organ': split_org[sp][key] += 1
        elif f in ('finding', 'score', 'side', 'newq'): split_dis[sp][key] += 1
        _ss[sp].add(sid)
B['final_total'] = sum(len(v) for v in final.values())
B['final_by_file'] = {k: len(v) for k, v in final.items()}
B['final_type_by_split'] = {k: dict(v) for k, v in split_type.items()}
B['final_fam_by_split'] = {k: dict(v) for k, v in split_fam.items()}
B['final_organ_by_split'] = {k: dict(v) for k, v in split_org.items()}
B['final_disease_by_split'] = {k: dict(v) for k, v in split_dis.items()}
B['final_studies_by_split'] = {k: len(v) for k, v in _ss.items()}
B['final_unique_studies'] = len({it['id'].split('::')[0]
                                 for items in final.values() for it in items})

# ---------- C) keep lists vs released files ----------
keep_ids = {r['study_id'] + '::' + r['question'] for r in rows}
drop_fam = collections.Counter(); drop_rule = collections.Counter()
for r in rows:
    if r['study_id'] + '::' + r['question'] not in final_ids:
        drop_fam[r.get('prefix') or r.get('family')] += 1
        drop_rule[r.get('rule_class', '')] += 1
C = {
    'keep_not_in_final': len(keep_ids - final_ids),
    'final_not_in_keep': len(final_ids - keep_ids),
    'final_and_keep': len(final_ids & keep_ids),
    'dropped_by_prefix': dict(drop_fam),
    'dropped_by_rule': dict(drop_rule),
}

# ---------- D) split leakage checks ----------
tr_sid = {it['id'].split('::')[0] for it in final['train_val']}
te_sid = {it['id'].split('::')[0] for it in final['test']}
tr_img = {it['image'] for it in final['train_val']}
te_img = {it['image'] for it in final['test']}
D = {
    'train_val_test_study_overlap': len(tr_sid & te_sid),
    'train_val_test_image_overlap': len(tr_img & te_img),
    'train_val_studies': len(tr_sid), 'test_studies': len(te_sid),
    'patient_id_available': False,
    'note': 'study/report/image-level separation only; no patient_id is released, '
            'so the same patient may appear in more than one split.',
}

res = {'A_release_keep': A, 'B_final': B, 'C_reconcile': C, 'D_leakage_checks': D}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'iid_stats.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

print('KEEP', len(qk), '+', len(nq), '=', len(rows))
print('by_split', A['question_keep_by_split'], A['newq_keep_by_split'])
print('studies', A['n_studies'], 'multi_split', A['studies_in_multiple_splits'],
      'by_split', A['studies_by_split'])
print('FINAL total', B['final_total'], 'by_file', B['final_by_file'])
print('final_type_by_split', json.dumps(B['final_type_by_split']))
print('final_fam_by_split', json.dumps(B['final_fam_by_split']))
print('type_mismatch', len(B['type_mismatch']))
print('final_unique_studies', B['final_unique_studies'])
print('RECONCILE', json.dumps(C))
print('LEAKAGE', json.dumps({k: v for k, v in D.items() if k != 'note'}))