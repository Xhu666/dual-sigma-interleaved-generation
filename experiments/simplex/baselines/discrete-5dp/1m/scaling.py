"""Same-question changes across two decoder families and two matched sizes."""
from pathlib import Path
import json
import numpy as np

out = Path(__file__).resolve().parent
result_dir=Path(__file__).resolve().parents[3] / 'work' / 'baselines' / 'discrete-5dp' / '1m'
result_dir.mkdir(parents=True,exist_ok=True)
base = out.parent
refs = [json.loads(line)['sequence'] for line in (base.parents[1]/'data'/'short-validation.jsonl').open()]
data = {}
for name,folder in [('discrete_333k', base/'333k'), ('discrete_1m', out),
                    ('mixed_333k', base.parent/'shared'/'333k'), ('mixed_1m',base.parent/'shared'/'1m')]:
    rows = [json.loads(line) for line in (folder/'validation/predictions.jsonl').open()]
    assert len(rows)==len(refs)==5000
    assert all(r['sequence'][:8]==q[:8] and r['reference_point']==q[-3]
               and r['reference_value']==q[-2] for r,q in zip(rows,refs))
    flags = []
    for r in rows:
        answer = r['parseable'] and max(r['point_error'], r['value_error']) < 0.1
        initial = r['replay_error'] is None or r['replay_error']['position']>10
        flags.append([answer, r['joint'], r['matched'], r['legal'], initial])
    data[name] = np.array(flags,dtype=int)

rng=np.random.default_rng(46)
def paired(diff):
    # Multinomial resampling of the counts of the per-question paired differences.
    values,counts=np.unique(diff,return_counts=True)
    draws=rng.multinomial(len(diff),counts/len(diff),size=10000)
    ci=np.percentile(100*(draws@values)/len(diff),[2.5,97.5])
    return dict(delta_pp=round(100*diff.mean(),5), ci95_pp=ci.round(5).tolist())

results={}
for i,metric in enumerate(['answer','joint','matched','legal','initial_three']):
    scores={k:v[:,i] for k,v in data.items()}
    ds=scores['discrete_1m']-scores['discrete_333k']
    ms=scores['mixed_1m']-scores['mixed_333k']
    results[metric]=dict(n=len(refs),counts={k:int(x.sum()) for k,x in scores.items()},
                         discrete_gain=paired(ds),mixed_gain=paired(ms),gap_change=paired(ms-ds))
active = np.array(['REFLECT' in r for r in refs])
small = data['discrete_333k'][active,0]
large = data['discrete_1m'][active,0]
results['discrete_answer_active'] = dict(n=len(small), both=int((small & large).sum()),
    only_333k=int((small > large).sum()), only_1m=int((large > small).sum()),
    neither=int(((small + large) == 0).sum()))
(result_dir/'scaling.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
