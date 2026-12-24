"""Paired autonomous results. Delta is joint-affine minus character decoder."""
import json
from pathlib import Path
from statistics import mean
import numpy as np

here = Path(__file__).resolve().parent
result_dir=Path(__file__).resolve().parents[3] / 'work' / 'baselines' / 'discrete-5dp' / '333k'
result_dir.mkdir(parents=True,exist_ok=True)
root = here.parent
models = {'discrete':here, 'mixed':root.parent/'shared'/'333k'}
cfg = {k:json.loads((d/'config.json').read_text()) for k,d in models.items()}
for k in ('training_samples','training_seed','validation_seed','seed','sampling','steps_per_epoch',
          'batch_size','optimizer','epochs','lr','warmup','clip','weight_decay','width','heads','layers'):
    assert cfg['mixed'][k] == cfg['discrete'][k], k
refs = [json.loads(s)['sequence'] for s in (root.parents[1]/'data'/'short-validation.jsonl').open()]
results = {}
data = {}
for key,d in models.items():
    metrics = json.loads((d/'validation/metrics.json').read_text())
    rows = [json.loads(s) for s in (d/'validation/predictions.jsonl').open()]
    assert len(rows) == len(refs) == 5000 and metrics['epoch'] == 3
    for r,q in zip(rows,refs):
        assert r['sequence'][:8] == q[:8] and r['reference_updates'] == q.count('REFLECT')
        assert (r['reference_point'],r['reference_value']) == (q[-3],q[-2])
        r['point_hit'] = r['parseable'] and r['point_error'] < .1
        r['answer'] = r['point_hit'] and r['value_error'] < .1
    data[key] = rows
    logs = [json.loads(s) for s in (d/'train.jsonl').open()]
    symbols = metrics['teacher_forced']['symbol']
    results[key] = dict(params=cfg[key]['parameters'],train_s=logs[-1]['seconds'],
                        free_s=metrics['free']['seconds'],step=logs[-1]['step'],
                        symbol_hits=symbols['correct'],symbols=symbols['targets'],
                        parsed_point_distance=metrics['free']['point_error'],parsed_value_error=metrics['free']['value_error'])
    assert metrics['free']['thresholds']['0.1']['both']==sum(r['answer'] for r in rows)
assert results['discrete']['symbols']==results['mixed']['symbols']
both = [i for i,(a,b) in enumerate(zip(data['discrete'],data['mixed'])) if a['parseable'] and b['parseable']]
results['common_parsed'] = dict(n=len(both))
if both:
    for key,rows in data.items():
        results['common_parsed'][key] = {name:mean(rows[i][name] for i in both) for name in ['point_error','value_error']}
rng = np.random.default_rng(46)
for name,chosen in [('all',range(len(refs))),('active',[i for i,r in enumerate(refs) if 'REFLECT' in r])]+[
    (f'K{k}',[i for i,r in enumerate(refs) if r[7]==k]) for k in (1,2,3)]+[
    (f'steps{k}',[i for i,r in enumerate(refs) if r.count('REFLECT')==k]) for k in range(4)]:
    n = len(chosen)
    stats = {'n':n}
    for metric in ('parseable','eos','matched','point_hit','answer','legal','joint'):
        a,b = [np.array([data[key][i][metric] for i in chosen],dtype=int) for key in ('discrete','mixed')]
        hist = np.bincount(b-a+1,minlength=3)
        rec = dict(discrete=int(a.sum()),mixed=int(b.sum()),only_discrete=int(hist[0]),only_mixed=int(hist[2]),
                   delta_pp=round(100*(b-a).mean(),5))
        if name=='all':
            draws = rng.multinomial(n,hist/n,size=10000)
            rec['paired_ci95_pp'] = np.percentile(100*(draws[:,2]-draws[:,0])/n,[2.5,97.5]).tolist()
        stats[metric] = rec
    results[name] = stats
(result_dir/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
print(json.dumps(results['all'],indent=2))
