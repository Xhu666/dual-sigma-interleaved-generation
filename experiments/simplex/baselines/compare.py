"""Compare the six archived runs on the same problems, using object-level scores."""
import csv
import json
from pathlib import Path

import numpy as np

from baselines.sigma.analyze import lines, paired, paths, read, reference
from baselines.sigma.prefix import lengths
from simplex.solver import PREFIX


archive = Path(__file__).resolve().parent
out = Path(__file__).resolve().parents[1] / 'work' / 'baselines'
out.mkdir(parents=True, exist_ok=True)
sizes = ('333k', '1m')
families = ('discrete', 'shared', 'split')
folders = {**paths, 'discrete': {s:archive/'discrete-5dp'/s for s in sizes}}
refs, masks = reference()
rows, flags = [], {}
baseline = read(folders['discrete']['333k']/'config.json')


def measure(size, family):
    folder = folders[family][size]
    cfg = read(folder/'config.json')
    for k in ('training_samples','training_seed','validation_seed','sampling','seed',
              'layers','heads','epochs','steps_per_epoch','batch_size','micro_batch_size',
              'optimizer','lr','weight_decay','clip','warmup','device','torch'):
        assert cfg[k] == baseline[k], k
    assert cfg['width'] == {'333k':96, '1m':160}[size]
    if family == 'discrete':
        assert cfg['numeric_encoding'] == 'fixed 5 decimal places, integer K'
    else:
        assert cfg.get('split_sigma',False) == (family=='split')
    train = lines(folder/'train.jsonl')[-1]
    metrics = read(folder/'validation/metrics.json')
    free = metrics['free']
    assert metrics['epoch'] == train['epoch'] == 3 and train['step'] == 4695
    records = lines(folder/'validation/predictions.jsonl')
    assert len(records) == free['samples'] == len(refs) == 5000 and free['tolerance'] == .1
    prefix = []
    for r,q in zip(records,refs):
        assert r['sequence'][:PREFIX] == q[:PREFIX] and r['reference_updates'] == q.count('REFLECT')
        assert (r['reference_point'],r['reference_value']) == (q[-3],q[-2])
        r['answer'] = r['parseable'] and max(r['point_error'],r['value_error']) < .1
        assert r['joint'] == (r['answer'] and r['legal'])
        prefix.append(lengths(r,q)[0]['joint'])
    cols = {k:np.array([r[k] for r in records],int)
            for k in ('parseable','matched','answer','legal','joint')}
    cols['initial_three'] = (np.array(prefix)>=3).astype(int)
    counts = {k:int(v.sum()) for k,v in cols.items()}
    for k in ('parseable','matched','legal','joint'):
        assert counts[k] == free[k]
    assert counts['answer'] == free['thresholds']['0.1']['both']
    flags[family,size] = cols
    return dict(size=size, model=family, parameters=cfg['parameters'], train_s=train['seconds'],
                free_s=free['seconds'], n=len(records), **counts, mean_prefix=float(np.mean(prefix)),
                mean_ref_positions=metrics.get('mean_reference_tokens',np.mean(list(map(len,refs)))),
                mean_output_positions=metrics.get('mean_generated_tokens',
                    np.mean([len(r['sequence'])-PREFIX for r in records])),
                mean_updates=free['mean_updates'],
                active_n=int(masks['active'].sum()),
                active_answer=int(cols['answer'][masks['active']].sum()),
                active_joint=int(cols['joint'][masks['active']].sum()))


rows = [measure(s,f) for s in sizes for f in families]
index = {(r['size'],r['model']):r for r in rows}
speedup = {s:{f:{k:index[s,'discrete'][k]/index[s,f][k] for k in ('train_s','free_s')}
              for f in ('shared','split')} for s in sizes}
rng = np.random.default_rng(46)
contrasts = {}
for k in ('answer','joint'):
    deltas = {f:flags[f,'1m'][k]-flags[f,'333k'][k] for f in families}
    contrasts[k] = dict(
        gain={f:paired(delta,rng) for f,delta in deltas.items()},
        split_minus_discrete={s:paired(flags['split',s][k]-flags['discrete',s][k],rng) for s in sizes},
        gain_difference=paired(deltas['split']-deltas['discrete'],rng))

with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
with (out/'comparison.json').open('w') as stream:
    json.dump(dict(runs=rows,discrete_time_over_model_time=speedup,paired=contrasts),
              stream,indent=2,allow_nan=False)
