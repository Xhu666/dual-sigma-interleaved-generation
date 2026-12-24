"""Recompute 3-size scaling fits from saved outputs, with no model calls."""
from pathlib import Path
import json
import numpy as np

from baselines.shared.compare import rows, describe

base=Path(__file__).resolve().parent
out=base.parents[1]/'work'/'baselines'/'shared'
out.mkdir(parents=True, exist_ok=True)
dirs=[base/size for size in ('333k','1m','10m')]
def read(path):
    return json.loads(path.read_text())
cfg=[read(d/'config.json') for d in dirs]
for c in cfg[1:]:
    assert all(c[k]==v for k,v in cfg[0].items() if k not in ('width','ff_width','parameters','layers','heads'))
assert (cfg[-1]['layers'],cfg[-1]['heads'])==(6,8)
ref=[json.loads(s)['sequence'] for s in (base.parents[1]/'data'/'short-validation.jsonl').read_text().splitlines()]
pred=[rows(d) for d in dirs]
assert len(ref)==5000
for group in pred:
    assert len(group)==len(ref)
    assert all(p['sequence'][:8]==r[:8] and p['reference_updates']==r.count('REFLECT') for p,r in zip(group,ref))

x=np.log10([c['parameters']/1e6 for c in cfg])
X=np.column_stack([np.ones_like(x),x])
records=[]
for c,d,group in zip(cfg,dirs,pred):
    logs=[json.loads(s) for s in (d/'train.jsonl').read_text().splitlines()]
    assert logs[-1]['step']==c['steps_per_epoch']*3
    metrics=read(d/'validation/metrics.json')
    t=metrics['teacher_forced']
    f=metrics['free']
    assert f['samples']==5000 and f['tolerance']==.1 and metrics['epoch']==3
    allrows=describe(group)
    assert allrows['joint']==f['joint'] and allrows['answer']==f['thresholds']['0.1']['both']
    mem=read(d/'memory.json')
    assert mem['returncode']==0
    record=dict(params=c['parameters'],train_s=logs[-1]['seconds'],peak_GB=mem['peak_observed_footprint_bytes']/1e9,
                epoch_nll=[l['joint_nll'] for l in logs if l['step']%c['steps_per_epoch']==0],
                nll=t['joint_nll'],symbol_accuracy=t['symbol']['correct']/t['symbol']['targets'],
                scalar_mae=t['scalar_mae']['mean'],point_error=t['point_mean_distance']['mean'],
                free_s=f['seconds'],all=allrows)
    for k in range(1,4):
        record[f'K{k}']=describe([p for p in group if p['sequence'][7]==k])
    for k in range(4):
        record[f'updates{k}']=describe([p for p in group if p['reference_updates']==k])
    # On the same 3-update tasks, stop each prefix before the next REFLECT or RETURN.
    passed=[0]*3
    for r,p in zip(ref,group):
        if p['reference_updates']!=3:
            continue
        ends=[i for i,t in enumerate(r) if t in ('REFLECT','RETURN')][1:]
        errors=[p[k]['position'] for k in ('first_layout_error','replay_error') if p[k]]
        for i,end in enumerate(ends):
            passed[i]+=all(pos>=end for pos in errors)
    record['prefix_passes_on_three_updates']=passed
    records.append(record)

fits={}
# Equal weights per size for the NLL fit; binomial logistic trend for bounded rates.
for key in ('nll','answer','joint'):
    if key=='nll':
        y=np.array([r[key] for r in records])
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        link='identity'
    else:
        y=np.array([r['all'][key]/len(ref) for r in records])
        beta=np.zeros(2)
        for _ in range(30):
            p=1/(1+np.exp(-X@beta))
            step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X),X.T@(y-p))
            beta+=step
            if max(abs(step))<1e-10: break
        link='logit'
    fits[key]=dict(link=link,intercept=beta[0],slope=beta[1],observed=y.tolist())
# Paired nonparametric bootstrap. Resample counts for the three possible differences.
rng=np.random.default_rng(46)
def answer(r):
    return r['parseable'] and max(r['point_error'],r['value_error']) < .1
paired={}
for key,test in [('answer',answer),('joint',lambda r:r['joint']),('matched',lambda r:r['matched'])]:
    delta=np.array([int(test(b))-int(test(a)) for a,b in zip(pred[1],pred[2])])
    hist=np.bincount(delta+1,minlength=3)
    draws=rng.multinomial(len(delta),hist/len(delta),size=10000)
    ci=np.percentile(100*(draws[:,2]-draws[:,0])/len(delta),[2.5,97.5])
    paired[key]=dict(only_1m=int(hist[0]),only_10m=int(hist[2]),delta_pp=100*delta.mean(),ci95_pp=ci.tolist())
result=dict(models=records,log10_params_in_millions=x.tolist(),fits=fits,paired_10m_vs_1m=paired)
(out/'scaling.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
