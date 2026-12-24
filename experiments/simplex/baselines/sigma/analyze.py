"""Read the six final validation runs. All contrasts are paired by input."""
from pathlib import Path
import json

import numpy as np

base=Path(__file__).resolve().parents[2]
root=base/'work'/'baselines'/'sigma'
sizes=('333k','1m','10m')
families=('shared','split')
paths={'shared':{s:base/'baselines'/'shared'/s for s in sizes},
       'split':{s:base/'control-3epochs'/s for s in sizes}}


def read(file):
    return json.loads(file.read_text())


def lines(file):
    with file.open() as stream:
        return [json.loads(s) for s in stream]


def reference():
    refs=[r['sequence'] for r in lines(base/'data'/'short-validation.jsonl')]
    assert len(refs)==5000
    budget=np.array([s[7] for s in refs])
    steps=np.array([s.count('REFLECT') for s in refs])
    masks={'all':np.ones(len(refs),dtype=bool),'active':steps>0,
           **{f'K{k}':budget==k for k in (1,2,3)},
           **{f'steps{k}':steps==k for k in (0,1,2,3)}}
    return refs,masks


def summarize(family,size,refs,masks):
    folder=paths[family][size]
    cfg=read(folder/'config.json')
    base=read(paths['shared'][size]/'config.json')
    template=read(paths['split']['333k']/'config.json')
    for k in ('training_samples','training_seed','validation_seed','seed','sampling','epochs','scale',
              'steps_per_epoch','batch_size','micro_batch_size','optimizer','lr','warmup','weight_decay','clip'):
        assert cfg[k]==template[k],k
    for k in ('width','ff_width','layers','heads'):
        assert cfg[k]==base[k],k
    assert cfg.get('split_sigma',False)==(family=='split') and 'mean_precision' not in cfg
    assert cfg['parameters']==base['parameters']+(cfg['width']+1 if family=='split' else 0)
    if size=='10m':
        assert (cfg['width'],cfg['layers'],cfg['heads'])==(352,6,8)
    train=lines(folder/'train.jsonl')
    epoch_logs=[t for t in train if t['step']%cfg['steps_per_epoch']==0]
    assert [r['epoch'] for r in epoch_logs]==[1,2,3] and train[-1]['step']==4695
    mem=read(folder/'memory.json')
    assert mem['returncode']==0
    m=read(folder/'validation/metrics.json')
    t,f=m['teacher_forced'],m['free']
    assert m['epoch']==3 and f['tolerance']==.1 and m['max_positions']==128
    rows=lines(folder/'validation/predictions.jsonl')
    assert len(rows)==len(refs)==f['samples'] and t['targets']==97273
    prefixes=[0,0,0]
    for q,r in zip(refs,rows):
        assert r['sequence'][:8]==q[:8] and r['reference_updates']==q.count('REFLECT')
        assert r['reference_point']==q[-3] and r['reference_value']==q[-2]
        r['point_hit']=r['parseable'] and r['point_error']<.1
        r['answer']=r['point_hit'] and r['value_error']<.1
        r['initial']=not r['replay_error'] or r['replay_error']['position']>10
        assert r['joint']==(r['legal'] and r['answer'])
        if r['reference_updates']==3:
            # A prefix stops just before the next REFLECT or RETURN, as in the archived fit.
            ends=[i for i,a in enumerate(q) if a in ('REFLECT','RETURN')][1:]
            errors=[r[k]['position'] for k in ('first_layout_error','replay_error') if r[k]]
            for i,end in enumerate(ends):
                prefixes[i]+=all(p>=end for p in errors)
    flags={k:np.array([r[k] for r in rows],dtype=np.int32)
           for k in ('parseable','initial','matched','point_hit','answer','legal','joint')}
    counts={g:dict(n=int(mask.sum()),**{k:int(v[mask].sum()) for k,v in flags.items()})
            for g,mask in masks.items()}
    for k in ('parseable','matched','legal','joint'):
        assert counts['all'][k]==f[k]
    assert counts['all']['answer']==f['thresholds']['0.1']['both']
    record=dict(config=cfg,counts=counts,teacher=t,train_s=train[-1]['seconds'],free_s=f['seconds'],
                train_nll=[r['joint_nll'] for r in epoch_logs],peak_gb=mem['peak_observed_footprint_bytes']/1e9,
                mean_updates=f['mean_updates'],three_step_prefix_passes=prefixes,
                first_layout_errors=f['first_layout_errors'])
    return record,flags


def paired(diff,rng):
    values,counts=np.unique(diff,return_counts=True)
    draws=rng.multinomial(len(diff),counts/len(diff),size=50000)@values
    return dict(delta_pp=round(float(diff.mean()*100),5),
                ci95_pp=np.percentile(100*draws/len(diff),[2.5,97.5]).tolist(),
                positive=int((diff>0).sum()),negative=int((diff<0).sum()))


def fits(runs):
    # Same fitting convention as the previous three-size single-sigma run.
    x=np.log10([r['config']['parameters']/1e6 for r in runs])
    X=np.column_stack((np.ones_like(x),x))
    result={}
    for k in ('nll','answer','joint'):
        if k=='nll':
            y=np.array([r['teacher']['joint_nll'] for r in runs])
            beta=np.linalg.lstsq(X,y,rcond=None)[0]
        else:
            y=np.array([r['counts']['all'][k]/r['counts']['all']['n'] for r in runs])
            beta=np.zeros(2)
            for _ in range(30):
                p=1/(1+np.exp(-X@beta))
                update=np.linalg.solve(X.T@((p*(1-p))[:,None]*X),X.T@(y-p))
                beta+=update
                if np.max(abs(update))<1e-10:break
        result[k]=dict(link='identity' if k=='nll' else 'logit',x=x.tolist(),
                       observed=y.tolist(),intercept=beta[0],slope=beta[1])
    return result


def analyze():
    root.mkdir(parents=True,exist_ok=True)
    refs,masks=reference()
    results=dict(models={},fits={},within={},split_minus_shared={},gain_difference={})
    flags={}
    rng=np.random.default_rng(46)
    pairs=(('333k','1m'),('1m','10m'),('333k','10m'))
    metrics=('answer','joint','matched','parseable','initial','point_hit','legal')
    for family in families:
        models=results['models'][family]={}
        for size in sizes:
            models[size],flags[family,size]=summarize(family,size,refs,masks)
            print(family,size,models[size]['counts']['all'],flush=True)
        results['fits'][family]=fits(list(models.values()))
        results['within'][family]={f'{a}_to_{b}':{k:paired(flags[family,b][k]-flags[family,a][k],rng)
                                    for k in metrics} for a,b in pairs}
    for size in sizes:
        results['split_minus_shared'][size]={k:paired(flags['split',size][k]-flags['shared',size][k],rng)
                                             for k in metrics}
    for a,b in pairs:
        gain=results['gain_difference'][f'{a}_to_{b}']={}
        for k in ('answer','joint','matched'):
            d1,d2=[flags[f,b][k]-flags[f,a][k] for f in families]
            gain[k]=paired(d2-d1,rng)
    with (root/'scaling.json').open('x') as out:
        json.dump(results,out,indent=2,allow_nan=False)


if __name__=='__main__':
    analyze()
