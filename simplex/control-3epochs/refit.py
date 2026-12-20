"""Replay the fixed-budget 3 + 2 prediction test and the five-size fits."""
import csv, json, math, sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from simplex.solver import PREFIX
from simplex.scoring import kind, TOL, NUM, XY

order = ("333k", "1m", "3.16m", "10m", "31.6m")
folders = {s: here / s for s in order}
root = here
old = here.parent / "data"
target = here.parent / "work" / "control-3epochs"

def read(file):
    return json.loads(file.read_text())


def lines(file):
    with file.open() as stream:
        return [json.loads(s) for s in stream]


def reference():
    refs=[r['sequence'] for r in lines(old/'short-validation.jsonl')]
    assert len(refs)==5000
    budget=np.array([s[7] for s in refs])
    steps=np.array([s.count('REFLECT') for s in refs])
    masks={'all':np.ones(len(refs),dtype=bool),'active':steps>0,
           **{f'K{k}':budget==k for k in (1,2,3)},
           **{f'steps{k}':steps==k for k in (0,1,2,3)}}
    return refs,masks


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


def wrong_value(got,ref,tag):
    if tag==XY:
        return math.dist(got,ref)>=TOL
    return tag==NUM and abs(got-ref)>=TOL


def lengths(row,q):
    """Return numbers of correct objects. Serialized error indices are zero-based."""
    gold=q[PREFIX:]
    pred=row['sequence'][PREFIX:]
    n=len(gold)
    assert gold[-4]=='RETURN' and gold[-1]=='<EOS>'
    layout=row['first_layout_error']
    replay=row['replay_error']
    # Number of valid outputs up to (but excluding) the first recorded error.
    p_layout=layout['position']-PREFIX if layout else n
    p_replay=replay['position']-PREFIX if replay else n
    good=min(n,p_layout,p_replay)
    direct=n
    final=n
    for j,item in enumerate(gold):
        if j>=len(pred) or kind(pred[j])!=kind(item):
            assert j==p_layout
            direct=min(direct,j)
            break
        if wrong_value(pred[j],item,kind(item)):
            direct=min(direct,j)
            if j in (n-3,n-2):
                final=min(final,j)
    joint=min(good,final)
    assert 0<=joint<=good<=n and (good==n)==row['legal'] and (joint==n)==row['joint']
    if joint==n:
        reason='complete'
    elif joint==p_layout:
        reason='instruction_or_type'
    elif joint==p_replay:
        reason='replay'
    else:
        reason='final_tolerance'
    return {'joint':joint,'replay':good,'reference':direct},reason


def power_fit(x, y):
    """Fit floor + A * (N/1M)^(-alpha) in NLL units, with x = log10(N/1M)."""
    x = np.asarray(x)*np.log(10.)
    y = np.asarray(y)

    def profile(alpha):
        z = np.exp(-alpha*x)
        design = np.column_stack((np.ones_like(z), z))
        floor, amp = np.linalg.lstsq(design, y, rcond=None)[0]
        return float(np.sum((floor + amp*z - y)**2)), float(floor), float(amp)

    # Profile out both linear coefficients; refine the best interval on a log grid.
    grid = np.geomspace(1e-5, 20., 301)
    i = int(np.argmin([profile(a)[0] for a in grid]))
    lo,hi = grid[max(0,i-1)],grid[min(i+1,len(grid)-1)]
    for _ in range(80):
        left,right = (2*lo+hi)/3, (lo+2*hi)/3
        if profile(left)[0] < profile(right)[0]:
            hi = right
        else:
            lo = left
    alpha = float((lo+hi)/2)
    _,floor,amp = profile(alpha)
    return dict(link='power',floor=floor,amplitude=amp,alpha=alpha)


def estimate(model, params):
    n = np.asarray(params)/1e6
    if model['link'] == 'power':
        return model['floor'] + model['amplitude'] * n**(-model['alpha'])
    y = model['intercept'] + model['slope']*np.log10(n)
    return 1/(1+np.exp(-y)) if model['link']=='logit' else y


def add_curves(fits, prefix):
    x = fits['nll']['x']
    slope, intercept = np.polyfit(x,prefix,1)
    return {**fits, 'power_nll':power_fit(x,fits['nll']['observed']),
            'prefix':dict(link='identity',intercept=float(intercept),slope=float(slope),
                          x=x,observed=prefix)}


frozen=read(here/'forecast.json')
new=frozen['forecasts']
template=read(here/'10m/config.json')
peak_gb={r['size']:float(r['peak_gb']) for r in csv.DictReader((here/'results.csv').open(encoding='utf-8-sig'))}

def measure(size, refs, masks):
    folder = folders[size]
    cfg = read(folder/'config.json')
    for k in ('training_samples','training_seed','validation_seed','seed','epochs','sampling',
              'batch_size','micro_batch_size','steps_per_epoch','lr','optimizer','weight_decay',
              'clip','warmup','split_sigma','scale','device'):
        assert cfg[k] == template[k], (size,k)
    if size in new:
        for k in ('parameters','layers','heads','width','ff_width'):
            assert cfg[k] == new[size][k]
    logs = lines(folder/'train.jsonl')
    ends = [r for r in logs if r['step'] % cfg['steps_per_epoch']==0]
    assert [r['epoch'] for r in ends] == [1,2,3] and logs[-1]['step']==4695
    metrics = read(folder/'validation/metrics.json')
    teacher,free = metrics['teacher_forced'],metrics['free']
    assert metrics['epoch']==3 and metrics['max_positions']==128 and free['tolerance']==.1
    assert free['samples']==len(refs)==5000 and teacher['targets']==97273
    rows = lines(folder/'validation/predictions.jsonl')
    for q,r in zip(refs,rows,strict=True):
        assert q[:PREFIX]==r['sequence'][:PREFIX] and q.count('REFLECT')==r['reference_updates']
        assert q[-3]==r['reference_point'] and q[-2]==r['reference_value']
        r['answer'] = r['parseable'] and max(r['point_error'],r['value_error']) < .1
        assert r['joint'] == (r['answer'] and r['legal'])
        r['prefix'] = lengths(r,q)[0]['joint']
    flags = {k:np.array([r[k] for r in rows],int)
             for k in ('parseable','matched','answer','legal','joint','prefix')}
    counts = {g:dict(n=int(m.sum()),mean_prefix=float(flags['prefix'][m].mean()),
                     **{k:int(v[m].sum()) for k,v in flags.items() if k!='prefix'})
              for g,m in masks.items()}
    for k in ('parseable','matched','legal','joint'):
        assert counts['all'][k]==free[k]
    assert counts['all']['answer']==free['thresholds']['0.1']['both']
    return dict(config=cfg,teacher=teacher,counts=counts,train_s=logs[-1]['seconds'],
                free_s=free['seconds'],peak_gb=peak_gb[size],
                train_nll=[e['joint_nll'] for e in ends]), flags


def errors(observed,predicted):
    y = np.asarray(observed)
    d = y - np.asarray(predicted)
    stats = dict(actual_minus_predicted=d.tolist(),mae=float(np.abs(d).mean()),
                 rmse=float(np.sqrt(np.mean(d**2))))
    if len(y)>2:
        stats['r2'] = float(1-(d@d)/np.sum((y-y.mean())**2))
    return stats


def leave_one_out(params,y):
    x = np.log10(params/1e6)
    estimates = {'power_nll':[], 'nll':[]}
    exponents = []
    for i,p in enumerate(params):
        keep = np.arange(len(x))!=i
        model = power_fit(x[keep],y[keep])
        exponents.append(model['alpha'])
        estimates['power_nll'].append(float(estimate(model,p)))
        estimates['nll'].append(float(np.polyval(np.polyfit(x[keep],y[keep],1),x[i])))
    scores = {k:dict(predicted=vals,**errors(y,vals)) for k,vals in estimates.items()}
    scores['power_nll']['alpha_by_omitted_size'] = dict(zip(order,exponents))
    return scores


def analyze():
    refs,masks = reference()
    models,flags = {},{}
    for size in order:
        models[size],flags[size] = measure(size,refs,masks)
    runs = list(models.values())
    params = np.array([r['config']['parameters'] for r in runs])
    curves = add_curves(fits(runs),[r['counts']['all']['mean_prefix'] for r in runs])
    held = [i for i,s in enumerate(order) if s in new]
    calibration = [i for i,s in enumerate(order) if s not in new]
    rows = [dict(size=s,parameters=int(params[i]),new_size=s in new,train_s=r['train_s'],
                 free_s=r['free_s'],peak_gb=r['peak_gb']) for i,(s,r) in enumerate(models.items())]
    fit_score,forecast_score = {},{}
    for k,curve in curves.items():
        actual = np.array(curves['nll' if k=='power_nll' else k]['observed'])
        if k!='power_nll':
            np.testing.assert_allclose(actual[calibration],frozen['curves'][k]['observed'])
        predicted = np.array([new[order[i]]['predictions'][k] for i in held])
        np.testing.assert_allclose(predicted,estimate(frozen['curves'][k],params[held]))
        fitted = estimate(curve,params)
        forecast_score[k] = errors(actual[held],predicted)
        fit_score[k] = errors(actual,fitted)
        for i,r in enumerate(rows):
            if k!='power_nll':
                r[k] = actual[i]
            r[k+'_fit5'] = fitted[i]
            r[k+'_forecast'] = ''
            r[k+'_error'] = ''
            if i in held:
                pre = predicted[held.index(i)]
                r[k+'_forecast'] = pre
                r[k+'_error'] = actual[i]-pre
    rng=np.random.default_rng(46)
    changes = {a+'_to_'+b:{group:{k:paired((flags[b][k]-flags[a][k])[masks[group]],rng)
                                  for k in ('answer','joint')} for group in ('all','active')}
               for a,b in zip(order,order[1:])}
    result = dict(order=order,new_sizes=[order[i] for i in held],models=models,
                  curves=curves,fit_errors=fit_score,forecast_errors=forecast_score,
                  leave_one_out=leave_one_out(params,np.array(curves['nll']['observed'])),
                  paired_changes=changes)
    target.mkdir(parents=True,exist_ok=True)
    with (target/'results.json').open('w') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    with (target/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    print(json.dumps({k:result[k] for k in ('fit_errors','forecast_errors','leave_one_out')},indent=2))


if __name__=='__main__':
    analyze()
