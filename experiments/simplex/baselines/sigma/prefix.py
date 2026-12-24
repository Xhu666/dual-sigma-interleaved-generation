"""Consecutive correct generated objects before the first error on each problem."""
import csv
import json
from collections import Counter
import math

import numpy as np

from baselines.sigma.analyze import root, paths, reference, sizes, families, lines, read
from simplex.scoring import kind, TOL, NUM, XY
from simplex.solver import PREFIX

MODES=('joint','replay','reference')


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


def summarize(p,n):
    p=np.asarray(p)
    hist=[]
    for j in range(int(n.max())+1):
        ended=int(((p==j)&(n==j)).sum())
        failed=int(((p==j)&(p<n)).sum())
        hist.append(dict(length=j,completed=ended,failed_next=failed,total=ended+failed))
    positions=[]
    for j in range(1,int(n.max())+1):
        eligible=int((n>=j).sum())
        entered=int(((n>=j)&(p>=j-1)).sum())
        correct=int((p>=j).sum())
        ended=int(((n<j)&(p==n)).sum())
        assert entered-correct==hist[j-1]['failed_next']
        positions.append(dict(position=j,eligible=eligible,entered=entered,correct_through=correct,
                              first_wrong=entered-correct,completed_before=ended,
                              among_eligible=correct/eligible,among_entered=correct/entered if entered else None))
    assert sum(r['total'] for r in hist)==len(n)
    assert sum(r['correct_through'] for r in positions)==int(p.sum())
    return dict(n=len(n),complete=int((p==n).sum()),mean=float(p.mean()),median=float(np.median(p)),
                q25_q75_p90=np.quantile(p,[.25,.75,.9]).tolist(),max=int(p.max()),
                mean_fraction=float((p/n).mean()),histogram=hist,positions=positions)


def write_csv(name,rows):
    with (root/name).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    refs,masks=reference()
    n=np.array([len(q)-PREFIX for q in refs])
    answers=read(root/'scaling.json')
    allrows=[dict(line=i+1,budget=q[7],updates=q.count('REFLECT'),reference_length=len(q)-PREFIX)
             for i,q in enumerate(refs)]
    result={'reference_lengths':dict(Counter(n.tolist())),'models':{},'paired_mean_delta':{}}
    raw={}
    hist,positions=[],[]
    for size in sizes:
        for family in families:
            key=family+'_'+size
            records=lines(paths[family][size]/'validation/predictions.jsonl')
            values={mode:[] for mode in MODES}
            reasons=Counter()
            for i,(row,q) in enumerate(zip(records,refs,strict=True)):
                assert row['sequence'][:PREFIX]==q[:PREFIX]
                lengths_i,reason=lengths(row,q)
                reasons[reason]+=1
                for mode,v in lengths_i.items():
                    values[mode].append(v)
                    allrows[i][key+'_'+mode]=v
                j=lengths_i['joint']
                allrows[i][key+'_first_wrong']=j+1 if j<n[i] else ''
                allrows[i][key+'_expected']=kind(q[PREFIX+j]) if j<n[i] else ''
                allrows[i][key+'_reason']=reason
            raw[key]=np.array(values['joint'])
            by_mode=result['models'][key]={}
            for mode in MODES:
                group=by_mode[mode]=summarize(values[mode],n)
                for r in group['histogram']:
                    hist.append(dict(size=size,model=family,criterion=mode,**r))
                for r in group['positions']:
                    positions.append(dict(size=size,model=family,criterion=mode,**r))
            assert by_mode['joint']['complete']==answers['models'][family][size]['counts']['all']['joint']
            assert by_mode['replay']['complete']==answers['models'][family][size]['counts']['all']['legal']
            by_mode['first_failure']=dict(reasons)
            by_mode['mean_by_updates']={group:float(raw[key][masks[group]].mean()) for group in ('active','steps0','steps1','steps2','steps3')}
            print(key, {k:v for k,v in by_mode['joint'].items() if k not in ('histogram','positions')})
    rng=np.random.default_rng(46)
    comparisons=[('split_'+s,'shared_'+s) for s in sizes]
    comparisons+=[(f+'_'+b,f+'_'+a) for f in families for a,b in [('333k','1m'),('1m','10m'),('333k','10m')]]
    for a,b in comparisons:
        diff=raw[a]-raw[b]
        vals,counts=np.unique(diff,return_counts=True)
        boot=(rng.multinomial(len(n),counts/len(n),size=50000)@vals)/len(n)
        result['paired_mean_delta'][a+'_minus_'+b]=dict(delta=float(diff.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                 longer=int((diff>0).sum()),tied=int((diff==0).sum()),shorter=int((diff<0).sum()))
    write_csv('prefix-per-problem.csv',allrows)
    write_csv('prefix-histogram.csv',hist)
    write_csv('prefix-by-position.csv',positions)
    with (root/'prefix.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
