"""Compare paired autonomous results by input budget, excluding early exits separately."""
from pathlib import Path
from statistics import mean, stdev
import math,json

base=Path(__file__).resolve().parent
def rows(directory):
    return [json.loads(line) for line in (directory/'validation'/'predictions.jsonl').open()]
def describe(r):
    return dict(n=len(r),parsed=sum(a['parseable'] for a in r),matched=sum(a['matched'] for a in r),legal=sum(a['legal'] for a in r),
        joint=sum(a['joint'] for a in r),endpoint=sum(a['parseable'] and a['point_error']<.1 for a in r),
        answer=sum(a['parseable'] and max(a['point_error'],a['value_error'])<.1 for a in r))
def compare(left,right):
    assert len(left)==len(right)==5000
    for x,y in zip(left,right):
        assert x['sequence'][:8]==y['sequence'][:8] and x['reference_updates']==y['reference_updates']
    groups=dict(all=lambda a:True,nonzero=lambda a:a['reference_updates']>0)
    for k in range(1,4):
        groups[f'K{k}']=lambda a,k=k:a['sequence'][7]==k
        groups[f'K{k}_active']=lambda a,k=k:a['sequence'][7]==k and a['reference_updates']>0
    for k in range(4):
        groups[f'updates{k}']=lambda a,k=k:a['reference_updates']==k
    out={}
    for name,include in groups.items():
        a,b=([r for r in group if include(r)] for group in (left,right))
        if not a:continue
        d=[y['joint']-x['joint'] for x,y in zip(a,b)]
        margin=1.96*stdev(d)/math.sqrt(len(d))
        out[name]=dict(small=describe(a),large=describe(b),paired_delta_pp=[round(z*100,3) for z in (mean(d),mean(d)-margin,mean(d)+margin)])
    return out

if __name__=='__main__':
    report=compare(rows(base/'333k'),rows(base/'1m'))
    print(json.dumps(report,indent=2))
