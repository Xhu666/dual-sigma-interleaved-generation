"""Same-size contrasts by actual number of updates in the reference solution."""
import json
import numpy as np
from baselines.sigma.analyze import lines, paths, paired, reference, sizes, families, root

refs,masks=reference()
scopes=['active','steps0','steps1','steps2','steps3']
rng=np.random.default_rng(46)
results={}
for size in sizes:
    flags={}
    for family in families:
        rows=lines(paths[family][size]/'validation/predictions.jsonl')
        assert len(rows)==len(refs) and all(q[:8]==r['sequence'][:8] for q,r in zip(refs,rows))
        flags[family]={'answer':np.array([r['parseable'] and max(r['point_error'],r['value_error'])<.1 for r in rows],int),
                       'joint':np.array([r['joint'] for r in rows],int)}
    by_group=results[size]={}
    for name in scopes:
        mask=masks[name]
        by_group[name]=dict(n=int(mask.sum()))
        for metric in ('answer','joint'):
            a,b=(flags[k][metric][mask] for k in families)
            by_group[name][metric]=dict(shared=int(a.sum()),split=int(b.sum()),**paired(b-a,rng))
    print(size,by_group['active'])
with (root/'iterations.json').open('x') as f:
    json.dump(results,f,indent=2,allow_nan=False)
