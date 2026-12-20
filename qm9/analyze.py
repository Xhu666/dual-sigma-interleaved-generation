import json
import numpy as np

fields=['completed','layout','valid','nonoverlap','joint','unpaired_ring']
rng=np.random.default_rng(47)


def paired(d,primary=False):
    # Multinomial sampling of the empirical per-molecule contrasts is equivalent
    # to resampling the paired IDs. It also covers the four-way interaction.
    values,counts=np.unique(d,return_counts=True)
    draws=rng.multinomial(len(d),counts/len(d),size=50000)@values
    pp=100*draws/len(d)
    result=dict(delta_pp=float(d.mean()*100),ci95_pp=np.quantile(pp,[.025,.975]).tolist())
    if primary:
        result['bonferroni3_pp']=np.quantile(pp,[.025/3,1-.025/3]).tolist()
    return result


def read(folder,filename):
    return json.loads((folder/filename).read_text())


def lines(folder,filename):
    with (folder/(filename+'.jsonl')).open() as f:
        for line in f:
            yield json.loads(line)
