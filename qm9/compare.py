"""Molecule-paired contrasts, always split sigma minus the archived comparator."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from analyze import read,lines,paired,fields
from models import XYZ
from src.qm9_ablation import AT

root=Path(__file__).resolve().parent
groups={name: root/'runs'/name for name in ('split','affine','unigenx','value','integral','both')}
rng=np.random.default_rng(47)


def misses(row,atoms):
    stream=row['stream']
    idx=[i for i,t in enumerate(stream) if t in atoms]
    # The archived score counts observed transitions only. A terminal atom at
    # the length cap is already penalized by completed=False and layout=False.
    missing=[i for i in idx if i+1<len(stream) and stream[i+1]!=XYZ]
    assert len(missing)==row['missing']
    return bool(missing and missing[0]==idx[0])


def summary():
    result=dict(groups={},split_minus={})
    first=read(root,'first_xyz.json')
    outcomes,geometry={},{}
    geo_draws=rng.integers(1024,size=(10000,1024),dtype=np.int32)
    for name,folder in groups.items():
        cfg=read(folder,'config.json')
        train=list(lines(folder,'train'))
        times=read(folder,'times.json')
        rows=list(lines(folder,'free'))
        keys=[(row['id'],row['alpha']) for row in rows]
        geo=list(lines(folder,'geometry'))
        geokeys=[(r['id'],r['atoms']) for r in geo]
        if name=='split':
            ref_cfg=cfg
            inputs=keys
            coordinates=geokeys
            assert len(set(k[0] for k in keys))==len(keys)==13219 and len(coordinates)==1024
        else:
            assert keys==inputs and geokeys==coordinates
            if name=='affine':
                assert cfg['parameters']+73==ref_cfg['parameters']
                assert all(cfg[k]==ref_cfg[k] for k in cfg if k not in ('name','parameters'))
            for field in ('seed','vocab','sizes','epochs','width','heads','layers','layout','slot_choice',
                          'alpha_scale','xyz_scale','batch_size','steps','steps_per_epoch','optimizer',
                          'lr','warmup','clip','weight_decay','targets_per_epoch','coords_per_epoch','max_train_length'):
                assert cfg[field]==ref_cfg[field],field
        assert times['batch']==1024 and times['draw_seed']==2026 and times['geometry_seed']==47
        assert [row['epoch'] for row in train if row['step']%827==0]==[1,2,3] and train[-1]['step']==cfg['steps']==2481
        labels=outcomes[name]={k:np.array([r[k] for r in rows],dtype=int) for k in fields}
        atoms={i for i,t in enumerate(cfg['vocab']) if AT.fullmatch(t)}
        labels['first_missing']=np.array([misses(row,atoms) for row in rows],dtype=int)
        assert int(labels['first_missing'].sum())==first[name]['free_first_missing']
        assert np.array_equal(labels['joint'],labels['layout']*labels['valid']*labels['nonoverlap'])
        s=dict(n=len(rows),**{k:int(v.sum()) for k,v in labels.items()},
               layout_valid=int((labels['layout']*labels['valid']).sum()),
               missing=sum(r['missing']>0 for r in rows),extra=sum(r['extra']>0 for r in rows),
               mean_atoms=float(np.mean([r['atom_count'] for r in rows])),
               mean_steps=float(np.mean([len(r['stream']) for r in rows])),
               unique_joint_strings=len({r['smiles'] for r in rows if r['joint']}),
               joint_under_ten=sum(r['joint'] and r['atom_count']<10 for r in rows),
               alpha_atom_corr=float(np.corrcoef([r['alpha'] for r in rows],[r['atom_count'] for r in rows])[0,1]))
        sums=Counter()
        for (idx,_),row in zip(inputs,lines(folder,'teacher'),strict=True):
            assert row.pop('id')==idx
            sums.update(row)
        assert [sums[k] for k in ['targets','coords','atoms','closures','multiple']]==[754258,237835,237835,21283,8399]
        geo_arr=geometry[name]={k:np.array([x[k] for x in geo],float) for k in ('rmsd','pair_mae','nonoverlap')}
        info=result['groups'][name]=dict(params=cfg['parameters'],ff=cfg['ff_width'],train_seconds=train[-1]['seconds'],
             seconds=times['seconds'],free=s,teacher=dict(sums),geometry={k:float(v.mean()) for k,v in geo_arr.items()})
        info['first_xyz']=first[name]
        if cfg['integrated_logits']:
            info['sigma']=read(folder,'sigma.json')
        if name!='split':
            comparison=result['split_minus'][name]={}
            for k in labels:
                diff=outcomes['split'][k]-labels[k]
                comparison[k]=dict(**paired(diff),only_split=int((diff==1).sum()),only_other=int((diff==-1).sum()))
            for k in ('rmsd','pair_mae'):
                diff=geometry['split'][k]-geo_arr[k]
                comparison[k]=dict(delta=float(diff.mean()),ci95=np.quantile(diff[geo_draws].mean(1),[.025,.975]).tolist())
            print(name,comparison['joint'])
        print(name,s)
    (root/'work').mkdir(exist_ok=True)
    with (root/'work'/'comparison.json').open('w') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    summary()
