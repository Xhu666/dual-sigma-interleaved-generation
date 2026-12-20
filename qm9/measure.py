"""Reference-prefix diagnostics, free generation and fixed-symbol geometry."""
import json
from pathlib import Path
import numpy as np
from src.qm9_ablation import padded
from models import PAD, XYZ, records
from sampling import score, separated

BATCH = 1024
SEED = 2026


def coordinate_errors(actual, pred):
    raw = pred - actual
    raw_norm = np.linalg.norm(raw, axis=-1)
    centered_pred = pred - pred.mean(0)
    centered_actual = actual - actual.mean(0)
    left, _, right = np.linalg.svd(centered_pred.T @ centered_actual)
    correction = np.eye(3)
    correction[2, 2] = np.sign(np.linalg.det(left @ right))
    aligned = centered_pred @ left @ correction @ right
    displacement = np.linalg.norm(aligned - centered_actual, axis=-1)
    first, second = np.triu_indices(len(pred), 1)
    pred_dist = np.linalg.norm(centered_pred[first] - centered_pred[second], axis=-1)
    actual_dist = np.linalg.norm(centered_actual[first] - centered_actual[second], axis=-1)
    pair_mae = float(np.mean(np.abs(pred_dist - actual_dist))) if len(first) else 0.
    return (float(np.sqrt((displacement ** 2).mean())), pair_mae,
            int((displacement < .5).sum()), len(displacement),
            float(np.abs(raw).mean()), float(np.sqrt(np.mean(np.sum(raw ** 2, axis=-1)))),
            int((raw_norm < .5).sum()))


def write(f, row):
    print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)


def free(sampler,test,f):
    for start in range(0,len(test),BATCH):
        subset=test[start:start+BATCH]
        alpha=[r[1] for r in subset]
        streams,xyz=sampler.roll(alpha, [SEED,start])
        for row,ids,values in zip(subset,streams,xyz,strict=True):
            result=score(ids,values,sampler.cfg['vocab'])
            write(f,dict(id=row[0],alpha=row[1],**result))
        f.flush()
        print('free',min(start+BATCH,len(test)),len(test),flush=True)


def teacher(sampler,test,f):
    vocab=sampler.cfg['vocab']
    sigma={"before_xyz":[], "before_symbol":[]}
    assert vocab[13:19]==list("123456")
    rings=np.zeros(len(vocab),dtype=np.int64)
    rings[13:19]=1<<np.arange(6)
    sizes=np.array([x.bit_count() for x in range(64)])
    for start in range(0,len(test),128):
        rows=test[start:start+128]
        ts,x,atom,coord=padded(records(rows,sampler.cfg),'cpu')
        t=ts[:,:-1].to(sampler.dev)
        scores,(h,),_=sampler.m.predict(t,x[:,:-1].to(sampler.dev))
        logits=scores[:,2:].cpu()
        y=ts[:,3:].numpy()
        valid=y!=PAD
        numeric=coord[:,3:].numpy()
        sym=valid & ~numeric
        if sampler.m.integrated:
            m=sampler.m.core
            scale=(m.log_sigma+m.sigma_delta(h)[:,2:,0]).exp().cpu().numpy()
            sigma["before_xyz"].append(scale[numeric])
            sigma["before_symbol"].append(scale[sym])
        # Two type decisions: XYZ vs the combined symbol mass, and top-1 object.
        top=logits.argmax(-1).numpy()
        prob=logits.softmax(-1)[...,XYZ].numpy()
        error=(prob>=.5)!=numeric
        errmass=np.where(numeric,1-prob,prob)
        wrongtop=((top==XYZ)!=numeric)&valid
        hit=(top==y)
        prev=ts[:,2:-1].numpy()
        opened=np.bitwise_xor.accumulate(rings[prev],axis=1)
        closure=(opened & rings[y])!=0
        multiple=closure & (prev==XYZ) & (sizes[opened]>=2)
        columns=dict(targets=valid,coords=numeric,discrete=sym,
                     type_errors=error&valid,missed_xyz=(prob<.5)&numeric,
                     false_xyz=(prob>=.5)&sym,top_type_errors=wrongtop,
                     expected_errors=errmass*valid,discrete_hits=hit&sym,
                     atoms=atom[:,3:].numpy(),atom_hits=atom[:,3:].numpy()&hit,
                     closures=closure,closure_hits=closure&hit,
                     multiple=multiple,multiple_hits=multiple&hit)
        sums={k:v.sum(axis=1) for k,v in columns.items()}
        for i,row in enumerate(rows):
            write(f,dict(id=row[0],**{k:v[i].item() for k,v in sums.items()}))
    if sampler.m.integrated:
        quantiles={}
        for group,parts in sigma.items():
            values=np.concatenate(parts)
            quantiles[group]=dict(n=len(values),p05_p50_p95=np.quantile(values,[.05,.50,.95]).tolist(),
                                  mean=float(values.mean()),sd=float(values.std()))
        with (Path(f.name).parent/'sigma.json').open("x") as fp:
            json.dump(quantiles,fp,indent=2,allow_nan=False)


def geometry(sampler,test,f):
    chosen=np.random.RandomState(47).choice(len(test),1024,replace=False)
    for start in range(0,len(chosen),BATCH):
        subset=[test[i] for i in chosen[start:start+BATCH]]
        t=padded(records(subset,sampler.cfg),'cpu')[0][:,3:].numpy()
        ids,xyz=sampler.roll([r[1] for r in subset],[SEED,1,start],fixed_tokens=t)
        for row,tokens,coords in zip(subset,ids,xyz,strict=True):
            prediction=coords[tokens==XYZ].astype(float)
            actual=np.asarray(row[3])
            assert prediction.shape==actual.shape and np.isfinite(prediction).all()
            rmsd,mae,*_=coordinate_errors(actual,prediction)
            write(f,dict(id=row[0],atoms=len(actual),rmsd=rmsd,pair_mae=mae,
                         nonoverlap=separated(prediction),xyz=prediction.tolist()))




def split_teacher(sampler,test,f):
    vocab=sampler.cfg['vocab']
    sigma={key:[] for key in ("slot_before_xyz","slot_before_symbol","xyz_before_xyz","slot_first","xyz_first")}
    assert vocab[13:19]==list("123456")
    rings=np.zeros(len(vocab),dtype=np.int64)
    rings[13:19]=1<<np.arange(6)
    sizes=np.array([x.bit_count() for x in range(64)])
    for start in range(0,len(test),128):
        rows=test[start:start+128]
        ts,x,atom,coord=padded(records(rows,sampler.cfg),'cpu')
        t=ts[:,:-1].to(sampler.dev)
        r,_=sampler.m(t,x[:,:-1].to(sampler.dev),t.eq(XYZ))
        masses=sampler.m.joint_masses(r)[0]
        scores=masses[...,:-1].clone()
        scores[...,XYZ]=masses[...,-1]
        logits=scores[:,2:].cpu()
        y=ts[:,3:].numpy()
        valid=y!=PAD
        numeric=coord[:,3:].numpy()
        sym=valid & ~numeric
        slot,xyz=r[:,2:,-2:].exp().cpu().numpy().transpose(2,0,1)
        assert numeric[:,1].all() and atom[:,3].all()
        sigma["slot_before_xyz"].append(slot[numeric])
        sigma["slot_before_symbol"].append(slot[sym])
        sigma["xyz_before_xyz"].append(xyz[numeric])
        sigma["slot_first"].append(slot[:,1])
        sigma["xyz_first"].append(xyz[:,1])
        # Two type decisions: XYZ vs the combined symbol mass, and top-1 object.
        top=logits.argmax(-1).numpy()
        prob=logits.softmax(-1)[...,XYZ].numpy()
        error=(prob>=.5)!=numeric
        errmass=np.where(numeric,1-prob,prob)
        wrongtop=((top==XYZ)!=numeric)&valid
        hit=(top==y)
        prev=ts[:,2:-1].numpy()
        opened=np.bitwise_xor.accumulate(rings[prev],axis=1)
        closure=(opened & rings[y])!=0
        multiple=closure & (prev==XYZ) & (sizes[opened]>=2)
        columns=dict(targets=valid,coords=numeric,discrete=sym,
                     type_errors=error&valid,missed_xyz=(prob<.5)&numeric,
                     false_xyz=(prob>=.5)&sym,top_type_errors=wrongtop,
                     expected_errors=errmass*valid,discrete_hits=hit&sym,
                     atoms=atom[:,3:].numpy(),atom_hits=atom[:,3:].numpy()&hit,
                     closures=closure,closure_hits=closure&hit,
                     multiple=multiple,multiple_hits=multiple&hit)
        sums={k:v.sum(axis=1) for k,v in columns.items()}
        for i,row in enumerate(rows):
            write(f,dict(id=row[0],**{k:v[i].item() for k,v in sums.items()}))
    quantiles={}
    for group,parts in sigma.items():
        values=np.concatenate(parts)
        quantiles[group]=dict(n=len(values),p05_p50_p95=np.quantile(values,[.05,.50,.95]).tolist(),
                              mean=float(values.mean()),sd=float(values.std()))
    with (Path(f.name).parent/'sigma.json').open("x") as fp:
        json.dump(quantiles,fp,indent=2,allow_nan=False)


def affine_teacher(sampler,test,f):
    vocab=sampler.cfg['vocab']
    sigma={"before_xyz":[], "before_symbol":[]}
    assert vocab[13:19]==list("123456")
    rings=np.zeros(len(vocab),dtype=np.int64)
    rings[13:19]=1<<np.arange(6)
    sizes=np.array([x.bit_count() for x in range(64)])
    for start in range(0,len(test),128):
        rows=test[start:start+128]
        ts,x,atom,coord=padded(records(rows,sampler.cfg),'cpu')
        t=ts[:,:-1].to(sampler.dev)
        scores,(_,conditional_sigma),_=sampler.m.predict(t,x[:,:-1].to(sampler.dev))
        logits=scores[:,2:].cpu()
        y=ts[:,3:].numpy()
        valid=y!=PAD
        numeric=coord[:,3:].numpy()
        sym=valid & ~numeric
        scale=conditional_sigma[:,2:,0].cpu().numpy()
        sigma["before_xyz"].append(scale[numeric])
        sigma["before_symbol"].append(scale[sym])
        # Two type decisions: XYZ vs the combined symbol mass, and top-1 object.
        top=logits.argmax(-1).numpy()
        prob=logits.softmax(-1)[...,XYZ].numpy()
        error=(prob>=.5)!=numeric
        errmass=np.where(numeric,1-prob,prob)
        wrongtop=((top==XYZ)!=numeric)&valid
        hit=(top==y)
        prev=ts[:,2:-1].numpy()
        opened=np.bitwise_xor.accumulate(rings[prev],axis=1)
        closure=(opened & rings[y])!=0
        multiple=closure & (prev==XYZ) & (sizes[opened]>=2)
        columns=dict(targets=valid,coords=numeric,discrete=sym,
                     type_errors=error&valid,missed_xyz=(prob<.5)&numeric,
                     false_xyz=(prob>=.5)&sym,top_type_errors=wrongtop,
                     expected_errors=errmass*valid,discrete_hits=hit&sym,
                     atoms=atom[:,3:].numpy(),atom_hits=atom[:,3:].numpy()&hit,
                     closures=closure,closure_hits=closure&hit,
                     multiple=multiple,multiple_hits=multiple&hit)
        sums={k:v.sum(axis=1) for k,v in columns.items()}
        for i,row in enumerate(rows):
            write(f,dict(id=row[0],**{k:v[i].item() for k,v in sums.items()}))
    quantiles={}
    for group,parts in sigma.items():
        values=np.concatenate(parts)
        quantiles[group]=dict(n=len(values),p05_p50_p95=np.quantile(values,[.05,.50,.95]).tolist(),
                              mean=float(values.mean()),sd=float(values.std()))
    with (Path(f.name).parent/'sigma.json').open("x") as fp:
        json.dump(quantiles,fp,indent=2,allow_nan=False)
