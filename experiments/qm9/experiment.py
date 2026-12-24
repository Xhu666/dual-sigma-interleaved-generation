"""Train or evaluate one of six parameter-matched QM9 models."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from rdkit import RDLogger
from src.qm9_joint import DATA, scales
from src.qm9_ablation import padded
from src.qm9_spline import xyz_positions
from src.train import learning_rate
from models import Affine, FF, PAD, XYZ, records, vocab_for
from hybrid import Transfer, VARIANTS
from split_model import SplitSigma
from sampling import Sampler
import measure

ROOT = Path(__file__).resolve().parent
NAMES = ("split", "affine", *VARIANTS)


def build(name, vocab):
    if name in ("split", "affine"):
        FF["affine"] = 563
        return (SplitSigma if name == "split" else Affine)(vocab)
    FF["affine"] = 288
    return Transfer(vocab, name)


def gaussian_objective(m,batch,device):
    t,x=(v.to(device) for v in batch[:2])
    y,z=t[:,3:],x[:,3:]
    r,_=m(t[:,:-1],x[:,:-1],t[:,:-1].eq(XYZ))
    loss,_,_=m.nll(r[:,2:],y,z,y.eq(XYZ))
    nll=loss.masked_fill(y.eq(PAD),0.).sum()/y.ne(PAD).sum()
    return nll,nll.detach().reshape(1)


def diffusion_objective(m, batch, device, capacity):
    ids, vals, _, coord = batch
    t, x = ids.to(device), vals.to(device)
    y, z = t[:, 3:], x[:, 3:]
    scores, (h,), _ = m.predict(t[:, :-1],x[:, :-1])
    ce = F.cross_entropy(scores[:, 2:].flatten(0,1), y.flatten(), ignore_index=PAD)
    # CE includes XYZ, the diffusion loss is restricted to ground-truth coordinates.
    index, valid = xyz_positions(coord[:, 3:], capacity, device)
    ctx = h[:, 2:].flatten(0,1).index_select(0,index)
    v0 = z.flatten(0,1).index_select(0,index)
    time = torch.randint(1000,(len(index),),device=device)
    noise = torch.randn_like(v0)
    abar = m.ac[time,None]
    a,b = abar.sqrt(), (1-abar).sqrt()
    v_pred = m.denoise(a*v0+b*noise, time, ctx)
    mse = (v_pred-(a*noise-b*v0)).square().mean(-1)
    mse = mse.masked_fill(~valid,0.).sum()/valid.sum()
    return ce+mse, torch.stack((ce.detach(),mse.detach()))


def train(name, device, folder):
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'runs'/name/'config.json').read_text())
    cfg.update(device=device, torch=str(torch.__version__))
    rows=json.loads(DATA.read_text())['train']
    assert len(rows)==cfg['sizes']['train'] and vocab_for(rows)==cfg['vocab']
    assert scales(rows)==(cfg['alpha_scale'],cfg['xyz_scale'])
    device,seed,batch,epochs=cfg['device'],cfg['seed'],cfg['batch_size'],cfg['epochs']
    name=cfg['name']
    torch.manual_seed(seed)
    model=build(name,cfg['vocab']).to(device)
    assert sum(p.numel() for p in model.parameters())==cfg['parameters']
    data=records(rows,cfg)
    assert sum(len(x[3]) for x in data)==cfg['coords_per_epoch']
    assert sum(len(x[0])-3 for x in data)==cfg['targets_per_epoch']
    lengths=torch.tensor([len(r[0]) for r in data])
    packed=padded(data,"cpu")
    del data
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/'config.json').open('x') as f:
        json.dump(cfg,f,indent=2)
    print(json.dumps(cfg),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    rng=torch.Generator().manual_seed(seed)
    step=0
    start=perf_counter()
    with (folder/'train.jsonl').open('x') as log:
        for ep in range(1,epochs+1):
            sums=torch.zeros(len(cfg['losses']),device=device)
            for j,idx in enumerate(torch.randperm(len(rows),generator=rng).split(batch),1):
                length=int(lengths[idx].max())
                batch_data=[v.index_select(0,idx)[:,:length].contiguous() for v in packed]
                step+=1
                lr=learning_rate(step,cfg['steps'],cfg['warmup'],cfg['lr'])
                opt.param_groups[0]['lr']=lr
                opt.zero_grad(set_to_none=True)
                if name in VARIANTS:
                    loss,parts=diffusion_objective(model,batch_data,device,cfg['xyz_training_capacity'])
                else:
                    loss,parts=gaussian_objective(model,batch_data,device)
                loss.backward()
                sums+=parts
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'])
                opt.step()
                if step in (1,20) or step%100==0 or j==cfg['steps_per_epoch']:
                    avg=dict(zip(cfg['losses'],(sums/j).tolist()))
                    row=dict(name=name,epoch=ep,step=step,steps=cfg['steps'],**avg,lr=lr,
                             seconds=perf_counter()-start,mps_driver_gb=(torch.mps.driver_allocated_memory()/1e9 if device=='mps' else None))
                    line=json.dumps(row,allow_nan=False)
                    print(line,file=log,flush=True)
                    print(line,flush=True)
            torch.save(dict(epoch=ep,config=cfg,state=model.state_dict()),folder/f"epoch-{ep}.pt")


@torch.inference_mode()
def generate(name, device, folder, checkpoint):
    torch.set_num_threads(4)
    RDLogger.DisableLog("rdApp.*")
    checkpoint = checkpoint or ROOT / "runs" / name / "epoch-3.pt"
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    if cfg["name"] != name:
        raise ValueError("The checkpoint belongs to a different model.")
    model = build(name, cfg["vocab"])
    model.load_state_dict(saved["state"])
    sampler = Sampler(model.eval().to(device), cfg)
    test = json.loads(DATA.read_text())["test"]
    folder.mkdir(parents=True, exist_ok=True)
    teacher = {"split": measure.split_teacher, "affine": measure.affine_teacher}.get(name, measure.teacher)
    timing = {}
    for key, fn in (("teacher", teacher), ("free", measure.free), ("geometry", measure.geometry)):
        start = perf_counter()
        with (folder / (key + ".jsonl")).open("x") as f:
            fn(sampler, test, f)
        timing[key] = perf_counter() - start
    with (folder / "times.json").open("x") as f:
        json.dump(dict(seconds=timing, batch=measure.BATCH, draw_seed=measure.SEED, geometry_seed=47), f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["train", "generate"])
    ap.add_argument("model", choices=NAMES)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--checkpoint", type=Path, help="Use a different trained checkpoint for generation.")
    args = ap.parse_args()
    folder = args.output or ROOT / "work" / args.model
    if args.action == "train":
        train(args.model, args.device, folder)
    else:
        generate(args.model, args.device, folder, args.checkpoint)
