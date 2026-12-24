"""Replay the fixed-budget scaling experiment, independently of early stopping."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from simplex.data import Batches, validation_rows
from simplex.joint_mixed import MixedDecoder, SplitSigmaDecoder, PAD, PREFIX
from simplex.evaluate import evaluate
from simplex.runtime import check_memory

base=Path(__file__).resolve().parent

def learning_rate(step, total_steps, warmup, peak):
    if step <= warmup:
        return peak * step / max(warmup, 1)
    fraction = (step - warmup) / max(total_steps - warmup, 1)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)



def pilot(size, device, out, *, shared=False):
    torch.set_num_threads(4)
    archive=base/'baselines'/'shared' if shared else base/'control-3epochs'
    cfg=json.loads((archive/size/'config.json').read_text())
    cfg.update(device=device,torch=str(torch.__version__))
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(cfg['seed'])
    with (base/'data/short-train.jsonl').open(encoding='utf-8') as f:
        rows=[json.loads(r)['sequence'] for r in f]
    data=Batches(rows, cfg['scale'])
    del rows
    decoder=MixedDecoder if shared else SplitSigmaDecoder
    model=decoder(**{k:cfg[k] for k in ('width','ff_width','layers','heads')}).to(device)
    epochs,per=cfg['epochs'],cfg['steps_per_epoch']
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    print(json.dumps(cfg),flush=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    start=time.perf_counter()
    i=0
    with (out/'train.jsonl').open('x') as f:
        for epoch in range(1,epochs+1):
            totals=torch.zeros(2,device=device)
            for tokens,values in data.batches(64,seed=46+epoch):
                i+=1
                if i%25==0: check_memory(device)
                t,x=tokens.to(device),values.to(device)
                count=t[:,PREFIX:].ne(PAD).sum()
                opt.param_groups[0]['lr']=learning_rate(i,per*epochs,100,3e-4)
                opt.zero_grad(set_to_none=True)
                loss=model.teacher_forced(t,x)[0].sum()
                (loss/count).backward()
                totals[0]+=loss.detach()
                totals[1]+=count
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if i%250==0 or i%per==0:
                    n,c=totals.tolist()
                    record=json.dumps(dict(epoch=epoch,step=i,joint_nll=n/c,seconds=time.perf_counter()-start),allow_nan=False)
                    print(record,file=f,flush=True)
                    print(record,flush=True)
    torch.save(dict(epoch=epochs,state=model.state_dict(),config=cfg),out/'last.pt')

    evaluate(model, cfg, epochs, validation_rows(), out/'validation', device)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("size", choices=("333k","1m","3.16m","10m","31.6m"))
    ap.add_argument("--device", choices=("mps","cpu","cuda"), default="mps")
    ap.add_argument("--shared", action="store_true", help="Use the original shared-sigma decoder (333k, 1m or 10m).")
    args=ap.parse_args()
    if args.shared and args.size not in ("333k","1m","10m"):
        ap.error("Shared-sigma configs are available for 333k, 1m and 10m.")
    group = 'shared' if args.shared else 'control-3epochs'
    pilot(args.size, args.device, base/'work'/group/args.size, shared=args.shared)
