"""Locate early returns. Recompute the first decision with the three initial values supplied."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import torch
from simplex.simplex_discrete import Decoder, encode, decode, IDS, VOCAB, pack
from simplex.data import validation_rows

out=Path(__file__).resolve().parent
result_dir=Path(__file__).resolve().parents[3] / 'work' / 'baselines' / 'discrete-5dp' / '1m'
result_dir.mkdir(parents=True,exist_ok=True)
base=out.parent
rows=validation_rows()
def load(d):
    return [json.loads(s) for s in (d/'validation/predictions.jsonl').open()]
pred=load(out)
mix=load(base.parent/'shared'/'1m')
active=[i for i,r in enumerate(rows) if r[11]=='REFLECT']

@torch.inference_mode()
def first_control():
    torch.set_num_threads(4)
    net=Decoder(160,705)
    net.load_state_dict(torch.load(out/'epoch-3.pt',map_location='cpu',weights_only=True)['state'])
    net.eval()
    # Use input + first three real numeric outputs, predict the first operation only.
    cases=[encode(rows[i][:12]) for i in active]
    hits=0
    for j in range(0,len(cases),32):
        b=cases[j:j+32]
        x,y=pack(b,'cpu')
        next_ids=net(x)[0][torch.arange(len(b)),[len(t)-2 for t,_ in b]].argmax(-1)
        hits+=int((next_ids==IDS['REFLECT']).sum())
    # Verify cached MPS predictions against CPU full-sequence argmax on their own histories.
    exact=total=0
    for i in range(0,5000,125):
        prefix=encode(rows[i][:8])[0]
        tokens=prefix+pred[i]['output_ids']
        predicted=net(torch.tensor([tokens[:-1]]))[0][0,len(prefix)-1:].argmax(-1)
        exact+=int((predicted==torch.tensor(pred[i]['output_ids'])).sum())
        total+=predicted.numel()
    return dict(true_initial_reflect=hits,checked_argmax_matches=exact,checked_argmax_tokens=total)

result=dict(active=len(active),**first_control())
for k,group in [('discrete',pred),('mixed',mix)]:
    def first(r):return r['sequence'][11] if len(r['sequence'])>11 else None
    def valid_start(r): return len(r['sequence'])>11 and all(isinstance(v,(float,int)) for v in r['sequence'][8:11])
    result[k]=dict(early_return_active=sum(first(group[i])=='RETURN' for i in active),
        reflect_active=sum(first(group[i])=='REFLECT' for i in active),
        mean_updates=mean(r['updates'] for r in group),
        zero_updates=sum(r['updates']==0 for r in group),
        initial_pass=sum(not r['replay_error'] or r['replay_error']['position']>10 for r in group),
        early_return_active_first3_trigger_stop=sum(first(group[i])=='RETURN' and valid_start(group[i]) and
            min(group[i]['sequence'][8:11])<=rows[i][6] for i in active),
        most_common_first=Counter(str(r['sequence'][8]) for r in group).most_common(5))
print(result)
(result_dir/'initial.json').write_text(json.dumps(result,indent=2)+'\n')
