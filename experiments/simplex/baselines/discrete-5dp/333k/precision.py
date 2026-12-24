"""Quantization audit on reference trajectories only, not model performance."""
import json
from pathlib import Path
from simplex.data import validation_rows
from simplex.scoring import score,kind
from simplex.simplex_discrete import encode,decode
from simplex.solver import solve, PREFIX

out = Path(__file__).resolve().parent
result_dir=Path(__file__).resolve().parents[3] / 'work' / 'baselines' / 'discrete-5dp' / '333k'
result_dir.mkdir(parents=True,exist_ok=True)
rows = validation_rows()
checks = dict(samples=len(rows),reference_replay_joint=0,changed_layout_rounded_input=0,
              changed_final_answer_rounded_input=0,total_positions=0,targets=0,longest=0)
def rounded(x):
    if isinstance(x,list):
        return [rounded(y) for y in x]
    return x if isinstance(x,str) else round(x,5)
for row in rows:
    ids,n = encode(row)
    assert encode(row[:PREFIX])==(ids[:n],n)
    assert decode(ids)==list(map(rounded,row))
    assert decode(ids[n:])==list(map(rounded,row[PREFIX:]))
    r=score(row[:PREFIX]+decode(ids[n:]),row)
    checks['reference_replay_joint']+=int(r['joint'])
    alt=solve(list(map(rounded,row[:PREFIX])))
    checks['changed_layout_rounded_input']+=int(list(map(kind,alt))!=list(map(kind,row)))
    res=score(alt,row)
    checks['changed_final_answer_rounded_input']+=int(max(res['point_error'],res['value_error'])>=.1)
    checks['total_positions']+=len(ids)
    checks['targets']+=len(ids)-n
    checks['longest']=max(checks['longest'],len(ids))
print(checks)
(result_dir/'precision.json').write_text(json.dumps(checks,indent=2)+'\n')
