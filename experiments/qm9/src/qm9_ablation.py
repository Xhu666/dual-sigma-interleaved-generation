"""Tokenization of prepared examples and coordinate prediction."""
import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .diffusion_head import AdaptiveBlock

PAD, BOS, PROP, COORD, XYZ, EOS = range(6)
SPECIAL = ["<pad>","<bos>","<alpha>","<coord>","<xyz>","<eos>"]
TOK = re.compile(r"\[[^\]]+\]|Br|Cl|%[0-9]{2}|.")
AT = re.compile(r"^(?:\[.+\]|[BCNOPSFIbcnops]|Cl|Br)$")


def pack(rows, vocab, layout):
    lookup={v:i for i,v in enumerate(vocab)}
    result=[]
    for idx,p,s,xyz in rows:
        ts=[BOS,PROP,XYZ]; xs=[[0.,0.,0.],[0.,0.,0.],[p,p,p]]; atom=[]; coords=[]
        def app(i,x=None):
            ts.append(i); xs.append(x if x is not None else [0.,0.,0.])
        j=0
        for t in s:
            if AT.fullmatch(t):
                atom.append(len(ts))
            app(lookup.get(t,lookup["<unk>"]))
            if AT.fullmatch(t):
                if layout=="interleaved": coords.append(len(ts));app(XYZ,xyz[j])
                j+=1
        if layout=="original":
            app(COORD)
            for v in xyz: coords.append(len(ts));app(XYZ,v)
        app(EOS)
        result.append((ts,xs,atom,coords))
    return result
def padded(records, device):
    l=max(len(s[0]) for s in records)
    t=np.zeros((len(records),l),np.int64); x=np.zeros((*t.shape,3),np.float32)
    a=np.zeros(t.shape,bool); c=a.copy()
    for i,(tok,xyz,atoms,coords) in enumerate(records):
        t[i,:len(tok)]=tok; x[i,:len(tok)]=xyz;a[i,atoms]=True;c[i,coords]=True
    return [torch.from_numpy(v).to(device) for v in (t,x,a,c)]
class Head(nn.Module):
    def __init__(self,w,d):
        super().__init__()
        self.noisy=nn.Linear(3,d); self.context=nn.Linear(w,d)
        self.time=nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.layers=nn.ModuleList([AdaptiveBlock(d),AdaptiveBlock(d)])
        self.norm=nn.LayerNorm(d,elementwise_affine=False); self.mod=nn.Linear(d,2*d)
        self.out=nn.Linear(d,3)
        for m in (self.out,self.mod): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        p=torch.arange(1000)[:,None]*torch.exp(-math.log(10000)*torch.arange(d//2)/(d//2))[None,:]
        self.register_buffer("clock",torch.cat([p.sin(),p.cos()],-1),persistent=False)
    def forward(self,z,t,h):
        h=self.context(h)+self.time(self.clock[t]); z=self.noisy(z)
        for layer in self.layers: z=layer(z,h)
        shift,scale=self.mod(F.silu(h)).chunk(2,-1)
        return self.out(self.norm(z)*(1+scale)+shift)
