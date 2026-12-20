"""Two components from the affine model, keeping UniGenX's v-prediction DDPM."""
import math
import torch
from torch import nn
from models import W, LAYERS, HEADS, ALPHA, XYZ, Affine, UniGenX
from src.model import Block


# input V path, affine integrated logits, inner dimension
VARIANTS = {"unigenx":(False,False,288), "value":(True,False,252),
            "integral":(False,True,281), "both":(True,True,245)}


@torch.no_grad()
def resized_block(source, inner, use_v):
    """Keep common parameters at the original step-zero values, up to FFN scaling."""
    block = Block(W,HEADS,inner,embedding_values=use_v)
    src = dict(source.named_parameters())
    for name,p in block.named_parameters():
        old = src[name]
        if use_v and name=='attention_out.weight':
            # Block flattens [head, context | input]. Start the new columns at zero.
            expanded = p.view(W,HEADS,2,W//HEADS)
            expanded[:,:,0].copy_(old.view(W,HEADS,-1))
            expanded[:,:,1].zero_()
        else:
            p.copy_(old[tuple(slice(0,n) for n in p.shape)])
            if name=='ff.2.weight':
                p.mul_(math.sqrt(old.shape[1]/inner))
    return block


class Transfer(nn.Module):
    def __init__(self, vocab, name):
        super().__init__()
        use_v, self.integrated, inner = VARIANTS[name]
        self.use_v = use_v
        # Fresh reference initialization only. No pretrained weights are loaded.
        initial = UniGenX(vocab)
        with torch.random.fork_rng(devices=[]):
            if self.integrated:
                torch.random.default_generator.manual_seed(46)
                self.core = Affine(vocab)
                self.core.denoise = initial.denoise
                self.core.register_buffer('ac',initial.ac,persistent=False)
            else:
                self.core = initial
            self.core.blocks = nn.ModuleList(resized_block(b,inner,use_v) for b in initial.blocks)

    @property
    def denoise(self):
        return self.core.denoise

    @property
    def ac(self):
        return self.core.ac

    def predict(self,t,x,cache=None,use_cache=False):
        m = self.core
        if self.integrated:
            inputs = m.embed(t,x,t.eq(XYZ))
        else:
            inputs = torch.where(t.eq(XYZ).unsqueeze(-1),m.xyz(x),m.embedding(t))
            inputs = torch.where(t.eq(ALPHA).unsqueeze(-1),m.alpha(x[...,:1]),inputs)
        start = 0 if cache is None else cache[0][0].size(2)
        stop = start+t.size(1)
        rope = m.cos[start:stop],m.sin[start:stop]
        h = inputs
        kv = []
        for j,block in enumerate(m.blocks):
            h,pair,_ = block(h,None if cache is None else cache[j],use_cache,rope,
                             value_embedding=inputs if self.use_v else None)
            if use_cache:
                kv.append(pair)
        h = m.norm(h[:,-1:] if use_cache else h)
        if self.integrated:
            r = torch.cat((m.query(h),m.log_sigma+m.sigma_delta(h)),dim=-1)
            mass = m.joint_masses(r)[0]
            logits = mass[...,:-1].clone()
            logits[...,XYZ] = mass[...,-1]
        else:
            logits = m.logits(h).masked_fill(~m.allowed,-torch.inf)
        # XYZ probability comes from logits. Conditional XYZ samples always use the DDPM.
        return logits,(h,),kv
