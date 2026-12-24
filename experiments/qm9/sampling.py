"""Free decoding consumes alpha only. All layout and chemical checks happen afterwards."""
from collections import Counter
import math
import numpy as np
import torch
from rdkit import Chem
from src.qm9_ablation import AT
from src.diffusion_head import ddpm_step_coefficients
from models import ALPHA, BOS, PROP, EOS, XYZ, Affine

LIMIT = 253
LEVELS = np.linspace(949,0,20).round().astype(int).tolist()


def reverse_schedule(model):
    ac = model.ac.tolist()
    schedule = []
    for j,i in enumerate(LEVELS):
        a = ac[i]
        if j+1 == len(LEVELS):
            u,k,sd = 1.,0.,0.
        else:
            u,k,var = ddpm_step_coefficients(a,ac[LEVELS[j+1]])
            sd = math.sqrt(var)
        # x0 = sqrt(abar) x_t - sqrt(1-abar) v. Fold its coefficients into the posterior.
        schedule.append((i, u*math.sqrt(a)+k, -u*math.sqrt(1-a), sd))
    return schedule


class Sampler:
    def __init__(self, model, cfg):
        self.m = model
        self.cfg = cfg
        self.dev = next(model.parameters()).device
        self.affine = isinstance(model,Affine)
        if not self.affine:
            self.schedule = reverse_schedule(model)

    def draw(self, params, positions, noise):
        # Only the chosen rows use a continuous head. Round padded work up for MPS.
        n = len(positions)
        if self.affine:
            mu, sigma = params
            ix = torch.from_numpy(positions).to(self.dev)
            result = mu[ix,-1] + sigma[ix,-1] * torch.from_numpy(noise[:,0]).to(self.dev)
        else:
            pad = (-n)%32
            ix = torch.from_numpy(np.pad(positions,(0,pad),mode='edge')).to(self.dev)
            h = params[0][:,-1].index_select(0,ix)
            z = torch.from_numpy(np.pad(noise,((0,pad),(0,0),(0,0)))).to(self.dev)
            y = z[:,0]
            for j,(level,u,k,sd) in enumerate(self.schedule):
                step = torch.full((len(ix),),level,device=self.dev,dtype=torch.long)
                y = u*y + k*self.m.denoise(y,step,h)
                if sd:
                    y = y + sd*z[:,j+1]
            result = y[:n]
        return result.cpu().numpy()

    def roll(self, alpha, seed, *, fixed_tokens=None):
        # Independent streams for object choice and coordinate draws. No reference
        # atom count, output types, suffix length or syntax constraints in free mode.
        n = len(alpha)
        width = LIMIT if fixed_tokens is None else fixed_tokens.shape[1]
        u = np.random.default_rng([*seed,0]).random((n,width))
        z = np.random.default_rng([*seed,1]).standard_normal((n,width,len(LEVELS),3),dtype=np.float32)
        t = torch.tensor([[BOS,PROP,ALPHA]]*n,device=self.dev)
        x = torch.zeros(n,3,3,device=self.dev)
        x[:,2,0] = torch.tensor(alpha,dtype=torch.float32,device=self.dev)/self.cfg['alpha_scale']
        ids = np.full((n,width),EOS,dtype=np.int64)
        xyz = np.zeros((n,width,3),dtype=np.float32)
        count = np.zeros(n,dtype=np.int64)
        active = np.ones(n,dtype=bool)
        cache = None
        for j in range(width):
            scores,params,cache = self.m.predict(t,x,cache,True)
            if fixed_tokens is None:
                p = scores[:,-1].softmax(-1).cpu().numpy()
                cdf = np.cumsum(p,axis=1,dtype=np.float64)
                if not np.isfinite(cdf).all():
                    raise FloatingPointError('non-finite predicted probabilities')
                pick = (cdf <= (u[:,j]*cdf[:,-1])[:,None]).sum(1)
            else:
                # Diagnostic only. Use true SMILES and generate every coordinate from scratch.
                pick = fixed_tokens[:,j]
            ids[:,j] = np.where(active,pick,EOS)
            active &= ids[:,j]!=EOS
            if not active.any():
                break
            pos = np.flatnonzero(ids[:,j]==XYZ)
            if len(pos):
                xyz[pos,j] = self.draw(params,pos,z[pos,count[pos]])
                count[pos] += 1
            t = torch.from_numpy(ids[:,j:j+1].copy()).to(self.dev)
            x = torch.from_numpy(xyz[:,j:j+1].copy()).to(self.dev)
        return ids,xyz*self.cfg['xyz_scale']


def separated(x):
    i,j = np.triu_indices(len(x),1)
    return bool((np.linalg.norm(x[i]-x[j],axis=-1)>.4).all())


def score(stream, xyz, vocab):
    end = np.flatnonzero(stream==EOS)
    done = bool(len(end))
    stream = stream[:end[0]+1] if done else stream
    is_coord = stream==XYZ
    values = xyz[:len(stream)][is_coord].astype(float)
    tokens = [vocab[i] for i in stream if i not in (XYZ,EOS)]
    atoms = np.array([bool(AT.fullmatch(vocab[i])) for i in stream])
    need = np.r_[False, atoms[:-1]]
    miss = int(np.sum(need & ~is_coord))
    extra = int(np.sum(~need & is_coord))
    count = int(atoms.sum())
    finite = bool(np.isfinite(values).all())
    aligned = done and count>0 and len(values)==count and finite
    layout = aligned and not miss and not extra
    smiles = ''.join(tokens)
    valid = bool(done and smiles and Chem.MolFromSmiles(smiles,sanitize=True) is not None)
    spaced = aligned and separated(values)
    odd = any(v%2 for v in Counter(t for t in tokens if t.isdigit()).values())
    return dict(stream=stream.tolist(),smiles=smiles,xyz=values.tolist(),completed=done,
                atom_count=count,coordinate_count=len(values),missing=miss,extra=extra,
                aligned=aligned,layout=layout,valid=valid,nonoverlap=spaced,unpaired_ring=odd,
                joint=bool(layout and valid and spaced))
