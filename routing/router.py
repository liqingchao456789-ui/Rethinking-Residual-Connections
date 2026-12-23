"""A block-20 ResNet-110 ablation. Uses exactly the initial trunk and sampler in warmup/."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'warmup'))
import network as n

SEEDS=(23,41,67)
ARMS='IFG'
ORDERS={23:'IFG',41:'FGI',67:'GIF'}
N_PARAMS=1727962
EPS=1e-12

def group_a(seed):
    rng=np.random.default_rng([620,seed])
    g=[]
    for ids in (np.arange(8,24),np.r_[0:8,24:32]):
        g.extend(rng.permutation(ids)[:8].tolist())
    return sorted(g)

class Routed(nn.Module):
    def __init__(self,block,seed,arm):
        super().__init__()
        assert arm in ('F','G') and block.pad==0
        self.branch=block.branch
        self.arm=arm
        v=torch.zeros(1,32,1,1)
        v[0,group_a(seed)]=1.
        self.register_buffer('group',v)
        if arm=='G':
            self.decision=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                                        nn.Linear(32,1,bias=False),nn.BatchNorm1d(1,affine=False))

    def choose(self,x):
        if self.arm=='F':
            return x.new_ones((len(x),1,1,1))
        a=self.decision(x).reshape(-1,1,1,1)
        h=(a>=0).to(x.dtype)
        if self.training:
            s=a.sigmoid()
            h=h+(s-s.detach())
        return h

    def mask(self,gate):
        return gate*self.group+(1.-gate)*(1.-self.group)

    def shortcut(self,x,gate):
        retained=x*self.mask(gate)
        size=x.square().sum(dim=(1,2,3),keepdim=True)
        remain=retained.square().sum(dim=(1,2,3),keepdim=True)
        factor=(size.clamp_min(EPS)/remain.clamp_min(EPS)).sqrt()
        return retained*factor

    def forward(self,x):
        return F.relu(self.branch(x)+self.shortcut(x,self.choose(x)))

def architecture(seed,arm):
    assert arm in ARMS
    m=n.model(seed,'A',3,19)
    initial=n.sha(b''.join(p.detach().numpy().tobytes() for p in m.parameters()))
    if arm!='I':
        m[20]=Routed(m[20],seed,arm)
    count=sum(p.numel() for p in m.parameters())
    assert count==N_PARAMS+(arm=='G')*32
    return m,initial

class Engine(n.Engine):
    """Same optimizer/schedule and CUDA graph as warmup; allow 32 extra filter coefficients."""
    def __init__(self,seed,arm,device):
        self.params=(seed,arm,device)
        net,self.init=architecture(seed,arm)
        self.net=net.to(device,memory_format=torch.channels_last)
        self.device=device
        self.w=torch.cat([p.detach().as_strided((p.numel(),),(1,)) for p in self.net.parameters()])
        self.g=torch.zeros_like(self.w)
        self.v=torch.zeros_like(self.w)
        self.q=torch.zeros_like(self.w)
        self.count=torch.zeros((),dtype=torch.float32,device=device)
        pos=0
        for p in self.net.parameters():
            size=p.numel()
            p.data=self.w.as_strided(p.shape,p.stride(),pos)
            p.grad=self.g.as_strided(p.shape,p.stride(),pos)
            pos+=size
        assert pos==N_PARAMS+32*(arm=='G')
        self.rate=torch.zeros((),device=device)
        self.sums=torch.zeros(2,device=device)
        self.flat=nn.Parameter(self.w)
        self.flat.grad=self.g
        self.optimizer=torch.optim.Adam([self.flat],lr=self.rate,betas=(.9,.999),eps=1e-8,
                         weight_decay=0.,capturable=device=='cuda',fused=device=='cuda')
        self.optimizer.state[self.flat].update(step=self.count,exp_avg=self.v,exp_avg_sq=self.q)
        self.graph=None

    def check_graph(self,data):
        """Compare two gradient updates then discard both test runs including BN buffers."""
        assert self.graph is not None
        ref=Engine(*self.params)
        original={k:x.detach().clone() for k,x in self.net.state_dict().items()}
        v=self.v.clone();q=self.q.clone();count=self.count.clone()
        ref.net.load_state_dict(original)
        ref.v.copy_(v);ref.q.copy_(q);ref.count.copy_(count)
        for i in range(2):
            ids=torch.from_numpy(data.train[i*128:(i+1)*128]).to(self.device)
            x=data.norm(data.pad[ids,4:36,4:36]).contiguous(memory_format=torch.channels_last)
            y=data.y[ids]
            self.xb.copy_(x);self.yb.copy_(y)
            self.rate.fill_(.0001/(i+1));ref.rate.copy_(self.rate)
            ref.step(x,y)
            self.graph.replay();torch.cuda.synchronize()
            diff=((self.w-ref.w).norm()/(ref.w.norm()+1e-12)).item()
            assert torch.isfinite(self.w).all() and diff<.002, diff
            assert self.count.item()==ref.count.item()==count.item()+i+1
            assert self.net[0][1].num_batches_tracked.item()==ref.net[0][1].num_batches_tracked.item()
            if self.params[1]=='G':
                assert self.net[20].decision[2].weight.grad.abs().sum().item()>0
            print('CUDA graph test',self.params[:2],i+1,'relative L2',diff,flush=True)
        self.net.load_state_dict(original)
        self.v.copy_(v);self.q.copy_(q);self.count.copy_(count)
        self.g.zero_();self.sums.zero_()
