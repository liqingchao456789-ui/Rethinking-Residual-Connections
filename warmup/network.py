"""CIFAR-10 post-activation ResNet-110, with a controlled shortcut offset in block 19."""
import hashlib, tarfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cifar import fetch_and_check
SEED=23
OFFSETS={'A':(0,0),'B':(0,1),'C':(1,0),'D':(1,1)}
PLAN={23:'ACBD',41:'BDCA',67:'DABC'}
BATCH=128
ROOT=Path(__file__).resolve().parent.parent
def sha(a):return hashlib.sha256(a).hexdigest()[:16]
def load_data(archive):
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'md5').hexdigest()=='c32a1d4ab5d03f1284b67883e8d87530'
    with tarfile.open(archive,'r|gz') as t:
        parts={Path(m.name).name:np.frombuffer(t.extractfile(m).read(),np.uint8).reshape(-1,3073)
               for m in t if Path(m.name).name.startswith('data_batch_') and m.name.endswith('.bin')}
    d=np.concatenate([parts[f'data_batch_{i}.bin'] for i in range(1,6)])
    rnd=np.random.default_rng(20261218)
    ids=np.concatenate([rnd.permutation(np.flatnonzero(d[:,0]==k)) for k in range(10)]).reshape(10,5000)
    tr=rnd.permutation(ids[:,500:].reshape(-1))
    va=rnd.permutation(ids[:,:500].reshape(-1))
    assert sha(tr.tobytes())=='99c23487ab2e9f8b' and sha(va.tobytes())=='692b3746d0788158'
    return d[:,1:].reshape(-1,3,32,32).transpose(0,2,3,1).copy(),d[:,0].astype(np.int64),tr,va

def order_and_crops(train,ep):
    rng=np.random.default_rng([SEED,ep,10])
    ids=rng.permutation(train)
    chunks=[]
    for i in range(0,len(ids),BATCH):
        n=len(ids[i:i+BATCH])
        chunks.append(np.vstack((rng.integers(0,9,size=(2,n)),rng.integers(0,2,size=(1,n)))))
    return ids,np.concatenate(chunks,axis=1)

class Dataset:
    def __init__(self,data,device):
        x,y,self.train,val=data
        self.device=device
        self.mean=torch.tensor([.4914,.4822,.4465],device=device)
        self.std=torch.tensor([.2470,.2435,.2616],device=device)
        x=torch.from_numpy(x).to(device)
        self.pad=F.pad(x,(0,0,4,4,4,4))
        self.y=torch.from_numpy(y).to(device)
        vi=torch.from_numpy(val).to(device)
        self.vx,self.vy=self.norm(x[vi]),self.y[vi]
        self.r=torch.arange(32,device=device)
    def norm(self,x):
        return ((x.float()*(1/255)-self.mean)/self.std).permute(0,3,1,2)
    def epoch(self,ep):
        ids,aug=order_and_crops(self.train,ep)
        order=sha(ids.tobytes())
        idx=torch.from_numpy(ids).to(self.device)
        rows,cols,flip=torch.from_numpy(aug).to(self.device).unsqueeze(-1)
        rr=rows+self.r
        cc=cols+torch.where(flip.bool(),31-self.r,self.r)
        return self.norm(self.pad[idx[:,None,None],rr[:,:,None],cc[:,None,:]]),self.y[idx],order

def conv(ic,oc,s=1):
    return nn.Conv2d(ic,oc,3,stride=s,padding=1,bias=False)

class Block(nn.Module):
    def __init__(self,ic,oc):
        super().__init__()
        self.pad=(oc-ic)//2
        self.branch=nn.Sequential(conv(ic,oc,2 if self.pad else 1),nn.BatchNorm2d(oc),nn.ReLU(),
                                  conv(oc,oc),nn.BatchNorm2d(oc))
        self.offset=(0,0)
    def pick(self,x):
        if not self.pad:return x
        i,j=self.offset
        return F.pad(x[:,:,i::2,j::2],(0,0,0,0,self.pad,self.pad))
    def forward(self,x):
        return F.relu(self.branch(x)+self.pick(x))

def model(seed,arm,k=3,which=19):
    assert k in (2,3) and which in (19,37)
    torch.manual_seed(seed)
    layers=[nn.Sequential(conv(3,16),nn.BatchNorm2d(16),nn.ReLU())]
    ic=16
    for oc in (16,32,64):
        for _ in range(18):
            layers.append(Block(ic,oc))
            ic=oc
    layers.append(nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,10)))
    net=nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m,nn.Conv2d):
            nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
    net[which].offset=OFFSETS[arm]
    if k==2:
        orig=net[which].branch[0]
        conv2=nn.Conv2d(orig.in_channels,orig.out_channels,2,stride=2,padding=0,bias=False)
        with torch.no_grad():conv2.weight.copy_(orig.weight[:,:,1:,1:]*1.5)
        net[which].branch[0]=conv2
    assert [ix for ix,b in enumerate(net[1:-1],1) if b.pad]==[19,37]
    return net

def lr_for(ep):
    return .001 if ep<=50 else (.0001 if ep<=75 else .00001)

class Engine:
    """Adam over a contiguous view of the weights; no clipping or weight decay."""
    def __init__(self,seed,arm,k,which,device):
        self.params=(seed,arm,k,which,device)
        m=model(seed,arm,k,which)
        self.init=sha(b''.join(p.detach().numpy().tobytes() for p in m.parameters()))
        self.net=m.to(device,memory_format=torch.channels_last)
        self.device=device
        flat=[p.detach().as_strided((p.numel(),),(1,)) for p in m.parameters()]
        self.w=torch.cat(flat)
        self.g=torch.zeros_like(self.w)
        self.v=torch.zeros_like(self.w)
        self.q=torch.zeros_like(self.w)
        self.count=torch.zeros((),dtype=torch.float32,device=device)
        pos=0
        for p in m.parameters():
            n=p.numel()
            p.data=self.w.as_strided(p.shape,p.stride(),pos)
            p.grad=self.g.as_strided(p.shape,p.stride(),pos)
            pos+=n
        assert pos==1727962-(3*3-k*k)*((16*32) if which==19 else (32*64))
        self.rate=torch.zeros((),device=device)
        self.sums=torch.zeros(2,device=device)
        self.flat=nn.Parameter(self.w)
        assert self.flat.data_ptr()==self.w.data_ptr()
        self.flat.grad=self.g
        self.optimizer=torch.optim.Adam([self.flat],lr=self.rate,betas=(.9,.999),eps=1e-8,
                                        weight_decay=0.,capturable=device=='cuda',fused=device=='cuda')
        self.optimizer.state[self.flat].update(step=self.count,exp_avg=self.v,exp_avg_sq=self.q)
        self.graph=None
    def step(self,x,y):
        self.g.zero_()
        out=self.net(x)
        loss=F.cross_entropy(out,y)
        loss.backward()
        with torch.no_grad():
            self.optimizer.step()
            self.sums[0].add_(loss.detach()*y.shape[0])
            self.sums[1].add_((out.detach().argmax(1)==y).sum())
    def capture(self,data):
        if self.device!='cuda': return
        # Capture on dummy data. Restore every weight, BN buffer and velocity before real updates.
        ids=torch.from_numpy(data.train[:128]).to(self.device)
        self.xb=data.norm(data.pad[ids,4:36,4:36]).contiguous(memory_format=torch.channels_last)
        self.yb=data.y[ids].clone()
        oldw=self.w.clone()
        oldv=self.v.clone()
        oldq=self.q.clone()
        oldcount=self.count.clone()
        bn=[(b,b.clone()) for b in self.net.buffers()]
        self.rate.zero_()
        secondary=torch.cuda.Stream()
        secondary.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(secondary):
            for _ in range(4): self.step(self.xb,self.yb)
        torch.cuda.current_stream().wait_stream(secondary)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.step(self.xb,self.yb)
        self.graph=graph
        self.w.copy_(oldw)
        self.v.copy_(oldv)
        self.q.copy_(oldq)
        self.count.copy_(oldcount)
        for b,old in bn: b.copy_(old)
        self.sums.zero_()
        self.g.zero_()
        torch.cuda.synchronize()
    def check_graph(self,data):
        # Compare two real train batches to a fresh eager copy with the same init.
        assert self.graph is not None
        ref=Engine(*self.params)
        original={k:v.clone() for k,v in self.net.state_dict().items()}
        oldv=self.v.clone()
        oldq=self.q.clone()
        oldcount=self.count.clone()
        ref.net.load_state_dict(original)
        ref.v.copy_(oldv)
        ref.q.copy_(oldq)
        ref.count.copy_(oldcount)
        for i in range(2):
            idx=torch.from_numpy(data.train[128*i:128*(i+1)]).to(self.device)
            x=data.norm(data.pad[idx,4:36,4:36])
            y=data.y[idx]
            self.xb.copy_(x)
            self.yb.copy_(y)
            self.rate.fill_(.0001/(i+1))
            ref.rate.copy_(self.rate)
            ref.step(x,y)
            self.graph.replay()
            torch.cuda.synchronize()
            delta=float((self.w-ref.w).abs().max().item())
            avg=float((self.w-ref.w).norm()/(ref.w.norm()+1e-12))
            assert torch.isfinite(self.w).all() and avg < 0.002, (delta,avg)
            assert self.net[0][1].num_batches_tracked.item()==ref.net[0][1].num_batches_tracked.item()
            assert self.count.item()==ref.count.item()==i+1
            assert not torch.equal(self.net[0][0].weight,original['0.0.weight'])
            print('Check CUDA Graph step',i+1,'weight max diff',delta,'relative L2',avg,flush=True)
        self.net.load_state_dict(original)
        self.v.copy_(oldv)
        self.q.copy_(oldq)
        self.count.copy_(oldcount)
        self.g.zero_()
        self.sums.zero_()
    def epoch(self,X,Y,ep):
        self.net.train()
        self.sums.zero_()
        self.rate.fill_(lr_for(ep))
        for it,k in enumerate(range(0,len(Y),128)):
            if ep==1 and it<=100: self.rate.fill_(.001*(.1+.9*it/100))
            x,y=X[k:k+128],Y[k:k+128]
            if self.graph is not None and y.shape[0]==128:
                self.xb.copy_(x)
                self.yb.copy_(y)
                self.graph.replay()
            else:
                self.step(x,y)
        loss,ok=self.sums.tolist()
        assert self.count.item()==self.net[0][1].num_batches_tracked.item()==352*ep
        return loss/len(Y),ok/len(Y)
