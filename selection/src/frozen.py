"""Identical forward structure to the archived CIFAR-10 model. No downloads or weight updates."""
import tarfile,hashlib,copy
from common import *
import torch
from torch import nn
from torch.nn import functional as F

def array_id(a):return hashlib.sha256(a.tobytes()).hexdigest()[:16]

def data(phase):
    assert phase in ('dev','test')
    assert digest(ARCHIVE)==ARCHIVE_SHA, 'CIFAR-10 archive mismatch'
    names=['test_batch.bin'] if phase=='test' else [f'data_batch_{n}.bin' for n in range(1,6)]
    parts={}
    with tarfile.open(ARCHIVE,'r|gz') as f:
        for m in f:
            k=Path(m.name).name
            if m.isfile() and k in names:
                parts[k]=np.frombuffer(f.extractfile(m).read(),np.uint8).reshape(10000,3073)
    d=np.concatenate([parts[k] for k in names])
    y=d[:,0].astype(np.int64)
    x=d[:,1:].reshape(-1,3,32,32).copy()
    if phase=='dev':
        rng=np.random.default_rng(20261218)
        ids=np.stack([rng.permutation(np.flatnonzero(y==i)) for i in range(10)])
        tr=rng.permutation(ids[:,500:].reshape(-1))
        va=rng.permutation(ids[:,:500].reshape(-1))
        assert array_id(tr)=='99c23487ab2e9f8b' and array_id(va)=='692b3746d0788158'
        assert len(set(tr)|set(va))==50000 and not np.intersect1d(tr,va).size
        ref=load(archived('inputs/samples.npz'))
        np.testing.assert_array_equal(va,ref['val_ids'])
        np.testing.assert_array_equal(y[va],ref['labels'])
        return {k:(x[a],y[a],a) for k,a in [('train',tr),('validation',va)]}
    assert x.shape[0]==10000 and np.all(np.bincount(y)==1000)
    return {'test':(x,y,np.arange(len(y)))}

def norm(x):
    v=torch.from_numpy(x).float().mul_(1/255)
    v.sub_(torch.tensor([.4914,.4822,.4465])[None,:,None,None])
    v.div_(torch.tensor([.2470,.2435,.2616])[None,:,None,None])
    return v.contiguous(memory_format=torch.channels_last)
def archived(k):
    p=BASE/k
    if not p.is_file():raise FileNotFoundError(f'{p} missing. Set R20_ORIGINAL to the archived four-mask experiment.')
    assert digest(p)==get(ROOT/'inputs.json')[k],k
    return p
def conv(a,b,stride=1):
    return nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False)
class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.pad=(b-a)//2
        self.branch=nn.Sequential(conv(a,b,2 if self.pad else 1),nn.BatchNorm2d(b),nn.ReLU(),conv(b,b),nn.BatchNorm2d(b))
    def forward(self,x):
        skip=F.pad(x[:,:,::2,::2],(0,0,0,0,self.pad,self.pad)) if self.pad else x
        return torch.relu(self.branch(x)+skip)
def newnet():
    seq=[nn.Sequential(conv(3,16),nn.BatchNorm2d(16),nn.ReLU())]
    a=16
    for b in (16,32,64):
        for j in range(18):
            seq.append(Block(a,b));a=b
    seq.append(nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,10)))
    return nn.Sequential(*seq)
def signature(n):
    h=hashlib.sha256()
    for k,v in n.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def frozen(s,t,dev='cpu'):
    cfg=get(archived(f'inputs/{s}/design.json'))
    assert cfg['seed']==s
    c=torch.load(archived(f'results/{s}/models/{t}.pt'),weights_only=True,map_location='cpu')
    assert t in TAGS and c['arm']==t and c['seed']==s and c['step']==7040 and torch.all(c['gate']==1)
    net=newnet()
    net.load_state_dict(c['model'],strict=True);net.eval().requires_grad_(False)
    assert signature(net[:20])==cfg['prefix']==c['prefix_sha256']
    gg=cfg['groups'];assert len(gg['A'])==len(gg['B'])==16 and sorted(gg['A']+gg['B'])==list(range(32))
    return net.to(dev,memory_format=torch.channels_last),gg
def masks(groups,device):
    g={}
    for group in 'AB':
        w=torch.zeros(1,32,1,1)
        w[:,groups[group]]=1.
        g[group]=w.to(device)
    assert (g['A']+g['B']==1.).all()
    return g
def feat(x):
    """Features have no access to any other image, F, y, downstream features or tag."""
    a=x.reshape(-1,32,2,8,2,8).mean((3,5)).reshape(len(x),128)
    b=x.square().mean((2,3)).sqrt()
    c=(x>0).float().mean((2,3))
    return torch.cat([a,b,c],1)
def interventions(x,branch,g,keys):
    """SA removes A on the skip; therefore the retained channels are B. FA changes only F input."""
    base=branch(x)
    fcache={};scache={}
    for key in keys:
        if key=='full':
            yield torch.relu(base+x);continue
        level,c=key.split('_')
        alpha=LEVELS[level]
        if 'S' in c:
            a=c[c.index('S')+1]
            if (level,a) not in scache:
                scache[level,a]=x*(1-(1-alpha)*g[a])
            skip=scache[level,a]
        else:skip=x
        if 'F' in c:
            b=c[c.index('F')+1]
            if (level,b) not in fcache:
                fcache[level,b]=branch(x*(1-(1-alpha)*g[b]))
            z=fcache[level,b]
        else:z=base
        yield torch.relu(skip+z)
def reference(s,t,split):
    return load(archived(f'results/{s}/{split}/{t}.npz'))['z']
def cpu_check(n,image,groups):
    """Independent, explicit counterfactual path on a few images, on CPU."""
    c=copy.deepcopy(n).cpu().eval()
    x=c[:20](image)
    y=[]
    for k in ALL:
        sk=x.clone();f=x.clone()
        if k!='full':
            level,cell=k.split('_')
            for char,field in [('S',sk),('F',f)]:
                if char in cell:field[:,groups[cell[cell.index(char)+1]]]*=LEVELS[level]
        y.append(c[21:](F.relu(c[20].branch(f)+sk)))
    ref=torch.stack(y,0)
    torch.testing.assert_close(ref[0],c(image),atol=2e-5,rtol=2e-5)
    return ref.numpy()
