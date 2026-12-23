"""Common state, checkpoint and input validation. The gate is stored separately."""
from pathlib import Path
import sys,json,csv,time,os,hashlib,subprocess,platform
from datetime import datetime,timezone
import numpy as np
import torch
import network as n
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'src'
IN=ROOT/'inputs'
OUT=ROOT/'results'
SEEDS=[23,41,67]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def loadj(p):return json.loads(Path(p).read_text())
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=Path(str(p)+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    os.replace(t,p)
def rows(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,r):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=Path(str(p)+'.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader();w.writerows(r)
    os.replace(t,p)
def state(obj,kind='all'):
    it=obj.named_parameters() if kind=='params' else obj.named_buffers() if kind=='bn' else obj.state_dict().items()
    out=hashlib.sha256()
    for k,v in it:
        if k.endswith('gate'):continue
        out.update(k.encode());out.update(v.detach().cpu().contiguous().numpy().tobytes())
    return out.hexdigest()
def parts(net):
    return dict(prefix=state(net[:20]),F=state(net[20].branch),D=state(net[21:]),
                Fp=state(net[20].branch,'params'),Fb=state(net[20].branch,'bn'),
                Dp=state(net[21:],'params'),Db=state(net[21:],'bn'))
def cpustate(net):return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
def ck(p):return torch.load(p,map_location='cpu',weights_only=True)
def install(seed,device='cuda'):
    n.SEED=seed
    net=n.model(seed,'A',3,19).to(device,memory_format=torch.channels_last).eval()
    net[20].gate=torch.ones((1,32,1,1),device=device)
    return net
def dest(seed):return OUT/str(seed)
def boot(seed):
    assert seed in SEEDS
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    gpu=torch.cuda.get_device_name()
    mem=torch.cuda.get_device_properties(0).total_memory/2**30
    assert ('A100' in gpu and 38<mem<42) or ('L4' in gpu and 21<mem<25),(gpu,mem)
    n.SEED=seed
    for name,want in loadj(IN/'checks.json').items():
        if '/' not in name or name.startswith(str(seed)+'/'):assert sha(IN/name)==want,name
    record=dict(seed=seed,device=gpu,memory_GiB=mem,torch=str(torch.__version__),python=platform.python_version(),
      numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision='float32 TF32 off',
      driver=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],text=True).strip(),
      input_manifest=sha(IN/'checks.json'),utc=now(),code={p.name:sha(p) for p in sorted(SRC.glob('*.py'))})
    return record
def dataset(seed):
    n.SEED=seed
    path=n.fetch_and_check(ROOT)
    assert sha(path)=='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
    raw=n.load_data(path)
    a=np.load(IN/'samples.npz')
    np.testing.assert_array_equal(raw[3],a['val_ids'])
    np.testing.assert_array_equal(raw[1][raw[3]],a['labels'])
    assert np.intersect1d(raw[2],raw[3]).size==0
    return n.Dataset(raw,'cuda')
def batch(fn,x,size=250):
    return torch.cat([fn(z) for z in x.split(size)])
def stats(z,y):
    assert torch.isfinite(z).all()
    return dict(acc=100*int((z.argmax(1)==y).sum())/len(y),
        ce=float(torch.nn.functional.cross_entropy(z.double(),y,reduction='mean')),
        hits=int((z.argmax(1)==y).sum()))
def manifest(folder,files):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(files) if p.is_file()}
def save_ck(p,net,arm,extra):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    torch.save(dict(model=cpustate(net),gate=net[20].gate.cpu().clone(),arm=arm,
                    prefix_sha256=state(net[:20]),**extra),tmp)
    os.replace(tmp,p)

MASKS={'H':(1,0),'Z':(0,0),'L':(1,1),'S':(0,1)}
def other(g):
    assert g in ('A','B')
    return 'B' if g=='A' else 'A'
def design(seed):return loadj(IN/str(seed)/'design.json')
def parent(seed,g):return IN/str(seed)/(g+'.pt')
def columns(groups,g,k):
    a,b=MASKS[k]
    assert sorted(groups[g]+groups[other(g)])==list(range(32))
    return sorted(groups[g]*a+groups[other(g)]*b)
def gate(net,cols):
    m=net[20].gate
    m.zero_()
    if cols:m[:,cols]=1.
    assert m.flatten().nonzero().flatten().tolist()==sorted(cols)
def model_file(seed,tag):return dest(seed)/'models'/(tag+'.pt')
def restore(net,seed,tag):
    m,g,k=tag
    assert m in 'PDJ' and g in 'AB' and k in MASKS
    cfg=design(seed)
    c=ck(parent(seed,g) if m=='P' else model_file(seed,tag))
    net.load_state_dict(c['model'])
    gate(net,columns(cfg['groups'],g,k))
    if m!='P':
        assert c['arm']==tag and c['step']==7040 and c['seed']==seed
        assert torch.equal(c['gate'],net[20].gate.cpu())
    else: assert c['step']==3520 and c['arm']==g and c['gate'].flatten().nonzero().flatten().tolist()==cfg['groups'][g]
    assert state(net[:20])==c['prefix_sha256']==cfg['prefix']
    return net.eval()
def verify_done(seed,tag):
    d=dest(seed)
    meta=loadj(d/'done'/(tag+'.json'))
    assert meta['tag']==tag and meta['seed']==seed and meta['parent']==sha(parent(seed,tag[1]))
    assert all(sha(d/p)==v for p,v in meta['files'].items())
    return meta
