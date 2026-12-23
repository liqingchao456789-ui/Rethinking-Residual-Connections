"""Diagnostic control: frozen parameters, pooled BN calibration vs mask-specific BN."""
from frozen import *
from selector import train_candidates,choices,predict
import argparse,time,copy
CALT=('pooled','A','B','full')
PLAN=['pooled_A','pooled_B','A','B','full']
def recipe():
    return manifest([ROOT/'src'/s for s in ('calibrated.py','common.py','frozen.py','selector.py')]+[ROOT/'校准对照方案.md',CHECK/'locked.json'])
def ck(s,t):return OUT/f'bn_{s}_{t}.npz'
def scores(s,t,split):return OUT/f'bn_{s}_{t}_{split}.npz'
def gatefile(s,t):return OUT/f'bn_{s}_{t}_gate.npz'
def params(n):
    h=hashlib.sha256()
    for k,p in n.named_parameters():
        h.update(k.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def bn_arrays(n):
    return {k:v.cpu().numpy().copy() for k,v in n.named_buffers()}

def masked(x,f,g):
    return (torch.relu(x*g['A']+f),torch.relu(x*g['B']+f),torch.relu(x+f))

def calibrate(net,g,images,p):
    inp=net[:20];branch=net[20].branch
    original=signature(net)
    tails={t:copy.deepcopy(net[21:]) for t in CALT}
    # Only downstream BN buffers are allowed to change.
    for t,n in tails.items():
        n.eval()
        layers=[m for m in n.modules() if isinstance(m,nn.BatchNorm2d)]
        assert len(layers)==68
        for m in layers:
            m.reset_running_stats();m.momentum=None;m.train()
    dev=next(net.parameters()).device
    for i in range(0,8192,128):
        x=inp(norm(images[i:i+128]).to(dev))
        a,b,l=masked(x,branch(x),g)
        for t,ab in [('pooled',(a,b)),('A',(a,a)),('B',(b,b)),('full',(l,l))]:
            tails[t](torch.cat(ab).contiguous(memory_format=torch.channels_last))
    assert signature(net)==original
    dat={}
    for t,n in tails.items():
        n.eval()
        assert params(n)==params(net[21:])
        for k,r in bn_arrays(n).items():
            if k.endswith('num_batches_tracked'):assert int(r)==64
            if k.endswith('running_var'):assert np.isfinite(r).all() and np.min(r)>=0
            dat[t+'_'+k]=r
    store(p,**dat)
    return tails
def fetch(net,p):
    arr=load(p);tails={}
    for t in CALT:
        n=copy.deepcopy(net[21:]).eval()
        for k,r in n.named_buffers():
            r.copy_(torch.as_tensor(arr[t+'_'+k]))
        tails[t]=n
    return tails

@torch.inference_mode()
def compute(seed,parts,device,phase):
    meta=CHECK/f'bn_{seed}_{phase}.json'
    if meta.exists():
        old=get(meta)
        if old['recipe']==recipe() and old['device']==device:
            check_hashes(old['files'])
            print('reuse',seed,phase,flush=True);return
    start=time.monotonic();when=now()
    netlist=[];files=[];init=[];desc={}
    for tag in TAGS:
        net,groups=frozen(seed,tag,device)
        g=masks(groups,device)
        p=ck(seed,tag)
        if phase=='dev':
            print(now(),seed,tag,'calibrating shared and separate BN',flush=True)
            tails=calibrate(net,g,parts['train'][0],p)
            files.append(p)
        else:tails=fetch(net,p)
        netlist.append((net,tails))
        init.append(signature(net))
        desc[tag]={t:signature(n) for t,n in tails.items()}
    assert signature(netlist[0][0][:20])==signature(netlist[1][0][:20])
    prefix=netlist[0][0][:20]
    for split,(img,y,ids) in parts.items():
        orig=load(featfile(seed,split))
        np.testing.assert_array_equal(orig['ids'],ids);np.testing.assert_array_equal(orig['y'],y)
        istrain=split=='train';keys=PLAN[:2] if istrain else PLAN
        z=np.empty((len(TAGS),len(keys),len(y),10),np.float32)
        for j in range(0,len(y),200):
            x=prefix(norm(img[j:j+200]).to(device));b=len(x)
            if j==0:
                np.testing.assert_allclose(orig['x'][:b],feat(x).cpu().numpy(),rtol=1.e-5,atol=2.e-5)
            for h,(net,tails) in enumerate(netlist):
                a,bb,full=masked(x,net[20].branch(x),g)
                val=tails['pooled'](torch.cat((a,bb)).contiguous(memory_format=torch.channels_last)).reshape(2,b,10)
                z[h,:2,j:j+b]=val.cpu().numpy()
                if not istrain:
                    for k,v in enumerate((a,bb,full),2):
                        z[h,k,j:j+b]=tails[keys[k]](v).cpu().numpy()
            if (j+b)%10000==0 or j+b==len(y):print(seed,split,j+b,len(y),round(time.monotonic()-start,1),flush=True)
        assert np.isfinite(z).all()
        for k,tag in enumerate(TAGS):
            p=scores(seed,tag,split)
            store(p,keys=np.array(keys),z=z[k]);files.append(p)
    for j,(net,tails) in enumerate(netlist):
        assert signature(net)==init[j]
        assert all(signature(n)==desc[TAGS[j]][t] and params(n)==params(net[21:]) for t,n in tails.items())
    put(meta,dict(device=device,seed=seed,phase=phase,started=when,finished=now(),tail_signatures=desc,
           backbone_frozen=init,files=manifest(files),recipe=recipe(),bn_count=68,train_images_for_BN=8192))
    print(now(),'complete',phase,seed,round(time.monotonic()-start,1),flush=True)
    if device=='mps':torch.mps.empty_cache()

def fit_bn():
    files=[];decisions=[]
    for seed in SEEDS:
        check=get(CHECK/f'bn_{seed}_dev.json')
        check_hashes(check['files'])
        assert check['recipe']==recipe()
        files.extend(ROOT/x for x in check['files'])
        train=load(featfile(seed,'train'));val=load(featfile(seed,'validation'))
        for tag in TAGS:
            za,zb=load(scores(seed,tag,'train'))['z']
            va,vb,sep_a,sep_b,full=load(scores(seed,tag,'validation'))['z']
            state=2000000+seed*10+TAGS.index(tag)
            p,m=train_candidates(train['x'],za,zb,train['y'],state)
            name,fix,r=choices(val['x'],p,val['y'],va,vb)
            sep='A' if (sep_a.argmax(1)==val['y']).sum()>=(sep_b.argmax(1)==val['y']).sum() else 'B'
            file=gatefile(seed,tag)
            store(file,**p);files.append(file)
            row=dict(seed=seed,tag=tag,candidate=name,fixed=fix,fixed_sep=sep,**m,**r)
            print(row,flush=True);decisions.append(row)
    put(CHECK/'bn_locked.json',dict(locked_utc=now(),recipe=recipe(),decisions=decisions,files=manifest(files)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['dev','test','all'])
    ap.add_argument('--device',choices=['cpu','mps','cuda'],default='mps' if torch.backends.mps.is_available() else 'cpu')
    args=ap.parse_args();setup();torch.set_num_threads(2);torch.manual_seed(20261225)
    check_hashes(get(CHECK/'locked.json')['files'])
    for stage in (['dev','test'] if args.phase=='all' else [args.phase]):
        if stage=='test':
            lock=get(CHECK/'bn_locked.json')
            assert lock['recipe']==recipe();check_hashes(lock['files'])
            for s in SEEDS:check_hashes(get(CHECK/f'forward_{s}_test.json')['files'])
        bundle=data(stage)
        for s in SEEDS:compute(s,bundle,args.device,stage)
        del bundle
        if stage=='dev':fit_bn()
