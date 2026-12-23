"""Paired unmodified backbone controls and training logits for strength-matched routing."""
from frozen import *
from selector import train_candidates, choices, predict, intervention
import time, argparse

ORIG=Path(os.environ.get('R20_PRETRAIN', str(BASE/'base')))
BACKBONES=('BASE',)+TAGS
PAIRS=[(s,t) for s in SEEDS for t in BACKBONES]
PROTOCOL='原始模型与加性对照.md'
def standard(s,device):
    path=ORIG/f'K3B19_{s}_A/net100.pt'
    assert digest(path)==get(ROOT/'baseline.json')[str(s)]
    d=torch.load(path,weights_only=True,map_location='cpu')
    cfg=d['cfg']
    assert (cfg['arm'],cfg['k'],cfg['block'],cfg['epochs'],cfg['seed'])==('A',3,19,100,s)
    net=newnet()
    net.load_state_dict(d['model'])
    net.eval().requires_grad_(False)
    spec=get(archived(f'inputs/{s}/design.json'))
    assert signature(net[:20])==spec['prefix']
    return net.to(device,memory_format=torch.channels_last),spec['groups']

def source(s,t,split):
    if t=='BASE':return fname(s,t,split)
    if split=='train':return OUT/f'{s}_{t}_mild_train.npz'
    return fname(s,t,split)

def output(s,t,level):
    return OUT/f'{s}_{t}_refit_{level}.npz'

@torch.inference_mode()
def collect(s,split,pack,dev,bs):
    tf=split=='train'
    tags=BACKBONES if tf else ('BASE',)
    xraw,labels,ids=pack
    n=len(ids)
    im=load(featfile(s,split))
    np.testing.assert_array_equal(ids,im['ids'])
    np.testing.assert_array_equal(labels,im['y'])
    m0,groups=standard(s,dev)
    nets={'BASE':m0}
    if tf:nets.update({t:frozen(s,t,dev)[0] for t in TAGS})
    keys={t:((TRAIN if t=='BASE' else [])+['mild_SA','mild_SB'] if tf else ALL) for t in tags}
    sig={t:signature(m) for t,m in nets.items()}
    assert len({signature(m[:20]) for m in nets.values()})==1
    g=masks(groups,dev)
    jobs={t:np.empty((len(keys[t]),n,10),np.float32) for t in tags}
    prefix=m0[:20];tails={t:m[21:] for t,m in nets.items()}
    t0=time.monotonic()
    for j in range(0,n,bs):
        x=prefix(norm(xraw[j:j+bs]).to(dev))
        b=len(x)
        if j==0:
            np.testing.assert_allclose(feat(x).cpu().numpy(),im['x'][:b],atol=2.e-4,rtol=1.e-4)
        for t,m in nets.items():
            u=list(interventions(x,m[20].branch,g,keys[t]))
            for k in range(0,len(u),4):
                v=torch.cat(u[k:k+4],0).contiguous(memory_format=torch.channels_last)
                z=tails[t](v).reshape(-1,b,10)
                jobs[t][k:k+len(z),j:j+b]=z.cpu().numpy()
        if (j//bs+1)%40==0 or j+b==n:print(s,split,j+b,n,round(time.monotonic()-t0,2),flush=True)
    files=[];extra={}
    if not tf:
        eq=cpu_check(m0,norm(xraw[:8]),groups)
        err=float(abs(eq-jobs['BASE'][:,:8]).max());assert err<.03,err
        extra['cpu_max_abs']=err
        if split=='validation':
            ref=load(ORIG/f'K3B19_{s}_A/val.npz')
            np.testing.assert_array_equal(ref['labels'],labels)
            np.testing.assert_array_equal(ref['ids'],ids)
            diff=ref['logits']-jobs['BASE'][0]
            extra.update(max_abs=float(abs(diff).max()),mismatch=int((ref['logits'].argmax(1)!=jobs['BASE'][0].argmax(1)).sum()))
            assert extra['max_abs']<.03 and extra['mismatch']<4,extra
    for t,m in nets.items():
        assert sig[t]==signature(m)
        assert np.isfinite(jobs[t]).all()
        path=source(s,t,split);files.append(path)
        store(path,keys=np.array(keys[t]),logits=jobs[t])
    status=dict(hashes=sig,device=dev,split=split,n=n,seed=s,files=manifest(files),
                checked=extra,end_utc=now(),code=basecode('baseline.py','frozen.py','selector.py','common.py'))
    put(CHECK/f'base_{s}_{split}.json',status)
    return files

def fit(s,t,level):
    table=load(source(s,t,'train'));X=load(featfile(s,'train'))
    y=X['y'];a=intervention(table,level+'_SB');b=intervention(table,level+'_SA')
    ca=a.argmax(1)==y;cb=b.argmax(1)==y
    na=int((ca&~cb).sum());nb=int((cb&~ca).sum())
    mode='correctness'
    if min(na,nb)<10:
        from summarize import logs
        # Dense fallback, giving the lower-loss route the positive outcome.
        mode='loss'
        wins=logs(a,y)[0]<logs(b,y)[0]
        onehot=np.eye(10)[y]
        a=np.where(wins[:,None],onehot,-onehot)
        b=-a
    rng=300000+s*100+BACKBONES.index(t)*10+(level=='mild')
    pars,stats=train_candidates(X['x'],a,b,y,rng)
    V=load(featfile(s,'validation'))
    va=load(source(s,t,'validation'))
    win,fixed,rep=choices(V['x'],pars,V['y'],intervention(va,level+'_SB'),intervention(va,level+'_SA'))
    out=output(s,t,level);store(out,**pars)
    info=dict(seed=s,tag=t,level=level,mode=mode,disagree_A=na,disagree_B=nb,mlp_rng=rng,
              candidate=win,fixed=fixed,**stats,**rep)
    print('Readout',s,t,level,na,nb,mode,win,fixed,flush=True)
    return info,out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['dev','test','all'])
    ap.add_argument('--device',default='mps' if torch.backends.mps.is_available() else 'cpu',choices=['cpu','cuda','mps'])
    ap.add_argument('--batch',type=int,default=200)
    args=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(314159)
    setup()
    lock=CHECK/'base_locked.json'
    check_hashes(get(CHECK/'locked.json')['files'])
    if args.stage in ['dev','all']:
        files=[ROOT/PROTOCOL,ROOT/'baseline.json',ROOT/'src/baseline.py',CHECK/'locked.json']
        rows=[]
        parts=data('dev')
        for s in SEEDS:
            for split in ['validation','train']:
                files+=collect(s,split,parts[split],args.device,args.batch)
            for t in BACKBONES:
                for l in (LEVELS if t=='BASE' else ['mild']):
                    row,model=fit(s,t,l)
                    rows.append(row);files.append(model)
        put(lock,dict(locked_utc=now(),files=manifest(files),choices=rows))
        del parts
    if args.stage in ['test','all']:
        check_hashes(get(lock)['files'])
        pack=data('test')['test']
        for s in SEEDS:collect(s,'test',pack,args.device,args.batch)

if __name__=='__main__':main()
