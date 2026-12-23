"""Counterfactual swaps at inference. For all F and delta swaps, the identity branch remains the recipient's.
No test image is read until the optional final test command, after the decision has been recorded.
"""
from lib import *
from donors import check_maps
from test_design import maps
from inference import graph_tail,record
from decide import decide
import tarfile
def read_test(file,device='cuda'):
    assert sha(file)=='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
    with tarfile.open(file,'r|gz') as f:
        blobs=[f.extractfile(m).read() for m in f if m.isfile() and Path(m.name).name=='test_batch.bin']
    assert len(blobs)==1
    arr=np.frombuffer(blobs[0],np.uint8).reshape(10000,3073)
    y=arr[:,0].astype(np.int64)
    assert np.bincount(y).tolist()==[1000]*10
    x=torch.from_numpy(arr[:,1:].copy()).view(-1,3,32,32).float().mul_(1/255.)
    x=(x-torch.tensor([.4914,.4822,.4465])[None,:,None,None])/torch.tensor([.2470,.2435,.2616])[None,:,None,None]
    return x.to(device).contiguous(memory_format=torch.channels_last),torch.tensor(y,device=device)
def test_bank(y):
    out={k+'_cross':x for k,x in maps(y).items()}
    r=np.random.default_rng(2026122321)
    wp=np.stack([r.permutation(np.flatnonzero(y==c)) for c in range(10)])
    shifts=r.choice(np.arange(1,1000),18,replace=False)
    for j,label in enumerate(['F_same','skip_same']):
        ids=np.empty((9,10000),dtype=np.int32)
        for i,s in enumerate(shifts[j*9:j*9+9]):ids[i,wp]=np.roll(wp,int(s),axis=1)
        out[label]=ids
    return out
def verify_bank(y,b):
    assert set(b)=={'skip_same','skip_cross','F_cross','F_same'}
    for key,arr in b.items():
        assert arr.shape==(9,len(y))
        assert (np.sort(arr,axis=1)==np.arange(len(y))).all() and (arr!=np.arange(len(y))).all()
        if key.endswith('same'):assert (y[arr]==y).all()
        else:assert (np.sort(np.vstack([y,y[arr]]),axis=0)==np.arange(10)[:,None]).all()
    assert (np.diff(np.sort(np.concatenate(list(b.values())),axis=0),axis=0)>0).all()
def norm2(x):return x.square().sum((1,2,3),dtype=torch.float64)
def geometry(h,h0,hm,f0,f):
    # Compute the target for exact equality in the tensor BEFORE ReLU.
    change=f-f0;target=(h0-hm)*h
    restored=(f+hm*h).relu()
    raw=(f0+hm*h).relu()
    ref=(f0+h0*h).relu()
    values=[norm2(target),norm2(change),norm2(target-change),norm2(ref-raw),norm2(ref-restored)]
    return torch.stack(values,1).cpu().numpy()
def groups_for(seed,g,role):
    return design(seed)['groups'][g if role=='old' else other(g)]
def keys():
    for g in 'AB':
        yield 'P'+g+'H'
        for m in 'DJ':
            for k in MASKS:yield m+g+k
def probes(tag,split):
    if tag[0]=='P':return [('skip','old')]
    groups=[('F','old'),('F','other')]
    if split=='validation' and tag[0]=='J':
        groups.extend([('delta','old'),('delta','other')])
    return groups
@torch.no_grad()
def process(seed,tag,split,model,base,h,y,bank,check,folder):
    m,g,k=tag
    restore(model,seed,tag)
    restore(base,seed,'P'+g+'H')
    assert not any(q.training for q in model.modules()) and not any(q.training for q in base.modules())
    signature=parts(model);pb=parts(base)
    if m!='P':assert signature==verify_done(seed,tag)['final']
    if m=='D':assert signature['F']==pb['F']
    skip=model[20].gate*h
    fg=model[20].branch
    f0=base[20].branch
    ground=batch(model[20:],h)
    normal=stats(ground,y)
    if split=='validation':
        if m!='P':
            zref=np.load(dest(seed)/'val'/(tag+'.npz'))['z10']
            np.testing.assert_allclose(zref,ground.cpu().numpy(),atol=.0007,rtol=.0003)
        else:
            hits=design(seed)['initial'][g+'H'][0]
            assert abs(normal['hits']-hits)<=2
    f=batch(fg,h,500)
    origin=batch(f0,h,500) if m=='J' else f
    tail=graph_tail(model,h,500)
    norm=tail(f+skip)
    torch.testing.assert_close(norm,ground,rtol=.0004,atol=.0006)
    diff=int((norm.argmax(-1)!=ground.argmax(-1)).sum())
    assert diff<=1,(tag,diff)
    normal.update(zero_flips=diff,max_dev=float((norm-ground).abs().max()),tag=tag)
    folder.mkdir(exist_ok=True,parents=True)
    artifacts=[];records=[]
    member=folder/(tag+'.npz')
    out=dict(z=ground.cpu().numpy())
    if split=='validation' and m=='J' and k!='H':
        # Reference = a sibling that kept the old gate and trained jointly for exactly as long.
        keepnet=restore(install(seed),seed,'J'+g+'H')
        out['geometry']=geometry(h,base[20].gate,model[20].gate,batch(keepnet[20].branch,h,500),f)
        del keepnet
    np.savez_compressed(member,**out)
    artifacts.append(member)
    im=h.permute(0,2,3,1).contiguous()
    for site,role in probes(tag,split):
        cols=groups_for(seed,g,role)
        select=torch.zeros_like(model[20].gate,dtype=torch.bool)
        select[:,cols]=True
        if site=='skip':assert torch.equal(select.float(),model[20].gate)
        def apply(x):
            if site=='skip':return tail(f+model[20].gate*x)
            fx=batch(fg,x,500)
            if site=='F':return tail(fx+skip)
            assert m=='J' and site=='delta'
            # Only the learned change is exposed to the donor. (F(x)-P(x)) becomes (F(x')-P(x')).
            return tail((fx-batch(f0,x,500))+origin+skip)
        zer=apply(h)
        torch.testing.assert_close(zer,norm,rtol=.0004,atol=.0007)
        for kind in ['cross','same']:
            start=time.perf_counter()
            draws=bank[('skip' if site=='skip' else 'F')+'_'+kind]
            zlist=[]
            for i,donor in enumerate(draws):
                alt=im.index_select(0,donor).permute(0,3,1,2)
                changed=torch.where(select,alt,h).contiguous(memory_format=torch.channels_last)
                z=apply(changed)
                if i==0:
                    # Independent direct slice path with no graph or cached branch outputs.
                    a=h[:125];b=a.clone();b[:,cols]=alt[:125,cols]
                    assert torch.equal(changed[:125],b)
                    if site=='skip':v=fg(a)+model[20].pick(b)
                    elif site=='F':v=fg(b)+model[20].pick(a)
                    else:v=f0(a)+(fg(b)-f0(b))+model[20].pick(a)
                    ref=model[21:](v.relu())
                    torch.testing.assert_close(z[:125],ref,rtol=.0005,atol=.0012)
                    err=float((z[:125]-ref).abs().max())
                zlist.append(z)
            values,acc,ce=record(torch.stack(zlist),y,check)
            key='_'.join([tag,site,role,kind])
            fp=folder/'raw'/(key+'.npz')
            fp.parent.mkdir(exist_ok=True)
            np.savez_compressed(fp,**values)
            artifacts.append(fp)
            records.append(dict(seed=seed,split=split,tag=tag,origin=g,mask=k,policy=m,site=site,group=role,
                kind=kind,key=key,reps=len(draws),n=len(y),normal=normal['acc'],normal_ce=normal['ce'],
                acc=acc,ce=ce,drop=normal['acc']-acc,dce=ce-normal['ce'],first125_maxerr=err,seconds=time.perf_counter()-start))
    assert parts(model)==signature and parts(base)==pb
    dump(folder/(tag+'.json'),dict(seed=seed,tag=tag,summary=normal,rows=records,files=manifest(folder,artifacts),signature=signature))
    return normal
@torch.no_grad()
def run(seed,split):
    tic=time.perf_counter()
    assert split in ['validation','test']
    env=boot(seed)
    cfg=design(seed);folder=dest(seed)/split;folder.mkdir(parents=True,exist_ok=True)
    snapshots={t:verify_done(seed,t)['files']['models/'+t+'.pt'] for t in keys() if t[0]!='P'}
    assert len(snapshots)==16
    if split=='validation':
        ds=dataset(seed)
        x,y=ds.vx,ds.vy
        perm=np.load(IN/'donors.npz')
        check_maps(y.cpu().numpy(),perm)
        bank={k:perm[k][:9] for k in perm}
    else:
        lock=loadj(ROOT/'frozen.json')
        assert lock['snapshots'][str(seed)]==snapshots and lock['protocol']==sha(SRC/'probe.py')
        assert lock['decision']==sha(dest(23)/'validation/decision.json')
        assert (dest(seed)/'validation/complete.json').is_file()
        x,y=read_test(n.fetch_and_check(ROOT))
        bank=test_bank(y.cpu().numpy())
        env['frozen_sha']=sha(ROOT/'frozen.json')
    yn=y.cpu().numpy()
    check=np.array([np.flatnonzero(yn==c)[12] for c in range(10)],dtype=np.int64)
    verify_bank(yn,bank)
    if (folder/'spec.json').is_file():
        old=loadj(folder/'spec.json')
        assert old['snapshots']==snapshots and old['env']['code']['probe.py']==env['code']['probe.py']
    else:
        np.savez_compressed(folder/'bank.npz',y=yn,check=check,**bank)
        dump(folder/'spec.json',dict(env=env,split=split,config=cfg,snapshots=snapshots,bank=sha(folder/'bank.npz'),started=now()))
    model=restore(install(seed),seed,'PAH')
    base=install(seed)
    print('INFERENCE',seed,split,len(y),env['device'],now(),flush=True)
    h=batch(model[:20],x)
    bank={k:torch.as_tensor(v,device='cuda',dtype=torch.long) for k,v in bank.items()}
    out=[];clean=[]
    for tag in keys():
        q=folder/(tag+'.json')
        if not q.exists():
            process(seed,tag,split,model,base,h,y,bank,check,folder)
        meta=loadj(q)
        assert all(sha(folder/p)==s for p,s in meta['files'].items())
        clean.append(meta['summary'])
        out+=meta['rows']
        print('END',seed,split,tag,meta['summary']['acc'],round(time.perf_counter()-tic,1),flush=True)
    save(folder/'measures.csv',out)
    save(folder/'normal.csv',clean)
    assert len(out)==len(set(r['key'] for r in out))==(100 if split=='validation' else 68)
    if seed==23 and split=='validation':
        decision=decide(folder)
        dump(folder/'decision.json',decision)
        print('SCORE',json.dumps(decision),flush=True)
    count=sum(r['n']*r['reps'] for r in out)
    dump(folder/'complete.json',dict(seed=seed,split=split,seconds=time.perf_counter()-tic,utc=now(),
         count=count,files=manifest(folder,[p for p in folder.rglob('*') if p.name!='complete.json'])))
    print('PROBE FINISHED',seed,split,count,round(time.perf_counter()-tic,1),flush=True)
def lock_all():
    result=decide(dest(23)/'validation')
    assert result==loadj(dest(23)/'validation/decision.json')
    seeds=SEEDS if result['expand'] else [23]
    signatures={}
    for seed in seeds:
        assert (dest(seed)/'validation/complete.json').is_file()
        signatures[str(seed)]={t:verify_done(seed,t)['files']['models/'+t+'.pt'] for t in keys() if t[0]!='P'}
    lock=ROOT/'frozen.json'
    fixed=dict(snapshots=signatures,protocol=sha(SRC/'probe.py'),decision=sha(dest(23)/'validation/decision.json'))
    if lock.is_file():assert {k:v for k,v in loadj(lock).items() if k!='utc'}==fixed
    else:dump(lock,dict(**fixed,utc=now()))
    print('LOCK',seeds,sha(lock),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='lock':lock_all()
    else:run(int(sys.argv[1]),sys.argv[2])
