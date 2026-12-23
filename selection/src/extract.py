"""Run fixed checkpoints. Stage dev precedes predictor lock. Test requires the lock."""
from frozen import *
import time,sys,argparse

@torch.inference_mode()
def evaluate(seed,split,pack,device,bs):
    train=split=='train'
    keys=TRAIN if train else ALL
    images,y,ids=pack
    n=len(ids)
    meta=CHECK/f'forward_{seed}_{split}.json'
    codes=basecode('common.py','frozen.py','extract.py')
    if meta.exists():
        old=get(meta)
        if old['code']==codes and old['inputs']==clean_inputs() and old['device']==device and old['batch']==bs:
            check_hashes(old['files'])
            print('Verified',seed,split,flush=True);return
    t0=time.monotonic()
    pair=[frozen(seed,t,device) for t in TAGS]
    nets=[x[0] for x in pair]
    groups=pair[0][1];assert groups==pair[1][1]
    assert all(not m.training for net in nets for m in net.modules())
    assert signature(nets[0][:20])==signature(nets[1][:20])
    hashes=[signature(m) for m in nets]
    g=masks(groups,device)
    out=np.empty((2,len(keys),n,10),np.float32)
    rms=np.empty((2,len(keys),n),np.float32)
    features=np.empty((n,192),np.float32)
    prefix=nets[0][:20]
    tails=[m[21:] for m in nets]
    ref=[]
    if not train:ref=[cpu_check(m,norm(images[:8]),groups) for m in nets]
    start=now()
    print(start,seed,split,'images',n,'cases',len(keys),'two frozen backbones, device',device,flush=True)
    for j in range(0,n,bs):
        image=norm(images[j:j+bs]).to(device)
        x=prefix(image)
        assert x.shape[1:]==(32,16,16)
        b=len(x)
        features[j:j+b]=feat(x).cpu().numpy()
        for k,m in enumerate(nets):
            block=list(interventions(x,m[20].branch,g,keys))
            # Keep the live activation footprint bounded. No statistics shared across images.
            for a in range(0,len(keys),3):
                batch=block[a:a+3]
                u=torch.cat(batch).contiguous(memory_format=torch.channels_last)
                z=tails[k](u).reshape(len(batch),b,10)
                r=u.square().mean((1,2,3)).sqrt().reshape(len(batch),b)
                out[k,a:a+len(batch),j:j+b]=z.cpu().numpy()
                rms[k,a:a+len(batch),j:j+b]=r.cpu().numpy()
        if j==0 or (j//bs+1)%20==0 or j+b==n:
            print(seed,split,j+b,n,'elapsed_s',round(time.monotonic()-t0,1),flush=True)
    assert np.isfinite(out).all() and np.isfinite(features).all() and np.isfinite(rms).all()
    assert [signature(m) for m in nets]==hashes
    assert all((not p.requires_grad and p.grad is None) for net in nets for p in net.parameters())
    assert all(not m.training for net in nets for m in net.modules())
    vfile=featfile(seed,split)
    store(vfile,x=features,y=y,ids=ids)
    paths=[vfile];audit=[]
    for k,t in enumerate(TAGS):
        item=dict(tag=t,model_before_after=hashes[k])
        if not train:
            full=reference(seed,t,split)
            delta=np.abs(full-out[k,0])
            changed=int(np.count_nonzero(full.argmax(1)!=out[k,0].argmax(1)))
            cpu_err=np.abs(out[k,:,:8]-ref[k])
            item.update(max_logit_vs_archive=float(delta.max()),argmax_mismatch=changed,
                        max_abs_cpu_all_cells=float(cpu_err.max()),archive_acc=float(100*(full.argmax(1)==y).mean()),
                        local_acc=float(100*(out[k,0].argmax(1)==y).mean()))
            assert delta.max()<.015 and changed<=3 and cpu_err.max()<.03,item
        p=fname(seed,t,split)
        store(p,keys=np.array(keys),logits=out[k],rms=rms[k])
        paths.append(p);audit.append(item)
    done=dict(seed=seed,split=split,started=start,finished=now(),device=device,batch=bs,shape=list(out.shape),
              elapsed_s=time.monotonic()-t0,code=codes,inputs=clean_inputs(),files=manifest(paths),
              models=audit,groups=groups,prefix_shared=True,all_frozen=True,BN='eval',torch=str(torch.__version__),
              os=platform.platform(),python=platform.python_version(),numpy=np.__version__)
    put(meta,done);print('Verified and saved',seed,split,'time_s',round(done['elapsed_s'],1),audit,flush=True)
    if device=='mps':torch.mps.empty_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['dev','test'])
    ap.add_argument('--device',choices=['cpu','mps','cuda'],default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--batch',type=int,default=200)
    a=ap.parse_args()
    setup();torch.set_num_threads(3);torch.manual_seed(20261224)
    if a.phase=='test':
        lock=get(CHECK/'locked.json')
        check_hashes(lock['files'])
        assert lock['inputs']==clean_inputs()
    parts=data(a.phase)
    for s in SEEDS:
        for split in (['validation','train'] if a.phase=='dev' else ['test']):
            evaluate(s,split,parts[split],a.device,a.batch)
