"""Balanced 2 x 2 training on Colab. Restoring a checkpoint never changes the graph's gate address."""
from lib import *
from steps import configure, start, freeze_check, one_epoch
import argparse
# Reverse directions use opposite traversal. Every arm starts fresh from its own parent, not the previous arm.
ORDER=('AH','BS','AZ','BL','AL','BZ','AS','BH')
def check_batch_counts(net,mode,ep):
    for i,layer in enumerate(net):
        for bn in layer.modules():
            if isinstance(bn,torch.nn.BatchNorm2d):
                ct=0 if i<20 else 10 if i==20 and mode=='D' else ep
                assert bn.num_batches_tracked.item()==352*(100+ct)
@torch.no_grad()
def diagnose(net,x,y):
    b=net[20]
    pre=batch(b.branch,x)
    h=(pre+b.gate*x).relu()
    torch.testing.assert_close(h[:16],b(x[:16]),atol=.0006,rtol=.0005)
    out=batch(net[21:],h)
    return out,dict(**stats(out,y),rms=float(h.square().mean().sqrt()),branch_rms=float(pre.square().mean().sqrt()),
                    skip_rms=float((x*b.gate).square().mean().sqrt()))
def run(seed,policies):
    tic=time.perf_counter()
    env=boot(seed)
    ds=dataset(seed)
    cfg=design(seed);folder=dest(seed);folder.mkdir(parents=True,exist_ok=True)
    assert len(ds.train)==45000 and len(ds.vx)==5000 and cfg['seed']==seed
    net=restore(install(seed),seed,'PAH')
    with torch.no_grad():h=batch(net[:20],ds.vx)
    assert h.shape==(5000,32,16,16)
    del net
    record=dict(env=env,design=cfg,learning_rate=1e-4,epochs=10,step=3520,final_step=7040,
        fixed_prefix='0 through 19, weights and buffers',batch_size=128,adam='preserve active moments',
        policies='DJ',masks=MASKS,start=now())
    conf=folder/'train.json'
    if conf.exists():
        old=loadj(conf)
        for q in ('seed','torch','device','input_manifest'): assert old['env'][q]==env[q],q
        for f in ['network.py','lib.py','train.py','steps.py']: assert old['env']['code'][f]==env['code'][f]
    else:dump(conf,record)
    print('TRAIN',seed,env['device'],env['torch'],policies,now(),flush=True)
    for mode in policies:
        assert mode in ('D','J')
        engine=n.Engine(seed,'A',3,19,'cuda')
        net=engine.net
        active=configure(engine,mode)
        engine.capture(ds)
        size=int(active.sum())
        assert size=={'J':1629450,'D':1610890}[mode]
        address=net[20].gate.data_ptr()
        for arm in (ORDER if mode=='D' else ORDER[::-1]):
            tag=mode+arm
            g,k=arm
            done=folder/'done'/(tag+'.json')
            if done.is_file():
                verify_done(seed,tag)
                print('verified completed',tag,flush=True)
                continue
            t0=time.perf_counter()
            src=parent(seed,g);c=ck(src)
            assert c['gate'].flatten().nonzero().flatten().tolist()==cfg['groups'][g]
            cols=columns(cfg['groups'],g,k)
            original=start(engine,seed,c,cols,active)
            assert original['prefix']==cfg['prefix'] and c['step']==3520
            curve=folder/'curves'/(tag+'.csv')
            recs=[];data={}
            for ep in range(10,21):
                start_ep=time.perf_counter()
                rec=dict(order='',aug='',train_ce='',train_acc='')
                if ep!=10:
                    rec=one_epoch(engine,ds,mode,ep)
                    assert [rec['order'],rec['aug']]==cfg['data'][ep-11]
                net.eval()
                assert int(engine.count)==352*ep
                assert net[20].gate.data_ptr()==address and net[20].gate.flatten().nonzero().flatten().tolist()==cols
                current=parts(net)
                freeze_check(original,current,mode)
                check_batch_counts(net,mode,ep)
                assert torch.count_nonzero(engine.v[~active])==torch.count_nonzero(engine.q[~active])==0
                z,m=diagnose(net,h,ds.vy)
                if ep==10:
                    hits,ce,rms=cfg['initial'][arm]
                    assert abs(m['hits']-hits)<=2 and abs(m['ce']-ce)<.002 and abs(m['rms']-rms)<.0005,(tag,m,cfg['initial'][arm])
                if ep in [10,20]:data['z'+str(ep-10)]=z.cpu().numpy()
                recs.append(dict(seed=seed,tag=tag,mode=mode,origin=g,mask=k,epoch=ep-10,step=int(engine.count),
                      trainable=size,channels=len(cols),**rec,**m,**current,seconds=time.perf_counter()-start_ep))
                save(curve,recs)
                print(f"{seed} {tag} {ep-10:02d}/10 {m['acc']:.2f}% CE={m['ce']:.5f} {recs[-1]['seconds']:.2f}s",flush=True)
            for part in ('Fp','Fb','Dp','Db'):
                assert (current[part]!=original[part])==(part[0]=='D' or mode=='J')
            model=model_file(seed,tag)
            save_ck(model,net,tag,dict(seed=seed,step=7040,mode=mode,source=sha(src)))
            val=folder/'val'/(tag+'.npz');val.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(val,**data)
            dump(done,dict(seed=seed,tag=tag,parent=sha(src),cols=cols,initial=original,final=current,
                     files=manifest(folder,[curve,model,val]),started=env['utc'],finished=now(),seconds=time.perf_counter()-t0))
            print('DONE',seed,tag,round(time.perf_counter()-t0,2),flush=True)
        del engine,net
        torch.cuda.empty_cache()
    print('TRAIN FINISHED',seed,policies,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('seed',type=int,choices=SEEDS)
    ap.add_argument('policies',nargs='?',default='DJ',choices=['D','J','DJ'])
    a=ap.parse_args()
    run(a.seed,a.policies)
