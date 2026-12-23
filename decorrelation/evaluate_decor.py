"""Lock all 18 endpoints and train-only moments before evaluating the official test set."""
import argparse
import csv
import sys
import time
from pathlib import Path
from train_decor import (HERE, ROOT, ARMS, SEEDS, TREATMENTS, CIFAR, torch, sha_file, source,
                         get, put, n, np, group_a, expected_plan, plan_hash, check_end, verify)
from evaluate_routes import architecture, save, read, data, norm, state_hash, feature
from stats_decor import sample_moments, representation


def model_list(start,runs,tr):
    meta={}
    for s in SEEDS:
        expected=plan_hash(expected_plan(tr,s))
        for arm in ARMS:
            base=start/f'{s}_{arm}'
            verify(base)
            fingerprint=sha_file(base/'net.pt')
            for rule in TREATMENTS:
                item=f'{s}_{arm}_{rule}'
                folder=runs/item
                cfg=check_end(folder)
                assert (cfg['seed'],cfg['arm'],cfg['treatment'])==(s,arm,rule)
                assert cfg['schedule']==expected and cfg['parent']==fingerprint
                assert cfg['group_A']==group_a(s)
                assert cfg['epochs']==10 and cfg['start_epoch']==100
                assert cfg['optimizer']=='reset Adam' and cfg['lr']==.0001
                assert cfg['weight']==(0. if rule=='C' else 1.)
                meta[item]=dict(config=cfg,checkpoint=sha_file(folder/'net.pt'),files=get(folder/'done.json'))
    assert len(meta)==18
    return meta


def direct_r2(estimated, mu, cov, samples, a):
    """Independently score fitted readouts on the original observations."""
    scale=np.diag(cov).clip(1.e-12)**.5
    z=(samples.reshape(-1,32).astype('float64')-mu)/scale
    gram=cov/np.outer(scale,scale)
    b=sorted(set(range(32))-set(a))
    err=0.
    for inputs,targets in ((a,b),(b,a)):
        beta=np.linalg.solve(gram[np.ix_(inputs,inputs)]+np.eye(16)*.001,gram[np.ix_(inputs,targets)])
        err+=np.sum((z[:,targets]-z[:,inputs]@beta)**2)
    np.testing.assert_allclose(estimated,1.-err/np.sum(z**2),rtol=1.e-8,atol=1.e-8)


@torch.inference_mode()
def score(net,arm,pack,device,bs):
    images,y,ids=pack
    nimg=len(y)
    activations=np.empty((nimg,4,32),np.float32)
    choice=np.zeros(nimg,bool)
    logits=np.empty((nimg,10),np.float32)
    before=state_hash(net)
    for j in range(0,nimg,bs):
        x=norm(images[j:j+bs],device)
        h=net[:20](x)
        pred=net[20:](h)
        if not j:
            torch.testing.assert_close(pred,net(x),rtol=.0002,atol=.003)
        if arm=='G':
            g=net[20].choose(h).flatten()
            assert torch.all((g==0)|(g==1))
            choice[j:j+len(x)]=g.cpu().numpy().astype(bool)
        logits[j:j+len(x)]=pred.cpu().numpy()
        activations[j:j+len(x)]=feature(h)[:,0].cpu().numpy()
    assert np.isfinite(logits).all() and np.isfinite(activations).all()
    assert state_hash(net)==before and not any(m.training for m in net.modules())
    return logits,choice,activations


def evaluate(split,pack,args,model_info,train=None):
    start=time.monotonic()
    _,y,ids=pack
    size=(len(SEEDS),len(ARMS),len(TREATMENTS))
    shape=size+(len(y),)
    means=np.zeros(size+(32,),float)
    seconds=np.zeros(size+(32,32),float)
    correct=np.zeros(shape,bool)
    ce=np.zeros(shape,np.float32)
    choice=np.zeros(shape,bool)
    diagnostics={}
    for i,s in enumerate(SEEDS):
        for j,arm in enumerate(ARMS):
            for k,t in enumerate(TREATMENTS):
                key=f'{s}_{arm}_{t}'
                folder=args.runs/key
                spec=model_info[key]
                assert sha_file(folder/'net.pt')==spec['checkpoint']
                ck=torch.load(folder/'net.pt',map_location='cpu',weights_only=True)
                assert ck['config']==spec['config']
                net=architecture(s,arm)[0]
                net.load_state_dict(ck['model'])
                net.requires_grad_(False).eval().to(args.device,memory_format=torch.channels_last)
                raw,gate,x=score(net,arm,pack,args.device,args.batch)
                idx=i,j,k
                correct[idx]=raw.argmax(1)==y
                ce[idx]=np.logaddexp.reduce(raw.astype('float64'),axis=1)-raw[np.arange(len(y)),y]
                assert np.isfinite(ce[idx]).all() and ce[idx].min()>=-1.e-6
                choice[idx]=gate
                means[idx],seconds[idx]=sample_moments(x)
                tr=(means[idx],seconds[idx]) if train is None else (train['mean'][idx],train['second'][idx])
                test=(means[idx],seconds[idx])
                q=representation(tr,test,group_a(s))
                direct_r2(q['ridge_r2'],tr[0],tr[1]-np.outer(tr[0],tr[0]),x,group_a(s))
                diagnostics[key]={'n':len(y),'correct':int(correct[idx].sum()),'explicit_r2':float(q['ridge_r2'])}
                if split=='validation':
                    val=read(folder/'validation.npz')
                    np.testing.assert_array_equal(val['ids'],ids)
                    np.testing.assert_array_equal(val['labels'],y)
                    dif=abs(val['logits']-raw)
                    changes=int((val['logits'].argmax(1)!=raw.argmax(1)).sum())
                    shifts=int((dif.max(1)>.03).sum())
                    diagnostics[key].update(mismatch=changes,large_shift=shifts,max_abs=float(dif.max()))
                    assert changes<=5 and shifts<=5,diagnostics[key]
                print('SCORE',split,key,'elapsed',round(time.monotonic()-start,1),'s',flush=True)
                del ck,net,x,raw
    dst=args.out/'compact'/(split+'.npz')
    save(dst, y=y, ids=ids, hit=correct, ce=ce, mean=means, second=seconds, gate=choice,
         seeds=SEEDS, arms=ARMS, rules=TREATMENTS, group_A=np.array([group_a(s) for s in SEEDS]))
    return dict(hash=sha_file(dst),diagnostics=diagnostics)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'cifar-10-binary.tar.gz')
    p.add_argument('--start',type=Path,default=ROOT/'routing/runs')
    p.add_argument('--runs',type=Path,default=HERE/'runs')
    p.add_argument('--out',type=Path,default=HERE/'records')
    p.add_argument('--batch',type=int,default=250)
    p.add_argument('--device',choices=['cpu','cuda','mps'],default='cuda')
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    args.out.mkdir(parents=True,exist_ok=True)
    assert sha_file(args.data)==CIFAR
    dev=data(args.data,'dev')
    spec=model_list(args.start,args.runs,dev['train'][2])
    script={**source(),**{str(f.relative_to(ROOT)):sha_file(f) for f in
             (HERE/'evaluate_decor.py', HERE/'stats_decor.py', HERE/'REPARTITION.md', ROOT/'routing/evaluate_routes.py')}}
    setup=dict(endpoints=spec,code=script,torch=str(torch.__version__),numpy=str(np.__version__),
               device=args.device,batch=args.batch,data=CIFAR)
    def score_split(split,pack,tr):
        check=args.out/(split+'.json')
        target=args.out/'compact'/(split+'.npz')
        if check.exists():
            out=get(check)
            assert out['setup']==setup and out['measurement']['hash']==sha_file(target)
            print('Reusing verified',split)
            return out['measurement']['hash']
        out=evaluate(split,pack,args,spec,tr)
        put(check,dict(setup=setup,measurement=out))
        return out['hash']
    train=score_split('train',dev['train'],None)
    tr=read(args.out/'compact/train.npz')
    val=score_split('validation',dev['validation'],tr)
    lock=args.out/'locked.json'
    summary=dict(setup=setup,train=train,validation=val)
    if not lock.exists():
        put(lock,dict(locked=summary,utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())))
    assert get(lock)['locked']==summary
    del dev
    print('LOCKED 18 endpoints, training moments and validation results',flush=True)
    test=score_split('test',data(args.data,'test')['test'],tr)
    put(args.out/'done.json',dict(lock=sha_file(lock),test=test))
    print('PASS all paired continuations and explicit reconstruction checks',flush=True)


if __name__=='__main__':
    main()
