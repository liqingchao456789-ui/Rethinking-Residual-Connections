"""From-scratch matched training. No access to official test examples in this script."""
import argparse, gc, hashlib, json, time, zipfile, os
from router import (SEEDS, ARMS, ORDERS, ROOT, HERE, Path, n, np, torch, nn, F,
                    Engine, architecture, group_a, N_PARAMS)
from train import write_ckpt, write_csv, cpu, sha_file, paired, plan_hash, validation

FILES=('net.pt','curve.csv','validation.npz','config.json')
def get(p):
    return json.loads(p.read_text(encoding='utf-8'))

def put(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(p)

def smoke():
    torch.set_num_threads(2)
    sample=torch.randn(8,3,32,32,generator=torch.Generator().manual_seed(12))
    target=torch.arange(8)
    for s in SEEDS:
        a=group_a(s)
        assert len(set(a))==16 and len(set(a)&set(range(8,24)))==8
    hashes=[]
    for arm in ARMS:
        e=Engine(23,arm,'cpu');hashes.append(e.init)
        net=e.net.eval()
        with torch.no_grad():
            x=net[:20](sample)
            layer=net[20];z=layer(x)
            f=layer.branch(x)
            if arm=='I':torch.testing.assert_close(z,F.relu(f+x))
            else:
                h=layer.choose(x);mask=layer.mask(h);q=layer.shortcut(x,h)
                assert ((mask==0)|(mask==1)).all() and (mask.sum((1,2,3))==16).all()
                torch.testing.assert_close(q.square().sum((1,2,3)),x.square().sum((1,2,3)))
                torch.testing.assert_close(z,F.relu(q+f))
                if arm=='G':
                    torch.testing.assert_close(h,torch.cat([layer.choose(v) for v in x.split(1)]))
                    torch.testing.assert_close(layer.shortcut(x,1-h)*q,torch.zeros_like(x))
        net.train();e.rate.fill_(.001)
        orig=e.w.clone()
        e.step(sample.contiguous(memory_format=torch.channels_last),target)
        assert torch.isfinite(e.w).all() and not torch.equal(e.w,orig) and e.count==1
        if arm=='G':
            assert net[20].decision[2].weight.grad.norm()>0
            assert not torch.equal(net[20].decision[2].weight,architecture(23,'G')[0][20].decision[2].weight)
        print('smoke OK',arm,e.init,e.w.numel(),flush=True)
    assert len(set(hashes))==1

def verify(p):
    m=get(p/'done.json')
    assert set(m)==set(FILES)
    for name,digest in m.items():assert sha_file(p/name)==digest,name

def pack(dest):
    target=dest/'trained_routes.zip'
    tmp=dest/'trained_routes.tmp'
    sub=[d for d in sorted(dest.iterdir()) if d.is_dir() and (d/'done.json').is_file()]
    assert sub
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for d in sub:
            verify(d)
            for name in FILES+('done.json',):z.write(d/name,d.name+'/'+name)
    tmp.replace(target)
    print('PACK',len(sub),sha_file(target),target.stat().st_size,flush=True)

def run(s,arm,ds,raw,dest,device):
    key=f'{s}_{arm}';p=dest/key;p.mkdir(parents=True,exist_ok=True)
    n.SEED=s
    e=Engine(s,arm,device);net=e.net
    spec=dict(seed=s,arm=arm,block=20,group_A=group_a(s),init=e.init,
              params=e.w.numel(),trainable_gate=32 if arm=='G' else 0,
              optimizer='Adam',batch=128,epochs=100,precision='FP32',
              torch=str(torch.__version__),numpy=str(np.__version__),
              device=torch.cuda.get_device_name() if device=='cuda' else device,
              train=n.sha(raw[2].tobytes()),validation=n.sha(raw[3].tobytes()),
              schedule=paired[str(s)]['plan'],
              source={str(f.relative_to(ROOT)):sha_file(f) for f in [
                HERE/'router.py',HERE/'train_routes.py',HERE/'PROTOCOL.md',
                *(ROOT/'warmup'/name for name in ('train.py','network.py','cifar.py','pairing.json'))]})
    if (p/'done.json').exists():
        verify(p)
        assert get(p/'config.json')==spec
        print('Reusing verified',key,flush=True);return
    put(p/'config.json',spec)
    print('START',key,spec['device'],spec['init'],time.strftime('%H:%M:%S'),flush=True)
    rows=[]
    restart=p/'restart.pt'
    if restart.exists():
        state=torch.load(restart,weights_only=True,map_location='cpu')
        assert state['spec']==spec
        rows=state['curve']
        net.load_state_dict(state['model'])
        e.v.copy_(state['v']);e.q.copy_(state['q']);e.count.fill_(len(rows)*352)
        del state
    if device=='cuda' and len(rows)<100:
        e.capture(ds)
        if not rows:e.check_graph(ds)
    for epoch in range(len(rows)+1,101):
        tic=time.perf_counter()
        x,y,o=ds.epoch(epoch)
        tl,ta=e.epoch(x,y,epoch)
        del x,y
        vl,va,z=validation(net,ds)
        assert np.isfinite(tl) and np.isfinite(vl)
        aug=n.sha(n.order_and_crops(ds.train,epoch)[1].tobytes())
        elapsed=time.perf_counter()-tic
        row=dict(seed=s,arm=arm,epoch=epoch,order=o,aug=aug,lr=n.lr_for(epoch),
                 train_loss=tl,train_acc=ta,val_loss=vl,val_acc=va,seconds=elapsed)
        rows.append(row);write_csv(p/'curve.csv',rows)
        if epoch%10==0 and epoch<100:
            write_ckpt(restart,dict(spec=spec,curve=rows,model=cpu(net),v=e.v.cpu(),q=e.q.cpu()))
        if epoch in (1,2) or epoch%10==0:
            print('EPOCH',key,epoch,'training',round(100*ta,3),'val',round(100*va,3),
                  'sec',round(elapsed,2),time.strftime('%H:%M:%S'),flush=True)
    assert plan_hash(rows)==spec['schedule']
    assert all(b.num_batches_tracked.item()==35200 for b in net.modules() if isinstance(b,(nn.BatchNorm1d,nn.BatchNorm2d)))
    assert all(torch.isfinite(p).all() for p in net.state_dict().values())
    if 'z' not in locals():_,_,z=validation(net,ds)
    np.savez_compressed(p/'validation.npz',ids=raw[3],labels=raw[1][raw[3]],logits=z)
    write_ckpt(p/'net.pt',dict(model=cpu(net),config=spec))
    put(p/'done.json',{k:sha_file(p/k) for k in FILES})
    verify(p)
    print('COMPLETE',key,flush=True)
    pack(dest)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'runs')
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    parser.add_argument('--arms',default='IFG')
    args=parser.parse_args()
    if args.smoke:
        smoke();return
    assert set(args.arms)<=set(ARMS) and len(args.arms)==len(set(args.arms))
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if args.device=='cuda':
        print('DEVICE',torch.cuda.get_device_name(),torch.__version__,np.__version__,flush=True)
    raw=n.load_data(args.data or n.fetch_and_check(ROOT))
    ds=n.Dataset(raw,args.device)
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    for s in args.seeds:
        for arm in ORDERS[s]:
            if arm not in args.arms:continue
            run(s,arm,ds,raw,dest,args.device)
            gc.collect()
            if args.device=='cuda':torch.cuda.empty_cache()
    pack(dest)
    print('ALL TRAINING COMPLETE',flush=True)

if __name__=='__main__':main()
