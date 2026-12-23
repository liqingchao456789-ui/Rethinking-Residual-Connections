"""Train paired ResNets. python -B src/train.py --kernels 3 --seeds 23 41 67"""
import csv,os,sys,time,json,gc,hashlib,zipfile,argparse
import network as n
from network import Path,torch,np,F,ROOT
SRC=Path(__file__).resolve().parent
paired=json.loads((SRC/'pairing.json').read_text())
save_epochs=(0,1,5,10,25,50,75,100)
def sha_file(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_csv(f,rows):
    tmp=f.with_suffix('.tmp')
    with tmp.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,f)
def write_ckpt(f,m):
    tmp=f.with_suffix('.tmp');torch.save(m,tmp);os.replace(tmp,f)
def cpu(m):
    return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def name(k,block,sd,arm):return f'K{k}B{block}_{sd}_{arm}'
def plan_hash(rows):
    return hashlib.sha256(('\n'.join(','.join(str(r[key]) for key in ('epoch','order','aug')) for r in rows)).encode()).hexdigest()
def preflight(k,block,device):
    torch.manual_seed(186)
    x=torch.randn((128,3,32,32)).to(device,memory_format=torch.channels_last)
    y=torch.randint(10,(128,)).to(device)
    for a in n.OFFSETS:
        m=n.model(23,a,k,block).to(device,memory_format=torch.channels_last).train()
        outputs=[]
        for _ in range(7):
            m.zero_grad(set_to_none=True)
            z=m(x);F.cross_entropy(z,y).backward()
            outputs.append(torch.cat([z.detach().flatten(),m[0][0].weight.grad.flatten()]).cpu())
        q=torch.stack(outputs)
        e=(q-q.median(0).values).abs().max().item()
        print('preflight',k,a,e,flush=True)
        assert torch.isfinite(q).all() and e<.001
@torch.inference_mode()
def validation(net,ds):
    net.eval()
    z=torch.cat([net(x) for x in ds.vx.split(250)])
    assert torch.isfinite(z).all()
    return float(F.cross_entropy(z,ds.vy)),float((z.argmax(1)==ds.vy).sum())/len(z),z.cpu().numpy()
def pack(out,p):
    if not (p/'done.json').is_file():return
    m=json.loads((p/'done.json').read_text())
    assert all(sha_file(p/k)==v for k,v in m.items())
    tmp=out/(p.name+'.part');dst=out/(p.name+'.zip')
    if not dst.exists():
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for f in list(m)+['done.json']:z.write(p/f,p.name+'/'+f)
        os.replace(tmp,dst)
    print('READY',dst.name,dst.stat().st_size,sha_file(dst),flush=True)
def run(sd,a,k,block,ds,raw,out,device):
    t0=time.perf_counter()
    key=name(k,block,sd,a);p=out/key;p.mkdir(parents=True,exist_ok=True)
    if (p/'done.json').exists():pack(out,p);return
    n.SEED=sd
    e=n.Engine(sd,a,k,block,device);net=e.net
    assert e.init==n.sha(b''.join(t.detach().cpu().numpy().tobytes() for t in net.parameters()))
    assert all(b.offset==(n.OFFSETS[a] if j==block else (0,0)) for j,b in enumerate(net[1:-1],1))
    cfg=dict(seed=sd,arm=a,k=k,block=block,offset=list(n.OFFSETS[a]),init=e.init,optimizer='Adam',
             batch=128,epochs=100,precision='FP32',torch=str(torch.__version__),numpy=str(np.__version__),
             device=torch.cuda.get_device_name() if device=='cuda' else device,
             train=n.sha(raw[2].tobytes()),validation=n.sha(raw[3].tobytes()),schedule=paired[str(sd)]['plan'],
             source={f:sha_file(SRC/f) for f in ('network.py','train.py','cifar.py','pairing.json')})
    print('START',key,cfg['device'],cfg['init'],time.strftime('%H:%M:%S'),flush=True)
    for q in out.glob(f'K{k}B{block}_{sd}_?/config.json'):
        other=json.loads(q.read_text())
        for field in ('init','train','validation','schedule','source','torch','numpy'):assert other[field]==cfg[field],field
    logs=[];snap={};restore=[]
    for q in p.glob('restart?.pt'):
        d=torch.load(q,map_location='cpu',weights_only=True)
        assert d['cfg']==cfg
        restore.append(d)
    if restore:
        d=max(restore,key=lambda z:z['count']);net.load_state_dict(d['model'])
        logs=d['logs'];snap=d['snap'];e.v.copy_(d['v']);e.q.copy_(d['q']);e.count.fill_(d['count'])
        assert len(logs)*352==d['count'];del restore,d
    else:snap[0]=cpu(net[block].branch)
    (p/'config.json').write_text(json.dumps(cfg,indent=2))
    if len(logs)<100 and device=='cuda':
        e.capture(ds)
        if not logs:e.check_graph(ds)
    for epoch in range(len(logs)+1,101):
        t=time.perf_counter()
        x,y,oi=ds.epoch(epoch)
        loss,acc=e.epoch(x,y,epoch)
        del x,y
        vloss,vacc,z=validation(net,ds)
        aug=n.sha(n.order_and_crops(ds.train,epoch)[1].tobytes())
        assert np.isfinite(loss) and np.isfinite(vloss)
        logs.append(dict(name=key,epoch=epoch,order=oi,aug=aug,lr=n.lr_for(epoch),train_loss=loss,train_acc=acc,
                    val_loss=vloss,val_acc=vacc,seconds=time.perf_counter()-t))
        write_csv(p/'epochs.csv',logs)
        if epoch in save_epochs:snap[epoch]=cpu(net[block].branch)
        if epoch%10==0 or epoch in (1,5):
            write_ckpt(p/f'restart{(epoch//10)%2}.pt',dict(cfg=cfg,model=cpu(net),v=e.v.cpu(),q=e.q.cpu(),count=e.count.item(),logs=logs,snap=snap))
        if epoch<=3 or epoch%5==0:print(key,epoch,round(loss,6),round(acc,5),round(vacc,5),round(logs[-1]['seconds'],2),flush=True)
    if 'z' not in locals():_,_,z=validation(net,ds)
    assert plan_hash(logs)==cfg['schedule']
    assert list(snap)==list(save_epochs) and all(int(m.num_batches_tracked)==35200 for m in net.modules() if isinstance(m,n.nn.BatchNorm2d))
    assert all(torch.isfinite(x).all() for x in net.state_dict().values())
    np.savez_compressed(p/'val.npz',ids=raw[3],labels=raw[1][raw[3]],logits=z)
    write_ckpt(p/'net100.pt',dict(model=cpu(net),cfg=cfg))
    write_ckpt(p/'branch.pt',snap)
    manifest={f:sha_file(p/f) for f in ('net100.pt','branch.pt','val.npz','epochs.csv','config.json')}
    (p/'done.json').write_text(json.dumps(manifest,indent=2))
    print(key,'finished',int(time.perf_counter()-t0),'s',flush=True)
    pack(out,p)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'gpu')
    parser.add_argument('--seeds',nargs='+',type=int,default=[23,41,67])
    parser.add_argument('--kernels',nargs='+',type=int,default=[3])
    parser.add_argument('--block',type=int,default=19)
    parser.add_argument('--arms',default='')
    parser.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    args=parser.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if args.device=='cuda':print('DEVICE',torch.cuda.get_device_name(),torch.__version__,np.__version__,flush=True)
    data=n.load_data(args.data or n.fetch_and_check(ROOT))
    ds=n.Dataset(data,args.device)
    for k in args.kernels:
        if args.device=='cuda':preflight(k,args.block,args.device)
        for sd in args.seeds:
            arms=args.arms or n.PLAN[sd]
            assert set(arms)<=set(n.OFFSETS) and len(arms)==len(set(arms))
            for a in arms:
                run(sd,a,k,args.block,ds,data,args.out,args.device)
                gc.collect()
                if args.device=='cuda':torch.cuda.empty_cache()
    print('ALL DONE',flush=True)
if __name__=='__main__':main()
