"""Evaluate after training. The official test set is scored only after the validation lock."""
import argparse, hashlib, json, time, tarfile, platform
from router import (Path, SEEDS, ARMS, HERE, ROOT, n, nn, np, torch, F, architecture, group_a)
from train_routes import verify, get, put, sha_file
import csv
from train import plan_hash, paired

TARGET='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
DEV='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
EXTRA=['A','B','A_drop_A','A_drop_B','B_drop_A','B_drop_B']

def save(path,**data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)

def read(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def load_net(s,arm,directory,dev):
    p=directory/f'{s}_{arm}'
    verify(p)
    cfg=get(p/'config.json')
    assert (cfg['seed'],cfg['arm'],cfg['epochs'],cfg['group_A'])==(s,arm,100,group_a(s))
    with (p/'curve.csv').open(newline='') as f:curve=list(csv.DictReader(f))
    assert [int(r['epoch']) for r in curve]==list(range(1,101))
    assert plan_hash(curve)==cfg['schedule']==paired[str(s)]['plan']
    for f,v in cfg['source'].items():
        assert sha_file(ROOT/f)==v,f
    state=torch.load(p/'net.pt',map_location='cpu',weights_only=True)
    assert state['config']==cfg
    m,_=architecture(s,arm)
    m.load_state_dict(state['model'],strict=True)
    assert sum(x.numel() for x in m.parameters())==cfg['params']
    assert all(b.num_batches_tracked.item()==35200 for b in m.modules() if isinstance(b,(nn.BatchNorm2d,nn.BatchNorm1d)))
    return m.eval().requires_grad_(False).to(dev,memory_format=torch.channels_last)

def data(arc,phase):
    assert sha_file(arc)==TARGET
    if phase=='dev':
        raw,y,tr,va=n.load_data(arc)
        return {k:(raw[v],y[v],v) for k,v in [('validation',va),('train',tr)]}
    with tarfile.open(arc,'r:gz') as f:
        file,=[u for u in f.getmembers() if Path(u.name).name=='test_batch.bin']
        raw=np.frombuffer(f.extractfile(file).read(),np.uint8).reshape(10000,-1)
    y=raw[:,0].copy().astype(np.int64)
    assert np.all(np.bincount(y)==1000)
    return {'test':(raw[:,1:].reshape(-1,3,32,32).transpose(0,2,3,1).copy(),y,np.arange(len(y)))}

def norm(v,dev):
    h=torch.from_numpy(v).float().mul_(1/255)
    h.sub_(torch.tensor([.4914,.4822,.4465]))
    h.div_(torch.tensor([.2470,.2435,.2616]))
    return h.permute(0,3,1,2).to(dev,memory_format=torch.channels_last)

def rms(a):
    return a.square().mean((1,2,3)).sqrt()

def feature(x):
    # Global 2x2 quadrants or four fixed locations (4,4),(4,12),(12,4),(12,12).
    q=x.reshape(-1,32,2,8,2,8).mean((3,5))
    centers=x[:,:,4::8,4::8]
    return torch.stack((q,centers),1).reshape(-1,2,32,4).permute(0,1,3,2)

def hit(z,y):return z.argmax(1)==y

def inspect(m,arm,u,full):
    x=m[:20](u)
    l=m[20];f=l.branch(x)
    a=x.new_ones((len(x),1,1,1))
    b=1-a
    choice=l.choose(x) if arm!='I' else a
    skip=l.shortcut(x,choice) if arm!='I' else x
    r=[F.relu(skip+f)]
    if arm=='G':
        sa,sb=l.shortcut(x,a),l.shortcut(x,b)
        r+=[F.relu(sa+f),F.relu(sb+f)]
        if full:
            dropA,dropB=l.branch(x*(1-l.group)),l.branch(x*l.group)
            r.extend([F.relu(v+w) for v in (sa,sb) for w in (dropA,dropB)])
    counts=len(r)
    ys=[]
    for k in range(0,counts,3):
        y=m[21:](torch.cat(r[k:k+3],0).contiguous(memory_format=torch.channels_last))
        ys.append(y.reshape(-1,len(x),10))
    mixed=torch.cat(ys)
    return (mixed,choice.flatten(),torch.stack((rms(x),rms(skip),rms(f),rms(r[0])),dim=1),
            torch.cat((feature(x),feature(f)),dim=-1))

def state_hash(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode());h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def evaluate(s,arm,subset,pack,dev,bs,dir_in,dir_out):
    t0=time.monotonic()
    p=dir_in/f'{s}_{arm}';m=load_net(s,arm,dir_in,dev)
    before=state_hash(m)
    images,y,ids=pack
    nimg=len(y);full=subset!='train'
    keys=['natural']+((EXTRA if full else EXTRA[:2]) if arm=='G' else [])
    z=np.empty((len(keys),nimg,10),np.float32)
    choose=np.empty(nimg,bool)
    amps=np.empty((nimg,4),np.float32)
    feat=np.empty((nimg,2,4,64),np.float32)
    for j in range(0,nimg,bs):
        x=norm(images[j:j+bs],dev)
        val,d,rr,fx=inspect(m,arm,x,full)
        if j==0:
            check=m(x)
            torch.testing.assert_close(val[0],check,atol=.003,rtol=.0002)
        z[:,j:j+len(d)]=val.cpu().numpy()
        choose[j:j+len(d)]=d.cpu().numpy().astype(bool)
        amps[j:j+len(d)]=rr.cpu().numpy()
        feat[j:j+len(d)]=fx.cpu().numpy()
    assert all(np.isfinite(b).all() for b in (z,amps,feat))
    assert state_hash(m)==before and not any(a.training for a in m.modules())
    if arm=='G':
        same=np.where(choose[:,None],z[1],z[2])
        np.testing.assert_allclose(same,z[0],rtol=.0002,atol=.003)
        assert np.array_equal(same.argmax(1),z[0].argmax(1))
    else:assert np.all(choose)
    score=float(100*hit(z[0],y).mean())
    diff=np.abs(amps[:,0]-amps[:,1])/np.maximum(amps[:,0],1e-6)
    item=dict(seed=s,arm=arm,split=subset,n=nimg,acc=score,device=dev,n_A=int(choose.sum()) if arm!='I' else None,
              params_fixed=before,max_rel_norm=float(diff.max()),near_zero=int(np.sum(amps[:,1]==0)),
              cifar=TARGET,model_sha=sha_file(p/'net.pt'),batch=bs)
    if subset=='validation':
        ref=read(p/'validation.npz')
        np.testing.assert_array_equal(y,ref['labels']);np.testing.assert_array_equal(ids,ref['ids'])
        delta=abs(z[0]-ref['logits'])
        mismatch=int((ref['logits'].argmax(1)!=z[0].argmax(1)).sum())
        item.update(mismatch=mismatch,max_abs=float(delta.max()),large_shift=int((delta.max(1)>.03).sum()))
        # Hard gates can switch for a near-zero logit due to numerical differences.
        assert mismatch<=5 and item['large_shift']<=5,item
        if arm=='G':item['fixed']='A' if hit(z[1],y).sum()>=hit(z[2],y).sum() else 'B'
    assert diff.max()<1.e-4, item
    dst=dir_out/f'{s}_{arm}_{subset}.npz'
    save(dst,order=np.array(keys),ids=ids,y=y,gate=choose,logits=z,rms=amps,features=feat)
    item.update(output=sha_file(dst),elapsed_s=time.monotonic()-t0)
    put(dst.with_suffix('.json'),item)
    print(s,arm,subset,round(score,4),item['n_A'],'mismatch',item.get('mismatch'),round(item['elapsed_s'],1),flush=True)
    return item

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dev','test','all'])
    parser.add_argument('--data',type=Path,default=ROOT/'cifar-10-binary.tar.gz')
    parser.add_argument('--device',default=DEV,choices=['cpu','cuda','mps'])
    parser.add_argument('--batch',type=int,default=200)
    parser.add_argument('--in-dir',type=Path,default=HERE/'runs')
    parser.add_argument('--out',type=Path,default=HERE/'records')
    args=parser.parse_args()
    torch.set_num_threads(3);torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    args.out.mkdir(exist_ok=True,parents=True)
    lock=args.out/'eval_lock.json'
    about={a:sha_file(HERE/a) for a in ('router.py','PROTOCOL.md','RECOVERY.md','evaluate_routes.py')}
    for phase in (['dev','test'] if args.mode=='all' else [args.mode]):
        if phase=='test':
            hitlock=get(lock)
            assert hitlock['files']==about and hitlock['device']==args.device and hitlock['batch']==args.batch
            for row in hitlock['models']:
                s=row['seed'];a=row['arm']
                assert row['model_sha']==sha_file(args.in_dir/f'{s}_{a}/net.pt')
                assert sha_file(args.out/f"{s}_{a}_{row['split']}.npz")==row['output']
        parts=data(args.data,phase)
        meta=[]
        for s in SEEDS:
            assert len({get(args.in_dir/f'{s}_{a}/config.json')['init'] for a in ARMS})==1
            for arm in ARMS:
                for split,pack in parts.items():
                    item=evaluate(s,arm,split,pack,args.device,args.batch,args.in_dir,args.out)
                    meta.append(item)
        if phase=='dev':
            put(lock,dict(files=about,models=meta,device=args.device,batch=args.batch,torch=str(torch.__version__),
                          cpu=platform.machine(),locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        else:put(args.out/'evaluation.json',dict(files=about,models=meta))
        del parts,pack

if __name__=='__main__':run()
