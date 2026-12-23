"""Score D_BN and cross the branch running statistics with D at inference."""
import argparse
import tarfile
import time
from train_bn import (CORE, HERE, ORDER, SEEDS, Path, n, np, torch, sha, check, ck, columns,
                      design, parts, loadj, dump, parent, save, now)
from lib import state, restore, install, gate, verify_done
from scipy.special import logsumexp
MASKS='HZLS'
MODES=['D','D_post','D_BN','D_BN_old','J']
ARCH='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'

def saved(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def dataset(archive,split):
    if split=='validation':
        x,y,_,ids=n.load_data(archive)
        ref=saved(CORE/'inputs/samples.npz')
        np.testing.assert_array_equal(ids,ref['val_ids'])
        np.testing.assert_array_equal(y[ids],ref['labels'])
        return x[ids],y[ids]
    with tarfile.open(archive,'r:gz') as f:
        item,=[a for a in f.getmembers() if Path(a.name).name=='test_batch.bin']
        z=np.frombuffer(f.extractfile(item).read(),np.uint8).reshape(10000,-1)
    return z[:,1:].reshape(-1,3,32,32).transpose(0,2,3,1).copy(),z[:,0].astype(np.int64)

def clean(x,device):
    h=torch.from_numpy(x).to(torch.float32).mul_(1./255)
    h.sub_(torch.tensor([.4914,.4822,.4465]))
    h.div_(torch.tensor([.2470,.2435,.2616]))
    return h.permute(0,3,1,2).to(device,memory_format=torch.channels_last)

def load_pair(s,g,k,src,device):
    meta=check(src/str(s),'B'+g+k)
    ref=verify_done(s,'D'+g+k)
    joint=verify_done(s,'J'+g+k)
    assert ref['initial']==meta['initial']==joint['initial']
    assert meta['parent']==ref['parent']==joint['parent']==sha(parent(s,g))
    old=restore(install(s,device),s,'D'+g+k).requires_grad_(False)
    new=install(s,device).eval().requires_grad_(False)
    ckpt=ck(src/str(s)/f'B{g}{k}.pt')
    assert ckpt['seed']==s and ckpt['step']==7040 and ckpt['mode']=='D_BN'
    assert ckpt['arm']=='B'+g+k
    new.load_state_dict(ckpt['model'])
    gate(new,columns(design(s)['groups'],g,k))
    assert torch.equal(new[20].gate,old[20].gate)
    assert torch.equal(ckpt['gate'],new[20].gate.cpu())
    assert parts(new)==meta['final'] and parts(old)==ref['final']
    assert state(old[20].branch,'params')==state(new[20].branch,'params')
    assert state(old[20].branch,'bn')!=state(new[20].branch,'bn')
    return old,new,meta

def snapshot(directory, seeds):
    manifest={}
    for s in seeds:
        folder=directory/str(s)
        env=loadj(folder/'environment.json')
        assert env['source']=={k:sha(HERE/k) for k in ('PROTOCOL.md','train_bn.py')}
        for k in ['lib.py','steps.py','network.py','train.py']:
            assert sha(CORE/'src'/k)==env['environment']['code'][k]
        assert env['environment']['input_manifest']==sha(CORE/'inputs/checks.json')
        for key in ORDER:
            item=check(folder,'B'+key)
            assert item['seed']==s and item['tag']=='B'+key
            manifest[f'{s}/B{key}']=item['hashes'][f'B{key}.pt']
    return manifest

@torch.inference_mode()
def score(s,split,images,y,args):
    nimg=len(y);bs=args.batch
    cfg=design(s)
    prefix=restore(install(s,args.device),s,'PAH')[:20].requires_grad_(False)
    assert state(prefix)==cfg['prefix']
    xx=[prefix(clean(images[i:i+bs],args.device)) for i in range(0,nimg,bs)]
    rows=[];values=np.empty((2,len(MODES),4,nimg,10),np.float32)
    out=args.out
    for i,g in enumerate('AB'):
        hsh=set()
        for j,k in enumerate(MASKS):
            tic=time.monotonic()
            old,new,meta=load_pair(s,g,k,args.runs,args.device)
            hsh.add(meta['final']['Fb'])
            d=values[i,:,j]
            base=CORE/'results'/str(s)/split
            d[0]=saved(base/f'D{g}{k}.npz')['z']
            d[4]=saved(base/f'J{g}{k}.npz')['z']
            first=old[20].branch;second=new[20].branch
            tail1,tail2=old[21:],new[21:]
            row=dict(seed=s,parent=g,mask=k,split=split,n=nimg,branch_BN=meta['final']['Fb'])
            oldpred=[]
            for batch,x in enumerate(xx):
                skip=x*old[20].gate
                a=(skip+first(x)).relu();b=(skip+second(x)).relu()
                if batch==0:
                    torch.testing.assert_close(a,old[20](x),atol=1.e-5,rtol=1.e-5)
                    torch.testing.assert_close(b,new[20](x),atol=1.e-5,rtol=1.e-5)
                both=torch.cat((a,b)).contiguous(memory_format=torch.channels_last)
                dd,db=tail1(both).chunk(2);bo,bb=tail2(both).chunk(2)
                oldpred.append(dd.cpu().numpy())
                d[1:4,batch*bs:batch*bs+len(x)]=torch.stack((db,bb,bo)).cpu().numpy()
            prev=np.concatenate(oldpred)
            mismatch=int((d[0].argmax(1)!=prev.argmax(1)).sum())
            err=float(np.abs(d[0]-prev).max())
            assert mismatch<=3 and err<.03,(mismatch,err)
            row.update(D_control_mismatch=mismatch,D_control_max=err)
            if split=='validation':
                orig=saved(args.runs/str(s)/f'B{g}{k}.npz')['logits']
                mismatch=int((orig.argmax(1)!=d[2].argmax(1)).sum())
                err=float(np.abs(orig-d[2]).max())
                assert mismatch<=3 and err<.03,(mismatch,err)
                row.update(B_validation_mismatch=mismatch,B_validation_max=err)
            assert np.isfinite(d).all()
            for m,z in zip(MODES,d):row[m]=100.*(z.argmax(1)==y).mean()
            print(s,g,k,split,round(row['D_BN'],3),round(time.monotonic()-tic,1),flush=True)
            rows.append(row)
        print('BN states within parent',s,g,len(hsh),flush=True)
    np.savez_compressed(out/f'{s}_{split}.npz',logits=values,y=y)
    save(out/f'{s}_{split}.csv',rows)
    return rows

def aggregate(out,split,rows):
    values=[];labels=None
    for s in SEEDS:
        p=saved(out/f'{s}_{split}.npz')
        if labels is None:labels=p['y']
        np.testing.assert_array_equal(labels,p['y'])
        values.append(p['logits'])
    z=np.stack(values)
    assert z.shape==(3,2,len(MODES),4,len(labels),10)
    hits=(z.argmax(-1)==labels)
    ce=(logsumexp(z.astype('float64'),axis=-1)-z[...,np.arange(len(labels)),labels]).mean(-1)
    (out/'compact').mkdir(exist_ok=True)
    np.savez_compressed(out/'compact'/f'{split}.npz',hit=hits,ce=ce,order=np.array(MODES),
                        masks=np.array(list(MASKS)),seeds=np.array(SEEDS),y=labels.astype('uint8'))
    save(out/'compact'/f'{split}_controls.csv',rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['validation','test','all'])
    p.add_argument('--runs',type=Path,default=HERE/'runs')
    p.add_argument('--out',type=Path,default=HERE/'records')
    p.add_argument('--data',type=Path,default=CORE/'cifar-10-binary.tar.gz')
    p.add_argument('--device',choices=['cpu','mps','cuda'],default='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    p.add_argument('--batch',type=int,default=200)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha(args.data)==ARCH
    lock=args.out/'locked.json'
    meta=dict(models=snapshot(args.runs,SEEDS),device=args.device,batch=args.batch,
              code=sha(Path(__file__)),torch=str(torch.__version__))
    for split in (['validation','test'] if args.phase=='all' else [args.phase]):
        if split=='test':assert loadj(lock)['setup']==meta
        x,y=dataset(args.data,split);rows=[]
        for s in SEEDS:
            rows.extend(score(s,split,x,y,args))
        aggregate(args.out,split,rows)
        if split=='validation':dump(lock,dict(setup=meta,utc=now()))

if __name__=='__main__':main()
