"""Cross the four joint-training endpoints' branches and downstream networks.
For each target mask, hold all downstream weights fixed, re-estimate only downstream BN running
statistics on the same 45,000 train inputs. Report pre- and post-calibration validation results.
No optimizer, no test data and no gradient updates. Running again checks and reuses completed rows.
"""
from lib import *
import argparse
DEFAULT=ROOT/'cifar-10-binary.tar.gz'
@torch.no_grad()
def run(seed,archive,device):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    cfg=design(seed);n.SEED=seed
    out=dest(seed)/'splice'
    out.mkdir(exist_ok=True,parents=True)
    code=sha(Path(__file__))
    if (out/'complete.json').is_file():
        z=loadj(out/'complete.json')
        assert code==z['code'] and all(sha(out/k)==v for k,v in z['files'].items())
        print('Verified',seed,flush=True);return
    assert sha(archive)=='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
    raw=n.load_data(archive)
    ds=n.Dataset(raw,'cpu')
    val=np.load(IN/'samples.npz')
    np.testing.assert_array_equal(val['labels'],ds.vy.numpy())
    np.testing.assert_array_equal(val['val_ids'],raw[3])
    assert not np.intersect1d(raw[2],raw[3]).size and len(raw[2])==45000
    train,_,order=ds.epoch(111)
    ids,crops=n.order_and_crops(ds.train,111);aug=n.sha(crops.tobytes())
    assert [order,aug]==cfg['data'][0] and n.sha(ids.tobytes())==order
    model=restore(install(seed,device),seed,'PAH').requires_grad_(False)
    source=install(seed,'cpu').requires_grad_(False)
    mv=lambda x:x.to(device).contiguous(memory_format=torch.channels_last)
    h=torch.cat([model[:20](mv(x)) for x in ds.vx.split(250)])
    y=ds.vy.clone()
    del raw,ds
    allrows=[]
    created=now();tic=time.perf_counter()
    print('Begin',seed,device,created,'68 downstream BNs, no gradients',flush=True)
    for g in 'AB':
        for k in MASKS:
            target='J'+g+k
            check=verify_done(seed,target)
            reference=np.load(dest(seed)/'val'/(target+'.npz'))['z10']
            for donor in dict.fromkeys([k,'H','Z','L','S','P']):
                fr=(('P'+g+'H') if donor=='P' else ('J'+g+donor))
                item=target+'_'+donor; meta=out/(item+'.json')
                if meta.exists():
                    seen=loadj(meta)
                    assert seen['code']==code and seen['device']==device
                    assert all(sha(out/p)==v for p,v in seen['files'].items())
                    allrows.extend(seen['rows'])
                    continue
                restore(model,seed,target);restore(source,seed,fr)
                assert parts(model)==check['final']
                model[20].branch.load_state_dict(source[20].branch.state_dict())
                original=parts(model)
                assert original['F']==parts(source)['F'] and original['D']==check['final']['D']
                assert model[20].gate.flatten().nonzero().flatten().tolist()==columns(cfg['groups'],g,k)
                record=[];zout={}
                def assess(step):
                    model.eval()
                    now_state=parts(model)
                    assert all(original[t]==now_state[t] for t in ('prefix','F','Fb','Fp','Dp'))
                    assert (now_state['Db']==original['Db'])==(step==0)
                    bns=[bn for bn in model[21:].modules() if isinstance(bn,torch.nn.BatchNorm2d)]
                    assert len(bns)==68 and all(int(b.num_batches_tracked)==42240+step for b in bns)
                    z=batch(model[20:],h).cpu()
                    assert all(not q.requires_grad and q.grad is None for q in model.parameters())
                    assert parts(model)==now_state
                    err=0.;diff=0
                    if k==donor and step==0:
                        err=float(np.abs(z.numpy()-reference).max())
                        diff=int((z.numpy().argmax(1)!=reference.argmax(1)).sum())
                        assert err<.02 and diff<=3,(item,err,diff)
                    zout['z'+str(step)]=z.numpy()
                    record.append(dict(seed=seed,origin=g,target=k,donor=donor,step=step,**stats(z,y),
                        max_dev_own=err,flips_own=diff,branch=now_state['F'],downstream=now_state['Dp'],bn=now_state['Db']))
                assess(0)
                for bn in model[21:].modules():
                    if isinstance(bn,torch.nn.BatchNorm2d):bn.train()
                assert all(not m.training for layer in model[:21] for m in layer.modules())
                for step,x in enumerate(train.split(128),1):
                    model(mv(x))
                assert step==352
                assess(step)
                path=out/(item+'.npz')
                buf={name:b.cpu().numpy() for name,b in model.named_buffers() if int(name.split('.')[0])>=21}
                assert len(buf)==204
                np.savez_compressed(path,**zout,**buf)
                dump(meta,dict(code=code,device=device,files=manifest(out,[path]),rows=record))
                print(seed,item,'raw',record[0]['acc'],'calibrated',record[1]['acc'],round(time.perf_counter()-tic,2),flush=True)
                allrows+=record
                save(out/'matrix.csv',allrows)
    assert len(allrows)==80 and len({(r['origin'],r['target'],r['donor'],r['step'])for r in allrows})==80
    save(out/'matrix.csv',allrows)
    dump(out/'complete.json',dict(seed=seed,device=device,code=code,torch=str(torch.__version__),numpy=np.__version__,
              order=order,aug=aug,update_labels=False,train_images=45000,validation_images=5000,group_count=40,steps=352,
              backward=0,bn_modules=68,created=created,finished=now(),files=manifest(out,out.iterdir())))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('seed',type=int,choices=SEEDS)
    a.add_argument('--device',choices=['mps','cpu','cuda'],default='mps')
    a.add_argument('--archive',type=Path,default=DEFAULT)
    s=a.parse_args()
    run(s.seed,s.archive,s.device)
