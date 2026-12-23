"""Audit paired maps, predictions and counts locally. Rebuild a cross-device sample without CUDA graphs."""
from lib import *
from probe import verify_bank,keys,probes,read_test,test_bank
from swap import DEFAULT
from donors import check_maps
import argparse
@torch.no_grad()
def run(seed,split,archive):
    torch.set_num_threads(4)
    n.SEED=seed
    d=dest(seed)/split;top=ROOT/'tables'/str(seed)
    meta=loadj(d/'complete.json');spec=loadj(d/'spec.json')
    assert all(sha(d/k)==v for k,v in meta['files'].items())
    assert spec['config']==design(seed) and spec['bank']==sha(d/'bank.npz')
    for p in ('probe.py','inference.py','decide.py','lib.py','network.py','donors.py','test_design.py'):
        assert spec['env']['code'][p]==sha(SRC/p)
    if split=='test':
        assert spec['env']['frozen_sha']==sha(ROOT/'frozen.json')
        assert loadj(ROOT/'frozen.json')['snapshots'][str(seed)]==spec['snapshots']
    bank=np.load(d/'bank.npz');ids=bank['check'];yn=bank['y']
    assert len(ids)==10 and len(np.unique(ids))==10 and np.array_equal(yn[ids],np.arange(10))
    assert all(sha(model_file(seed,t))==spec['snapshots'][t] for t in keys() if t[0]!='P')
    verify_bank(yn,{k:bank[k] for k in bank if k not in ['y','check']})
    if split=='validation':
        raw=n.load_data(archive)
        np.testing.assert_array_equal(raw[3],np.load(IN/'samples.npz')['val_ids'])
        ds=n.Dataset(raw,'cpu')
        x,y=ds.vx,ds.vy
        b0=np.load(IN/'donors.npz')
        check_maps(yn,b0)
        for k in b0:np.testing.assert_array_equal(bank[k],b0[k][:9])
        del raw,ds
    else:
        x,y=read_test(archive,'cpu')
        for k,v in test_bank(yn).items():np.testing.assert_array_equal(bank[k],v)
    assert np.array_equal(yn,y.numpy())
    groups=design(seed)['groups']
    parentnet=install(seed,'cpu').requires_grad_(False)
    model=restore(install(seed,'cpu'),seed,'PAH').requires_grad_(False)
    ix=np.arange(0,len(y),len(y)//50)
    # One mapping from each of nine repeats on ten recipients (one from each category).
    need=np.unique(np.concatenate([ids]+[bank[k][:,ids].ravel()for k in bank if k not in ('check','y')]))
    prefix=model[:20](x[need])
    h=prefix[np.searchsorted(need,ids)]
    acc=rows(d/'measures.csv')
    normals={t['tag']:t for t in rows(d/'normal.csv')}
    audits=[];total=0
    def report(tag,key,reference,computed):
        delta=np.max(np.abs(reference-computed))
        flips=int((reference.argmax(-1)!=computed.argmax(-1)).sum())
        count=int(np.prod(computed.shape[:-1]))
        assert delta<.025 and flips<=1,(seed,tag,key,delta,flips)
        audits.append(dict(seed=seed,split=split,tag=tag,key=key,n=count,flips=flips,max_delta=float(delta)))
    for tag in keys():
        m,g,k=tag
        restore(parentnet,seed,'P'+g+'H')
        restore(model,seed,tag)
        item=loadj(d/(tag+'.json'))
        assert parts(model)==item['signature']
        zs=np.load(d/(tag+'.npz'))['z']
        stats0=stats(torch.from_numpy(zs),y)
        assert abs(float(normals[tag]['ce'])-stats0['ce'])<1e-6 and int(normals[tag]['hits'])==stats0['hits']
        if split=='validation' and m!='P':
            np.testing.assert_allclose(np.load(dest(seed)/'val'/(tag+'.npz'))['z10'],zs,rtol=.0003,atol=.0007)
        report(tag,'normal',zs[ix],model(x[ix]).numpy())
        entries=[t for t in acc if t['tag']==tag]
        assert len(entries)==2*len(probes(tag,split)) and len(entries)==len(item['rows'])
        for r in entries:
            site,role,kind=r['site'],r['group'],r['kind']
            assert (site,role) in probes(tag,split)
            key=r['key']
            assert key=='_'.join([tag,site,role,kind])
            rr=np.load(d/'raw'/(key+'.npz'))
            assert rr['pred'].shape==rr['ce'].shape==(9,len(y))
            assert rr['pred'].max()<10 and np.isfinite(rr['ce']).all() and rr['ce'].min()>=0
            hit=100*float((rr['pred']==yn).mean())
            assert abs(hit-float(r['acc']))<1e-8 and abs(rr['ce'].mean(dtype=float)-float(r['ce']))<1e-6
            assert abs(float(r['drop'])-stats0['acc']+hit)<1e-8
            assert abs(float(r['dce'])-float(r['ce'])+stats0['ce'])<1e-6
            total+=rr['pred'].size
            who=bank[('skip' if site=='skip' else 'F')+'_'+kind][:,ids].reshape(-1)
            original=h.repeat(9,1,1,1)
            changed=original.clone()
            cols=groups[g if role=='old' else other(g)]
            changed[:,cols]=prefix[np.searchsorted(need,who)][:,cols]
            # Explicitly construct the shortcut from slices without using the gated forward.
            bridge=original if site!='skip' else changed
            keep=columns(groups,g,k)
            residual=model[20].branch(original if site=='skip' else changed)
            if site=='delta':
                residual=residual-parentnet[20].branch(changed)+parentnet[20].branch(original)
            if keep:residual[:,keep]+=bridge[:,keep]
            out=model[21:](residual.relu()).view(9,10,10).numpy()
            report(tag,key,rr['check'],out)
            assert np.array_equal(rr['pred'][:,ids],rr['check'].argmax(-1))
            ce=torch.nn.functional.cross_entropy(torch.from_numpy(rr['check'].reshape(-1,10)).double(),y[ids].repeat(9),reduction='none')
            np.testing.assert_allclose(ce.numpy().reshape(9,10),rr['ce'][:,ids],atol=5e-6,rtol=2e-6)
        assert parts(model)==item['signature']
    assert total==meta['count']=={'validation':4500000,'test':6120000}[split]
    assert len(acc)==len(set(r['key'] for r in acc))
    save(top/(split+'_cpu.csv'),audits)
    print(seed,split,'verified',total,'probes, sampled',sum(t['n'] for t in audits),
          'CPU flips',sum(t['flips'] for t in audits),'max error',max(t['max_delta'] for t in audits))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('seed',type=int)
    a.add_argument('split',choices=('validation','test'))
    a.add_argument('--archive',type=Path,default=DEFAULT)
    args=a.parse_args()
    run(args.seed,args.split,args.archive)
