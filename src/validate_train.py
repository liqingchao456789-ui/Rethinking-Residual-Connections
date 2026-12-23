"""Independent local checks of every training trajectory, endpoint, optimizer start and frozen region."""
from lib import *
import argparse
def validate(seed,mode):
    torch.set_num_threads(4)
    d=dest(seed)
    where=ROOT/'tables'/str(seed)
    cfg=design(seed)
    env=loadj(d/'train.json')
    assert env['design']==cfg and env['env']['input_manifest']==sha(IN/'checks.json')
    for name in ('network.py','cifar.py','lib.py','steps.py','train.py','run.py'):
        assert env['env']['code'][name]==sha(SRC/name)
    net=install(seed,'cpu')
    samples=np.load(IN/'samples.npz')
    y=torch.from_numpy(samples['labels']).long()
    assert torch.bincount(y).tolist()==[500]*10
    detail=[]
    for g in 'AB':
        sig=parts(restore(net,seed,'P'+g+'H'))
        for k in MASKS:
            tag=mode+g+k
            check=verify_done(seed,tag)
            meta=ck(model_file(seed,tag))
            assert meta['mode']==mode and meta['source']==sha(parent(seed,g))
            records=rows(d/'curves'/(tag+'.csv'))
            assert len(records)==11
            last=parts(restore(net,seed,tag))
            assert sig==check['initial'] and last==check['final']
            assert check['cols']==columns(cfg['groups'],g,k)
            vals=np.load(d/'val'/(tag+'.npz'))
            for i,r in enumerate(records):
                assert int(r['step'])==352*(10+i) and int(r['epoch'])==i and int(r['seed'])==seed
                assert r['mode']==mode and r['tag']==tag and r['origin']==g and r['mask']==k
                assert int(r['trainable'])=={'D':1610890,'J':1629450}[mode]
                assert int(r['channels'])==len(check['cols']) and r['prefix']==cfg['prefix']
                assert np.isfinite(float(r['ce'])) and abs(int(r['hits'])*.02-float(r['acc']))<1e-8
                if i:assert [r['order'],r['aug']]==cfg['data'][i-1]
                for name in ('F','Fp','Fb','D','Dp','Db'):
                    assert (sig[name]!=r[name])==(i>0 and (mode=='J' or name[0]=='D')),(tag,i,name)
                    if i==10: assert last[name]==r[name]
                if i in (0,10):
                    z=torch.from_numpy(vals['z'+str(i)])
                    assert z.shape==(5000,10)
                    s=stats(z,y)
                    assert s['hits']==int(r['hits']) and abs(s['ce']-float(r['ce']))<1.e-6
                if i==0:
                    expected=cfg['initial'][g+k]
                    assert abs(float(r['ce'])-expected[1])<.002 and abs(expected[0]-int(r['hits']))<=2
            if mode=='J':
                ref=np.load(d/'val'/('D'+g+k+'.npz'))['z0']
                np.testing.assert_allclose(ref,vals['z0'],atol=.001,rtol=.0005)
            detail.append(dict(seed=seed,tag=tag,gate_channels=len(check['cols']),epochs=10,
                acc0=records[0]['acc'],acc1=records[1]['acc'],acc10=records[-1]['acc'],ce10=records[-1]['ce'],
                frozen_prefix=True,branch_updated=mode=='J',downstream_updated=True,
                parent_hash=check['parent'],model_hash=sha(model_file(seed,tag)),wall_seconds=check['seconds']))
    save(where/(mode+'_training_checks.csv'),detail)
    print(seed,mode,env['env']['device'],len(detail),'verified models, mean terminal val accuracy',round(np.mean([float(d['acc10']) for d in detail]),3))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('seed',type=int)
    ap.add_argument('policies',default='DJ',nargs='?')
    a=ap.parse_args()
    for mode in a.policies:validate(a.seed,mode)
