"""Quantify branch exchange penalties using recalibrated and raw scores. Keep the direction of each exchange."""
from analyze import *
PAIRS={'remove_off':('H','Z'),'remove_on':('L','S'),'add_kept':('H','L'),'add_removed':('Z','S'),
       'switch':('H','S'),'neither_vs_both':('Z','L')}
def run(seeds):
    allrows=[];penalties=[];collections={};y=np.load(ROOT/'inputs/samples.npz')['labels']
    parentloss=[]
    for seed in seeds:
        d=RES/str(seed)/'splice'
        meta=load(d/'complete.json')
        published='1d3d791a2f337f6e5598828c535f4b5488de3f60626c0e6c5fdd5de26b22edd3'
        assert meta['code'] in (published,sha(ROOT/'src/swap.py')) and all(sha(d/k)==v for k,v in meta['files'].items())
        z=read(d/'matrix.csv')
        assert len(z)==80 and meta['steps']==352 and meta['group_count']==40
        zs={}
        for r in z:
            g,k,a,i=r['origin'],r['target'],r['donor'],int(r['step'])
            tag='J'+g+k
            u=np.load(d/(tag+'_'+a+'.npz'))['z'+str(i)]
            ok,ce,_=summary(u,y)
            assert abs(float(r['acc'])-ok.mean())<1e-8 and abs(float(r['ce'])-ce.mean())<1e-6
            zs[g,k,a,i]=ok
            if k==a and not i:
                ref=np.load(RES/str(seed)/'val'/(tag+'.npz'))['z10']
                assert np.max(np.abs(u-ref))<.02
        for g in G:
            for i in [0,352]:
                matrix={(k,a):zs[g,k,a,i] for k in K for a in K+'P'}
                for k in K:
                    for a in K+'P':
                        loss=matrix[k,k]-matrix[k,a]
                        allrows.append(dict(seed=seed,origin=g,step=i,target=k,donor=a,accuracy=matrix[k,a].mean(),
                                     native=matrix[k,k].mean(),cost=loss.mean()))
                        collections.setdefault(f'{i}|{k}|{a}',[]).append(loss)
                    v=matrix[k,k]-matrix[k,'P']
                    parentloss.append(dict(seed=seed,origin=g,step=i,target=k,loss_parent=v.mean()))
                for name,(a,b) in PAIRS.items():
                    forward=matrix[b,b]-matrix[b,a]
                    reverse=matrix[a,a]-matrix[a,b]
                    combined=.5*(forward+reverse)
                    penalties.append(dict(seed=seed,origin=g,step=i,effect=name,from_mask=a,to_mask=b,
                         forward=forward.mean(),reverse=reverse.mean(),symmetric=combined.mean()))
                    collections.setdefault(f'{i}|{name}|symmetric',[]).append(combined)
                    collections.setdefault(f'{i}|{name}|forward',[]).append(forward)
                    collections.setdefault(f'{i}|{name}|reverse',[]).append(reverse)
    for i in (0,352):
        for name,x1,x2 in [('remove_mean','remove_off','remove_on'),('add_mean','add_kept','add_removed')]:
            collections[f'{i}|{name}|symmetric']=[(a+b)/2 for a,b in zip(collections[f'{i}|{x1}|symmetric'],collections[f'{i}|{x2}|symmetric'])]
        collections[f'{i}|remove_minus_add|symmetric']=[a-b for a,b in zip(collections[f'{i}|remove_mean|symmetric'],collections[f'{i}|add_mean|symmetric'])]
    assert all(len(rows)==len(seeds)*2 for rows in collections.values())
    ci=bootstrap(y,{k:np.mean(v,axis=0) for k,v in collections.items()})
    target=T/'splice'
    write(target/'branch_swap.csv',allrows)
    write(target/'paired_swaps.csv',penalties)
    write(target/'parent_rollback.csv',parentloss)
    write(target/'intervals.csv',[dict(step=k.split('|')[0],condition=k.split('|')[1],term=k.split('|')[2],
                     mean=val[0],lo=val[1],hi=val[2])for k,val in ci.items()])
    save(target/'summary.json',dict(seeds=seeds,ci=ci))
    for name in ['remove_off','remove_on','add_kept','add_removed','switch','remove_minus_add']:
        print(name,[round(v,3)for v in ci[f'352|{name}|symmetric']])
if __name__=='__main__':run(list(map(int,sys.argv[1:])))
