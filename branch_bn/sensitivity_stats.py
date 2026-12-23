"""Replay the fixed-donor sensitivity decomposition for the frozen-BN follow-up."""
from pathlib import Path
import argparse
import numpy as np
from stats_bn import HERE, SEEDS, MASKS, load, save, bootstrap


def terms(count):
    # [seed, parent, policy, mask, role, kind, image] with kind ordered same, cross.
    # Preserve integer differences until the last division by nine.
    assert count.dtype==np.uint8 and count.max()<=9
    diff=count[...,0,:].astype(np.int16)-count[...,1,:].astype(np.int16)
    old,other=diff[:,:,:,:,0],diff[:,:,:,:,1]
    values={}
    for role,v in [('old',old),('other',other),('specific',old-other)]:
        policies={'D':v[:,:,0],'D_BN':v[:,:,1],'J':v[:,:,2]}
        for a,b in [('J','D'),('D_BN','D'),('J','D_BN')]:
            policies[a+'-minus-'+b]=policies[a]-policies[b]
        for mode,y in policies.items():
            for i,k in enumerate(MASKS):
                values[role,mode,k]=y[:,:,i]
            values[role,mode,'off']=y[:,:,1]-y[:,:,0]
            values[role,mode,'on']=y[:,:,3]-y[:,:,2]
            values[role,mode,'on_minus_off']=values[role,mode,'on']-values[role,mode,'off']
        for k in (*MASKS,'off','on','on_minus_off'):
            np.testing.assert_array_equal(values[role,'J-minus-D',k],
                values[role,'J-minus-D_BN',k]+values[role,'D_BN-minus-D',k])
    return {k:v.astype('float64')/9 for k,v in values.items()}


def analyze(compact,out,split,main=None):
    a=load(compact/(split+'_sensitivity.npz'))
    y=a['y']
    c=a['count']
    assert c.shape==(3,2,3,4,2,2,len(y))
    assert list(a['order'])==['D','D_BN','J'] and list(a['seeds'])==SEEDS
    assert list(a['kinds'])==['same','cross'] and list(a['roles'])==['old','other']
    assert ''.join(a['masks'])==MASKS
    b=load(compact/(split+'.npz'))
    np.testing.assert_array_equal(y,b['y'])
    if main:
        old=load(main/(split+'.npz'))
        np.testing.assert_array_equal(old['y'],y)
        for j,role in enumerate(a['roles']):
            for k,kind in enumerate(a['kinds']):
                sub=c[:,:,:,:,j,k]
                np.testing.assert_array_equal(old[role+'_'+kind],sub[:,:,[0,2]])
    estimates=terms(c)
    bounds=bootstrap(estimates,y)
    res=[]
    for i,((role,key,condition),v) in enumerate(estimates.items()):
        parent=v.mean(-1)*100
        seeds=parent.mean(-1)
        res.append(dict(split=split,role=role,comparison=key,condition=condition,
                        mean=seeds.mean(),seed23=seeds[0],seed41=seeds[1],seed67=seeds[2],
                        parentA=parent[:,0].mean(),parentB=parent[:,1].mean(),lo=bounds[i,0],hi=bounds[i,1]))
        if role=='old' and condition in ('off','on') and 'minus' in key:
            print(split,role,key,condition,round(float(seeds.mean()),5),seeds.round(4),flush=True)
    save(out/(split+'_sensitivity.csv'),res)


def smoke():
    a=np.zeros((3,2,3,4,2,2,10),dtype=np.uint8)
    a[:,:,2,1,0,0]=7
    a[:,:,1,1,0,0]=4
    a[:,:,1,1,0,1]=1
    a[:,:,2,2,0,1]=8
    a[:,:,0,0,1,1]=2
    t=terms(a)
    np.testing.assert_allclose(t['old','J-minus-D','off'],7/9)
    np.testing.assert_allclose(t['old','J-minus-D_BN','off'],4/9)
    np.testing.assert_allclose(t['old','D_BN-minus-D','off'],3/9)
    np.testing.assert_allclose(t['old','J-minus-D','on'],8/9)
    np.testing.assert_allclose(t['specific','J-minus-D','off'],1.)
    print('PASS sensitivity signs, 9-donor denominator, branch specificity, BN decomposition')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compact',type=Path,default=HERE/'records/compact')
    p.add_argument('--out',type=Path,default=HERE/'tables')
    p.add_argument('--main',type=Path)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.smoke:
        smoke()
    else:
        for split in ('validation','test'):
            analyze(args.compact,args.out,split,args.main)
