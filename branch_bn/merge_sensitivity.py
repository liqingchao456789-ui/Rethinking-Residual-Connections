"""Validate matched donor assignments and compress predictions for D, D_BN, J."""
import argparse
import hashlib
import os
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CORE=Path(os.environ.get('R20_CORE',HERE.parent)).resolve()
SEEDS=(23,41,67)
MODES=('D','B','J')
ROLES=('old','other')
KINDS=('same','cross')
MASKS='HZLS'


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def mat(file):
    with np.load(file,allow_pickle=False) as src:
        return {k:src[k] for k in src.files}


def check_bank(z):
    y=z['y']
    n=len(y)
    for key in KINDS:
        ids=z['F_'+key]
        assert ids.shape==(9,n)
        assert np.all(np.sort(ids,axis=1)==np.arange(n))
        assert not np.any(ids==np.arange(n))
        if key=='same':
            assert (y[ids]==y).all()
        else:
            assert (np.sort(np.vstack((y,y[ids])),axis=0)==np.arange(10)[:,None]).all()
    assert (np.diff(np.sort(np.vstack((z['F_same'],z['F_cross'])),axis=0),axis=0)>0).all()


def old_records(split,mode,bn):
    """Return the identical donor predictions from the four-mask study."""
    assert mode in ('D','J')
    pred=np.empty_like(bn['pred'])
    y=bn['y']
    for i,s in enumerate(SEEDS):
        root=CORE/'results'/str(s)
        d=root/split
        complete=read(d/'complete.json')
        assert complete['seed']==s and complete['split']==split
        info=read(d/'spec.json')
        assert sha(d/'bank.npz')==info['bank']
        for key in ('y','F_same','F_cross'):
            np.testing.assert_array_equal(mat(d/'bank.npz')[key],bn[key])
        for j,g in enumerate('AB'):
            for k,c in enumerate(MASKS):
                tag=mode+g+c
                src=read(root/'done'/(tag+'.json'))
                assert src['parent']==sha(CORE/f'inputs/{s}/{g}.pt')
                assert sha(root/f'models/{tag}.pt')==info['snapshots'][tag]==src['files'][f'models/{tag}.pt']
                assert sha(d/(tag+'.json'))==complete['files'][tag+'.json']
                files=read(d/(tag+'.json'))['files']
                for u,role in enumerate(ROLES):
                    for v,kind in enumerate(KINDS):
                        name=f'raw/{tag}_F_{role}_{kind}.npz'
                        assert sha(d/name)==files[name]
                        q=mat(d/name)['pred']
                        assert q.shape==(9,len(y)) and q.min()>=0 and q.max()<=9
                        pred[i,j,k,u,v]=q
    return pred


def measured(folder, mode, split, runs):
    d=folder/mode
    done=read(d/'done.json')
    for f in ('lock.json',split+'.json',split+'.npz'):
        assert sha(d/f)==done[f]
    check=read(d/(split+'.json'))
    assert check['sha']==done[split+'.npz'] and check['source']==done['lock.json']
    cfg=read(d/'lock.json')['setup']
    assert cfg['mode']==mode and cfg['manifest']==sha(CORE/'inputs/checks.json')
    for f in ('SENSITIVITY.md','probe_bn.py','train_bn.py'):
        assert sha(HERE/f)==cfg['code'][f]
    for f in ('probe.py','inference.py','test_design.py','network.py','donors.py','lib.py'):
        assert sha(CORE/'src'/f)==cfg['core'][f]
    for s in SEEDS:
        for g in 'AB':
            for k in MASKS:
                tag=mode+g+k
                path=runs/str(s) if mode=='B' else CORE/f'results/{s}/models'
                assert sha(path/(tag+'.pt'))==cfg['models'][f'{s}/{tag}']
    z=mat(d/(split+'.npz'))
    assert tuple(z['seeds'])==SEEDS and tuple(z['roles'])==ROLES and tuple(z['kinds'])==KINDS
    assert ''.join(z['masks'])==MASKS
    check_bank(z)
    assert z['pred'].shape==(3,2,4,2,2,9,len(z['y'])) and z['pred'].max()<=9
    return z


def merge(args,split):
    bn=measured(args.src,'B',split,args.runs)
    y=bn['y']
    score=mat(args.out/(split+'.npz'))
    np.testing.assert_array_equal(y,score['y'])
    assert list(score['order'])==['D','D_post','D_BN','D_BN_old','J']
    allcounts=[]
    for i,mode in enumerate(MODES):
        if mode=='B' or args.paired:
            z=bn if mode=='B' else measured(args.src,mode,split,args.runs)
            for name in ('y','F_cross','F_same'):
                np.testing.assert_array_equal(z[name],bn[name])
            mismatch=np.count_nonzero((z['normal']==y)!=score['hit'][:,:,2*i],axis=-1)
            assert mismatch.max()<=3,mismatch
            print(split,mode,'max unperturbed mismatch per checkpoint',int(mismatch.max()),
                  'max direct logit check error',float(z['maxerr'].max()),flush=True)
            pred=z['pred']
        else:
            pred=old_records(split,mode,bn)
        allcounts.append((pred==y).sum(axis=-2,dtype=np.uint8))
    count=np.stack(allcounts,axis=2)
    assert count.shape==(3,2,3,4,2,2,len(y)) and count.max()<=9
    named={k:bn[k] for k in ('y','seeds','kinds','masks','roles')}
    for kind in KINDS:
        named['donor_sha_'+kind]=hashlib.sha256(bn['F_'+kind].astype('<i4').tobytes()).hexdigest()
    np.savez_compressed(args.out/(split+'_sensitivity.npz'),count=count,order=['D','D_BN','J'],**named)
    print('Compressed donor measurements',split,count.shape,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--src',type=Path,default=HERE/'probes')
    p.add_argument('--runs',type=Path,default=HERE/'runs')
    p.add_argument('--out',type=Path,default=HERE/'records/compact')
    p.add_argument('--paired',action='store_true',help='Use D/J reruns for the supplementary three-seed path.')
    a=p.parse_args()
    for split in ('validation','test'):
        merge(a,split)
