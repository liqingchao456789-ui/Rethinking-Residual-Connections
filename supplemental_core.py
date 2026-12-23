"""Auxiliary normal predictions only when the separate main pilot stopped after one seed.

This is not the conditional main study. Copy its immutable training outputs to a separate
directory and lock all 48 checkpoint hashes. No main analysis or test lock is overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import shutil
import sys
import tarfile
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'supplemental_core'
sys.path.insert(0,str(ROOT/'src'))
from lib import (SEEDS, sha, ck, verify_done, restore, install, torch, batch, loadj, dump, n)

def copy_checked(rel):
    source=ROOT/rel
    target=OUT/rel
    target.parent.mkdir(exist_ok=True,parents=True)
    if target.exists():
        assert sha(target)==sha(source),rel
    else:
        shutil.copyfile(source,target)

def lock(archive):
    assert sha(archive)=='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
    OUT.mkdir(exist_ok=True,parents=True)
    for path in sorted((ROOT/'src').glob('*.py')):
        copy_checked(path.relative_to(ROOT))
    for name in [*loadj(ROOT/'inputs/checks.json'),'checks.json']:
        copy_checked(Path('inputs')/name)
    files={}
    for s in SEEDS:
        loc=Path('results')/str(s)
        copy_checked(loc/'train.json')
        for tag in tags():
            m=verify_done(s,tag)
            for f in m['files']:
                copy_checked(loc/f)
            copy_checked(loc/'done'/f'{tag}.json')
            files[f'{s}/{tag}']=sha(OUT/loc/'models'/f'{tag}.pt')
    assert len(files)==48
    where=OUT/'paired_lock.json'
    frozen=dict(files=files,code=sha(Path(__file__)),reason='fixed three-seed follow-up only')
    if where.exists():assert loadj(where)==frozen
    else:dump(where,frozen)

def tags():
    return [m+g+k for m in 'DJ' for g in 'AB' for k in 'HZLS']

@torch.inference_mode()
def normal(s,part,images,device):
    p=OUT/'results'/str(s)/part
    p.mkdir(exist_ok=True)
    net=install(s,device)
    pre=restore(net,s,'PAH')[:20]
    xs=[]
    for array in np.array_split(images,len(images)//250):
        x=torch.from_numpy(array).float().mul_(1/255)
        x.sub_(torch.tensor([.4914,.4822,.4465]))
        x.div_(torch.tensor([.2470,.2435,.2616]))
        xs.append(pre(x.permute(0,3,1,2).to(device,memory_format=torch.channels_last)))
    for tag in tags():
        net=restore(net,s,tag)
        tail=net[20:]
        scores=torch.cat([tail(x) for x in xs]).cpu().numpy()
        assert np.isfinite(scores).all() and scores.shape==(len(images),10)
        np.savez_compressed(p/f'{tag}.npz',z=scores)
    print('Supplement only:',s,part,len(images),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lock(args.data)
    x,_,_,ids=n.load_data(args.data)
    for s in SEEDS:normal(s,'validation',x[ids],args.device)
    with tarfile.open(args.data,'r:gz') as f:
        member,=[m for m in f.getmembers() if Path(m.name).name=='test_batch.bin']
        raw=np.frombuffer(f.extractfile(member).read(),np.uint8).reshape(10000,3073)
    images=raw[:,1:].reshape(-1,3,32,32).transpose(0,2,3,1).copy()
    for s in SEEDS:normal(s,'test',images,args.device)

if __name__=='__main__':main()
