"""Rebuild the frozen-checkpoint study without modifying its input and reference files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SEEDS = (23,41,67)
# Keep archive paths portable. Restore the original names when staging the
# research scripts, since their frozen manifests identify files by basename.
PROTOCOLS = {
    'PROTOCOL.md': '预实验方案.md',
    'CALIBRATION.md': '校准对照方案.md',
    'BASELINE.md': '原始模型与加性对照.md',
}
JOBS = (
    ('extract.py','dev'), ('selector.py',), ('extract.py','test'), ('summarize.py','both'),
    ('calibrated.py','all'), ('bn_stats.py','both'),
    ('baseline.py','all'), ('paired_stats.py','both'),
)
FROZEN = ('extract.py','calibrated.py','baseline.py')
ANALYSIS = ('summarize.py','bn_stats.py','paired_stats.py')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def protect(path,blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise SystemExit(f'{path} changed. Keep the previous run and choose a different --work directory.')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(blob)

def prepare(archive,bases,work):
    if not __debug__:
        raise SystemExit('Keep Python assertions enabled.')
    if work.resolve() in (HERE.resolve(),(HERE/'reference').resolve()):
        raise SystemExit('Choose a separate work directory.')
    for source,name in PROTOCOLS.items():
        protect(work/name,(HERE/source).read_bytes())
    for file in sorted((HERE/'src').glob('*.py')):
        protect(work/'src'/file.name,file.read_bytes())
    # An independent full run has different weight hashes. Lock its own inputs on first use.
    names=read(HERE/'inputs.json')
    mapped={name:digest(archive/name) for name in names}
    weights={str(s):digest(bases/f'K3B19_{s}_A/net100.pt') for s in SEEDS}
    for key,value in [('inputs.json',mapped),('baseline.json',weights)]:
        protect(work/key,(json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8'))
    for seed in SEEDS:
        src=archive/f'inputs/{seed}/design.json'
        assert read(src)['seed']==seed
        for t in ['JAL','JBL']:
            meta=read(archive/f'results/{seed}/done/{t}.json')
            assert mapped[f'results/{seed}/models/{t}.pt']==meta['files'][f'models/{t}.pt']
    print('Input hashes match the historical set:',mapped==names and weights==read(HERE/'baseline.json'),flush=True)
    print('The numerical checks also verify prefix states, validation indices and normal predictions.',flush=True)

def call(script,*args,env=None):
    cmd=[sys.executable,'-Bu',str(script),*map(str,args)]
    print('+',script.name,*args,flush=True)
    subprocess.run(cmd,check=True,cwd=script.parent.parent,env=env)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run','replay'])
    p.add_argument('--experiment',type=Path,default=HERE.parent)
    p.add_argument('--base',type=Path,help='Directory containing K3B19_{seed}_A folders')
    p.add_argument('--archive',type=Path,help='CIFAR-10 binary tar.gz')
    p.add_argument('--device',choices=['cpu','mps','cuda','auto'],default='auto')
    p.add_argument('--work',type=Path,default=HERE/'work')
    p.add_argument('--compact',type=Path,default=(HERE/'reference/compact' if (HERE/'reference/compact').exists() else HERE/'compact'))
    p.add_argument('--out',type=Path,default=HERE/'replayed')
    a=p.parse_args()
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='3',OMP_NUM_THREADS='3',NVIDIA_TF32_OVERRIDE='0')
    if a.action=='replay':
        for prog in ANALYSIS:
            call(HERE/'src'/prog,'replay','--compact',a.compact.resolve(),'--out',a.out.resolve(),env=env)
        return
    orig=a.experiment.resolve()
    base=(a.base or orig/'base').resolve()
    archive=(a.archive or orig/'cifar-10-binary.tar.gz').resolve()
    work=a.work.resolve()
    if digest(archive)!='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd':
        raise SystemExit('The CIFAR-10 archive failed verification.')
    prepare(orig,base,work)
    if a.action=='prepare':return
    device=a.device
    if device=='auto':
        import torch
        device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    env.update(R20_ORIGINAL=str(orig),R20_PRETRAIN=str(base),R20_CIFAR=str(archive))
    for prog,*args in JOBS:
        if prog in FROZEN:args+=['--device',device]
        call(work/'src'/prog,*args,env=env)
    print('Frozen-model results:',work/'tables')

if __name__=='__main__':
    main()
