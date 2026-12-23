"""Reproduce and verify the block-20 follow-ups. Entry points are documented in docs/FOLLOWUPS.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SEL=ROOT/'selection' if (ROOT/'selection/src/common.py').is_file() else ROOT
BN=ROOT/'branch_bn'
RT=ROOT/'routing'
DC=ROOT/'decorrelation'
RESULT=ROOT/'replayed'/'followups'
ARCHIVE_SHA='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'

def run(script,*args,env=None):
    settings=os.environ.copy()
    settings.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='3',VECLIB_MAXIMUM_THREADS='3',
                    PYTHONNOUSERSITE=os.environ.get('PYTHONNOUSERSITE',''))
    if env:settings.update(env)
    print('+',Path(script).name,*args,flush=True)
    subprocess.run([sys.executable,'-Bu',str(script),*map(str,args)],cwd=ROOT,env=settings,check=True)

def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def replay(which):
    """Use published references in a release, or raw output folders in the standalone lab."""
    from audit_extensions import compare
    package=SEL!=ROOT
    if which in ('all','selection'):
        to=RESULT/'selection'
        run(SEL/'run_selection.py','replay','--out',to)
        if package:
            compare(SEL/'reference/tables',to)
        else:
            assert len(list(to.glob('*.csv')))==16
            compare(to,SEL/'tables')
    if which in ('all','branch_bn'):
        to=RESULT/'branch_bn'
        compact=BN/('reference/compact' if package else 'records/compact')
        extra=['--main',ROOT/'reference/records'] if package else []
        for script in ('stats_bn.py','sensitivity_stats.py'):
            run(BN/script,'--compact',compact,'--out',to,*extra)
        compare(BN/('reference/tables' if package else 'tables'),to)
    if which in ('all','routing'):
        to=RESULT/'routing'
        compact=RT/('reference/compact' if package else 'replayed/compact')
        for script in ('statistics_routes.py','reconstruction_policy.py'):
            run(RT/script,'--compact',compact,'--out',to)
        compare(RT/('reference/tables' if package else 'tables'),to)
    if which in ('all','decorrelation'):
        to=RESULT/'decorrelation'
        compact=DC/('reference/compact' if package else 'records/compact')
        run(DC/'stats_decor.py','--compact',compact,'--out',to)
        compare(DC/('reference/tables' if package else 'tables'),to)
    print('PASS CPU replay:',which,flush=True)

def smoke(core):
    run(ROOT/'audit_extensions.py')
    run(BN/'sensitivity_stats.py','--smoke')
    run(RT/'reconstruction_policy.py','--smoke')
    run(RT/'train_routes.py','--smoke')
    run(DC/'stats_decor.py','--smoke')
    run(DC/'train_decor.py','--smoke')
    if not (core/'src/lib.py').is_file():
        raise SystemExit('Set --experiment to the main study root to locate its training definitions.')
    run(BN/'train_bn.py','--smoke',env={'R20_CORE':str(core)})

def route(data,device,no_train):
    if not no_train:
        run(RT/'train_routes.py','--data',data,'--device','cuda')
    run(RT/'evaluate_routes.py','all','--data',data,'--device',device)
    run(RT/'compact_routes.py')
    run(RT/'statistics_routes.py')
    run(RT/'reconstruction_policy.py')

def decorrelation(data,device,no_train):
    if not no_train:
        if not all((RT/'runs'/f'{s}_{a}'/'done.json').is_file() for s in (23,41,67) for a in 'IG'):
            run(RT/'train_routes.py','--data',data,'--device','cuda','--arms','IG')
        run(DC/'train_decor.py','--data',data,'--device','cuda')
    run(DC/'evaluate_decor.py','--data',data,'--device',device)
    run(DC/'stats_decor.py')

def paired_main(core,data):
    """Optional supplemental stage. Never changes the historical pilot decision or test lock."""
    needed=[core/f'results/{s}/{part}/{t}{g}{k}.npz'
            for s in (23,41,67) for t in 'DJ' for g in 'AB' for k in 'HZLS'
            for part in ('validation','test')]
    if all(p.is_file() for p in needed):return core
    if core!=ROOT:
        raise SystemExit('Selected external experiment is incomplete. Provide all D/J endpoints and normal scores.')
    if not (core/'inputs/checks.json').exists():
        raise SystemExit('Run python reproduce.py prepare to build all six parents first.')
    print('The supplementary study requires three seeds regardless of the original expansion decision.')
    missing=[s for s in (23,41,67) if not all(
        (core/f'results/{s}/done/{t}{g}{k}.json').exists() for t in 'DJ' for g in 'AB' for k in 'HZLS')]
    if missing:
        run(ROOT/'src/run.py',','.join(map(str,missing)),'D','J')
    run(ROOT/'supplemental_core.py','--data',data)
    return ROOT/'supplemental_core'

def train_bn(core,data):
    """Use an external experiment as a read-only input, even if its dataset is elsewhere."""
    local=core/'cifar-10-binary.tar.gz'
    if local.is_file() and sha(local)==ARCHIVE_SHA:
        run(BN/'train_bn.py',env={'R20_CORE':str(core)})
        return
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory(prefix='paired-bn-') as d:
        stage=Path(d).resolve()
        shutil.copytree(core/'src',stage/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        checks=core/'inputs/checks.json'
        index=json.loads(checks.read_text(encoding='utf-8'))
        for name in [*index,'checks.json']:
            dest=stage/'inputs'/name
            if not dest.resolve().is_relative_to(stage/'inputs'):
                raise ValueError('Unexpected parent path')
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(core/'inputs'/name,dest)
        shutil.copyfile(data,stage/local.name)
        run(BN/'train_bn.py',env={'R20_CORE':str(stage)})

def donor_check(core,data,device,env):
    """Complete the fixed-donor replication without using the primary study to select a checkpoint."""
    modes=['B']
    paired=not all((core/f'results/{seed}/{part}/complete.json').is_file()
                   for seed in (23,41,67) for part in ('validation','test'))
    if paired:
        modes.extend(['D','J'])
    needed=[k for k in modes if not (BN/'probes'/k/'done.json').is_file()]
    if needed:
        run(BN/'probe_bn.py','--data',data,'--device',device,'--modes',*needed,env=env)
    run(BN/'merge_sensitivity.py',*(['--paired'] if paired else []),env=env)
    run(BN/'sensitivity_stats.py')

def main():
    if not __debug__:raise SystemExit('Please run Python without -O.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',choices=['verify','smoke','selection','routing','branch_bn','decorrelation','all','figures'])
    parser.add_argument('--only',choices=['all','selection','branch_bn','routing','decorrelation'],default='all',help='Limit CPU replay or figure rendering.')
    parser.add_argument('--reference',action='store_true',help='Replot the published tables instead of a new run.')
    parser.add_argument('--no-train',action='store_true',help='Re-evaluate existing training outputs.')
    parser.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto',help='Inference only. Training uses CUDA.')
    parser.add_argument('--experiment',type=Path,default=ROOT,help='Main experiment, including inputs and results.')
    parser.add_argument('--base',type=Path,help='Directory with K3B19_{seed}_A base models.')
    parser.add_argument('--archive',type=Path,help='CIFAR-10 binary .tar.gz')
    a=parser.parse_args()
    if a.job=='verify':
        run(ROOT/'audit_extensions.py')
        replay(a.only)
        run(ROOT/'tests/paper_checks.py','--only',a.only)
        return
    if a.job=='smoke':
        smoke(a.experiment.resolve())
        return
    if a.job=='figures':
        if a.reference and SEL==ROOT:
            raise SystemExit('Use figures without --reference in the local experiment folder.')
        run(ROOT/'plot_results.py','--only',a.only,*(['--reference'] if a.reference else []))
        if a.only=='all':
            run(ROOT/'make_report.py',*(['--reference'] if a.reference else []))
        return
    main_dir=a.experiment.resolve()
    base=a.base.resolve() if a.base else main_dir/'base'
    data=(a.archive or main_dir/'cifar-10-binary.tar.gz').resolve()
    if not data.is_file() and data==ROOT/'cifar-10-binary.tar.gz':
        run(ROOT/'reproduce.py','data')
    if not data.is_file() or sha(data)!=ARCHIVE_SHA:
        raise SystemExit('Provide a verified CIFAR-10 archive using --archive or reproduce.py data.')
    import torch
    device=a.device
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if a.job in ('all','branch_bn','routing','decorrelation') and not a.no_train and not torch.cuda.is_available():
        raise SystemExit('Training needs CUDA. Use verify for replay, or --no-train for previously trained models.')
    if a.job in ('all','selection','branch_bn'):
        main_dir=paired_main(main_dir,data)
    if a.job in ('all','selection'):
        run(SEL/'run_selection.py','run','--experiment',main_dir,'--base',base,'--archive',data,'--device',device)
    if a.job in ('all','branch_bn'):
        env={'R20_CORE':str(main_dir)}
        if not a.no_train:
            train_bn(main_dir,data)
        run(BN/'evaluate_bn.py','all','--data',data,'--device',device,env=env)
        run(BN/'stats_bn.py')
        donor_check(main_dir,data,device,env)
    if a.job in ('all','routing'):route(data,device,a.no_train)
    if a.job in ('all','decorrelation'):decorrelation(data,device,a.no_train)

if __name__=='__main__':main()
