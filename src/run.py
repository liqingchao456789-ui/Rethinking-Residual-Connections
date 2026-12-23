"""Run one training or measurement stage, preserve the log and produce portable bundles."""
from pathlib import Path
from datetime import datetime,timezone
import time,sys,os,zipfile,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def export(seed,stage):
    d=ROOT/'results'/seed
    paths=[]
    if stage in ['D','J']:
        files=[d/'train.json']
        for sub,ext in [('models','pt'),('curves','csv'),('done','json'),('val','npz')]:
            group=sorted((d/sub).glob(stage+'??.'+ext));assert len(group)==8
            files+=group
        paths+=files
    else:
        assert (d/stage/'complete.json').is_file()
        paths+=[q for q in sorted((d/stage).rglob('*')) if q.is_file()]
    paths.append(ROOT/'logs'/f'{seed}_{stage}.log')
    path=ROOT/f'Q20_{seed}_{stage}_1223.zip'
    with zipfile.ZipFile(path.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in paths:z.write(p,p.relative_to(ROOT).as_posix())
    os.replace(path.with_suffix('.tmp'),path)
    print('BUNDLE',path.name,path.stat().st_size,digest(path),flush=True)
def run(seed,stage):
    assert stage in ['D','J','validation','test'] and seed in ['23','41','67']
    program='train.py' if stage in ['D','J'] else 'probe.py'
    log=ROOT/'logs'/f'{seed}_{stage}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    print('BEGIN',program,seed,stage,datetime.now(timezone.utc),flush=True)
    with log.open('a') as file:
        p=subprocess.Popen([sys.executable,'-Bu',str(ROOT/'src'/program),seed,stage],cwd=ROOT,
             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in p.stdout:
            print(line.rstrip(),file=file,flush=True)
            if line.startswith(('DONE','TRAIN','END','SCORE','PROBE','Error','TRACE','INFERENCE')):print(line.rstrip(),flush=True)
        status=p.wait()
    if status:
        print(log.read_text()[-2200:],flush=True)
        raise RuntimeError((program,seed,stage,status))
    export(seed,stage)
if __name__=='__main__':
    for seed in sys.argv[1].split(','):
        for stage in sys.argv[2:]:run(seed,stage)
