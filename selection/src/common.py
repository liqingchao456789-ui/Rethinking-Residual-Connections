"""Shared settings. Relative paths point to the two pre-existing sibling experiments."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, csv, json, os, tempfile, platform
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'records'
TAB = ROOT/'tables'
CHECK = ROOT/'checks'
BASE = Path(os.environ.get('R20_ORIGINAL', str(ROOT.parent.parent/'期末论文'/'GPT_ResNet110_跳连移除与新增四组对照_20261223')))
ARCHIVE = Path(os.environ.get('R20_CIFAR',str(BASE.parent/'GPT_CIFAR10_自然训练实验'/'cifar-10-binary.tar.gz')))
SEEDS = (23,41,67)
TAGS = ('JAL','JBL')
ORDER = [(s,t) for s in SEEDS for t in TAGS]
ARCHIVE_SHA='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
LEVELS={'hard':0.,'mild':.75}
# Keys state which group is attenuated at which entrance, not which group is retained.
CELLS=('SA','SB','FA','FB','SAFA','SAFB','SBFA','SBFB')
ALL=['full']+[l+'_'+c for l in LEVELS for c in CELLS]
TRAIN=['hard_SA','hard_SB']
def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p):
    return Path(p).read_text(encoding='utf8')
def get(p):
    return json.loads(readj(p))
def put(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    t.replace(p)
def csvout(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if not rows:raise ValueError(p)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def readcsv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def store(p,**data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(p)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def fname(s,t,split):
    return OUT/f'{s}_{t}_{split}.npz'
def featfile(s,split):
    return OUT/f'{s}_x_{split}.npz'
def basecode(*files):
    return {q:digest(ROOT/'src'/q) for q in files}
def manifest(p):
    return {str(a.relative_to(ROOT)):digest(a) for a in p}
def check_hashes(h):
    for k,v in h.items():
        assert digest(ROOT/k)==v,k
def setup():
    for d in [OUT,TAB,CHECK,ROOT/'logs',ROOT/'figures']:d.mkdir(parents=True,exist_ok=True)
def clean_inputs():
    return {'protocol':digest(ROOT/'预实验方案.md'), 'checkpoints':digest(ROOT/'inputs.json')}
