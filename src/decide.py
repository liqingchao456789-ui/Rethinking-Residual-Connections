"""Precommitted resource rule. Only seed-23 validation rows enter this calculation.
The threshold governs spending and is not a statistical significance threshold."""
from pathlib import Path
import csv,json,sys
MASKS='HZLS'
# (effect after, reference before), interaction = (S-L) - (Z-H)
EFFECT={'remove_off':{'Z':1,'H':-1},'remove_on':{'S':1,'L':-1},
    'add_kept':{'L':1,'H':-1},'add_removed':{'S':1,'Z':-1},
    'interaction':{'S':1,'Z':-1,'L':-1,'H':1}}
def contrast(y,c):return sum(a*y[k] for k,a in EFFECT[c].items())
def decide(d):
    assert d.name=='validation' and d.parent.name=='23'
    with (d/'measures.csv').open(encoding='utf-8-sig') as f:probe=list(csv.DictReader(f))
    frows={(r['tag'],r['kind']):r for r in probe if r['site']=='F' and r['group']=='old'}
    assert len(frows)==32
    assert set(r['seed'] for r in probe)=={'23'} and all(r['split']=='validation' for r in probe)
    floor=min(float(r['normal']) for r in frows.values())
    effects={}
    for metric in ['excess','cross']:
        for g in 'AB':
            def response(t):
                a=float(frows[t,'cross']['drop']);b=float(frows[t,'same']['drop'])
                return a-b if metric=='excess' else a
            vals={k:response('J'+g+k)-response('D'+g+k) for k in MASKS}
            effects[metric+g]={c:contrast(vals,c) for c in EFFECT}
    outcome={}
    for c in EFFECT:
        a,b=(effects['excess'+g][c] for g in 'AB')
        avg=(a+b)/2
        raw=sum(effects['cross'+g][c] for g in 'AB')/2
        ok=bool(floor>=75 and a*b>0 and abs(avg)>=1.-1e-10 and raw*avg>0)
        outcome[c]=dict(A=a,B=b,mean=avg,cross_mean=raw,qualifies=ok)
    return dict(seed=23,split='validation',min_accuracy=floor,expand=any(t['qualifies'] for t in outcome.values()),effects=outcome)
if __name__=='__main__':print(json.dumps(decide(Path(__file__).resolve().parents[1]/'results/23/validation'),indent=2))
