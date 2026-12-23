"""Small independent checks of paper estimates using image-level records; NumPy only.

This file intentionally does not import the implementations that produce the tables.
The rows labelled as seed means include both parent directions with equal weights.
"""
from pathlib import Path
import argparse
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / 'selection/src/common.py').is_file()
SEEDS = ('seed23', 'seed41', 'seed67')


def reference(where, tab):
    if PACKAGED:
        return ROOT / where / 'reference' / tab
    base = ROOT if where == 'selection' else ROOT / where
    if tab=='tables' or where=='selection':
        return base / tab
    return base / ('replayed' if where=='routing' else 'records') / tab


def data(where, split):
    with np.load(reference(where, 'compact') / (split + '.npz'), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def table(where, filename, *columns):
    path = reference(where, 'tables') / (filename + '.csv')
    with path.open(encoding='utf-8-sig', newline='') as src:
        rows = list(csv.DictReader(src))
    out = {tuple(r[k] for k in columns): r for r in rows}
    assert len(rows) == len(out)
    return out


def check(row, values):
    a = np.array(values, dtype=float).reshape(3, -1).mean(1)
    np.testing.assert_allclose(a, [float(row[k]) for k in SEEDS], atol=1.e-7, rtol=1.e-8)
    np.testing.assert_allclose(a.mean(), float(row['mean']), atol=1.e-7, rtol=1.e-8)


def selection(split):
    m = data('selection', split)
    c = data('selection', split+'_bn')
    u = data('selection', split+'_paired')
    np.testing.assert_array_equal(m['y'], u['y'])
    np.testing.assert_array_equal(m['y'], c['y'])
    np.testing.assert_array_equal(m['hit'], u['hit'][[1, 2, 4, 5, 7, 8]])
    np.testing.assert_array_equal(u['keys'], m['order'])
    s = table('selection', split+'_summary', 'level', 'metric')
    p = table('selection', split+'_paired', 'level', 'family', 'metric')
    for j, level in enumerate(('hard', 'mild')):
        get = lambda name: u['hit'][:, list(u['keys']).index(level+'_'+name)]
        choose_A, choose_B = get('SB'), get('SA')
        active = u['hit'][:, 0]
        policy = np.where(u['gate'][:, j], choose_A, choose_B)
        fixed = np.where(u['fix'][:, j, None], choose_A, choose_B)
        event = []
        additive = []
        for k, (skip, branch) in enumerate(('AA', 'AB', 'BA', 'BB')):
            eligible = active & get('S'+skip) & get('F'+branch)
            event.append(eligible & ~get('S'+skip+'F'+branch))
            additive.append(eligible & ~u['add'][:, j, k])
        for family, ids in [('BASE', [0, 3, 6]), ('L', [1, 2, 4, 5, 7, 8])]:
            delta = policy[ids].astype(int) - fixed[ids].astype(int)
            check(p[level, family, 'gate_fixed'], delta.mean(1)*100)
            for key, flags in [('actual', event), ('additive', additive)]:
                rates = np.array([100 * f.sum(1)/active.sum(1) for f in flags])
                excess = np.array([.5, -.5, -.5, .5]) @ rates
                check(p[level, family, 'excess_'+key], excess[ids])
                if key == 'actual' and family == 'L':
                    check(s[level, 'excess_candidate'], excess[ids])
            if family == 'L' and level == 'hard':
                check(s[level, 'gate_fixed'], delta.mean(1)*100)
    b = table('selection', split+'_calibration', 'metric')
    for strategy, take in [('gate', c['gate']), ('fixed', c['fix'][:, None])]:
        selected = np.where(take, c['hit'][:, 0], c['hit'][:, 1])
        check(b['pooled_'+strategy,], selected.mean(1)*100)
    check(b['pooled_oracle',], np.any(c['hit'][:, :2], axis=1).mean(1)*100)
    print('PASS frozen selection, conditional event denominators, additive control and pooled BN', split)


def branch(split):
    z = data('branch_bn', split)
    by = table('branch_bn', split+'_bn', 'comparison', 'condition')
    if PACKAGED:
        with np.load(ROOT / 'reference' / 'records' / (split+'.npz'), allow_pickle=False) as core:
            np.testing.assert_array_equal(z['y'], core['y'])
            np.testing.assert_array_equal(z['hit'][:, :, [0, 4]], core['correct'])
    for base, change, comparison in [(0, 4, 'J-minus-D'), (0, 2, 'D_BN-minus-D'),
                                      (2, 4, 'J-minus-D_BN'), (0, 1, 'D_post-minus-D')]:
        delta = z['hit'][:, :, change].astype(int) - z['hit'][:, :, base].astype(int)
        for name, old, new in [('off', 'H', 'Z'), ('on', 'L', 'S')]:
            aa = delta[:, :, list(z['masks']).index(old)]
            bb = delta[:, :, list(z['masks']).index(new)]
            check(by[comparison, name], (bb-aa).mean(2)*100)
    h = data('branch_bn',split+'_sensitivity')
    np.testing.assert_array_equal(h['y'], z['y'])
    t = table('branch_bn',split+'_sensitivity','role','comparison','condition')
    for j, role in enumerate(('old','other')):
        rate = h['count'][:,:,:,:,j].mean(-1)
        r = (rate[...,0]-rate[...,1]) * (100/9)
        for low, high, name in [(0,2,'J-minus-D'),(0,1,'D_BN-minus-D'),(1,2,'J-minus-D_BN')]:
            delta = r[:,:,high]-r[:,:,low]
            check(t[role,name,'off'],delta[:,:,1]-delta[:,:,0])
            check(t[role,name,'on'],delta[:,:,3]-delta[:,:,2])
    print('PASS paired BN accuracy and sensitivity contrasts', split)


def routing(split):
    z = data('routing', split)
    t = table('routing', 'routes', 'split', 'metric')
    c = table('routing', 'reconstruction_policy', 'split', 'scale', 'policy', 'metric')
    dec = table('routing', 'recovery_summary', 'split', 'arm', 'scale', 'policy', 'metric')
    a, b = z['actions'][:, :2].transpose(1, 0, 2)
    g = np.where(z['choice'], a, b)
    np.testing.assert_array_equal(g, z['hit'][:, 2])
    for j, k in enumerate('IFG'):
        x = z['hit'][:, j].astype(int)
        check(t[split, k], x.mean(1) * 100)
        if k != 'G':
            check(t[split, 'G_minus_'+k], (g-x).mean(1)*100)
        if split == 'test':
            train = data('routing', 'train')['hit'][:, j]
            check(t['gap', k], 100*(train.mean(1)-x.mean(1)))
        for r, label in enumerate(('quadrant', 'point')):
            e = z['recovery'][:, j, r].astype('float64').sum((1, 3))
            for col, key in [(1, 'r2_skip'), (2, 'r2_skip_branch')]:
                check(dec[split, k, label, 'balanced', key], 1-e[:, col]/e[:, 0])
    for r, label in enumerate(('quadrant','point')):
        v = z['recovery'][:, 2, r].astype('float64')
        for col, rule in [(1, 'skip'), (2, 'skip_branch'), (0, 'learned')]:
            err = v[:, :, col] / np.maximum(v[:, :, 0], 1.e-6)
            pick = (err[:, 0] <= err[:, 1]) if col else z['choice']
            hit = np.where(pick, a, b)
            check(c[split, label, rule, 'accuracy'], hit.mean(1)*100)
            # Sum over matching choices and correct forced predictions without simulation.
            n = len(z['y'])
            chance = (pick.sum(1)*a.sum(1)+(~pick).sum(1)*b.sum(1))/n**2
            diff = 100 * (hit.mean(1)-chance)
            check(c[split, label, rule, 'minus_shuffle'], diff)
            if rule == 'learned':
                check(t[split, 'G_minus_shuffle'], diff)
                check(t[split, 'G_minus_class_shuffle'], [float(c[split, label, rule, 'minus_class_shuffle'][k]) for k in SEEDS])
    print('PASS routing, conditional permutations, decoding and inference rules', split)


def check_repartition(a, tr, t, split):
    """Independent direct expansion of the quadratic loss for all 512 readout partitions."""
    rng = np.random.default_rng(2026122401)
    A, B = [], []
    for _ in range(512):
        m = rng.permutation(list(range(8,24)))[:8]
        n = rng.permutation([*range(8), *range(24,32)])[:8]
        ids = sorted([*m, *n])
        A.append(ids)
        B.append([i for i in range(32) if i not in ids])
    assert len({min(tuple(u),tuple(v)) for u,v in zip(A,B)}) == 512
    A, B = np.asarray(A), np.asarray(B)

    def sub(matrix, i, j):
        return matrix[i[:,:,None], j[:,None,:]]

    for j,arm in enumerate('GI'):
        for metric in ('resplit_cross_r2','resplit_ridge_r2'):
            values=np.zeros((3,3))
            for i,k in np.ndindex(3,3):
                ix=i,j,k
                mu=a['mean'][ix]
                cov=a['second'][ix]-np.outer(mu,mu)
                sd=np.sqrt(cov.diagonal().clip(1.e-12))
                if metric=='resplit_cross_r2':
                    corr=cov/sd[:,None]/sd[None,:]
                    values[i,k]=np.mean(sub(corr,A,B)**2)
                    continue
                center=tr['mean'][ix]
                gram=tr['second'][ix]-np.outer(center,center)
                sc=np.sqrt(gram.diagonal().clip(1.e-12))
                gram=gram/sc[:,None]/sc[None,:]
                mt=(cov+np.outer(mu-center,mu-center))/sc[:,None]/sc[None,:]
                reduction=np.zeros(512)
                for u,v in [(A,B),(B,A)]:
                    ch=np.linalg.cholesky(sub(gram,u,u)+.001*np.eye(16))
                    beta=np.linalg.solve(ch.transpose(0,2,1),np.linalg.solve(ch,sub(gram,u,v)))
                    reduction+=np.einsum('ijk,ijk->i',beta,2*sub(mt,u,v)-sub(mt,u,u)@beta)
                values[i,k]=reduction.mean()/np.trace(mt)
            for k,key in enumerate('CXW'):
                check(t[split,arm,key,metric],values[:,k])
            for l,r,name in [(1,0,'X-minus-C'),(2,0,'W-minus-C'),(1,2,'X-minus-W')]:
                check(t[split,arm,name,metric],values[:,l]-values[:,r])


def decorrelation(split):
    t=table('decorrelation','contrasts','split','arm','comparison','metric')
    a=data('decorrelation',split)
    tr=data('decorrelation','train')
    np.testing.assert_array_equal(a['group_A'],tr['group_A'])
    for j,arm in enumerate(['G','I']):
        acc=a['hit'][:,j].mean(axis=-1)*100
        fit=tr['hit'][:,j].mean(axis=-1)*100
        between=np.empty((3,3))
        within=np.empty((3,3))
        ridge=np.empty((3,3))
        for i,k in np.ndindex(3,3):
            ix=i,j,k
            v=a['mean'][ix]
            z=a['second'][ix]-np.outer(v,v)
            sd=np.sqrt(np.diag(z).clip(1.e-12))
            r=z/sd[:,None]/sd[None,:]
            left=a['group_A'][i]
            right=sorted(set(range(32))-set(left))
            between[i,k]=np.mean(r[np.ix_(left,right)]**2)
            within[i,k]=np.mean([r[u,v]**2 for group in (left,right) for u in group for v in group if u<v])
            mu=tr['mean'][ix]
            cov=tr['second'][ix]-np.outer(mu,mu)
            scale=np.sqrt(cov.diagonal().clip(1.e-12))
            gram=cov/scale[:,None]/scale[None,:]
            shift=a['mean'][ix]-mu
            moments=(z+np.outer(shift,shift))/scale[:,None]/scale[None,:]
            explained=0.
            for u,v in [(left,right),(right,left)]:
                beta=np.linalg.lstsq(gram[np.ix_(u,u)]+.001*np.eye(16),gram[np.ix_(u,v)],rcond=None)[0]
                explained+=2*np.sum(beta*moments[np.ix_(u,v)])-np.sum(beta*(moments[np.ix_(u,u)]@beta))
            ridge[i,k]=explained/np.trace(moments)
        for metric,y in [('accuracy',acc),('cross_r2',between),('within_r2',within),('ridge_r2',ridge),
                         ('overall_r2',(256*between+240*within)/496),('train_minus_split',fit-acc)]:
            if metric=='train_minus_split' and split!='test':
                continue
            for k,key in enumerate('CXW'):
                check(t[split,arm,key,metric],y[:,k])
            for left,right,name in [(1,0,'X-minus-C'),(2,0,'W-minus-C'),(1,2,'X-minus-W')]:
                check(t[split,arm,name,metric],y[:,left]-y[:,right])
    check_repartition(a,tr,t,split)
    print('PASS decorrelation: original and 512 alternate readouts, independent loss expansion and accuracy',split)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Keep assertions enabled.')
    p = argparse.ArgumentParser()
    p.add_argument('--only', choices=('all','selection','branch_bn','routing','decorrelation'), default='all')
    a = p.parse_args()
    for key, fun in [('selection',selection),('branch_bn',branch),('routing',routing),('decorrelation',decorrelation)]:
        if a.only in ('all',key):
            for split in ('validation','test'):
                fun(split)
