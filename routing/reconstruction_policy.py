"""Does choosing the more reconstructible group to omit improve classification in frozen G?"""
from pathlib import Path
import argparse
import numpy as np
from recovery import EPS, REP
from statistics_routes import SEEDS, ARMS, load, write

HERE = Path(__file__).resolve().parent
RULES = ('skip', 'skip_branch', 'deviation', 'learned')
BOUNDARIES = np.array([.35, .45, .55, .65])


def rules(err, learned):
    # err[0] describes the omitted B group when retaining A, and vice versa.
    omitted_a, omitted_b = err.astype('float64')
    ea, eb = omitted_a[0], omitted_b[0]
    bits = [omitted_a[k] / ea.clip(EPS) <= omitted_b[k] / eb.clip(EPS) for k in (1, 2)]
    bits.extend([ea <= eb, learned])
    proportion = np.divide(ea, ea + eb, out=np.full_like(ea, .5), where=ea + eb > 0.)
    bins = np.searchsorted(BOUNDARIES, proportion, side='right')
    return np.stack(bits, axis=1), bins


def design(d, index, spatial):
    y = d['y'].astype(np.int64)
    a, b = d['actions'][index, :2]
    learned = d['choice'][index]
    assert learned.dtype == bool and a.dtype == b.dtype == bool
    error = d['recovery'][index, ARMS.index('G'), spatial]
    choose, bins = rules(error, learned)
    chosen = np.where(choose, a[:, None], b[:, None])
    assert np.array_equal(chosen[:, -1], d['hit'][index, ARMS.index('G')])
    x = np.column_stack((a, b, choose, chosen)).astype('float64')
    return x, (y, 5 * y + bins), bool(d['fixed'][index])


def aggregate(x, group, fixed, w):
    """Estimates for each row of resampling weights. Preserve frequencies within each stratum."""
    n = len(x)
    assert x.shape == (n, 2 + len(RULES) * 2)
    wx = (w @ x) / n
    a, b = wx[:, :1], wx[:, 1:2]
    p, hit = np.split(wx[:, 2:], 2, axis=1)
    shuffle = b + p * (a - b)
    out = dict(accuracy=hit, select_A=p, global_shuffle=shuffle, minus_shuffle=hit - shuffle,
               minus_learned=hit-hit[:, -1:], minus_fixed=hit-(a if fixed else b))
    for key, g in zip(('class', 'class_energy'), group):
        total = np.zeros_like(shuffle)
        for k in np.unique(g):
            take = np.flatnonzero(g == k)
            ww = w[:, take]
            count = ww.sum(1, keepdims=True)
            m = ww @ x[take, :2+len(RULES)]
            # Empty resampled cells make a zero contribution.
            q = m[:, 2:] / count.clip(1.)
            total += m[:, 1:2] + q * (m[:, :1] - m[:, 1:2])
        out[key + '_shuffle'] = total / n
        out['minus_' + key + '_shuffle'] = hit - total / n
    return out


def count_rows(split, label, s, x):
    a, b = x[:, :2].astype(bool).T
    joint = a & b
    a_only, b_only = a & ~b, b & ~a
    n_xor = int((a ^ b).sum())
    rows = []
    for idx, rule in enumerate(RULES):
        decision = x[:, 2+idx].astype(bool)
        correct = x[:, 2+len(RULES)+idx].astype(bool)
        selected_a = int((a_only & decision).sum())
        selected_b = int((b_only & ~decision).sum())
        total = selected_a + selected_b
        assert correct.sum() == total + joint.sum()
        rows.append(dict(split=split,scale=label,seed=s,policy=rule,n=len(x),disagree=n_xor,
                         only_a=int(a_only.sum()),only_b=int(b_only.sum()),both=int(joint.sum()),
                         neither=int((~a & ~b).sum()),keep_a_when_only_a=selected_a,
                         keep_b_when_only_b=selected_b,selected_correct_if_disagree=(100*total/n_xor if n_xor else '')))
    return rows


def compute_split(d, split, draws=2000):
    y = d['y'].astype(np.int64)
    assert tuple(d['seeds']) == SEEDS and ''.join(d['arms']) == ARMS
    n = len(y)
    assert np.array_equal(np.bincount(y), np.full(10, n//10))
    groups = [np.flatnonzero(y == k) for k in range(10)]
    points = []
    counts = []
    for j, name in enumerate(REP):
        models = [design(d, i, j) for i in range(len(SEEDS))]
        base = [aggregate(*model, np.ones((1, n), np.float64)) for model in models]
        for s, model in zip(SEEDS, models):
            counts.extend(count_rows(split, name, s, model[0]))
        rng = np.random.default_rng(2026122403)
        intervals = {key: [] for key in base[0]}
        for start in range(0, draws, 80):
            size = min(80, draws-start)
            w = np.empty((size,n), 'float64')
            for ids in groups:
                w[:,ids] = rng.multinomial(len(ids), np.full(len(ids), 1./len(ids)), size=size)
            batch = [aggregate(*model, w) for model in models]
            for key in intervals:
                intervals[key].append(np.mean([r[key] for r in batch], axis=0))
        for key in base[0]:
            table = np.concatenate([row[key] for row in base],axis=0)*100
            ci = np.percentile(np.concatenate(intervals[key],axis=0)*100,[2.5,97.5],axis=0)
            for ix, rule in enumerate(RULES):
                a = table[:,ix]
                points.append(dict(split=split,scale=name,policy=rule,metric=key,mean=a.mean(),
                                   seed23=a[0],seed41=a[1],seed67=a[2],lo=ci[0,ix],hi=ci[1,ix]))
    return points, counts


def selfcheck():
    # Smaller error in predicting B implies retaining A. Raw scale alone points the other way.
    e = np.array([[[10, 1], [2, .4], [1, .3]], [[1, 10], [.4, 2], [.3, 1]]], dtype=float)
    choices, bins = rules(e, np.array([True, False]))
    assert np.array_equal(choices[:,0], [True,False])
    assert np.array_equal(choices[:,2], [False,True]) and np.array_equal(bins,[4,0])
    # In a toy population the gate always chooses the only correct group.
    y = np.repeat(np.arange(10),4)
    a = np.tile([True,True,False,False],10)
    b = ~a
    kept = np.column_stack((a,~a,np.ones_like(a),a))
    ok = np.where(kept,a[:,None],b[:,None])
    x = np.column_stack((a,b,kept,ok)).astype('float64')
    group = (y,y*5+a)
    w = np.ones((2,len(y)),np.float64)
    w[1,::4] = 0
    w[1,2::4] = 2
    z = aggregate(x,group,False,w)
    np.testing.assert_allclose(z['minus_shuffle'][0], [.5,-.5,0,.5])
    np.testing.assert_allclose(z['minus_shuffle'][1], [.375,-.375,0,.375])
    np.testing.assert_allclose(z['minus_class_energy_shuffle'],0)
    assert count_rows('check','point',23,x)[0]['selected_correct_if_disagree']==100.
    print('PASS omission direction, standardized error, exact conditional permutation and disagreement counts')


def compute(folder, out):
    main, counts = [], []
    for split in ('validation','test'):
        a,b = compute_split(load(folder/f'{split}.npz'),split)
        main.extend(a)
        counts.extend(b)
        for r in a:
            if r['scale']=='quadrant' and r['policy']=='skip' and r['metric'] in ('accuracy','minus_shuffle','minus_learned'):
                print(split,r['metric'],round(r['mean'],5),flush=True)
    write(out/'reconstruction_policy.csv',main)
    write(out/'reconstruction_counts.csv',counts)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--compact',type=Path,default=HERE/'replayed'/'compact')
    ap.add_argument('--out',type=Path,default=HERE/'tables')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:
        selfcheck()
    else:
        compute(args.compact,args.out)
