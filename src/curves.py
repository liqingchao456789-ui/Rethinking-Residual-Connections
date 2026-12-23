"""Export learning trajectories, including the instantaneous and one-epoch checkpoints."""
from analyze import *
def report(seeds):
    full=[];allmeans=[];by=[]
    for seed in seeds:
        for g in G:
            for m in M:
                for k in K:
                    tag=m+g+k
                    raw=read(RES/str(seed)/'curves'/(tag+'.csv'))
                    assert len(raw)==11
                    r0=float(raw[0]['acc'])
                    for row in raw:
                        full.append(dict(seed=seed,origin=g,policy=m,mask=k,epoch=int(row['epoch']),
                                  accuracy=float(row['acc']),ce=float(row['ce']),rms=float(row['rms']),
                                  branch_rms=float(row['branch_rms']),skip_rms=float(row['skip_rms']),
                                  train_acc_aug=row['train_acc'],train_ce_aug=row['train_ce'],
                                  amp_gain=float(row['acc'])-r0,source=tag))
                    by.append(dict(seed=seed,origin=g,policy=m,mask=k,before=r0,first=float(raw[1]['acc']),
                          final=float(raw[-1]['acc']),first_change=float(raw[1]['acc'])-r0,
                          final_change=float(raw[-1]['acc'])-r0,seconds=sum(float(r['seconds']) for r in raw)))
    for m in M:
        for k in K:
            for ep in range(11):
                rows=[r for r in full if r['policy']==m and r['mask']==k and r['epoch']==ep]
                assert len(rows)==2*len(seeds)
                a=np.array([r['accuracy'] for r in rows])
                metrics={n:float(np.mean([r[n]for r in rows])) for n in ['ce','rms','branch_rms','skip_rms','amp_gain']}
                allmeans.append(dict(policy=m,mask=k,epoch=ep,accuracy=a.mean(),
                                     seed_low=a.reshape(-1,2).mean(-1).min(),seed_high=a.reshape(-1,2).mean(-1).max(),**metrics))
    write(T/'curves'/'all.csv',full)
    write(T/'curves'/'means.csv',allmeans)
    write(T/'curves'/'checkpoints.csv',by)
    write(T/'curves'/'验证轨迹均值.csv',[dict(更新方式=r['policy'],条件=NAMES[r['mask']],继续训练轮次=r['epoch'],验证准确率=r['accuracy'],
                验证交叉熵=r['ce'],相对起点回升百分点=r['amp_gain'],块输出均方根=r['rms'],分支均方根=r['branch_rms'],
                跳连均方根=r['skip_rms'])for r in allmeans])
    print('Trained arms',len(by),'rows',len(full),'summed epoch seconds',round(sum(x['seconds']for x in by),2))
    for m in M:
        for k in K:
            a=[round(r['accuracy'],3)for r in allmeans if r['mask']==k and r['policy']==m and r['epoch'] in [0,1,10]]
            print(m,k,a)
if __name__=='__main__':report(list(map(int,sys.argv[1:])))
