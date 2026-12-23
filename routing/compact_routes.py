"""Store public, image-free records for the end-to-end study. Keep the checkpoints local."""
import argparse, time, csv
from evaluate_routes import (HERE, SEEDS, ARMS, group_a, EXTRA, Path, np, read, save, get,
                            sha_file, put)
from recovery import fit,residuals,REP
from scipy.special import logsumexp
SPLITS=('train','validation','test')

def collect(raw,folder,runs):
    files={}
    for phase in ('eval_lock','evaluation'):
        check=get(raw/f'{phase}.json')
        for k,v in check['files'].items():assert sha_file(HERE/k)==v,k
        for r in check['models']:
            s,a,split=r['seed'],r['arm'],r['split']
            assert sha_file(raw/f'{s}_{a}_{split}.npz')==r['output']
            assert sha_file(runs/f'{s}_{a}/net.pt')==r['model_sha']
            files[s,a,split]=r
    assert len(files)==27
    packed={k:[] for k in SPLITS}
    about={};curves=[]
    for seed in SEEDS:
        for arm in ARMS:
            base=runs/f'{seed}_{arm}'
            with (base/'curve.csv').open(newline='') as f:curves.extend(csv.DictReader(f))
            about[base.name]=dict(configuration=get(base/'config.json'),hashes=get(base/'done.json'),
                                   evaluation={split:files[seed,arm,split] for split in SPLITS})
            maps=[]
            for split in SPLITS:
                rec=read(raw/f'{seed}_{arm}_{split}.npz')
                assert list(rec['order'])==['natural']+((EXTRA[:2] if split=='train' else EXTRA) if arm=='G' else [])
                z=rec['logits'];y=rec['y']
                loss=logsumexp(z.astype('float64'),axis=-1)-z[:,np.arange(len(y)),y]
                correct=z.argmax(2)==y[None]
                if split=='train':
                    maps=[fit(rec['features'][:,k],group_a(seed)) for k,_ in enumerate(REP)]
                obs=dict(y=y.astype('uint8'),hit=correct[0],rms=rec['rms'].mean(0,dtype=np.float64),
                         ce=float(loss[0].mean()))
                if arm=='G':
                    obs.update(choice=rec['gate'],actions=correct[1:],
                               fixed=files[seed,arm,'validation']['fixed']=='A',
                               act_ce=loss[1:3].astype('float32'))
                    assert np.array_equal(np.where(obs['choice'],correct[1],correct[2]),correct[0])
                # Hold out all validation and test images from coefficient fitting.
                if split!='train':
                    obs['recovery']=np.stack([residuals(rec['features'][:,k],m) for k,m in enumerate(maps)])
                packed[split].append(obs)
                del rec
            print('collected',seed,arm,flush=True)
    for split,rows in packed.items():
        assert all(np.array_equal(row['y'],rows[0]['y']) for row in rows)
        record={'y':rows[0]['y'],'seeds':np.array(SEEDS),'arms':np.array(list(ARMS))}
        for key in rows[-1]:
            if key=='y':continue
            values=np.stack([d[key] for d in rows if key in d])
            if len(values)==9:values=values.reshape((3,3)+values.shape[1:])
            else:assert len(values)==3
            record[key]=values
        save(folder/f'{split}.npz',**record)
    with (folder/'training.csv').open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(curves[0]))
        w.writeheader();w.writerows(curves)
    put(folder/'run_summary.json',about)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--in-dir',type=Path,default=HERE/'records')
    parser.add_argument('--runs',type=Path,default=HERE/'runs')
    parser.add_argument('--out',type=Path,default=HERE/'replayed'/'compact')
    a=parser.parse_args()
    collect(a.in_dir,a.out,a.runs)
