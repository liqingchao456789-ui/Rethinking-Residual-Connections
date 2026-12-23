"""Export aggregate-only data for the local report. No raw or private training images are embedded."""
from pathlib import Path
import csv, json
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tables'
LABEL={'remove_off':'单独移除','remove_on':'新增后移除','add_kept':'单独新增','add_removed':'移除后新增','interaction':'交互效应','switch':'切换总变化','remove_mean':'移除主效应','add_mean':'新增主效应'}
GM={'H':'保持','Z':'移除','L':'新增','S':'切换'}
def read(p):
    with p.open(encoding='utf-8-sig') as inp:return list(csv.DictReader(inp))
def obj(p):return json.loads(p.read_text())
class Table:
    def __init__(self,split):
        self.folder=T/split
        self.src=obj(self.folder/'summary.json')
        self.seeds=self.src['seeds']
        self.given={(r['seed'],r['origin'],r['policy'],r['mask']):r for r in self.src['measurements']}
        self.compared={(r['seed'],r['origin'],r['policy'],r['effect']):r for r in self.src['effects']}
        self.ci={(r['policy'],r['term'],r['metric']):[r[n]for n in ['mean','lo','hi']]for r in self.src['intervals']}
    def value(self,m,k,metric='acc',s='all',g='*'):
        data=self.given if k in GM else self.compared
        return data[str(s),g,m,k][metric]
    def bounds(self,m,k,metric='acc'):return self.ci[m,k,metric]

def quick_tables(v,t):
    import csv
    effects=[('remove_off','Z − H'),('remove_on','S − L'),('add_kept','L − H'),('add_removed','S − Z'),
             ('interaction','S − Z − L + H'),('switch','S − H')]
    endpoints=[];contrasts=[]
    def output(name,columns,rows):
        with (T/name).open('w',encoding='utf-8-sig',newline='') as handle:
            f=csv.writer(handle)
            f.writerow(columns)
            for row in rows:
                assert len(row)==len(columns)
                f.writerow([round(a,7) if isinstance(a,float) else a for a in row])
    for label,u in [('测试集',t),('验证集',v)]:
        for k,state in zip('HZLS',['原组','无','两组','另一组']):
            endpoints.append([label,k,GM[k],state,*[u.value(m,k)for m in ['D','J','J-D']],*u.bounds('J-D',k)[1:],
                *[u.value(m,k,x)for x in ['old_excess','other_excess'] for m in ['D','J','J-D']],
                *[u.value(m,k,'ce')for m in ['D','J']]])
        for k,f in effects:
            contrasts.append([label,LABEL[k],f,*u.bounds('J-D',k,'old_excess'),u.value('J-D',k,'other_excess'),
                u.value('J-D',k,'specific_excess'),u.value('J-D',k,'acc'),
                *[(u.value('J-D',k,'old_excess',s) if str(s) in set(map(str,u.seeds)) or (s=='replication' and len(u.seeds)>1) else '') for s in [23,41,67,'replication']],
                *[u.value('J-D',k,'old_excess','all',g)for g in 'AB']])
    output('核心结果.csv',['数据','代号','设置','跳连直通范围','D正常准确率（%）','J正常准确率（%）','准确率J减D（百分点）','差值95%下界','差值95%上界',
        '原组R_D','原组R_J','原组Q','另一组R_D','另一组R_J','另一组Q','D正常交叉熵','J正常交叉熵'],endpoints)
    output('核心对比.csv',['数据','对比','计算方式','原组Q差值（百分点）','95%下界','95%上界','另一组Q差值','原组减另一组','正常准确率增益的差值',
        '原组Q差值_种子23','原组Q差值_种子41','原组Q差值_种子67','原组Q差值_仅复验','原组Q差值_A原直通','原组Q差值_B原直通'],contrasts)

if __name__ == '__main__':
    quick_tables(Table('validation'), Table('test'))
