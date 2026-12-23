"""Make a self-contained Chinese report from the follow-up CSVs and rendered charts."""
import argparse
import base64
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
import os

HOME = Path(__file__).resolve().parent
PACKAGED = (HOME/'selection/src/common.py').is_file()
SEEDS = ('seed23','seed41','seed67')
REF = 'https://github.com/liqingchao456789-ui/Rethinking-Residual-Connections/tree/v1.1.0'

def rows(path, columns):
    with path.open(encoding='utf-8-sig',newline='') as f:
        table=list(csv.DictReader(f))
    index={tuple(r[k] for k in columns.split()):r for r in table}
    assert len(index)==len(table)
    return index

def fmt(x, places=2, signed=False):
    n = Decimal(str(round(float(x),9))).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    if n==0: n=abs(n)
    return (('+' if signed and n>0 else '')+f'{n:.{places}f}').replace('-','−')

def concordance(d):
    pos=sum(float(d[t])>0 for t in SEEDS)
    neg=sum(float(d[t])<0 for t in SEEDS)
    if pos==3:return '三个种子均为正'
    if neg==3:return '三个种子均为负'
    if not pos and not neg:return '三个种子均为零'
    return f'{pos} 个正值、{neg} 个负值'+(f'、{3-pos-neg} 个零值' if pos+neg<3 else '')

def summary(title, d, units='个百分点', decimals=2, signed=True):
    val=fmt(d['mean'],decimals,signed)
    seedvals=' '.join(f'data-{k}="{fmt(d[k],decimals,signed)}"' for k in SEEDS)
    return f'<div class="metric"><h3>{escape(title)}</h3><p><strong data-mean="{val}" {seedvals}>{val}</strong> <small>{units}</small></p></div>'

def detail(data, title, fields, units='百分点', decimals=2):
    body=[]
    for name,key in fields:
        row=data[key]
        cells=''.join('<td>'+fmt(row[t],decimals)+'</td>' for t in ['mean',*SEEDS])
        interval='—'
        if row.get('lo','')!='' and row.get('hi','')!='':
            interval='['+fmt(row['lo'],decimals)+', '+fmt(row['hi'],decimals)+']'
        body.append(f'<tr><th scope="row">{escape(name)}</th>{cells}<td>{interval}</td></tr>')
    return f"""<details><summary>{escape(title)} · {escape(units)}</summary>
<div class="wide"><table><thead><tr><th scope="col">指标</th><th scope="col">平均</th>
<th scope="col">种子 23</th><th scope="col">种子 41</th><th scope="col">种子 67</th><th scope="col">均值的 95% 区间</th></tr></thead><tbody>{''.join(body)}</tbody></table></div></details>"""

def accuracy(data):
    heads=['跳连方式','训练集','验证集','测试集','训练减测试']
    body=[]
    for k, label in zip('IFG',['恒等跳连','固定半通道','按输入选组']):
        t=[]
        for split in ('train','validation','test','gap'):
            row=data[split,k]
            unit='%' if split!='gap' else ''
            attrs=' '.join('data-'+j+'="'+fmt(row[j])+unit+'"' for j in ('mean',*SEEDS))
            t.append(f'<td {attrs}>{fmt(row["mean"])}{unit}</td>')
        body.append(f'<tr><th scope="row">{label}</th>{"".join(t)}</tr>')
    return ('<div class="wide"><table><thead><tr>'+''.join(f'<th scope="col">{h}</th>' for h in heads)
            +'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')

def overlap_table(dc):
    columns=[('跨组 r²','cross_r2'),('组内 r²','within_r2'),('全部 r²','overall_r2'),
             ('原分组 R²','ridge_r2'),('重分组 R²','resplit_ridge_r2'),('测试准确率','accuracy')]
    heads=['门控续训']+[label for label,_ in columns]
    body=[]
    for arm, label in [('C','普通'),('X','跨组约束'),('W','组内约束')]:
        cells=[]
        for _,metric in columns:
            row=dc['test','G',arm,metric]
            percent=metric=='accuracy'
            vals={key:fmt(row[key],2 if percent else 3)+('%' if percent else '') for key in ('mean',*SEEDS)}
            attrs=' '.join(f'data-{key}="{v}"' for key,v in vals.items())
            cells.append(f'<td {attrs}>{vals["mean"]}</td>')
        body.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return ('<div class="wide"><table><thead><tr>'+''.join(f'<th scope="col">{h}</th>' for h in heads)
            +'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>')

def picture(figdir,name,caption):
    raw=(figdir/(name+'.png')).read_bytes()
    w,h=(int.from_bytes(raw[j:j+4],'big') for j in (16,20))
    data=base64.b64encode(raw).decode('ascii')
    return f'<figure><img width="{w}" height="{h}" src="data:image/png;base64,{data}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'

def first(number,title,identifier):
    return f'<section id="{identifier}"><div class="eyebrow">实验 {number:02d}</div><h2>{escape(title)}</h2>'

def note(text):
    return '<p class="note">'+escape(text)+'</p>'

def links(out,files):
    urls=[]
    for name,f in files:
        assert f.is_file(),f
        href=os.path.relpath(f,out.parent)
        urls.append(f'<a href="{escape(href)}">{escape(name)} ↗</a>')
    return '<div class="files">'+''.join(urls)+'</div></section>'

def counterfactual(rt):
    """A post hoc bound on choosing between two fixed predictions, never a training target."""
    log=rows(rt/'reconstruction_counts.csv','split scale seed policy')
    score=rows(rt/'accuracy.csv','split seed arm')
    cases=[]
    for key in SEEDS:
        seed=key[4:]
        ev=log['test','quadrant',seed,'learned']
        n=int(ev['n'])
        both=int(ev['both']);opp=int(ev['disagree'])
        actual=int(ev['keep_a_when_only_a'])+int(ev['keep_b_when_only_b'])
        assert both+opp+int(ev['neither'])==n and 0<=actual<=opp
        assert opp==int(ev['only_a'])+int(ev['only_b'])
        def correct(arm):
            return round(float(score['test',seed,arm]['acc'])*n/100)
        assert both+actual==correct('G')
        cases.append(dict(seed=seed,n=n,both=both,opp=opp,actual=actual,
                          standard=correct('I'),fixed=correct('F')))
    out=[]
    for case in cases:
        required=case['standard']-case['both']
        out.append('<tr>'+''.join('<td>'+str(k)+'</td>' for k in (case['seed'],case['both'],case['opp'],
            case['actual'],required,required-case['actual']))+'</tr>')
    return """<aside class="sim" aria-labelledby="simTitle">
<div class="eyebrow">固定权重下的事后推算</div>
<h3 id="simTitle">只改变通道选择，还能多判对几张？</h3>
<p>把同一门控模型对每张图的两种预测固定下来。两种选择都判对或都判错时，改变选择不会影响准确率。下方只调整其余图像中选对的张数，估算相应的总体准确率。真实标签仅用于事后核算。</p>
<div class="wide"><table><thead><tr><th>种子</th><th>两种都正确</th><th>仅一种正确</th><th>其中实际选对</th><th>追平恒等所需</th><th>还差</th></tr></thead><tbody>"""+''.join(out)+"""</tbody></table></div>
<div class="simrow"><label for="simSeed">查看种子　<select id="simSeed">"""+''.join('<option value="'+str(i)+'">'+s['seed']+'</option>' for i,s in enumerate(cases))+"""</select></label>
<button type="button" id="simActual">实际选对</button><button type="button" id="simEqual">追平恒等</button><button type="button" id="simBest">事后上界</button></div>
<div class="simout" aria-live="polite"><label for="hits">在仅一种选择正确的图像中选对 <strong id="simHits"></strong></label><output for="hits simSeed" id="simAcc"></output></div>
<input type="range" min="0" max="1" step="1" value="0" id="hits" aria-describedby="simLine">
<p id="simLine"></p>
<p class="simwhy">改变滑块只是在固定预测上重新计数。事后上界要求知道哪一组可以判对，不能当作实际分类器的测试成绩。此处的种子独立于页首统计切换。</p>
</aside>
<script>
(function(cases){
const el=id=>document.getElementById(id),sel=el('simSeed'),slider=el('hits');
const get=()=>cases[Number(sel.value)],pc=(n,m)=>(100*n/m).toFixed(2)+'%';
function paint(){
    const d=get(),m=Number(slider.value),hit=d.both+m,dx=hit-d.standard;
    el('simHits').textContent=m+' / '+d.opp+' 张'+(d.opp?'（'+pc(m,d.opp)+'）':'');
    el('simAcc').textContent='总准确率 '+pc(hit,d.n);
    const text=dx===0?'与恒等跳连持平':(dx>0?'比恒等跳连多判对 ':'比恒等跳连少判对 ')+Math.abs(dx)+' 张';
    el('simLine').textContent=d.both+' + '+m+' = '+hit+' 张，'+text+'。该种子的恒等跳连为 '+pc(d.standard,d.n)+'，固定半通道为 '+pc(d.fixed,d.n)+'。';
    slider.setAttribute('aria-valuetext',m+' 张，测试准确率 '+pc(hit,d.n));
}
function update(){
    const d=get(),need=d.standard-d.both;
    slider.max=d.opp;slider.value=d.actual;
    el('simEqual').disabled=need<0||need>d.opp;paint();
}
sel.addEventListener('change',update);
slider.addEventListener('input',paint);
el('simActual').addEventListener('click',update);
el('simEqual').addEventListener('click',()=>{slider.value=get().standard-get().both;paint()});
el('simBest').addEventListener('click',()=>{slider.value=get().opp;paint()});
update();
})("""+json.dumps(cases,separators=(',',':'))+""");
</script>"""

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reference',action='store_true')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--figures',type=Path)
    args=ap.parse_args()
    out=args.out or (HOME/'replayed'/'followups.html' if PACKAGED else HOME/'实验报告.html')
    out.parent.mkdir(exist_ok=True,parents=True)
    figdir=args.figures or (HOME/'replayed/supplement_figures' if PACKAGED else HOME/'figures')
    if args.reference and not PACKAGED:
        raise SystemExit('--reference is intended for a release checkout.')
    selection=HOME/'selection' if PACKAGED else HOME
    sd=selection/('reference/tables' if args.reference else 'work/tables' if PACKAGED else 'tables')
    bd=HOME/'branch_bn'/('reference/tables' if args.reference else 'tables')
    rt=HOME/'routing'/('reference/tables' if args.reference else 'tables')
    dd=HOME/'decorrelation'/('reference/tables' if args.reference else 'tables')
    dc=rows(dd/'contrasts.csv','split arm comparison metric')
    m=rows(sd/'test_summary.csv','level metric')
    p=rows(sd/'test_paired.csv','level family metric')
    c=rows(sd/'test_calibration.csv','metric')
    b=rows(bd/'test_bn.csv','comparison condition')
    bs=rows(bd/'test_sensitivity.csv','role comparison condition')
    r=rows(rt/'routes.csv','split metric')
    h=rows(rt/'recovery_summary.csv','split arm scale policy metric')
    q=rows(rt/'reconstruction_policy.csv','split scale policy metric')
    pic=lambda name,cap:picture(figdir,name,cap)
    head=HEADER.replace('@@github@@',REF)
    story=[head]
    story.append(first(1,'分支参与训练，能弥补多少分类损失？','bn'))
    story.append('<p>从已适应一半通道直通的父模型出发，移除原组跳连，比较三种训练范围。只正常训练下游记作 D。保持分支参数冻结，训练时允许分支按小批次归一化并更新统计量，记作 D<sub>BN</sub>。分支与下游共同训练记作 J。三种策略均将同一块输入送入跳连和残差分支。</p>')
    story.append('<div class="metrics">'+summary('另一组关闭时的总增益差',b['J-minus-D','off'])+
                 summary('其中，改变分支 BN 模式',b['D_BN-minus-D','off'])+
                 summary('再允许训练分支参数',b['J-minus-D_BN','off'])+'</div>')
    story.append(pic('06_branch_bn','移除原组前后，同一对训练策略的准确率差改变多少。另一路直通与关闭各有独立的参照。'))
    story.append(note('仅改变分支归一化模式已足以改变下游训练时看到的激活分布。后两项是同一增益差的算术分解，不能逐项解释为独立的因果贡献。'))
    story.append(detail(b,'分支训练与推理统计量交换',[(x+' · '+z,(y,t)) for x,y in [('总增益差','J-minus-D'),('更新 BN','D_BN-minus-D'),('更新分支参数','J-minus-D_BN'),('仅在推理时更换 BN','D_post-minus-D')] for z,t in [('另组关闭','off'),('另组直通','on')]],decimals=3))
    story.append('<p>分类准确率衡量结果。为定位对特定通道的依赖，再保持跳连不变，仅把分支入口的 16 个通道替换为另一幅图的激活。每张接收图使用 9 张同类和 9 张异类图。两种替换后的准确率之差记为 R。若 R 增大，说明分类对供体类别更敏感。该量无法单独确定分支传递了哪些特征。</p>')
    story.append('<div class="metrics">'+summary('另一组关闭时，原组 R 的增益差',bs['old','J-minus-D','off'])+
                 summary('改变分支 BN 模式',bs['old','D_BN-minus-D','off'])+
                 summary('再允许训练分支参数',bs['old','J-minus-D_BN','off'])+'</div>')
    story.append(detail(bs,'原组分支输入的干扰敏感度 R',[(x+' · '+z,('old',y,t)) for x,y in [('总增益差','J-minus-D'),('更新 BN','D_BN-minus-D'),('更新分支参数','J-minus-D_BN')] for z,t in [('另组关闭','off'),('另组直通','on')]],decimals=3))
    story.append(detail(bs,'允许训练分支参数后的敏感度变化差（J 与 D_BN）',[(x+' · '+z,(y,'J-minus-D_BN',t)) for x,y in [('原组','old'),('另一组','other'),('原组减另一组','specific')] for z,t in [('另组关闭','off'),('另组直通','on')]],decimals=3))
    story.append(links(out,[('实验方案',HOME/'branch_bn/PROTOCOL.md'),('敏感度方案',HOME/'branch_bn/SENSITIVITY.md'),('准确率分解',bd/'test_bn.csv'),('敏感度分解',bd/'test_sensitivity.csv'),('两种父模型方向',bd/'test_by_parent.csv')]))
    story.append(first(2,'只有一半通道直通时，能否根据输入选得更好？','frozen'))
    story.append('<p>固定每个模型，只切换第 20 块的直通通道。预测器从当前输入提取 192 个统计量。它在训练集上学习，在验证集上与固定组分别确定决策规则。分类时看不到类别、后续层输出或另一幅图像。</p>')
    story.append('<div class="metrics">'+summary('冻结标准模型，按输入减固定',p['hard','BASE','gate_fixed'])+
                 summary('全开微调模型，按输入减固定',m['hard','gate_fixed'])+
                 summary('共享 BN 校准后，按输入减固定',c['gate_fixed',])+'</div>')
    story.append(pic('01_frozen','三种冻结条件下的二选一准确率与全开参照。事后上界利用真实标签，只用于衡量可选择的空间。'))
    story.append(pic('04_mild','将未选组衰减到原幅度的 75%。分别考察专门拟合的预测器以及从置零条件迁移的预测器。'))
    story.append(detail(m,'全开微调模型的强制半通道结果',[(x,('hard',z)) for x,z in [('全部直通','full'),('固定选组','fixed'),('按输入选组','gate'),('同频交换','shuffle'),('事后上界','oracle')]],'%'))
    story.append(detail(c,'校准后的选择上限',[(x,(z,)) for x,z in [('全开校准','full'),('共享校准 · 固定','pooled_fixed'),('共享校准 · 重拟合','pooled_gate'),('共享校准 · 直接迁移','pooled_transfer'),('共享校准 · 事后上界','pooled_oracle')]],'%'))
    story.append(links(out,[('强制半通道',sd/'test_summary.csv'),('校准对照',sd/'test_calibration.csv'),('不同模型与衰减',sd/'test_paired.csv')]))
    story.append(first(3,'更好的选择是否优先舍弃可替代的通道？','interact'))
    story.append('<p>从全开时判对的图像中，找出单独屏蔽跳连或分支入口时仍然正确、联合屏蔽后才判错的样本。比较两处屏蔽同组与异组时的事件率。再把单独干预造成的两次类别得分变化相加，建立只依靠分类边界也可能出错的参照。</p>')
    story.append('<div class="metrics">'+summary('同组事件率减异组事件率',m['hard','excess_candidate'])+
                 summary('加性得分参照下的同组超额',p['hard','L','excess_additive'])+
                 summary('真实选择相对置换的超额变化',m['hard','net_enrichment'])+'</div>')
    story.append(pic('02_interactions','比较标准模型与全开微调模型的置零、轻度衰减结果。两个分图的横轴刻度不同。'))
    story.append(pic('03_targeting','实际舍弃组相对等频置换的同组超额变化。正值表示实际被舍弃的方向更常出现候选替代事件。'))
    story.append(note('均值比较中，全开微调模型的同组超额变化为 '+fmt(m['hard','net_enrichment']['mean'],2,True)+' 个百分点，'+concordance(m['hard','net_enrichment'])+'。候选替代事件同时受到判别边界、激活尺度和非线性的影响。'))
    story.append(detail(p,'联合干预与加性参照',[(x+' · '+w,(level,'L',k)) for x,level in [('置零','hard'),('衰减','mild')] for w,k in [('实际超额','excess_actual'),('加性参照','excess_additive'),('两者之差','beyond_additive'),('实际选组相对置换','net_enrichment')]]))
    story.append(links(out,[('初始设计',selection/('PROTOCOL.md' if PACKAGED else '预实验方案.md')),('对照设计',selection/('BASELINE.md' if PACKAGED else '原始模型与加性对照.md')),('联合干预明细',sd/'test_pairs.csv')]))
    story.append(first(4,'让网络从头适应输入门控，测试表现是否改善？','route'))
    story.append(pic('05_gate','同一输入完整送入残差分支，跳连按门值保留 A 或 B。固定半通道与输入门控均逐图匹配原跳连的二范数。'))
    story.append('<p>每个种子共用主干初值、样本次序和增强，三个条件均训练 100 轮。测试与训练准确率都在末轮、关闭数据增强的评估模式下测量。训练减测试的单位是百分点。训练拟合下降也能缩小这个差距。</p>')
    story.append(accuracy(r))
    story.append('<div class="metrics">'+summary('门控减恒等跳连',r['test','G_minus_I'])+
                 summary('门控减固定半通道',r['test','G_minus_F'])+
                 summary('原门值减全局置换',r['test','G_minus_shuffle'])+'</div>')
    story.append(note('三个种子上，门控相对恒等跳连的测试差值为 '+fmt(r['test','G_minus_I']['mean'],2,True)+' 个百分点（'+concordance(r['test','G_minus_I'])+'），相对固定半通道的差值为 '+fmt(r['test','G_minus_F']['mean'],2,True)+' 个百分点（'+concordance(r['test','G_minus_F'])+'）。'))
    story.append(pic('07_curves','每轮在验证集评估，按三个种子取均值。放大后期曲线仅用于查看收敛过程，统一取末轮。'))
    story.append(pic('08_routing','前两行比较独立训练的模型。下面三行都在同一个已训练的门控网络内改变选组方式。'))
    story.append(pic('09_class','每行是一个种子，颜色表示各类别选 A 的比例。三个种子中 A、B 的通道编号分别随机确定。'))
    story.append(detail(r,'测试集门控相对各项对照的差值',[(s,('test',k)) for s,k in [('恒等跳连','G_minus_I'),('固定半通道','G_minus_F'),('验证选定的固定门值','G_minus_forced'),('全局置换','G_minus_shuffle'),('同类置换','G_minus_class_shuffle'),('分支遮蔽未直通组的损失','cost_skipped'),('分支遮蔽已直通组的损失','cost_retained')]]))
    story.append(counterfactual(rt))
    story.append(links(out,[('配对方案',HOME/'routing/PROTOCOL.md'),('每个模型',rt/'accuracy.csv'),('配对差值',rt/'routes.csv'),('分类别选择',rt/'by_class.csv')]))
    story.append(first(5,'可重建的特征就能安全省略吗？','recon'))
    story.append('<p>用训练图拟合两组线性预测，分别以保留组、保留组与残差分支输出重建另一组。用测试均方误差与预测训练均值时的误差比较，得到样本外决定系数 R²。主指标使用四象限均值，另以四个固定像素位置复查。</p>')
    story.append(pic('10_recovery','先按两种保留方向等权汇总重建误差，再计算每个种子的决定系数。分支读取完整输入，因此加入分支输出后的增量可能来自直接传递。'))
    story.append(detail(h,'两种方向等权时的测试集重建质量',[(name+' · '+s,('test',k,'quadrant','balanced',f)) for k,name in zip('IFG',['恒等','固定','门控']) for s,f in [('仅保留组','r2_skip'),('加入分支输出','r2_skip_branch')]],'R²',3))
    story.append('<p>进一步在同一个门控模型中，按两种选择各自对应的相对重建误差逐图决定丢弃哪一组。该规则选择更容易预测的组加以省略。对每条规则单独保持选组次数，用门值置换后的期望准确率作比较。</p>')
    story.append('<div class="metrics">'+''.join(summary(t,q['test','quadrant',k,'minus_shuffle']) for t,k in [('按重建误差选组','skip'),('加入分支后按误差选组','skip_branch'),('原门控规则','learned')])+'</div>')
    story.append(pic('11_decision','比较各选组规则相对全局置换和类别、幅度联合分层置换的差值。幅度以相对训练均值的标准化偏离量衡量。分层使用的标签不参与选组。'))
    story.append(detail(q,'相对等频全局置换的准确率增量',[(name+' · '+z,('test',k,s,'minus_shuffle')) for name,k in [('象限','quadrant'),('固定点','point')] for s,z in [('skip','组间重建'),('skip_branch','加入分支后重建'),('deviation','幅度参照'),('learned','原门控')]]))
    story.append(links(out,[('线性重建',HOME/'routing/RECOVERY.md'),('选组方案',HOME/'routing/DECISION.md'),('重建统计',rt/'recovery_summary.csv'),('按误差选组',rt/'reconstruction_policy.csv'),('仅一组判对的计数',rt/'reconstruction_counts.csv')]))
    story.append(first(6,'主动降低通道相关性能否改善测试表现？','decor'))
    story.append('<p>分别从门控与恒等跳连模型第 100 轮的权重出发，重置 Adam，按相同批次再训练 10 轮。普通续训 C 只用交叉熵，跨组约束 X 额外降低两组间 256 对通道的平均平方相关，组内约束 W 则对各组内共 240 对通道使用同样的惩罚。三个种子均保留。</p>')
    story.append('<div class="metrics">'+summary('门控模型跨组平均 r² 的变化',dc['test','G','X-minus-C','cross_r2'],'',4)+
                 summary('门控模型跨组重建 R² 的变化',dc['test','G','X-minus-C','ridge_r2'],'',4)+
                 summary('门控模型测试准确率的变化',dc['test','G','X-minus-C','accuracy'])+'</div>')
    story.append(pic('13_channel_map','每个方阵对应一个门控模型。通道先按 A、B 分组，再按编号排列。左上与右下是组内相关，另两个区域是跨组相关。对角线留白。同一行使用相同起点与通道顺序，各行的物理通道不一一对应。'))
    story.append(pic('12_decorrelation','跨组约束和组内约束分别减去同一起点下的普通续训。前两列衡量跨组重叠是否下降，右列检验测试准确率是否提高。三列坐标刻度不同。'))
    story.append(note('门控模型跨组约束相对普通续训，平均平方相关的变化为 '+fmt(dc['test','G','X-minus-C','cross_r2']['mean'],4,True)+'（'+concordance(dc['test','G','X-minus-C','cross_r2'])+'），重建 R² 变化为 '+fmt(dc['test','G','X-minus-C','ridge_r2']['mean'],4,True)+'（'+concordance(dc['test','G','X-minus-C','ridge_r2'])+'），测试准确率变化为 '+fmt(dc['test','G','X-minus-C','accuracy']['mean'],2,True)+' 个百分点（'+concordance(dc['test','G','X-minus-C','accuracy'])+'）。'))
    for arm,aname in [('G','门控跳连'),('I','恒等跳连')]:
        story.append(detail(dc,aname+'的重叠与重建变化',[(x+' · '+z,('test',arm,y,t)) for x,y in [('跨组减普通','X-minus-C'),('组内减普通','W-minus-C')] for z,t in [('跨组 r²','cross_r2'),('组内 r²','within_r2'),('总体 r²','overall_r2'),('重建 R²','ridge_r2')]],'绝对差',4))
        story.append(detail(dc,aname+'的准确率与泛化差距',[(x+' · '+z,(s,arm,y,t)) for x,y in [('跨组减普通','X-minus-C'),('组内减普通','W-minus-C'),('跨组减组内','X-minus-W')] for z,s,t in [('训练集','train','accuracy'),('测试集','test','accuracy'),('泛化差距','test','train_minus_split')]]))
    story.append('<h3>保留网络权重，重新划分读出通道</h3>')
    story.append('<p>看到首个种子的训练日志后，增加了这一探索性检查。在与原分组相同的补零分层条件下，固定 512 种随机等分。对每种划分只重新拟合线性读出器，不改变门值、权重或分类预测。512 种划分共享同一批模型，训练种子仍只有三个。</p>')
    story.append('<p>下表比较门控模型的三种续训方式。小写 r² 表示通道对的平均平方相关，大写 R² 表示一组通道对另一组的线性重建能力。全部 r² 按 496 对通道等权计算。</p>')
    story.append(overlap_table(dc))
    changes=[]
    for key,label in [('X-minus-C','跨组约束'),('W-minus-C','组内约束')]:
        original,shuffled=[fmt(dc['test','G',key,m]['mean'],3,True) for m in ('ridge_r2','resplit_ridge_r2')]
        changes.append(f'{label}的重建 R² 在原分组下变化 {original}，重分组后变化 {shuffled}')
    story.append(note('与普通续训相比，三个种子的平均差值如下。'+'。'.join(changes)+'。差值按未舍入的数值计算。重分组只改变哪些通道可用于重建，模型的准确率保持不变。'))
    for arm,label in [('G','门控'),('I','恒等')]:
        story.append(detail(dc,label+'模型 · 相对普通续训的重建 R² 变化',[(name+' · '+use,('test',arm,key,metric)) for key,name in [('X-minus-C','跨组'),('W-minus-C','组内')] for use,metric in [('原分组','ridge_r2'),('重新分组','resplit_ridge_r2')]],'R²',4))
    story.append(links(out,[('对照方案',HOME/'decorrelation/PROTOCOL.md'),('重新分组',HOME/'decorrelation/REPARTITION.md'),('各模型',dd/'conditions.csv'),('统计与配对比较',dd/'contrasts.csv')]))
    story.append(FOOTER)
    out.write_text('\n'.join(story),encoding='utf-8')
    print('Written',out,'with embedded copies of all 13 figures')


HEADER="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>残差连接的功能补偿与通道选择 · CIFAR-10</title>
<style>
:root{--navy:#142f42;--teal:#046f69;--muted:#475f6c;--line:#d5e0e3;--cream:#f4f7f7}
*{box-sizing:border-box}html{scroll-padding-top:5rem}
body{margin:0;background:white;color:var(--navy);font:16px/1.85 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
main,.container{max-width:950px;margin:auto;padding:0 32px}
header{border-top:6px solid var(--teal);background:linear-gradient(125deg,#eef7f4,#f3f6fa);padding:3.4rem 0 2.5rem}
h1,h2,h3,p{margin:0}h1,h2{text-wrap:balance}h1{font-size:clamp(1.9rem,4.6vw,2.9rem);line-height:1.25;letter-spacing:-.03em;margin:.55em 0 .36em}
h2{font-size:clamp(1.35rem,3vw,1.83rem);line-height:1.4;margin:.45em 0 .7em;letter-spacing:-.025em}
.eyebrow{font-size:.84rem;color:var(--teal);font-weight:650;letter-spacing:.08em}
header p,footer p{font-size:.98rem;color:var(--muted);max-width:52em}
nav{display:flex;gap:.4em 1.4em;flex-wrap:wrap;font-size:.92rem;font-weight:600;margin-top:1.65rem}
a{color:var(--teal);text-underline-offset:4px;text-decoration-thickness:1px}a:hover{color:#913c16}
.bar{position:sticky;top:0;z-index:3;background:#fff;box-shadow:0 1px 0 var(--line)}
.controls{padding-top:.68em;padding-bottom:.68em;display:flex;align-items:center;justify-content:space-between;font-size:.89rem;color:var(--muted);gap:.6rem}
.controls label{font-weight:600}
select{font:inherit;color:var(--teal);border:1px solid #afc5c7;background:white;padding:6px 12px;border-radius:5px}
section{padding:3rem 0 2.6rem;border-bottom:1px solid var(--line)}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);margin:1.4rem 0;gap:1.5rem}
.metric{border-top:2px solid var(--teal);padding-top:.7rem}
.metric h3{font-weight:500;line-height:1.5;font-size:.94rem;color:var(--muted)}
.metric strong{font-variant-numeric:tabular-nums;font-size:1.8rem;font-weight:650;color:var(--teal)}
.metric small{color:var(--muted)}
figure{margin:1.65rem 0 1.5rem}img{width:100%;height:auto;display:block;max-width:790px;margin:0 auto}
figcaption,.note{font-size:.94rem;color:var(--muted);line-height:1.68}
figcaption{padding:.85em .5em;text-align:center;max-width:48em;margin:auto}
.note{border-left:3px solid #147a75;background:var(--cream);padding:14px 18px;margin:1.35rem 0;color:var(--navy)}
.files{display:flex;flex-wrap:wrap;gap:.2rem 1.4rem;margin-top:1.2rem;font-size:.88rem}
details{padding:.8rem 0;border-top:1px solid var(--line)}summary{cursor:pointer;font-size:.95rem;font-weight:600}
.wide{overflow-x:auto;margin:1.1rem 0}
table{width:100%;border-collapse:collapse;font-size:.92rem;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:.5rem .75rem;border-bottom:1px solid var(--line);text-align:right}
thead th{background:#f2f6f7;font-weight:600}tbody th{font-weight:500}
tr th:first-child{text-align:left}footer{padding:2rem 0 3.2rem}footer h2{font-size:1.2rem}footer p+p{margin-top:1rem}
@media(max-width:650px){main,.container{padding-left:18px;padding-right:18px}header{padding:2rem 0}section{padding:2.3rem 0}.metrics{grid-template-columns:1fr;gap:.35rem}.metric{border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:8px;align-items:center;padding:.28em 0}.metric p{white-space:nowrap}.metric strong{font-size:1.25rem}.metric h3{font-size:.9rem}.controls span{display:none}.controls label{font-size:.9rem}figcaption{text-align:left;font-size:.84rem}nav{gap:.3em 1em}}
@media print{header{background:#fff;padding:1rem 0}.bar,.files,nav{display:none}section{break-before:page}figure,.metrics,.wide{break-inside:avoid}img{max-width:540px}body{font-size:10pt}a{color:inherit}h2{font-size:15pt}}
.sim{margin:1.8rem 0;background:#f4f8f8;border-top:3px solid var(--teal);padding:1.2rem 1.4rem;color:var(--navy)}
.sim h3{font-size:1.26rem;margin:.2rem 0 .7rem}.simrow,.simout{display:flex;align-items:center;flex-wrap:wrap;gap:.55rem;margin:1rem 0}
.simrow label{margin-right:auto}.sim button{font:inherit;font-size:.9rem;background:white;color:#0e4d55;border:1px solid #90b8bc;border-radius:5px;padding:.24em .8em;cursor:pointer}
.sim button:hover,.sim button:focus-visible{background:var(--teal);color:#fff}.sim button:disabled{opacity:.45}
.simout{justify-content:space-between;margin:.9em 0 .3em;font-size:.96rem}.simout output{color:var(--teal);font-weight:700;font-size:1.17rem}
.sim input[type="range"]{width:100%;height:1.45rem;accent-color:var(--teal);margin:.25rem 0 .52rem;cursor:pointer}
.sim .simwhy{font-size:.86rem;color:var(--muted);margin-top:.7em}.sim p{line-height:1.72}.sim table{background:white;margin:0}.sim th,.sim td{padding:.43rem .62rem}
@media(max-width:650px){.sim{padding:.9em}.simrow label{width:100%}.sim button{font-size:.82rem;padding:.25em .4em}}
@media print{.sim .simrow,.sim input,.sim .simout,.sim #simLine{display:none}}
</style></head>
<body><header id="top"><div class="container"><div class="eyebrow">CIFAR-10　/　ResNet-110　/　第 20 块</div>
<h1>残差连接的功能补偿与通道选择</h1>
<p>从移除一组跳连开始，检验分支能否补偿、当前输入能否指导取舍，以及主动减少通道间的线性重叠能否改善分类。</p>
<nav aria-label="实验导航"><a href="#bn">归一化对照</a><a href="#frozen">冻结选组</a><a href="#interact">双路径干预</a><a href="#route">端到端训练</a><a href="#recon">线性重建</a><a href="#decor">去相关训练</a><a href="@@github@@">复现源码 ↗</a></nav>
</div></header>
<div class="bar"><div class="container controls"><label for="seeds">查看数值　<select id="seeds"><option value="mean">三种子均值</option>
<option value="seed23">种子 23</option><option value="seed41">种子 41</option><option value="seed67">种子 67</option></select></label>
<span>切换重点数值及两张汇总表，配图和说明保留总体比较</span></div></div><main>"""

FOOTER="""<footer><h2>读图与复核</h2>
<p>数据固定划分为训练 45,000 张、验证 5,000 张、测试 10,000 张。除特别标注外，分类比较均使用测试集。种子等权，涉及两个父模型时先在同一种子内等权。表中差值按未舍入数据计算。区间是固定模型下按真实类别分层所得的图像级配对自助法区间，重抽 2,000 次。破折号表示未估计该项区间。</p>
<p>多轮探索使用了同一官方测试集。三个训练种子不足以代表全部训练波动。门控仍通过尺度因子保留未直通组的影响，分支也一直读取完整输入。结论限于本数据集、指定块与干预方式。</p>
<p>图表已嵌入本页，可断网阅读。查看原始表格时请保留同目录下的实验文件。　<a href="#top">回到开头 ↑</a></p></footer></main>
<script>
document.getElementById('seeds').addEventListener('change',function(){
  const key=this.value;
  document.querySelectorAll('[data-mean]').forEach(function(el){el.textContent=el.dataset[key]});
});
</script></body></html>"""

if __name__=='__main__':
    main()
