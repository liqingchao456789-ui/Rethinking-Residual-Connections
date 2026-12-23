"""Regenerate the paper and supplement figures using only the CSV tables and local fonts."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
INK='#142f42'
NAVY='#1f4a68'
MUTED='#486576'
LIGHT='#b9ced9'
GRID='#d8e2e7'
TEAL='#00766f'
RUST='#ae491e'
STEEL='#537698'
PALE='#e8f5f2'
FIRE='#f9ede4'
WHITE='#ffffff'
SWATCH=[NAVY,RUST,TEAL]
SEEDS=['seed23','seed41','seed67']

def fonts():
    explicit=os.environ.get("R20_FONT")
    if explicit:
        fm.fontManager.addfont(explicit)
        cjk=fm.FontProperties(fname=explicit).get_name()
    else:
        available={entry.name for entry in fm.fontManager.ttflist}
        candidates=['Heiti SC','Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei',
                    'PingFang SC','WenQuanYi Zen Hei','SimHei','Hiragino Sans GB','Noto Sans SC']
        cjk=next((name for name in candidates if name in available),None)
        if cjk is None:raise RuntimeError('Set R20_FONT to the path of a Simplified Chinese TTF/OTF font.')
    plt.rcParams.update({'font.family':['DejaVu Sans',cjk],'font.size':10,'text.color':INK,
        'axes.labelcolor':INK,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlepad':11,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':LIGHT,
        'xtick.color':MUTED,'ytick.color':MUTED,'xtick.labelsize':9.4,'ytick.labelsize':9.4,
        'legend.frameon':False,'legend.fontsize':9.5,'legend.handletextpad':.5,'legend.columnspacing':1.5,
        'lines.solid_capstyle':'round','figure.facecolor':WHITE,'axes.facecolor':WHITE,
        'savefig.facecolor':WHITE,'svg.hashsalt':'resnet-110-block20','svg.fonttype':'path','axes.unicode_minus':False})
    print('Using',cjk,flush=True)

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def keyed(path,fields):
    raw=rows(path)
    key={tuple(r[k] for k in fields.split()):r for r in raw}
    assert len(key)==len(raw),path
    return key

def fmt(x,d=2,signed=False):
    n=Decimal(str(round(float(x),9))).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP)
    return (('+' if signed and n>0 else '')+f'{n:.{d}f}').replace('-','−')

def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/(name+'.png'),dpi=360,bbox_inches='tight',pad_inches=.07)
    fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.07,metadata={'Date':None})
    plt.close(fig)
    print('Figure',name,flush=True)

def setup(ax,direction='x'):
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=5)
    ax.grid(axis=direction,color=GRID,lw=.75)
    ax.set_axisbelow(True)

def keyshape(marker,c,t,open=False,size=7):
    return Line2D([],[],marker=marker,markerfacecolor=WHITE if open else c,markeredgecolor=c,
        markersize=size,markeredgewidth=1.25,color=c,lw=0,label=t)

def seeds(ax,row,y,c=TEAL,show=True,span=.105):
    x=np.array([float(row[k]) for k in SEEDS]);mu=float(row['mean'])
    ax.plot([x.min(),x.max()],[y,y],color=LIGHT,lw=1.5,zorder=1)
    # Vertical displacement prevents identical values from obscuring other seeds.
    for x0,dy,marker in zip(x,[span,0.,-span],['o','s','^']):
        ax.scatter(x0,y+dy,marker=marker,s=28,facecolor=WHITE,edgecolor=MUTED,lw=1.1,zorder=3)
    if show:ax.scatter(mu,y,marker='D',s=39,facecolor=c,edgecolor=WHITE,lw=.65,zorder=5)
    return mu

def seed_legend(fig,y=.02):
    icons=[keyshape(a,MUTED,str(k),True,5.9) for a,k in zip('os^',[23,41,67])]
    icons.append(keyshape('D',TEAL,'种子均值',False,5.8))
    fig.legend(handles=icons,ncol=4,loc='lower center',bbox_to_anchor=(.5,y))

def frozen(folder,out):
    q=keyed(folder/'test_paired.csv','level family metric')
    b=keyed(folder/'test_calibration.csv','metric')
    m=keyed(folder/'test_summary.csv','level metric')
    def get(family,key):
        if family=='BN':
            return float(b[({'fixed':'pooled_fixed','gate':'pooled_gate','oracle':'pooled_oracle'}.get(key,key),)]['mean'])
        return float(q['hard',family,key]['mean'])
    fig,ax=plt.subplots(figsize=(7.05,2.65))
    setup(ax)
    ax.set_xlim(35,98);ax.set_ylim(-.43,2.43)
    ax.set_yticks([2,1,0],['标准模型','全开微调模型','全开微调模型\n共享 BN 校准'])
    ax.set_xticks([40,50,60,70,80,90])
    ax.set_xlabel('测试准确率（%）',labelpad=6)
    legend=[]
    for y,tag in zip([2,1,0],['BASE','L','BN']):
        xs=[get(tag,k) for k in ('fixed','gate','oracle','full')]
        ax.plot(xs[:3],[y]*3,color=LIGHT,lw=2.8,zorder=1)
        ax.plot([xs[2],xs[-1]],[y]*2,color=LIGHT,lw=1.35,ls=(0,(2,2)),zorder=1)
        for idx,(marker,c,label,empty) in enumerate([
                ('s',NAVY,'验证集选定的固定组',True),('o',TEAL,'按输入选组',False),
                ('^',RUST,'事后择优上界',True),('|',INK,'全开',False)]):
            size=7.2 if idx<3 else 13.
            ax.plot(xs[idx],y,marker=marker,ms=size,markeredgewidth=1.65,mfc=WHITE if empty else c,
                    mec=c,lw=0,zorder=4)
            if y==2:legend.append(keyshape(marker,c,label,empty,size))
        ax.annotate(fmt(xs[1]),(xs[1],y),xytext=(0,9),textcoords='offset points',ha='center',va='bottom',
                    fontsize=9.5,fontweight='bold',color=TEAL)
    ax.legend(handles=legend,ncol=4,bbox_to_anchor=(.47,1.12),loc='lower center',columnspacing=1.35)
    save(fig,out,'01_frozen')
    fig,axs=plt.subplots(1,2,figsize=(7.5,2.84))
    fig.subplots_adjust(wspace=.53)
    for ax,level,xt,cap in zip(axs,['hard','mild'],[[-1,0,2,4,6,8],[-.2,0,.2,.4]],
            ['（a）置零','（b）衰减至 75%']):
        setup(ax);ax.set_title(cap,loc='left')
        ax.axvline(0,color=MUTED,lw=.85)
        ax.set_xticks(xt);ax.set_ylim(-.5,3.5)
        ax.set_xlim((-1.6,8.4) if level=='hard' else (-.21,.51))
        for y,fam,metric in [(3,'BASE','excess_actual'),(2,'BASE','excess_additive'),
                              (1,'L','excess_actual'),(0,'L','excess_additive')]:
            seeds(ax,q[level,fam,metric],y,span=.16)
        ax.axhline(1.5,color=GRID,lw=.8)
        ax.set_yticks([3,2,1,0],['标准 · 实测','标准 · 加性','微调 · 实测','微调 · 加性'])
        ax.set_xlabel('同组减异组（百分点）')
    seed_legend(fig,-.22)
    save(fig,out,'02_interactions')
    fig,ax=plt.subplots(figsize=(7.,3.0));setup(ax)
    tags=[('hard','BASE'),('hard','L'),('mild','BASE'),('mild','L')]
    names=['标准模型 · 置零','微调模型 · 置零','标准模型 · 衰减','微调模型 · 衰减']
    ax.set_yticks([3,2,1,0],names)
    ax.axvline(0,color=MUTED,lw=.85);ax.set_xlim(-2.6,1.0);ax.set_ylim(-.5,3.5)
    ax.axhline(1.5,color=GRID,lw=.75)
    for k,(lv,fmly) in enumerate(tags):
        row=q[lv,fmly,'net_enrichment'];y=3-k
        val=seeds(ax,row,y,span=.17)
        ax.text(.98,y,fmt(val,2,True),ha='right',va='center',fontsize=9.5,color=TEAL,fontweight='bold')
    ax.set_xlabel('实际选组相对等频置换的同组超额变化（百分点）')
    ax.set_xticks([-2.5,-2.,-1.5,-1.,-.5,0,.5])
    seed_legend(fig,-.19)
    save(fig,out,'03_targeting')
    fig,ax=plt.subplots(figsize=(6.8,2.5));setup(ax)
    ax.set_yticks([2,1,0],['标准模型 · 衰减训练','微调模型 · 衰减训练','微调模型 · 置零迁移'])
    for y,row in enumerate([m['mild','gate_fixed'],q['mild','L','gate_fixed'],
                             q['mild','BASE','gate_fixed']]):
        seeds(ax,row,y,span=.15)
    ax.axvline(0,color=MUTED,lw=.8);ax.set(xlim=(-.26,.56),ylim=(-.55,2.48))
    ax.set_xlabel('衰减至 75% 时，按输入选组减固定选组（百分点）')
    seed_legend(fig,-.22)
    save(fig,out,'04_mild')

def sketch(out):
    """Information flow and intervention locations. No labels or teacher logits enter G."""
    fig,ax=plt.subplots(figsize=(7.85,2.55))
    ax.set(xlim=(0,785),ylim=(0,255))
    ax.axis('off')
    def box(x,y,w,h,title,clr=INK,fill='#edf3f7',border='#b6cbd7',size=10.4):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=4',
                                    lw=1,ec=border,fc=fill,zorder=2))
        ax.text(x+w/2,y+h/2,title,fontsize=size,color=clr,va='center',ha='center',zorder=4)
    def line(x1,y1,x2,y2,c=NAVY,style='-'):
        ax.plot([x1,x2],[y1,y2],color=c,linestyle=style,lw=1.5,zorder=1)
    def arrow(x,y,u,v,c=NAVY):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=11,shrinkA=0,shrinkB=1,
                                    color=c,lw=1.5,zorder=2))
    def seg(x,y,kept=None):
        for j in range(8):
            color=(TEAL if j<4 else STEEL) if (kept is None or j//4==kept) else '#e3eaf0'
            ax.add_patch(Rectangle((x+12*j,y-14),9.5,28,fc=color,ec='none'))
    box(0,96,62,38,'输入 x')
    arrow(62,115,100,115)
    seg(103,115)
    ax.text(126,145,'A',ha='center',color=TEAL,weight='bold')
    ax.text(173,145,'B',ha='center',color=NAVY,weight='bold')
    ax.text(151,75,'各 16 个通道',ha='center',color=MUTED,fontsize=9.7)
    line(199,115,223,115)
    line(223,42,223,115)
    line(223,115,223,206,TEAL)
    ax.plot(223,115,'o',ms=4.2,color=NAVY)
    arrow(223,206,260,206,TEAL)
    box(260,185,257,42,'全局池化 → 线性投影 → BN',TEAL,PALE,'#7bbab2',10.)
    arrow(517,206,556,206,TEAL)
    box(556,186,127,40,'选择 A 或 B',TEAL,PALE,'#7bbab2')
    line(619,186,619,161,TEAL)
    line(619,161,347,161,TEAL)
    arrow(347,161,347,137,TEAL)
    arrow(223,115,283,115)
    box(284,94,126,42,'通道掩码',TEAL,PALE,'#7bbab2')
    arrow(410,115,443,115,TEAL)
    seg(448,115,0)
    ax.text(495,78,'图示保留 A',fontsize=9.4,ha='center',color=MUTED)
    arrow(546,115,568,115,TEAL)
    box(568,94,98,42,'范数匹配',TEAL,PALE,'#7bbab2',9.6)
    ax.text(618,78,'目标 ‖x‖₂',fontsize=9.2,ha='center',color=MUTED)
    arrow(666,115,687,115,TEAL)
    arrow(223,42,315,42)
    box(315,22,189,40,'残差分支 F(x)')
    line(504,42,703,42)
    arrow(703,42,703,97)
    ax.add_patch(Circle((703,115),15.3,fc=WHITE,ec=INK,lw=1.4))
    ax.text(703,115,'+',ha='center',va='center',fontsize=15.3)
    arrow(719,115,742,115)
    ax.text(767,115,'ReLU',ha='center',va='center',fontsize=10.)
    ax.text(606,17,'分支接收完整输入',fontsize=9.5,ha='center',color=MUTED)
    save(fig,out,'05_gate')

def branch_plot(folder,out):
    q=keyed(folder/'test_bn.csv','split comparison condition')
    fig,ax=plt.subplots(figsize=(7.3,2.9))
    setup(ax)
    ys=np.array([2.5,1.5,.5])
    cols=[NAVY,STEEL,TEAL]
    y1=ys+.17;y2=ys-.17
    for k,off,c,marker in [('off',y1,TEAL,'o'),('on',y2,RUST,'s')]:
        for j,key in enumerate(['J-minus-D','D_BN-minus-D','J-minus-D_BN']):
            r=q['test',key,k];x=float(r['mean'])
            lo,hi=float(r['lo']),float(r['hi'])
            ax.plot([lo,hi],[off[j],off[j]],color=c,lw=2.1)
            ax.scatter(x,off[j],s=42,marker=marker,color=c,edgecolors='white',lw=.65,zorder=3)
    ax.set_yticks(ys,['联合训练的总增益差','仅改变分支 BN 模式','进一步训练分支参数'])
    ax.set_ylim(-.02,3.0);ax.axvline(0,color=MUTED,lw=.9)
    ax.set_xlabel('移除原组时的额外分类增益（百分点）')
    icons=[keyshape('o',TEAL,'另一组关闭（Z 与 H）'),keyshape('s',RUST,'另一组直通（S 与 L）')]
    ax.legend(handles=icons,ncol=2,loc='lower center',bbox_to_anchor=(.46,1.02))
    save(fig,out,'06_branch_bn')

def route_plot(folder,training,out):
    q=keyed(folder/'routes.csv','split metric')
    curve=rows(training)
    fig,axs=plt.subplots(1,2,figsize=(8,3.05),gridspec_kw={'width_ratios':[1,1.05]})
    fig.subplots_adjust(wspace=.27)
    labels=['恒等跳连','固定半通道','输入门控']
    for i,arm in enumerate('IFG'):
        r=[x for x in curve if x['arm']==arm]
        assert len(r)==300
        y=100*np.array([float(x['val_acc']) for x in r]).reshape(3,100)
        for ax in axs:
            ax.plot(np.arange(1,101),y.mean(0),lw=1.55,color=SWATCH[i],label=labels[i],linestyle=['-','--','-.'][i])
    for ax,low,hi,tick,title in [(axs[0],1,100,[1,25,50,75,100],'（a）完整训练'),(axs[1],51,100,[51,65,80,100],'（b）学习率首次下降后')]:
        setup(ax,'y')
        ax.set(xlim=(low,hi),xticks=tick,xlabel='训练轮次')
        ax.set_title(title,loc='left')
        if low>1:
            later=np.stack([line.get_ydata()[50:] for line in ax.lines])
            ax.set_ylim(later.min()-.35,later.max()+.25)
        else:
            ax.axvline(51,color=LIGHT,lw=.9,ls=':')
        ax.axvline(76,color=LIGHT,lw=.9,ls=':')
    axs[0].set_ylabel('验证准确率（%）')
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,-.21))
    save(fig,out,'07_curves')
    fig,ax=plt.subplots(figsize=(7.3,2.85));setup(ax)
    vals=[('G_minus_I','恒等跳连'),('G_minus_F','固定半通道'),('G_minus_forced','门控模型 · 固定选组'),
          ('G_minus_shuffle','门控模型 · 全局置换'),('G_minus_class_shuffle','门控模型 · 类内置换')]
    for i,(k,name) in enumerate(vals):
        r=q['test',k]
        seeds(ax,r,len(vals)-i-1,span=.18)
    ax.axvline(0,color=MUTED,lw=.85)
    ax.axhline(2.5,color=GRID,lw=.9)
    ax.set_yticks(list(range(len(vals)))[::-1],[v for _,v in vals])
    ax.set_ylim(-.5,4.5)
    ax.set_xlabel('输入门控减对应对照的测试准确率（百分点）')
    seed_legend(fig,-.19)
    save(fig,out,'08_routing')
    classes=rows(folder/'by_class.csv')
    clnames=['飞机','汽车','鸟','猫','鹿','狗','蛙','马','船','卡车']
    matrix=np.array([float(r['frequency_A']) for r in classes if r['split']=='test']).reshape(10,3)
    fig,ax=plt.subplots(figsize=(7.5,2.05))
    # A/B membership is re-randomized across seeds. No inter-seed pooling here.
    im=ax.imshow(matrix.T,cmap='BrBG',vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(range(10),clnames);ax.set_yticks(range(3),['种子 23','种子 41','种子 67'])
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    for xc in range(9):ax.axvline(xc+.5,color=WHITE,lw=1.2)
    for yc in [.5,1.5]:ax.axhline(yc,color=WHITE,lw=1.2)
    c=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.08,pad=.28,aspect=38)
    c.set_ticks([0,25,50,75,100],labels=['全部选 B','25%','各半','75%','全部选 A'])
    c.outline.set_visible(False);c.ax.tick_params(length=0)
    save(fig,out,'09_class')
    r=keyed(folder/'recovery_summary.csv','arm scale policy split metric')
    fig,axs=plt.subplots(1,2,figsize=(7.55,2.6),sharey=True)
    fig.subplots_adjust(wspace=.17)
    for j,(scale,title) in enumerate([('quadrant','（a）象限均值'),('point','（b）固定像素位置')]):
        ax=axs[j];setup(ax);ax.set_title(title,loc='left')
        for y,arm in zip([2,1,0],'IFG'):
            u,v=[float(r[arm,scale,'balanced','test',k]['mean']) for k in ['r2_skip','r2_skip_branch']]
            ax.plot([u,v],[y,y],color=LIGHT,lw=2.3,zorder=1)
            ax.plot(u,y,marker='s',mfc=WHITE,mec=NAVY,ms=6.5,mew=1.4)
            ax.plot(v,y,marker='o',color=TEAL,ms=7.2)
        ax.set_yticks([2,1,0],labels)
        ax.set_ylim(-.55,2.55);ax.set_xlabel('测试集决定系数 R²')
    lo=min(a.get_xlim()[0] for a in axs)
    hi=max(a.get_xlim()[1] for a in axs)
    for a in axs:a.set_xlim(min(0,lo)-.018,max(hi,.1)+.018)
    fig.legend(handles=[keyshape('s',NAVY,'仅保留组',True),keyshape('o',TEAL,'保留组与残差分支输出')],ncol=2,
               loc='lower center',bbox_to_anchor=(.5,-.24))
    save(fig,out,'10_recovery')

    direct=keyed(folder/'reconstruction_policy.csv','split scale policy metric')
    # Each heuristic has its own exact permutation control with matched selection counts.
    comparisons=[('minus_shuffle','（a）全局置换'),('minus_class_energy_shuffle','（b）类内匹配幅度后置换')]
    policies=[('learned','原门控'),('skip','组间重建'),('skip_branch','加入分支后重建'),('deviation','幅度参照')]
    fig,axs=plt.subplots(1,2,figsize=(7.9,2.7),sharey=True)
    fig.subplots_adjust(wspace=.19)
    for ax,(metric,title) in zip(axs,comparisons):
        setup(ax);ax.set_title(title,loc='left')
        for k,(policy,name) in enumerate(policies):
            y=3-k
            row=direct['test','quadrant',policy,metric]
            seeds(ax,row,y,span=.19)
        ax.set_yticks([3,2,1,0],[v[1] for v in policies])
        ax.axvline(0,color=MUTED,lw=.9)
        ax.set_ylim(-.58,3.58)
        ax.set_xlabel('规则与置换之差（百分点）')
    lo=min(a.get_xlim()[0] for a in axs);hi=max(a.get_xlim()[1] for a in axs)
    pad=(hi-lo)*.065
    for ax in axs:ax.set_xlim(lo-pad,hi+pad)
    seed_legend(fig,-.205)
    save(fig,out,'11_decision')

def decor_plots(folder,compact,out):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator
    q=keyed(folder/'contrasts.csv','split arm comparison metric')
    groups=['G','I']
    lines=[('G','X-minus-C','门控 · 跨组'),('G','W-minus-C','门控 · 组内'),
           ('I','X-minus-C','恒等 · 跨组'),('I','W-minus-C','恒等 · 组内')]
    columns=[('cross_r2','（a）跨组平均 r²','平方相关变化'),
             ('ridge_r2','（b）跨组重建 R²','决定系数变化'),
             ('accuracy','（c）测试准确率','变化（百分点）')]
    fig,axes=plt.subplots(1,3,figsize=(8.55,2.98),sharey=True)
    fig.subplots_adjust(wspace=.21)
    y=[3.25,2.25,1.,0.]
    for ax,(metric,label,xlabel) in zip(axes,columns):
        setup(ax)
        ax.set_title(label,loc='left',fontsize=10.5)
        ax.axhline(1.625,color=GRID,lw=.85)
        ax.axvline(0.,color=MUTED,lw=1.05,zorder=2)
        for pos,(arm,policy,_) in zip(y,lines):
            seeds(ax,q['test',arm,policy,metric],pos,span=.20)
        ax.set_ylim(-.57,3.82)
        ax.set_yticks(y,[a[-1] for a in lines])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,2.5,4,5,10]))
        lo,hi=ax.get_xlim()
        ax.set_xlim(lo-.06*(hi-lo),hi+.06*(hi-lo))
        ax.set_xlabel(xlabel)
    seed_legend(fig,-.173)
    save(fig,out,'12_decorrelation')

    with np.load(compact/'test.npz',allow_pickle=False) as data:
        assert tuple(data['arms'])==tuple(groups) and tuple(data['rules'])==('C','X','W')
        means,second,groups=data['mean'][:,0],data['second'][:,0],data['group_A']
    cmap=LinearSegmentedColormap.from_list('teals',['#f5f8f9','#c3e5e3','#64b7af','#09746e','#09415a'])
    fig,axes=plt.subplots(3,3,figsize=(7.2,7.6),layout=None)
    fig.subplots_adjust(wspace=.055,hspace=.08,left=.12,right=.94,top=.93,bottom=.15)
    for i in range(3):
        order=np.r_[groups[i],np.setdiff1d(np.arange(32),groups[i])]
        for k,name in enumerate(('普通续训','约束组间相关','约束组内相关')):
            ax=axes[i,k]
            v=means[i,k]
            cov=second[i,k]-np.outer(v,v)
            sd=np.sqrt(cov.diagonal().clip(1.e-12))
            r=np.abs(cov/np.outer(sd,sd))[np.ix_(order,order)]
            np.fill_diagonal(r,np.nan)
            im=ax.imshow(r,cmap=cmap,vmin=0.,vmax=1.,interpolation='nearest')
            ax.axvline(15.5,color=NAVY,lw=.8)
            ax.axhline(15.5,color=NAVY,lw=.8)
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.tick_params(axis='both',length=0,pad=3)
            ax.set_xticks([7.5,23.5] if i==2 else [],['A','B'] if i==2 else [])
            ax.set_yticks([7.5,23.5] if k==0 else [],['A','B'] if k==0 else [])
            if k==0:
                ax.set_ylabel('种子 '+SEEDS[i].replace('seed',''),labelpad=10)
            if i==0:
                ax.set_title(name)
    bar=fig.colorbar(im,cax=fig.add_axes([.24,.073,.55,.018]),orientation='horizontal')
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.set_label('测试集通道相关系数的绝对值  |r|')
    save(fig,out,'13_channel_map')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',action='store_true',help='Use archived CSVs in the released package')
    p.add_argument('--only',choices=['all','selection','routing','branch_bn','decorrelation'],default='all')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    is_package=(ROOT/'selection/src/common.py').exists()
    out=args.out or (ROOT/'replayed'/'supplement_figures' if is_package else ROOT/'figures')
    selection=ROOT/'selection' if is_package else ROOT
    if args.reference:
        sd=selection/'reference/tables';bd=ROOT/'branch_bn/reference/tables'
        rt=ROOT/'routing/reference/tables';log=ROOT/'routing/reference/compact/training.csv'
    else:
        sd=selection/('work/tables' if is_package else 'tables');bd=ROOT/'branch_bn/tables'
        rt=ROOT/'routing/tables';log=ROOT/'routing/replayed/compact/training.csv'
    fonts()
    if args.only in ('all','selection'):
        frozen(sd,out)
        sketch(out)
    if args.only in ('all','branch_bn'):branch_plot(bd,out)
    if args.only in ('all','routing'):route_plot(rt,log,out)

    if args.only in ('all','decorrelation'):
        dc=ROOT/'decorrelation'
        folder=dc/('reference/tables' if args.reference else 'tables')
        compact=dc/('reference/compact' if args.reference else 'records/compact')
        decor_plots(folder,compact,out)

if __name__=='__main__':main()
