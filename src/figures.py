"""Generate the offline, bilingual-code-keyed research figures. No sampling or model fitting."""
from analyze import *
from decimal import Decimal,ROUND_HALF_UP
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import colors as colors
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch,Circle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
import argparse
if os.environ.get('RRC_REFERENCE') == '1':
    T=ROOT/'reference'/'tables'
    ROOT=ROOT/'replayed'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True,parents=True)
names={x.name for x in fm.fontManager.ttflist}
if os.getenv('Q20_FONT'):
    fm.fontManager.addfont(os.environ['Q20_FONT'])
    cjk=fm.FontProperties(fname=os.environ['Q20_FONT']).get_name()
else:
    options=('Heiti SC','PingFang SC','Noto Sans CJK SC','Microsoft YaHei','STHeiti',
             'Noto Sans CJK JP','WenQuanYi Zen Hei','Source Han Sans SC','SimHei')
    cjk=next((x for x in options if x in names), None)
    if not cjk:
        raise SystemExit('No Chinese font available. Set Q20_FONT to a CJK font file. See docs/REPRODUCE.md.')
import logging
# On macOS Heiti SC Medium is the heaviest system variant. Matplotlib falls back to that face.
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
INK='#102C42'; TEXT='#39566B'; GREY='#5B7283';LINE='#D4E0E6'
GREEN='#00776E'; RED='#B24221';BLUE='#2C5799';GOLD='#935D13';DIM='#7A8F9E'
LIGHT='#E5F3EF';SALMON='#FCEAE2';SNOW='#F1F6F8';WHITE='#FFFFFF'
GATE=['#526C82',RED,GREEN,BLUE];MC={'D':BLUE,'J':GREEN}
E5=['remove_off','remove_on','add_kept','add_removed','interaction']
E6=['remove_off','remove_on','add_kept','add_removed','interaction','switch']
EFORM=['Z − H','S − L','L − H','S − Z','S − Z − L + H','S − H']
SLABEL=['单独移除','已新增时移除','单独新增','已移除时新增','交互作用','切换总变化']
mpl.rcParams.update({'font.family':['DejaVu Sans',cjk],'font.size':12,'text.color':INK,'axes.labelcolor':TEXT,
    'axes.edgecolor':LINE,'xtick.color':TEXT,'ytick.color':TEXT,'figure.facecolor':WHITE,'axes.facecolor':WHITE,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42,
    'axes.unicode_minus':False,'axes.axisbelow':True,'lines.solid_capstyle':'round','savefig.facecolor':WHITE})
def num(x,p=2,sign=False):
    v=Decimal(str(round(float(x),9))).quantize(Decimal(1).scaleb(-p),rounding=ROUND_HALF_UP)
    if v==0:v=abs(v)
    return ('+' if sign and v>0 else '')+f'{v:.{p}f}'.replace('-','−')
def sg(x,p=2):return num(x,p,True)
def band(v):return '['+sg(v[1])+', '+sg(v[2])+']'
def txt(f,x,y,t,size=12,c=INK,w='normal',align='left',**opts):
    return f.text(x,y,t,fontsize=size,color=c,fontweight=w,ha=align,va='center',**opts)
def line(f,x,y,xx,yy,c=LINE,lw=.9):
    f.add_artist(Line2D([x,xx],[y,yy],transform=f.transFigure,color=c,lw=lw,zorder=1))
def box(f,x,y,w,h,c,edge='none',r=0.,z=-2):
    if r:
        patch=FancyBboxPatch((x,y),w,h,transform=f.transFigure,boxstyle='round,pad=0,rounding_size='+str(r),
               facecolor=c,edgecolor=edge,linewidth=.8,zorder=z)
    else:patch=Rectangle((x,y),w,h,transform=f.transFigure,facecolor=c,edgecolor=edge,linewidth=.8,zorder=z)
    f.add_artist(patch)
def arrow(f,x,y,xx,yy,c=TEXT):
    f.add_artist(FancyArrowPatch((x,y),(xx,yy),transform=f.transFigure,color=c,lw=1.45,
                                 arrowstyle='-|>',mutation_scale=13,shrinkA=1.2,shrinkB=1.2))
def frame(i,topic,title,desc,foot,phase='实验设计'):
    f=plt.figure(figsize=(13.6,7.8))
    box(f,0,.989,1,.011,GREEN)
    txt(f,.043,.932,'CIFAR-10     /     ResNet-110     /     第 20 块',10.5,TEXT,'bold')
    txt(f,.958,.932,f'{phase}      ·      {topic}      /      {i:02d}',10.5,GREEN,'bold','right')
    txt(f,.042,.849,title,23,INK,'bold')
    txt(f,.044,.787,desc,12.2,TEXT)
    line(f,.044,.742,.956,.742)
    line(f,.044,.099,.956,.099)
    txt(f,.044,.052,foot,10.4,GREY)
    return f
def label(f,x,y,t,color):
    box(f,x,y-.006,.008,.012,color)
    txt(f,x+.014,y,t,11,TEXT)
def savefig(f,i,name,pdf=None):
    stem=f'{i:02d}_'+name
    f.savefig(OUT/(stem+'.png'),dpi=180)
    f.savefig(OUT/(stem+'.pdf'))
    if pdf:pdf.savefig(f)
    plt.close(f)
    print(stem,flush=True)
def setup(pdf=None):
    f=frame(0,'跳连路径','把撤去原通道和加入另一组分开检验',
        '从同一个父模型分出四条路径。第 20 块有 32 个输入通道，原组与另一组各 16 个，残差分支 F 一直读取完整的 x。',
        '父模型分别以 A 或 B 为原组。训练顺序、增强、优化器起点和训练轮次配对。框中的 H、Z、L、S 与保存的文件名一致。')
    # Left block diagram
    txt(f,.045,.683,'只改动第 20 块的直通掩码',14,INK,'bold')
    box(f,.046,.407,.097,.119,SNOW,LINE,.009)
    txt(f,.0945,.48,'完整输入',11.5,TEXT,'bold','center')
    txt(f,.0945,.438,'x',17,INK,'bold','center')
    line(f,.143,.466,.166,.466,TEXT,1.45)
    line(f,.166,.338,.166,.594,TEXT,1.45)
    for y,c,light,t,u in [(.594,RED,SALMON,'直通路径','M ⊙ x'),(.338,GREEN,LIGHT,'残差分支','F(x)')]:
        arrow(f,.166,y,.197,y)
        box(f,.198,y-.057,.13,.114,light,'none',.008)
        txt(f,.263,y+.02,t,11.6,c,'bold','center')
        txt(f,.263,y-.021,u,13.8,c,'bold','center')
        line(f,.328,y,.368,y,TEXT,1.45)
        arrow(f,.368,y,.368,.499 if y>.5 else .433)
    box(f,.348,.433,.04,.066,INK,'none',.018)
    txt(f,.368,.466,'+',16,WHITE,'bold','center')
    arrow(f,.388,.466,.415,.466)
    txt(f,.418,.466,'ReLU',12.8,INK,'bold')
    txt(f,.046,.199,'D   只训练后续层',12.5,BLUE,'bold')
    txt(f,.217,.199,'第 21 块至分类器更新',11.2,TEXT)
    txt(f,.046,.146,'J    联合训练',12.5,GREEN,'bold')
    txt(f,.217,.146,'在 D 的基础上也更新 F',11.2,TEXT)
    line(f,.493,.142,.493,.695)
    txt(f,.523,.683,'四种掩码与直通范围',14,INK,'bold')
    for j,(pos,t) in enumerate(zip([.533,.695,.817,.939],['条件','原组','另一组','直通数'])):
        txt(f,pos,.614,t,11.4,GREY,'bold','left' if j==0 else 'center')
    for j,(a,b) in enumerate([(1,0),(0,0),(1,1),(0,1)]):
        y=.536-j*.103
        line(f,.522,y+.054,.955,y+.054)
        txt(f,.531,y,K[j]+'   '+NAMES[K[j]],13,INK,'bold')
        for pos,s in [(.695,a),(.817,b)]:
            box(f,pos-.042,y-.027,.084,.054,GREEN if s else SNOW,'none',.007)
            txt(f,pos,y,'直通' if s else '关闭',11.5,WHITE if s else TEXT,'bold','center')
        txt(f,.939,y,str((a+b)*16),14,INK,'bold','center')
    txt(f,.523,.147,'每个种子训练 4 种掩码 × 2 个方向 × 2 种范围，共 16 个模型。',10.7,TEXT)
    savefig(f,0,'四种跳连与训练范围',pdf)
class Study:
    def __init__(self,split):
        self.folder=T/split
        self.data=p=load(self.folder/'summary.json')
        self.seeds=p['seeds'];self.split=split
        self.phase=('验证集' if split=='validation' else '测试集')+'   ·   '+str(len(self.seeds))+' 个种子'
        self.table={(r['seed'],r['origin'],r['policy'],r['mask']):r for r in p['measurements']}
        self.effect={(r['seed'],r['origin'],r['policy'],r['effect']):r for r in p['effects']}
        self.ci={(r['policy'],r['term'],r['metric']):[r['mean'],r['lo'],r['hi']]for r in p['intervals']}
    def get(self,m,k,metric='acc',s='all',g='*'):
        v=self.table if k in K else self.effect
        return v[(str(s),g,m,k)][metric]
    def bounds(self,m,k,metric='acc'):
        return self.ci[m,k,metric]
def marker_panel(f,rect,points,clrs,showzero=True,ndiv=5,ticks=None,override=None):
    """Each row contains one or two estimates with paired intervals in data units."""
    ax=f.add_axes(rect)
    ax.spines['bottom'].set_visible(False)
    low=min(b[1] for p in points for b in p)
    high=max(b[2] for p in points for b in p)
    if showzero:low=min(low,0);high=max(high,0)
    gap=max((high-low)*.075,.08)
    bounds=(low-gap,high+gap)
    if override:bounds=override
    ax.set_xlim(*bounds)
    ax.set_ylim(-.5,len(points)-.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=ndiv,min_n_ticks=3))
    if ticks is not None:ax.set_xticks(ticks)
    ax.tick_params(axis='x',which='both',length=0,labelsize=10.5,pad=7)
    ax.set_yticks([])
    ax.grid(axis='x',lw=.85,color=LINE)
    if showzero:ax.axvline(0,color=DIM,lw=1.35)
    for i,p in enumerate(points):
        y=len(points)-1-i
        for j,(mid,lo,hi) in enumerate(p):
            yy=y+(.125 if j==0 else -.125) if len(p)==2 else y
            col=clrs[j] if len(clrs)==len(p) else clrs[i]
            ax.plot([lo,hi],[yy,yy],color=col,lw=2.1)
            ax.plot(mid,yy,marker='o' if j==0 else 's',ms=7.5,mec='white',mew=.7,mfc=col)
    return ax
def center_y(i,n,bot=.204,top=.62):return top-(i+.5)*(top-bot)/n
def endpoint(s,pdf=None):
    diff=[s.get('J-D',k)for k in K];j=int(np.argmax(diff))
    title=NAMES[K[j]]+'组的联合训练增益最大，达到 '+num(diff[j])+' 个百分点'
    if diff[j]<=0:title='不同直通方式下的分类表现'
    f=frame(1,'正常分类',title,'保持和移除只相差原组的直通路径，新增和切换也只相差这一项。每种方式都从相同的父模型继续训练 10 轮。',
        '横线为同一批图像按类别配对重采样的 95% 区间，反映给定模型下的图像差异。最右侧的差值用未舍入的准确率计算。',s.phase)
    label(f,.045,.686,'D   只训练后续网络',BLUE)
    label(f,.254,.686,'J   联合训练',GREEN)
    txt(f,.957,.685,'同种子、同方向、同掩码配对',11,GREY,'normal','right')
    txt(f,.047,.616,'跳连条件',11.7,GREY,'bold')
    for x,t in [(.345,'正常准确率 (%)'),(.594,'D (%)'),(.672,'J (%)'),(.775,'J − D'),(.899,'差值 95% 区间')]:
        txt(f,x,.616,t,11.5,TEXT,'bold','center')
    p=[[s.bounds(m,k) for m in M] for k in K]
    marker_panel(f,[.157,.194,.379,.381],p,[BLUE,GREEN],False,5)
    for i,k in enumerate(K):
        y=center_y(i,4,.194,.575)
        if i==j:box(f,.54,y-.037,.417,.074,LIGHT,'none',.006)
        txt(f,.047,y,k+'   '+NAMES[k],13,INK,'bold')
        for x,m in [(.594,'D'),(.672,'J')]:txt(f,x,y,num(s.get(m,k)),12.4,MC[m],'bold','center')
        ci=s.bounds('J-D',k)
        txt(f,.775,y,sg(ci[0]),13.3,INK,'bold','center')
        txt(f,.899,y,band(ci),10.7,TEXT,'normal','center')
    txt(f,.956,.139,'差值单位为百分点',10.4,GREY,'normal','right')
    savefig(f,1,'四种跳连的分类准确率',pdf)
def curves(pdf=None):
    c=read(T/'curves/means.csv')
    traj={(m,k):np.array([float(r['accuracy'])for r in c if r['policy']==m and r['mask']==k]) for m in M for k in K}
    seeds=sorted(set(r['seed']for r in read(T/'curves/all.csv')))
    lo=min(v[1:].min()for v in traj.values())
    hi=max(v[1:].max()for v in traj.values())
    f=frame(2,'恢复过程','跳连改变的瞬间与训练十轮后的表现',
        '左表保留尚未训练时的准确率。右侧只画第 1 至 10 轮，使用相同纵轴，便于比较首次更新后的恢复速度。',
        '初始一列在两个训练范围下完全相同。每一轮都在无增强的 5,000 张验证图上评估，学习率 0.0001。各方向和种子等权。',
        '验证集   ·   '+str(len(seeds))+' 个种子')
    txt(f,.046,.68,'初始与第 1 轮   (%)',13,INK,'bold')
    label(f,.537,.681,'D   只训练后续网络',BLUE);label(f,.766,.681,'J   联合训练',GREEN)
    for x,t in zip([.077,.166,.252,.334],['条件','初始','D  第 1 轮','J  第 1 轮']):
        txt(f,x,.576,t,11.1,GREY,'bold','center')
    for i,k in enumerate(K):
        y=.503-i*.085
        line(f,.045,y+.042,.38,y+.042)
        txt(f,.049,y,k+'  '+NAMES[k],12,INK,'bold')
        for x,m,t in [(.166,'D',0),(.252,'D',1),(.334,'J',1)]:
            txt(f,x,y,num(traj[m,k][t]),11.9,TEXT if t==0 else MC[m],'bold','center')
        ax=f.add_axes([.446+(i%2)*.281,.435-(i//2)*.271,.225,.17])
        for m in M:
            ax.plot(range(1,11),traj[m,k][1:],color=MC[m],lw=1.9,marker='o'if m=='J' else 's',ms=3.5,alpha=.95)
        ax.set_title(k+'  '+NAMES[k],loc='left',fontsize=11.5,pad=4,color=INK)
        ax.set_xlim(.68,10.32); ax.set_xticks([1,4,7,10])
        ax.set_ylim(np.floor(lo/2)*2-1,np.ceil(hi/2)*2+1)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis='y',color=LINE);ax.tick_params(length=0,pad=5,labelsize=9.7)
    txt(f,.045,.157,'横轴为继续训练的轮次，纵轴为验证准确率 (%)。',10.8,TEXT)
    savefig(f,2,'十轮恢复过程',pdf)
def methods(pdf=None):
    f=frame(3,'干扰方法','让同一张图走相同跳连，只替换分支看到的内容',
        '对每个接收图分别配 9 张同类图和 9 张异类图。每次只替换 F 输入的一组通道。两种训练方式、四种掩码使用同一张配对表。',
        '干扰只在评估时发生。同类对照可减弱一般扰动的影响，仍无法完全排除图片内容、幅度和分布差异。')
    txt(f,.046,.681,'接收图在第 20 块的输入',13.5,INK,'bold')
    txt(f,.530,.681,'从准确率到可比较的效应',13.5,INK,'bold')
    line(f,.494,.14,.494,.69)
    txt(f,.287,.603,'原组 16 通道',11.6,TEXT,'bold','center')
    txt(f,.404,.603,'另一组 16 通道',11.6,TEXT,'bold','center')
    for i,(label0,ns,col) in enumerate([('不干扰','本图',GREEN),('同类替换','同类图',BLUE),('异类替换','异类图',RED)]):
        y=.531-i*.112
        txt(f,.047,y,label0,12.3,INK,'bold')
        arrow(f,.171,y,.219,y)
        box(f,.232,y-.034,.11,.068,col)
        box(f,.346,y-.034,.11,.068,GREEN)
        txt(f,.287,y,ns,12,WHITE,'bold','center')
        txt(f,.401,y,'本图',12,WHITE,'bold','center')
    box(f,.045,.144,.414,.09,SNOW,'none',.007)
    txt(f,.058,.192,'跳连只传本图。检验另一组时对调左右两栏。',11.4,TEXT)
    for i,(label0,t) in enumerate([
        ('01   类别相关的敏感度 R','同类替换准确率 − 异类替换准确率'),
        ('02   允许 F 学习带来的变化 Q','联合训练的 R − 只训练后续网络的 R'),
        ('03   只移除原组时的效应','移除组的 Q − 保持组的 Q')]):
        y=.587-i*.153
        txt(f,.531,y,label0,13,INK,'bold')
        txt(f,.532,y-.061,t,12.2,GREEN,'bold')
    txt(f,.531,.144,'单位均为百分点。Q 也包含 F 与后续网络的共同适应。',10.7,TEXT)
    savefig(f,3,'干扰方法与配对定义',pdf)
def sensitivity(s,pdf=None):
    f=frame(4,'分支输入','训练 F 之后，模型对哪些通道更敏感？',
        '各点表示同类替换准确率减异类替换准确率。数值越大，模型越容易受到跨类别内容的干扰。左右两图的横轴相同。',
        'Δ 为联合训练减只训练后续网络，即 Q。两列分别测原组和另一组，替换的是分支输入，接收图实际经过的跳连保持不变。',s.phase)
    label(f,.045,.684,'D   只训练后续网络',BLUE)
    label(f,.235,.684,'J   联合训练',GREEN)
    txt(f,.955,.684,'类别相关敏感度 R   /   百分点',11.1,GREY,'normal','right')
    vals=[s.get(m,k,q+'_excess')for q in ['old','other']for k in K for m in M]
    lo=min(min(vals),0);hi=max(vals)
    for col,(role,title) in enumerate([('old','替换原组'),('other','替换另一组')]):
        x=.046+.477*col
        txt(f,x,.605,title,13.8,INK,'bold')
        for i,t in enumerate(['D','J','Δ']):
            txt(f,x+.298+.059*i,.605,t,10.8,TEXT,'bold','center')
        ax=f.add_axes([x+.068,.197,.195,.363])
        ax.set_ylim(-.5,3.5);ax.set_xlim(lo-.07*(hi-lo),hi+.07*(hi-lo))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.tick_params(axis='x',labelsize=10,length=0,pad=7)
        ax.set_yticks([]);ax.grid(axis='x',color=LINE)
        ax.spines['bottom'].set_visible(False)
        for j,k in enumerate(K):
            y=center_y(j,4,.197,.56)
            txt(f,x,y,NAMES[k],12.6,INK,'bold')
            a,b,c=[s.get(m,k,role+'_excess')for m in ('D','J','J-D')]
            ax.plot([a,b],[3-j,3-j],lw=2,color=LINE)
            ax.plot(a,3-j,'s',ms=7.6,c=BLUE,mec=WHITE,mew=.6)
            ax.plot(b,3-j,'o',ms=7.8,c=GREEN,mec=WHITE,mew=.6)
            for i,(t,color) in enumerate(zip([num(a),num(b),sg(c)],[BLUE,GREEN,INK])):
                txt(f,x+.298+.059*i,y,t,10.6,color,'bold','center')
    line(f,.502,.153,.502,.618)
    savefig(f,4,'原组与另一组的敏感度',pdf)
def effects(s,pdf=None):
    f=frame(5,'两因素分解','分开看移除、新增，以及两者的交互作用',
        '以原组在分支中的类别相关敏感度变化 Q 为指标。前四行一次只改变一个开关，交互项衡量另一组是否直通会把移除效应改变多少。',
        '交互项 = 已新增时移除 − 单独移除。最末行同时移除和新增。区间对固定的模型和供体按接收图片配对重采样，未校正多重比较。',s.phase)
    for x,t in [(.047,'受控比较'),(.238,'掩码差值'),(.445,'效应大小   /   百分点'),(.761,'估计值'),(.876,'95% 配对区间')]:
        txt(f,x,.677,t,11.5,TEXT,'bold')
    p=[[s.bounds('J-D',e,'old_excess')]for e in E6]
    colors1=[RED,RED,GREEN,GREEN,BLUE,INK]
    marker_panel(f,[.37,.193,.359,.436],p,colors1,True,6)
    for j,e in enumerate(E6):
        y=center_y(j,len(E6),.193,.629)
        txt(f,.046,y,SLABEL[j],12.4,colors1[j],'bold')
        txt(f,.237,y,EFORM[j],11.1,TEXT)
        txt(f,.786,y,sg(p[j][0][0]),12,colors1[j],'bold','center')
        txt(f,.908,y,band(p[j][0]),11,TEXT,'normal','center')
    savefig(f,5,'移除与新增的效应分解',pdf)
def specificity(s,pdf=None):
    f=frame(6,'通道对照','原组的变化有没有超过另一组？',
        '每项分别测量原组和另一组的 Q，再计算两者的差。若两组同时变得更敏感，只看原组容易高估它的特殊性。',
        '最后两列为原组减另一组及其 95% 配对区间。两个通道组的起始状态不同，组间对照用于检查相对变化，不能直接判定语义等价。',s.phase)
    label(f,.047,.681,'原组',RED);label(f,.154,.681,'另一组',BLUE)
    txt(f,.472,.681,'效应大小   /   百分点',11.5,TEXT,'bold','center')
    txt(f,.75,.681,'原组 − 另一组',11.4,TEXT,'bold','center')
    txt(f,.9,.681,'95% 配对区间',11.4,TEXT,'bold','center')
    p=[[s.bounds('J-D',e,role+'_excess')for role in ('old','other')]for e in E6]
    marker_panel(f,[.244,.194,.427,.43],p,[RED,BLUE],True,6)
    for j,e in enumerate(E6):
        y=center_y(j,6,.194,.624);v=s.bounds('J-D',e,'specific_excess')
        txt(f,.047,y,SLABEL[j],12.3,INK,'bold')
        txt(f,.75,y,sg(v[0]),12.3,INK,'bold','center')
        txt(f,.9,y,band(v),10.9,TEXT,'normal','center')
    savefig(f,6,'原组特异性检验',pdf)
def matrix(f,x0,x1,b,t,names,labels,v,fmt=sg,cen=True,sub0=None):
    cols=len(names);rows=len(labels);cw=(x1-x0)/cols;rh=(t-b)/rows
    for j,name in enumerate(names):txt(f,x0+(j+.5)*cw,t+.032,name,11.1,TEXT,'bold','center')
    scale=max(abs(np.array(v)).max(),.1)
    for i,lbl in enumerate(labels):
        y=t-(i+.5)*rh
        txt(f,x0-.013,y,lbl,11.8,INK,'bold','right')
        for j in range(cols):
            val=v[i][j]
            weight=min(1,abs(val)/scale)
            col=GREEN if val>0 else RED
            prop=.045+weight*.94
            c=tuple(1-prop+prop*np.array(colors.to_rgb(col)))
            box(f,x0+j*cw+.002,y-.455*rh,cw-.004,rh*.91,c)
            txt(f,x0+(j+.5)*cw,y,fmt(val),11.7,WHITE if prop>.73 else INK,'bold','center')
def repeats(s,pdf=None):
    prefix='分别核对两个复验种子和预实验' if len(s.seeds)>1 else '核对同一个种子的两个方向'
    f=frame(7,'方向与种子',prefix,
        '每格是原组的 Q 在两种掩码之间的差值，单位为百分点。绿色为正，橙色为负，深浅表示绝对值，正负不代表模型优劣。',
        '种子 23 用于判断是否复验。A、B 表示父模型原来直通的 16 个通道。同一列内成对比较，所有方向共用相同的图片和替换表。',s.phase)
    names=[f'{z} · {g}'for z in s.seeds for g in G]+['总体均值']
    a=[[s.get('J-D',e,'old_excess',z,g)for z in s.seeds for g in G]+[s.get('J-D',e,'old_excess')]for e in E6]
    matrix(f,.223,.946,.185,.61,names,SLABEL,a)
    txt(f,.224,.139,'列名为 “训练种子 · 原组”。总体均值先对 A、B 取平均，再对训练种子取平均。',10.7,TEXT)
    savefig(f,7,'分种子与方向核查',pdf)
def delta(v,pdf=None):
    f=frame(8,'分支变化','只干扰继续训练后发生变化的部分',
        '设 ΔF 为当前联合模型与起点父模型的分支输出之差。保留本图的父分支输出和跳连，只改变 ΔF 读取的一组输入。',
        '图中为同类替换准确率减异类替换准确率，单位为百分点。分支变化以同一父模型为参照，保持组也继续训练，因此自身可以有变化。',v.phase)
    label(f,.046,.68,'原组输入',RED);label(f,.195,.68,'另一组输入',BLUE)
    for x,t in [(.449,'差值项的类别相关敏感度'),(.751,'原组'),(.891,'另一组')]:
        txt(f,x,.678,t,11.3,TEXT,'bold','center')
    p=[[v.bounds('delta',k,role+'_excess')for role in ('old','other')]for k in K]
    marker_panel(f,[.165,.216,.496,.394],p,[RED,BLUE])
    for j,k in enumerate(K):
        y=center_y(j,4,.216,.61)
        txt(f,.046,y,k+'  '+NAMES[k],12.7,INK,'bold')
        for i,x in enumerate((.751,.891)):
            txt(f,x,y,sg(p[j][i][0]),13,[RED,BLUE][i],'bold','center')
    txt(f,.046,.14,'原组的变化经同类对照后，单独移除为 '+sg(v.bounds('delta','remove_off','old_excess')[0])+
        '，单独新增为 '+sg(v.bounds('delta','add_kept','old_excess')[0])+'，直接切换为 '+sg(v.bounds('delta','switch','old_excess')[0])+' 个百分点。',11.5,TEXT)
    savefig(f,8,'分支变化部分的干扰',pdf)
def exchange(pdf=None):
    t=load(T/'splice/summary.json');ci=t['ci']
    f=frame(9,'模块互换','保持后续权重和掩码不动，把分支换回去',
        '每行固定一个联合模型。将第 20 块的分支替换为列中的来源，再分别校准后续 68 层批归一化。表中为原配准确率减互换后准确率。',
        '每次互换独立使用同一批 45,000 张训练图更新统计量，权重均不更新。正数表示互换后表现下降，负数表示提高。对角线是原配。',
        '验证集   ·   '+str(len(t['seeds']))+' 个种子')
    txt(f,.046,.678,'校准后的互换损失   /   百分点',12,INK,'bold')
    txt(f,.953,.677,'列为分支来源，行为接收模型',11,TEXT,'normal','right')
    v=[[ci[f'352|{k}|{a}'][0]for a in K+'P']for k in K]
    labs=[k+'  '+NAMES[k]for k in K]
    matrix(f,.182,.945,.233,.565,labs+['父模型'],labs,v,lambda a:sg(a) if abs(a)>.0001 else '0.00')
    txt(f,.048,.161,'将移除组的分支换成保持组分支，损失 '+sg(v[1][0])+' 个百分点。反向互换的损失为 '+sg(v[0][1])+' 个百分点。',11.7,TEXT)
    savefig(f,9,'互换与重新校准',pdf)
def numerical(v,pdf=None):
    data=read(v.folder/'geometry.csv')
    f=frame(10,'表征核查','分支输出的变化接近原跳连信号吗？',
        '以经过等长联合训练的保持组为参照。若逐元素还原，加法前的分支输出差应恰好抵消跳连改动。每个点对应一个种子和一个方向。',
        '100% 表示该位置逐项还原，0% 表示平方误差不变，负数表示误差扩大。误差缩小率没有直接的信息量含义。三组目标各有不同。',v.phase)
    xs=['pre_relu_reduction','relu_reduction']
    vals={k:np.array([[float(r[x])for r in data if r['mask']==k]for x in xs])for k in 'ZLS'}
    both=np.concatenate(list(vals.values()),axis=1)
    lo=min(float(both.min()),0);hi=max(float(both.max()),0);pad=max((hi-lo)*.1,.5)
    for i,t in enumerate(['激活前的平方误差缩小率 (%)','激活后的平方误差缩小率 (%)']):
        x=.122+i*.475
        txt(f,x-.076,.67,t,12.7,INK,'bold')
        ax=f.add_axes([x,.218,.306,.392])
        ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(-.5,2.5)
        ax.set_yticks(range(3),[NAMES[k]for k in 'SLZ'])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis='x',color=LINE);ax.axvline(0,lw=1.3,c=GREY);ax.tick_params(length=0,pad=7,labelsize=11)
        for j,k in enumerate('ZLS'):
            v0=vals[k][i]
            y=2-j
            ax.scatter(v0,y+np.linspace(-.17,.17,len(v0)),c=GATE[j+1],s=24,alpha=.58,lw=0)
            ax.scatter([v0.mean()],[y],s=62,c=GATE[j+1],marker='D',ec='white',lw=.75,zorder=4)
            txt(f,x+.347,center_y(j,3,.218,.61),sg(v0.mean()),11.5,INK,'bold','center')
    txt(f,.046,.136,'菱形与右侧数值给出各方向等权平均。所有数值都由第 20 块的特征张量直接计算。',10.7,GREY)
    savefig(f,10,'逐元素恢复程度',pdf)
def dependence(v,s,pdf=None):
    f=frame(11,'逐图检验','同一张图原先越依赖跳连，现在就越依赖分支吗？',
        '先在父模型中只干扰原跳连，再测 F 输入原组受到异类干扰时的额外损失。逐图计算 J 减 D，再做掩码间的对比。',
        '按类别和置信度分档，计算交叉熵增量的 Spearman 相关后平均。高低组差比较每档原依赖最高与最低约三分之一图片的准确率降幅对比。',
        '两套图像   ·   '+str(len(s.seeds))+' 个种子')
    data=[read(r.folder/'dependence.csv') for r in (v,s)]
    def meanof(di,e,key):
        return float(np.mean([float(r[key]) for r in data[di]if r['policy']=='J-D' and r['role']=='old' and r['effect']==e]))
    items=['remove_off','remove_on','add_kept','add_removed','switch']
    names2=['单独移除','已新增时移除','单独新增','已移除时新增','直接切换']
    label(f,.046,.675,'验证集',BLUE);label(f,.156,.675,'测试集',GREEN)
    txt(f,.456,.676,'档内平均秩相关',11.5,TEXT,'bold','center')
    txt(f,.73,.676,'验证 / 测试相关',11.2,TEXT,'bold','center')
    txt(f,.9,.676,'测试高低组差',11.1,TEXT,'bold','center')
    points=[[[meanof(di,e,'rho')]*3 for di in range(2)]for e in items]
    maxabs=max(max(abs(p[0])for p in a)for a in points)
    upper=np.ceil(max(maxabs,.2)*10)/10
    marker_panel(f,[.246,.217,.377,.4],points,[BLUE,GREEN],True,5,override=(-upper*1.08,upper*1.08))
    for i,e in enumerate(items):
        y=center_y(i,5,.217,.617)
        txt(f,.047,y,names2[i],12,INK,'bold')
        txt(f,.732,y,' / '.join(sg(pt[0],3)for pt in points[i]),10.85,INK,'bold','center')
        txt(f,.90,y,sg(meanof(1,e,'high_low'))+' pp',11.7,INK,'bold','center')
    txt(f,.046,.14,'正值表示原先更依赖跳连的图像，分支的额外受扰程度也倾向于更高。相关系数的范围为 −1 到 1。pp 为百分点。',10.7,TEXT)
    savefig(f,11,'逐图依赖的对应关系',pdf)
def stable(v,s,pdf=None):
    f=frame(12,'稳健性对照','只看各模型原本都答对的图片，结果是否相近？',
        '对每个种子、每个方向，筛选 8 个训练终点都分对的图片。使用同一批供体重复统计，再与全部图片的结果比较。',
        '该子集由模型表现决定，更偏向容易的图。两列差异用于检查正常准确率的影响，不能将筛选后的表现解释为独立测试准确率。',s.phase)
    datasets=[read(z.folder/'common_correct.csv')for z in (v,s)]
    ns=[[int(r['n']) for r in records if r['policy']=='J-D' and r['effect']=='remove_off']for records in datasets]
    for j,d in enumerate([v,s]):
        x=.045+j*.478
        txt(f,x,.667,['验证集','测试集'][j],13.4,INK,'bold')
        txt(f,x+.415,.667,'每对保留 '+str(min(ns[j]))+' 至 '+str(max(ns[j]))+' 张',10.8,GREY,'normal','right')
        for xx,t in zip([.006,.237,.365],['原组 Q 的对比','全部图片','共同正确']):
            txt(f,x+xx,.585,t,11.3,TEXT,'bold','left' if xx<.1 else 'center')
        for i,e in enumerate(E5):
            y=.514-i*.075
            line(f,x,y+.04,x+.425,y+.04)
            a=d.get('J-D',e,'old_excess')
            b=np.mean([float(r['old'])for r in datasets[j] if r['effect']==e and r['policy']=='J-D'])
            txt(f,x+.006,y,SLABEL[i],11.6,INK)
            txt(f,x+.237,y,sg(a),12,BLUE,'bold','center')
            txt(f,x+.365,y,sg(b),12,GREEN,'bold','center')
    line(f,.496,.192,.496,.682)
    txt(f,.045,.141,'数字均为百分点，两个子集分别对方向和种子等权。',10.8,TEXT)
    savefig(f,12,'共同正确子集核查',pdf)
def trajectories(v,s,pdf=None):
    items=read(s.folder/'paired_hits.csv')
    numseeds=len(s.seeds)
    f=frame(13,'对错变化','联合训练多答对了哪些题，又错了多少题？',
        '在同一万张测试图上逐图比较两个训练范围。左侧为 D 正确、J 错误的图数，右侧为 D 错误、J 正确的图数。相抵后得到净增。',
        '各行取每个方向与种子的平均图数，保留一位小数。净增 100 张相当于准确率提高 1 个百分点。这里比较两套模型，不表示同一模型的先后变化。',s.phase)
    pairs=[(np.mean([float(r['loss'])for r in items if r['mask']==k]),np.mean([float(r['gain'])for r in items if r['mask']==k]))for k in K]
    ma=max(max(row)for row in pairs)*1.32
    label(f,.158,.663,'少答对的图片',RED);label(f,.492,.663,'多答对的图片',GREEN)
    txt(f,.835,.663,'净增图数',11.6,TEXT,'bold','center');txt(f,.924,.663,'百分点',11.6,TEXT,'bold','center')
    ax=f.add_axes([.131,.204,.632,.404]);ax.set_xlim(-ma,ma);ax.set_ylim(-.5,3.5)
    ax.axvline(0,lw=.9,c=TEXT)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(lambda v,p:str(round(abs(v))))
    ax.tick_params(length=0,pad=6,labelsize=10);ax.grid(axis='x',color=LINE)
    ax.set_yticks([])
    for i,(a,b) in enumerate(pairs):
        y=center_y(i,4,.204,.608)
        txt(f,.046,y,K[i]+'  '+NAMES[K[i]],12.4,INK,'bold')
        ax.barh(3-i,-a,height=.48,color=RED);ax.barh(3-i,b,height=.48,color=GREEN)
        ax.text(-a-ma*.028,3-i,num(a,1),color=RED,fontsize=10.5,ha='right',va='center',weight='bold')
        ax.text(b+ma*.028,3-i,num(b,1),color=GREEN,fontsize=10.5,ha='left',va='center',weight='bold')
        txt(f,.835,y,sg(b-a,1),12,INK,'bold','center')
        txt(f,.924,y,sg((b-a)/100),12,INK,'bold','center')
        assert abs(s.get('J-D',K[i])-(b-a)/100)<1e-8
    savefig(f,13,'逐图分类得失',pdf)
def main(selected=None):
    if selected is None:
        v=Study('validation');s=Study('test')
        assert v.seeds==s.seeds==load(T/'splice/summary.json')['seeds']
        with PdfPages(ROOT/'跳连四组对照图册.pdf',metadata={'Title':'ResNet-110 跳连四组对照','Subject':'CIFAR-10 第 20 块的功能补偿'})as pdf:
            setup(pdf);endpoint(s,pdf);curves(pdf);methods(pdf)
            sensitivity(s,pdf);effects(s,pdf);specificity(s,pdf);repeats(s,pdf)
            delta(v,pdf);exchange(pdf);numerical(v,pdf);dependence(v,s,pdf);stable(v,s,pdf);trajectories(v,s,pdf)
    else:
        v=Study('validation')
        setup();endpoint(v);curves();methods();sensitivity(v);effects(v);specificity(v);repeats(v);delta(v);numerical(v)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else None)
