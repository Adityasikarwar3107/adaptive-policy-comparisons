"""Reconstruct vector figures from equations. No measured outcomes enter this file."""
from pathlib import Path
from math import comb, sqrt, pi, log2
from functools import lru_cache
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle,Polygon, Rectangle, FancyArrowPatch
from scipy.stats import binom
dest=Path(__file__).resolve().parent
ink='#152B3A';slate='#415C6C';grey='#AEC0C7';lt='#DDE6EA';faint='#F1F5F6'
blue='#185F98';amber='#BD4918';teal='#00796F';violet='#75519D';lightblue='#E8F2FA';lightamber='#FBECE3'
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'NMI-V2',
'font.family':'DejaVu Sans','font.size':6.7,'mathtext.fontset':'dejavusans','axes.linewidth':.6,
'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grey,'xtick.major.width':.5,
'ytick.major.width':.5,'xtick.major.size':2.35,'ytick.major.size':2.35,'axes.labelpad':3,'xtick.labelsize':6,
'ytick.labelsize':6,'text.color':ink,'axes.labelcolor':ink,'xtick.color':slate,'ytick.color':slate,
'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','axes.unicode_minus':True})
def board(h):
    f=plt.figure(figsize=(370/72,h/72))
    a=f.add_axes([0,0,1,1]);a.set(xlim=(0,370),ylim=(0,h));a.set_axis_off()
    return f,a
def label(a,x,y,t,size=6.6,col=ink,ha='left',bold=False,**kw):
    a.text(x,y,t,fontsize=size,color=col,ha=ha,va='center',fontweight='bold' if bold else 'normal',**kw)
def head(a,x,y,c,title):
    label(a,x,y,c,8,ink,bold=True);label(a,x+12,y,title,7,ink,bold=True)
def seg(a,x,y,X,Y,c=grey,l=.6,**kw):a.plot([x,X],[y,Y],color=c,lw=l,**kw)
def arr(a,x,y,X,Y,c=slate,l=.75,**kw):
    a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=6.6,shrinkA=0,shrinkB=0,color=c,lw=l,**kw))
def dot(a,x,y,color,marker='o',ms=4,open_=False):
    a.plot([x],[y],marker=marker,ms=ms,mew=.8,markerfacecolor='white' if open_ else color,markeredgecolor=color,zorder=4)
def axat(f,x,y,w,h):
    height=f.get_figheight()*72
    return f.add_axes([x/370,y/height,w/370,h/height])
def store(f,n):
    f.savefig(dest/f'fig{n}.pdf',metadata={'CreationDate':None,'ModDate':None})
    f.savefig(dest/f'fig{n}.svg',metadata={'Date':None})
    plt.close(f)
def fig1():
    f,a=board(286)
    head(a,1,277,'a','The last action costs one more use than reaching the state')
    X=lambda j:30+28*j
    Y=lambda j:151+13*j
    a.add_patch(Polygon([(X(4)-1,Y(4)+1),(X(7)+6,Y(4)+1),(X(7)+6,Y(7)+5),(X(7),Y(7)+5)],fc=lightamber,ec='none'))
    label(a,5,197,'Target uses so far',6.2,slate,'center',rotation=90)
    for t in range(8):
        for j in range(t+1):
            if t<7:
                seg(a,X(t),Y(j),X(t+1),Y(j),lt,.5,zorder=0)
                seg(a,X(t),Y(j),X(t+1),Y(j+1),lt,.5,zorder=0)
            dot(a,X(t),Y(j),grey,'o',1.8,True)
        label(a,X(t),141,str(t),6,slate,'center')
        label(a,18,Y(t),str(t),6,slate,'center')
    for j in range(7):
        seg(a,X(j),Y(0),X(j+1),Y(0),blue,1.25)
        seg(a,X(j),Y(min(j,4)),X(j+1),Y(min(j+1,4)),teal,1.25)
        if j>=4:seg(a,X(j),Y(j),X(j+1),Y(j+1),amber,1,ls=(0,(3,2)))
    seg(a,24,Y(4)+3,134,Y(4)+3,slate,.58,ls=(0,(2,2)))
    label(a,31,Y(4)+10,'Cap of four',6.35,slate)
    label(a,79,252,'First seven actions',6.5,slate,'center',True)
    label(a,196,251,'Full target',6.3,amber)
    label(a,221,210,'Stop at four',6.0,teal,'right')
    label(a,126,128,'Decisions before the final action',6.2,slate,'center')
    label(a,261,252,'State',6.45,slate,'center',True)
    label(a,313,252,'Last action',6.45,slate,'center',True)
    label(a,358,252,'Mean',6.45,slate,'center',True)
    for y,state,col in [(Y(4)+7,'B',teal),(Y(0)+9,'A',blue)]:
        a.add_patch(Circle((261,y),8.1,fc='white',ec=col,lw=1.1))
        label(a,261,y,state,7,col,'center',True)
        for s in (1,0):
            dy=(s-.5)*22
            special=(s==1 and state=='B');co=amber if special else col
            seg(a,269,y,283,y+dy,co,.9,ls='--' if special else '-')
            label(a,309,y+dy,'Target' if s==1 else 'Baseline',6.25,co,'center')
            arr(a,330,y+dy,347,y+dy,co,ls='--' if special else '-')
            label(a,358,y+dy,'$'+('bd' if state=='B' else 'ac')[s]+'$',7,co,'center',True)
    for j,y,c in [(0,Y(0)+9,blue),(4,Y(4)+7,teal),(7,Y(4)+7,amber)]:
        dot(a,X(7),Y(j),c,'o',3.4)
        arr(a,229,Y(j),252,y,c,ls='--' if j==7 else '-')
    label(a,329,235,'Beyond the cap',6.2,amber,'center',True)
    seg(a,1,117,368,117,lt,.65)
    head(a,1,106,'b','A prediction from three cells')
    head(a,195,106,'c','A vote from one episode')
    X0=43;X1=147
    for x,name in [(X0,'State A'),(X1,'State B')]:
        seg(a,x,20,x,88,lt,.55)
        label(a,x,11,name,6.3,slate,'center')
    seg(a,X0,30,X1,42,blue,1.0)
    seg(a,X0,56,X1,68,teal,.95,ls=(0,(3,2)))
    seg(a,X0,56,X1,87,amber,.7,ls=(0,(1,2)))
    label(a,94,25,'Baseline',6,blue,'center')
    label(a,61,82,'Target',6,teal,'center')
    for x,y,c,t,off in [(X0,30,blue,'a',-8),(X0,56,teal,'c',-8),(X1,42,blue,'b',8),(X1,87,amber,'d',8)]:
        dot(a,x,y,c,'o',4,y==87);label(a,x+off,y,'$'+t+'$',7,c,'center')
    dot(a,X1,68,teal,'s',3.6,True)
    label(a,123,55,'$b+c-a$',6.5,teal,'center')
    seg(a,165,68,165,87,amber,.75)
    for y in (68,87):seg(a,162,y,168,y,amber,.65)
    label(a,170,78,r'$\delta$',7,amber)
    label(a,7,55,'Mean reward',6,slate,'center',rotation=90)
    for i,(name,prob,co,op) in enumerate([('a',.5,blue,'Flip bit'),('b',.25,teal,'Keep bit'),('c',.25,teal,'Keep bit')]):
        y=84-i*17;label(a,202,y,'$'+name+'$',7,co,'center')
        a.add_patch(Rectangle((214,y-3),117*prob,6,fc=co,ec='none'))
        label(a,218+117*prob,y,'½' if i==0 else '¼',6.8,co)
        label(a,307,y,op,6.25,slate)
    seg(a,199,40,368,40,lt,.6)
    label(a,280,29,r'$\Pr(\mathrm{vote\ for\ target})=\frac{1}{2}+\frac{b+c-2a}{4}$',7,ink,'center')
    label(a,280,10,'Repeat independently and take the majority.',6.2,slate,'center')
    store(f,1)
def fig2():
    f,a=board(249)
    head(a,1,239,'a','How a dip in one transition probability changes the contrast')
    for x,t,co in [(1,'Fixed threshold',blue),(127,'Half a unit of decline',violet),(253,'Full unit of decline',amber)]:
        label(a,x+56,220,t,6.35,co,'center',True)
    for i,(v,c) in enumerate([(0,blue),(.5,violet),(1,amber)]):
        x=3+126*i
        for val in [0,1]:
            y=172+34*val
            seg(a,x+10,y,x+110,y,lt,.5)
        label(a,x+4,206,'1',5.8,slate,'center');label(a,x+4,172,'0',5.8,slate,'center')
        xx=[x+12+16*j for j in range(7)]
        yy=[172]*3+[206,206,206-34*v,206]
        a.plot(xx,yy,color=c,lw=1,marker='o',mec=c,mfc='white',mew=.8,ms=3.2)
        for j,X in enumerate(xx):label(a,X,163,str(j+1),5.7,slate,'center')
        if i>0:seg(a,xx[5],yy[5]+3,xx[5],206,slate,.5,ls=':')
        label(a,x+57,149,r'$L='+['-20','-16.5','-13'][i]+'$',7,c,'center',True)
    label(a,183,135,'Prefix count j   ·   Vertical axis shows the probability of entering B',6.25,slate,'center')
    seg(a,1,125,369,125,lt,.6)
    head(a,1,114,'b','The alternating weights')
    head(a,190,114,'c','Which direction hides the effect?')
    b=axat(f,29,28,133,71)
    b.bar([4,5,6,7],[-35,21,-7,1],color=[blue,amber,blue,amber],width=.55)
    b.set(xlim=(3.5,7.5),ylim=(-45,32),xticks=[4,5,6,7],yticks=[-30,-15,0,15,30],xlabel=r'Prefix count $j$',ylabel=r'Coefficient of $p_j$')
    b.axhline(0,color=ink,lw=.55)
    for j,n in [(4,-35),(5,21),(6,-7),(7,1)]:label(b,j,n+(5 if n>0 else -5),f'{n:+d}'.replace('-','−'),6,ink,'center')
    label(a,192,96,r'$L=-35+21p_5-7p_6+1$',7,ink)
    for y,t,co in [(78,'Lowering p₅ moves L away from zero.',slate),(65,'Lowering p₆ moves L towards zero.',ink)]:
        label(a,192,y,t,6.3,co)
    X=lambda z:198+(z+41)*3.95
    seg(a,X(-41),39,X(0),39,grey,.75)
    for z,c in [(-41,slate),(-20,blue),(-13,amber),(0,ink)]:
        dot(a,X(z),39,c,'s' if z==0 else 'o',3.4);label(a,X(z),29,str(z).replace('-','−'),6,c,'center')
    arr(a,X(-20)-3,49,X(-41),49,slate)
    arr(a,X(-20)+2,49,X(-13),49,amber)
    seg(a,X(-13),15,X(0),15,amber,.7)
    for z in (-13,0):seg(a,X(z),12,X(z),18,amber,.7)
    label(a,X(-6.5),7,'D = 13',6.5,amber,'center',True)
    store(f,2)


@lru_cache(None)
def row(M):
    c=[1]
    for i in range(M):c.append(c[-1]*(M-i)//(i+1))
    return c
def dist(M,r,v):
    base=row(M-1)[r-1]
    if not v:return base
    weights=sorted(row(M)[r+2:M:2],reverse=True)
    if v>=len(weights):return max(0,base-sum(weights))
    b=int(v);res=base-sum(weights[:b]);frac=v-b
    if not frac:return max(0,res)
    if v==.5:return max(0,2*base-weights[0])/2
    return max(0,res-frac*weights[b])
def best(M,v):
    return .1*max(dist(M,r,v) for r in range(1,M))/2**(M+1)
def fig3():
    f,a=board(243)
    head(a,1,234,'a','The proof slices a decline into horizontal runs')
    x=np.arange(6,14);y=np.array([0,.1,.45,.25,.53,.36,.42,0])
    b=axat(f,36,148,192,65)
    b.bar(x,y,width=1,fc=lightblue,ec='white',lw=.55)
    b.stairs(y,np.arange(5.5,14.5),color=blue,lw=1.05)
    for cut,col in [(.06,teal),(.30,violet),(.48,amber)]:
        b.axhline(cut,color=col,lw=.45,ls=(0,(2,2)))
        for xp,yp in zip(x,y):
            if yp>=cut:b.plot([xp-.48,xp+.48],[cut,cut],color=col,lw=1.8)
    b.set(ylim=(0,.58),xlim=(5.5,13.5),xticks=x,yticks=[0,.2,.4],ylabel=r'Deficit $1-p_j$',xlabel=r'Prefix count $j$')
    for y0,col,t in [(201,amber,'1 run   ·   {10}'),(181,violet,'2 runs  ·  {8}, {10–12}'),(155,teal,'1 run   ·   {7–12}')]:
        seg(a,237,y0,245,y0,col,1.25);label(a,250,y0,t,6.35,col,'left',True)
    label(a,237,136,r'Total decline $V=0.79$',6.6,ink)
    head(a,1,106,'b','One run needs only one peak')
    head(a,188,106,'c','The largest peaks are used first')
    b=axat(f,35,28,124,62)
    xx=np.arange(7,13);yy=[(-1)**int(j)*comb(13,int(j)) for j in xx]
    b.bar(xx,yy,width=.61,color=[amber,teal,amber,blue,amber,blue])
    b.axhline(0,color=ink,lw=.5)
    b.set(xticks=xx,ylim=(-1890,1650),yticks=[-1500,0,1500],xlim=(6.5,12.5),ylabel='Signed weight',xlabel=r'Prefix count $j$')
    label(b,10.75,1120,'Peak at 8',6.2,teal,'center',True)
    arr(b,9.56,1170,8.43,1170,teal)
    b=axat(f,225,28,136,62)
    b.plot([0,1,2,3],[0,1287,1573,1586],marker='o',ms=3,lw=1.1,color=blue)
    b.plot([0,3],[792,792],ls='--',color=amber,lw=.8)
    b.plot([792/1287]*2,[0,792],ls=':',color=amber,lw=.75)
    dot(b,792/1287,792,amber,'o',3.4)
    label(b,1.1,548,'Cancellation at 0.615',6,amber)
    b.set(xlim=(0,3.06),ylim=(0,1720),xticks=[0,1,2,3],yticks=[0,792,1586],xlabel=r'Allowed decline $v$',ylabel=r'Available offset $F_v$')
    store(f,3)
def fig4():
    f,a=board(324)
    head(a,1,315,'a','One additional action changes the information in each reset')
    ax=axat(f,32,221,326,75)
    x=np.linspace(0,.009,601)
    for D,col,ls in [(20,blue,'-'),(16.5,violet,'--'),(13,amber,'-.')]:
        t=np.maximum(.10-256*x/D,0)/4
        y=100*binom.cdf(540,1081,.5+t)
        ax.plot(x*100,y,color=col,ls=ls,lw=1.05)
        dot(ax,100*.1*D/256,50,col,'o',3.45)
    ax.axhline(50,lw=.6,color=slate,ls=':')
    ax.axhline(binom.cdf(540,1081,.55)*100,lw=1.1,color=teal)
    ax.set(xlim=(0,.9),ylim=(-.8,52),yticks=[0,10,20,30,40,50],xticks=np.arange(0,.91,.1),xlabel=r'Full-grid tolerance $\eta$ (percentage points)',ylabel='Sign error (%)')
    label(ax,.01,45,'Cap 3 · chance',6.3,slate,'left',True)
    label(ax,.681,6,'Cap 5 · direct',6.3,teal,'left',True)
    for j,col,ls,s in [(3,blue,'-','No decline'),(115,violet,'--','Half-unit decline'),(238,amber,'-.','Unrestricted decline')]:
        seg(a,j+17,181,j+34,181,col,1.1,ls=ls);label(a,j+38,181,s,6.4,col,'left',True)
    label(a,1,193,'Cap 4',6.2,ink,'left',True)
    seg(a,0,171,370,171,lt,.6)
    head(a,1,160,'b','Which onset locations allow one fewer target action?')
    ax=axat(f,34,28,231,114)
    M=96;rvals=np.arange(28,89);vvals=np.linspace(0,2,81)
    a0=(sqrt(5)-1)/2
    R,V=np.meshgrid(rvals/M,vvals)
    D=np.array([[dist(M,int(r),float(v))/row(M)[int(r)] for r in rvals] for v in vvals])
    from matplotlib.colors import LinearSegmentedColormap
    cm=LinearSegmentedColormap.from_list('sea',['#e5f3ef','#9ad3cd','#319d96','#116984','#183b68'])
    cm.set_bad('#f1f1ee')
    hm=ax.pcolormesh(R,V,np.ma.masked_less_equal(D,0),cmap=cm,vmin=0,vmax=1,shading='nearest',rasterized=False,edgecolors='face',linewidth=0.02)
    x0=np.arange(.5001,.618,0.0002)
    def cross(v):
        if v<=.5:return .5
        l=.5;u=a0
        for i in range(42):
            m=(l+u)/2;q=(1-m)/m
            if m<min(1,v)*q**2+max(0,v-1)*q**4:l=m
            else:u=m
        return (l+u)/2
    ax.plot([cross(v) for v in vvals[1:]],vvals[1:],color=amber,lw=1.2)
    ax.set(ylim=(0,2),xlim=(.30,.9),xticks=[.3,.4,.5,.6,.7,.8,.9],yticks=[0,.5,1,1.5,2],xlabel=r'Onset fraction $r/M$',ylabel=r'Allowed decline $v$')
    label(ax,.409,1.23,'Cancels',6.8,ink,'center',True)
    label(ax,.76,1.23,'Identifiable',6.8,'white','center',True)
    cb=f.colorbar(hm,cax=axat(f,276,75,7,67),ticks=[0,.5,1])
    cb.outline.set_visible(False)
    label(a,311,127,'Normalized',6.1,slate);label(a,311,116,'coefficient',6.1,slate);label(a,311,101,r'$D_v/\binom{M}{r}$',7)
    seg(a,276,56,289,56,amber,1.1);label(a,295,56,'Limiting boundary',5.95,amber)
    label(a,276,39,'M = 96 prefix actions',6,slate)
    label(a,276,26,'Exact model (η = 0)',6,slate)
    store(f,4)
def fig5():
    f,a=board(255)
    head(a,1,245,'a','The tolerance that survives the most favourable onset')
    ax=axat(f,36,143,320,80)
    ms=list(range(8,245,2))
    for v,c,ls in [(0,blue,'-'),(.5,teal,'--'),(1,amber,':'),(float('inf'),violet,'-.')]:
        a1=[best(M,v) for M in ms];ax.semilogy(ms,a1,color=c,ls=ls,lw=1.15)
    ax.set(xlim=(8,245),ylim=(5.e-8,.024),xticks=[10,50,100,150,200,240],yticks=[1e-7,1e-5,1e-3,1e-2],ylabel=r'Maximum $\eta_{\rm crit}$',xlabel=r'Prefix length $M$')
    ax.grid(axis='y',lw=.45,color=lt)
    for x,col,ls,s in [(4,blue,'-',r'$v=0$'),(83,teal,'--',r'$v=1/2$'),(172,amber,':',r'$v=1$'),(254,violet,'-.','Unrestricted')]:
        seg(a,x,106,x+16,106,col,1.05,ls=ls);label(a,x+20,106,s,6.6,col)
    head(a,1,89,'b','The critical window around half a unit of decline')
    ax=axat(f,36,27,208,49)
    for M,c,mark in [(64,blue,'o'),(256,teal,'s'),(1024,violet,'^')]:
        z=np.arange(-2,2.1,.4);xs=np.arange(M//2-1,min(M-2,M//2+int(5*sqrt(M))))
        u=[float(row(M-1)[int(r)-1]/2**(M+1)) for r in xs];w=[row(M)[int(r)+2]/2**(M+1) for r in xs]
        vs=[.5+x/sqrt(M) for x in z]
        scaled=[.1*M*max(0,max(i-j*v for i,j in zip(u,w))) for v in vs]
        ax.plot(z,scaled,marker=mark,ms=3,mew=.7,mfc='white',color=c,lw=0,clip_on=False)
    z=np.linspace(-2,2,401);x=(z+np.sqrt(z*z+25))/10
    ax.plot(z,.05*sqrt(2/pi)*(5*x-z)*np.exp(-2*x*x),color=ink,lw=.85,zorder=1)
    ax.set(xticks=[-2,-1,0,1,2],xlim=(-2.07,2.07),ylim=(0,.139),yticks=[0,.06,.12],xlabel=r'Scaled variation $\lambda=(v-1/2)\sqrt{M}$',ylabel=r'$M\max_r\eta_{\rm crit}$')
    for i,(c,m,t) in enumerate([(blue,'o','64'),(teal,'s','256'),(violet,'^','1,024')]):
        dot(a,264,69-11*i,c,m,3,True);label(a,274,69-11*i,'M = '+t,6.25,c)
    seg(a,258,34,270,34,ink,.9);label(a,274,34,'Asymptotic limit',6.25)
    store(f,5)


def fig6():
    f,a=board(244)
    head(a,1,233,'a','Eight schedules separate prediction from validation')
    for x,col,title in [(2,blue,'No final message'),(196,amber,'A final message')]:
        label(a,x+82,211,title,6.8,col,'center',True)
        for i in [0,1]:
            for j in [0,1]:
                xx=x+25+i*104+j*33;yy=128+j*53
                if not i:seg(a,xx,yy,xx+104,yy,grey,.8)
                if not j:seg(a,xx,yy,xx+33,yy+53,grey,.8)
        for i in [0,1]:
            for j in [0,1]:
                k=int(col==amber);path=f'{i}{j}{k}'
                xx=x+25+i*104+j*33;yy=128+j*53
                emph=(i+j+k<=1);end=(i+j+k==3)
                c=blue if emph else (amber if end else slate)
                dot(a,xx,yy,c,'s' if end else 'o',5.5,not (emph or end))
                label(a,xx,yy+11 if j==1 else yy-11,path,6.55,c,'center',True)
        arr(a,x+64,137,x+90,137,slate);label(a,x+77,146,'Day 1',6,slate,'center')
        label(a,x+27,155,'Day 2',6,slate,'center',rotation=58)
        seg(a,x+61,154,x+124,154,lt,.65,ls=':')
        label(a,x+96,163,'Same last action',5.8,slate,'center')
    for x,c,s,mark,hollow in [(3,blue,'Prediction','o',False),(104,slate,'State diagnostic','o',True),(244,amber,'Full-policy audit','s',False)]:
        dot(a,x+5,98,c,mark,4.2,hollow);label(a,x+14,98,s,6.55,c)
    seg(a,2,87,368,87,lt,.7)
    head(a,1,76,'b','Where can a prediction error come from?')
    label(a,26,53,r'$P$',7,blue,'center')
    label(a,57,53,'=',7)
    label(a,94,53,r'$I_3$',7,teal,'center')
    label(a,126,53,'+',7)
    label(a,167,53,r'$F_{110}-b$',7,violet,'center')
    label(a,204,53,'+',7)
    label(a,246,53,r'$F_{011}-d$',7,amber,'center')
    label(a,285,53,'+',7)
    label(a,328,53,r'$F_{101}-d$',7,amber,'center')
    for x,X,c,t,s in [(2,52,blue,'Prediction','minus direct'),(69,119,teal,'Third-order','interaction'),(136,197,violet,'State mismatch','without a prompt'),(215,365,amber,'State mismatch','with a final prompt')]:
        seg(a,x,42,X,42,c,.95);label(a,(x+X)/2,30,t,6.15,c,'center',True);label(a,(x+X)/2,19,s,6.15,c,'center')
    store(f,6)
if __name__=='__main__':
    fig1();fig2();fig3();fig4();fig5();fig6()

