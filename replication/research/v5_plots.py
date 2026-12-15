"""Regenerate the updated main Figure 5 and Supplementary Figures S6 and S7."""
from v5_analysis import ROOT, OUT, panels
import sys, math, csv, numpy as np, statistics as st
sys.path.insert(0,str(ROOT/'author' if (ROOT/'author/frontiers.py').exists() else ROOT/'output/nmi_v3/author'))
import figures as fg
from figures import board,head,label,seg,axat,store,ink,slate,grey,lt,teal,blue,amber,violet,dot
from frontiers import stop_data
fg.dest=OUT.parent/'author'
fg.dest.mkdir(exist_ok=True,parents=True)
g='scaled_log_gain_lower'
h=math.log(2)
lim=(3*math.pi**2*h*h/8)**(1/3)
A=[r for r in panels('A') if r['h']==h]
B=list(panels('B'))
def ticks(ax,top=20):
    t=[4,8,12,16,20] if top==20 else [3,7,11,15,19]
    ax.set(xticks=t,xticklabels=[r'$2^{%d}$'%x for x in t],xlim=(t[0],top+.15),xlabel='Episodes')
    ax.grid(axis='y',color=lt,lw=.4)
    ax.set_axisbelow(True)
def series(ax,L,d,col,ls='-',lw=1.2):
    rows=sorted((math.log2(x['n']),x[g]) for x in A if x['L']==L and x['setting']==d and x['n']>=16)
    ax.plot(*zip(*rows),lw=lw,color=col,ls=ls)
    ax.plot(*rows[-1],marker='o',color=col,ms=2.6,mew=0)
    return rows[-1][-1]
def main():
    f,a=board(352)
    head(a,1,342,'a','Two experiments with the same leading error rate')
    label(a,1,322,'N',7.6,blue,'left',True)
    label(a,17,322,'Noisy evidence',6.6,blue,'left',True)
    label(a,180,322,'E',7.6,amber,'left',True)
    label(a,195,322,'Reveal or learn nothing',6.6,amber,'left',True)
    for x,y,u,w,c in [(4,305,.8,'Mean 0.8 under +',blue),(4,288,.2,'Mean 0.2 under −',blue),(183,305,.2,'Exact sign with probability 0.2',amber),(183,288,.8,'Neutral with probability 0.8',slate)]:
        seg(a,x,y,x+51,y,lt,4);seg(a,x,y,x+u*51,y,c,4);label(a,x+57,y,w,6.25,c)
    seg(a,1,273,369,273,lt,.65)
    head(a,1,260,'b','When should the experiment switch?')
    raw=stop_data(16000);n,ad,fi,bd=raw.T
    ax=axat(f,36,177,320,68)
    xs=96-n[:96][::-1];ys=bd[:96][::-1]
    ax.fill_between(xs,-ys,ys,step='post',color='#e1f2ee')
    for s in (-1,1):ax.step(xs,s*ys,where='post',color=teal,lw=1)
    ax.set(xlim=(0,95),ylim=(-8.7,8.7),xticks=[0,24,48,72,95],yticks=[-8,-4,0,4,8],ylabel='Net noisy votes',xlabel='Episodes used out of 96')
    label(ax,28,0,'Continue with N',6.35,teal,'center',True)
    for s in [1,-1]:label(ax,78,7*s,'Switch to E',6.25,amber,'center')
    seg(a,1,146,369,146,lt,.65)
    head(a,1,132,'c','Error after rescaling')
    head(a,186,132,'d','Gain from feedback')
    ax=axat(f,36,30,132,85)
    ax.plot(n**(1/3),-np.log(ad),color=teal,lw=1.2);ax.plot(n**(1/3),-np.log(fi),color=slate,lw=1,ls='--')
    ax.set(xticks=[1,5,10,15,20,25],xlim=(1,25.3),ylim=(0,31),yticks=[0,10,20,30],ylabel=r'$-\log(2R_n/0.8^n)$',xlabel=r'Cube root of episodes $n^{1/3}$')
    ax.grid(axis='y',color=lt,lw=.4)
    label(ax,10,19,'Adaptive',6.25,teal,'center',True)
    label(ax,19,7,'Best fixed',6.15,slate,'center',True)
    ax=axat(f,219,30,137,85)
    ticks(ax)
    ax.set(ylim=(0,1.32),yticks=[0,.4,.8,1.2],ylabel=r'Scaled log gain $G_n$')
    ax.axhline(lim,color=slate,ls=(0,(3,2)),lw=.85)
    label(ax,4.6,1.10,'Limit  1.212',6.15,slate)
    series(ax,0,0,teal)
    series(ax,16,'frozen',amber)
    label(ax,12.1,.94,'Perfect',6.3,teal,'center',True)
    label(ax,13.4,.27,'Imperfect',6.25,amber,'center',True)
    store(f,9)
def rel():
    f,a=board(313)
    head(a,1,304,'a','Varying the probability of a perfect flag')
    ax=axat(f,37,206,225,80);ticks(ax)
    ax.set(ylim=(0,1.2),yticks=[0,.4,.8,1.2],ylabel=r'Scaled log gain $G_n$')
    for d,c,ls,name,y in [(0,teal,'-','0.200',274),(-.01,blue,'--','0.198',252),(.01,amber,'-.','0.202',230)]:
        v=series(ax,0,d,c,ls)
        seg(a,272,y,285,y,c,1.2,ls=ls);label(a,291,y,name,6.25,c);label(a,358,y,f'{v:.3f}',6.3,c,'right',True)
    label(a,291,290,r'$q$',6.6,slate);label(a,358,290,r'$G_{2^{20}}$',6.6,slate,'right')
    seg(a,1,172,369,172,lt,.65)
    head(a,1,158,'b','Equal affinity, different reliability')
    head(a,188,158,'c','Increasing reliability with sample size')
    ax=axat(f,37,46,125,94);ticks(ax)
    ax.set(ylim=(0,1.2),yticks=[0,.4,.8,1.2],ylabel=r'Scaled log gain $G_n$')
    for i,(L,c,ls) in enumerate([(0,teal,'-'),(32,violet,'--'),(16,amber,'-.'),(8,blue,':')]):
        series(ax,L,0,c,ls)
        xx=[7,57,97,137][i]
        seg(a,xx,7,xx+9,7,c,1.15,ls=ls);label(a,xx+12,7,'Perfect' if L==0 else f'L = {L}',5.8,c)
    with (OUT/'diagonals.csv').open() as fp:data=list(csv.DictReader(fp))
    ax=axat(f,219,46,137,94);ticks(ax)
    ax.set(xlim=(3.8,16.25),xticks=[4,8,12,16],xticklabels=[r'$2^{%d}$'%x for x in [4,8,12,16]],ylim=(-.035,1.0),yticks=[0,.3,.6,.9],ylabel=r'Scaled log gain $G_n$')
    for p,c,x,m in [(1,blue,221,'s'),(2,amber,268,'^'),(4,teal,315,'o')]:
        d=[r for r in data if int(r['exponent'])==p]
        ax.plot([float(r['log2_n']) for r in d],[float(r['G']) for r in d],lw=1,marker=m,ms=2.75,color=c)
        ax.axhline(float(d[0]['limit']),lw=.8,color=c,ls=(0,(3,2)))
        dot(a,x,7,c,m,2.9);label(a,x+5,7,f'p = {p}',6.2,c)
    store(f,11)
def abl():
    f,a=board(318)
    head(a,1,309,'a','What does a perfect confirmation add?')
    ax=axat(f,40,192,214,98);ticks(ax,19)
    ax.set(ylim=(0,.48),yticks=[0,.15,.3,.45],ylabel=r'Median $G_n$')
    for i,(p,c,ls,desc) in enumerate([('full',teal,'-','All three'),('no_reveal',amber,'--','Both noisy only')]):
        pp=[r for r in B if r['policy']==p and 8<=r['n']<=2**19]
        ns=sorted(set(x['n'] for x in pp))
        vals=[]
        for n in ns:
            val=[x[g] for x in pp if x['n']==n]
            assert len(val)==144
            vals.append(st.median(val))
        ax.plot(np.log2(ns),vals,color=c,ls=ls,lw=1.3)
        y=277-46*i
        seg(a,268,y,281,y,c,1.15,ls=ls);label(a,287,y,desc,6.6,c,'left',True)
        label(a,287,y-14,f'{vals[-1]:.4f} at '+r'$2^{19}$',6.3,slate)
    seg(a,1,157,369,157,lt,.65)
    head(a,1,144,'b','Matched designs at 524,288 episodes')
    head(a,187,144,'c','Cost of removing one plan')
    by={}
    for r in B:
        if r['n']==524288:by.setdefault((r['h'],r['L'],r['setting']),{})[r['policy']]=r
    ax=axat(f,37,33,122,94)
    ax.set(xlim=(-.02,1),ylim=(-.02,1),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],xlabel=r'$G_n$ with all three plans',ylabel=r'$G_n$ without perfect flags')
    ax.plot([0,1],[0,1],color=slate,lw=.7,ls='--')
    for key,d in by.items():
        ax.plot(d['full'][g],d['no_reveal'][g],marker='o',ms=3.25,mfc=teal if key[1]<16 else violet,mec='white',mew=.32,alpha=.84)
    for x,c,t in [(37,6.5,'L < 16'),(102,6.5,'L ≥ 16')]:
        dot(a,x,c,teal if x==37 else violet,ms=3.2);label(a,x+6,c,t,6.3)
    ax=axat(f,225,33,137,94)
    for col,pen,desc in [('no_reveal',teal,'Perfect'),('short_reveal',amber,'Long'),('long_reveal',violet,'Short')]:
        dif=sorted(d[col]['log_risk_hi']-d['full']['log_risk_hi'] for d in by.values())
        ax.plot(np.arange(1,145)/144,dif,lw=1.05,color=pen)
    ax.set(xlim=(0,1),ylim=(-3,86),xticks=[0,.5,1],yticks=[0,20,40,60,80],xlabel='Fraction of configurations',ylabel='Log increase in risk')
    ax.grid(axis='y',color=lt,lw=.4)
    label(ax,.37,41,'Perfect',6.15,teal,'center',True)
    label(ax,.84,22,'Short',6.15,violet,'center',True)
    label(ax,.28,6,'Long',6.15,amber,'center',True)
    store(f,12)
if __name__=='__main__':
    main();rel();abl()

