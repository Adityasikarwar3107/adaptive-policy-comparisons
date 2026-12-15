"""Draw the audit, state-dependent design and optimal stopping figures from analytical laws."""
from figures import board,head,label,seg,arr,dot,axat,store,ink,amber,blue,teal,slate,violet,lt,grey
from pathlib import Path
import csv, math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln
out=Path(__file__).resolve().parents[1]/'source_data'
out.mkdir(exist_ok=True)
def save(name,header,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def cost(x):return -.5*math.log1p(-4*x*x)
def dc(x):return 4*x/(1-4*x*x)
def frontier(g,t,z):
    v=lambda x:(1-z)*dc(x)-z*dc(g-x)
    u=t if v(t)>=0 else g/2 if z>=.5 else brentq(v,t,g/2)
    return u,(1-z)*cost(u)+z*cost(g-u)
def fig7():
    f,a=board(218)
    head(a,1,206,'a','How much is an exception worth?')
    head(a,192,206,'b','Which outcomes matter?')
    ax=axat(f,34,61,138,125);bx=axat(f,222,61,138,125)
    g=.30;zs=np.linspace(0,1,401)
    rows=[]
    for t,c,ls,x,txt in [(.075,teal,'-',10,'Exact constraint'),(.03,blue,'--',135,'Partial information'),(0,amber,'-.',271,'No separation')]:
        pts=[frontier(g,t,z) for z in zs]
        knot=dc(t)/(dc(t)+dc(g-t))
        for z,(u,e) in zip(zs,pts):rows.append([g,t,z,u,e])
        ax.plot(zs,[e for u,e in pts],ls=ls,color=c,lw=1.22)
        bx.plot(zs,[u for u,e in pts],ls=ls,color=c,lw=1.22)
        if t:
            u,e=frontier(g,t,knot)
            dot(ax,knot,e,c,ms=4);dot(bx,knot,u,c,ms=4)
        seg(a,x,9,x+14,9,c,1.2,ls=ls);label(a,x+18,9,txt,6.0,c)
    for b in [ax,bx]:
        b.axvline(.5,lw=.65,color=slate,ls=':')
        b.grid(axis='y',lw=.45,color=lt)
        b.set(xticks=[0,.25,.50,.75,1],xticklabels=['0','¼','½','¾','1'],xlim=(-.015,1.01),xlabel=r'Fraction of exceptions $\beta$')
    ax.set(ylim=(-.002,.052),yticks=[0,.015,.030,.045],ylabel=r'Error exponent $E_\beta$')
    bx.set(ylim=(-.005,.165),yticks=[0,.05,.10,.15],ylabel=r'Baseline shift $u_\beta$')
    label(ax,.75,.038,'Saturation',6,slate,'center')
    label(bx,.75,.118,'Direct pair',6,slate,'center')
    label(a,185,29,'At each dot the optimal weight on indirect outcomes reaches zero.',6.1,slate,'center')
    save('fig7','g t budget_fraction optimal_shift exponent',rows);store(f,7)
def fig8():
    f,a=board(240)
    head(a,1,230,'a','The state reached on the first visit determines the next experiment')
    for x,t in [(27,'First plan'),(146,'Observed row'),(272,'Next plan'),(342,'Advantage')]:
        label(a,x,209,t,6,slate,'center',True)
    dot(a,27,160,ink,ms=14);label(a,27,160,'A',7,'white','center',True,zorder=7)
    for y,prob,tag,c,plan,val in [(182,'¼','Neutral',blue,'A','3/16'),(139,'¾','Informative',teal,'B','9/32')]:
        arr(a,36,160,103,y,c,.8);label(a,67,y+3.5,prob,7,c,'center')
        label(a,146,y,tag,6.7,c,'center',True);arr(a,189,y,261,y,c,.8)
        dot(a,272,y,c,ms=14);label(a,272,y,plan,7,'white','center',True,zorder=7)
        label(a,342,y,val,7,c,'center',True)
    seg(a,0,118,370,118,lt,.75)
    head(a,1,106,'b','Two episodes suffice for a strict improvement')
    b=axat(f,62,27,235,61)
    for i,(t,v,c) in enumerate([('Adaptive',31,teal),('AA or AB',34,blue),('BB',43,slate)]):
        b.barh(2-i,v,color=c,height=.49)
        label(b,v+1,2-i,str(v)+'/128',6.4,c)
    b.set(xlim=(0,51),ylim=(-.6,2.6),yticks=[0,1,2],yticklabels=['BB','AA or AB','Adaptive'],xticks=[0,10,20,30,40],xlabel='Worst-case errors per 128 decisions')
    b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0)
    seg(a,304,62,304,77,amber,.8);seg(a,301,62,307,62,amber);seg(a,301,77,307,77,amber)
    label(a,312,70,'Gain 3/128',6.15,amber,'left',True)
    save('fig8','design numerator denominator',[('AA',34,128),('AB',34,128),('BB',43,128),('adaptive',31,128)])
    store(f,8)
def stop_data(nmax):
    # The continuation set is checked at every step. Beyond the grid, the obstacle
    # is exact when a simple lower certificate shows stopping is optimal.
    # V_m equals payoff for all |s|>=m. Sparse far-boundary certificate is tested below.
    grid=300
    x=np.arange(grid+1);p=2.**(-x.astype(float))
    v=p.copy()
    fix=1.;rows=[]
    for m in range(1,nmax+1):
        mid=np.r_[v[1],.5*(v[2:]+v[:-2]),1.25*p[-1]]
        w=np.minimum(mid,p)
        s=np.flatnonzero(w<p)
        if m<=96 and not np.array_equal(s,np.arange(len(s))):raise ArithmeticError('multiple regions')
        if len(s) and s[-1]>=grid-2:raise ArithmeticError('extend stopping grid')
        if w[-2]!=p[-2] or w[-1]!=p[-1]:raise ArithmeticError('edge')
        v=w
        if m%2==1:
            # E[2^-|W_m|], made stable by summing positive odd displacements.
            if m==1: mass=.5
            else: mass*=m/(m+1)
            z=mass;fix=z
            for j in range(1,min(50,(m+1)//2)):
                z*=.25*((m+1)//2-j)/((m+1)//2+j)
                fix+=z
        rows.append((m,v[0],fix,1+s[-1] if len(s) else 0))
    return np.array(rows)
def fig9():
    f,a=board(321)
    head(a,1,311,'a','Two experiments with the same leading rate')
    label(a,1,289,'N',7.6,blue,'left',True)
    label(a,17,289,'Noisy evidence',6.5,blue,'left',True)
    label(a,180,289,'E',7.6,amber,'left',True)
    label(a,195,289,'Reveal or learn nothing',6.5,amber,'left',True)
    for x,y,u,w,c in [(4,271,.8,'Mean 0.8 under +',blue),(4,254,.2,'Mean 0.2 under −',blue),(183,271,.2,'Exact sign with probability 0.2',amber),(183,254,.8,'Neutral with probability 0.8',slate)]:
        seg(a,x,y,x+51,y,lt,4);seg(a,x,y,x+u*51,y,c,4);label(a,x+57,y,w,5.95,c)
    seg(a,1,239,369,239,lt,.7)
    head(a,1,225,'b','When should the experiment switch?')
    raw=stop_data(16000);n,ad,fi,bd=raw.T
    ax=axat(f,38,145,319,67)
    xs=96-n[:96][::-1];ys=bd[:96][::-1]
    ax.fill_between(xs,-ys,ys,step='post',color='#e1f2ee')
    for s in (-1,1):ax.step(xs,s*ys,where='post',color=teal,lw=1.0)
    ax.set(xlim=(0,95),ylim=(-8.7,8.7),xticks=[0,24,48,72,95],yticks=[-8,-4,0,4,8],ylabel='Net noisy votes',xlabel='Episodes used out of 96')
    label(ax,28,0,'Continue with N',6.35,teal,'center',True)
    label(ax,78,7.0,'Switch to E',6.2,amber,'center')
    label(ax,78,-7.0,'Switch to E',6.2,amber,'center')
    head(a,1,103,'c','Removing the common exponential rate exposes the difference')
    ax=axat(f,38,27,222,62)
    ax.plot(n**(1/3),-np.log(ad),color=teal,lw=1.2);ax.plot(n**(1/3),-np.log(fi),color=slate,lw=1,ls='--')
    ax.set(xticks=[1,5,10,15,20,25],xlim=(1,25.3),ylim=(0,31),yticks=[0,10,20,30],ylabel=r'$-\log(2R_n/0.8^n)$',xlabel=r'Cube root of episodes $n^{1/3}$')
    ax.grid(axis='y',color=lt,lw=.4)
    for y,c,s,l in [(70,teal,'-','Adaptive'),(53,slate,'--','Best fixed')]:
        seg(a,276,y,291,y,c,1.2,ls=s);label(a,297,y,l,6.3,c)
    label(a,276,30,'Higher means less error',5.85,slate)
    save('fig9','n scaled_adaptive scaled_best_fixed switch_threshold',[(int(i),s,t,int(b))for i,s,t,b in raw])
    store(f,9)
if __name__=='__main__':
    fig7();fig8();fig9()

