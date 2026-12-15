"""Vector plots computed from the verified version-1 validation archive."""
from pathlib import Path
import numpy as np, csv, io, zipfile, math, hashlib, json, shutil, sys
root=Path(__file__).resolve().parents[1]
src=root/'author'
dest=root/'author'
dest.mkdir(parents=True,exist_ok=True)

sys.path.insert(0,str(src))
from figures import board,head,label,seg,arr,dot,axat,ink,amber,blue,teal,slate,violet,lt,grey,plt

def read(name):
    x=(root/'checks'/name).read_bytes()

    return list(csv.DictReader(io.StringIO(x.decode())))
def save(f,i):
    f.savefig(dest/f'fig{i}.pdf',metadata={'CreationDate':None,'ModDate':None})
    f.savefig(dest/f'fig{i}.svg',metadata={'Date':None})
    plt.close(f)
data=read('mdp/risks.csv')
f,a=board(336)
head(a,1,326,'a','The second experiment depends on the first observation')
for x,t in [(26,'First plan'),(141,'Observed row'),(262,'Next plan'),(337,'Advantage')]:
    label(a,x,307,t,6.2,slate,'center',True)
dot(a,26,267,ink,ms=15);label(a,26,267,'A',7,'white','center',True,zorder=7)
for y,prob,tag,c,plan,val in [(285,'¼','Neutral',blue,'A','3/16'),(249,'¾','Informative',teal,'B','9/32')]:
    arr(a,36,267,100,y,c,.8);label(a,68,y+3,prob,7,c,'center')
    label(a,141,y,tag,6.7,c,'center',True);arr(a,185,y,252,y,c,.8)
    dot(a,262,y,c,ms=14);label(a,262,y,plan,7,'white','center',True,zorder=7)
    label(a,337,y,val,7,c,'center',True)
seg(a,0,230,370,230,lt,.7)
head(a,1,218,'b','Feedback reduces the probability of a wrong decision after two episodes')
b=axat(f,62,144,241,62)
for j,(name,v,c) in enumerate([('Adaptive',31,teal),('AA or AB',34,blue),('BB',43,slate)]):
    b.barh(2-j,v,color=c,height=.48)
    label(b,v+1,2-j,str(v)+'/128',6.5,c)
b.set(xlim=(0,51),ylim=(-.55,2.55),yticks=[0,1,2],yticklabels=['BB','AA or AB','Adaptive'],xticks=[0,10,20,30,40],xlabel='Wrong decisions per 128 trials in expectation')
b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0)
seg(a,307,174,307,195,amber,.8);seg(a,304,174,310,174,amber);seg(a,304,195,310,195,amber)
label(a,315,185,'Gain 3/128',6.15,amber,'left',True)
seg(a,0,112,370,112,lt,.7)
head(a,1,101,'c','Large gains are uncommon across 64 transition trees at eight episodes')
ax=axat(f,41,25,204,62)
for k,c,ls in [('1',teal,'-'),('2',violet,'--')]:
    g=sorted(100*(1-int(r['adaptive_num'])/int(r['fixed_num'])) for r in data if r['cap']==k and r['n']=='8')
    assert len(g)==192
    x=np.unique(g+[0,20])
    y=[100*sum(t>xi for t in g)/len(g) for xi in x]
    ax.step(x,y,where='post',color=c,ls=ls,lw=1.25)
    yy=77 if k=='1' else 47
    seg(a,261,yy,276,yy,c,1.35,ls=ls)
    label(a,281,yy,'Cap '+k,6.4,c,bold=True)
    label(a,261,yy-11,'Median gain %.3f%%'%np.median(g),6.2,slate)
ax.set(xticks=[0,5,10,15,20],xlim=(-.2,20.1),ylim=(-1,60),yticks=[0,20,40,60],xlabel='Relative reduction in error (%)',ylabel='Settings above\nthreshold (%)')
ax.grid(axis='y',lw=.4,color=lt)
save(f,8)
m=read('modulus/modulus_bounds.csv')
f,a=board(213)
label(a,3,203,'A common hardest pair can give different finite bounds',7.2,ink,bold=True)
ax=axat(f,40,36,197,144)
ax.set_yscale('log')
for i,(tag,title,c,mark) in enumerate([('linear','Linear',teal,'o'),('sqrt','Square root',blue,'s'),('quarter','Quarter power',amber,'^'),('log','Logarithmic',violet,'D')]):
    pts=sorted((math.log2(int(r['n'])),float(r['guaranteed_ratio_lower'])) for r in m if r['curve']==tag)
    ax.plot(*zip(*pts),color=c,marker=mark,ms=3,lw=1,mfc='white',mew=.8)
    y=149-i*21
    dot(a,259,y,c,mark,3,True)
    label(a,267,y,title,6.2,c)
    label(a,366,y,('%.1f' if not i else '%.3f')%pts[-1][1],6.25,c,'right',True)
label(a,257,173,'Uncertainty',6.25,ink,bold=True);label(a,367,173,r'At $2^{24}$',6.25,ink,'right',True)
seg(a,253,163,370,163,lt)
ax.set(xlim=(11.6,24.5),ylim=(.77,5100),xticks=range(12,25,2),xticklabels=[r'$2^{%d}$'%j for j in range(12,25,2)],yticks=[1,10,100,1000],yticklabels=['1','10','100','1,000'],xlabel='Independent episodes',ylabel='Lower bound on risk ratio')
ax.grid(axis='y',lw=.4,color=lt)
ax.axhline(1,color=slate,lw=.55,ls=':')
label(a,257,61,'A bound of one leaves',6.15,slate)
label(a,257,51,'the comparison open.',6.15,slate)
save(f,10)

