"""Analytical source values for quantitative figures. No empirical outcomes."""
from fractions import Fraction as Q
from math import comb, sqrt, pi, exp
from pathlib import Path
import csv
from scipy.stats import binom
from figures import best, dist, row

out = Path(__file__).resolve().parents[1]/'source_data'
out.mkdir(exist_ok=True)
def save(name,head,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(head.split())
        w.writerows(rows)

save('fig2','decline p4 p5 p6 p7 L D',[(v,1,1,1-v,1,-20+7*v,20-7*v) for v in (0,.5,1)])
save('fig3ab','j deficit signed_weight',[(j,z,(-1)**(j-6)*comb(13,j) if 6<j<13 else 0)
     for j,z in enumerate([0,.10,.45,.25,.53,.36,.42,0],6)])
save('fig3c','v F_v C',[(v,f,792) for v,f in ((0,0),(792/1287,792),(1,1287),(2,1573),(3,1586))])
save('fig4a','eta_fraction cap3 cap4_fixed cap4_half cap4_free cap5',
     ((i*.009/600,.5,*[binom.cdf(540,1081,.5+max(.10-256*(i*.009/600)/D,0)/4) for D in [20,16.5,13]],
       binom.cdf(540,1081,.55)) for i in range(601)))
save('fig4b','M r v normalized_D',((96,r,i/40,dist(96,r,i/40)/comb(96,r)) for i in range(81) for r in range(28,89)))
def root(v):
    if not v:return ''
    if v<=.5:return .5
    lo,hi=.5,1
    for _ in range(58):
        a=(lo+hi)/2
        q=(1-a)/a
        if a < min(v,1)*q**2+max(0,v-1)*q**4:lo=a
        else:hi=a
    return (lo+hi)/2
save('fig4b_boundary','v limiting_onset',[(i/40,root(i/40)) for i in range(81)])
save('fig5a','M fixed half one unrestricted',((m,*[best(m,v) for v in (0,.5,1,float('inf'))]) for m in range(8,245,2)))
values=[]
for m in (64,256,1024):
    c=row(m-1)
    b=row(m)
    heights=[max(b[r+2:m:2],default=0) for r in range(1,m)]
    for i in range(-10,11,2):
        v=Q(1,2)+Q(i,5*int(sqrt(m)))
        # Exhaust every integer onset with exact rational arithmetic.
        num=[max(0,c[r-1]*v.denominator-heights[r-1]*v.numerator) for r in range(1,m)]
        val=Q(m*max(num),10*2**(m+1)*v.denominator)
        arg=num.index(max(num))+1
        subset=range(m//2-1,min(m-2,m//2+int(5*sqrt(m))))
        ref=.1*m*max((c[r-1]/2**(m+1)-float(v)*(b[r+2]/2**(m+1))) for r in subset)
        if abs(float(val)-ref)>1e-12:raise ArithmeticError((m,v,arg,ref,float(val)))
        values.append((m,i/5,float(v),arg,float(val)))
save('fig5b','M lambda v maximizing_onset scaled_maximum',values)
def lim(lam):
    x=(lam+sqrt(lam*lam+25))/10
    return .05*sqrt(2/pi)*(5*x-lam)*exp(-2*x*x)
save('fig5b_limit','lambda scaled_limit',[(i/100,lim(i/100)) for i in range(-200,201)])
print('PASS | All 33 finite critical-window markers verified over all integer onsets')

