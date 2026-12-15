"""Deterministic fixed design benchmark for both GPU experiments. See PROTOCOL.md for alias control."""
import argparse,math,time,csv,json,hashlib,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from v4_bellman import plan,schedule

def optimal(c,n,scale=1):
    h,L,p1,p2=c['h'],c['L'],c['p1'],c['p2']
    first=c['family']=='A'
    assert (first and L%2==0 and p1==1) or (not first and p1<.5)
    assert p2<.5
    # On |S|<P/2, periodization adds at most 2 exp(-h P/2)/(1-exp(-h P)).
    # The complementary event has probability <= 2 exp(-s) by Bernstein.
    s=44.
    b=max(1,L)*s/3
    radius=b+math.sqrt(b*b+2*n*s*max(p1,L*L*p2))
    P=scale*4*math.ceil(max(radius,s/h)/2)
    angle=np.arange(P//(4 if first else 2)+1)*((2*math.pi)/P)
    co=np.cos(angle)
    sh,ch=math.sinh(h),math.cosh(h)
    weight=sh/(ch-co)*(2/P)
    weight[[0,-1]]*=.5
    if first:
        # Fold the negative half of cos(theta), using L even. Keep k parity separate.
        co[-1]=0.
        odd=weight*(2*co/(ch+co))
        even=weight*(2*ch/(ch+co))
        log1=np.log(np.maximum(co,1e-300))
        log1[-1]=-1e40
        weights=[even,odd]
        step=2
    else:
        # Nonnegative symbols: the identity action cannot improve a fixed schedule.
        log1=np.log1p(p1*(co-1))
        weights=[weight]
        step=1
    log2=np.log1p(p2*(np.cos(L*angle)-1))
    a=math.log(c['a1']/c['A'])
    b=math.log(c['a2']/c['A'])
    @lru_cache(None)
    def value(k):
        expect=(weights[k%step]*np.exp(k*log1+(n-k)*log2)).sum()
        assert 0<expect<=1+1e-7
        return math.log(expect)+a*k+b*(n-k)
    candidates=[]
    # Integral of nonnegative exponentials in k, hence convex log per parity.
    for j in range(step):
        low,high=0,(n-j)//step
        while low<high:
            m=(low+high)//2
            k=step*m+j
            if value(k)<=value(k+step):high=m
            else:low=m+1
        best=step*low+j
        candidates.append((value(best),best))
    z,k=min(candidates)
    return dict(k=k,log_fixed=z,log_all_1=value(n),log_all_2=value(0),P=P)

def direct(c,n):
    """Independent enumeration of all fixed counts using ordinary outcome distributions."""
    laws=[]
    for i,k in [(1,1),(2,c['L'])]:
        q=c['q'+str(i)]
        # Shared observations under positive world. Perfect revelations lead to zero loss.
        d=np.zeros(2*k+1)
        d[k]=1-q
        if k:
            u=1/(1+math.exp(2*k*c['h']))
            d[0]=q*u
            d[-1]=q*(1-u)
        laws.append(d)
    if c['family']=='B':laws.append(np.array([c['A']]))
    out=[]
    for k in range(n+1):
        for j in (range(n-k+1) if len(laws)==3 else [n-k]):
            d=np.ones(1)
            for law,count in zip(laws,[k,j,n-j-k]):
                for _ in range(count):d=np.convolve(d,law)
            mid=len(d)//2
            out.append(math.log((2*d[:mid].sum()+d[mid])/c['A']**n))
    return min(out)

def run(path,smoke):
    path.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    sizes={'A':0,'B':0}
    small=0
    double=0
    err=0.
    err2=0.
    with (path/'fixed.csv').open('w',newline='') as f:
        w=None
        # Complete the two core panels before supplemental sweeps.
        for main in [True,False]:
            for fam in 'AB':
                panels=plan(fam,False)
                _,worlds,nmax=panels[-2 if main else -1]
                if smoke:worlds=worlds[::max(1,len(worlds)//6)][:6]
                levels=schedule(nmax) if not smoke else [1,2,7,9,128,16000,nmax]
                for i,c in enumerate(worlds):
                    for n in levels:
                        d=optimal(c,n)
                        if n in (1,2,7,9) and (main or i%100==0 or smoke):
                            exact=direct(c,n)
                            err=max(err,abs(d['log_fixed']-exact))
                            if err>2e-10:raise ArithmeticError((c,n,d,exact))
                            small+=1
                        if n in (128,16000,nmax) and (main or i%16==0 or smoke):
                            alt=optimal(c,n,2)
                            err2=max(err2,abs(d['log_fixed']-alt['log_fixed']))
                            if err2>1e-7:raise ArithmeticError((c,n,d,alt))
                            double+=1
                        row={**{k:c[k] for k in ['family','h','L','setting','A']},'n':n,**d}
                        if w is None:
                            w=csv.DictWriter(f,fieldnames=list(row))
                            w.writeheader()
                        w.writerow(row)
                        sizes[fam]+=1
                    if i%100==0:
                        print(fam,'core' if main else 'sweep',i,len(worlds),sizes,round(time.monotonic()-t,1),flush=True)
                        f.flush()
    result=dict(rows=sizes,smoke=smoke,checks=small,max_direct_log_difference=err,
                refinements=double,max_double_log_difference=err2,numpy=np.__version__,python=sys.version,
                sha256=hashlib.sha256((path/'fixed.csv').read_bytes()).hexdigest(),seconds=time.monotonic()-t)
    (path/'report.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    opts=p.parse_args()
    run(opts.out,opts.smoke)

