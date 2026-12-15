"""Finite-horizon tests of adaptive policy comparison. All probabilities are normalized by 0.5 A**n."""
import math, time, sys, os, json, argparse, csv, itertools, hashlib, platform
from pathlib import Path
import numpy as np
import torch

# The horizon and the assignment order are fixed before running, never chosen by gains.
# A = perfect/noisy reveal, calibration offsets. B = two partially informative actions and optional perfect reveal.
# q_i is the ordinary probability of a flag; p_i is the same probability under the affinity tilt.
def make(family,h,L,d):
    s1=1/math.cosh(h)
    s2=1/math.cosh(h*L) if L else 0.
    if family=='A':
        q1=1.
        q2=(1-s1) if d=='frozen' else (1-s1)*(1+float(d))/(1-s2)
    else:
        q1=float(d)
        q2=q1*(1-s1)/(1-s2)
    a1=1-q1*(1-s1)
    a2=1-q2*(1-s2)
    assert 0<q1<=1 and 0<q2<1
    if family=='B' or d==0.: a2=a1
    a=min(a1,a2)
    p1=q1*s1/a1 if family=='B' else 1.
    p2=q2*s2/a2
    assert 0<=p2<.5 and (family=='A' or 0<p1<.5)
    return dict(family=family,h=h,L=L,setting=str(d),q1=q1,q2=q2,a1=a1,a2=a2,A=a,
                p1=p1,p2=p2,flip2=1/(1+math.exp(2*h*L)) if L else 0.,
                sigma1sq=h*h*p1,sigma2sq=(h*L)**2*p2)

def base(fam):
    hs=[math.log(2),.08,.15,.25,.4,.55,.8,.95]
    if fam=='A':
        for h,L,d in itertools.product(hs,[0,2,4,8,16,32],[0.,-.01,.01,'frozen']):
            if not L and d=='frozen':continue
            yield make(fam,h,L,d)
    else:
        for h,L,q in itertools.product(hs,[2,3,5,9,16,32],[.1,.3,.48]):
            yield make(fam,h,L,q)

def extensions(fam):
    hs=[math.log(2),.08,.15,.25,.4,.55,.8,.95,.10,.12,.18,.22,.3,.35,.45,.5,.6,.65,.75,.85,.9]
    if fam=='A':
        for h,L,d in itertools.product(hs,[0,2,4,6,8,10,12,16,20,24,32,40], [0.,-.1,.1,-.01,.01,-.001,.001,-.0001,.0001,-.00001,.00001,'frozen']):
            if not L and d=='frozen':continue
            yield make(fam,h,L,d)
    else:
        for h,L,q in itertools.product(hs,[2,3,4,5,6,7,8,9,10,12,14,16,18,20,24,28,32,40], [.025,.05,.1,.15,.2,.25,.3,.35,.4,.45,.48]):
            yield make(fam,h,L,q)

def plan(fam,pilot):
    primary=list(base(fam))
    if pilot:return [('timing',primary[:48],8192),('wide',primary[-48:],32768)]
    reserved={str(x) for x in primary}
    extra=[x for x in extensions(fam) if str(x) not in reserved]
    np.random.default_rng(404241).shuffle(extra)
    # Nested emergency milestones keep complete factors before the supplemental sweep.
    return [('core',primary,131072),('long',primary,524288),('sweep',extra,262144),
            ('tail',primary,1048576),('refine',extra,524288),('extreme',primary,2097152),('deep',extra,1048576)]

def schedule(n):
    return sorted({v for i in range(21) for v in (1<<i,3*(1<<i)) if v<=n}|{v for v in [7,8,9,96,16000,n] if v<=n})

def scalar(c,n,policy):
    # Independent recursion on the whole reachable signed lattice. Used only at short horizons.
    length=n*max(1,c['L'])
    j=np.arange(-length,length+1)
    v=np.exp(-abs(j)*c['h'])
    for _ in range(n):
        terms=[]
        for i,k in [(1,1),(2,c['L'])]:
            p=c['p'+str(i)]
            terms.append((1-p)*v*c['a'+str(i)]/c['A']+p*.5*(np.roll(v,k)+np.roll(v,-k))*c['a'+str(i)]/c['A'])
        if c['family']=='B':terms.append(v)
        if policy=='no_reveal':terms=terms[:2]
        if policy=='short_reveal':terms=[terms[0],terms[2]]
        if policy=='long_reveal':terms=terms[1:]
        v=np.minimum.reduce(terms)
    return v[length]

class Budget(Exception):pass

class Experiment:
    def __init__(self,fam,path,device,seconds,pilot):
        self.start=time.monotonic()
        self.deadline=self.start+seconds
        self.out=path
        path.mkdir(parents=True,exist_ok=True)
        self.fam=fam
        self.dev=device
        self.pilot=pilot
        self.nrows=0
        self.chk=0
        self.bad=0
        self.plan=plan(fam,pilot)
        self.config=dict(family=fam,seed=404241,fp='float64',torch=str(torch.__version__),
            numpy=np.__version__,python=sys.version,device=str(device),
            gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
            source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pilot=pilot,seconds=seconds,
            stages=[dict(name=t,worlds=len(c),max_n=n,horizons=schedule(n)) for t,c,n in self.plan])
        (path/'design.json').write_text(json.dumps(self.config,indent=2))
        (path/'assignments.json').write_text(json.dumps({t:c for t,c,n in self.plan},separators=(',',':')))
        self.f=open(path/'bellman.csv','w',newline='')
        self.writer=None
        self.completed=[]
        self.where=None

    def store(self,cs,y,t,n,width,policies):
        for i,c in enumerate(cs):
            for j,policy in enumerate(policies):
                lo,hi=y[j,:,i]
                if not (0<lo<=hi+1e-14 and hi<=1.00000001): raise ArithmeticError((c,n,lo,hi))
                rel=abs(hi-lo)/lo
                if j and y[0,0,i]>hi*(1+1e-8):raise ArithmeticError(('subset dominance',policy,c,n,lo,hi))
                if rel>1e-7:self.bad+=1
                if n in (1,7,9) and t in ('timing','wide','core'):
                    check=scalar(c,n,policy)
                    assert abs(lo-check)<2e-11 and abs(hi-check)<2e-11,(lo,hi,check)
                    self.chk+=1
                row={**c,'stage':t,'policy':policy,'n':n,'width':width,'v_lo':lo,'v_hi':hi,'relative_width':rel,
                     'log_risk_lo':-math.log(2)+n*math.log(c['A'])+math.log(lo),
                     'log_risk_hi':-math.log(2)+n*math.log(c['A'])+math.log(hi)}
                if self.writer is None:
                    self.writer=csv.DictWriter(self.f,fieldnames=list(row))
                    self.writer.writeheader()
                self.writer.writerow(row)
                self.nrows+=1
        self.f.flush()

    @torch.no_grad()
    def batch(self,cs,nmax,t,idx,wide=1.):
        dev=self.dev
        fam=self.fam
        policies=['full'] if fam=='A' else ['full','no_reveal','short_reveal','long_reveal']
        # Nonnegative affine operators preserve order. At least one action has row sum 1
        # in every recursion, so a constant upper ghost value 1 and lower 0 bracket the tail.
        bw=max(max(math.sqrt(c['p1']),c['L']*math.sqrt(c['p2'])) for c in cs)
        width=128*math.ceil(wide*(10*math.sqrt(nmax)*bw+8*max(c['L'] for c in cs)+128)/128)
        nrow=2*len(cs)
        def col(seq,dtype=torch.float64):
            return torch.tensor(list(seq)*2,dtype=dtype,device=dev).reshape(nrow,1)
        h=col(c['h'] for c in cs)
        L=col((c['L'] for c in cs),torch.long)
        k=torch.arange(width,device=dev).reshape(1,-1)
        plus=(k+L).clamp_max_(width)
        minus=(k-L).abs_()
        w1=col(.5*c['p1']*c['a1']/c['A'] for c in cs)
        w2=col(.5*c['p2']*c['a2']/c['A'] for c in cs)
        z1=col((1-c['p1'])*c['a1']/c['A'] for c in cs)
        z2=col((1-c['p2'])*c['a2']/c['A'] for c in cs)
        ghost=torch.zeros((nrow,1),device=dev,dtype=torch.float64)
        ghost[len(cs):]=1.
        v0=torch.exp(-h*k)
        def short(v):
            left=torch.cat((v[:,1:2],v[:,:-1]),1)
            right=torch.cat((v[:,1:],ghost),1)
            if fam=='A':return (left+right).mul_(w1)
            return (left+right).mul_(w1).addcmul_(v,z1)
        def long(v):
            padded=torch.cat((v,ghost),1)
            return torch.gather(padded,1,plus).add_(torch.gather(padded,1,minus)).mul_(w2).addcmul_(v,z2)
        states=[v0]*len(policies)
        stops=set(schedule(nmax))
        for n in range(1,nmax+1):
            v=states[0]
            best=torch.minimum(short(v),long(v))
            if fam=='A':states=[best]
            else:
                _,u,x,y=states
                states=[torch.minimum(best,v),torch.minimum(short(u),long(u)),torch.minimum(short(x),x),torch.minimum(long(y),y)]
            if n in stops:
                values=torch.stack([r[:,0] for r in states]).cpu().numpy().reshape(len(states),2,len(cs))
                self.store(cs,values,t,n,width,policies)
                self.where=dict(stage=t,offset=idx,n=n,width=width,elapsed=round(time.monotonic()-self.start,3))
                if n>=32768 and n&(n-1)==0:print(self.where,flush=True)
            if n%1024==0:
                if dev=='cuda':torch.cuda.synchronize()
                if time.monotonic()>self.deadline:raise Budget()

    def run(self):
        status='failed'
        try:
            for t,cs,n in self.plan:
                size=48 if self.fam=='A' else 32
                if self.pilot:size=48
                for i in range(0,len(cs),size):
                    self.batch(cs[i:i+size],n,t,i)
                    self.completed.append((t,i,len(cs[i:i+size])))
            status='complete'
        except Budget:status='time_budget'
        finally:
            self.f.close()
            summary=dict(status=status,rows=self.nrows,short_recursion_checks=self.chk,wide_rows=self.bad,
                         last=self.where,batches=self.completed,seconds=time.monotonic()-self.start)
            (self.out/'report.json').write_text(json.dumps(summary,indent=2))
            print('Finished',status,self.nrows,self.chk,self.bad,flush=True)
        if not self.chk:raise AssertionError('Missing independent checks')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--family',choices=['A','B'],required=True)
    a.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a.add_argument('--pilot',action='store_true')
    a.add_argument('--seconds',type=int,default=30900)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    if args.device=='cpu':torch.set_num_threads(2)
    obj=Experiment(args.family,args.out,args.device,args.seconds,args.pilot)
    obj.run()

