"""Independent numerical checks of Notes 7 to 9. No trial data or Monte Carlo."""
from pathlib import Path
import sys, math, csv
from scipy.optimize import minimize, LinearConstraint, brentq
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'author'))
from frontiers import frontier, cost

def full_program(g,t,beta):
    # Variables are centred a,b,c,d, largest ordinary and exceptional magnitudes.
    # Use the full interval for the interaction when there is no separation.
    rows=[];bounds=[]
    def add(row,lo,hi):
        rows.append(row);bounds.append((lo,hi))
    R=g-4*t if t>0 else 2.
    add([-1,0,0,1,0,0],g,math.inf)
    if R>1e-14:add([1,-1,-1,1,0,0],-R,R)
    for lim,n in [(4,3),(5,4)]:
        for i in range(n):
            for s in [-1,1]:
                row=[0]*6;row[i]=s;row[lim]=-1
                add(row,-math.inf,0.)
    cons=[LinearConstraint(np.asarray(rows),*zip(*bounds))]
    if R<=1e-14:cons.append(LinearConstraint([[1,-1,-1,1,0,0]],0,0))
    def obj(z):
        return (1-beta)*cost(z[-2])+beta*cost(z[-1])
    def grad(z):
        return [0]*4+[(1-beta)*4*z[-2]/(1-4*z[-2]**2),beta*4*z[-1]/(1-4*z[-1]**2)]
    z=[-g/2,0,0,g/2,g/2+.01,g/2+.01]
    ans=minimize(obj,z,jac=grad,constraints=cons,bounds=[(-.5,.5)]*4+[(0,.49999)]*2,
                 method='SLSQP',options={'ftol':1e-12,'maxiter':500})
    if not ans.success:raise ArithmeticError(ans.message)
    return ans.fun

def budget():
    errors=[]
    for g in [.10,.25,.30,.45]:
        for frac in [0,.1,.4,.75,1]:
            for beta in [0,.005,.01,.04,.10,.15,.23,.35,.45,.5,.7,.95,1]:
                t=frac*g/4
                u,scalar=frontier(g,t,beta)
                full=full_program(g,t,beta)
                if abs(full-scalar)>2e-8:raise ArithmeticError((g,t,beta,u,scalar,full))
                errors.append(abs(scalar-full))
    print('PASS |',len(errors),'six-variable vs scalar budget optima. Maximum error %.3g'%max(errors))

def cosine_shell():
    # One-step inequality with a noisy increment, a zero increment and a
    # strictly suboptimal increment. Check the C1 join and recurrence.
    H=1.2; L=4; b=8.; sig=math.log(2)**2; a=1-1/(1+L-H)
    def wave(B):
        z=B-L
        return brentq(lambda k:k*math.tan(k*z)-1/(1+L),0,(math.pi/2-1e-9)/z,xtol=1e-15)
    def G(B,x):
        k=wave(B);r=np.abs(x);z=B-L
        return np.where(r<=z,math.exp(-B)*(1+L)*np.cos(k*r)/math.cos(k*z),
                        np.where(r<B,math.exp(-B)*(1+B-r),np.exp(-r)))
    for j in range(100):
        k=wave(b)
        nxt=b-math.log1p(-k*k*sig/2)/a
        x=np.linspace(0,b+2,1501)
        target=G(nxt,x)
        for h,c in [(0,1),(math.log(2),1),(1.2,1.2)]:
            rhs=c*(G(b,x+h)+G(b,x-h))/2
            if np.max(target/rhs)>1+1e-10:raise ArithmeticError((j,h,np.max(target/rhs)))
        b=nxt
    print('PASS | 450300 one-step barrier inequalities on a finite grid')

def balance():
    for n in [10**3,10**6,10**9]:
        for gamma in [.2,.4,.6,.8,1.]:
            b=n**(gamma/(4+gamma)); d=math.sqrt(b/n)
            if not math.isclose(b*b*d**gamma,1,abs_tol=1e-11):raise ArithmeticError('balance')
    print('PASS | 15 composite scale identities')

def fixed():
    from adaptive_check import fixed_walk,stop
    with (root/'source_data/fig9.csv').open() as file:
        records=list(csv.DictReader(file))
    for m in range(1,81):
        r=records[m-1]
        if not math.isclose(float(r['scaled_adaptive']),float(stop(m,0)),rel_tol=1.e-12):raise ArithmeticError(m)
        best=min(fixed_walk(k) for k in range(m+1))
        if not math.isclose(float(r['scaled_best_fixed']),float(best),rel_tol=1.e-12):raise ArithmeticError(m)
    print('PASS | 80 pairs of displayed recursions against exact rational values')
if __name__=='__main__':
    budget();cosine_shell();balance();fixed()

