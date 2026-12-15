"""Finite-n audit of V3 Theorem 4. Python 3.10+, NumPy, SciPy.
Run: python budget.py --out results [--smoke]. No network, GPU or simulation.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, logsumexp, xlogy

LN2 = math.log(2.0)


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def f(z):
    return -.5*math.log1p(-4*z*z)


def df(z):
    return 4*z/(1-4*z*z)


def h(z):
    return math.atanh(2*z)


def frontier(g, t, n, k):
    beta = k/n
    switch = df(t)/(df(t)+df(g-t))
    if beta == 0 == t:
        u, a, d, regime = 0., .5, 1., 'uninformative'
    elif beta <= switch:
        u = t
        ratio = beta*df(g-u)/((1-beta)*df(u))
        a, d, regime = min(1., (1+ratio)/2), 1., 'three_cell'
    elif beta < .5:
        u = brentq(lambda z: (1-beta)*df(z)-beta*df(g-z), t, g/2, xtol=5e-16)
        a, d, regime = 1., 1., 'endpoints'
    else:
        u = g/2
        a, d, regime = 1., .5/beta, 'saturated'
    E = (1-beta)*f(u)+beta*f(g-u)
    V = (n-k)*u*u+k*(g-u)**2
    return dict(g=g,t=t,R=g-4*t,n=n,k=k,beta=beta,switch=switch,regime=regime,
                u=u,prob_a_ordinary=a,prob_d_exception=d,E=E,V=V,
                log_reference=-n*E-.5*math.log1p(V))


@lru_cache(maxsize=32)
def lattice(n):
    k = np.arange(n+1, dtype=np.float64)
    return k, gammaln(n+1.)-gammaln(k+1.)-gammaln(n-k+1.)


def logpmf(n, p):
    check(-1e-13 <= p <= 1+1e-13, 'invalid probability')
    p = min(1.,max(0.,p))
    k, lc = lattice(n)
    return lc+xlogy(k,p)+xlogy(n-k,1-p)


def conditional(n, m, w, z):
    """Two independent binomials, positive score correct, fair decision ties."""
    if w==0 or not n:
        n, w = 0, 0.
    if z==0 or not m:
        m, z = 0, 0.
    if w==z==0:
        return lambda p,q: -LN2
    if w < z:
        reverse = conditional(m,n,z,w)
        return lambda p,q: reverse(q,p)
    # Divide by w to make score spacing exactly two in the first group.
    y = (2*lattice(m)[0]-m)*(z/w)
    root = (n-y)*.5
    near = np.rint(root)
    tie = ((np.abs(root-near) <= 8e-13+8e-15*np.abs(root)) &
           (near>=0) & (near<=n))
    boundary = np.where(tie, near, np.ceil(root)).astype(np.int64).clip(0,n+1)
    tie_ix = boundary[tie]

    def evaluate(p,q):
        mass = logpmf(n,p)
        cdf = np.empty(n+2)
        cdf[0] = -np.inf
        np.logaddexp.accumulate(mass, out=cdf[1:])
        cost = cdf[boundary]
        cost[tie] = np.logaddexp(cost[tie],mass[tie_ix]-LN2)
        value = float(logsumexp(cost+logpmf(m,q)))
        check(value <= 1e-8 and not math.isnan(value), 'invalid risk')
        return min(0.,value)
    return evaluate


def direct(n,m,w,z,p,q):
    """Independent small-n sum over the full two-dimensional count grid."""
    total = []
    for j in range(n+1):
        for i in range(m+1):
            score = (2*j-n)*w + (2*i-m)*z
            if score>1e-11:
                continue
            mass = (math.comb(n,j)*p**j*(1-p)**(n-j)*
                    math.comb(m,i)*q**i*(1-q)**(m-i))
            total.append(mass*(.5 if abs(score)<=1e-11 else 1.))
    return math.fsum(total)


def assignments(r,x):
    a,b,c,d = x
    pa, pd = r['prob_a_ordinary'], r['prob_d_exception']
    mu = -pa*a+(1-pa)*(b+c)*.5
    nu = pd*d-(1-pd)*a
    return .5+mu, .5+nu


def worlds(r):
    g,t,u,R = (r[k] for k in ('g','t','u','R'))
    y = max(2*t-u,0.)
    hard = (-u,y,y,g-u)
    result = {'hard':hard}
    for delta,label in [(-.065,'shift_down'),(.065,'shift_up')]:
        result[label] = tuple(z+delta for z in hard)
    result['interaction_boundary'] = (-u,2*t-u,2*t-u,g-u)
    result['opposite_interaction'] = (-u,g-u-2*t,g-u-2*t,g-u)
    result['larger_gap'] = (-u-.025, y+.035, y-.035, g-u+.025)
    result['low_baseline'] = (-.42,-.42+2*t,-.42+2*t,g-.42)
    a = .42-g
    result['high_baseline'] = (a,a+2*t,a+2*t,g+a)
    for name,(a,b,c,d) in result.items():
        check(max(abs(z) for z in (a,b,c,d))<=.5 and d-a>=g-1e-13 and
              abs(a+d-b-c)<=R+1e-13, ('outside class',name,r))
    return result


def stress(r, evaluate, points):
    """Numerical lower estimate of the worst risk of the *proposed* design."""
    g,t,u = r['g'],r['t'],r['u']
    def loss(a):
        p,q = assignments(r,(a,a+2*t,a+2*t,a+g))
        return evaluate(p,q)
    if r['k']==0 or r['k']==r['n']:
        return -u,loss(-u),1
    axis = sorted(set(np.linspace(-.5,.5-g,points).tolist()+[-u]))
    vals = [loss(a) for a in axis]
    loc = int(np.argmax(vals))
    best = (vals[loc], axis[loc])
    # Refine the best sampled bracket. This does not certify a global optimum.
    fit = minimize_scalar(lambda a:-loss(a),
                          bounds=(axis[max(0,loc-1)],axis[min(len(axis)-1,loc+1)]),
                          method='bounded',options={'xatol':1e-9})
    if fit.success and -fit.fun>best[0]:
        best = (-float(fit.fun),float(fit.x))
    return best[1],best[0],len(axis)+int(fit.nfev)


def budget_grid(g,t,n):
    switch = n*df(t)/(df(t)+df(g-t))
    budgets = {0,1,3,math.isqrt(n),n//2,(n+1)//2,n}
    budgets.update(int(p*n) for p in (.05,.15,.30,.48,.75))
    budgets.update(math.floor(switch)+d for d in (-1,0,1,2))
    return sorted(k for k in budgets if 0<=k<=n)


def evaluate_cell(r, points, audit):
    n,k,u,g,t = (r[x] for x in ('n','k','u','g','t'))
    m = min(n//2,k)
    h1,h2 = h(u),h(g-u)
    cfg = dict(proposed=(n-k,k,h1,h2),equal_votes=(n-k,k,1.,1.),
               restricted=(n,0,1.,0.),matched_endpoints=(m,m,1.,1.),
               endpoint_means=(n-m,m,float(m),float(n-m)),
               uniform=(n-k,k,1.,1.))
    calculators = {name:conditional(*args) for name,args in cfg.items()}
    risks = []
    for case,x in worlds(r).items():
        a,b,c,d = x
        p,q = assignments(r,x)
        support = ((n-k)*df(u)*(p-.5-u) + k*df(g-u)*(q-.5-g+u))
        check(support>=-1e-9, ('separation',r,case))
        if case=='hard':
            check(((k==n) or abs(p-.5-u)<1e-12) and
                  ((k==0) or abs(q-.5-g+u)<1e-12), 'hard pools')
        probs = dict(proposed=(p,q),equal_votes=(p,q),
                     restricted=(.5+(b+c-2*a)/4,.5),
                     matched_endpoints=(.5-a,.5+d),
                     endpoint_means=(.5-a,.5+d),
                     uniform=(.5+(-a+b+c)/3,.5+d))
        row = dict(g=g,t=t,n=n,k=k,case=case,xa=a,xb=b,xc=c,xd=d,
                   p=p,q=q,support_slack=support)
        for name,fun in calculators.items():
            value = fun(*probs[name])
            row[name+'_log_error'] = value
            row[name+'_error'] = math.exp(value)
            if n<=32:
                alt = direct(*cfg[name],*probs[name])
                audit['direct_checks'] += 1
                audit['max_abs_difference'] = max(audit['max_abs_difference'],abs(alt-math.exp(value)))
                check(abs(alt-math.exp(value))<1e-11,('direct check',name,r,case))
        check(row['proposed_log_error'] <= -n*r['E']+1e-8, 'Chernoff bound')
        risks.append(row)
    hard = risks[0]['proposed_log_error']
    a_star,worst,evals = stress(r,calculators['proposed'],points)
    check(worst >= max(x['proposed_log_error'] for x in risks)-1e-7, 'stress envelope')
    check(worst <= -n*r['E']+1e-8, 'stress Chernoff bound')
    details = dict(**r,hard_log_error=hard,hard_error=math.exp(hard),
                   hard_exponent=-hard/n,hard_ratio=math.exp(hard-r['log_reference']),
                   stress_xa=a_star,stress_log_error=worst,stress_error=math.exp(worst),
                   stress_ratio=math.exp(worst-r['log_reference']),
                   stress_over_hard=math.exp(worst-hard),stress_evals=evals)
    return details,risks


def table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as fp:
        out = csv.DictWriter(fp,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def run(out,smoke=False):
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    audit = dict(direct_checks=0,max_abs_difference=0.,
                 numpy=np.__version__,scipy=scipy.__version__,smoke=smoke)
    grid = [31,32] if smoke else [31,32,128,513,2048,8193]
    points = 17 if smoke else 65
    summary,risks,rare = [],[],[]
    for g in (.1,.3):
        for t in (0.,g/10,g/4):
            for n in grid:
                for k in budget_grid(g,t,n):
                    r,rows = evaluate_cell(frontier(g,t,n,k),points,audit)
                    summary.append(r)
                    risks.extend(rows)
            print('Budget g=%g t=%g | %d cells | %.1fs'%(g,t,len(summary),time.monotonic()-start),flush=True)
        for n in ([64,256] if smoke else [64,256,1024,4096,16384,65536]):
            for k in [3,math.isqrt(n)]:
                r = frontier(g,0.,n,k)
                u = r['u']
                value = conditional(n-k,k,h(u),h(g-u))(.5+u,.5+g-u)
                rare.append(dict(**r,hard_log_error=value,hard_error=math.exp(value),
                                 per_exception=-value/k,limit_for_diverging=f(g),
                                 ratio=math.exp(value-r['log_reference'])))
    paths = ['frontier.csv','comparators.csv','rare.csv']
    for name,rows in zip(paths,[summary,risks,rare]):
        table(out/name,rows)
    audit.update(cells=len(summary),comparisons=len(risks),rare=len(rare),
                 grid_points=points,elapsed_s=round(time.monotonic()-start,3),
                 sha256={p:hashlib.sha256((out/p).read_bytes()).hexdigest() for p in paths})
    (out/'checks.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)
    return audit


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',default='budget_results')
    cli.add_argument('--smoke',action='store_true')
    args = cli.parse_args()
    run(args.out,args.smoke)

