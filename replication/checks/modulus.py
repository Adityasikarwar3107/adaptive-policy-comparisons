"""V4 Note 9. Deterministic finite-horizon composite comparison on the A^n scale."""
import argparse
import csv
import hashlib
import json
import math
import platform
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.special import betainc, gammaln

A, X0, TAU, W = .8, .3, .1, .09
H0 = math.log(2.)
CURVES = ("linear", "sqrt", "quarter", "log")
MUL_N = (.008, .025, .05, .09)
MUL_D = (.20, .35, .50, .75, 1.)
MUL_F = (.04, .10, .18, .30)
MUL_K = (.25, .50, .80, 1.20)


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def omega(name, tau):
    t = np.asarray(tau, dtype=float) / TAU
    if name == "log":
        with np.errstate(divide="ignore"):
            return W * 2 / (2 - np.log(t))
    return W * t ** {"linear": 1., "sqrt": .5, "quarter": .25}[name]


def balance(n, curve):
    lo, hi = 0., n * TAU**2
    check(hi**2 * W >= 1., "root outside interval")
    for _ in range(80):
        b = (lo + hi) / 2
        if b*b*omega(curve, math.sqrt(b/n)) < 1:
            lo = b
        else:
            hi = b
    return hi


def cdf(n, k, p):
    """Binomial P(L<=k), with broadcasting and integer endpoints."""
    k = np.asarray(k, dtype=np.int64)
    if n == 0:
        return (k >= 0) * np.ones_like(p, dtype=float)
    h = np.clip(k, 0, n-1)
    return np.where(k < 0, 0., np.where(k >= n, 1., betainc(n-h, h+1, 1-p)))


@lru_cache(maxsize=48)
def stops(m):
    """Terminal mass of a fair random walk under the exact reference stopping rule.

    The boundary beyond J is tested on every backward step. A stopped path at j
    contributes half the fair probability of absolute score j (also at j=0).
    """
    J = 128
    payoff = np.exp2(-np.arange(J+1, dtype=float))
    v = payoff.copy()
    stop = np.ones((m+1, J+1), dtype=bool)
    for left in range(1, m+1):
        mv = np.empty_like(v)
        mv[0] = v[1]
        mv[1:-1] = (v[:-2] + v[2:]) / 2
        mv[-1] = 1.25 * payoff[-1]
        stop[left] = mv >= payoff
        check(stop[left, -2], "increase stopping grid")
        v = np.minimum(mv, payoff)
    law = np.zeros(J+1)
    law[0] = 1.
    rows = []
    for t in range(m+1):
        mask = stop[m-t]
        rows.extend((t, j, law[j]/2) for j in np.flatnonzero(mask & (law > 0)))
        law[mask] = 0
        z = np.zeros_like(law)
        z[1:] += law[:-1]/2
        z[:-1] += law[1:]/2
        z[1] += law[0]/2
        law = z
    t, j, weights = np.asarray(rows).T
    check(abs(weights.sum() - .5) < 1.e-12, "terminal mass")
    check(np.isclose(weights @ np.exp2(-j), v[0]/2, rtol=1.e-10, atol=0), "backward vs forward")
    return t, j, np.log(weights)


def pilot(n, m, d):
    """Risk / A^n at a weak-row shift tau and N shift x. Upper branch ignores weak bits."""
    r = n-m
    high = math.ceil(r*(.5+d))
    low = r-high
    check(low >= 0 and high-low > 1, "empty pilot branch")
    t, j, logmass = stops(m)
    def risk(tau, x):
        q = .5 + np.asarray(tau)
        neg = cdf(r, low, q)
        amb = cdf(r, high-1, q) - neg
        check(np.min(amb) >= -1.e-13, "negative probability")
        x = np.asarray(x)[..., None]
        logratio = .5*np.log1p(-4*x*x)-math.log(A)
        cont = np.sum(np.exp(logmass + logratio*t - np.arctanh(2*x)*j), axis=-1)
        return neg + np.maximum(amb, 0)*cont
    return risk


def fixed(n, m, M):
    """Weighted noisy and weak votes, M:1 in integer units. Perfect flags dominate."""
    r = n-m
    i = np.arange(m+1)
    logc = gammaln(m+1) - gammaln(i+1) - gammaln(m-i+1) - m*math.log(A)
    boundary = r-M*(2*i-m)
    def risk(tau, x):
        q = .5 + np.asarray(tau)[..., None]
        p = .5 + np.asarray(x)[..., None]
        # Half of probability on tied scores. Both CDF calls are needed if even.
        loss = .5*(cdf(r, boundary//2, q)+cdf(r, (boundary-1)//2, q))
        return np.sum(np.exp(logc + i*np.log(p) + (m-i)*np.log1p(-p))*loss, axis=-1)
    return risk


def grid(n):
    return np.unique(np.r_[0., TAU, np.geomspace(.0001/math.sqrt(n), TAU, 64),
                           np.linspace(0., min(TAU, 6/math.sqrt(n)), 34)])


def tune(n, curve, b, mode):
    """Coarse rule selection uses a fixed, fully specified theoretical class only."""
    d, w = math.sqrt(b/n), float(omega(curve, n**-.5))
    ts = grid(n)
    x = X0 - omega(curve, ts)
    scores = []
    tried = set()
    for a, c in product(*( (MUL_N, MUL_D) if mode == "adaptive" else (MUL_F, MUL_K) )):
        if mode == "adaptive":
            m = max(1, math.floor(a*b**3))
            p = d*c
            fn = pilot
        else:
            m = max(1, math.floor(a/w))
            p = max(1, round(H0*math.sqrt(n)/c))
            fn = fixed
        if (m,p) in tried:
            continue
        # Keep even the crude worst possible scaled N contribution inside float64.
        check(m*(-math.log(A)) < 660., "reduce maximum n before changing sweep")
        tried.add((m,p))
        loss = fn(n,m,p)(ts,x)
        check(np.all(np.isfinite(loss)) and np.all(loss >= 0), "coarse loss")
        scores.append((float(max(loss)),m,p))
    _,m,p = min(scores)
    return fn(n,m,p), m, p, scores


def bracket(n,curve,fn,rtol=.002):
    """Interval upper envelope uses the weakest x and the weakest tau in each bin."""
    ts = grid(n)
    l,r = ts[:-1], ts[1:]
    point = fn(ts, X0-omega(curve,ts))
    idx = int(np.argmax(point))
    lower, tau_at_lower = float(point[idx]), float(ts[idx])
    retired = 0.
    evals = len(ts)
    for _ in range(64):
        ub = fn(l, X0-omega(curve,r))
        evals += len(l)
        check(np.isfinite(ub).all() and lower>0, "invalid finite envelope")
        upper = max(retired,float(np.max(ub)))
        check(upper+1.e-10*max(1.,lower)>=lower, "interval lost witness")
        if upper <= lower*(1+rtol):
            return lower,max(lower,upper),tau_at_lower,evals
        keep = ub > lower*(1+rtol)
        if np.any(~keep):
            retired = max(retired,float(max(ub[~keep])))
        l,r = l[keep],r[keep]
        mid = .5*(l+r)
        witness = fn(mid,X0-omega(curve,mid))
        evals += len(mid)
        idx = int(np.argmax(witness))
        if witness[idx] > lower:
            lower,tau_at_lower = float(witness[idx]),float(mid[idx])
        l,r = np.r_[l,mid],np.r_[mid,r]
    raise ArithmeticError("interval refinement exhausted")


def fixed_lower(n,curve):
    """Common-pair lower bound even for mixtures of fixed schedules."""
    tau = np.r_[0., np.geomspace(1.e-7, min(2., TAU*math.sqrt(n)), 256)/math.sqrt(n)]
    x = X0-omega(curve,tau)
    logre = .5*np.log1p(-4*tau*tau)
    rate = np.maximum(.5*np.log1p(-4*x*x)-math.log(A)-logre,0)
    m = np.clip(.5/np.maximum(rate,1.e-30)-1,0,n)
    val = -math.log(2)+n*logre-np.arctanh(2*tau)*math.sqrt(n)+m*rate-.5*np.log(2*(m+1))
    i = int(np.argmax(val))
    return math.exp(val[i]),float(tau[i])


def atom_pair(n,tau,x,all_counts=False):
    """Common pair, retaining central N atoms. Conditional Jensen on the E score."""
    logre=.5*math.log1p(-4*tau*tau)
    rate=.5*math.log1p(-4*x*x)-math.log(A)-logre
    check(rate>0, "pair requires positive relative affinity surplus")
    # For each parity and retained j, the mass ratio p_{m+2}(j)/p_m(j) is
    # (m+1)(m+2)/((m+2)^2-j^2) >= (m+1)/(m+2). The Jensen factor
    # also increases. Search both parities through the turning point.
    end=n if all_counts else min(n,math.ceil(1/math.expm1(2*rate))+2)
    m=np.arange(end+1)
    h=m[:,None]
    j=2*np.arange(16)[None,:]+h%2
    logp=(gammaln(h+1)-gammaln((h+j)/2+1)-gammaln((h-j)/2+1)-h*H0)
    magnitude=np.sqrt((j*math.atanh(2*x))**2+(n-h)*math.atanh(2*tau)**2)
    v=.5*np.exp(n*logre+m*rate)*np.sum(np.exp(logp-magnitude)*(1.+(j>0)),axis=1)
    check(np.all(np.isfinite(v)) and np.all(v>0), "invalid central mass")
    k=int(np.argmin(v))
    return float(v[k]),k,end


def atom_lower(n,curve):
    # A single common pair applies to every randomized mixture of fixed designs.
    candidates=[]
    for tau in np.geomspace(.05,.8,49)/math.sqrt(n):
        val,k,end=atom_pair(n,tau,X0-omega(curve,tau))
        candidates.append((val,float(tau),k,end))
    return max(candidates)


def adaptive_lower(n,curve):
    """A finite cosine comparison for every adaptive experiment."""
    tau = np.r_[0.,np.geomspace(1.e-6/math.sqrt(n),TAU,256)][:,None]
    x = X0-omega(curve,tau)
    w = np.geomspace(1., 4*n**(1/3), 512)[None,:]
    k = math.pi/(2*w)
    an = .5*np.log1p(-4*x*x)-math.log(A)+np.log(np.cos(k*np.arctanh(2*x)))
    ae = .5*np.log1p(-4*tau*tau)+np.log(np.cos(k*np.arctanh(2*tau)))
    vals = -math.log(2)-w+n*np.minimum(an,ae)
    i,j = np.unravel_index(np.argmax(vals),vals.shape)
    return math.exp(vals[i,j]),float(tau[i,0]),float(w[0,j])


def brute(n,m,d,M,tau,x):
    """Independent binary-tree check. A reveal branches into zero loss immediately."""
    r = n-m
    p = .5+x
    q = .5+tau
    def vote(s):
        return (s<0)+.5*(s==0)
    fixed_error = 0.
    for bits in product((-1,1),repeat=n):
        prob = math.prod((p if u==1 else 1-p) for u in bits[:m])
        prob *= math.prod((q if u==1 else 1-q) for u in bits[m:])
        fixed_error += A**r*prob*vote(M*sum(bits[:m])+sum(bits[m:]))
    from functools import lru_cache as cache
    @cache(None)
    def v(k,s):
        if not k:
            return 2.**(-abs(s))
        return min(2.**(-abs(s)), (v(k-1,s+1)+v(k-1,s-1))/2)
    def walk(k,s):
        if not k or v(k,s)==2.**(-abs(s)):
            return A**k*vote(s)
        return p*walk(k-1,s+1)+(1-p)*walk(k-1,s-1)
    adaptive_error = 0.
    for bits in product((-1,1),repeat=r):
        prob = math.prod((q if u==1 else 1-q) for u in bits)
        loss = A**m*vote(sum(bits)) if abs(sum(bits)) >= 2*d*r else walk(m,0)
        adaptive_error += A**r*prob*loss
    return fixed_error/A**n,adaptive_error/A**n


def smoke():
    count = 0
    for n,m in [(7,3),(9,4),(10,6)]:
        for d,M,tau,x in product((.16,.27),(1,3),(0.,.03,.09),(.211,.27,.3)):
            a,b = brute(n,m,d,M,tau,x)
            check(abs(a-fixed(n,m,M)(tau,x))<1.e-12,"fixed enumeration")
            check(abs(b-pilot(n,m,d)(tau,x))<1.e-12,"pilot enumeration")
            count += 1
    for n,tau,x in product((7,10,18),(.03,.09),(.211,.27,.3)):
        val,m,_=atom_pair(n,tau,x)
        check(abs(val-atom_pair(n,tau,x,True)[0])<1.e-12,"parity cutoff")
        # Bayes error at the minimizing count, directly in the two product laws.
        risk=0.
        for i,k in product(range(m+1),range(n-m+1)):
            def prob(s):
                p=.5+s*x
                q=.5+s*tau
                return p**i*(1-p)**(m-i)*q**k*(1-q)**(n-m-k)
            risk+=math.comb(m,i)*math.comb(n-m,k)*min(prob(1),prob(-1))
        check(val<=.5*risk/A**m+1.e-12,"Jensen exceeds exact Bayes error")
    return count


def solve(n,curve):
    b = balance(n,curve)
    basic_lb,basic_t = fixed_lower(n,curve)
    fix_lb,fix_t,atom_m,cut = atom_lower(n,curve)
    check(fix_lb>=basic_lb,"central mass bound weaker than baseline on this grid")
    ad_lb,ad_t,ad_w = adaptive_lower(n,curve)
    rec = dict(n=n,curve=curve,B=b,w=float(omega(curve,n**-.5)),fixed_lb=fix_lb,
               fixed_lower_tau=fix_t,adaptive_lb=ad_lb,adaptive_lower_tau=ad_t,
               fixed_central_argmin=atom_m,fixed_central_scan_end=cut,
               fixed_crude_lb=basic_lb,fixed_crude_tau=basic_t,
               adaptive_cosine_radius=ad_w)
    all_scores=[]
    for mode in ("adaptive","fixed"):
        fn,m,p,scores=tune(n,curve,b,mode)
        lo,hi,tau,evals=bracket(n,curve,fn)
        for val,mm,pp in scores:
            all_scores.append(dict(n=n,curve=curve,design=mode,m=mm,parameter=pp,
                                   sampled_max=val,selected=(m==mm and pp==p)))
        rec.update({mode+"_"+k:v for k,v in dict(m=m,parameter=p,witness=lo,
                   witness_tau=tau,ub=hi,evaluations=evals).items()})
        check(rec[mode+"_lb"]<=hi+1.e-10,"lower exceeds feasible upper")
    rec["guaranteed_ratio_lower"]=max(1.,fix_lb/rec["adaptive_ub"])
    rec["ratio_upper"]=rec["fixed_ub"]/ad_lb
    rec["fixed_ub_over_adaptive_ub"]=rec["fixed_ub"]/rec["adaptive_ub"]
    rec["log_A_to_n"]=n*math.log(A)
    return rec,all_scores


def save(path,rows):
    with path.open('x',newline='',encoding='utf8') as out:
        wr=csv.DictWriter(out,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--run",action="store_true")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    tests=smoke()
    print("PASS",tests,"pairs of exact finite tree comparisons",flush=True)
    if args.smoke:
        for c in CURVES: solve(4096,c)
        print("PASS continuum brackets for each curve at n=4096")
        return
    if args.out is None or args.out.exists(): ap.error("use --run --out NEW_DIRECTORY")
    rows=[]; scores=[]
    for c in CURVES:
        for k in range(12,25,2):
            r,s=solve(2**k,c)
            rows.append(r);scores.extend(s)
            print(c,r["n"],"minimax fixed/adaptive lower %.4f"%r["guaranteed_ratio_lower"],
                  "selected-rule ratio %.4f"%r["fixed_ub_over_adaptive_ub"],flush=True)
    out=args.out
    out.mkdir(parents=True)
    save(out/'modulus_bounds.csv',rows)
    save(out/'modulus_rule_grid.csv',scores)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    info=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              mode="deterministic",comparison_pairs=tests,A=A,t0=X0,tau0=TAU,omega_at_endpoint=W,
              script_sha256=sha(Path(__file__)),csv_sha256={z.name:sha(z) for z in out.glob("*.csv")})
    (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding="utf8")
    print("PASS",len(rows),"finite-horizon cases,",len(scores),"candidate schedules")


if __name__=="__main__":
    main()
