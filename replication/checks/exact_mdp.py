"""Finite-sample optimal experimental design in known stochastic MDPs.

Python 3.10+, standard library. Run: python exact_mdp.py --out results
Integer Bellman and count-enumeration solvers. No trajectory sampling.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from fractions import Fraction as F
from pathlib import Path

Q, L, J = 12, 48, 3
SIGNALS = [(5, 4), (3, 2), (2, 1)]
FAMILIES = ['simplex', 'tradeoff']
PLANS = list(itertools.product([0, 1], repeat=3))
SEED = 140725
METHODS = ('adaptive', 'fixed', 'myopic', 'affinity', 'single', 'open_adaptive', 'open_fixed')


def require(test, detail):
    if not test:
        raise ArithmeticError(detail)


def generate(family, index):
    """Sign-independent transition tree. Every terminal row is reachable."""
    rng = random.Random(SEED + 1000000 * FAMILIES.index(family) + index)
    q = [rng.randint(3, 9) for _ in range(2)]
    w = []
    for a in range(2):
        w.append([])
        for s in range(2):
            if family == 'simplex':
                weights = []
                for b in range(2):
                    cuts = [0] + sorted(rng.sample(range(1, L), J)) + [L]
                    weights.append([y-x for x, y in zip(cuts, cuts[1:])])
            elif family == 'tradeoff':
                # Frequent weak information against infrequent strong information.
                h = rng.randint(28, 42)
                rare = rng.randint(10, 25)
                weights = [[L-h-2, h, 1, 1], [L-rare-2, 1, 1, rare]]
                if rng.randrange(2):
                    weights.reverse()
            else:
                raise ValueError(family)
            w[a].append(weights)
    return {'family': family, 'index': index, 'q': q, 'w': w}


def rows(env, plan):
    a, b0, b1 = plan
    z, w = env['q'][a], env['w'][a]
    d = tuple((Q-z)*w[0][b0][j] + z*w[1][b1][j] for j in range(J+1))
    require(sum(d) == Q*L and min(d) > 0, 'row masses')
    return d


def coefficients(env, u, v, cap):
    plans = [p for p in PLANS if p[0]+max(p[1:]) <= cap]
    denom = [u**(2*j)+v**(2*j) for j in range(J+1)]
    c = math.lcm(*denom)
    def kernel(p):
        return tuple(count*(c//denom[j])*(u*v)**j
                     for j, count in enumerate(rows(env, p)))
    def mean_num(p):
        return sum(count*(c//denom[j])*u**(2*j)
                   for j, count in enumerate(rows(env, p)))
    return (plans, [kernel(p) for p in plans], c*Q*L,
            mean_num(PLANS[-1])-mean_num(PLANS[0]))


def transition(k, f):
    # One tilted update on an even continuation function, counting row 0 twice.
    a, b, c, d = k
    a *= 2
    return [a*f[s] + b*(f[abs(s-1)]+f[s+1]) + c*(f[abs(s-2)]+f[s+2])
            + d*(f[abs(s-3)]+f[s+3]) for s in range(len(f)-3)]


def solve(env, u, v, cap, nmax):
    plans, kernels, D, gap = coefficients(env, u, v, cap)
    ix = range(len(plans))
    open_ix = [i for i in ix if plans[i][1] == plans[i][2]]
    affinity = [2*sum(k) for k in kernels]
    best = min(ix, key=affinity.__getitem__)
    scale = u**(J*nmax)
    terminal = [u**(J*nmax-s)*v**s for s in range(J*nmax+1)]
    opt = greedy = opened = terminal
    one = [transition(k, terminal) for k in kernels]
    myopic = [min(ix, key=lambda i: (one[i][s], affinity[i], i))
              for s in range(len(one[0]))]
    record = [None]
    for n in range(1, nmax+1):
        steps = [transition(k, opt) for k in kernels]
        opt = list(map(min, zip(*steps)))
        opened = list(map(min, zip(*(transition(kernels[i], opened) for i in open_ix))))
        picks = [transition(k, greedy) for k in kernels]
        greedy = [picks[myopic[s]][s] for s in range(len(opt))]
        denom = 2*D**n*scale
        record.append(dict(n=n, denominator=denom, adaptive=opt[0], myopic=greedy[0],
                           open_adaptive=opened[0], single=denom, fixed=denom,
                           open_fixed=denom, affinity=denom,
                           adaptive_first=[i for i in ix if steps[i][0] == opt[0]],
                           affinity_plan=best, min_affinity=F(affinity[best], D),
                           n_affinity_ties=affinity.count(affinity[best]),
                           gap=F(gap, D), n_multisets=math.comb(n+len(plans)-1, n)))

    # Incremental products commute. Each path visits one multiset once.
    visited = [0]*(nmax+1)
    def products(f, seq, start, is_open):
        n = len(seq)+1
        row = record[n]
        for i in range(start, len(plans)):
            new = transition(kernels[i], f)
            visited[n] += 1
            e = new[0]
            seq2 = seq+(i,)
            open2 = is_open and i in open_ix
            if e < row['fixed']:
                row['fixed'], row['fixed_plans'] = e, seq2
            if open2 and e < row['open_fixed']:
                row['open_fixed'] = e
            if i == seq2[0]:
                row['single'] = min(row['single'], e)
                if i == best:
                    row['affinity'] = e
            if n < nmax:
                products(new, seq2, i, open2)
    products(terminal, (), 0, True)
    for r in record[1:]:
        require(visited[r['n']] == r['n_multisets'], 'missing allocation')
        require(0 < r['adaptive'] <= r['fixed'] <= r['single'] <= r['affinity']
                <= r['denominator']//2, 'allocation dominance')
        require(r['adaptive'] <= r['open_adaptive'] <= r['open_fixed']
                and r['fixed'] <= r['open_fixed'] and r['adaptive'] <= r['myopic'],
                'feedback dominance')
        if r['n'] == 1:
            require(r['adaptive'] == r['fixed'] == r['myopic'], 'one episode')
    return record[1:]


def crosscheck(env, u, v, cap, data):
    """Independent two-episode enumeration of every prefix, row and bit."""
    law = []
    for a, b0, b1 in PLANS:
        if a+max(b0, b1) > cap:
            continue
        outcomes = []
        for s, b in enumerate((b0, b1)):
            prob = env['q'][a] if s else Q-env['q'][a]
            for j, weight in enumerate(env['w'][a][s][b]):
                w = F(prob*weight, Q*L)
                p = F(u**(2*j), u**(2*j)+v**(2*j))
                outcomes.extend([(w*p, w*(1-p)), (w*(1-p), w*p)])
        law.append(outcomes)
    def after(p, q, e):
        return sum(min(p*a, q*b) for a, b in e)
    ad = min(sum(min(after(p, q, b) for b in law) for p, q in a) for a in law)/2
    fixed = min(sum(after(p, q, b) for p, q in a) for a in law for b in law)/2
    r = data[1]
    require(ad == F(r['adaptive'], r['denominator']) and
            fixed == F(r['fixed'], r['denominator']), 'raw likelihood crosscheck')


def summarize(group):
    def rate(a, b):
        return sum(r[a] < r[b] for r in group)
    rel = [1-r['adaptive']/r['fixed'] for r in group]
    loss = [(r['fixed']-r['adaptive'])/r['denominator'] for r in group]
    return dict(environments=len(group), strict_vs_fixed=rate('adaptive', 'fixed'),
                strict_vs_myopic=rate('adaptive', 'myopic'),
                strict_vs_open=rate('adaptive', 'open_adaptive'),
                fixed_mix_beats_single=rate('fixed', 'single'),
                tied_affinity=sum(r['n_affinity_ties']>1 for r in group),
                mean_absolute_gain=statistics.mean(loss),
                median_relative_gain=statistics.median(rel),
                mean_relative_gain=statistics.mean(rel), max_relative_gain=max(rel),
                **{f'mean_{m}': statistics.mean(r[m]/r['denominator'] for r in group)
                   for m in METHODS})


def output_row(r):
    info = {k: v for k, v in r.items() if k not in METHODS}
    for m in METHODS:
        info[m+'_num'] = r[m]
        info[m] = r[m]/r['denominator']
    info['relative_gain'] = 1-r['adaptive']/r['fixed']
    info['strict'] = int(r['adaptive'] < r['fixed'])
    return info


def table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, size=32, smoke=False):
    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if smoke:
        size = 2
    if not (1 <= size <= 1000000):
        raise ValueError(size)
    cases = [generate(family, i) for family in FAMILIES for i in range(size)]
    limits = {1: 4, 2: 4} if smoke else {1: 12, 2: 8}
    spec = dict(seed=SEED, Q=Q, L=L, J=J, signals=SIGNALS, max_horizon=limits,
                plans={cap: [p for p in PLANS if p[0]+max(p[1:]) <= cap] for cap in limits},
                cases=cases)
    (out/'design.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    groups, results, checks, ties = {}, [], 0, []
    for c, env in enumerate(cases):
        for u, v in SIGNALS:
            previous = None
            for cap, nmax in limits.items():
                data = solve(env, u, v, cap, nmax)
                if env['index'] == 0:
                    crosscheck(env, u, v, cap, data)
                    checks += 1
                if previous is not None:
                    for p, r in zip(previous, data):
                        for m in ('fixed', 'adaptive', 'single', 'open_fixed', 'open_adaptive'):
                            require(p[m]*r['denominator'] >= r[m]*p['denominator'], 'cap monotonicity')
                previous = data
                key = dict(family=env['family'], index=env['index'], u=u, v=v, cap=cap)
                if data[0]['gap'] == 0:
                    ties.append(key)
                    continue  # policy ranking is undefined
                for r in data:
                    group = (env['family'], u, v, cap, r['n'])
                    groups.setdefault(group, []).append(r)
                    results.append({**key, **output_row(r)})
        if (c+1) % 8 == 0:
            print(f'MDP trees {c+1}/{len(cases)} ({time.monotonic()-t0:.1f}s)', flush=True)
    summary = [dict(family=f, u=u, v=v, cap=cap, n=n, **summarize(g))
               for (f, u, v, cap, n), g in sorted(groups.items())]
    table(out/'risks.csv', results)
    table(out/'summary.csv', summary)
    report = dict(cases=len(cases), risk_rows=len(results), exact_tie_exclusions=ties,
                  raw_likelihood_checks=checks, elapsed_s=round(time.monotonic()-t0, 3),
                  sha256={p: hashlib.sha256((out/p).read_bytes()).hexdigest()
                          for p in ['design.json', 'summary.csv', 'risks.csv']})
    (out/'checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', default='mdp_results')
    cli.add_argument('--size', type=int, default=32)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    run(args.out, args.size, args.smoke)

