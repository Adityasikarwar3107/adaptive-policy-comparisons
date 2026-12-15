"""Test the common minimizer condition directly from stored transition tables."""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import argparse
import csv
import json


def run(out):
    out = Path(out)
    spec = json.loads((out/'design.json').read_text())
    trees = {(x['family'], x['index']): x for x in spec['cases']}
    Q, L, J = (spec[k] for k in ['Q','L','J'])
    @lru_cache(None)
    def criterion(family, index, u, v, cap):
        tree = trees[family, index]
        plans = spec['plans'][str(cap)]
        common = set(range(len(plans)))
        odds = F(u, v)**2
        for s in range(J):
            scores = []
            for a,b0,b1 in plans:
                ns = tree['q'][a]
                counts = [(Q-ns)*i+ns*j for i,j in
                          zip(tree['w'][a][0][b0], tree['w'][a][1][b1])]
                if min(counts)<=0 or sum(counts)!=Q*L:
                    raise ValueError('common support violated')
                scores.append(sum(counts[j]*(odds**j-odds**s)/(1+odds**j)
                                  for j in range(s+1,J+1)))
            common &= {i for i,x in enumerate(scores) if x==max(scores)}
        return tuple(sorted(common))
    total, strict = 0, 0
    with (out/'risks.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            args = [int(row[k]) for k in ('index','u','v','cap')]
            common = criterion(row['family'], *args)
            predicted = int(row['n'])>=2 and not common
            observed = int(row['adaptive_num']) < int(row['fixed_num'])
            if observed != predicted:
                raise ArithmeticError(row)
            total += 1
            strict += observed
    if total == 0:
        raise ValueError('no records')
    result = dict(conditions=criterion.cache_info().currsize,
                  rows=total, strict=strict, disagreements=0)
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', default='mdp_results')
    run(cli.parse_args().out)

