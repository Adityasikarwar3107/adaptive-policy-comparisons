"""Exact gate-example audit. Enumerate all signed histories with rational arithmetic."""
from fractions import Fraction as F
from itertools import product
from math import comb

half = F(1,2)

def majority(j,t):
    p = half+t
    return sum(comb(j,h)*p**h*(1-p)**(j-h)*(1 if 2*h<j else half)
               for h in range(j//2+1))

def check(n,rho,t):
    mass = [F(0),F(0)]
    bayes = F(0)
    for path in product((-1,0,1), repeat=n):
        # Collapse the ancillary fair reward at a closed gate (label zero).
        probs = []
        for i,s in enumerate((1,-1)):
            pr = F(1)
            for vote in path:
                pr *= (1-rho) if vote==0 else rho*(half+s*vote*t)
            score = s*sum(path)
            mass[i] += pr*(1 if score<0 else half if score==0 else 0)
            probs.append(pr)
        bayes += min(probs)*half
    mix = sum(comb(n,j)*rho**j*(1-rho)**(n-j)*majority(j,t) for j in range(n+1))
    if mass != [mix,mix] or bayes != mix:
        raise ArithmeticError((n,rho,t,mass,bayes,mix))
    if n==2 and majority(2,rho*t)-mix != rho*(1-rho)*t:
        raise ArithmeticError('Two-episode gate identity')

if __name__=='__main__':
    count = 0
    for n,rho,t in product(range(1,7),(F(1,4),half,F(2,3),F(1)),(F(0),F(1,40),F(1,8))):
        check(n,rho,t)
        count+=1
    print('PASS |',count,'exact gate comparisons across all label and vote histories')

