"""Deterministic checks of algebra and feasibility; Python 3.10+, no data or GPU."""
from math import comb
from fractions import Fraction as Q
from itertools import product
def coefficient(M,r):
    N=comb(M,r)
    return max(0,N-sum(comb(M,i) for i in range(r+1,M+1,2))+int((M-r)%2==0))
def interval(M,r):
    v=[(-1)**(M-i)*comb(M,i) for i in range(M+1)]
    lo=hi=1+v[r]
    for a in v[r+1:-1]:
        lo+=min(0,a)
        hi+=max(0,a)
    D=max(0,lo,-hi)
    lam=Q(min(hi,max(0,lo))-lo,hi-lo) if hi>lo else Q(0)
    p=[0]*r+[1]+[lam if a>0 else 1-lam for a in v[r+1:-1]]+[1]
    assert abs(sum(x*y for x,y in zip(v,p)))==D
    return D,p
def outcome(path,p,rows):
    a,b,c,d=rows
    z=p[sum(path[:-1])]
    return z*(d if path[-1] else b)+(1-z)*(c if path[-1] else a)
def check_world(M,r,p,D):
    H=M+1
    g=Q(1,10);half=Q(1,2)
    for eta in [Q(0),Q(1,200),Q(3,500)]:
        R=min(g,2**H*eta/D) if D else g
        t=(g-R)/4
        for s in [-1,1]:
            a=half-s*t;b=c=half+s*t;d=half+s*(3*t+R)
            assert 0<=min(a,b,c,d)<=max(a,b,c,d)<=1
            assert b+c-2*a==s*4*t and d-a==s*g and d-c-b+a==s*R
            assert (1-a)/2+(b+c)/4==half+s*t
            alt=Q(0)
            for path in product([0,1],repeat=H):
                y=outcome(path,p,(a,b,c,d))
                alt+=(-1)**(H-sum(path))*y
                if sum(path)<=r:
                    assert y in (a,b,c)
                    assert not(path[-1] and p[sum(path[:-1])])
            assert abs(alt)==D*R and abs(alt)<=2**H*eta
def verify():
    counts=worlds=0
    for M in range(2,101):
        for r in range(1,M):
            D,p=interval(M,r)
            assert D==coefficient(M,r)
            fixed=abs(sum((-1)**(M-i)*comb(M,i) for i in range(r,M+1)))
            assert fixed==comb(M-1,r-1) and 0<=D<=fixed
            counts+=1
            if M<=9:
                for v,z in [(p,D),([0]*r+[1]*(M-r+1),fixed)]:
                    check_world(M,r,v,z)
                    worlds+=6
    assert coefficient(7,4)==13 and coefficient(5,2)==0
    print('PASS |',counts,'onset/horizon pairs;',worlds,'hard worlds by complete path enumeration')
if __name__=='__main__':verify()
