"""Exact audits of two finite controlled sign experiments, with no sampling.

Run with Python 3.10+ using only the standard library. The observation includes
the row identity. Each row contributes the probability of its occurrence and
its Bernoulli success probability in the positive environment. The negative
environment reflects every conditional success probability about one half.

The first calculation works in the original experiment using unnormalized
binary likelihoods. The independent calculation for N/E uses a simple symmetric
random walk with stopping, after factoring out the proposed geometric rate.
Every comparison is rational and raises on disagreement, even under Python -O.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb

HALF = Q(1, 2)


def expect(value, expected, label):
    if value != expected:
        raise ArithmeticError((label, value, expected))


def channel(*rows):
    """Each outcome is one (row, bit) pair, including any null rows."""
    expect(sum(mass for mass, success in rows), 1, "row probability")
    law = []
    for mass, success in rows:
        if not (0 <= mass <= 1 and 0 <= success <= 1):
            raise ValueError("invalid probability")
        law.extend(((mass * success, mass * (1-success)),
                    (mass * (1-success), mass * success)))
    return tuple(law)


def sign_gap(rows0, rows1):
    """Difference of unconditional target means for the positive sign."""
    return sum(p*q for p, q in rows0) - sum(p*q for p, q in rows1)


def recursions(law0, law1):
    """Posterior DP and best fixed allocation. Two actions suffice here."""
    laws = (law0, law1)

    @lru_cache(None)
    def adaptive(n, plus=HALF, minus=HALF):
        if n == 0 or min(plus, minus) == 0:
            return min(plus, minus)
        return min(first(n, a, plus, minus) for a in range(2))

    def first(n, a, plus=HALF, minus=HALF):
        return sum(adaptive(n-1, plus*p, minus*q) for p, q in laws[a])

    @lru_cache(None)
    def fixed(i, j, plus=HALF, minus=HALF):
        # For a product experiment the order of the i+j factors is immaterial.
        if i+j == 0 or min(plus, minus) == 0:
            return min(plus, minus)
        a = 0 if i else 1
        return sum(fixed(i-(1-a), j-a, plus*p, minus*q) for p, q in laws[a])

    return adaptive, fixed, first


def two_resets():
    rows_a = ((Q(3, 4), Q(3, 4)), (Q(1, 4), HALF))
    rows_b = ((Q(1, 4), Q(7, 8)), (Q(3, 4), HALF))
    expect(sign_gap(rows_a, rows_b), Q(3, 32), "A/B policy gap")
    adaptive, fixed, first = recursions(channel(*rows_a), channel(*rows_b))
    allocations = [fixed(2-j, j) for j in range(3)]
    expect(allocations, [Q(17, 64), Q(17, 64), Q(43, 128)], "AA,AB,BB")
    expect(first(2, 0), Q(31, 128), "start A")
    expect(first(2, 1), Q(17, 64), "start B")
    expect(adaptive(2), Q(31, 128), "adaptive")
    expect(min(allocations)-adaptive(2), Q(3, 128), "adaptive advantage")
    print("PASS A/B | AA=AB=17/64, BB=43/128, adaptive=31/128, gain=3/128")


@lru_cache(None)
def stop(k, position):
    """Optimal stopping on an unbiased walk with at most k remaining moves."""
    payoff = Q(1, 2**abs(position))
    if k == 0:
        return payoff
    more = HALF*(stop(k-1, position-1)+stop(k-1, position+1))
    return min(payoff, more)


def fixed_walk(k):
    """Closed finite sum for k noisy observations after removing the affinity."""
    return sum(Q(comb(k, h), 2**(k+abs(2*h-k))) for h in range(k+1))


def noisy_erasure(limit=12):
    noisy = ((Q(1), Q(4, 5)),)
    erasure = ((Q(1, 5), Q(1)), (Q(4, 5), HALF))
    expect(sign_gap(noisy, erasure), Q(1, 5), "N/E policy gap")
    adaptive, fixed, _ = recursions(channel(*noisy), channel(*erasure))
    print("n | adaptive error | best fixed error | optimal N counts | stopping value")
    checked = 0
    for n in range(1, limit+1):
        factor = HALF*Q(4, 5)**n
        optimum = adaptive(n)
        expect(optimum, factor*stop(n, 0), ("stopping identity", n))
        losses = [fixed(k, n-k) for k in range(n+1)]
        for k, v in enumerate(losses):
            expect(v, factor*fixed_walk(k), ("fixed identity", n, k))
            checked += 1
        best = min(losses)
        if optimum > best:
            raise ArithmeticError(("adaptive exceeds fixed", n))
        if n >= 3 and optimum == best:
            raise ArithmeticError(("expected strict improvement", n))
        ks = [k for k, v in enumerate(losses) if v == best]
        print(n, optimum, best, ks, stop(n, 0), sep=" | ")
    print(f"PASS N/E | {limit} optimal stopping comparisons, "
          f"{checked} fixed-allocation comparisons")


if __name__ == "__main__":
    two_resets()
    noisy_erasure()
