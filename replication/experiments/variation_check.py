"""Independent verification of the bounded-downward-variation formula.

Run with Python, NumPy and SciPy. No fitted models, random draws or outcome data.
The direct linear programme uses probabilities p, downward slacks and an
absolute-value epigraph. The exact check uses a rational primal witness and
a binary-chain dual computed by dynamic programming, without the LP solver.
"""
from fractions import Fraction as Q
from math import comb

import numpy as np
from scipy.optimize import linprog


def weights(M):
    """Signed coefficients of the prefix operator, without orienting by r."""
    return [(-1) ** (M - j) * comb(M, j) for j in range(M + 1)]


def direct_lp(M, r, v):
    """Minimize the absolute operator directly under the variation constraint."""
    # Variables p[0:M+1], downward slacks d[r:M] and absolute residual t.
    n = M + 1 + (M - r) + 1
    A = np.zeros((M - r + 3, n))
    b = np.zeros(len(A))
    for i, j in enumerate(range(r, M)):
        A[i, j] = 1
        A[i, j + 1] = -1
        A[i, M + 1 + i] = -1
    A[-3, M + 1:-1] = 1
    b[-3] = float(v)
    A[-2, :M + 1] = weights(M)
    A[-1, :M + 1] = -A[-2, :M + 1]
    A[-2:, -1] = -1
    bounds = [(0, 0)] * r + [(1, 1)] + [(0, 1)] * (M - r - 1) + [(1, 1)]
    bounds.extend([(0, None)] * (M - r + 1))
    c = np.zeros(n)
    c[-1] = 1
    result = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if not result.success:
        raise RuntimeError((M, r, v, result.message))
    p = result.x[:M + 1]
    actual = abs(np.dot(weights(M), p))
    if (abs(actual - result.fun) > 1e-7 or
            np.maximum(0., p[r:-1] - p[r+1:]).sum() > float(v) + 1e-8):
        raise ArithmeticError(("LP solution residual", M, r, v, result.fun, actual))
    return result.fun


def binary_penalty(M, r, price):
    """Exact maximum reward minus a price for each excursion of q = 1-p.

    For every threshold in (0,1), binary thresholding of q gives a chain
    starting and ending at zero. Averaging its reward over thresholds recovers
    the fractional reward. The same integral of the number of 0-to-1 changes
    is the sum of positive increments in q. Thus this binary optimum is also
    an upper bound on the penalized reward of every fractional chain.
    """
    signed = weights(M)
    orientation = (-1) ** (M - r)
    # Entries are best reward ending in bit 0 or 1. At r, only 0 is possible.
    off, on = 0, None
    for j in range(r+1, M):
        w = orientation * signed[j]
        stay_off = off if on is None else max(off, on)
        start = off - price
        stay_on = start if on is None else max(start, on)
        off, on = stay_off, stay_on + w
    # Return to zero at M is free.
    return off if on is None else max(off, on)


def exact_check(M, r, v):
    base = comb(M - 1, r - 1)
    ranked = sorted(((comb(M, j), j) for j in range(r+2, M, 2)), reverse=True)
    capacity = sum((w * min(Q(1), max(Q(0), v-i))
                    for i, (w, _) in enumerate(ranked)), Q(0))
    prediction = max(Q(0), base - capacity)

    # Construct a feasible rational witness. Stop at zero residual, even if
    # there is unused budget, as the primal objective is an absolute value.
    p = [Q(int(j >= r)) for j in range(M+1)]
    remaining, residual = v, Q(base)
    for w, j in ranked:
        drop = min(Q(1), remaining, residual / w)
        p[j] -= drop
        remaining -= drop
        residual -= w * drop
    variation = sum(max(Q(0), p[j] - p[j+1]) for j in range(r, M))
    operator = sum(c * p_i for c, p_i in zip(weights(M), p))
    if not (all(0 <= x <= 1 for x in p) and all(x == 0 for x in p[:r])
            and p[r] == p[M] == 1 and variation <= v
            and abs(operator) == prediction):
        raise ArithmeticError(("invalid primal witness", M, r, v))

    # A dual certificate for the maximum possible decrease of the oriented
    # operator, independently allowing arbitrary contiguous runs. This DP
    # has no assumption that optimal drops are isolated.
    j0 = int(v)
    price = ranked[j0][0] if j0 < len(ranked) else 0
    dual = binary_penalty(M, r, price) + price * v
    if dual != capacity:
        raise ArithmeticError(("invalid dual certificate", M, r, v, dual, capacity))
    return prediction


def main():
    count = zeros = 0
    worst = 0.
    location = None
    for M in range(2, 17):
        for r in range(1, M):
            # Keep the two labelled controls v=2 and v=M even when M=2.
            for v in map(Q, [0, "1/4", "1/2", 1, "3/2", 2, M]):
                exact = exact_check(M, r, v)
                result = direct_lp(M, r, v)
                error = abs(result - float(exact))
                if error > 1e-7:
                    raise ArithmeticError(("LP mismatch", M, r, v, result, exact))
                if error > worst:
                    worst, location = error, (M, r, str(v))
                count += 1
                zeros += int(exact == 0)
    print(f"PASS | {count} LP comparisons ({count-1} distinct parameter triples), "
          f"{count} exact primal and dual checks, {zeros} zero residuals.")
    suffix = "" if location is None else f" at {location}"
    print(f"Maximum absolute LP discrepancy {worst:.12g}{suffix}.")


if __name__ == "__main__":
    main()
