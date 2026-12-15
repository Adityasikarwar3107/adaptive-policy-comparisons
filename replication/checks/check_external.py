"""Independent checks of the extracted margins, contrasts and joint box."""
import numpy as np
from scipy.stats import beta
import external as e

n, x = e.TABLE.T
p = x / n

# Karlan and List (2007) Tables 2A and 2B, Panel A, response rates.
assert round(298/16687, 3) == .018
assert round(x.sum()/n.sum(), 3) == .022
for axis, expected in enumerate([[.021,.023,.023], [.022]*4, [.021,.022,.023]]):
    m, g = e.TABLE.reshape(3,4,3,2).sum(axis=tuple(j for j in range(3) if j != axis)).T
    np.testing.assert_array_equal(np.round(g/m, 3), expected)

# Check recurrence against a different implementation of the exact limits.
lo, hi = e.cp_bounds(n, x)
np.testing.assert_allclose(lo, beta.ppf(.05/72, x, n-x+1), atol=1e-12, rtol=0)
np.testing.assert_allclose(hi, beta.ppf(1-.05/72, x+1, n-x), atol=1e-12, rtol=0)

# Compare coefficients with direct 3D array slicing and all axis rotations.
for pairs in e.CUBES:
    block = p.reshape(3,4,3)[np.ix_(*(np.array(pair)-1 for pair in pairs))]
    for privilege in (0, 1, 2):
        W = e.coefficients(pairs, privilege)
        a, c, y, yz, x1, xz, xy, d = np.moveaxis(block, privilege, -1).ravel()
        b = (x1+y)/2
        values = dict(proxy=b+c-2*a, first_order=x1+y+c-3*a,
                      last_only=c-a, no_change=0, direct=d-a,
                      I3=d-yz-xz-xy+x1+y+c-a)
        for m in e.METHODS:
            values[m+"_minus_direct"] = values[m]-(d-a)
        for name, estimate in values.items():
            np.testing.assert_allclose(estimate, W[name] @ p, atol=1e-15, rtol=0)
        # The masked scores can change d, I3 and residuals but never predictions.
        audit = sum((np.abs(W[k]) for k in e.METHODS)) == 0
        changed = p.copy()
        changed[audit] = 1-p[audit]
        for name in e.METHODS:
            assert W[name] @ p == W[name] @ changed
        assert W["direct"] @ p != W["direct"] @ changed

print("Passed published margins, 72 CP endpoints and 162 mask/axis checks.")

