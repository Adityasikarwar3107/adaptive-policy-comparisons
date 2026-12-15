"""Karlan–List randomized mailing: masked factorial policy-comparison audit.

CPU only. The default analysis uses published-study aggregate sufficient
statistics. --verify-source repeats the extraction in memory from a pinned
public copy and checks equality before analysis. See README.md for scope.
"""
import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
import csv
import hashlib
import io
import itertools
import json
import platform
import urllib.request
from pathlib import Path

import numpy as np

DOI = "https://doi.org/10.1257/aer.97.5.1774"
DATA = "https://doi.org/10.7910/DVN/27853"
URL = ("https://raw.githubusercontent.com/rsm-kvootla/ABTest-DonationStrategy-KarlanList/"
       "c0e2e8211a57d18239c7017dd57f7f57ef73becd/karlan_list_2007.dta")
SHA256 = "7d13b9c4394c567a663c9eed27e1212204b65fe284f64edc772d7f61bdb330b5"
SEED = 793747
NAMES = ("ratio", "cap", "example")
LEVELS = (("1:1", "2:1", "3:1"), ("25000", "50000", "100000", "unstated"),
          ("1.00x", "1.25x", "1.50x"))
CODES = tuple(itertools.product(range(1, 4), range(1, 5), range(1, 4)))
# (mailings, gifts). Sorted (ratio, size, ask), treatment == 1.
# Adapted from Karlan & List, AER 2007. Source, rights and caveats in README.
TABLE = np.array([
    (928,18), (929,12), (927,19), (929,15), (928,24), (925,22),
    (929,17), (926,29), (928,15), (929,20), (927,18), (928,22),
    (927,22), (929,18), (929,23), (925,16), (928,21), (928,25),
    (927,16), (928,23), (928,22), (929,25), (928,26), (928,15),
    (927,23), (928,20), (926,25), (927,20), (927,23), (928,21),
    (929,26), (927,17), (928,19), (928,18), (928,16), (926,25)
], dtype=np.int64)
PRIMARY = ((1, 3), (1, 3), (1, 3))
CUBES = tuple(itertools.product(*(itertools.combinations(range(1, len(x)+1), 2)
                                  for x in LEVELS)))
METHODS = ("proxy", "first_order", "last_only", "no_change")


def check(test, message):
    if not test:
        raise ValueError(message)


def verify(path):
    import pandas as pd
    if path:
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            raw = response.read()
    check(hashlib.sha256(raw).hexdigest() == SHA256, "Unrecognized Stata file")
    cols = ["treatment", "ratio", "size", "ask", "gave"]
    f = pd.read_stata(io.BytesIO(raw), columns=cols, convert_categoricals=False)
    check(len(f) == 50083 and not f[cols].isna().any().any(), "Incomplete study")
    check(set(f.gave) == set(f.treatment) == {0, 1}, "Nonbinary code")
    ctrl = f.loc[f.treatment == 0]
    check(len(ctrl) == 16687 and ctrl.gave.sum() == 298, "Unexpected control")
    observed = f.loc[f.treatment == 1].groupby(cols[1:4], sort=True)["gave"].agg(["size", "sum"])
    check(tuple(observed.index) == CODES and np.array_equal(observed.to_numpy(), TABLE),
          "Cell counts differ from the archived extraction")


def cp_bounds(n, x, family_alpha=.05):
    """Equal-tailed Clopper-Pearson box, Bonferroni over all 36 rates.

    Vectorized binomial cdf by recurrence. Valid numerical range verified for
    these cells (n <= 929, x <= 29). No optimizer or SciPy required.
    """
    tail = family_alpha / (2 * len(x))
    check(np.all((n >= 925) & (n <= 929) & (x >= 1) & (x <= 29)), "Outside CP solver range")

    def invert(k, target):
        left, right = np.zeros(len(x)), np.full(len(x), .2)
        for _ in range(55):
            p = (left + right) / 2
            term = (1 - p)**n
            cdf = term.copy()
            for j in range(1, int(k.max()) + 1):
                term = term * ((n - j + 1) / j) * (p / (1 - p))
                cdf += np.where(j <= k, term, 0.0)
            left, right = np.where(cdf > target, p, left), np.where(cdf > target, right, p)
        check(np.all((left > 0) & (right < .2)), "CP inversion out of bracket")
        return (left + right) / 2
    return invert(x-1, 1-tail), invert(x, tail)


def coefficients(cube, last):
    # "last" denotes the privileged coordinate in the V3 proxy. These
    # simultaneous treatments have no temporal ordering.
    order = [j for j in range(3) if j != last] + [last]
    paths = {}
    for bits in itertools.product((0, 1), repeat=3):
        code = [None] * 3
        for j, bit in zip(order, bits):
            code[j] = cube[j][bit]
        w = np.zeros(36)
        w[CODES.index(tuple(code))] = 1
        paths["".join(map(str, bits))] = w
    a, x, y, c = (paths[k] for k in ("000", "100", "010", "001"))
    b = (x+y)/2
    # Build every prediction only from the baseline and the three singletons.
    predictors = dict(proxy=b+c-2*a, first_order=x+y+c-3*a,
                      last_only=c-a, no_change=np.zeros(36))
    allowed = (a+x+y+c) > 0
    for w in predictors.values():
        check(np.all(w[~allowed] == 0) and w.sum() == 0, "Prediction leaks an audit cell")
    # Audit. All identities and error contrasts are tested as coefficients,
    # so they hold on the observed means and every possible resample.
    d = paths["111"]
    direct = d-a
    E = {key+"_minus_direct": v-direct for key, v in predictors.items()}
    diag = {"010_minus_100": y-x, "110_minus_b": paths["110"]-b,
            "011_minus_111": paths["011"]-d, "101_minus_111": paths["101"]-d,
            "I3": d-paths["011"]-paths["101"]-paths["110"]+x+y+c-a}
    check(np.array_equal(sum(list(diag.values())[1:]), E["proxy_minus_direct"]),
          "V3 discrepancy identity failed")
    return {**predictors, "direct": direct, **E, **diag}


def labels(cube, last):
    return dict(cube_id=CUBES.index(cube)+1, privileged=NAMES[last],
                primary=int(cube == PRIMARY and last == 2),
                **{k+suffix: axis[pair[b]-1] for k, axis, pair in zip(NAMES, LEVELS, cube)
                   for b, suffix in enumerate(("_0", "_1"))})


def write_table(out, name, records):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        w.writerows(records)


def run(out, mode, source_checked):
    n, x = TABLE.T
    check((int(n.sum()), int(x.sum())) == (33396, 736), "Unexpected study totals")
    check(len(CUBES) == 54 and len(set(CUBES)) == 54, "Invalid cube enumeration")
    p = x/n
    v = p*(1-p)/(n-1)  # unbiased rate variance, conditional independent binomial arms
    lower, upper = cp_bounds(n, x)
    check(np.all((lower < p) & (p < upper)), "Malformed joint rates")
    B = {"smoke": 199, "production": 19999}[mode]
    # One column per physical arm, shared by the overlapping masks.
    draws = np.random.default_rng(SEED).binomial(n, p, size=(B, 36))/n
    cells = [dict(**{k: axis[j-1] for k,axis,j in zip(NAMES,LEVELS,code)},
                  n=int(n[i]), gifts=int(x[i]), response=p[i],
                  simultaneous_lo=lower[i], simultaneous_hi=upper[i])
             for i, code in enumerate(CODES)]
    contrasts, risks, primary = [], [], []
    for last in (2, 0, 1):
        by_cube = [coefficients(cube, last) for cube in CUBES]
        for label in by_cube[0]:
            W = np.stack([c[label] for c in by_cube])
            est = W @ p
            variance = W**2 @ v
            low = np.maximum(W, 0) @ lower + np.minimum(W, 0) @ upper
            high = np.maximum(W, 0) @ upper + np.minimum(W, 0) @ lower
            # Conservative bounds on true equal-weight squared discrepancy.
            min_sq = np.maximum(np.maximum(low, -high), 0)**2
            max_sq = np.maximum(low**2, high**2)
            check(np.all((low <= est) & (est <= high)), "Contrast bounds failed")
            lo, hi = np.quantile(draws @ W.T, [.025, .975], axis=0)
            for j, cube in enumerate(CUBES):
                record = dict(**labels(cube, last), contrast=label, estimate=est[j],
                              se=np.sqrt(variance[j]), pointwise_lo=lo[j], pointwise_hi=hi[j],
                              simultaneous_lo=low[j], simultaneous_hi=high[j])
                contrasts.append(record)
                if record["primary"]:
                    primary.append(record)
            if label.endswith("_minus_direct"):
                risks.append(dict(privileged=NAMES[last], method=label.split("_minus_direct")[0],
                                  n_overlapping_cubes=len(CUBES),
                                  observed_mae=np.mean(abs(est)),
                                  observed_mse=np.mean(est**2),
                                  estimated_noise_mse=np.mean(variance),
                                  corrected_mse=np.mean(est**2-variance),
                                  simultaneous_mse_lo=np.mean(min_sq),
                                  simultaneous_mse_hi=np.mean(max_sq),
                                  simultaneous_exclusions=int(np.sum((low > 0) | (high < 0)))))
    check(len(primary) == 14 and len(contrasts) == 2268 and len(risks) == 12,
          "Incomplete output")
    for method in ("first_order", "no_change"):
        values = [r["corrected_mse"] for r in risks if r["method"] == method]
        check(np.ptp(values) < 1e-14, "Permutation-invariant comparator changed")
    out.mkdir(parents=True, exist_ok=False)
    for name, items in [("arms", cells), ("primary", primary), ("contrasts", contrasts), ("risk", risks)]:
        write_table(out, name+".csv", items)
    manifest = dict(mode=mode, seed=SEED, bootstrap_replicates=B, source=URL, sha256=SHA256,
                    source_reverified_this_run=source_checked, publication=DOI, author_archive=DATA,
                    raw_records_written=False, included=33396, excluded_control=16687,
                    table_sha256=hashlib.sha256(TABLE.astype("<i8").tobytes()).hexdigest(),
                    numpy=np.__version__, python=platform.python_version(),
                    scope="Simultaneous factorial diagnostic only. No temporal or MDP identification.",
                    intervals="Pointwise percentile bootstrap and Bonferroni Clopper-Pearson box projection. Independent binomial arm model.",
                    flags="Exploratory. Overlapping masks. Negative noise-corrected estimates are possible.",
                    units="Probability contrasts, squared probability for MSE.",
                    outputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.csv"))})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("Karlan-List", mode, "passed", len(CUBES), "overlapping cubes,", B, "resamples.", out)
    print(json.dumps(next(row for row in primary if row["contrast"]=="proxy_minus_direct")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "production"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--verify-source", action="store_true", help="Re-extract in memory (requires pandas)")
    parser.add_argument("--input", type=Path, help="Verify a local copy of pinned Stata file instead of downloading")
    args = parser.parse_args()
    checked = args.verify_source or args.input is not None
    if checked:
        verify(args.input)
    run(args.out, args.mode, checked)

