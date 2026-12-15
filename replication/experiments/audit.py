"""Secondary audit of three-day randomized app assignments. See audit_README.md."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import io
import itertools
from pathlib import Path
import urllib.request
import warnings
import numpy as np

URL = "https://osf.io/download/mtcfa/"
DIGEST = "d7abef054a6734a6c1deec561ef5a015d3378f9030ec777c34c7e7f8395be73c"
B = 9999
SEED = 314159


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(source):
    import rdata
    if source is None:
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
    else:
        raw = source.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "Dataset version mismatch. Check OSF file mtcfa.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor for R class .*", category=UserWarning)
        frame = rdata.read_rds(io.BytesIO(raw), default_encoding="utf-8", force_default_encoding=True)
    cols = ["ID", "days_since_download", "subversion", "treatment", "prob_A", "prob_B", "primary_outcome"]
    frame = frame[cols].sort_values(cols[:2])
    require(not frame.isna().any().any(), "Missing values")
    require(frame.ID.nunique() == 349 and len(frame) == 10470, "Unexpected cohort")
    require(not frame.duplicated(cols[:2]).any(), "Duplicated participant day")
    require(np.all(frame.groupby("ID", observed=True).size().to_numpy() == 30), "Unexpected cluster size")
    days = frame.days_since_download.to_numpy().reshape(-1, 30)
    require(np.all(days == np.arange(1, 31)), "Unordered days")
    a = frame.subversion.to_numpy().astype(str)
    y = frame.primary_outcome.to_numpy(dtype=float)
    require(set(np.unique(y)) == {0, 1} and set(a) == {"X", "Y", "Z"}, "Unexpected trial coding")
    require(np.array_equal(frame.treatment.to_numpy(dtype=float), (a != "Z").astype(int)), "Treatment mismatch")
    require(np.allclose(frame.prob_A.to_numpy(dtype=float), np.where(a != "Z", .6, .4)), "Pooled assignment mismatch")
    require(np.allclose(frame.prob_B.to_numpy(dtype=float), np.where(a != "Z", .3, .4)), "Assignment mismatch")
    return a.reshape(-1, 30), y.reshape(-1, 30)


def analyse(a, y, resamples=B):
    n = len(a)
    require(a.shape == y.shape == (n, 30), "Expected 30 days per person")
    observed = a.reshape(n, 10, 3)
    terminal = y.reshape(n, 10, 3)[:, :, -1]
    scores, support = {}, []
    for bits in itertools.product((0, 1), repeat=3):
        label = "".join(map(str, bits))
        path = np.where(np.array(bits) == 1, "Y", "Z")
        pi = float(np.prod(np.where(path == "Y", .3, .4)))
        hit = (observed == path).all(axis=2)
        # Windows containing X contribute zero. All ten windows remain in the denominator.
        scores[label] = (hit * terminal).mean(axis=1)/pi
        support.append(dict(path=label, probability=pi, matches=int(hit.sum()),
                            people_matched=int(hit.any(axis=1).sum()), opens_final=int(terminal[hit].sum())))
    baseline = scores["000"]
    b = (scores["010"] + scores["100"])/2
    c, d = scores["001"], scores["111"]
    proxy, direct = b + c - 2*baseline, d - baseline
    contrasts = {
        "proxy_minus_direct": proxy-direct,
        "proxy": proxy,
        "direct": direct,
        "first_order": 2*b + c - 3*baseline,
        "last_only": c - baseline,
        "010_minus_100": scores["010"]-scores["100"],
        "110_minus_b": scores["110"]-b,
        "011_minus_111": scores["011"]-d,
        "101_minus_111": scores["101"]-d,
        "I3": d - (scores["011"] + scores["101"] + scores["110"])
              + (c + scores["010"] + scores["100"]) - baseline,
        **{"path_"+label: value for label, value in scores.items()},
    }
    # The Note 5 decomposition is a linear identity on scores, including every bootstrap sample.
    pieces = ("I3", "110_minus_b", "011_minus_111", "101_minus_111")
    require(np.allclose(contrasts["proxy_minus_direct"], sum(contrasts[k] for k in pieces),
                        atol=1e-12, rtol=1e-12), "Diagnostic decomposition failed")
    matrix = np.column_stack(list(contrasts.values()))
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=resamples)
    lo, hi = np.quantile(draws @ matrix/n, [.025, .975], axis=0, method="linear")
    out = [dict(label=key, estimate=float(t), lo=float(l), hi=float(h))
           for key, t, l, h in zip(contrasts, matrix.mean(axis=0), lo, hi)]
    return out, support


def smoke():
    # Ten synthetic participants each have all eight paths plus two X windows.
    paths = list(itertools.product("ZY", repeat=3)) + [("X","X","X")]*2
    a = np.tile(np.array(paths).reshape(1, 30), (10, 1))
    y = np.ones_like(a, dtype=float)
    y[:, 2::3] = 0
    y[:5, 2] = 1
    y[5:, 5] = 1
    out, support = analyse(a, y, 39)
    values = {row["label"]: row["estimate"] for row in out}
    aa, cc = .5/(10*.4**3), .5/(10*.4**2*.3)
    require(len(out) == 18 and len(support) == 8, "Schema")
    require(all(r["matches"] == 10 and r["people_matched"] == 10 for r in support), "Support")
    require(np.isclose(values["proxy_minus_direct"], cc-aa), "Paired difference")
    require(np.isclose(values["first_order"], cc-3*aa), "First-order identity")
    require(np.isclose(values["I3"], cc-aa), "Third-order identity")
    require(values["path_001"] > 1 and values["path_111"] == 0, "Unclipped HT and terminal day")
    require((out, support) == analyse(a, y, 39), "Bootstrap reproducibility")
    print("Synthetic audit checks passed. No trial records were accessed or estimates saved.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--input", type=Path, help="Path to original Dataset A RDS. Omit to download from OSF.")
    p.add_argument("--out", type=Path, help="New output directory for --run")
    args = p.parse_args()
    if args.smoke:
        if args.input is not None or args.out is not None:
            p.error("Use --smoke alone for the synthetic test.")
        smoke()
        return
    if args.out is None or args.out.exists():
        p.error("--run requires a new output directory specified by --out.")
    results, support = analyse(*load(args.input))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("audit.csv", results), ("support.csv", support)):
        with (args.out/name).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Aggregate audit complete", args.out)


if __name__ == "__main__":
    main()
