"""Optional finite-horizon Monte Carlo protocol. See README.md in this directory.

Only --run creates production tables. --smoke performs ephemeral software checks.
No fitted models, external data, or pre-computed Monte Carlo error rates are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from statistics import NormalDist

import scipy
from scipy.stats import binom
import torch

G = F(1, 10)
HALF = F(1, 2)
SIZES = (269, 2087, 1143091)
SOURCES = (1729, 2729, 3729, 4729, 5729)
Z = NormalDist().inv_cdf(.975)


def require(criterion, explanation):
    if not criterion:
        raise ValueError(explanation)


@dataclass(frozen=True)
class Cell:
    H: int
    k: int
    family: str
    eta: F
    kind: str = "hard_pair"

    @property
    def name(self):
        return f"{self.kind}_{self.family}_H{self.H}_k{self.k}_eta{float(self.eta):.3f}"


def cells():
    for family in ("restricted", "flexible"):
        for eps in ("0", ".005", ".006"):
            yield Cell(8, 4, family, F(eps))
    yield Cell(6, 2, "flexible", F(0), "cancellation")
    yield Cell(8, 4, "restricted", F(".005"), "misspecified")


def transition(cell: Cell):
    """Least-favourable transition vector, with u fixed to one."""
    H, k, M = cell.H, cell.k, cell.H - 1
    q = [(-1)**(M-i) * math.comb(M, i) for i in range(M+1)]
    if cell.family == "restricted":
        b = [F(0)]*k + [F(1)]*(H-k)
        D = math.comb(H-2, k-1)
    else:
        free = q[k+1:M]
        lo = q[k] + sum(min(0, v) for v in free)
        hi = q[k] + sum(max(0, v) for v in free)
        closest = min(max(-1, lo), hi)
        D = abs(closest + 1)
        lam = F(closest-lo, hi-lo) if hi > lo else F(0)
        b = [F(0)]*k + [F(1)] + [lam if v > 0 else 1-lam for v in free] + [F(1)]
    require(abs(sum(v*x for v, x in zip(q, b))) == D, "transition witness")
    return b, D


def make_world(cell: Cell, sign: int):
    """Construct the preterminal transition law and terminal means in exact arithmetic."""
    H, k, M = cell.H, cell.k, cell.H - 1
    b, D = transition(cell)
    R = min(G, 2**H * cell.eta / D) if D else G
    t = (G - R)/2
    # In the stress case preserve the full sign and deliberately reverse the
    # observed contrast. The nominal rule is still deployed at the claimed eta.
    shift = -t if cell.kind == "misspecified" else t
    a, c = HALF-sign*shift, HALF+sign*shift
    d = a + sign*G
    require(all(0 <= x <= 1 for x in (a, c, d, *b)), "probability bound")
    require(c-a+b[M]*(d-c) == sign*G, "true gap")

    # Independent exhaustive schedule calculation. Count only schedules with
    # positive probability of entering B while applying the final target action.
    m = [F(0)]*(H+1)
    feasible = exposed = 0
    for path in product((0, 1), repeat=H):
        j, z = sum(path[:-1]), path[-1]
        h = j+z
        if h <= k:
            feasible += 1
            exposed += int(z == 1 and b[j] > 0)
        mean = c*(1-b[j]) + d*b[j] if z else a
        m[h] += mean / math.comb(H, h)
    require(exposed == 0, "illegal hidden cell observed")
    interaction = sum((-1)**(H-j)*math.comb(H, j)*v for j, v in enumerate(m))
    attained = abs(interaction)/2**H
    require(attained == abs(d-c)*D/2**H, "finite difference identity")
    require((attained <= cell.eta) == (cell.kind != "misspecified"), "tube membership")
    audit = dict(cell=cell.name, kind=cell.kind, family=cell.family, H=H, k=k,
                 g=float(G), nominal_eta=float(cell.eta), actual_eta=float(attained),
                 in_tube=attained <= cell.eta, sign=sign, D=D, nominal_shift=float(t),
                 directed_shift=float(shift), a=float(a), c=float(c), d=float(d),
                 true_gap=float(m[-1]-m[0]), b_exact=" ".join(map(str, b)),
                 legal_masks=feasible, legal_B_target_masks=exposed)
    return audit


def reference(n, shift):
    """Analytic error of the deployed test, not used by the sampler."""
    p = .5 + shift
    r = binom.cdf((n-1)//2, n, p)
    if n % 2 == 0:
        r += .5*binom.pmf(n//2, n, p)
    return float(r)


def stream_seed(source, cell, sign, n):
    key = f"threshold-v1|{source}|{cell}|{sign}|{n}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**63-1)


def wilson(failures, reps):
    p = failures/reps
    correction = 1 + Z**2/reps
    center = (p + Z**2/(2*reps))/correction
    half = Z*math.sqrt(p*(1-p)/reps + Z**2/(4*reps**2))/correction
    return max(0., center-half), min(1., center+half)


@torch.inference_mode()
def replicate(w, n, source, reps, device):
    # Prefix actions are all zero, so the terminal state is always A. Under
    # independent resets the final arm counts and arm successes are sufficient.
    seed = stream_seed(source, w["cell"], w["sign"], n)
    rng = torch.Generator(device=device).manual_seed(seed)
    total = torch.full((reps,), float(n), device=device, dtype=torch.float64)

    def draw(count, p):
        return torch.binomial(count, torch.full_like(count, p), generator=rng)

    target = draw(total, .5)
    base = total-target
    y1, y0 = draw(target, w["c"]), draw(base, w["a"])
    tie = draw(torch.ones_like(total), .5)*2-1
    # The theorem allows a fair guess at zero separation. Use exactly this
    # fallback and keep the majority-only variant as a separate diagnostic.
    majority = 2*(y1 + base-y0) - total
    control = y1*base - y0*target
    fallback = w["nominal_shift"] == 0

    def loss(score):
        decision = torch.where(score == 0, tie, torch.sign(score))
        return (decision*w["sign"] < 0).to(torch.int64)

    primary = loss(tie if fallback else majority)
    comparator = loss(control)
    valid = ((target >= 0) & (base >= 0) & (target <= total) &
             (y0 >= 0) & (y0 <= base) & (y1 >= 0) & (y1 <= target))
    packed = torch.stack([primary.sum(), comparator.sum(), loss(majority).sum(),
                          (primary != comparator).sum(), (majority == 0).sum(),
                          (control == 0).sum(), ((target == 0) | (base == 0)).sum(),
                          target.sum().to(torch.int64), (~valid).sum()]).cpu().tolist()
    require(packed[-1] == 0, "invalid simulated counts")
    keys = ("errors_rule", "errors_mean", "errors_majority", "discordant",
            "ties_majority", "ties_mean", "empty_arm", "target_uses")
    return dict(cell=w["cell"], n=n, sign=w["sign"], source_seed=source,
                stream_seed=seed, reps=reps, fallback=fallback,
                **dict(zip(keys, packed[:-1])))


def pool(w, n, records):
    def total(key):
        return sum(r[key] for r in records)
    R = total("reps")
    ref = reference(n, w["directed_shift"])
    row = dict(cell=w["cell"], n=n, sign=w["sign"], kind=w["kind"],
               nominal_eta=w["nominal_eta"], in_tube=w["in_tube"], seeds=len(records),
               reps=R, reference=ref, fallback=records[0]["fallback"])
    for label in ("rule", "mean", "majority"):
        count = total("errors_"+label)
        row[label+"_error"] = count/R
        row[label+"_lo"], row[label+"_hi"] = wilson(count, R)
    gap = row["rule_error"]-row["mean_error"]
    # The squared paired loss difference is 1 exactly on discordant trials.
    se = math.sqrt(max(0., total("discordant")/R-gap**2)/(R-1))
    row.update(rule_minus_reference=row["rule_error"]-ref, rule_minus_mean=gap,
               paired_se=se, discordant=total("discordant"),
               empty_arm=total("empty_arm"), target_fraction=total("target_uses")/(n*R))
    return row


def write_table(path, records):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(args, out):
    sizes = (8, 63, SIZES[-1]) if args.smoke else SIZES
    reps = 13 if args.smoke else args.reps
    sources = args.seeds[:2] if args.smoke else args.seeds
    device = torch.device(args.device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable. Install a CUDA build or request --device cpu.")
    worlds, records, summary = [], [], []
    streams = set()
    for cell in cells():
        for sign in (-1, 1):
            w = make_world(cell, sign)
            worlds.append(w)
            for n in sizes:
                rows = [replicate(w, n, s, reps, device) for s in sources]
                if args.smoke:
                    require(rows[0] == replicate(w, n, sources[0], reps, device), "seed replay")
                for row in rows:
                    require(row["stream_seed"] not in streams, "seed collision")
                    streams.add(row["stream_seed"])
                records.extend(rows)
                summary.append(pool(w, n, rows))
    require(len(summary) == 48 and len(worlds) == 16, "incomplete grid")
    require(all(len({w["D"] for w in worlds if w["kind"] == kind}) == 1
                for kind in ("misspecified", "cancellation")), "control coverage")
    require({w["D"] for w in worlds} == {0, 13, 20}, "known constants")
    write_table(out/"checks.csv", worlds)
    write_table(out/"by_seed.csv", records)
    write_table(out/"summary.csv", summary)
    files = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in out.glob("*.csv")}
    info = dict(mode="smoke" if args.smoke else "production", python=sys.version,
                platform=platform.platform(), torch=torch.__version__, scipy=scipy.__version__,
                device=str(device), cuda=torch.version.cuda,
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                sizes=sizes, seeds=sources, reps_per_seed=reps, csv_sha256=files,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Temporary software checks only")
    mode.add_argument("--run", action="store_true", help="Run complete grid and save outputs")
    parser.add_argument("--out", type=Path, help="New directory required by --run")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--reps", type=int, default=10000, help="Independent datasets per source seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SOURCES))
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or args.reps < 2:
        parser.error("Supply distinct seed identifiers and at least two repetitions.")
    if args.smoke:
        if args.out is not None:
            parser.error("--smoke never saves outputs. Omit --out.")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
            run(args, Path(td))
        print("Smoke checks passed. No manuscript results were saved.")
    else:
        if args.out is None:
            parser.error("--run needs --out pointing to a new directory.")
        args.out.mkdir(parents=True, exist_ok=False)
        run(args, args.out)
        print("Completed simulation. Output directory", args.out)


if __name__ == "__main__":
    main()
