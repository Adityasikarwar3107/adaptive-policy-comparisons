"""Three accessible terminal means, fixed u=1. See README.md for design and outputs."""
import argparse
import hashlib
import json
import math
import platform
import sys
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import scipy
import torch

from threshold_gpu import (Cell, G, HALF, SOURCES, cells, reference, require,
                           stream_seed, transition, wilson, write_table)

SIZES = (1081, 8349)


def designs():
    for item in cells():
        if item.kind != "misspecified":
            yield item
    yield Cell(8, 4, "restricted", F(".005"), "offset")


def world(cell, sign):
    H, k = cell.H, cell.k
    beta, D = transition(cell)
    R = min(G, 2**H*cell.eta/D) if D else G
    t = (G-R)/4
    offset = F(1, 10) if cell.kind == "offset" else F(0)
    center = HALF+offset
    a = center-sign*t
    b = c = center+sign*t
    d = center+sign*(3*t+R)
    require(all(0 <= v <= 1 for v in (a, b, c, d)), "terminal means")
    require(beta[-1] == 1 and d-a == sign*G, "full-policy gap")
    require(b+c-2*a == sign*4*t, "accessible contrast")
    m = [F(0)]*(H+1)
    legal = exposed = 0
    for path in product((0, 1), repeat=H):
        j, z = sum(path[:-1]), path[-1]
        if j+z <= k:
            legal += 1
            exposed += int(z == 1 and beta[j] > 0)
        p = beta[j]
        v = (c*(1-p)+d*p) if z else (a*(1-p)+b*p)
        m[j+z] += v / math.comb(H, j+z)
    ih = sum((-1)**(H-j)*math.comb(H, j)*v for j, v in enumerate(m))
    require(exposed == 0 and abs(ih) == D*R <= 2**H*cell.eta, "support or tube")
    require(m[H]-m[0] == sign*G, "endpoint identity")
    probes = [[0]*H, [1]*k+[0]*(H-k), [0]*(H-1)+[1]]
    require(all(sum(p) <= k for p in probes), "probe cap")
    require([beta[sum(p[:-1])] for p in probes] == [0, 1, 0], "probe state")
    require([p[-1] for p in probes] == [0, 0, 1], "probe final action")
    equal_shift = sign*((1-a+b+c)/3-HALF)
    require(equal_shift == t + sign*offset/3, "equal vote expression")
    return dict(cell=cell.name, kind=cell.kind, family=cell.family, H=H, k=k,
                g=float(G), eta=float(cell.eta), attained_eta=float(abs(ih)/2**H),
                sign=sign, D=D, shift=float(t), equal_shift=float(equal_shift),
                a=float(a), b=float(b), c=float(c), d=float(d),
                true_gap=float(d-a), beta_exact=" ".join(map(str, beta)),
                legal_masks=legal, legal_B_target_masks=exposed)


@torch.inference_mode()
def replicate(w, n, source, reps, device, allocation):
    """Conditional binomial draws equal categorical probe counts plus arm outcomes."""
    seed = stream_seed(source, "ext_"+allocation+"_"+w["cell"], w["sign"], n)
    rng = torch.Generator(device=device).manual_seed(seed)
    total = torch.full((reps,), float(n), device=device, dtype=torch.float64)

    def draw(count, p):
        return torch.binomial(count, torch.full_like(count, p), generator=rng)

    na = draw(total, .5 if allocation == "optimal" else 1/3)
    nb = draw(total-na, .5)
    nc = total-na-nb
    ya, yb, yc = draw(na, w["a"]), draw(nb, w["b"]), draw(nc, w["c"])
    coin = draw(torch.ones_like(total), .5)*2-1
    vote = 2*(na-ya+yb+yc)-total
    # Clear positive denominators. Products are exact integers in binary64
    # for these episode counts. Empty arms automatically give score zero.
    plug = yb*na*nc + yc*na*nb - 2*ya*nb*nc
    empty = (na == 0) | (nb == 0) | (nc == 0)
    valid = ((na+nb+nc == total) & (ya >= 0) & (ya <= na) & (yb >= 0) &
             (yb <= nb) & (yc >= 0) & (yc <= nc) & (~empty | (plug == 0)))

    def loss(score):
        choice = torch.where(score == 0, coin, torch.sign(score))
        return (choice*w["sign"] < 0).to(torch.int64)

    fallback = allocation == "optimal" and w["shift"] == 0
    primary, comparison = loss(coin if fallback else vote), loss(plug)
    stats = torch.stack([primary.sum(), comparison.sum(), loss(vote).sum(),
                        (primary != comparison).sum(), empty.sum(), (vote == 0).sum(),
                        (plug == 0).sum(), na.sum().to(torch.int64),
                        nb.sum().to(torch.int64), nc.sum().to(torch.int64),
                        (~valid).sum()]).cpu().tolist()
    require(stats[-1] == 0, "out-of-range binomial count")
    require(sum(stats[7:10]) == n*reps, "probe counts")
    keys = ("errors_vote", "errors_plugin", "errors_raw", "discordant",
            "empty", "vote_ties", "plugin_ties", "probe_a", "probe_b", "probe_c")
    return dict(cell=w["cell"], n=n, sign=w["sign"], allocation=allocation,
                source_seed=source, stream_seed=seed, reps=reps, fallback=fallback,
                **dict(zip(keys, stats[:-1])))


def pool(w, n, allocation, records):
    def total(key):
        return sum(r[key] for r in records)
    R = total("reps")
    ref = reference(n, w["shift"] if allocation == "optimal" else w["equal_shift"])
    row = dict(cell=w["cell"], n=n, sign=w["sign"], allocation=allocation,
               kind=w["kind"], eta=w["eta"], seeds=len(records), reps=R,
               vote_reference=ref, fallback=records[0]["fallback"])
    for label in ("vote", "plugin", "raw"):
        errors = total("errors_"+label)
        row[label+"_error"] = errors/R
        row[label+"_lo"], row[label+"_hi"] = wilson(errors, R)
    gap = row["vote_error"]-row["plugin_error"]
    se = math.sqrt(max(0., total("discordant")/R-gap**2)/(R-1))
    row.update(vote_minus_reference=row["vote_error"]-ref, vote_minus_plugin=gap,
               paired_se=se, empty_arm=total("empty"), discordant=total("discordant"),
               frac_a=total("probe_a")/(n*R), frac_b=total("probe_b")/(n*R),
               frac_c=total("probe_c")/(n*R))
    return row


def run(args, out):
    sizes = (8, SIZES[-1]) if args.smoke else SIZES
    reps = 13 if args.smoke else args.reps
    sources = args.seeds[:2] if args.smoke else args.seeds
    device = torch.device(args.device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable. Install a CUDA build or request --device cpu.")
    worlds, records, summary, streams = [], [], [], set()
    for cell in designs():
        for sign in (-1, 1):
            w = world(cell, sign)
            worlds.append(w)
            for n, allocation in product(sizes, ("optimal", "equal")):
                rows = [replicate(w, n, s, reps, device, allocation) for s in sources]
                if args.smoke:
                    require(rows[0] == replicate(w, n, sources[0], reps, device, allocation), "seed replay")
                for row in rows:
                    require(row["stream_seed"] not in streams, "stream collision")
                    streams.add(row["stream_seed"])
                records.extend(rows)
                summary.append(pool(w, n, allocation, rows))
    require(len(summary) == 64 and len(worlds) == 16, "incomplete extended grid")
    write_table(out/"checks.csv", worlds)
    write_table(out/"by_seed.csv", records)
    write_table(out/"summary.csv", summary)
    files = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in out.glob("*.csv")}
    info = dict(mode="smoke" if args.smoke else "production", python=sys.version,
                platform=platform.platform(), torch=torch.__version__, scipy=scipy.__version__,
                device=str(device), cuda=torch.version.cuda, sizes=sizes, seeds=sources,
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                reps_per_seed=reps, csv_sha256=files,
                script_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__), Path(__file__).with_name("threshold_gpu.py")]})
    (out/"manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--out", type=Path, help="New output directory for --run")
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
