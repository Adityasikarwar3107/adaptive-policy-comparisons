"""Heterogeneous threshold worlds. --smoke uses ephemeral synthetic arrays only."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

N = 1081
PILOT = 40
FRESH = N-3*PILOT
WORLD_SEED, RESPONSE_SEED, BOOT_SEED = 817323, 720883, 314159
METHODS = ("vote", "plugin", "pilot", "direct")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def worlds(pairs):
    rng = np.random.default_rng(WORLD_SEED)
    a = np.repeat(rng.uniform(.35, .65, pairs), 2)
    c = a + np.repeat(rng.uniform(-.10, .10, pairs), 2)
    mag = np.repeat(rng.uniform(.10, .16, pairs), 2)
    delta = np.repeat(rng.uniform(-.06, .06, pairs), 2)
    sign = np.tile([-1, 1], pairs)
    gap = sign*mag
    b, d = 2*a+gap-c-delta, a+gap
    p = np.column_stack([a, b, c, d])
    check(np.all((0 <= p) & (p <= 1)), "terminal probability")
    check(np.allclose(d-c-b+a, delta), "interaction")
    check(np.all(sign*(b+c-2*a) >= .04-1e-12), "accessible sign")
    # Evaluate the exact size-j averages under the threshold transition.
    m = np.stack([(1-j/8)*(b if j >= 4 else a) + (j/8)*(d if j >= 5 else c)
                  for j in range(9)], axis=1)
    ih = np.diff(m, n=8, axis=1)[:, 0]
    check(np.allclose(ih, -20*delta) and np.all(abs(ih)/256 <= .005), "tube")
    check(np.allclose(m[:, -1]-m[:, 0], gap), "endpoint gap")
    return p, sign, gap, delta


@torch.inference_mode()
def simulate(probs, signs, reps, device):
    gen = torch.Generator(device=device).manual_seed(RESPONSE_SEED)
    p = torch.as_tensor(probs, dtype=torch.float64, device=device)[:, None, :]
    s = torch.as_tensor(signs, device=device)[:, None]
    total = torch.full((len(probs), reps), float(N), device=device, dtype=torch.float64)
    one = torch.ones_like(total)

    def draw(count, prob):
        probs = torch.as_tensor(prob, dtype=torch.float64, device=device).expand_as(count)
        return torch.binomial(count, probs.contiguous(), generator=gen)

    def coin():
        return 2*draw(one, .5)-1

    def errors(score, tie):
        return (torch.where(score == 0, tie, torch.sign(score))*s < 0).sum(dim=1)

    def contrast(n, y):
        na, nb, nc = n.unbind(-1)
        ya, yb, yc = y.unbind(-1)
        return yb*na*nc + yc*na*nb - 2*ya*nb*nc

    def uses(n):
        return (4*n[..., 1]+n[..., 2]).sum(dim=1)

    # Shared randomized probes and outcomes for both cap-four fixed rules.
    na = draw(total, .5)
    nb = draw(total-na, .5)
    n = torch.stack([na, nb, total-na-nb], dim=-1)
    y = draw(n, p[..., :3])
    tie = coin()
    loss_vote = errors(2*(na-y[..., 0]+y[..., 1]+y[..., 2])-total, tie)
    loss_plugin = errors(contrast(n, y), tie)
    fixed_uses = uses(n)
    check(bool(((n >= 0).all() & (n.sum(-1) == N).all()).item()), "fixed count")

    # A fresh pilot and independent estimation phase within the same total budget.
    pilot = torch.full_like(n, PILOT)
    phat = draw(pilot, p[..., :3])/PILOT
    sd = torch.sqrt(torch.clamp(phat*(1-phat), min=1/160))
    weights = sd*torch.tensor([2., 1., 1.], dtype=sd.dtype, device=device)
    shares = FRESH*weights/weights.sum(-1, keepdim=True)
    floors = torch.floor(shares)
    residual = FRESH-floors.sum(-1, keepdim=True)
    order = torch.argsort(shares-floors, dim=-1, descending=True, stable=True)
    ranks = torch.argsort(order, dim=-1)
    fresh = floors+(ranks < residual).to(sd.dtype)
    check(bool(((fresh > 0).all() & (fresh.sum(-1) == FRESH).all()).item()), "pilot allocation")
    loss_pilot = errors(contrast(fresh, draw(fresh, p[..., :3])), coin())
    pilot_uses = uses(pilot+fresh)

    # Under cap five, reach terminal B with four prefix uses, then target once.
    nd = draw(total, .5)
    yd = draw(nd, p[..., 3])
    ya = draw(total-nd, p[..., 0])
    loss_direct = errors(2*(total-nd-ya+yd)-total, coin())
    direct_uses = 5*nd.sum(dim=1)
    err = torch.stack([loss_vote, loss_plugin, loss_pilot, loss_direct], dim=1)
    use = torch.stack([fixed_uses, fixed_uses, pilot_uses, direct_uses], dim=1)
    return err.cpu().numpy(), use.cpu().numpy().astype(np.int64)


def analyse(pairs, reps, boot, device, smoke=False):
    p, s, gap, delta = worlds(pairs)
    err, use = simulate(p, s, reps, device)
    if smoke:
        again = simulate(p, s, reps, device)
        check(np.array_equal(err, again[0]) and np.array_equal(use, again[1]), "seed replay")
    check(np.all((err >= 0) & (err <= reps)), "loss counts")
    check(np.all((use >= 0) & (use <= N*reps*np.array([4,4,4,5]))), "exposure")
    rates = err/reps
    pair_means = rates.reshape(pairs, 2, len(METHODS)).mean(1)
    counts = np.random.default_rng(BOOT_SEED).multinomial(pairs, np.full(pairs, 1/pairs), size=boot)
    draws = counts @ pair_means/pairs
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    dl, dh = np.quantile(draws-draws[:, :1], [.025, .975], axis=0)
    means = pair_means.mean(0)
    summary, details = [], []
    for j, name in enumerate(METHODS):
        summary.append(dict(method=name, cap=5 if name == "direct" else 4, n=N,
                            world_pairs=pairs, reps_per_world=reps, estimate=means[j],
                            lo=lo[j], hi=hi[j], minus_vote=means[j]-means[0],
                            diff_lo=dl[j], diff_hi=dh[j], uses_per_reset=use[:, j].mean()/(N*reps)))
        for i, (a,b,c,d) in enumerate(p):
            details.append(dict(method=name, pair=i//2, sign=s[i], a=a, b=b, c=c, d=d,
                                gap=gap[i], delta=delta[i], errors=err[i,j], reps=reps,
                                uses=use[i,j], resets=N*reps))
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Install a CUDA build or request CPU.")
    if args.smoke:
        if args.out is not None:
            parser.error("Use --smoke without --out.")
        analyse(5, 13, 39, args.device, smoke=True)
        print("Heterogeneity smoke checks passed. No results saved.")
        return
    if args.out is None or args.out.exists():
        parser.error("--run requires a new directory via --out.")
    summary, details = analyse(256, 1000, 9999, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, records in (("heterogeneity.csv", summary), ("per_world.csv", details)):
        with (args.out/name).open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    meta = dict(mode="production", python=sys.version, platform=platform.platform(), numpy=np.__version__,
                torch=torch.__version__, cuda=torch.version.cuda, device=args.device,
                device_name=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                pairs=256, reps=1000, n=N, boot=9999, world_seed=WORLD_SEED,
                outcome_seed=RESPONSE_SEED, bootstrap_seed=BOOT_SEED,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                csv_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.out.glob("*.csv")})
    (args.out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print("Heterogeneity simulation complete", args.out)


if __name__ == "__main__":
    main()
