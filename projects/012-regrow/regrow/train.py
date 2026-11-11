"""Train a cellular automaton to grow a target and to heal it after damage.

Training uses the "sample pool" trick from the paper: a pool of 256 grids is
kept between batches, so the network also learns to keep a finished picture
stable for a long time, not just to reach it once. In each batch the worst
grid is reset to a fresh seed, and the best few get a random hole cut in them
so the network learns to repair damage.

    python -m regrow.train flower --iters 3000
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from .model import CellularAutomaton, damage_circle, seed
from .targets import SIZE, TARGETS

ROOT = Path(__file__).resolve().parent.parent


def loss_per_item(x, target):
    # Raw values, not rgba(): clamp() has zero gradient at 0, which would freeze a fresh seed.
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def train(name, iters=3000, batch=8, pool_size=256, lr=2e-3, seed_value=0, log_every=100):
    torch.manual_seed(seed_value)
    rng = np.random.default_rng(seed_value)
    target = torch.from_numpy(TARGETS[name]()).permute(2, 0, 1)[None]          # (1, 4, H, W)
    ca = CellularAutomaton()
    opt = torch.optim.Adam(ca.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * 0.6)], gamma=0.1)
    pool = seed(pool_size, SIZE)
    history = []
    started = time.time()
    for it in range(iters):
        idx = rng.choice(pool_size, batch, replace=False)
        x = pool[idx]
        with torch.no_grad():
            order = torch.argsort(loss_per_item(x, target), descending=True)
            x = x[order]
            idx = idx[order.numpy()]
            x[:1] = seed(1, SIZE)                                    # worst -> fresh seed
            for j in range(batch - 3, batch):                        # best three -> damaged
                if it > iters // 10:
                    cx, cy = rng.integers(SIZE // 4, 3 * SIZE // 4, 2)
                    x[j:j + 1] = damage_circle(x[j:j + 1], cx, cy, rng.integers(3, 7))
        steps = int(rng.integers(40, 61))
        x = ca(x, steps)
        loss = loss_per_item(x, target).mean()
        opt.zero_grad()
        loss.backward()
        for p in ca.parameters():                                    # per-parameter gradient normalisation
            p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()
        pool[idx] = x.detach()
        history.append(loss.item())
        if it % log_every == 0 or it == iters - 1:
            print(f"iter {it:5d}  loss {loss.item():.5f}  {time.time() - started:6.0f}s", flush=True)
    return ca, history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=list(TARGETS))
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    ca, history = train(args.target, iters=args.iters)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(ca.state_dict(), ROOT / "models" / f"{args.target}.pt")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / f"{args.target}_loss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "loss"])
        w.writerows(enumerate(history))
    print("saved", ROOT / "models" / f"{args.target}.pt")


if __name__ == "__main__":
    main()
