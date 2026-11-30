"""Learn Connect Four from nothing but self-play, AlphaZero style.

Each generation:
  1. the current network plays `games` games against itself, choosing moves by
     tree search (with exploration noise and, for the first 10 moves, sampling
     in proportion to visit counts);
  2. every position becomes a training example: the board, the search's visit
     distribution (policy target) and who eventually won (value target);
     left-right mirror images double the data;
  3. the network trains on the last few generations' examples;
  4. it plays quick matches against the random and greedy players to track progress.

Writes models/gen_XX.pt for every generation and results/training.json.
Default settings take roughly 25 minutes on a laptop CPU.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fourzero.baselines import greedy_player, play_game, random_player
from fourzero.game import Board
from fourzero.mcts import az_player, policy, search
from fourzero.net import PolicyValueNet, save

ROOT = Path(__file__).parent


def self_play_game(net, sims, rng, explore_moves=10):
    b, history = Board(), []
    while b.winner is None:
        counts = search(net, b, sims, noise=(1.0, 0.25), rng=rng)
        pi = policy(counts, 1.0)
        history.append((b.encode(), pi, b.player))
        move = rng.choice(7, p=pi) if b.moves < explore_moves else int(np.argmax(counts))
        b.play(int(move))
    examples = []
    for planes, pi, player in history:
        z = 0.0 if b.winner == 0 else (1.0 if b.winner == player else -1.0)
        examples.append((planes, pi, z))
        examples.append((planes[:, :, ::-1].copy(), pi[::-1].copy(), z))     # mirror image
    return examples, b.winner


def train_step(net, opt, batch):
    x = torch.from_numpy(np.stack([e[0] for e in batch]))
    pi = torch.from_numpy(np.stack([e[1] for e in batch])).float()
    z = torch.tensor([e[2] for e in batch], dtype=torch.float32)
    net.train()
    logits, v = net(x)
    policy_loss = -(pi * F.log_softmax(logits, 1)).sum(1).mean()
    value_loss = F.mse_loss(v, z)
    loss = policy_loss + value_loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    return policy_loss.item(), value_loss.item()


def score(player, opponent, games):
    """Share of points for `player` (win 1, draw 0.5), alternating who moves first."""
    pts = 0.0
    for i in range(games):
        r = play_game(player, opponent) if i % 2 == 0 else -play_game(opponent, player)
        pts += 1.0 if r == 1 else 0.5 if r == 0 else 0.0
    return pts / games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--games", type=int, default=50, help="self-play games per generation")
    ap.add_argument("--sims", type=int, default=40, help="search simulations per move")
    ap.add_argument("--steps", type=int, default=300, help="training batches per generation")
    ap.add_argument("--window", type=int, default=5, help="generations of examples to train on")
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for d in ("models", "results"):
        (ROOT / d).mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)                    # one position at a time: extra threads only add overhead
    rng = np.random.default_rng(args.seed)
    net = PolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    save(net, ROOT / "models" / "gen_00.pt")
    buffers, log = [], []
    for gen in range(1, args.gens + 1):
        t0 = time.time()
        examples, results = [], []
        for _ in range(args.games):
            ex, w = self_play_game(net, args.sims, rng)
            examples += ex
            results.append(w)
        buffers = (buffers + [examples])[-args.window:]
        data = [e for buf in buffers for e in buf]
        losses = [train_step(net, opt, [data[i] for i in rng.integers(0, len(data), 256)]) for _ in range(args.steps)]
        save(net, ROOT / "models" / f"gen_{gen:02d}.pt")
        me = az_player(net, args.sims)
        row = {"gen": gen, "positions": len(examples) // 2,
               "first_player_wins": results.count(1) / len(results), "draws": results.count(0) / len(results),
               "policy_loss": float(np.mean([l[0] for l in losses[-50:]])),
               "value_loss": float(np.mean([l[1] for l in losses[-50:]])),
               "vs_random": score(me, random_player(gen), args.eval_games),
               "vs_greedy": score(me, greedy_player(gen), args.eval_games),
               "seconds": round(time.time() - t0, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)
        (ROOT / "results" / "training.json").write_text(json.dumps({"args": vars(args), "generations": log}, indent=1))


if __name__ == "__main__":
    main()
