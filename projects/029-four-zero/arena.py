"""How strong did self-play make it? Two tournaments on the saved generations.

1. Progress: every third generation, from 0 (untrained) to the last, plays
   against greedy and against random-playout MCTS with 200 and 1,000
   simulations, alternating who moves first. It searches 200 simulations a move.
2. Instinct vs. search: the final network with 0 simulations (just play the
   policy's favourite column), 10, 40, 200 and 800 simulations against the same
   1,000-simulation MCTS.

Score = wins + half the draws, out of 1. Matches run in parallel processes.
Writes results/arena.md, results/arena.json and assets/progress.png.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
GAMES = 16
SIMS = 200
OPPONENTS = ("greedy", "MCTS 200", "MCTS 1000")


def make_opponent(name, seed):
    from fourzero.baselines import greedy_player, rollout_player
    return {"greedy": lambda: greedy_player(seed), "MCTS 200": lambda: rollout_player(200, seed=seed),
            "MCTS 1000": lambda: rollout_player(1000, seed=seed)}[name]()


def match(job):
    """One (generation, simulations, opponent) pairing, run in its own process."""
    import torch
    torch.set_num_threads(1)
    from fourzero.mcts import az_player
    from fourzero.net import load
    from train import score
    gen, sims, opponent = job
    net = load(ROOT / "models" / f"gen_{gen:02d}.pt")
    if sims == 0:
        me = lambda board: int(np.argmax(net.evaluate(board)[0]))
    else:
        me = az_player(net, sims)
    return job, score(me, make_opponent(opponent, gen * 100 + sims), GAMES)


def main():
    gens = sorted(int(p.stem.split("_")[1]) for p in (ROOT / "models").glob("gen_*.pt"))
    last = gens[-1]
    picks = sorted({g for g in gens if g % 3 == 0} | {last})
    jobs = [(g, SIMS, o) for g in picks for o in OPPONENTS] + [(last, s, "MCTS 1000") for s in (0, 10, 40, 800)]
    results = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job, s in pool.map(match, jobs):
            results[job] = s
            print(job, s, flush=True)
    progress = {g: {o: results[(g, SIMS, o)] for o in OPPONENTS} for g in picks}
    search = {s: results[(last, s, "MCTS 1000")] for s in (0, 10, 40, SIMS, 800)}
    (ROOT / "results" / "arena.json").write_text(json.dumps({"games": GAMES, "sims": SIMS, "progress": progress,
                                                              "search": search}, indent=1))
    lines = ["# Arena", "", f"Score out of 1 (win 1, draw 0.5) over {GAMES} games, alternating who moves first. "
             f"The self-play player searches {SIMS} simulations per move.", "",
             "| Generation | " + " | ".join(f"vs {n}" for n in OPPONENTS) + " |", "| ---: |" + " ---: |" * len(OPPONENTS)]
    lines += [f"| {g} | " + " | ".join(f"{row[n]:.2f}" for n in OPPONENTS) + " |" for g, row in progress.items()]
    lines += ["", f"## Final network (generation {last}) against MCTS with 1,000 random playouts", "",
              "| Simulations per move | Score |", "| ---: | ---: |"]
    lines += [f"| {s}{' (network alone)' if s == 0 else ''} | {v:.2f} |" for s, v in search.items()]
    (ROOT / "results" / "arena.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figure(progress)


def figure(progress):
    (ROOT / "assets").mkdir(exist_ok=True)
    gens = list(progress)
    colours = {"greedy": "#5ab0ff", "MCTS 200": "#7ee8c8", "MCTS 1000": "#ffc878"}
    fig, ax = plt.subplots(figsize=(7.5, 4), facecolor="#0b0d14")
    ax.set_facecolor("#0b0d14")
    for name, c in colours.items():
        ax.plot(gens, [progress[g][name] for g in gens], marker="o", color=c, lw=2, label=f"vs {name}")
    ax.axhline(0.5, color="#3a4256", lw=1, ls="--")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(gens)
    ax.set_xlabel("self-play generation", color="#c8d0e0")
    ax.set_ylabel("score (win = 1, draw = 0.5)", color="#c8d0e0")
    ax.tick_params(colors="#9aa4b8")
    for s in ax.spines.values():
        s.set_color("#222837")
    ax.legend(frameon=False, labelcolor="#c8d0e0", loc="upper left")
    ax.set_title(f"Connect Four from self-play ({SIMS} simulations per move)", color="#c8d0e0")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "progress.png", dpi=110, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
