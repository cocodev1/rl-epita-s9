"""Level 2 on Connect 4 — evaluate the AlphaZero checkpoints.

    python experiments/level2_connect4.py
Writes results/level2_connect4.json
"""
import glob
import json
import math
import os
import sys
import time
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import AlphaZeroAgent, MCTSAgent, RandomAgent
from arena import match
from games import Connect4

CK = "checkpoints/connect4"


def c4(_i):
    return Connect4()


def az(path, n):
    return partial(AlphaZeroAgent, net_path=path, game_cls=Connect4, n_sims=n)


def mcts(n):
    return partial(MCTSAgent, n_sims=n, c=math.sqrt(2))


def run(name, a, b, n=50):
    t = time.time()
    r = match(a, b, c4, n)
    print(f"{name:45s} {r}   ({time.time() - t:.0f}s)", flush=True)
    return dict(wins=r.wins, draws=r.draws, losses=r.losses, score=r.score)


def main():
    cks = sorted(glob.glob(f"{CK}/iter_*.pt"))
    final = cks[-1]
    R = {"final": final}

    # Learning curve: every few iterations, AZ(80 sims) and raw policy
    R["curve"] = {}
    for p in cks[::5] + ([final] if (len(cks) - 1) % 5 else []):
        it = int(p[-6:-3])
        R["curve"][it] = {
            "az80_vs_mcts400": run(f"iter {it}: AZ(80) vs MCTS(400)", az(p, 80), mcts(400)),
            "policy_vs_mcts100": run(f"iter {it}: policy-only vs MCTS(100)", az(p, 0), mcts(100)),
        }

    # Same budget: does the network make each simulation worth more?
    R["equal_sims"] = {n: run(f"AZ({n}) vs MCTS({n})", az(final, n), mcts(n))
                       for n in [25, 100, 400]}
    # How many rollout-simulations is the network worth?
    R["az100_vs_mcts"] = {n: run(f"AZ(100) vs MCTS({n})", az(final, 100), mcts(n))
                          for n in [400, 1600, 6400]}
    R["policy_vs_random"] = run("policy-only (0 sims) vs Random", az(final, 0), RandomAgent, 100)

    with open("results/level2_connect4.json", "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
