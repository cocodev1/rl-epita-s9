"""Level 2 on chess (reduced variant: K+Q vs K, random start positions).

White (attacker) is the agent under test, black is a fixed MCTS defender.
Metric: mate rate within 50 plies and number of plies to mate.

    python experiments/level2_chess.py
Writes results/level2_chess.json
"""
import glob
import json
import math
import os
import random
import sys
import time
from functools import partial

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import AlphaZeroAgent, MCTSAgent, RandomAgent
from arena import match
from games import Chess, random_endgame

CK = "checkpoints/chess-kqk"
N_POS = 60


def kqk(i):  # fixed evaluation set (seeds disjoint from training)
    return random_endgame(random.Random(10_000_000 + i), "Q", max_plies=50)


def az(path, n):
    return partial(AlphaZeroAgent, net_path=path, game_cls=Chess, n_sims=n)


def mcts(n, heuristic=False):
    return partial(MCTSAgent, n_sims=n, c=math.sqrt(2), heuristic=heuristic)


DEFENDER = mcts(50)


def run(name, attacker):
    t = time.time()
    r = match(attacker, DEFENDER, kqk, N_POS, alternate=False)
    res = dict(mate_rate=r.wins / r.n, wins=r.wins, draws=r.draws, losses=r.losses,
               mean_plies=float(np.mean(r.plies)))
    print(f"{name:40s} mate rate {res['mate_rate']:.2f}  mean plies {res['mean_plies']:.1f}"
          f"   ({time.time() - t:.0f}s)", flush=True)
    return res


def main():
    cks = sorted(glob.glob(f"{CK}/iter_*.pt"))
    final = cks[-1]
    R = {"final": final}
    R["random"] = run("Random attacker", RandomAgent)
    R["mcts"] = {n: run(f"MCTS({n}) random rollouts", mcts(n)) for n in [50, 200, 800]}
    R["curve"] = {int(p[-6:-3]): run(f"AZ(50) iter {p[-6:-3]}", az(p, 50))
                  for p in cks[::3] + ([final] if (len(cks) - 1) % 3 else [])}
    R["az_final"] = {n: run(f"AZ({n}) final", az(final, n)) for n in [0, 50, 200]}
    with open("results/level2_chess.json", "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
