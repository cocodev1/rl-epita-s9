"""Level 1 — pure MCTS on Connect 4: win rates and hyper-parameter study.

    python experiments/level1.py          (run from project root)
Writes results/level1.json and figures/l1_*.png
"""
import json
import math
import os
import sys
import time
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import MCTSAgent, RandomAgent
from arena import match
from games import Connect4

N_GAMES = 100


def c4(_i):
    return Connect4()


def mcts(n=200, c=math.sqrt(2), heuristic=False):
    return partial(MCTSAgent, n_sims=n, c=c, heuristic=heuristic)


def run(name, a, b, n=N_GAMES, alternate=True):
    t = time.time()
    r = match(a, b, c4, n, alternate=alternate)
    print(f"{name:45s} {r}   ({time.time() - t:.0f}s)", flush=True)
    return dict(wins=r.wins, draws=r.draws, losses=r.losses, score=r.score,
                mean_plies=sum(r.plies) / len(r.plies))


def main():
    R = {}
    # E1 — MCTS vs random player
    R["vs_random"] = {n: run(f"MCTS({n}) vs Random", mcts(n), RandomAgent)
                      for n in [1, 5, 10, 25, 50, 100, 400]}
    # E2 — number of simulations, against a fixed MCTS(200) opponent
    R["sims"] = {n: run(f"MCTS({n}) vs MCTS(200)", mcts(n), mcts(200))
                 for n in [25, 50, 100, 200, 400, 800, 1600, 3200]}
    # E3 — exploration constant c of UCB1, against MCTS(400, c=sqrt2)
    R["c"] = {c: run(f"MCTS(400, c={c}) vs MCTS(400, c=1.41)", mcts(400, c), mcts(400))
              for c in [0.0, 0.25, 0.5, 1.0, 1.41, 2.0, 3.0, 5.0]}
    # E4 — rollout policy: heuristic (win/block) vs random, same budget
    R["heuristic"] = {n: run(f"MCTS-heur({n}) vs MCTS-rand({n})", mcts(n, heuristic=True), mcts(n))
                      for n in [100, 400, 1600]}
    # E5 — first-player advantage (no colour alternation)
    R["first_player"] = run("MCTS(800) first vs MCTS(800) second", mcts(800), mcts(800),
                            alternate=False)
    # E6 — time per move
    timing = {}
    for n in [100, 400, 1600, 3200]:
        ag, t = MCTSAgent(n, seed=0), time.time()
        for _ in range(5):
            ag.act(Connect4())
        timing[n] = (time.time() - t) / 5
    R["time_per_move_s"] = timing
    print("time per move:", timing)

    os.makedirs("results", exist_ok=True)
    with open("results/level1.json", "w") as f:
        json.dump(R, f, indent=1)


if __name__ == "__main__":
    main()
