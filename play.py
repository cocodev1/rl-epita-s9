"""Play a game: agent vs agent, or human vs agent.

    python play.py                                  # you vs MCTS(1000) at Connect 4
    python play.py --p0 mcts:400 --p1 random        # watch two agents
    python play.py --p0 human --p1 az:100           # vs AlphaZero (final checkpoint)
    python play.py --game chess-kqk --p0 az:200 --p1 mcts:50
Agent specs: human | random | mcts:<sims>[:<c>] | mcts-heur:<sims> | az:<sims>[:<checkpoint>]
"""
import argparse
import glob
import math
import random

from agents import AlphaZeroAgent, HumanChess, HumanConnect4, MCTSAgent, RandomAgent
from arena import play_game
from games import Chess, Connect4, random_endgame


def make_agent(spec, game):
    kind, *args = spec.split(":")
    if kind == "human":
        return HumanConnect4() if game == "connect4" else HumanChess()
    if kind == "random":
        return RandomAgent()
    if kind in ("mcts", "mcts-heur"):
        c = float(args[1]) if len(args) > 1 else math.sqrt(2)
        return MCTSAgent(int(args[0]) if args else 1000, c, heuristic=kind == "mcts-heur")
    if kind == "az":
        path = args[1] if len(args) > 1 else sorted(glob.glob(f"checkpoints/{game}/iter_*.pt"))[-1]
        return AlphaZeroAgent(path, Connect4 if game == "connect4" else Chess,
                              int(args[0]) if args else 100)
    raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="connect4", choices=["connect4", "chess", "chess-kqk"])
    ap.add_argument("--p0", default="human", help="first player (X / white)")
    ap.add_argument("--p1", default="mcts:1000", help="second player (O / black)")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    if a.game == "connect4":
        state = Connect4()
    elif a.game == "chess":
        state = Chess(max_plies=400)
    else:
        state = random_endgame(random.Random(a.seed), "Q", max_plies=50)
    agents = [make_agent(a.p0, a.game), make_agent(a.p1, a.game)]
    print(f"{agents[0].name} vs {agents[1].name}\n{state}\n")
    winner, plies = play_game(state, agents, verbose=True)
    print("Draw" if winner is None else f"Winner: player {winner} ({agents[winner].name})",
          f"after {plies} plies")


if __name__ == "__main__":
    main()
