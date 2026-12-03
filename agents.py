"""Agents: anything with `act(state) -> move`."""
import math
import random

import numpy as np

from mcts import best_move, puct_search, uct_search


class RandomAgent:
    name = "Random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def act(self, state):
        return self.rng.choice(state.legal_moves())


class MCTSAgent:
    """Pure MCTS (UCT) with random or heuristic rollouts — Level 1."""

    def __init__(self, n_sims=200, c=math.sqrt(2), heuristic=False, seed=None):
        self.n_sims, self.c, self.heuristic = n_sims, c, heuristic
        self.rng = random.Random(seed)
        self.name = f"MCTS(n={n_sims}, c={c:.2f}{', heur' if heuristic else ''})"

    def act(self, state):
        root = uct_search(state, self.n_sims, self.c, self.heuristic, self.rng)
        return best_move(root)


class AlphaZeroAgent:
    """Network-guided PUCT search — Level 2. n_sims=0 -> raw policy (no search)."""

    def __init__(self, net_path, game_cls, n_sims=100, c_puct=1.5, seed=None):
        self.net_path, self.game_cls = net_path, game_cls
        self.n_sims, self.c_puct = n_sims, c_puct
        self.rng = np.random.default_rng(seed)
        self.priors_fn = None
        self.name = f"AZ(n={n_sims})"

    def _load(self):
        import torch

        from nets import load_net, make_priors_fn
        torch.set_num_threads(1)
        self.priors_fn = make_priors_fn(load_net(self.net_path), self.game_cls)

    def act(self, state):
        if self.priors_fn is None:
            self._load()
        if self.n_sims == 0:
            moves = state.legal_moves()
            p, _ = self.priors_fn(state, moves)
            return moves[int(np.argmax(p))]
        moves, visits = puct_search(state, self.priors_fn, self.n_sims, self.c_puct, rng=self.rng)
        return moves[int(np.argmax(visits))]


class HumanConnect4:
    name = "Human"

    def act(self, state):
        print(state)
        legal = state.legal_moves()
        while True:
            s = input(f"Your move {legal}: ").strip()
            if s.isdigit() and int(s) in legal:
                return int(s)


class HumanChess:
    name = "Human"

    def act(self, state):
        print(state)
        legal = {m.uci(): m for m in state.legal_moves()}
        while True:
            s = input("Your move (uci, e.g. e2e4): ").strip()
            if s in legal:
                return legal[s]
