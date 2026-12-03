"""Make agents play each other; parallel matches with colour alternation."""
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np


def play_game(state, agents, verbose=False):
    """agents[0] plays player 0 (moves first). Returns (winner, n_plies)."""
    plies = 0
    while not state.is_terminal():
        state = state.play(agents[state.to_play].act(state))
        plies += 1
        if verbose:
            print(state, "\n")
    return state.winner(), plies


@dataclass
class MatchResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    plies: list = field(default_factory=list)

    @property
    def n(self):
        return self.wins + self.draws + self.losses

    @property
    def score(self):  # win = 1, draw = 0.5
        return (self.wins + 0.5 * self.draws) / max(self.n, 1)

    def __str__(self):
        return (f"W{self.wins}/D{self.draws}/L{self.losses}  score={self.score:.2f}")


def _one_game(args):
    i, make_a, make_b, make_state, alternate = args
    random.seed(i)
    np.random.seed(i)
    a, b = make_a(seed=1000 + i), make_b(seed=2000 + i)
    a_first = (i % 2 == 0) if alternate else True
    agents = [a, b] if a_first else [b, a]
    winner, plies = play_game(make_state(i), agents)
    if winner is None:
        return 0, plies
    a_won = (winner == 0) == a_first
    return (1 if a_won else -1), plies


def match(make_a, make_b, make_state, n_games=50, workers=4, alternate=True):
    """make_a / make_b: picklable callables seed -> agent. make_state: i -> initial state."""
    res = MatchResult()
    jobs = [(i, make_a, make_b, make_state, alternate) for i in range(n_games)]
    with ProcessPoolExecutor(workers) as ex:
        for r, plies in ex.map(_one_game, jobs):
            res.plies.append(plies)
            if r > 0:
                res.wins += 1
            elif r < 0:
                res.losses += 1
            else:
                res.draws += 1
    return res
