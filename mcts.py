"""Monte Carlo Tree Search.

* `uct_search`  : vanilla MCTS / UCT (Kocsis & Szepesvari 2006) with rollouts.
                  Selection uses UCB1 — exactly the bandit algorithm of session 2,
                  applied recursively at every node of the tree.
* `puct_search` : AlphaZero-style search (Silver et al. 2017). No rollouts: a
                  policy+value network gives priors P(s,a) and a value v(s).
"""
import math
import random

import numpy as np


# --------------------------------------------------------------------------- #
# 1) UCT with rollouts
# --------------------------------------------------------------------------- #
class UCTNode:
    __slots__ = ("state", "parent", "move", "children", "untried", "N", "W", "pjm")

    def __init__(self, state, parent=None, move=None, rng=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = []
        self.untried = state.legal_moves()
        if rng is not None:
            rng.shuffle(self.untried)
        self.N = 0
        self.W = 0.0                   # total reward for the player who just moved
        self.pjm = 1 - state.to_play   # "player just moved" into this node


def uct_search(root_state, n_sims=200, c=math.sqrt(2), heuristic=False, rng=None):
    """Run `n_sims` MCTS iterations from `root_state`; return the root node."""
    rng = rng or random.Random()
    root = UCTNode(root_state, rng=rng)
    for _ in range(n_sims):
        node = root
        # 1. Selection — descend with UCB1 while the node is fully expanded
        while not node.untried and node.children:
            log_n = math.log(node.N)
            node = max(node.children,
                       key=lambda ch: ch.W / ch.N + c * math.sqrt(log_n / ch.N))
        # 2. Expansion — add one unexplored child
        if node.untried:
            m = node.untried.pop()
            child = UCTNode(node.state.play(m), node, m, rng)
            node.children.append(child)
            node = child
        # 3. Simulation — random (or heuristic) playout to the end
        if node.state.is_terminal():
            winner = node.state.winner()
        else:
            winner = node.state.rollout(rng, heuristic)
        # 4. Backpropagation — reward 1 / 0.5 / 0 from each node's mover's view
        while node is not None:
            node.N += 1
            node.W += 0.5 if winner is None else float(winner == node.pjm)
            node = node.parent
    return root


def best_move(root):
    """Most-visited child (more robust than highest mean)."""
    return max(root.children, key=lambda ch: ch.N).move


# --------------------------------------------------------------------------- #
# 2) PUCT guided by a policy/value network (AlphaZero)
# --------------------------------------------------------------------------- #
class PUCTNode:
    __slots__ = ("state", "moves", "P", "N", "W", "children", "terminal")

    def __init__(self, state):
        self.state = state
        self.moves = None      # set at expansion
        self.terminal = state.is_terminal()

    def expand(self, priors_fn):
        """Ask the network for (priors over legal moves, value for player to move)."""
        self.moves = self.state.legal_moves()
        P, v = priors_fn(self.state, self.moves)
        self.P = P
        self.N = np.zeros(len(self.moves), dtype=np.float32)
        self.W = np.zeros(len(self.moves), dtype=np.float32)  # from this node's mover POV
        self.children = [None] * len(self.moves)
        return v


def _terminal_value(state):
    """Value of a finished game for the player to move: +1 / 0 / -1."""
    w = state.winner()
    return 0.0 if w is None else (1.0 if w == state.to_play else -1.0)


def puct_search(root_state, priors_fn, n_sims=100, c_puct=1.5,
                dirichlet_alpha=None, noise_frac=0.25, rng=None, return_root=False):
    """AlphaZero search. Returns (moves, visit_counts) at the root.

    priors_fn(state, legal_moves) -> (np.array priors over legal moves, value)
    """
    rng = rng or np.random.default_rng()
    root = PUCTNode(root_state)
    root.expand(priors_fn)
    if dirichlet_alpha is not None and len(root.moves) > 1:   # exploration in self-play
        noise = rng.dirichlet([dirichlet_alpha] * len(root.moves))
        root.P = (1 - noise_frac) * root.P + noise_frac * noise

    for _ in range(n_sims):
        node, path = root, []
        # Selection: argmax Q + U, with U = c * P * sqrt(N_parent) / (1 + N)
        while node.moves is not None and not node.terminal:
            Q = np.divide(node.W, node.N, out=np.zeros_like(node.W), where=node.N > 0)
            U = c_puct * node.P * math.sqrt(node.N.sum() + 1) / (1 + node.N)
            i = int(np.argmax(Q + U))
            path.append((node, i))
            if node.children[i] is None:
                node.children[i] = PUCTNode(node.state.play(node.moves[i]))
            node = node.children[i]
        # Evaluation: exact value if game over, else the network (no rollout!)
        v = _terminal_value(node.state) if node.terminal else node.expand(priors_fn)
        # Backup: v is for the player to move at the leaf; flip sign at each level
        for parent, i in reversed(path):
            v = -v
            parent.N[i] += 1
            parent.W[i] += v
    if return_root:  # for visualisation (demo.py): priors, visits and values
        return root
    return root.moves, root.N
