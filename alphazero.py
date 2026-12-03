"""Simplified AlphaZero: self-play with PUCT -> train policy/value net -> repeat.

    python alphazero.py --game connect4 --iters 20
    python alphazero.py --game chess-kqk --iters 15

Each iteration:
  1. self-play: the current net plays N games against itself (PUCT + Dirichlet
     noise at the root, temperature 1 for the first moves) -> (state, pi, z)
  2. training: minimise (z - v)^2 - pi . log p   (+ weight decay)
  3. checkpoint the net (evaluated later by experiments/level2_*.py)
"""
import argparse
import json
import os
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from games import Chess, Connect4, random_endgame
from mcts import puct_search
from nets import PolicyValueNet, load_net, make_priors_fn, save_net


# ---------------------------------------------------------------- game setup
def curriculum(it):
    """Chess reverse curriculum: black king starts near a corner, then anywhere.
    Without it, ~95% of early self-play games are draws -> almost no value signal."""
    return 1 if it < 3 else 2 if it < 6 else 3 if it < 9 else 7


def make_initial(game, seed, it=99):
    if game == "connect4":
        return Connect4()
    rng = random.Random(seed)
    return random_endgame(rng, white_pieces={"chess-kqk": "Q", "chess-krk": "R"}[game],
                          max_plies=50, corner=curriculum(it))


GAME_CLS = {"connect4": Connect4, "chess-kqk": Chess, "chess-krk": Chess}
NET_SHAPE = {"connect4": (2, 6, 7, 7), "chess-kqk": (13, 8, 8, 4096), "chess-krk": (13, 8, 8, 4096)}


# ---------------------------------------------------------------- self-play
def self_play_game(args):
    game, net_path, n_sims, temp_moves, seed, it = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    cls = GAME_CLS[game]
    priors_fn = make_priors_fn(load_net(net_path), cls)
    state = make_initial(game, seed, it)
    history = []
    t = 0
    while not state.is_terminal():
        moves, visits = puct_search(state, priors_fn, n_sims, dirichlet_alpha=0.3 if game == "connect4" else 0.5, rng=rng)
        pi = np.zeros(cls.ACTION_SIZE, dtype=np.float32)
        for m, n in zip(moves, visits):
            pi[cls.move_index(m)] = n
        pi /= pi.sum()
        history.append((state.encode(), pi, state.to_play))
        if t < temp_moves:  # sample proportionally to visits -> diverse openings
            i = rng.choice(len(moves), p=visits / visits.sum())
        else:               # play the best move
            i = int(np.argmax(visits))
        state = state.play(moves[i])
        t += 1
    w = state.winner()
    samples = []
    for x, pi, player in history:
        z = 0.0 if w is None else (1.0 if w == player else -1.0)
        for xs, ps in cls.symmetries(x, pi):
            samples.append((xs, ps, z))
    return samples, w, t


# ---------------------------------------------------------------- training
def train(net, buffer, device, epochs, batch_size, lr):
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    data = list(buffer)
    X = torch.tensor(np.stack([d[0] for d in data]))
    P = torch.tensor(np.stack([d[1] for d in data]))
    Z = torch.tensor(np.array([d[2] for d in data], dtype=np.float32))
    stats = []
    for _ in range(epochs):
        perm = torch.randperm(len(data))
        for k in range(0, len(data), batch_size):
            idx = perm[k:k + batch_size]
            x, p, z = X[idx].to(device), P[idx].to(device), Z[idx].to(device)
            logits, v = net(x)
            loss_v = F.mse_loss(v, z)
            loss_p = -(p * F.log_softmax(logits, dim=1)).sum(1).mean()
            loss = loss_v + loss_p
            opt.zero_grad()
            loss.backward()
            opt.step()
            stats.append((loss_v.item(), loss_p.item()))
    net.eval()
    s = np.array(stats)
    return float(s[:, 0].mean()), float(s[:, 1].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="connect4", choices=list(GAME_CLS))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--games", type=int, default=100, help="self-play games per iteration")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--temp-moves", type=int, default=10)
    ap.add_argument("--buffer-iters", type=int, default=5, help="keep data of last k iterations")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = a.out or f"checkpoints/{a.game}"
    os.makedirs(out, exist_ok=True)
    device = "cpu"  # GTX 1060 (sm_61) unsupported by installed torch build
    in_ch, h, w, act = NET_SHAPE[a.game]
    net = PolicyValueNet(in_ch, h, w, act, a.channels, a.blocks).to(device)
    buffer, log = deque(), []
    per_iter = []

    for it in range(a.iters + 1):
        path = f"{out}/iter_{it:03d}.pt"
        save_net(net.to("cpu"), path)
        net.to(device)
        if it == a.iters:
            break
        t0 = time.time()
        jobs = [(a.game, path, a.sims, a.temp_moves, it * 100000 + g, it) for g in range(a.games)]
        new, results, lengths = [], [], []
        with ProcessPoolExecutor(a.workers) as ex:
            for samples, winner, n in ex.map(self_play_game, jobs):
                new.extend(samples)
                results.append(winner)
                lengths.append(n)
        per_iter.append(new)
        if len(per_iter) > a.buffer_iters:
            per_iter.pop(0)
        buffer = [s for chunk in per_iter for s in chunk]
        t1 = time.time()
        lv, lp = train(net, buffer, device, a.epochs, a.batch, a.lr)
        rec = dict(iter=it, selfplay_s=round(t1 - t0, 1), train_s=round(time.time() - t1, 1),
                   samples=len(buffer), loss_v=round(lv, 4), loss_p=round(lp, 4),
                   p0_wins=results.count(0), p1_wins=results.count(1), draws=results.count(None),
                   mean_len=round(float(np.mean(lengths)), 1),
                   corner=curriculum(it) if a.game != "connect4" else None)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        with open(f"{out}/log.json", "w") as f:
            json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
