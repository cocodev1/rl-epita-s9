"""Make all figures from results/*.json and checkpoints/*/log.json.

    python experiments/plots.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import GRID, INK2, S1, S2, S3, plt, save  # noqa: E402


def ci(p, n):
    return 1.96 * np.sqrt(np.maximum(p * (1 - p), 1e-9) / n)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def level1(R):
    # vs random
    d = R["vs_random"]
    x = np.array([int(k) for k in d]); y = np.array([v["score"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(x, y, yerr=ci(y, 100), color=S1, marker="o", capsize=3)
    ax.set_xscale("log"); ax.set_ylim(0.3, 1.04)
    ax.set_xlabel("simulations per move (log)"); ax.set_ylabel("score vs Random")
    ax.set_title("MCTS vs random player")
    for xi, yi in zip(x, y):
        if xi in (1, 10, 100):
            ax.annotate(f"{yi:.0%}", (xi, yi), textcoords="offset points", xytext=(6, -14), color=INK2)
    save(fig, "l1_vs_random")

    # number of simulations
    d = R["sims"]
    x = np.array([int(k) for k in d]); y = np.array([v["score"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.errorbar(x, y, yerr=ci(y, 100), color=S1, marker="o", capsize=3)
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels(x)
    ax.set_ylim(0, 1)
    ax.set_xlabel("simulations per move"); ax.set_ylabel("score vs MCTS(200)")
    ax.set_title("More simulations = stronger play")
    save(fig, "l1_sims")

    # exploration constant
    d = R["c"]
    x = np.array([float(k) for k in d]); y = np.array([v["score"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.axvspan(0.5, 2.0, color=GRID, alpha=0.6, lw=0)
    ax.errorbar(x, y, yerr=ci(y, 100), color=S1, marker="o", capsize=3)
    ax.set_ylim(0, 1)
    ax.set_xlabel("UCB1 exploration constant c"); ax.set_ylabel("score vs c = √2")
    ax.set_title("Exploration constant (400 sims)")
    ax.annotate("c = 0: pure greedy", (0, y[0]), textcoords="offset points", xytext=(8, 0), color=INK2)
    ax.annotate("flat plateau 0.5 ≤ c ≤ 2", (0.55, 0.9), color=INK2)
    save(fig, "l1_c")

    # heuristic rollouts
    d = R["heuristic"]
    labels = [f"{k} sims" for k in d]; y = np.array([v["score"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.bar(labels, y, color=S1, width=0.55, yerr=ci(y, 100), capsize=3,
                  error_kw=dict(ecolor=INK2))
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    for b, v in zip(bars, y):
        ax.text(b.get_x() + b.get_width() / 2, 0.06, f"{v:.0%}", ha="center", color="white",
                fontweight="bold")
    ax.set_ylim(0, 1); ax.set_ylabel("score of heuristic vs random rollouts")
    ax.set_title("Smarter rollouts (win / block) help")
    save(fig, "l1_heuristic")


def training(log, name, title):
    it = [r["iter"] for r in log]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    axs[0].plot(it, [r["loss_v"] for r in log], color=S1, marker="o", ms=4)
    axs[0].set_title("value loss (MSE)")
    axs[1].plot(it, [r["loss_p"] for r in log], color=S1, marker="o", ms=4)
    axs[1].set_title("policy loss (cross-entropy)")
    if name == "connect4":
        axs[2].plot(it, [r["draws"] for r in log], color=S1, marker="o", ms=4)
        axs[2].set_title("draws per 100 self-play games")
    else:
        axs[2].plot(it, [r["p0_wins"] for r in log], color=S1, marker="o", ms=4)
        axs[2].set_title("self-play mates per 100 games")
    for ax in axs:
        ax.set_xlabel("iteration")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    save(fig, f"train_{name}")


def level2_c4(R):
    c = R["curve"]
    it = np.array([int(k) for k in c])
    a = np.array([v["az80_vs_mcts400"]["score"] for v in c.values()])
    p = np.array([v["policy_vs_mcts100"]["score"] for v in c.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(it, a, yerr=ci(a, 50), color=S1, marker="o", capsize=3)
    ax.errorbar(it, p, yerr=ci(p, 50), color=S2, marker="s", capsize=3)
    ax.legend(["AZ(80) vs MCTS(400)", "policy-only vs MCTS(100)"], loc="upper left")
    ax.set_xlim(-1, it[-1] + 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("self-play iteration"); ax.set_ylabel("score")
    ax.set_title("Self-play makes the agent stronger")
    save(fig, "l2_c4_curve")

    d = R["equal_sims"]
    n = [int(k) for k in d]; y = np.array([v["score"] for v in d.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.bar([f"{k} sims" for k in n], y, color=S1, width=0.55, yerr=ci(y, 50), capsize=3,
                  error_kw=dict(ecolor=INK2))
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    for b, v in zip(bars, y):
        ax.text(b.get_x() + b.get_width() / 2, 0.06, f"{v:.0%}", ha="center", color="white",
                fontweight="bold")
    ax.set_ylim(0, 1.05); ax.set_ylabel("score of AZ vs pure MCTS")
    ax.set_title("Same budget: with vs without network")
    save(fig, "l2_c4_equal")


def level2_chess(R):
    names = ["Random", "MCTS\n50", "MCTS\n200", "MCTS\n800", "AZ net\nonly", "AZ\n50", "AZ\n200"]
    vals = [R["random"]["mate_rate"]] + [R["mcts"][k]["mate_rate"] for k in ["50", "200", "800"]] + \
           [R["az_final"][k]["mate_rate"] for k in ["0", "50", "200"]]
    cols = [INK2] + [S1] * 3 + [S2] * 3
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars = ax.bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", color=INK2)
    ax.set_ylim(0, 1.1); ax.set_ylabel("mate rate (≤ 50 plies)")
    ax.set_title("K+Q vs K: without vs with network")
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=S1, label="pure MCTS (random rollouts)"),
                       mp.Patch(color=S2, label="AlphaZero (PUCT + net)")], loc="upper left")
    save(fig, "l2_chess")

    c = R["curve"]
    it = np.array([int(k) for k in c]); y = np.array([v["mate_rate"] for v in c.values()])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.errorbar(it, y, yerr=ci(y, 60), color=S2, marker="o", capsize=3)
    ax.set_ylim(0, 1.05); ax.set_xlabel("self-play iteration"); ax.set_ylabel("mate rate, AZ(50)")
    ax.set_title("K+Q vs K: learning curve")
    save(fig, "l2_chess_curve")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    if (R := load("results/level1.json")):
        level1(R)
    if (L := load("checkpoints/connect4/log.json")):
        training(L, "connect4", "AlphaZero self-play training — Connect 4")
    if (L := load("checkpoints/chess-kqk/log.json")):
        training(L, "chess", "AlphaZero self-play training — K+Q vs K")
    if (R := load("results/level2_connect4.json")):
        level2_c4(R)
    if (R := load("results/level2_chess.json")):
        level2_chess(R)
    print(sorted(os.listdir("figures")))
