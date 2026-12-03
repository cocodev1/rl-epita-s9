"""Explanatory diagrams for the slides (MCTS phases, AlphaZero loop)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from style import INK, INK2, S1, S2, S3, SURFACE, plt, save  # noqa: E402

GREY = "#c9c8c2"

# tree layout: node -> (x, y)
POS = {"r": (0, 3), "a": (-1, 2), "b": (1, 2), "c": (-1.5, 1), "d": (-0.5, 1),
       "e": (0.5, 1), "f": (-0.5, 0)}
EDGES = [("r", "a"), ("r", "b"), ("a", "c"), ("a", "d"), ("b", "e")]
PATH = ["r", "a", "d"]


def tree(ax, path=(), new=None, rollout=False, backup=False, ox=0):
    for u, v in EDGES + ([("d", "f")] if new else []):
        on = u in path and v in path or (new and v == "f")
        (x1, y1), (x2, y2) = POS[u], POS[v]
        ax.plot([x1 + ox, x2 + ox], [y1, y2], color=S1 if on else GREY, lw=3 if on else 2, zorder=1)
    for n, (x, y) in POS.items():
        if n == "f" and not new:
            continue
        col = S2 if n == "f" else (S1 if n in path else "white")
        ax.add_patch(Circle((x + ox, y), 0.22, fc=col, ec=S1 if n in path or n == "f" else GREY,
                            lw=2, zorder=2))
    if rollout:
        x, y = POS["f"]
        xs = [x + ox, x + ox + 0.25, x + ox - 0.15, x + ox + 0.2]
        ys = [y - 0.25, y - 0.7, y - 1.1, y - 1.5]
        ax.plot(xs, ys, color=S2, lw=2, ls=(0, (3, 2)), zorder=1)
        ax.text(xs[-1] + 0.1, ys[-1] - 0.05, "win / loss / draw", color=INK2, fontsize=11,
                va="center")
    if backup:
        for u, v in [("f", "d"), ("d", "a"), ("a", "r")]:
            (x1, y1), (x2, y2) = POS[u], POS[v]
            ax.add_patch(FancyArrowPatch((x1 + ox + 0.35, y1 + 0.1), (x2 + ox + 0.35, y2 - 0.1),
                                         arrowstyle="-|>", mutation_scale=16, color=S3, lw=2.5,
                                         connectionstyle="arc3,rad=-0.3", zorder=3))
        ax.text(ox + 0.95, 0.15, "N += 1\nW += reward", color=INK2, fontsize=11)


def mcts_phases():
    fig, ax = plt.subplots(figsize=(15, 4.6))
    ax.set_xlim(-2.2, 19); ax.set_ylim(-2, 3.9); ax.axis("off"); ax.grid(False)
    titles = ["1. Selection", "2. Expansion", "3. Simulation", "4. Backpropagation"]
    subs = ["descend with UCB1", "add one new child", "random playout to the end", "update stats on the path"]
    for k, (t, s) in enumerate(zip(titles, subs)):
        ox = k * 5
        ax.text(ox, 3.65, t, ha="center", fontsize=16, fontweight="bold", color=INK)
        ax.text(ox, -1.95, s, ha="center", fontsize=12, color=INK2)
        tree(ax, PATH, new=k >= 1, rollout=k == 2, backup=k == 3, ox=ox)
    save(fig, "mcts_phases")


def box(ax, x, y, w, h, text, col):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=SURFACE, ec=col, lw=2.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=13, color=INK)


def arrow(ax, p, q, label=None, rad=0.0, off=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=INK2, lw=2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, ha="center",
                fontsize=11.5, color=INK2)


def az_loop():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off"); ax.grid(False)
    box(ax, 2, 3.4, 3.0, 1.1, "Self-play\nPUCT search guided by net", S1)
    box(ax, 8, 3.4, 3.0, 1.1, "Replay buffer\n(state, π = visit counts, z)", S3)
    box(ax, 8, 1.0, 3.0, 1.1, "Train network f_θ(s) → (p, v)\nloss (z − v)² − π·log p", S2)
    box(ax, 2, 1.0, 3.0, 1.1, "New network\n(better priors & values)", S2)
    arrow(ax, (3.55, 3.4), (6.45, 3.4), "games", off=(0, 0.15))
    arrow(ax, (8, 2.82), (8, 1.58), "mini-batches", off=(0.75, 0))
    arrow(ax, (6.45, 1.0), (3.55, 1.0), "θ", off=(0, 0.15))
    arrow(ax, (2, 1.58), (2, 2.82), "stronger search", off=(-0.95, 0))
    save(fig, "az_loop")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    mcts_phases()
    az_loop()
