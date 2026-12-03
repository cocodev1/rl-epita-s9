"""Build the presentation (slides/presentation.pptx) from figures + results JSON.

    python make_slides.py && soffice --headless --convert-to pdf --outdir slides slides/presentation.pptx
"""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

R1 = json.load(open("results/level1.json"))
R2 = json.load(open("results/level2_connect4.json"))
R3 = json.load(open("results/level2_chess.json"))
LOG4 = json.load(open("checkpoints/connect4/log.json"))
LOGC = json.load(open("checkpoints/chess-kqk/log.json"))

INK, INK2, BLUE, ORANGE, AQUA = "0b0b0b", "52514e", "2a78d6", "eb6834", "1baf7a"
SURF, PANEL = "fcfcfb", "f1f0ec"
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]
N_SLIDES = []


def rgb(h):
    return RGBColor.from_string(h)


def text(slide, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, font=FONT):
    """runs: str, or list of paragraphs; each paragraph a str or list of (text, opts) tuples."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    paras = [runs] if isinstance(runs, str) else runs
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = rgb(o.get("color", color))
        para.space_after = Pt(o.get("after", 6) if paras else 6)
    return tb


def bullets(slide, x, y, w, h, items, size=20):
    paras = []
    for it in items:
        if isinstance(it, tuple):  # (level, text)
            lvl, t = it
        else:
            lvl, t = 0, it
        mark = "•  " if lvl == 0 else "–  "
        paras.append([(("      " * lvl) + mark, {"color": BLUE if lvl == 0 else INK2, "size": size}),
                      (t, {"color": INK if lvl == 0 else INK2, "size": size - 2 * lvl, "after": 10})])
    return text(slide, x, y, w, h, paras, size=size)


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def new_slide(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, W, H, SURF)
    rect(s, 0, 0, Inches(0.18), H, BLUE)
    if kicker:
        text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), kicker.upper(), size=13,
             color=BLUE, bold=True)
    text(s, Inches(0.6), Inches(0.62), Inches(12.2), Inches(0.9), title, size=32, bold=True)
    N_SLIDES.append(s)
    text(s, Inches(12.2), Inches(7.0), Inches(0.9), Inches(0.35), str(len(N_SLIDES)), size=12,
         color=INK2, align=PP_ALIGN.RIGHT)
    text(s, Inches(0.6), Inches(7.0), Inches(9), Inches(0.35),
         "MCTS & Self-Play — Epita RL 2026-27", size=12, color=INK2)
    return s


def image(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, x, y, w, h)


def callout(slide, x, y, w, h, title, body, col=BLUE, size=17):
    rect(slide, x, y, w, h, PANEL)
    rect(slide, x, y, Inches(0.08), h, col)
    text(slide, x + Inches(0.25), y + Inches(0.12), w - Inches(0.35), Inches(0.5), title,
         size=size + 1, bold=True, color=col)
    return text(slide, x + Inches(0.25), y + Inches(0.6), w - Inches(0.35), h - Inches(0.7),
                body, size=size, color=INK)


def pct(x):
    return f"{100 * x:.0f}%"


# ---------------------------------------------------------------- 1. Title
s = prs.slides.add_slide(BLANK)
N_SLIDES.append(s)
rect(s, 0, 0, W, H, "14213d")
rect(s, Inches(0.8), Inches(3.55), Inches(1.4), Inches(0.08), ORANGE)
text(s, Inches(0.8), Inches(1.5), Inches(11.5), Inches(2), [
    [("MCTS & Self-Play", {"size": 54, "bold": True, "color": "ffffff"})],
    [("for two-player games: Connect 4 → Chess", {"size": 30, "color": "c9d6f0"})]])
text(s, Inches(0.8), Inches(3.9), Inches(11), Inches(1.5), [
    [("From UCB1 bandits to a small AlphaZero", {"size": 22, "color": "ffffff"})],
    [("Group Heuu  ·  Epita 2627 — Reinforcement Learning", {"size": 18, "color": "9fb0d0"})]])

# ---------------------------------------------------------------- 2. Problem
s = new_slide("Why tree search, and not a Q-table?", "Context")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.6), Inches(5), [
    "Two players, perfect information, zero-sum: win = +1, draw = 0, loss = −1",
    "Tabular Q-learning (session 3) needs one entry per state…",
    (1, "Connect 4: ≈ 4.5 × 10¹² positions"),
    (1, "Chess: ≈ 10⁴⁴ positions"),
    "But we have a perfect model: the rules. We can simulate the future → planning",
    "Monte Carlo Tree Search: build a search tree only where it matters, guided by bandits",
])
callout(s, Inches(7.6), Inches(1.7), Inches(5.1), Inches(4.6), "Project roadmap", [
    [("Level 1 — Connect 4", {"bold": True})],
    "Pure MCTS (UCT), random / heuristic rollouts. Win rates vs random and vs MCTS, hyper-parameter study.",
    [("Level 2 — Self-play + network", {"bold": True})],
    "AlphaZero-style policy + value net replacing rollouts. Connect 4 first, then chess on a reduced variant (K+Q vs K).",
    [("Engines are not ours: ", {"bold": True}), ("python-chess for chess rules; a 60-line bitboard for Connect 4.", {})],
], size=16)

# ---------------------------------------------------------------- 3. Bandits -> UCT
s = new_slide("From bandits to trees: UCB1 → UCT", "Link with session 2")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.5), Inches(5), [
    "At each node, choosing a move = a multi-armed bandit",
    "UCB1: optimism in the face of uncertainty",
    (1, "exploit: average reward of the move"),
    (1, "explore: bonus that shrinks as the move is tried"),
    "UCT (Kocsis & Szepesvári 2006) = UCB1 applied recursively at every node of the tree",
    "Converges to the minimax move as simulations → ∞",
])
rect(s, Inches(7.4), Inches(2.0), Inches(5.4), Inches(2.2), PANEL)
text(s, Inches(7.4), Inches(2.25), Inches(5.4), Inches(1.6), [
    [("a* = argmax  ", {"size": 20}), ("Wᵢ/Nᵢ", {"size": 20, "color": BLUE}),
     (" + ", {"size": 20}), ("c·√(ln N / Nᵢ)", {"size": 20, "color": ORANGE})],
], align=PP_ALIGN.CENTER, font="DejaVu Sans")
text(s, Inches(7.4), Inches(3.35), Inches(5.4), Inches(0.7), [
    [("exploitation", {"color": BLUE, "bold": True, "size": 17}), ("                    ", {}),
     ("exploration", {"color": ORANGE, "bold": True, "size": 17})]], align=PP_ALIGN.CENTER)
text(s, Inches(7.4), Inches(4.5), Inches(5.4), Inches(1.6),
     "Wᵢ = total reward of child i, Nᵢ = its visits, N = parent visits. "
     "c balances the two terms — studied experimentally later.", size=16, color=INK2)

# ---------------------------------------------------------------- 4. MCTS phases
s = new_slide("MCTS: four phases, repeated n times per move", "Algorithm")
image(s, "figures/mcts_phases.png", Inches(0.5), Inches(1.6), w=Inches(12.3))
text(s, Inches(0.6), Inches(5.55), Inches(12.2), Inches(1.4), [
    [("Final move = most visited child of the root. ", {"bold": True}),
     ("Rewards are stored from the point of view of the player who moved into the node "
      "(1 / 0.5 / 0), so every level maximises for its own player: negamax for free.", {})],
    [("The rollout result is a Monte Carlo return (session 3: MC vs bootstrapping).", {"color": INK2})],
], size=18)

# ---------------------------------------------------------------- 5. Implementation
t = R1["time_per_move_s"]
s = new_slide("Implementation", "Code")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.3), Inches(5), [
    "Python, one generic game interface",
    (1, "legal_moves(), play(m), winner(), rollout()"),
    (1, "same MCTS code runs on Connect 4 and chess"),
    "Connect 4 as two 64-bit bitboards → fast rollouts",
    (1, f"1 600 simulations in {1000 * t['1600']:.0f} ms per move"),
    "Arena: parallel matches (4 processes), colours alternated, fixed seeds",
    "play.py: human vs agent or agent vs agent",
])
rect(s, Inches(7.2), Inches(1.7), Inches(5.6), Inches(4.7), "1e1e1e")
text(s, Inches(7.4), Inches(1.85), Inches(5.3), Inches(4.5), [
    [("games.py", {"color": "9cdcfe"}), ("      Connect4 · Chess wrapper", {"color": "8a8a8a"})],
    [("mcts.py", {"color": "9cdcfe"}), ("       uct_search · puct_search", {"color": "8a8a8a"})],
    [("agents.py", {"color": "9cdcfe"}), ("     Random · MCTS · AZ · Human", {"color": "8a8a8a"})],
    [("arena.py", {"color": "9cdcfe"}), ("      play_game · match", {"color": "8a8a8a"})],
    [("nets.py", {"color": "9cdcfe"}), ("       ResNet policy + value", {"color": "8a8a8a"})],
    [("alphazero.py", {"color": "9cdcfe"}), ("  self-play training loop", {"color": "8a8a8a"})],
    [("experiments/", {"color": "9cdcfe"}), ("  level1 · level2_* · plots", {"color": "8a8a8a"})],
    [("", {})],
    [("$ ", {"color": "8a8a8a"}), ("python play.py --p1 mcts:1600", {"color": "d4d4d4"})],
    [("$ ", {"color": "8a8a8a"}), ("python play.py --p1 az:200", {"color": "d4d4d4"})],
], size=13, font="DejaVu Sans Mono")

# ---------------------------------------------------------------- 6. L1 vs random + sims
vr, sm = R1["vs_random"], R1["sims"]
s = new_slide("Level 1 — pure MCTS wins, and scales with simulations", "Results · Connect 4")
image(s, "figures/l1_vs_random.png", Inches(0.4), Inches(1.55), w=Inches(6.2))
image(s, "figures/l1_sims.png", Inches(6.75), Inches(1.55), w=Inches(6.2))
text(s, Inches(0.6), Inches(5.6), Inches(12.2), Inches(1.3), [
    [("vs Random: ", {"bold": True}),
     (f"{pct(vr['10']['score'])} with 10 sims, {pct(vr['100']['score'])} with 100, "
      f"{pct(vr['400']['score'])} with 400 (100 games each, colours alternated).", {})],
    [("vs MCTS(200): ", {"bold": True}),
     (f"doubling the budget keeps paying — 3 200 sims scores {pct(sm['3200']['score'])}, "
      f"at {1000 * t['3200']:.0f} ms per move. Error bars: 95% CI.", {})],
], size=17)

# ---------------------------------------------------------------- 7. c + heuristic
c, hz = R1["c"], R1["heuristic"]
s = new_slide("Level 1 — exploration constant and rollout policy", "Hyper-parameters")
image(s, "figures/l1_c.png", Inches(0.4), Inches(1.55), w=Inches(6.2))
image(s, "figures/l1_heuristic.png", Inches(6.75), Inches(1.55), w=Inches(6.2))
text(s, Inches(0.6), Inches(5.6), Inches(12.2), Inches(1.3), [
    [("c = 0 is greedy and collapses ", {"bold": True}),
     (f"({pct(c['0.0']['score'])}); c too large wastes simulations on bad moves "
      f"({pct(c['5.0']['score'])} at c = 5). Anything in 0.5–2 is statistically equivalent.", {})],
    [("Heuristic rollouts ", {"bold": True}),
     (f"(take a win, block a loss) score {pct(hz['400']['score'])}–{pct(hz['1600']['score'])} against random "
      "rollouts: better simulations = better value estimates.", {})],
], size=17)

# ---------------------------------------------------------------- 8. Limits of pure MCTS
fp = R1["first_player"]
s = new_slide("What pure MCTS cannot do", "Towards Level 2")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.5), Inches(5), [
    "Every search starts from zero: nothing is learned between moves or games",
    "Random rollouts are a very noisy value estimate, especially in long games (chess)",
    "Branching factor: 7 in Connect 4, ~35 in chess → the tree stays shallow",
    f"Equal agents: first player scores {pct(fp['score'])} — no detectable first-move edge, "
    "whereas perfect play wins for the first player",
])
callout(s, Inches(7.5), Inches(1.7), Inches(5.3), Inches(3.6), "Note from the subject", [
    "Self-play with random rollouts does not improve the agent: there is nothing to train.",
    [("Self-play only helps if its games train a model — ", {}),
     ("a policy + value network.", {"bold": True})],
], col=ORANGE, size=17)

# ---------------------------------------------------------------- 9. AlphaZero
s = new_slide("Level 2 — AlphaZero: a network inside the search", "Self-play + deep learning")
image(s, "figures/az_loop.png", Inches(6.4), Inches(1.6), w=Inches(6.6))
bullets(s, Inches(0.6), Inches(1.6), Inches(5.8), Inches(3.6), [
    "f_θ(s) = (p, v): policy prior over moves + value of the position",
    "No rollouts: the leaf is evaluated by v",
    "PUCT selection: p guides exploration",
    "Target π = MCTS visit counts → search acts as a policy improvement operator",
    "Target z = final game result",
], size=18)
rect(s, Inches(0.6), Inches(5.2), Inches(12.2), Inches(1.45), PANEL)
text(s, Inches(0.7), Inches(5.3), Inches(12), Inches(1), [
    [("PUCT:  a* = argmax  Q(s,a) + c · ", {"size": 20}), ("P(s,a)", {"size": 20, "color": BLUE}),
     (" · √N(s) / (1 + N(s,a))", {"size": 20})],
    [("loss = (z − v)² − π·log p + λ‖θ‖²", {"size": 20, "color": ORANGE})],
], align=PP_ALIGN.CENTER, font="DejaVu Sans")

# ---------------------------------------------------------------- 10. Training C4
g0, gl = LOG4[0], LOG4[-1]
tot_min = sum(r["selfplay_s"] + r["train_s"] for r in LOG4) / 60
s = new_slide("Training on Connect 4", "Self-play · CPU only")
image(s, "figures/train_connect4.png", Inches(0.4), Inches(1.5), w=Inches(12.5))
bullets(s, Inches(0.6), Inches(5.0), Inches(12.2), Inches(2), [
    f"{len(LOG4)} iterations × 100 self-play games, 80 PUCT simulations per move, "
    f"ResNet 4 blocks × 64 channels, buffer = last 5 iterations, left/right mirror augmentation",
    f"≈ {tot_min:.0f} min on 4 CPU cores. Games get longer ({g0['mean_len']} → {gl['mean_len']} plies) "
    f"and draws rise ({g0['draws']} → {gl['draws']}): both sides defend better",
], size=17)

# ---------------------------------------------------------------- 11. Results C4
cur = R2["curve"]
last = cur[max(cur, key=int)]
eq, big = R2["equal_sims"], R2["az100_vs_mcts"]
s = new_slide("Level 2 results — the network is worth many rollouts", "Results · Connect 4")
image(s, "figures/l2_c4_curve.png", Inches(0.4), Inches(1.55), w=Inches(6.2))
image(s, "figures/l2_c4_equal.png", Inches(6.75), Inches(1.55), w=Inches(6.2))
text(s, Inches(0.6), Inches(5.6), Inches(12.2), Inches(1.3), [
    [("Iteration 0 → final: ", {"bold": True}),
     (f"AZ(80) vs MCTS(400) goes from {pct(cur['0']['az80_vs_mcts400']['score'])} to "
      f"{pct(last['az80_vs_mcts400']['score'])}; the raw network with no search beats Random "
      f"{pct(R2['policy_vs_random']['score'])}.", {})],
    [("AZ with 100 sims vs pure MCTS: ", {"bold": True}),
     (f"{pct(big['400']['score'])} vs 400 sims, {pct(big['1600']['score'])} vs 1 600, "
      f"{pct(big['6400']['score'])} vs 6 400 → 100 network-guided sims ≈ 400–1 600 rollout sims.", {})],
], size=17)

# ---------------------------------------------------------------- 12. Chess
mc, azf = R3["mcts"], R3["az_final"]
s = new_slide("Level 2 on chess: K + Q vs K", "Reduced variant · python-chess")
image(s, "figures/l2_chess.png", Inches(6.3), Inches(1.5), w=Inches(6.7))
bullets(s, Inches(0.6), Inches(1.6), Inches(5.6), Inches(4.2), [
    "Reduced variant (allowed by the subject): random K+Q vs K positions, 50-ply limit",
    "Input 13 × 8 × 8 planes, policy over 64 × 64 from–to moves",
    "Sparse reward: first run, ~95% of self-play games were draws → value net learns nothing",
    "Fix: reverse curriculum (black king starts near a corner, then anywhere) — cf. session 5, Go-Explore",
    f"{len(LOGC)} iterations × 100 games, 50 sims · test: 60 unseen positions vs MCTS(50) defender",
], size=16)
text(s, Inches(0.6), Inches(5.75), Inches(12.2), Inches(1.2), [
    [("Same budget: ", {"bold": True}),
     (f"50 sims → {pct(mc['50']['mate_rate'])} mates without network vs {pct(azf['50']['mate_rate'])} with; "
      f"200 sims → {pct(mc['200']['mate_rate'])} vs {pct(azf['200']['mate_rate'])}. ", {}),
     ("Pure MCTS needs 800 sims ", {"bold": True}),
     (f"({pct(mc['800']['mate_rate'])}) to match AZ(200): the network is still undertrained after ~45 min.", {})],
], size=17)

# ---------------------------------------------------------------- 14. Conclusion
s = new_slide("Conclusion & limits", "Wrap-up")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.4), Inches(5), [
    "Level 1 done: MCTS beats random from ~25 sims; strength grows with budget; c ∈ [0.5, 2]",
    "Level 2 done: self-play + policy/value net ≫ rollouts at equal budget, on Connect 4 and on K+Q vs K",
    "Self-play only pays because it trains a network",
    "Sparse rewards (chess endgame) need help: a curriculum on start positions",
], size=19)
callout(s, Inches(7.3), Inches(1.7), Inches(5.5), Inches(4.4), "Limits & next steps", [
    "Small compute: 4 CPU cores, ~1 h of self-play — far from AlphaZero (5 000 TPUs)",
    "Chess only on an endgame; full chess needs far more games and a larger net",
    "Next: batched / parallel leaf evaluation on GPU, tree reuse between moves, Elo rating, "
    "compare against a solved Connect 4 solver",
], col=ORANGE, size=17)

# ---------------------------------------------------------------- 15. References
s = new_slide("References & demo", "Thanks!")
bullets(s, Inches(0.6), Inches(1.6), Inches(12), Inches(4), [
    "Kocsis & Szepesvári — Bandit based Monte-Carlo Planning (UCT), ECML 2006",
    "Browne et al. — A Survey of Monte Carlo Tree Search Methods, IEEE TCIAIG 2012",
    "Silver et al. — Mastering the game of Go with deep neural networks and tree search, Nature 2016",
    "Silver et al. — Mastering Chess and Shogi by Self-Play with a General RL Algorithm, 2017",
    "Course sessions 2 – 6 (bandits, Q-learning, policy gradient, curiosity, world models)",
], size=18)
rect(s, Inches(0.6), Inches(5.3), Inches(12.2), Inches(1.0), "1e1e1e")
text(s, Inches(0.85), Inches(5.5), Inches(12), Inches(0.7), [
    [("$ ", {"color": "8a8a8a"}), ("python demo.py", {"color": "d4d4d4"}),
     ("      # live demo in the browser: try to beat it!", {"color": "6a9955"})]], size=20, font="DejaVu Sans Mono")

os.makedirs("slides", exist_ok=True)
prs.save("slides/presentation.pptx")
print("slides:", len(prs.slides))
