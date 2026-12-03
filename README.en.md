# MCTS & Self-Play for two-player games (Connect 4 → Chess)

Epita 2627 — Reinforcement Learning project, group **Heuu**.

* **Level 1:** pure MCTS (UCT) on Connect 4, with random and heuristic rollouts. It is evaluated against a random player and against other MCTS agents, with a hyper-parameter study (number of simulations, exploration constant `c`, rollout policy).
* **Level 2:** a simplified AlphaZero. A policy + value ResNet guides a PUCT search and is trained on self-play games. It is applied to Connect 4 and to a reduced chess variant (K+Q vs K, rules from `python-chess`). Agents with and without the network are compared.

## Setup

```bash
python -m venv .venv && .venv/bin/pip install numpy torch matplotlib chess python-pptx
```

## Live demo (browser)

```bash
python demo.py          # opens http://localhost:8000
```

Play Connect 4 against MCTS / AlphaZero by clicking, or watch two agents play each other. Under the board, the page shows how the AI split its simulations between columns, its estimated win chance and the network prior.

## Play in the terminal

```bash
python play.py                                   # you (X) vs MCTS(1000)
python play.py --p0 human --p1 az:200            # you vs AlphaZero (last checkpoint)
python play.py --p0 mcts:400 --p1 random         # watch two agents
python play.py --game chess-kqk --p0 az:200 --p1 mcts:50 --seed 3
```

Agent specs are `human | random | mcts:<sims>[:<c>] | mcts-heur:<sims> | az:<sims>[:<checkpoint.pt>]`.

## Reproduce

```bash
python experiments/level1.py                                     # ~10 min, results/level1.json
python alphazero.py --game connect4 --iters 25 --games 100 --sims 80          # ~70 min CPU
python alphazero.py --game chess-kqk --iters 15 --games 100 --sims 50 --temp-moves 4 --blocks 3
python experiments/level2_connect4.py                            # results/level2_connect4.json
python experiments/level2_chess.py                               # results/level2_chess.json
python experiments/plots.py && python experiments/diagrams.py    # figures/
python make_slides.py                                            # slides/presentation.pptx
```

## Files

| file | content |
|---|---|
| `games.py` | Game interface. Bitboard Connect 4 and a `python-chess` wrapper, plus a random endgame generator |
| `mcts.py` | `uct_search` (UCB1 + rollouts) and `puct_search` (network-guided) |
| `agents.py` | Random, MCTS, AlphaZero and Human agents |
| `arena.py` | Parallel matches with colours alternated |
| `nets.py` | Policy/value ResNet |
| `alphazero.py` | Self-play → train → checkpoint loop |
| `experiments/` | Evaluation scripts and plots |
