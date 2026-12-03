# MCTS & Self-Play pour les jeux à deux joueurs (Puissance 4 → Échecs)

Epita 2627 — Projet d'apprentissage par renforcement (Reinforcement Learning), groupe **Heuu** (Simon Arbiser, solo). 

* **Niveau 1 :** MCTS pur (UCT) sur Puissance 4, avec des rollouts aléatoires et heuristiques. Il est évalué contre un joueur aléatoire et contre d'autres agents MCTS, avec une étude des hyper-paramètres (nombre de simulations, constante d'exploration `c`, politique de rollout).
* **Niveau 2 :** un AlphaZero simplifié. Un ResNet politique + valeur guide une recherche PUCT et est entraîné sur des parties en self-play. Il est appliqué au Puissance 4 et à une variante réduite des échecs (Roi + Dame contre Roi, règles issues de `python-chess`). Les agents avec et sans le réseau sont comparés.

## Installation

```bash
python -m venv .venv && .venv/bin/pip install numpy torch matplotlib chess python-pptx
```

## Démo en direct (navigateur)

```bash
python demo.py          # ouvre http://localhost:8000
```

Jouez au Puissance 4 contre MCTS / AlphaZero en cliquant, ou regardez deux agents s'affronter. Sous le plateau, la page montre comment l'IA a réparti ses simulations entre les colonnes, sa probabilité de victoire estimée et le prior du réseau.

## Jouer dans le terminal

```bash
python play.py                                   # vous (X) contre MCTS(1000)
python play.py --p0 human --p1 az:200            # vous contre AlphaZero (dernier checkpoint)
python play.py --p0 mcts:400 --p1 random         # regarder deux agents
python play.py --game chess-kqk --p0 az:200 --p1 mcts:50 --seed 3
```

Les spécifications d'agents sont `human | random | mcts:<sims>[:<c>] | mcts-heur:<sims> | az:<sims>[:<checkpoint.pt>]`.

## Reproduire

```bash
python experiments/level1.py                                     # ~10 min, results/level1.json
python alphazero.py --game connect4 --iters 25 --games 100 --sims 80          # ~70 min sur CPU
python alphazero.py --game chess-kqk --iters 15 --games 100 --sims 50 --temp-moves 4 --blocks 3
python experiments/level2_connect4.py                            # results/level2_connect4.json
python experiments/level2_chess.py                               # results/level2_chess.json
python experiments/plots.py && python experiments/diagrams.py    # figures/
python make_slides.py                                            # slides/presentation.pptx
```

## Fichiers

| fichier | contenu |
|---|---|
| `games.py` | Interface de jeu. Puissance 4 en bitboard et un wrapper autour de `python-chess`, plus un générateur aléatoire de finales |
| `mcts.py` | `uct_search` (UCB1 + rollouts) et `puct_search` (guidé par le réseau) |
| `agents.py` | Agents Aléatoire, MCTS, AlphaZero et Humain |
| `arena.py` | Matchs en parallèle avec alternance des couleurs |
| `nets.py` | ResNet politique/valeur |
| `alphazero.py` | Boucle self-play → entraînement → checkpoint |
| `experiments/` | Scripts d'évaluation et graphiques |
