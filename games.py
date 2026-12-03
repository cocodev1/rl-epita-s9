"""Two-player, perfect-information games behind one small interface.

Every game state is immutable: `play(move)` returns a new state. The search code
only relies on these members:

    to_play            -> 0 or 1, the player about to move
    legal_moves()      -> list of moves
    play(move)         -> new state
    is_terminal()      -> bool
    winner()           -> 0, 1, or None (draw / not finished)
    rollout(rng, heur) -> winner of a (random / heuristic) playout from here

and, for the neural-network part (AlphaZero):

    encode()           -> np.float32 array fed to the network
    move_index(move)   -> int in [0, ACTION_SIZE)
    ACTION_SIZE
"""
import random

import numpy as np

# --------------------------------------------------------------------------- #
# Connect 4 — bitboard implementation (classic layout, cf. Pascal Pons).
# Column c uses bits c*7 .. c*7+5, bit c*7+6 is an always-empty sentinel.
# --------------------------------------------------------------------------- #
ROWS, COLS = 6, 7
_H1 = ROWS + 1
_BOTTOM = [1 << (c * _H1) for c in range(COLS)]
_TOP = [1 << (ROWS - 1 + c * _H1) for c in range(COLS)]
_BITS = np.array([[c * _H1 + r for c in range(COLS)] for r in range(ROWS)])  # [row][col]
_CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]


def _aligned(p: int) -> bool:
    """True if bitboard p contains 4 in a row (vertical, horizontal, 2 diagonals)."""
    for s in (1, _H1, _H1 - 1, _H1 + 1):
        m = p & (p >> s)
        if m & (m >> (2 * s)):
            return True
    return False


class Connect4:
    ACTION_SIZE = COLS
    __slots__ = ("pos", "mask", "moves", "won")

    def __init__(self, pos=0, mask=0, moves=0, won=False):
        self.pos = pos      # stones of the player to move
        self.mask = mask    # all stones
        self.moves = moves  # number of stones played
        self.won = won      # did the previous move win?

    # --- interface ---------------------------------------------------------
    @property
    def to_play(self) -> int:
        return self.moves & 1

    def legal_moves(self):
        if self.won:
            return []
        return [c for c in range(COLS) if not self.mask & _TOP[c]]

    def play(self, c):
        pos = self.pos ^ self.mask                 # now: stones of the next player
        mask = self.mask | (self.mask + _BOTTOM[c])
        return Connect4(pos, mask, self.moves + 1, _aligned(pos ^ mask))

    def is_terminal(self) -> bool:
        return self.won or self.moves == ROWS * COLS

    def winner(self):
        return (self.moves - 1) & 1 if self.won else None

    def rollout(self, rng: random.Random, heuristic: bool = False):
        """Play to the end with uniformly random moves (or a 1-ply heuristic:
        take an immediate win, else block the opponent's immediate win)."""
        pos, mask, moves, won = self.pos, self.mask, self.moves, self.won
        while True:
            if won:
                return (moves - 1) & 1
            if moves == ROWS * COLS:
                return None
            legal = [c for c in range(COLS) if not mask & _TOP[c]]
            c = None
            if heuristic:
                opp = pos ^ mask
                for col in legal:  # winning move for me?
                    if _aligned(pos | ((mask + _BOTTOM[col]) & ~mask)):
                        c = col
                        break
                else:
                    for col in legal:  # must block?
                        if _aligned(opp | ((mask + _BOTTOM[col]) & ~mask)):
                            c = col
                            break
            if c is None:
                c = rng.choice(legal)
            pos ^= mask
            mask |= mask + _BOTTOM[c]
            moves += 1
            won = _aligned(pos ^ mask)

    # --- neural network helpers -------------------------------------------
    def board(self) -> np.ndarray:
        """6x7 int array, row 0 = bottom. 1 = player 0 stones, 2 = player 1."""
        me = np.array([[(self.pos >> int(b)) & 1 for b in row] for row in _BITS])
        allm = np.array([[(self.mask >> int(b)) & 1 for b in row] for row in _BITS])
        opp = allm - me
        p0, p1 = (me, opp) if self.to_play == 0 else (opp, me)
        return p0 + 2 * p1

    def encode(self) -> np.ndarray:
        """2x6x7 planes from the point of view of the player to move."""
        me = np.array([[(self.pos >> int(b)) & 1 for b in row] for row in _BITS])
        allm = np.array([[(self.mask >> int(b)) & 1 for b in row] for row in _BITS])
        return np.stack([me, allm - me]).astype(np.float32)

    @staticmethod
    def move_index(c) -> int:
        return c

    @staticmethod
    def symmetries(x, pi):
        """Left-right mirror is a symmetry of Connect 4 (data augmentation)."""
        return [(x, pi), (x[:, :, ::-1].copy(), pi[::-1].copy())]

    def __str__(self):
        b = self.board()
        sym = {0: ".", 1: "X", 2: "O"}
        rows = [" ".join(sym[v] for v in b[r]) for r in range(ROWS - 1, -1, -1)]
        return "\n".join(rows + ["0 1 2 3 4 5 6"])


# --------------------------------------------------------------------------- #
# Chess — thin wrapper around python-chess (the rules engine is not ours).
# Used on reduced variants (endgames with few pieces) to keep compute small.
# --------------------------------------------------------------------------- #
try:
    import chess
except ImportError:  # chess part is optional
    chess = None


class Chess:
    ACTION_SIZE = 64 * 64  # from-square x to-square (promotions -> queen)
    __slots__ = ("board", "plies", "max_plies")

    def __init__(self, board=None, plies=0, max_plies=60):
        self.board = board if board is not None else chess.Board()
        self.plies = plies
        self.max_plies = max_plies

    @property
    def to_play(self) -> int:
        return 0 if self.board.turn == chess.WHITE else 1

    def legal_moves(self):
        if self.is_terminal():
            return []
        return list(self.board.legal_moves)

    def play(self, move):
        b = self.board.copy(stack=False)
        b.push(move)
        return Chess(b, self.plies + 1, self.max_plies)

    def is_terminal(self) -> bool:
        b = self.board
        return (self.plies >= self.max_plies or b.is_checkmate() or b.is_stalemate()
                or b.is_insufficient_material() or b.halfmove_clock >= 100)

    def winner(self):
        if self.board.is_checkmate():
            return 1 - self.to_play
        return None

    def rollout(self, rng: random.Random, heuristic: bool = False):
        b = self.board.copy(stack=False)
        plies = self.plies
        while True:
            if b.is_checkmate():
                return 1 if b.turn == chess.WHITE else 0
            if (plies >= self.max_plies or b.is_stalemate() or b.is_insufficient_material()):
                return None
            legal = list(b.legal_moves)
            mv = None
            if heuristic:  # play a mating move if there is one
                for m in legal:
                    b.push(m)
                    mate = b.is_checkmate()
                    b.pop()
                    if mate:
                        mv = m
                        break
            b.push(mv or rng.choice(legal))
            plies += 1

    # --- neural network helpers -------------------------------------------
    def encode(self) -> np.ndarray:
        """13x8x8: 6 white piece planes, 6 black piece planes, side-to-move plane."""
        x = np.zeros((13, 64), dtype=np.float32)
        for sq, piece in self.board.piece_map().items():
            x[piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6), sq] = 1.0
        if self.board.turn == chess.WHITE:
            x[12] = 1.0
        return x.reshape(13, 8, 8)

    @staticmethod
    def move_index(move) -> int:
        return move.from_square * 64 + move.to_square

    @staticmethod
    def symmetries(x, pi):
        return [(x, pi)]

    def __str__(self):
        return str(self.board)


def _corner_dist(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(min(f, 7 - f), min(r, 7 - r))


def random_endgame(rng: random.Random, white_pieces="Q", max_plies=60, corner=7) -> Chess:
    """Random legal position: white K + `white_pieces` vs lone black K, white to move.

    These "few pieces" variants are explicitly allowed by the subject (Level 2).
    `corner` < 7 restricts the black king to squares at Chebyshev distance <= corner
    from a corner (reverse curriculum: start close to mate, then widen)."""
    types = {"Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP, "N": chess.KNIGHT}
    while True:
        b = chess.Board(None)
        squares = rng.sample(range(64), 2 + len(white_pieces))
        if _corner_dist(squares[1]) > corner:
            continue
        b.set_piece_at(squares[0], chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(squares[1], chess.Piece(chess.KING, chess.BLACK))
        for sq, p in zip(squares[2:], white_pieces):
            b.set_piece_at(sq, chess.Piece(types[p], chess.WHITE))
        b.turn = chess.WHITE
        if b.is_valid() and not b.is_game_over():
            return Chess(b, 0, max_plies)
