"""4-tier Move Ordering for Alpha-Beta pruning.

Priority order (docs.md Section 2.2.2):
1. Hash / PV Move (from TT or previous Iterative Deepening layer)
2. Captures via MVV-LVA (plus promotion bonus)
3. Killer Moves (2 quiet moves causing beta cutoffs at the same ply)
4. History Heuristic (``History[from_sq][to_sq]`` beta-cutoff frequency table)
"""

from __future__ import annotations

from src.engine.types import (
    BB,
    BK,
    BN,
    BP,
    BQ,
    BR,
    EMPTY,
    WB,
    WK,
    WN,
    WP,
    WQ,
    WR,
    Move,
)

# Relative piece values aligned with docs.md Table 3.1 (scaled by 100).
PIECE_VALUES: tuple[int, ...] = (
    0,      # EMPTY
    100,    # WP
    305,    # WN
    330,    # WB
    500,    # WR
    900,    # WQ
    20000,  # WK
    100,    # BP
    305,    # BN
    330,    # BB
    500,    # BR
    900,    # BQ
    20000,  # BK
)

SCORE_HASH_MOVE: int = 1_000_000
SCORE_CAPTURE_BASE: int = 100_000
SCORE_PROMO_BASE: int = 50_000
SCORE_KILLER_0: int = 90_000
SCORE_KILLER_1: int = 80_000
_HISTORY_CAP: int = 70_000


class MoveOrderer:
    """Tracks Killer Moves and History Heuristic and sorts legal move lists."""

    def __init__(self, max_ply: int = 128) -> None:
        self.max_ply: int = max_ply
        self.killers: list[list[Move | None]] = [[None, None] for _ in range(max_ply)]
        self.history: list[int] = [0] * (64 * 64)

    def clear(self) -> None:
        """Reset killer moves and history table."""
        for slot in self.killers:
            slot[0] = None
            slot[1] = None
        self.history = [0] * (64 * 64)

    def record_killer(self, ply: int, move: Move) -> None:
        """Record a quiet move that caused a beta cutoff at ``ply``."""
        if 0 <= ply < self.max_ply:
            slot = self.killers[ply]
            if slot[0] != move:
                slot[1] = slot[0]
                slot[0] = move

    def record_history(self, move: Move, depth: int) -> None:
        """Accumulate beta-cutoff weight for a quiet move in ``History[from][to]``."""
        idx = (move.from_sq << 6) | move.to_sq
        new_val = self.history[idx] + depth * depth
        if new_val > _HISTORY_CAP:
            # Age table smoothly so scores stay below killer move priority.
            self.history = [h >> 1 for h in self.history]
            new_val = (new_val >> 1) + depth * depth
        self.history[idx] = new_val

    def score_move(
        self,
        squares: list[int],
        move: Move,
        ply: int,
        hash_move: Move | None,
        pv_move: Move | None,
    ) -> int:
        """Compute ordering priority score for a single move."""
        if hash_move is not None and move == hash_move:
            return SCORE_HASH_MOVE
        if pv_move is not None and move == pv_move:
            return SCORE_HASH_MOVE - 1

        from_sq = move.from_sq
        to_sq = move.to_sq
        victim = squares[to_sq]
        aggressor = squares[from_sq]

        if move.is_ep:
            victim = BP if aggressor == WP else WP

        if victim != EMPTY:
            score = SCORE_CAPTURE_BASE + 10 * PIECE_VALUES[victim] - PIECE_VALUES[aggressor]
            if move.promotion != EMPTY:
                score += PIECE_VALUES[move.promotion]
            return score

        if move.promotion != EMPTY:
            return SCORE_PROMO_BASE + PIECE_VALUES[move.promotion]

        if 0 <= ply < self.max_ply:
            k0, k1 = self.killers[ply]
            if k0 is not None and move == k0:
                return SCORE_KILLER_0
            if k1 is not None and move == k1:
                return SCORE_KILLER_1

        return self.history[(from_sq << 6) | to_sq]

    def order_moves(
        self,
        board,
        moves: list[Move],
        ply: int,
        hash_move: Move | None = None,
        pv_move: Move | None = None,
    ) -> list[Move]:
        """Return ``moves`` sorted from highest to lowest search priority."""
        squares = board.squares
        killers_at_ply = self.killers[ply] if 0 <= ply < self.max_ply else (None, None)
        k0, k1 = killers_at_ply
        history = self.history
        pv_vals = PIECE_VALUES

        def _key(move: Move) -> int:
            if hash_move is not None and move == hash_move:
                return SCORE_HASH_MOVE
            if pv_move is not None and move == pv_move:
                return SCORE_HASH_MOVE - 1
            victim = squares[move.to_sq]
            aggressor = squares[move.from_sq]
            if move.is_ep:
                victim = BP if aggressor == WP else WP
            if victim != EMPTY:
                s = SCORE_CAPTURE_BASE + 10 * pv_vals[victim] - pv_vals[aggressor]
                if move.promotion != EMPTY:
                    s += pv_vals[move.promotion]
                return s
            if move.promotion != EMPTY:
                return SCORE_PROMO_BASE + pv_vals[move.promotion]
            if k0 is not None and move == k0:
                return SCORE_KILLER_0
            if k1 is not None and move == k1:
                return SCORE_KILLER_1
            return history[(move.from_sq << 6) | move.to_sq]

        return sorted(moves, key=_key, reverse=True)

