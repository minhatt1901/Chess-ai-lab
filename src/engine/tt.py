"""Fixed-size Zobrist Transposition Table (2^20 entries, Depth-Preferred).

Supports:
- Bound flags: EXACT, LOWERBOUND, UPPERBOUND
- Ply-normalized Mate scores so stored mate distance stays accurate
- Optional ``pv_tail`` tuple so TD-Leaf(lambda) retains leaf nodes across TT cutoffs
- Sparse fast ``clear()`` for clearing TT between Self-Play games
"""

from __future__ import annotations

from dataclasses import dataclass

from src.engine.types import Move

DEFAULT_TT_SIZE: int = 1 << 20  # 1,048,576 entries

FLAG_EXACT: int = 0
FLAG_LOWERBOUND: int = 1
FLAG_UPPERBOUND: int = 2

# Leaf evaluations use tanh(...) in [-1, 1], so mate scores sit far outside that range.
MATE_SCORE: float = 1000.0
MATE_THRESHOLD: float = 900.0


def normalize_score_for_store(score: float, ply: int) -> float:
    """Convert a search score relative to root into a node-relative score for TT storage."""
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def denormalize_score_for_probe(score: float, ply: int) -> float:
    """Restore a TT-stored score back to root-relative mate distance."""
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


@dataclass(slots=True)
class TTEntry:
    """Single entry in the transposition table."""

    key: int
    depth: int
    score: float
    best_move: Move | None
    flag: int
    pv_tail: tuple[Move, ...] = ()


class TranspositionTable:
    """Static-size hash table indexed by ``key & (size - 1)``."""

    def __init__(self, size: int = DEFAULT_TT_SIZE) -> None:
        if size <= 0 or (size & (size - 1)) != 0:
            raise ValueError(f"TranspositionTable size must be a power of 2, got {size}")
        self.size: int = size
        self.mask: int = size - 1
        self._table: list[TTEntry | None] = [None] * size
        self._used_indices: list[int] = []
        self._sparse_threshold: int = size >> 3

        # Diagnostics
        self.probes: int = 0
        self.hits: int = 0
        self.stores: int = 0
        self.collisions: int = 0

    @property
    def hit_rate(self) -> float:
        """Percentage of TT probes that produced a usable cutoff."""
        if self.probes == 0:
            return 0.0
        return (self.hits / self.probes) * 100.0

    def reset_stats(self) -> None:
        """Reset diagnostic counters without clearing stored entries."""
        self.probes = 0
        self.hits = 0
        self.stores = 0
        self.collisions = 0

    def clear(self) -> None:
        """Clear all table entries and reset counters (called after each Self-Play game)."""
        table = self._table
        if len(self._used_indices) <= self._sparse_threshold:
            for idx in self._used_indices:
                table[idx] = None
        else:
            self._table = [None] * self.size
        self._used_indices.clear()
        self.reset_stats()

    def probe(
        self,
        key: int,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> tuple[bool, float | None, TTEntry | None]:
        """Look up ``key`` in the TT.

        Returns ``(is_cutoff, cutoff_score, entry)``:
        - ``entry`` is returned whenever ``entry.key == key`` so search can still reuse ``best_move``.
        - ``is_cutoff`` is True only when ``entry.depth >= depth`` and the bound flag allows pruning.
        """
        self.probes += 1
        entry = self._table[key & self.mask]
        if entry is None or entry.key != key:
            return False, None, None

        if entry.depth >= depth:
            score = denormalize_score_for_probe(entry.score, ply)
            flag = entry.flag
            if flag == FLAG_EXACT:
                self.hits += 1
                return True, score, entry
            if flag == FLAG_LOWERBOUND and score >= beta:
                self.hits += 1
                return True, score, entry
            if flag == FLAG_UPPERBOUND and score <= alpha:
                self.hits += 1
                return True, score, entry

        return False, None, entry

    def get_move(self, key: int) -> Move | None:
        """Return cached best move for ``key`` (used for move ordering / PV reconstruction)."""
        entry = self._table[key & self.mask]
        if entry is not None and entry.key == key:
            return entry.best_move
        return None

    def store(
        self,
        key: int,
        depth: int,
        score: float,
        flag: int,
        best_move: Move | None,
        ply: int,
        pv_tail: tuple[Move, ...] = (),
    ) -> None:
        """Store an entry using Depth-Preferred replacement (``depth >= existing.depth``)."""
        idx = key & self.mask
        existing = self._table[idx]
        if existing is None:
            self._used_indices.append(idx)
        elif existing.key != key:
            self.collisions += 1
            if depth < existing.depth:
                return
        elif depth < existing.depth:
            return

        stored_score = normalize_score_for_store(score, ply)
        self._table[idx] = TTEntry(
            key=key,
            depth=depth,
            score=stored_score,
            best_move=best_move,
            flag=flag,
            pv_tail=pv_tail,
        )
        self.stores += 1

