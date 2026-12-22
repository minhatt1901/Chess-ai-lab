"""Negamax Alpha-Beta search with Iterative Deepening, Move Ordering, and Zobrist TT.

Design strictly follows docs.md Sections 2.2 & 3.3:
- Hard stop at ``d = 0`` (no Quiescence Search).
- Checks threefold repetition and 50-move draw BEFORE probing the Transposition Table
  (prevents Graph History Interaction bugs) and does not store repetition draws in TT.
- Supports toggling ``use_move_ordering`` and ``use_tt`` for ablation benchmarks.
- Collects the Principal Variation (PV) and leaf node ``l_t`` (including across EXACT
  TT cutoffs via ``pv_tail``) for TD-Leaf(lambda) training.
- Exposes ``AlphaBetaSearch`` matching the integration contract in ``docs/plan.md``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.engine._compat import load_board_backend
from src.engine.move_ordering import MoveOrderer
from src.engine.tt import (
    DEFAULT_TT_SIZE,
    FLAG_EXACT,
    FLAG_LOWERBOUND,
    FLAG_UPPERBOUND,
    MATE_SCORE,
    MATE_THRESHOLD,
    TranspositionTable,
)
from src.engine.types import EMPTY, WHITE, Move, SearchTelemetry
from src.engine.zobrist import compute_hash, update_key_for_move
from src.rl.evaluator import LinearEvaluator
from src.rl.features import extract_features

_INF: float = 1e9
_TIME_CHECK_MASK: int = 255


class _SearchTimeout(Exception):
    """Raised internally to abort an incomplete Iterative Deepening iteration."""


@dataclass(slots=True)
class SearchResult:
    """Full output returned by ``AlphaBetaSearch.find_best_move``."""

    best_move: Move | None
    score: float
    pv: tuple[Move, ...]
    telemetry: SearchTelemetry
    leaf_features: np.ndarray | None = None
    leaf_value_white: float = 0.0
    leaf_is_terminal: bool = False


class AlphaBetaSearch:
    """Configurable Negamax Alpha-Beta engine with optional Move Ordering and Zobrist TT."""

    def __init__(
        self,
        evaluator: LinearEvaluator | None = None,
        tt: TranspositionTable | None = None,
        *,
        use_move_ordering: bool = True,
        use_tt: bool = True,
        tt_size: int = DEFAULT_TT_SIZE,
        movegen_fn: Callable | None = None,
        in_check_fn: Callable | None = None,
    ) -> None:
        self.evaluator: LinearEvaluator = evaluator if evaluator is not None else LinearEvaluator()
        self.use_move_ordering: bool = use_move_ordering
        self.use_tt: bool = use_tt
        if use_tt:
            self.tt: TranspositionTable | None = tt if tt is not None else TranspositionTable(size=tt_size)
        else:
            self.tt = None
        self.orderer: MoveOrderer = MoveOrderer()

        if movegen_fn is None or in_check_fn is None:
            _, default_gen, default_check = load_board_backend()
            self._gen_moves = movegen_fn or default_gen
            self._in_check = in_check_fn or default_check
        else:
            self._gen_moves = movegen_fn
            self._in_check = in_check_fn

        # Per-search runtime state
        self._nodes: int = 0
        self._cutoffs: int = 0
        self._tt_hits_search: int = 0
        self._tt_move_hits_search: int = 0
        self._tt_probes_search: int = 0
        self._deadline: float | None = None
        self._collect_pv: bool = False
        self._manual_zobrist: bool = False

    def clear_tt(self) -> None:
        """Clear transposition table and move ordering tables."""
        if self.tt is not None:
            self.tt.clear()
        self.orderer.clear()

    def _push_move(self, board, move: Move) -> None:
        """Call ``board.make_move`` and ensure ``zobrist_key`` stays updated even if Board omits it."""
        if not self._manual_zobrist:
            board.make_move(move)
            return

        moving = board.squares[move.from_sq]
        old_rights = board.castling_rights
        old_ep = board.ep_square
        old_key = board.zobrist_key
        is_ep = move.is_ep or (
            move.to_sq == old_ep and old_ep != -1 and moving in (1, 7) and (move.from_sq & 7) != (move.to_sq & 7)
        )
        captured = (7 if moving == 1 else 1) if is_ep else board.squares[move.to_sq]
        board.make_move(move)
        norm = Move(move.from_sq, move.to_sq, move.promotion, is_ep=is_ep, is_castling=move.is_castling)
        new_key = update_key_for_move(
            old_key, moving, norm, captured, old_rights, board.castling_rights, old_ep, board.ep_square
        )
        board.zobrist_key = new_key
        board.history_keys[-1] = new_key

    def _check_deadline(self) -> None:
        if self._deadline is not None and (self._nodes & _TIME_CHECK_MASK) == 0:
            if time.perf_counter() >= self._deadline:
                raise _SearchTimeout

    def _negamax(
        self,
        board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> tuple[float, Move | None, tuple[Move, ...]]:
        self._nodes += 1
        self._check_deadline()

        # 1. Graph History Interaction guard: check draws BEFORE TT lookup (ply > 0).
        if ply > 0:
            if board.is_threefold_repetition() or board.is_fifty_move_draw() or board.is_insufficient_material():
                return 0.0, None, ()

        # 2. Hard stop at d = 0 (no Quiescence Search).
        if depth <= 0:
            return self.evaluator.evaluate(board), None, ()

        orig_alpha = alpha
        key = board.zobrist_key
        tt_move: Move | None = None

        # 3. Transposition Table probe (only when enabled and not at root).
        if self.tt is not None:
            self._tt_probes_search += 1
            is_cutoff, tt_score, entry = self.tt.probe(key, depth, alpha, beta, ply)
            if entry is not None:
                tt_move = entry.best_move
                if tt_move is not None:
                    self._tt_move_hits_search += 1
                if ply > 0 and is_cutoff and tt_score is not None:
                    self._tt_hits_search += 1
                    pv_tail = entry.pv_tail if self._collect_pv else ()
                    return tt_score, entry.best_move, pv_tail

        # 4. Generate legal moves & detect terminal positions (mate / stalemate).
        moves = self._gen_moves(board)
        if not moves:
            if self._in_check(board, board.turn):
                return -(MATE_SCORE - ply), None, ()
            return 0.0, None, ()

        # 5. Move Ordering (4-tier when enabled).
        if self.use_move_ordering:
            moves = self.orderer.order_moves(board, moves, ply, hash_move=tt_move)

        best_score = -_INF
        best_move: Move | None = None
        best_pv: tuple[Move, ...] = ()
        collect_pv = self._collect_pv

        for move in moves:
            is_quiet = (
                not move.is_ep
                and move.promotion == EMPTY
                and board.squares[move.to_sq] == EMPTY
            )

            self._push_move(board, move)
            try:
                child_score, _, child_pv = self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
                score = -child_score
            finally:
                board.unmake_move(move)

            if score > best_score:
                best_score = score
                best_move = move
                best_pv = (move,) + child_pv if collect_pv else (move,)

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    self._cutoffs += 1
                    if self.use_move_ordering and is_quiet:
                        self.orderer.record_killer(ply, move)
                        self.orderer.record_history(move, depth)
                    break

        # 6. Store in TT (Depth-Preferred, mate normalized by ply).
        if self.tt is not None and best_move is not None:
            if best_score <= orig_alpha:
                flag = FLAG_UPPERBOUND
            elif best_score >= beta:
                flag = FLAG_LOWERBOUND
            else:
                flag = FLAG_EXACT
            pv_tail = best_pv if (collect_pv and flag == FLAG_EXACT) else ()
            self.tt.store(key, depth, best_score, flag, best_move, ply, pv_tail=pv_tail)

        return best_score, best_move, best_pv

    def _extract_leaf_info(self, board, pv: tuple[Move, ...]) -> tuple[np.ndarray, float, bool]:
        """Walk ``pv`` down to leaf node ``l_t`` and extract ``(phi(l_t), V(l_t; w), is_terminal)``."""
        pushed: list[Move] = []
        try:
            for mv in pv:
                legal = self._gen_moves(board)
                if mv not in legal:
                    break
                self._push_move(board, mv)
                pushed.append(mv)

            if board.is_threefold_repetition() or board.is_fifty_move_draw() or board.is_insufficient_material():
                feats = extract_features(board)
                return feats, 0.0, True

            legal_at_leaf = self._gen_moves(board)
            feats = extract_features(board)
            if not legal_at_leaf:
                if self._in_check(board, board.turn):
                    val = -1.0 if board.turn == WHITE else 1.0
                else:
                    val = 0.0
                return feats, val, True

            val_white = self.evaluator.evaluate_features(feats)
            return feats, val_white, False
        finally:
            for mv in reversed(pushed):
                board.unmake_move(mv)

    def find_best_move(
        self,
        board,
        d_max: int = 4,
        timeout_s: float | None = 2.5,
        *,
        collect_leaf: bool = False,
    ) -> SearchResult:
        """Run Iterative Deepening Negamax Alpha-Beta up to ``d_max``."""
        t0 = time.perf_counter()

        # Detect whether the supplied Board implementation maintains zobrist_key itself.
        if board.zobrist_key == 0:
            computed = compute_hash(board)
            board.zobrist_key = computed
            if board.history_keys:
                board.history_keys[-1] = computed
            else:
                board.history_keys.append(computed)
            self._manual_zobrist = True
        else:
            self._manual_zobrist = False

        legal_root = self._gen_moves(board)
        if not legal_root:
            if self._in_check(board, board.turn):
                score = -MATE_SCORE
                eval_white = -1.0 if board.turn == WHITE else 1.0
            else:
                score = 0.0
                eval_white = 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tele = SearchTelemetry(0, 1, 0, 0, elapsed_ms, eval_white)
            leaf_f = extract_features(board) if collect_leaf else None
            return SearchResult(None, score, (), tele, leaf_f, eval_white, True)

        self._nodes = 0
        self._cutoffs = 0
        self._tt_hits_search = 0
        self._tt_move_hits_search = 0
        self._tt_probes_search = 0
        self._collect_pv = collect_leaf or True
        self.orderer.clear()

        best_move: Move | None = legal_root[0]
        best_score: float = 0.0
        best_pv: tuple[Move, ...] = (legal_root[0],)
        completed_depth: int = 0

        for depth in range(1, max(1, d_max) + 1):
            # Depth 1 always runs to completion so a legal move is guaranteed.
            if depth == 1 or timeout_s is None:
                self._deadline = None
            else:
                self._deadline = t0 + timeout_s
                if time.perf_counter() >= self._deadline:
                    break

            try:
                score, move, pv = self._negamax(board, depth, -_INF, _INF, 0)
            except _SearchTimeout:
                break

            completed_depth = depth
            if move is not None:
                best_move = move
                best_score = score
                best_pv = pv if pv else (move,)

            # Stop early if a forced mate is already found at a shallow depth.
            if abs(best_score) >= MATE_THRESHOLD:
                break

        self._deadline = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Convert score to White's perspective for Telemetry display.
        if abs(best_score) >= MATE_THRESHOLD:
            eval_white = 1.0 if ((best_score > 0) == (board.turn == WHITE)) else -1.0
        else:
            eval_white = best_score if board.turn == WHITE else -best_score

        leaf_features: np.ndarray | None = None
        leaf_value_white: float = eval_white
        leaf_is_terminal: bool = False
        if collect_leaf:
            leaf_features, leaf_value_white, leaf_is_terminal = self._extract_leaf_info(board, best_pv)

        telemetry = SearchTelemetry(
            depth=completed_depth,
            nodes_visited=self._nodes,
            cutoffs=self._cutoffs,
            tt_hits=self._tt_hits_search,
            elapsed_time_ms=elapsed_ms,
            eval_score=eval_white,
        )
        return SearchResult(
            best_move=best_move,
            score=best_score,
            pv=best_pv,
            telemetry=telemetry,
            leaf_features=leaf_features,
            leaf_value_white=leaf_value_white,
            leaf_is_terminal=leaf_is_terminal,
        )

    def search(
        self,
        board,
        d_max: int = 4,
        timeout_s: float | None = 2.5,
    ) -> tuple[Move | None, SearchTelemetry]:
        """Convenience wrapper returning ``(best_move, SearchTelemetry)``."""
        res = self.find_best_move(board, d_max=d_max, timeout_s=timeout_s, collect_leaf=False)
        return res.best_move, res.telemetry

    @property
    def last_tt_hit_rate(self) -> float:
        """TT cutoff hit rate percentage from the most recent search call."""
        if self._tt_probes_search == 0:
            return 0.0
        return (self._tt_hits_search / self._tt_probes_search) * 100.0

    @property
    def last_tt_move_hit_rate(self) -> float:
        """TT hash-move reuse rate percentage from the most recent search call."""
        if self._tt_probes_search == 0:
            return 0.0
        return (self._tt_move_hits_search / self._tt_probes_search) * 100.0

