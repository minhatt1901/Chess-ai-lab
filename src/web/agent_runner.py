"""Adapter running two independent AI agents (TT_White and TT_Black)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, is_in_check
from src.engine.types import (
    BB,
    BK,
    BLACK,
    BN,
    BP,
    BQ,
    BR,
    EMPTY,
    WB,
    WHITE,
    WK,
    WN,
    WP,
    WQ,
    WR,
    Move,
    SearchTelemetry,
)

# Default baseline weights ω0 matching Table 3.1
DEFAULT_WEIGHTS = np.array(
    [1.00, 3.05, 3.30, 5.00, 9.00, 0.45, 0.35, 0.25, 0.50, -0.30, -0.40, 0.10],
    dtype=np.float64,
)

_PIECE_VALUE = {
    EMPTY: 0.0,
    WP: 1.0, WN: 3.05, WB: 3.30, WR: 5.0, WQ: 9.0, WK: 100.0,
    BP: 1.0, BN: 3.05, BB: 3.30, BR: 5.0, BQ: 9.0, BK: 100.0,
}

_EXACT = 0
_LOWER = 1
_UPPER = 2
_MATE_SCORE = 100.0


def load_weights(path: str | Path | None) -> np.ndarray:
    """Load 12-element weight vector from .npy file, falling back to ω0."""
    if not path:
        return DEFAULT_WEIGHTS.copy()
    p = Path(path)
    if p.exists():
        arr = np.load(p).astype(np.float64).reshape(-1)
        if arr.size == 12:
            return arr
    return DEFAULT_WEIGHTS.copy()


def _extract_basic_features(board: Board) -> np.ndarray:
    """Lightweight 12-feature extractor aligned with Table 3.1 (White - Black)."""
    squares = board.squares
    f = np.zeros(12, dtype=np.float64)
    w_bishops = b_bishops = 0
    w_pawn_files = [0] * 8
    b_pawn_files = [0] * 8
    center_squares = (27, 28, 35, 36)  # d4, e4, d5, e5

    for sq, p in enumerate(squares):
        if p == EMPTY:
            continue
        r, c = divmod(sq, 8)
        if p == WP:
            f[0] += 1.0
            w_pawn_files[c] += 1
        elif p == BP:
            f[0] -= 1.0
            b_pawn_files[c] += 1
        elif p == WN:
            f[1] += 1.0
            if r != 0:
                f[7] += 1.0
        elif p == BN:
            f[1] -= 1.0
            if r != 7:
                f[7] -= 1.0
        elif p == WB:
            f[2] += 1.0
            w_bishops += 1
            if r != 0:
                f[7] += 1.0
        elif p == BB:
            f[2] -= 1.0
            b_bishops += 1
            if r != 7:
                f[7] -= 1.0
        elif p == WR:
            f[3] += 1.0
        elif p == BR:
            f[3] -= 1.0
        elif p == WQ:
            f[4] += 1.0
        elif p == BQ:
            f[4] -= 1.0

        if sq in center_squares:
            f[6] += 1.0 if p <= WK else -1.0

    if w_bishops >= 2 and b_bishops < 2:
        f[5] = 1.0
    elif b_bishops >= 2 and w_bishops < 2:
        f[5] = -1.0

    for c in range(8):
        if w_pawn_files[c] > 1:
            f[9] += w_pawn_files[c] - 1
        if b_pawn_files[c] > 1:
            f[9] -= b_pawn_files[c] - 1

    return f


def _evaluate_white_perspective(board: Board, weights: np.ndarray) -> float:
    feats = _extract_basic_features(board)
    return math.tanh(0.1 * float(np.dot(weights, feats)))


def _score_move_mvv_lva(board: Board, move: Move, tt_move: Move | None) -> float:
    if tt_move is not None and move == tt_move:
        return 1_000_000.0
    victim = board.squares[move.to_sq]
    if victim != EMPTY or move.is_ep:
        v_val = 1.0 if move.is_ep else _PIECE_VALUE[victim]
        a_val = _PIECE_VALUE[board.squares[move.from_sq]]
        return 10_000.0 + 10.0 * v_val - a_val
    if move.promotion != EMPTY:
        return 5_000.0 + _PIECE_VALUE[move.promotion]
    return 0.0


class _FallbackAgent:
    """Negamax Alpha-Beta agent (hard stop at d=0) with its own Zobrist TT."""

    def __init__(self, weights: np.ndarray, tt_dict: dict[int, tuple[int, float, Move | None, int]]) -> None:
        self.weights = weights
        self.tt = tt_dict

    def choose_move(self, board: Board, d_max: int, timeout_s: float) -> tuple[Move | None, SearchTelemetry]:
        start = time.perf_counter()
        deadline = start + max(0.05, timeout_s)
        nodes = 0
        cutoffs = 0
        tt_hits = 0
        best_move: Move | None = None
        best_score = 0.0
        reached_depth = 0

        root_moves = generate_legal_moves(board)
        if not root_moves:
            return None, SearchTelemetry(0, 0, 0, 0, 0.0, 0.0)
        best_move = root_moves[0]

        def negamax(depth: int, alpha: float, beta: float, ply: int) -> float:
            nonlocal nodes, cutoffs, tt_hits
            nodes += 1
            if time.perf_counter() >= deadline:
                raise TimeoutError

            # Check repetition before TT lookup (avoid GHI)
            if ply > 0 and (board.is_threefold_repetition() or board.is_fifty_move_draw() or board.is_insufficient_material()):
                return 0.0

            orig_alpha = alpha
            key = board.zobrist_key
            tt_move: Move | None = None
            entry = self.tt.get(key)
            if entry is not None:
                e_depth, e_score, e_move, e_flag = entry
                tt_move = e_move
                if e_depth >= depth:
                    tt_hits += 1
                    adj_score = e_score
                    if adj_score > _MATE_SCORE - 50:
                        adj_score -= ply
                    elif adj_score < -_MATE_SCORE + 50:
                        adj_score += ply
                    if e_flag == _EXACT:
                        return adj_score
                    if e_flag == _LOWER and adj_score >= beta:
                        return adj_score
                    if e_flag == _UPPER and adj_score <= alpha:
                        return adj_score

            legal = generate_legal_moves(board)
            if not legal:
                if is_in_check(board, board.turn):
                    return -_MATE_SCORE + ply
                return 0.0

            if depth <= 0:
                val = _evaluate_white_perspective(board, self.weights)
                return val if board.turn == WHITE else -val

            legal.sort(key=lambda m: _score_move_mvv_lva(board, m, tt_move), reverse=True)
            local_best_move = legal[0]
            local_best_score = -1e9

            for m in legal:
                board.make_move(m)
                score = -negamax(depth - 1, -beta, -alpha, ply + 1)
                board.unmake_move(m)
                if score > local_best_score:
                    local_best_score = score
                    local_best_move = m
                if score > alpha:
                    alpha = score
                if alpha >= beta:
                    cutoffs += 1
                    break

            flag = _EXACT
            if local_best_score <= orig_alpha:
                flag = _UPPER
            elif local_best_score >= beta:
                flag = _LOWER

            store_score = local_best_score
            if store_score > _MATE_SCORE - 50:
                store_score += ply
            elif store_score < -_MATE_SCORE + 50:
                store_score -= ply

            self.tt[key] = (depth, store_score, local_best_move, flag)
            return local_best_score

        for d in range(1, max(1, d_max) + 1):
            try:
                alpha = -1e9
                beta = 1e9
                iter_best_move = best_move
                iter_best_score = -1e9
                ordered = sorted(
                    root_moves,
                    key=lambda m: _score_move_mvv_lva(board, m, best_move),
                    reverse=True,
                )
                for m in ordered:
                    board.make_move(m)
                    sc = -negamax(d - 1, -beta, -alpha, 1)
                    board.unmake_move(m)
                    if sc > iter_best_score:
                        iter_best_score = sc
                        iter_best_move = m
                    if sc > alpha:
                        alpha = sc
                best_move = iter_best_move
                best_score = iter_best_score
                reached_depth = d
            except TimeoutError:
                break

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        white_eval = best_score if board.turn == WHITE else -best_score
        return best_move, SearchTelemetry(
            depth=reached_depth,
            nodes_visited=nodes,
            cutoffs=cutoffs,
            tt_hits=tt_hits,
            elapsed_time_ms=elapsed_ms,
            eval_score=white_eval,
        )


class DualAgentRunner:
    """Manages White and Black agents with strictly separate TT instances."""

    def __init__(
        self,
        white_weights_path: str | Path | None = None,
        black_weights_path: str | Path | None = None,
        d_max: int = 4,
        timeout_s: float = 2.5,
    ) -> None:
        self.d_max = d_max
        self.timeout_s = timeout_s
        self.tt_white: dict[int, tuple[int, float, Move | None, int]] = {}
        self.tt_black: dict[int, tuple[int, float, Move | None, int]] = {}
        self.white_agent = _FallbackAgent(load_weights(white_weights_path), self.tt_white)
        self.black_agent = _FallbackAgent(load_weights(black_weights_path), self.tt_black)

    def reset_tables(self) -> None:
        self.tt_white.clear()
        self.tt_black.clear()

    def choose_move(self, board: Board) -> tuple[Move | None, SearchTelemetry]:
        agent = self.white_agent if board.turn == WHITE else self.black_agent
        return agent.choose_move(board, self.d_max, self.timeout_s)
