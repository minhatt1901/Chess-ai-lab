"""Adapter running two independent AI agents (TT_White and TT_Black)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, is_in_check
from src.engine.search import AlphaBetaSearch
from src.engine.tt import DEFAULT_TT_SIZE, TranspositionTable
from src.engine.types import WHITE, Move, SearchTelemetry
from src.rl.evaluator import DEFAULT_WEIGHTS, LinearEvaluator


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


class DualAgentRunner:
    """Manages White and Black AlphaBetaSearch agents with strictly separate TT instances."""

    def __init__(
        self,
        white_weights_path: str | Path | None = None,
        black_weights_path: str | Path | None = None,
        d_max: int = 4,
        timeout_s: float = 2.5,
        tt_size: int = DEFAULT_TT_SIZE,
    ) -> None:
        self.d_max = d_max
        self.timeout_s = timeout_s
        self.tt_white = TranspositionTable(size=tt_size)
        self.tt_black = TranspositionTable(size=tt_size)
        self.white_agent = AlphaBetaSearch(
            evaluator=LinearEvaluator(load_weights(white_weights_path)),
            tt=self.tt_white,
            use_move_ordering=True,
            use_tt=True,
            movegen_fn=generate_legal_moves,
            in_check_fn=is_in_check,
        )
        self.black_agent = AlphaBetaSearch(
            evaluator=LinearEvaluator(load_weights(black_weights_path)),
            tt=self.tt_black,
            use_move_ordering=True,
            use_tt=True,
            movegen_fn=generate_legal_moves,
            in_check_fn=is_in_check,
        )

    def reset_tables(self) -> None:
        self.white_agent.clear_tt()
        self.black_agent.clear_tt()

    def choose_move(self, board: Board) -> tuple[Move | None, SearchTelemetry]:
        agent = self.white_agent if board.turn == WHITE else self.black_agent
        return agent.search(board, d_max=self.d_max, timeout_s=self.timeout_s)
