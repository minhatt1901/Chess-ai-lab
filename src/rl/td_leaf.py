"""TD-Leaf(lambda) Self-Play reinforcement learning trainer (docs.md Section 2.3).

Update equations (all values in White's fixed perspective):
    d_t = V(l_{t+1}; w) - V(l_t; w)        for t = 0 .. T-2
    d_{T-1} = r_T - V(l_{T-1}; w)
    e_t = sum_{k=t}^{T-1} (gamma * lambda)^(k-t) * d_k
    grad_t = (1 - V(l_t; w)^2) * 0.1 * phi(l_t)
    w <- w * (1 - alpha * eta) + alpha * sum_{t=0}^{T-1} e_t * grad_t

Stability rules (docs.md Section 3.4):
- Anchor w[0] = 1.00 (Pawn weight) after every update.
- Apply L2 decay eta = 1e-4.
- Clear the Transposition Table after every Self-Play game update.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.engine._compat import load_board_backend
from src.engine.search import AlphaBetaSearch
from src.engine.types import WHITE
from src.rl.evaluator import LinearEvaluator
from src.rl.features import NUM_FEATURES


@dataclass(slots=True)
class LeafSample:
    """Single PV leaf snapshot stored during a Self-Play game (White's perspective)."""

    features: np.ndarray
    value_white: float


@dataclass(slots=True)
class GameOutcome:
    """Summary of one completed Self-Play game."""

    result_white: float  # +1.0 White win, -1.0 Black win, 0.0 Draw
    plies: int
    reason: str
    delta_norm: float


def compute_td_errors(values_white: list[float], result_white: float) -> np.ndarray:
    """Compute temporal-difference errors ``d_0 .. d_{T-1}``."""
    t_len = len(values_white)
    if t_len == 0:
        return np.zeros(0, dtype=np.float64)
    d = np.empty(t_len, dtype=np.float64)
    for t in range(t_len - 1):
        d[t] = values_white[t + 1] - values_white[t]
    d[t_len - 1] = result_white - values_white[t_len - 1]
    return d


def compute_eligibility_sums(
    td_errors: np.ndarray,
    gamma: float = 1.0,
    lam: float = 0.7,
) -> np.ndarray:
    """Compute backward discounted TD error sums ``e_t`` in O(T)."""
    t_len = len(td_errors)
    if t_len == 0:
        return np.zeros(0, dtype=np.float64)
    e = np.empty(t_len, dtype=np.float64)
    discount = gamma * lam
    running = 0.0
    for t in range(t_len - 1, -1, -1):
        running = td_errors[t] + discount * running
        e[t] = running
    return e


def apply_td_leaf_update(
    evaluator: LinearEvaluator,
    history: list[LeafSample],
    result_white: float,
    *,
    alpha: float = 0.05,
    gamma: float = 1.0,
    lam: float = 0.7,
    eta: float = 1e-4,
    anchor_pawn: bool = True,
    max_step_norm: float | None = 0.5,
) -> float:
    """Apply one end-of-game TD-Leaf(lambda) update to ``evaluator.weights``.

    Returns the L2 norm of the applied weight change ``||w_new - w_old||``.
    """
    if not history:
        return 0.0

    values = [sample.value_white for sample in history]
    d = compute_td_errors(values, result_white)
    e = compute_eligibility_sums(d, gamma=gamma, lam=lam)

    grad_sum = np.zeros(NUM_FEATURES, dtype=np.float64)
    for t, sample in enumerate(history):
        grad_t = evaluator.gradient_from_value(sample.value_white, sample.features)
        grad_sum += e[t] * grad_t

    old_weights = evaluator.weights.copy()
    step = alpha * grad_sum
    if max_step_norm is not None and max_step_norm > 0.0:
        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step_norm:
            step = step * (max_step_norm / step_norm)

    new_weights = old_weights * (1.0 - alpha * eta) + step
    if anchor_pawn:
        new_weights[0] = 1.00

    evaluator.weights = new_weights
    return float(np.linalg.norm(new_weights - old_weights))


class TDLeafTrainer:
    """Orchestrates Self-Play games and TD-Leaf(lambda) weight updates."""

    def __init__(
        self,
        evaluator: LinearEvaluator | None = None,
        *,
        depth: int = 2,
        alpha: float = 0.05,
        lam: float = 0.7,
        gamma: float = 1.0,
        eta: float = 1e-4,
        max_plies: int = 120,
        timeout_s: float | None = 1.0,
        max_step_norm: float | None = 0.5,
        seed: int = 42,
        tt_size: int = 1 << 18,
    ) -> None:
        self.evaluator = evaluator if evaluator is not None else LinearEvaluator()
        self.depth = depth
        self.alpha = alpha
        self.lam = lam
        self.gamma = gamma
        self.eta = eta
        self.max_plies = max_plies
        self.timeout_s = timeout_s
        self.max_step_norm = max_step_norm
        self.rng = np.random.default_rng(seed)

        self._board_cls, self._gen_moves, self._in_check = load_board_backend()
        self.searcher = AlphaBetaSearch(
            evaluator=self.evaluator,
            use_move_ordering=True,
            use_tt=True,
            tt_size=tt_size,
            movegen_fn=self._gen_moves,
            in_check_fn=self._in_check,
        )

    def play_and_update(self, opening_fen: str) -> GameOutcome:
        """Play one Self-Play game from ``opening_fen``, update weights, and clear TT."""
        board = self._board_cls.from_fen(opening_fen)
        history: list[LeafSample] = []
        result_white = 0.0
        reason = "max_plies"
        plies = 0

        for _ in range(self.max_plies):
            if board.is_threefold_repetition():
                result_white = 0.0
                reason = "threefold"
                break
            if board.is_fifty_move_draw():
                result_white = 0.0
                reason = "fifty_move"
                break
            if board.is_insufficient_material():
                result_white = 0.0
                reason = "insufficient_material"
                break

            legal = self._gen_moves(board)
            if not legal:
                if self._in_check(board, board.turn):
                    # Side to move is checkmated -> opponent wins
                    result_white = -1.0 if board.turn == WHITE else 1.0
                    reason = "checkmate"
                else:
                    result_white = 0.0
                    reason = "stalemate"
                break

            res = self.searcher.find_best_move(
                board,
                d_max=self.depth,
                timeout_s=self.timeout_s,
                collect_leaf=True,
            )
            if res.best_move is None:
                break

            if res.leaf_features is not None:
                history.append(
                    LeafSample(features=res.leaf_features, value_white=res.leaf_value_white)
                )

            board.make_move(res.best_move)
            plies += 1

        delta_norm = apply_td_leaf_update(
            self.evaluator,
            history,
            result_white,
            alpha=self.alpha,
            gamma=self.gamma,
            lam=self.lam,
            eta=self.eta,
            anchor_pawn=True,
            max_step_norm=self.max_step_norm,
        )

        # Mandatory rule (docs.md Section 3.4): clear TT after updating weights.
        self.searcher.clear_tt()

        return GameOutcome(
            result_white=result_white,
            plies=plies,
            reason=reason,
            delta_norm=delta_norm,
        )

