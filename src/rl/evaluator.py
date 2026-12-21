"""Linear + tanh chess position evaluator (docs.md Section 2.3 & Table 3.1).

    V(s; omega) = tanh(0.1 * omega^T * phi(s))

All weights correspond 1-to-1 with the 12 features in ``src/rl/features.py``.
Index 0 (Pawn weight) is anchored at 1.00 during TD-Leaf(lambda) training.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.engine.types import WHITE
from src.rl.features import NUM_FEATURES, extract_features

TANH_SCALE: float = 0.1

# Initial baseline weights omega_0 from docs.md Table 3.1.
DEFAULT_WEIGHTS: np.ndarray = np.array(
    [
        1.00,   # phi_0: Pawn (anchored)
        3.05,   # phi_1: Knight
        3.30,   # phi_2: Bishop
        5.00,   # phi_3: Rook
        9.00,   # phi_4: Queen
        0.45,   # phi_5: Bishop pair
        0.35,   # phi_6: Center control
        0.25,   # phi_7: Minor piece development
        0.50,   # phi_8: Passed pawn
        -0.30,  # phi_9: Doubled pawn
        -0.40,  # phi_10: King safety exposure
        0.10,   # phi_11: Mobility
    ],
    dtype=np.float64,
)


class LinearEvaluator:
    """Evaluates board positions using ``tanh(0.1 * w^T * phi(s))``."""

    def __init__(
        self,
        weights: np.ndarray | list[float] | None = None,
        scale: float = TANH_SCALE,
    ) -> None:
        arr = DEFAULT_WEIGHTS.copy() if weights is None else np.asarray(weights, dtype=np.float64).copy()
        if arr.shape != (NUM_FEATURES,):
            raise ValueError(f"Expected weight vector of shape ({NUM_FEATURES},), got {arr.shape}")
        self.weights: np.ndarray = arr
        self.scale: float = float(scale)

    def evaluate_features(self, features: np.ndarray) -> float:
        """Compute ``V(s; w) = tanh(scale * w^T * features)`` from White's perspective."""
        z = self.scale * float(np.dot(self.weights, features))
        return math.tanh(z)

    def evaluate_white(self, board) -> float:
        """Evaluate ``board`` from White's fixed perspective."""
        return self.evaluate_features(extract_features(board))

    def evaluate(self, board) -> float:
        """Evaluate ``board`` from the side-to-move's perspective (for Negamax)."""
        score = self.evaluate_white(board)
        return score if board.turn == WHITE else -score

    def gradient_from_value(self, value_white: float, features: np.ndarray) -> np.ndarray:
        """Compute ``dV/dw = (1 - V^2) * scale * phi(l_t)`` (White's perspective)."""
        return (1.0 - value_white * value_white) * self.scale * features

    def save(self, path: str | Path) -> Path:
        """Save weights vector as a NumPy ``.npy`` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, self.weights)
        return target

    @classmethod
    def load(cls, path: str | Path, scale: float = TANH_SCALE) -> LinearEvaluator:
        """Load weights vector from a NumPy ``.npy`` file."""
        arr = np.load(Path(path))
        return cls(weights=arr, scale=scale)


def ensure_initial_checkpoint(path: str | Path = "checkpoints/weights_init.npy") -> Path:
    """Create ``weights_init.npy`` with ``DEFAULT_WEIGHTS`` if it does not exist."""
    target = Path(path)
    if not target.exists():
        LinearEvaluator(DEFAULT_WEIGHTS).save(target)
    return target

