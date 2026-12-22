"""Self-Play TD-Leaf(lambda) training script (docs.md Section 3.4 & Chapter 4).

Default configuration (CPU-friendly Python):
    M = 150 games, d = 2, alpha = 0.05, lambda = 0.7, gamma = 1.0, eta = 1e-4, max_plies = 120

Outputs:
    checkpoints/weights_init.npy
    checkpoints/weights_trained.npy
    results/train_log.csv
    results/weights_heatmap.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable when executed as ``python scripts/train.py``.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine._compat import load_openings_fens
from src.rl.evaluator import DEFAULT_WEIGHTS, LinearEvaluator, ensure_initial_checkpoint
from src.rl.features import FEATURE_SHORT_NAMES
from src.rl.td_leaf import TDLeafTrainer


def plot_weights_heatmap(
    w_init: np.ndarray,
    w_trained: np.ndarray,
    output_path: Path,
) -> Path:
    """Render a clean 12-feature weight heatmap comparing omega_0, omega*, and delta."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    delta = w_trained - w_init
    matrix = np.vstack([w_init, w_trained, delta])

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(13, 5.4),
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.48},
    )

    # Top: absolute weights omega_0 vs omega*
    im0 = axes[0].imshow(matrix[:2], cmap="RdBu_r", aspect="auto", vmin=-1.5, vmax=9.5)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels([r"$\omega_0$ (Baseline)", r"$\omega^*$ (TD-Leaf)"], fontsize=10, fontweight="bold")
    axes[0].set_xticks(range(len(FEATURE_SHORT_NAMES)))
    axes[0].set_xticklabels(FEATURE_SHORT_NAMES, rotation=20, ha="right", fontsize=9)
    axes[0].set_title(r"Ma trận nhiệt 12 trọng số hàm đánh giá ($\omega_0$ vs. $\omega^*$)", fontsize=12, fontweight="bold", pad=10)
    for r in range(2):
        for c in range(len(FEATURE_SHORT_NAMES)):
            val = matrix[r, c]
            txt_color = "white" if val > 6.5 else "black"
            axes[0].text(c, r, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.025, pad=0.02)
    cbar0.set_label("Weight value", fontsize=9)

    # Bottom: delta (omega* - omega_0)
    max_abs = max(float(np.max(np.abs(delta))), 0.05)
    im1 = axes[1].imshow(matrix[2:3], cmap="coolwarm", aspect="auto", vmin=-max_abs, vmax=max_abs)
    axes[1].set_yticks([0])
    axes[1].set_yticklabels([r"$\Delta\omega = \omega^* - \omega_0$"], fontsize=10, fontweight="bold")
    axes[1].set_xticks(range(len(FEATURE_SHORT_NAMES)))
    axes[1].set_xticklabels(FEATURE_SHORT_NAMES, rotation=20, ha="right", fontsize=9)
    for c in range(len(FEATURE_SHORT_NAMES)):
        val = delta[c]
        axes[1].text(c, 0, f"{val:+.4f}", ha="center", va="center", color="black", fontsize=8.5, fontweight="bold")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.025, pad=0.02)
    cbar1.set_label("Delta", fontsize=9)

    fig.subplots_adjust(left=0.14, right=0.92, top=0.90, bottom=0.16)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def run_training(
    *,
    games: int = 150,
    depth: int = 2,
    alpha: float = 0.05,
    lam: float = 0.7,
    gamma: float = 1.0,
    eta: float = 1e-4,
    max_plies: int = 120,
    timeout_s: float | None = 1.0,
    seed: int = 42,
    checkpoint_every: int = 25,
    init_path: Path = REPO_ROOT / "checkpoints" / "weights_init.npy",
    out_path: Path = REPO_ROOT / "checkpoints" / "weights_trained.npy",
    results_dir: Path = REPO_ROOT / "results",
) -> dict:
    ensure_initial_checkpoint(init_path)
    evaluator = LinearEvaluator.load(init_path)
    w_init = evaluator.weights.copy()

    openings = load_openings_fens(REPO_ROOT)
    rng = np.random.default_rng(seed)

    trainer = TDLeafTrainer(
        evaluator=evaluator,
        depth=depth,
        alpha=alpha,
        lam=lam,
        gamma=gamma,
        eta=eta,
        max_plies=max_plies,
        timeout_s=timeout_s,
        seed=seed,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "train_log.csv"
    t_start = time.perf_counter()

    wins_w = wins_b = draws = 0
    reason_counts: dict[str, int] = {}

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "result_white", "plies", "reason", "delta_norm", "elapsed_s"] + [f"w{i}" for i in range(12)])

        # Shuffle opening sequence deterministically across epochs.
        opening_order: list[str] = []
        for g in range(1, games + 1):
            if not opening_order:
                indices = rng.permutation(len(openings))
                opening_order = [openings[int(i)] for i in indices]
            fen = opening_order.pop()

            outcome = trainer.play_and_update(fen)
            if outcome.result_white > 0:
                wins_w += 1
            elif outcome.result_white < 0:
                wins_b += 1
            else:
                draws += 1
            reason_counts[outcome.reason] = reason_counts.get(outcome.reason, 0) + 1

            elapsed_s = time.perf_counter() - t_start
            writer.writerow(
                [g, outcome.result_white, outcome.plies, outcome.reason, f"{outcome.delta_norm:.6f}", f"{elapsed_s:.2f}"]
                + [f"{w:.6f}" for w in evaluator.weights]
            )

            if g == 1 or g % 10 == 0 or g == games:
                print(
                    f"[Game {g:3d}/{games}] r={outcome.result_white:+.0f} plies={outcome.plies:3d} "
                    f"({outcome.reason:<11}) |dw|={outcome.delta_norm:.4f} elapsed={elapsed_s:.1f}s",
                    flush=True,
                )

            if checkpoint_every > 0 and g % checkpoint_every == 0 and g < games:
                evaluator.save(out_path)

    total_time_s = time.perf_counter() - t_start
    evaluator.save(out_path)
    heatmap_path = plot_weights_heatmap(w_init, evaluator.weights, results_dir / "weights_heatmap.png")

    rel_heatmap = (
        heatmap_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        if heatmap_path.resolve().is_relative_to(REPO_ROOT.resolve())
        else str(heatmap_path)
    )
    summary = {
        "games": games,
        "depth": depth,
        "alpha": alpha,
        "lambda": lam,
        "gamma": gamma,
        "eta": eta,
        "max_plies": max_plies,
        "seed": seed,
        "white_wins": wins_w,
        "black_wins": wins_b,
        "draws": draws,
        "reasons": reason_counts,
        "elapsed_seconds": round(total_time_s, 2),
        "weights_init": [round(float(x), 6) for x in w_init],
        "weights_trained": [round(float(x), 6) for x in evaluator.weights],
        "delta": [round(float(x), 6) for x in (evaluator.weights - w_init)],
        "heatmap_path": rel_heatmap,
    }
    (results_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TRAINING COMPLETE ===")
    print(f"Elapsed: {total_time_s:.2f}s | W={wins_w} D={draws} B={wins_b} | Reasons={reason_counts}")
    print(f"Saved weights: {out_path}")
    print(f"Saved heatmap: {heatmap_path}")
    print("\nFeature        |  omega_0 |  omega*  |   delta")
    print("---------------+----------+----------+---------")
    for name, w0, ws in zip(FEATURE_SHORT_NAMES, w_init, evaluator.weights):
        print(f"{name:<14} | {w0:8.4f} | {ws:8.4f} | {ws - w0:+8.4f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train chess evaluation weights with TD-Leaf(lambda) Self-Play.")
    parser.add_argument("--games", type=int, default=150)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=1e-4)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()

    run_training(
        games=args.games,
        depth=args.depth,
        alpha=args.alpha,
        lam=args.lam,
        gamma=args.gamma,
        eta=args.eta,
        max_plies=args.max_plies,
        timeout_s=args.timeout,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()

