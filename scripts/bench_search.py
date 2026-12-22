"""Search ablation benchmark comparing 3 engine configurations (docs.md Chapter 4).

Configurations:
    1. Alpha-Beta thuong       (use_move_ordering=False, use_tt=False)
    2. + Move Ordering         (use_move_ordering=True,  use_tt=False)
    3. Day du (+ Zobrist TT)   (use_move_ordering=True,  use_tt=True)

Outputs:
    results/bench_search.json
    results/bench_search.csv
    results/bench_search.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine._compat import load_bench_fens, load_board_backend
from src.engine.search import AlphaBetaSearch
from src.rl.evaluator import LinearEvaluator


def _phase_label(idx: int, total: int) -> str:
    if total == 24:
        if idx < 8:
            return "Opening"
        if idx < 16:
            return "Middlegame"
        return "Endgame"
    return "Mixed"


def run_benchmark(
    *,
    depth: int = 3,
    timeout_s: float | None = 30.0,
    max_positions: int | None = None,
    weights_path: Path | None = None,
    results_dir: Path = REPO_ROOT / "results",
) -> dict:
    BoardCls, gen_moves, in_check = load_board_backend()
    fens = load_bench_fens(REPO_ROOT)
    if max_positions is not None:
        fens = fens[:max_positions]

    if weights_path is not None and weights_path.exists():
        evaluator = LinearEvaluator.load(weights_path)
    else:
        evaluator = LinearEvaluator()

    configs = [
        ("Alpha-Beta thường", False, False),
        ("+ Move Ordering", True, False),
        ("Đầy đủ (+ Zobrist TT)", True, True),
    ]

    results_dir.mkdir(parents=True, exist_ok=True)
    per_position_rows: list[dict] = []
    summaries: list[dict] = []

    for label, use_mo, use_tt in configs:
        engine = AlphaBetaSearch(
            evaluator=evaluator,
            use_move_ordering=use_mo,
            use_tt=use_tt,
            movegen_fn=gen_moves,
            in_check_fn=in_check,
        )

        total_nodes = 0
        total_cutoffs = 0
        total_tt_hits = 0
        total_tt_move_hits = 0
        total_tt_probes = 0
        total_ms = 0.0
        completed_depths: list[int] = []

        print(f"\n--- Running: {label} (depth={depth}, n={len(fens)}) ---", flush=True)
        for i, fen in enumerate(fens):
            engine.clear_tt()
            board = BoardCls.from_fen(fen)
            res = engine.find_best_move(board, d_max=depth, timeout_s=timeout_s, collect_leaf=False)
            t = res.telemetry
            total_nodes += t.nodes_visited
            total_cutoffs += t.cutoffs
            total_tt_hits += t.tt_hits
            total_tt_move_hits += engine._tt_move_hits_search
            total_tt_probes += engine._tt_probes_search
            total_ms += t.elapsed_time_ms
            completed_depths.append(t.depth)

            per_position_rows.append(
                {
                    "config": label,
                    "idx": i + 1,
                    "phase": _phase_label(i, len(fens)),
                    "fen": fen,
                    "depth": t.depth,
                    "best_move": res.best_move.uci() if res.best_move else "",
                    "nodes": t.nodes_visited,
                    "cutoffs": t.cutoffs,
                    "tt_hits": t.tt_hits,
                    "tt_move_hits": engine._tt_move_hits_search,
                    "tt_hit_rate_pct": round(engine.last_tt_hit_rate, 2),
                    "tt_move_hit_rate_pct": round(engine.last_tt_move_hit_rate, 2),
                    "time_ms": round(t.elapsed_time_ms, 2),
                }
            )

        n = len(fens)
        avg_nodes = total_nodes / n
        avg_cutoffs = total_cutoffs / n
        avg_ms = total_ms / n
        avg_depth = sum(completed_depths) / n
        hit_rate = (total_tt_hits / total_tt_probes * 100.0) if total_tt_probes else 0.0
        move_hit_rate = (total_tt_move_hits / total_tt_probes * 100.0) if total_tt_probes else 0.0

        summaries.append(
            {
                "config": label,
                "positions": n,
                "target_depth": depth,
                "avg_depth": round(avg_depth, 2),
                "total_nodes": total_nodes,
                "avg_nodes": round(avg_nodes, 1),
                "avg_cutoffs": round(avg_cutoffs, 1),
                "total_tt_hits": total_tt_hits,
                "total_tt_move_hits": total_tt_move_hits,
                "tt_hit_rate_pct": round(hit_rate, 2),
                "tt_move_hit_rate_pct": round(move_hit_rate, 2),
                "avg_time_ms": round(avg_ms, 2),
                "total_time_s": round(total_ms / 1000.0, 2),
            }
        )
        print(
            f"Summary [{label}]: avg_depth={avg_depth:.2f} | avg_nodes={avg_nodes:,.1f} | "
            f"avg_cutoffs={avg_cutoffs:,.1f} | TT move-hit={move_hit_rate:.2f}% | "
            f"TT cutoff={hit_rate:.2f}% | avg_time={avg_ms:.1f} ms",
            flush=True,
        )

    # Compute node reduction & speedup relative to baseline (Alpha-Beta thuong)
    base_nodes = summaries[0]["avg_nodes"]
    base_ms = summaries[0]["avg_time_ms"]
    for s in summaries:
        s["node_reduction_pct"] = round((1.0 - s["avg_nodes"] / base_nodes) * 100.0, 2) if base_nodes else 0.0
        s["speedup_x"] = round(base_ms / s["avg_time_ms"], 2) if s["avg_time_ms"] else 0.0

    payload = {"depth": depth, "timeout_s": timeout_s, "summaries": summaries, "positions": per_position_rows}
    (results_dir / "bench_search.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = results_dir / "bench_search.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_position_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_position_rows)

    md_lines = [
        f"### Kết quả thực nghiệm Trục 1 — Tìm kiếm & Zobrist TT (`d = {depth}`, `{len(fens)}` thế cờ)",
        "",
        "| Cấu hình | Độ sâu TB | Số nút TB / nước | Giảm nút (%) | Số cắt Beta TB | TT Move-Hit (%) | TT Cutoff (%) | Thời gian TB (ms) | Tăng tốc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['config']} | {s['avg_depth']:.2f} | {s['avg_nodes']:,.1f} | "
            f"{s['node_reduction_pct']:.2f}% | {s['avg_cutoffs']:,.1f} | {s['tt_move_hit_rate_pct']:.2f}% | "
            f"{s['tt_hit_rate_pct']:.2f}% | {s['avg_time_ms']:.2f} | {s['speedup_x']:.2f}× |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (results_dir / "bench_search.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Alpha-Beta search configurations.")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "checkpoints" / "weights_init.npy")
    args = parser.parse_args()

    run_benchmark(
        depth=args.depth,
        timeout_s=args.timeout,
        max_positions=args.max_positions,
        weights_path=args.weights,
    )


if __name__ == "__main__":
    main()

