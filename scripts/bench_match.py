"""Automated swapped-color AI vs. AI evaluation runner for Chapter 4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, is_in_check
from src.engine.types import WHITE
from src.web.agent_runner import DualAgentRunner


def _play_single_game(
    fen: str,
    white_weights: str | Path | None,
    black_weights: str | Path | None,
    d_max: int,
    timeout_s: float,
    max_moves: int,
) -> tuple[str, str]:
    board = Board.from_fen(fen)
    runner = DualAgentRunner(
        white_weights_path=white_weights,
        black_weights_path=black_weights,
        d_max=d_max,
        timeout_s=timeout_s,
    )
    moves: list[str] = []
    result = "1/2-1/2"

    for _ in range(max_moves):
        legal = generate_legal_moves(board)
        if not legal:
            if is_in_check(board, board.turn):
                result = "0-1" if board.turn == WHITE else "1-0"
            else:
                result = "1/2-1/2"
            break
        if board.is_threefold_repetition() or board.is_fifty_move_draw() or board.is_insufficient_material():
            result = "1/2-1/2"
            break

        move, _ = runner.choose_move(board)
        if move is None:
            break
        board.make_move(move)
        moves.append(move.uci())

    pgn = f'[Event "Bench Match"]\n[Result "{result}"]\n\n' + " ".join(moves) + f" {result}\n"
    return result, pgn


def run_match(
    openings: list[str],
    w_white_path: str | Path | None,
    w_black_path: str | Path | None,
    d_max: int = 2,
    timeout_s: float = 1.0,
    max_moves: int = 120,
) -> dict:
    """Run two swapped-color games per opening (scoring from w_white_path perspective)."""
    wins = 0
    draws = 0
    losses = 0
    pgn_list: list[str] = []

    for fen in openings:
        # Game 1: Candidate (w_white_path) plays White
        res1, pgn1 = _play_single_game(fen, w_white_path, w_black_path, d_max, timeout_s, max_moves)
        pgn_list.append(pgn1)
        if res1 == "1-0":
            wins += 1
        elif res1 == "0-1":
            losses += 1
        else:
            draws += 1

        # Game 2: Swapped colors — Candidate plays Black
        res2, pgn2 = _play_single_game(fen, w_black_path, w_white_path, d_max, timeout_s, max_moves)
        pgn_list.append(pgn2)
        if res2 == "0-1":
            wins += 1
        elif res2 == "1-0":
            losses += 1
        else:
            draws += 1

    return {
        "total_games": wins + draws + losses,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "pgn_list": pgn_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run swapped-color AI vs. AI benchmark match.")
    parser.add_argument("--openings", default="data/openings.fen")
    parser.add_argument("--candidate", default="checkpoints/weights_trained.npy")
    parser.add_argument("--baseline", default="checkpoints/weights_init.npy")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=2.5)
    parser.add_argument("--limit", type=int, default=0, help="Limit number of openings (0 = all)")
    parser.add_argument("--max-moves", type=int, default=120)
    args = parser.parse_args()

    lines = Path(args.openings).read_text(encoding="utf-8").splitlines()
    openings = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
    if args.limit > 0:
        openings = openings[: args.limit]

    summary = run_match(openings, args.candidate, args.baseline, args.depth, args.timeout, args.max_moves)
    output = {k: v for k, v in summary.items() if k != "pgn_list"}
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
