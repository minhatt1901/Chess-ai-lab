import json
from pathlib import Path

import chess

from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, perft


def test_perft_suites_match_reference():
    suites = json.loads(Path("data/perft_suites.json").read_text(encoding="utf-8"))
    for s in suites:
        b = Board.from_fen(s["fen"])
        for d_str, expected in s["depths"].items():
            d = int(d_str)
            if d <= 3 or (s["name"] == "Initial Position" and d <= 4):
                assert perft(b, d) == expected, f"Failed {s['name']} at depth {d}"


def test_movegen_matches_python_chess_oracle():
    for path_str in ("data/bench_positions.fen", "data/openings.fen"):
        for fen in Path(path_str).read_text(encoding="utf-8").splitlines():
            fen = fen.strip()
            if not fen or fen.startswith("#"):
                continue
            ours = {m.uci() for m in generate_legal_moves(Board.from_fen(fen))}
            oracle = {m.uci() for m in chess.Board(fen).legal_moves}
            assert ours == oracle, f"Mismatch on FEN ({path_str}): {fen}"
