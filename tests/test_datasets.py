import json
from pathlib import Path

from src.engine.board import Board


def _read_fen_lines(path_str: str) -> list[str]:
    lines = Path(path_str).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def test_perft_suites_exist_and_valid():
    suites = json.loads(Path("data/perft_suites.json").read_text(encoding="utf-8"))
    assert len(suites) >= 6
    for suite in suites:
        assert "name" in suite and "fen" in suite and "depths" in suite
        Board.from_fen(suite["fen"])
        for d in ("1", "2", "3", "4"):
            assert d in suite["depths"]
            assert isinstance(suite["depths"][d], int) and suite["depths"][d] > 0


def test_openings_and_bench_positions_exist_and_valid():
    openings = _read_fen_lines("data/openings.fen")
    assert len(openings) >= 30
    for fen in openings:
        Board.from_fen(fen)

    bench = _read_fen_lines("data/bench_positions.fen")
    assert len(bench) >= 20
    for fen in bench:
        Board.from_fen(fen)
