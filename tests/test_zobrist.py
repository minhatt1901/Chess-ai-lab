"""Tests for 64-bit Zobrist hashing, incremental XOR updates, and Transposition Table."""

from __future__ import annotations

import chess
import pytest

from src.engine._compat import STARTPOS_FEN, load_board_backend
from src.engine.tt import (
    DEFAULT_TT_SIZE,
    FLAG_EXACT,
    FLAG_LOWERBOUND,
    FLAG_UPPERBOUND,
    MATE_SCORE,
    TranspositionTable,
    denormalize_score_for_probe,
    normalize_score_for_store,
)
from src.engine.types import Move, WQ
from src.engine.zobrist import Z_PIECE, compute_hash


def test_incremental_zobrist_matches_full_rehash_across_special_moves():
    BoardCls, gen_moves, _ = load_board_backend()
    # Positions covering castling, en passant, promotions, and captures.
    fens = [
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # Kiwipete
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",  # EP & pin
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",  # Promo & castle
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # EP available
    ]
    for fen in fens:
        b = BoardCls.from_fen(fen)
        initial_key = compute_hash(b)
        assert b.zobrist_key == initial_key
        for mv in gen_moves(b):
            b.make_move(mv)
            assert b.zobrist_key == compute_hash(b), f"Hash mismatch after {mv.uci()} on {fen}"
            b.unmake_move(mv)
            assert b.zobrist_key == initial_key, f"Hash not restored after unmake {mv.uci()} on {fen}"


def test_zobrist_transposition_same_position_same_hash():
    BoardCls, gen_moves, _ = load_board_backend()

    def play_seq(ucis: list[str]) -> int:
        b = BoardCls.from_fen(STARTPOS_FEN)
        for u in ucis:
            legal = {m.uci(): m for m in gen_moves(b)}
            b.make_move(legal[u])
        return b.zobrist_key

    # True transposition (same ep_square = -1): 1.e4 e5 2.Nf3 Nc6 3.Nc3 == 1.e4 e5 2.Nc3 Nc6 3.Nf3
    k1 = play_seq(["e2e4", "e7e5", "g1f3", "b8c6", "b1c3"])
    k2 = play_seq(["e2e4", "e7e5", "b1c3", "b8c6", "g1f3"])
    assert k1 == k2

    # Different en passant state (ep=- vs ep=e6) must yield distinct hashes
    ke1 = play_seq(["e2e4", "e7e5", "g1f3", "b8c6"])
    ke2 = play_seq(["g1f3", "b8c6", "e2e4", "e7e5"])
    assert ke1 != ke2


def test_zobrist_distinguishes_side_castling_and_ep():
    BoardCls, _, _ = load_board_backend()
    # Different side to move
    w = BoardCls.from_fen("8/8/8/8/8/8/8/4K2k w - - 0 1")
    b = BoardCls.from_fen("8/8/8/8/8/8/8/4K2k b - - 0 1")
    assert compute_hash(w) != compute_hash(b)

    # Different castling rights
    c1 = BoardCls.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    c2 = BoardCls.from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    assert compute_hash(c1) != compute_hash(c2)

    # Different en passant file
    e1 = BoardCls.from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    e2 = BoardCls.from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3")
    assert compute_hash(e1) != compute_hash(e2)


def test_zobrist_table_64bit_entropy():
    for piece in range(1, 13):
        for sq in range(64):
            val = Z_PIECE[piece][sq]
            assert 0 < val < (1 << 64)


def test_tt_fixed_size_and_depth_preferred_replacement():
    tt = TranspositionTable(size=1024)
    mv1 = Move(12, 28)
    mv2 = Move(6, 21)

    tt.store(key=0xABC, depth=3, score=0.4, flag=FLAG_EXACT, best_move=mv1, ply=1, pv_tail=(mv1,))
    # Shallower entry must NOT overwrite deeper entry
    tt.store(key=0xABC, depth=2, score=0.9, flag=FLAG_EXACT, best_move=mv2, ply=1)
    cutoff, score, entry = tt.probe(key=0xABC, depth=3, alpha=-1.0, beta=1.0, ply=1)
    assert cutoff is True
    assert score == pytest.approx(0.4)
    assert entry is not None and entry.best_move == mv1
    assert entry.pv_tail == (mv1,)

    # Same or greater depth SHOULD overwrite
    tt.store(key=0xABC, depth=4, score=-0.2, flag=FLAG_EXACT, best_move=mv2, ply=1)
    cutoff, score, entry = tt.probe(key=0xABC, depth=3, alpha=-1.0, beta=1.0, ply=1)
    assert cutoff is True
    assert score == pytest.approx(-0.2)
    assert entry is not None and entry.best_move == mv2

    # Default size is 2^20
    assert DEFAULT_TT_SIZE == 1 << 20


def test_tt_bound_flags():
    tt = TranspositionTable(size=256)
    mv = Move(0, 1)
    tt.store(key=1, depth=3, score=0.5, flag=FLAG_LOWERBOUND, best_move=mv, ply=0)
    assert tt.probe(1, depth=3, alpha=-1.0, beta=0.4, ply=0)[0] is True
    assert tt.probe(1, depth=3, alpha=-1.0, beta=0.6, ply=0)[0] is False

    tt.store(key=2, depth=3, score=-0.5, flag=FLAG_UPPERBOUND, best_move=mv, ply=0)
    assert tt.probe(2, depth=3, alpha=-0.4, beta=1.0, ply=0)[0] is True
    assert tt.probe(2, depth=3, alpha=-0.6, beta=1.0, ply=0)[0] is False


def test_tt_mate_score_ply_normalization():
    tt = TranspositionTable(size=256)
    mv = Move(52, 60, promotion=WQ)
    root_score = MATE_SCORE - 5  # mate in 5 from root
    stored = normalize_score_for_store(root_score, ply=3)
    assert denormalize_score_for_probe(stored, ply=3) == pytest.approx(root_score)
    # Same node reached at ply=1 should report mate in 3 from root
    assert denormalize_score_for_probe(stored, ply=1) == pytest.approx(MATE_SCORE - 3)

    tt.store(key=0x77, depth=4, score=-(MATE_SCORE - 4), flag=FLAG_EXACT, best_move=mv, ply=2)
    cutoff, score, _ = tt.probe(key=0x77, depth=4, alpha=-2000.0, beta=2000.0, ply=4)
    assert cutoff is True
    assert score == pytest.approx(-(MATE_SCORE - 6))


def test_tt_clear_resets_entries_and_stats():
    tt = TranspositionTable(size=256)
    tt.store(key=123, depth=2, score=0.1, flag=FLAG_EXACT, best_move=Move(12, 28), ply=0)
    tt.probe(key=123, depth=2, alpha=-1.0, beta=1.0, ply=0)
    assert tt.hits == 1
    tt.clear()
    assert tt.hits == 0 and tt.probes == 0 and tt.stores == 0
    assert tt.probe(key=123, depth=2, alpha=-1.0, beta=1.0, ply=0)[2] is None


def test_tt_invalid_size_raises():
    with pytest.raises(ValueError):
        TranspositionTable(size=1000)


def test_board_matches_python_chess_perft_depth2():
    """Verify compat adapter legality & unmake integrity against python-chess."""
    BoardCls, gen_moves, _ = load_board_backend()
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

    def perft(b, d: int) -> int:
        if d == 0:
            return 1
        total = 0
        for mv in gen_moves(b):
            b.make_move(mv)
            total += perft(b, d - 1)
            b.unmake_move(mv)
        return total

    board = BoardCls.from_fen(fen)
    assert perft(board, 2) == 2039
    assert board.to_fen() == chess.Board(fen).fen()
