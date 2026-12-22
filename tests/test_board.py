import pytest

from src.engine.board import STARTPOS_FEN, Board
from src.engine.types import (
    BB,
    BK,
    BN,
    BP,
    CASTLE_BK,
    CASTLE_BQ,
    CASTLE_WK,
    CASTLE_WQ,
    EMPTY,
    WB,
    WK,
    WN,
    WP,
    WQ,
    Move,
)


def test_fen_roundtrip_and_invalid_fen():
    b = Board.from_fen(STARTPOS_FEN)
    assert b.to_fen() == STARTPOS_FEN
    assert b.squares[0] == 4  # a1 = WR
    assert b.squares[63] == 10  # h8 = BR

    with pytest.raises(ValueError):
        Board.from_fen("invalid fen string")

    with pytest.raises(ValueError):
        Board.from_fen("8/8/8/8/8/8/8 w - - 0 1")  # only 7 ranks


def test_unmake_promotion_capture_restores_exact_state():
    # White pawn on b7 captures black rook on a8 and promotes to Queen
    fen = "r3k2r/1P6/8/8/8/8/8/4K3 w kq - 0 1"
    b = Board.from_fen(fen)
    move = Move(from_sq=49, to_sq=56, promotion=WQ)

    b.make_move(move)
    assert b.squares[56] == WQ
    assert b.squares[49] == EMPTY
    assert (b.castling_rights & CASTLE_BQ) == 0
    assert (b.castling_rights & CASTLE_BK) == CASTLE_BK

    b.unmake_move(move)
    assert b.to_fen() == fen


def test_make_and_unmake_castling():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    b = Board.from_fen(fen)

    # White kingside: e1(4) -> g1(6), rook h1(7) -> f1(5)
    wk_castle = Move(from_sq=4, to_sq=6, is_castling=True)
    b.make_move(wk_castle)
    assert b.squares[6] == WK and b.squares[5] == 4
    assert b.squares[4] == EMPTY and b.squares[7] == EMPTY
    assert (b.castling_rights & (CASTLE_WK | CASTLE_WQ)) == 0

    # Black queenside: e8(60) -> c8(58), rook a8(56) -> d8(59)
    bq_castle = Move(from_sq=60, to_sq=58, is_castling=True)
    b.make_move(bq_castle)
    assert b.squares[58] == BK and b.squares[59] == 10
    assert b.squares[60] == EMPTY and b.squares[56] == EMPTY
    assert b.castling_rights == 0

    b.unmake_move(bq_castle)
    b.unmake_move(wk_castle)
    assert b.to_fen() == fen


def test_make_and_unmake_en_passant():
    fen = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
    b = Board.from_fen(fen)
    # e5(36) -> d6(43), captures d5(35)
    ep_move = Move(from_sq=36, to_sq=43, is_ep=True)

    b.make_move(ep_move)
    assert b.squares[43] == WP
    assert b.squares[36] == EMPTY
    assert b.squares[35] == EMPTY
    assert b.ep_square == -1

    b.unmake_move(ep_move)
    assert b.to_fen() == fen


def test_threefold_repetition_and_fifty_move_draw():
    b = Board.from_fen(STARTPOS_FEN)
    assert not b.is_threefold_repetition()
    assert not b.is_fifty_move_draw()

    # Repeat knight moves back and forth twice to reach 3rd occurrence of startpos
    w_out = Move(1, 18)   # Nb1-c3
    b_out = Move(57, 42)  # Nb8-c6
    w_back = Move(18, 1)  # Nc3-b1
    b_back = Move(42, 57) # Nc6-b8

    for _ in range(2):
        for m in (w_out, b_out, w_back, b_back):
            b.make_move(m)

    assert b.is_threefold_repetition()

    b_fifty = Board.from_fen("4k3/8/8/8/8/8/8/4K2R w - - 100 60")
    assert b_fifty.is_fifty_move_draw()


def test_insufficient_material():
    assert Board.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").is_insufficient_material()
    assert Board.from_fen("4k3/8/8/8/8/8/8/4KN2 w - - 0 1").is_insufficient_material()
    assert Board.from_fen("4k3/8/8/8/8/8/8/4KB2 w - - 0 1").is_insufficient_material()
    # Same-colored bishops (c1=2 dark, f8=61 dark? Wait: c1=(0+2)=2 even=dark, f8=(7+5)=12 even=dark)
    assert Board.from_fen("5b2/4k3/8/8/8/8/8/2B1K3 w - - 0 1").is_insufficient_material()
    # Opposite-colored bishops (c1=dark, c8=(7+2)=9 odd=light) -> NOT insufficient
    assert not Board.from_fen("2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1").is_insufficient_material()
    # Pawn on board -> NOT insufficient
    assert not Board.from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").is_insufficient_material()
