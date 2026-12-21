import pytest

from src.engine.types import (
    BLACK,
    BK,
    BP,
    EMPTY,
    WHITE,
    WK,
    WP,
    WQ,
    Move,
    SearchTelemetry,
    UndoInfo,
)


def test_color_and_piece_constants():
    assert WHITE == 0
    assert BLACK == 1
    assert EMPTY == 0
    assert WP == 1 and WK == 6
    assert BP == 7 and BK == 12


def test_move_uci_and_from_uci():
    m1 = Move(from_sq=12, to_sq=28)
    assert m1.uci() == "e2e4"
    assert Move.from_uci("e2e4") == m1

    m2 = Move(from_sq=52, to_sq=60, promotion=WQ)
    assert m2.uci() == "e7e8q"
    assert Move.from_uci("e7e8q") == m2


def test_move_from_uci_invalid_raises():
    with pytest.raises(ValueError):
        Move.from_uci("bad")


def test_undo_info_and_telemetry_dataclasses():
    undo = UndoInfo(
        captured_piece=BP,
        castling_rights=15,
        ep_square=-1,
        halfmove_clock=0,
        zobrist_key=0x1234ABCD,
    )
    assert undo.captured_piece == BP
    assert undo.zobrist_key == 0x1234ABCD

    tele = SearchTelemetry(
        depth=4,
        nodes_visited=12500,
        cutoffs=3400,
        tt_hits=890,
        elapsed_time_ms=142.5,
        eval_score=0.35,
    )
    assert tele.depth == 4
    assert tele.eval_score == pytest.approx(0.35)
