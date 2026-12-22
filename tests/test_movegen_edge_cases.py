from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, is_in_check, perft
from src.engine.types import BLACK, WHITE


def test_en_passant_horizontal_pin_illegal():
    # White King a5, White Pawn d5, Black Pawn e5 (ep e6), Black Rook h5
    fen = "8/8/8/K2Pp2r/8/8/8/4k3 w - e6 0 1"
    b = Board.from_fen(fen)
    ucis = {m.uci() for m in generate_legal_moves(b)}
    assert "d5e6" not in ucis


def test_castling_blocked_when_in_check_or_through_check():
    # Passing through check (f1 attacked by rook on f3)
    b_through = Board.from_fen("4k3/8/8/8/8/5r2/8/4K2R w K - 0 1")
    assert "e1g1" not in {m.uci() for m in generate_legal_moves(b_through)}

    # Currently in check (e1 attacked by rook on e3)
    b_in_check = Board.from_fen("4k3/8/8/8/8/4r3/8/R3K2R w KQ - 0 1")
    ucis = {m.uci() for m in generate_legal_moves(b_in_check)}
    assert "e1g1" not in ucis
    assert "e1c1" not in ucis

    # Allowed when clear
    b_ok = Board.from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    ucis_ok = {m.uci() for m in generate_legal_moves(b_ok)}
    assert "e1g1" in ucis_ok
    assert "e1c1" in ucis_ok


def test_stalemate_and_checkmate_have_zero_legal_moves():
    stalemate = Board.from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert generate_legal_moves(stalemate) == []
    assert not is_in_check(stalemate, BLACK)

    checkmate = Board.from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert generate_legal_moves(checkmate) == []
    assert is_in_check(checkmate, BLACK)


def test_pawn_promotion_generates_four_pieces_and_perft_startpos_depth2():
    b_promo = Board.from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    ucis = {m.uci() for m in generate_legal_moves(b_promo)}
    assert {"a7a8q", "a7a8r", "a7a8b", "a7a8n"}.issubset(ucis)

    b_start = Board.from_fen()
    assert perft(b_start, 1) == 20
    assert perft(b_start, 2) == 400
    assert b_start.turn == WHITE
