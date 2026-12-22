"""FIDE-compliant chess move generator and Perft counter."""

from __future__ import annotations

from src.engine.board import Board
from src.engine.types import (
    BB,
    BK,
    BLACK,
    BN,
    BP,
    BQ,
    BR,
    CASTLE_BK,
    CASTLE_BQ,
    CASTLE_WK,
    CASTLE_WQ,
    EMPTY,
    WB,
    WHITE,
    WK,
    WN,
    WP,
    WQ,
    WR,
    Move,
)

_KNIGHT_DELTAS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_KING_DELTAS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_ORTHO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAG_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))

_WHITE_PROMOS = (WQ, WR, WB, WN)
_BLACK_PROMOS = (BQ, BR, BB, BN)


def _is_white_piece(piece: int) -> bool:
    return WP <= piece <= WK


def _is_black_piece(piece: int) -> bool:
    return BP <= piece <= BK


def _is_friendly(piece: int, color: int) -> bool:
    return (WP <= piece <= WK) if color == WHITE else (BP <= piece <= BK)


def _is_enemy(piece: int, color: int) -> bool:
    return (BP <= piece <= BK) if color == WHITE else (WP <= piece <= WK)


def is_square_attacked(board: Board, sq: int, by_color: int) -> bool:
    """Return True if square `sq` is attacked by any piece of `by_color`."""
    squares = board.squares
    r, f = divmod(sq, 8)

    # Pawn attacks
    if by_color == WHITE:
        if r > 0:
            if f > 0 and squares[(r - 1) * 8 + (f - 1)] == WP:
                return True
            if f < 7 and squares[(r - 1) * 8 + (f + 1)] == WP:
                return True
        knight, bishop, rook, queen, king = WN, WB, WR, WQ, WK
    else:
        if r < 7:
            if f > 0 and squares[(r + 1) * 8 + (f - 1)] == BP:
                return True
            if f < 7 and squares[(r + 1) * 8 + (f + 1)] == BP:
                return True
        knight, bishop, rook, queen, king = BN, BB, BR, BQ, BK

    # Knight attacks
    for dr, df in _KNIGHT_DELTAS:
        nr, nf = r + dr, f + df
        if 0 <= nr < 8 and 0 <= nf < 8 and squares[nr * 8 + nf] == knight:
            return True

    # King attacks
    for dr, df in _KING_DELTAS:
        nr, nf = r + dr, f + df
        if 0 <= nr < 8 and 0 <= nf < 8 and squares[nr * 8 + nf] == king:
            return True

    # Orthogonal sliding attacks (Rook / Queen)
    for dr, df in _ORTHO_DIRS:
        nr, nf = r + dr, f + df
        while 0 <= nr < 8 and 0 <= nf < 8:
            p = squares[nr * 8 + nf]
            if p != EMPTY:
                if p == rook or p == queen:
                    return True
                break
            nr += dr
            nf += df

    # Diagonal sliding attacks (Bishop / Queen)
    for dr, df in _DIAG_DIRS:
        nr, nf = r + dr, f + df
        while 0 <= nr < 8 and 0 <= nf < 8:
            p = squares[nr * 8 + nf]
            if p != EMPTY:
                if p == bishop or p == queen:
                    return True
                break
            nr += dr
            nf += df

    return False


def find_king_square(board: Board, color: int) -> int:
    """Return square index of the king for `color`, or -1 if missing."""
    king_piece = WK if color == WHITE else BK
    for sq, piece in enumerate(board.squares):
        if piece == king_piece:
            return sq
    return -1


def is_in_check(board: Board, color: int) -> bool:
    """Return True if `color`'s king is currently under attack."""
    king_sq = find_king_square(board, color)
    if king_sq == -1:
        return False
    return is_square_attacked(board, king_sq, color ^ 1)


def generate_pseudo_legal_moves(board: Board) -> list[Move]:
    """Generate all pseudo-legal moves (castling check-safety included, pins filtered later)."""
    moves: list[Move] = []
    squares = board.squares
    turn = board.turn
    enemy = turn ^ 1
    promos = _WHITE_PROMOS if turn == WHITE else _BLACK_PROMOS

    for sq, piece in enumerate(squares):
        if piece == EMPTY or not _is_friendly(piece, turn):
            continue

        r, f = divmod(sq, 8)

        if piece == WP or piece == BP:
            forward = 1 if turn == WHITE else -1
            start_rank = 1 if turn == WHITE else 6
            promo_rank = 7 if turn == WHITE else 0

            # Single forward push
            nr = r + forward
            if 0 <= nr < 8:
                one_step = nr * 8 + f
                if squares[one_step] == EMPTY:
                    if nr == promo_rank:
                        for p in promos:
                            moves.append(Move(sq, one_step, promotion=p))
                    else:
                        moves.append(Move(sq, one_step))
                        # Double forward push
                        if r == start_rank:
                            two_step = (r + 2 * forward) * 8 + f
                            if squares[two_step] == EMPTY:
                                moves.append(Move(sq, two_step))

                # Diagonal captures & en passant
                for df in (-1, 1):
                    nf = f + df
                    if 0 <= nf < 8:
                        cap_sq = nr * 8 + nf
                        target = squares[cap_sq]
                        if target != EMPTY and _is_enemy(target, turn):
                            if nr == promo_rank:
                                for p in promos:
                                    moves.append(Move(sq, cap_sq, promotion=p))
                            else:
                                moves.append(Move(sq, cap_sq))
                        elif cap_sq == board.ep_square:
                            moves.append(Move(sq, cap_sq, is_ep=True))

        elif piece == WN or piece == BN:
            for dr, df in _KNIGHT_DELTAS:
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    to_sq = nr * 8 + nf
                    if not _is_friendly(squares[to_sq], turn):
                        moves.append(Move(sq, to_sq))

        elif piece == WB or piece == BB:
            for dr, df in _DIAG_DIRS:
                nr, nf = r + dr, f + df
                while 0 <= nr < 8 and 0 <= nf < 8:
                    to_sq = nr * 8 + nf
                    target = squares[to_sq]
                    if target == EMPTY:
                        moves.append(Move(sq, to_sq))
                    else:
                        if _is_enemy(target, turn):
                            moves.append(Move(sq, to_sq))
                        break
                    nr += dr
                    nf += df

        elif piece == WR or piece == BR:
            for dr, df in _ORTHO_DIRS:
                nr, nf = r + dr, f + df
                while 0 <= nr < 8 and 0 <= nf < 8:
                    to_sq = nr * 8 + nf
                    target = squares[to_sq]
                    if target == EMPTY:
                        moves.append(Move(sq, to_sq))
                    else:
                        if _is_enemy(target, turn):
                            moves.append(Move(sq, to_sq))
                        break
                    nr += dr
                    nf += df

        elif piece == WQ or piece == BQ:
            for dr, df in (*_ORTHO_DIRS, *_DIAG_DIRS):
                nr, nf = r + dr, f + df
                while 0 <= nr < 8 and 0 <= nf < 8:
                    to_sq = nr * 8 + nf
                    target = squares[to_sq]
                    if target == EMPTY:
                        moves.append(Move(sq, to_sq))
                    else:
                        if _is_enemy(target, turn):
                            moves.append(Move(sq, to_sq))
                        break
                    nr += dr
                    nf += df

        elif piece == WK or piece == BK:
            for dr, df in _KING_DELTAS:
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    to_sq = nr * 8 + nf
                    if not _is_friendly(squares[to_sq], turn):
                        moves.append(Move(sq, to_sq))

            # Castling
            if turn == WHITE and sq == 4:
                if (
                    (board.castling_rights & CASTLE_WK)
                    and squares[5] == EMPTY
                    and squares[6] == EMPTY
                    and squares[7] == WR
                    and not is_square_attacked(board, 4, enemy)
                    and not is_square_attacked(board, 5, enemy)
                    and not is_square_attacked(board, 6, enemy)
                ):
                    moves.append(Move(4, 6, is_castling=True))
                if (
                    (board.castling_rights & CASTLE_WQ)
                    and squares[3] == EMPTY
                    and squares[2] == EMPTY
                    and squares[1] == EMPTY
                    and squares[0] == WR
                    and not is_square_attacked(board, 4, enemy)
                    and not is_square_attacked(board, 3, enemy)
                    and not is_square_attacked(board, 2, enemy)
                ):
                    moves.append(Move(4, 2, is_castling=True))
            elif turn == BLACK and sq == 60:
                if (
                    (board.castling_rights & CASTLE_BK)
                    and squares[61] == EMPTY
                    and squares[62] == EMPTY
                    and squares[63] == BR
                    and not is_square_attacked(board, 60, enemy)
                    and not is_square_attacked(board, 61, enemy)
                    and not is_square_attacked(board, 62, enemy)
                ):
                    moves.append(Move(60, 62, is_castling=True))
                if (
                    (board.castling_rights & CASTLE_BQ)
                    and squares[59] == EMPTY
                    and squares[58] == EMPTY
                    and squares[57] == EMPTY
                    and squares[56] == BR
                    and not is_square_attacked(board, 60, enemy)
                    and not is_square_attacked(board, 59, enemy)
                    and not is_square_attacked(board, 58, enemy)
                ):
                    moves.append(Move(60, 58, is_castling=True))

    return moves


def generate_legal_moves(board: Board) -> list[Move]:
    """Generate all strictly legal FIDE moves for the side to move."""
    us = board.turn
    legal: list[Move] = []
    for move in generate_pseudo_legal_moves(board):
        board.make_move(move)
        if not is_in_check(board, us):
            legal.append(move)
        board.unmake_move(move)
    return legal


def perft(board: Board, depth: int) -> int:
    """Count total leaf nodes at `depth` plies from `board`."""
    if depth <= 0:
        return 1
    moves = generate_legal_moves(board)
    if depth == 1:
        return len(moves)
    nodes = 0
    for move in moves:
        board.make_move(move)
        nodes += perft(board, depth - 1)
        board.unmake_move(move)
    return nodes
