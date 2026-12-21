"""64-bit Zobrist hashing with O(1) incremental XOR updates.

Deterministic seed ensures reproducible hash keys across runs and platforms.
"""

from __future__ import annotations

import random

from src.engine.types import (
    BK,
    BLACK,
    BP,
    EMPTY,
    WHITE,
    WK,
    WP,
    WR,
    BR,
    Move,
)

_SEED: int = 0xC4E55A1_20260001
_MASK64: int = (1 << 64) - 1


def _init_tables() -> tuple[list[list[int]], int, list[int], list[int]]:
    rng = random.Random(_SEED)
    # 13 slots: index 0 (EMPTY) stays all zeros so XORing EMPTY is a no-op.
    piece_table: list[list[int]] = [[0] * 64]
    for _ in range(1, 13):
        piece_table.append([rng.getrandbits(64) for _ in range(64)])
    side_key = rng.getrandbits(64)
    # Precompute all 16 combinations of the 4-bit castling rights mask.
    castle_bits = [rng.getrandbits(64) for _ in range(4)]
    castle_table = [0] * 16
    for mask in range(16):
        val = 0
        for bit in range(4):
            if mask & (1 << bit):
                val ^= castle_bits[bit]
        castle_table[mask] = val
    ep_file_table = [rng.getrandbits(64) for _ in range(8)]
    return piece_table, side_key, castle_table, ep_file_table


Z_PIECE, Z_SIDE, Z_CASTLE, Z_EP_FILE = _init_tables()


def compute_hash(board) -> int:
    """Compute the full 64-bit Zobrist hash of ``board`` from scratch."""
    key = 0
    squares = board.squares
    z_piece = Z_PIECE
    for sq in range(64):
        piece = squares[sq]
        if piece:
            key ^= z_piece[piece][sq]
    if board.turn == BLACK:
        key ^= Z_SIDE
    key ^= Z_CASTLE[board.castling_rights & 0xF]
    if board.ep_square != -1:
        key ^= Z_EP_FILE[board.ep_square & 7]
    return key & _MASK64


def ensure_zobrist_key(board) -> int:
    """Return ``board.zobrist_key`` if initialized, otherwise compute and cache it."""
    key = getattr(board, "zobrist_key", 0)
    if key == 0:
        key = compute_hash(board)
        if hasattr(board, "zobrist_key"):
            board.zobrist_key = key
    return key


def xor_piece(key: int, piece: int, sq: int) -> int:
    """Toggle a piece at ``sq`` in O(1)."""
    return key ^ Z_PIECE[piece][sq]


def xor_side(key: int) -> int:
    """Toggle side-to-move in O(1)."""
    return key ^ Z_SIDE


def xor_castling(key: int, old_rights: int, new_rights: int) -> int:
    """Update castling rights from ``old_rights`` to ``new_rights`` in O(1)."""
    if old_rights == new_rights:
        return key
    return key ^ Z_CASTLE[old_rights & 0xF] ^ Z_CASTLE[new_rights & 0xF]


def xor_ep(key: int, old_ep_sq: int, new_ep_sq: int) -> int:
    """Update en passant target square in O(1)."""
    if old_ep_sq != -1:
        key ^= Z_EP_FILE[old_ep_sq & 7]
    if new_ep_sq != -1:
        key ^= Z_EP_FILE[new_ep_sq & 7]
    return key


def update_key_for_move(
    key: int,
    moving_piece: int,
    move: Move,
    captured_piece: int,
    old_castling: int,
    new_castling: int,
    old_ep: int,
    new_ep: int,
) -> int:
    """Incrementally update a Zobrist key for a move in O(1) using XOR."""
    from_sq = move.from_sq
    to_sq = move.to_sq
    z_piece = Z_PIECE

    # Remove moving piece from origin and place moved/promoted piece on destination.
    key ^= z_piece[moving_piece][from_sq]
    placed_piece = move.promotion if move.promotion != EMPTY else moving_piece
    key ^= z_piece[placed_piece][to_sq]

    # Remove captured piece (en passant removes from the adjacent rank).
    if captured_piece != EMPTY:
        if move.is_ep:
            cap_sq = to_sq - 8 if moving_piece == WP else to_sq + 8
            key ^= z_piece[captured_piece][cap_sq]
        else:
            key ^= z_piece[captured_piece][to_sq]

    # Update rook for castling.
    if move.is_castling or ((moving_piece == WK or moving_piece == BK) and abs(to_sq - from_sq) == 2):
        if to_sq == 6:  # White O-O: h1 -> f1
            key ^= z_piece[WR][7] ^ z_piece[WR][5]
        elif to_sq == 2:  # White O-O-O: a1 -> d1
            key ^= z_piece[WR][0] ^ z_piece[WR][3]
        elif to_sq == 62:  # Black O-O: h8 -> f8
            key ^= z_piece[BR][63] ^ z_piece[BR][61]
        elif to_sq == 58:  # Black O-O-O: a8 -> d8
            key ^= z_piece[BR][56] ^ z_piece[BR][59]

    # Update castling rights, en passant file, and side to move.
    if old_castling != new_castling:
        key ^= Z_CASTLE[old_castling & 0xF] ^ Z_CASTLE[new_castling & 0xF]
    if old_ep != -1:
        key ^= Z_EP_FILE[old_ep & 7]
    if new_ep != -1:
        key ^= Z_EP_FILE[new_ep & 7]
    key ^= Z_SIDE

    return key & _MASK64

