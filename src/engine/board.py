"""64-square chess board representation with O(1) make/unmake move."""

from __future__ import annotations

import random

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
    UndoInfo,
    square_to_uci,
    uci_to_square,
)

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_FEN_TO_PIECE: dict[str, int] = {
    "P": WP,
    "N": WN,
    "B": WB,
    "R": WR,
    "Q": WQ,
    "K": WK,
    "p": BP,
    "n": BN,
    "b": BB,
    "r": BR,
    "q": BQ,
    "k": BK,
}
_PIECE_TO_FEN: dict[int, str] = {v: k for k, v in _FEN_TO_PIECE.items()}

# Castling rights mask updated by (mask[from_sq] & mask[to_sq])
_CASTLING_MASK: list[int] = [15] * 64
_CASTLING_MASK[0] &= ~CASTLE_WQ
_CASTLING_MASK[4] &= ~(CASTLE_WK | CASTLE_WQ)
_CASTLING_MASK[7] &= ~CASTLE_WK
_CASTLING_MASK[56] &= ~CASTLE_BQ
_CASTLING_MASK[60] &= ~(CASTLE_BK | CASTLE_BQ)
_CASTLING_MASK[63] &= ~CASTLE_BK

# Deterministic 64-bit Zobrist keys for repetition tracking & incremental hashing
_rng = random.Random(0x20261221)
_ZOBRIST_PIECE: list[list[int]] = [
    [_rng.getrandbits(64) for _ in range(64)] for _ in range(13)
]
_ZOBRIST_SIDE: int = _rng.getrandbits(64)
_ZOBRIST_CASTLE: list[int] = [_rng.getrandbits(64) for _ in range(16)]
_ZOBRIST_EP: list[int] = [_rng.getrandbits(64) for _ in range(8)]


def _castling_to_str(rights: int) -> str:
    out = ""
    if rights & CASTLE_WK:
        out += "K"
    if rights & CASTLE_WQ:
        out += "Q"
    if rights & CASTLE_BK:
        out += "k"
    if rights & CASTLE_BQ:
        out += "q"
    return out or "-"


class Board:
    """Chess board state using a 64-element array and O(1) Undo Stack."""

    def __init__(self) -> None:
        self.squares: list[int] = [EMPTY] * 64
        self.turn: int = WHITE
        self.castling_rights: int = 0
        self.ep_square: int = -1
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1
        self.zobrist_key: int = 0
        self.undo_stack: list[UndoInfo] = []
        self.history_keys: list[int] = []

    def compute_zobrist_key(self) -> int:
        """Compute full 64-bit Zobrist key from current board state."""
        key = 0
        for sq, piece in enumerate(self.squares):
            if piece != EMPTY:
                key ^= _ZOBRIST_PIECE[piece][sq]
        if self.turn == BLACK:
            key ^= _ZOBRIST_SIDE
        key ^= _ZOBRIST_CASTLE[self.castling_rights]
        if self.ep_square != -1:
            key ^= _ZOBRIST_EP[self.ep_square % 8]
        return key

    @classmethod
    def from_fen(cls, fen: str = STARTPOS_FEN) -> Board:
        """Parse a FEN string into a Board instance."""
        parts = fen.strip().split()
        if len(parts) != 6:
            raise ValueError(f"FEN must have 6 fields, got {len(parts)}: {fen!r}")

        placement, turn_str, castling_str, ep_str, half_str, full_str = parts
        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError(f"FEN placement must have 8 ranks: {fen!r}")

        board = cls()
        for fen_rank_idx, rank_str in enumerate(ranks):
            rank = 7 - fen_rank_idx
            file_idx = 0
            for ch in rank_str:
                if ch.isdigit():
                    step = int(ch)
                    if not 1 <= step <= 8:
                        raise ValueError(f"Invalid digit in FEN rank: {ch!r}")
                    file_idx += step
                elif ch in _FEN_TO_PIECE:
                    if file_idx >= 8:
                        raise ValueError(f"Too many files in FEN rank: {rank_str!r}")
                    board.squares[rank * 8 + file_idx] = _FEN_TO_PIECE[ch]
                    file_idx += 1
                else:
                    raise ValueError(f"Invalid FEN character: {ch!r}")
            if file_idx != 8:
                raise ValueError(f"Rank does not span 8 files: {rank_str!r}")

        if turn_str == "w":
            board.turn = WHITE
        elif turn_str == "b":
            board.turn = BLACK
        else:
            raise ValueError(f"Invalid turn in FEN: {turn_str!r}")

        if castling_str != "-":
            for ch in castling_str:
                if ch == "K":
                    board.castling_rights |= CASTLE_WK
                elif ch == "Q":
                    board.castling_rights |= CASTLE_WQ
                elif ch == "k":
                    board.castling_rights |= CASTLE_BK
                elif ch == "q":
                    board.castling_rights |= CASTLE_BQ
                else:
                    raise ValueError(f"Invalid castling char in FEN: {ch!r}")

        board.ep_square = -1 if ep_str == "-" else uci_to_square(ep_str)
        board.halfmove_clock = int(half_str)
        board.fullmove_number = int(full_str)
        if board.halfmove_clock < 0 or board.fullmove_number < 1:
            raise ValueError("Invalid move clocks in FEN")

        board.zobrist_key = board.compute_zobrist_key()
        board.history_keys = [board.zobrist_key]
        return board

    def to_fen(self) -> str:
        """Serialize current board state to a FEN string."""
        rank_strs: list[str] = []
        for rank in range(7, -1, -1):
            empty_count = 0
            row = ""
            for file_idx in range(8):
                piece = self.squares[rank * 8 + file_idx]
                if piece == EMPTY:
                    empty_count += 1
                else:
                    if empty_count:
                        row += str(empty_count)
                        empty_count = 0
                    row += _PIECE_TO_FEN[piece]
            if empty_count:
                row += str(empty_count)
            rank_strs.append(row)

        turn_str = "w" if self.turn == WHITE else "b"
        castling_str = _castling_to_str(self.castling_rights)
        ep_str = "-" if self.ep_square == -1 else square_to_uci(self.ep_square)
        return (
            f"{'/'.join(rank_strs)} {turn_str} {castling_str} "
            f"{ep_str} {self.halfmove_clock} {self.fullmove_number}"
        )

    def make_move(self, move: Move) -> None:
        """Apply a move in-place and push state snapshot onto Undo Stack."""
        from_sq = move.from_sq
        to_sq = move.to_sq
        moving_piece = self.squares[from_sq]
        captured = self.squares[to_sq]

        self.undo_stack.append(
            UndoInfo(
                captured_piece=captured,
                castling_rights=self.castling_rights,
                ep_square=self.ep_square,
                halfmove_clock=self.halfmove_clock,
                zobrist_key=self.zobrist_key,
            )
        )

        key = self.zobrist_key
        if self.ep_square != -1:
            key ^= _ZOBRIST_EP[self.ep_square % 8]
        key ^= _ZOBRIST_CASTLE[self.castling_rights]

        # Remove moving piece from origin
        key ^= _ZOBRIST_PIECE[moving_piece][from_sq]
        self.squares[from_sq] = EMPTY

        # Handle capture (normal or en passant)
        if move.is_ep:
            ep_cap_sq = to_sq - 8 if self.turn == WHITE else to_sq + 8
            ep_pawn = self.squares[ep_cap_sq]
            key ^= _ZOBRIST_PIECE[ep_pawn][ep_cap_sq]
            self.squares[ep_cap_sq] = EMPTY
        elif captured != EMPTY:
            key ^= _ZOBRIST_PIECE[captured][to_sq]

        # Place moving or promoted piece at destination
        placed_piece = move.promotion if move.promotion != EMPTY else moving_piece
        self.squares[to_sq] = placed_piece
        key ^= _ZOBRIST_PIECE[placed_piece][to_sq]

        # Handle castling rook shift
        if move.is_castling:
            if to_sq == 6:  # White kingside
                rook_from, rook_to = 7, 5
            elif to_sq == 2:  # White queenside
                rook_from, rook_to = 0, 3
            elif to_sq == 62:  # Black kingside
                rook_from, rook_to = 63, 61
            else:  # Black queenside (to_sq == 58)
                rook_from, rook_to = 56, 59
            rook = self.squares[rook_from]
            self.squares[rook_from] = EMPTY
            self.squares[rook_to] = rook
            key ^= _ZOBRIST_PIECE[rook][rook_from] ^ _ZOBRIST_PIECE[rook][rook_to]

        # Update castling rights
        self.castling_rights &= _CASTLING_MASK[from_sq] & _CASTLING_MASK[to_sq]
        key ^= _ZOBRIST_CASTLE[self.castling_rights]

        # Update en passant square on double pawn push
        self.ep_square = -1
        if moving_piece in (WP, BP) and abs(to_sq - from_sq) == 16:
            self.ep_square = (from_sq + to_sq) // 2
            key ^= _ZOBRIST_EP[self.ep_square % 8]

        # Update clocks and turn
        if moving_piece in (WP, BP) or captured != EMPTY or move.is_ep:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        if self.turn == BLACK:
            self.fullmove_number += 1
        self.turn ^= 1
        key ^= _ZOBRIST_SIDE

        self.zobrist_key = key
        self.history_keys.append(key)

    def unmake_move(self, move: Move) -> None:
        """Restore board state from the Undo Stack in O(1)."""
        undo = self.undo_stack.pop()
        self.history_keys.pop()

        self.turn ^= 1
        if self.turn == BLACK:
            self.fullmove_number -= 1

        self.castling_rights = undo.castling_rights
        self.ep_square = undo.ep_square
        self.halfmove_clock = undo.halfmove_clock
        self.zobrist_key = undo.zobrist_key

        from_sq = move.from_sq
        to_sq = move.to_sq

        if move.promotion != EMPTY:
            restored_piece = WP if self.turn == WHITE else BP
        else:
            restored_piece = self.squares[to_sq]

        self.squares[from_sq] = restored_piece

        if move.is_ep:
            self.squares[to_sq] = EMPTY
            ep_cap_sq = to_sq - 8 if self.turn == WHITE else to_sq + 8
            self.squares[ep_cap_sq] = BP if self.turn == WHITE else WP
        else:
            self.squares[to_sq] = undo.captured_piece

        if move.is_castling:
            if to_sq == 6:
                rook_from, rook_to = 7, 5
            elif to_sq == 2:
                rook_from, rook_to = 0, 3
            elif to_sq == 62:
                rook_from, rook_to = 63, 61
            else:
                rook_from, rook_to = 56, 59
            self.squares[rook_from] = self.squares[rook_to]
            self.squares[rook_to] = EMPTY

    def is_threefold_repetition(self) -> bool:
        """Return True if the current position has occurred at least 3 times."""
        current = self.zobrist_key
        count = 0
        for k in reversed(self.history_keys):
            if k == current:
                count += 1
                if count >= 3:
                    return True
        return False

    def is_fifty_move_draw(self) -> bool:
        """Return True if 50 full moves (100 half-moves) elapsed without pawn/capture."""
        return self.halfmove_clock >= 100

    def is_insufficient_material(self) -> bool:
        """Return True for dead draw material combinations (K vs K, K+N/B vs K, K+B vs K+B same color)."""
        white_minors: list[tuple[int, int]] = []
        black_minors: list[tuple[int, int]] = []

        for sq, piece in enumerate(self.squares):
            if piece in (EMPTY, WK, BK):
                continue
            if piece in (WP, WR, WQ, BP, BR, BQ):
                return False
            if piece in (WN, WB):
                white_minors.append((piece, sq))
            elif piece in (BN, BB):
                black_minors.append((piece, sq))

        total_minors = len(white_minors) + len(black_minors)
        if total_minors <= 1:
            return True
        if total_minors == 2 and len(white_minors) == 1 and len(black_minors) == 1:
            w_piece, w_sq = white_minors[0]
            b_piece, b_sq = black_minors[0]
            if w_piece == WB and b_piece == BB:
                w_color = (w_sq // 8 + w_sq % 8) & 1
                b_color = (b_sq // 8 + b_sq % 8) & 1
                return w_color == b_color
        return False
