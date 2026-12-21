"""Core data structures and constants shared across engine, RL, and Web UI."""

from __future__ import annotations

from dataclasses import dataclass

# Side to move
WHITE: int = 0
BLACK: int = 1

# Piece codes (0 = empty, 1..6 = White, 7..12 = Black)
EMPTY: int = 0
WP: int = 1
WN: int = 2
WB: int = 3
WR: int = 4
WQ: int = 5
WK: int = 6

BP: int = 7
BN: int = 8
BB: int = 9
BR: int = 10
BQ: int = 11
BK: int = 12

# Castling rights bitmask
CASTLE_WK: int = 1
CASTLE_WQ: int = 2
CASTLE_BK: int = 4
CASTLE_BQ: int = 8

_PROMO_TO_CHAR: dict[int, str] = {
    WN: "n",
    WB: "b",
    WR: "r",
    WQ: "q",
    BN: "n",
    BB: "b",
    BR: "r",
    BQ: "q",
}

_CHAR_TO_WHITE_PROMO: dict[str, int] = {"n": WN, "b": WB, "r": WR, "q": WQ}
_CHAR_TO_BLACK_PROMO: dict[str, int] = {"n": BN, "b": BB, "r": BR, "q": BQ}


def square_to_uci(sq: int) -> str:
    """Convert square index (0=a1 .. 63=h8) to algebraic coordinate."""
    if not 0 <= sq < 64:
        raise ValueError(f"Square index out of range: {sq}")
    return f"{chr(ord('a') + (sq % 8))}{1 + (sq // 8)}"


def uci_to_square(coord: str) -> int:
    """Convert algebraic coordinate ('a1'..'h8') to square index (0..63)."""
    if len(coord) != 2 or coord[0] not in "abcdefgh" or coord[1] not in "12345678":
        raise ValueError(f"Invalid square coordinate: {coord!r}")
    file_idx = ord(coord[0]) - ord("a")
    rank_idx = int(coord[1]) - 1
    return rank_idx * 8 + file_idx


@dataclass(slots=True, frozen=True)
class Move:
    """Compact representation of a chess move."""

    from_sq: int
    to_sq: int
    promotion: int = EMPTY
    is_ep: bool = False
    is_castling: bool = False

    def uci(self) -> str:
        """Return UCI string (e.g. 'e2e4', 'e7e8q')."""
        promo = _PROMO_TO_CHAR.get(self.promotion, "")
        return f"{square_to_uci(self.from_sq)}{square_to_uci(self.to_sq)}{promo}"

    @classmethod
    def from_uci(cls, uci_str: str, turn: int = WHITE) -> Move:
        """Parse a UCI move string into a Move."""
        s = uci_str.strip().lower()
        if len(s) not in (4, 5):
            raise ValueError(f"Invalid UCI move string: {uci_str!r}")
        from_sq = uci_to_square(s[:2])
        to_sq = uci_to_square(s[2:4])
        promotion = EMPTY
        if len(s) == 5:
            promo_map = _CHAR_TO_WHITE_PROMO if turn == WHITE else _CHAR_TO_BLACK_PROMO
            if s[4] not in promo_map:
                raise ValueError(f"Invalid promotion piece in UCI move: {uci_str!r}")
            promotion = promo_map[s[4]]
        return cls(from_sq=from_sq, to_sq=to_sq, promotion=promotion)


@dataclass(slots=True)
class UndoInfo:
    """State snapshot pushed onto Undo Stack for O(1) unmake_move."""

    captured_piece: int
    castling_rights: int
    ep_square: int
    halfmove_clock: int
    zobrist_key: int


@dataclass(slots=True)
class SearchTelemetry:
    """Per-move search diagnostics displayed in the AI vs. AI dashboard."""

    depth: int
    nodes_visited: int
    cutoffs: int
    tt_hits: int
    elapsed_time_ms: float
    eval_score: float
