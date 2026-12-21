"""Compatibility adapter for Board/movegen while feat/core-web-eval is in progress.

Tries to import the team's native ``src.engine.board`` and ``src.engine.movegen`` first.
If they are not yet present on this branch, falls back to a thin wrapper over
``python-chess`` that conforms to the exact ``Board`` contract in ``docs/plan.md``.

This adapter is intended strictly for tests, training, and benchmarking until
``board.py`` and ``movegen.py`` are merged into ``main``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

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
)

STARTPOS_FEN: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Curated fallback ECO openings (40 positions, 2-4 ply) used if data/openings.fen is absent.
DEFAULT_OPENINGS_FEN: tuple[str, ...] = (
    # Open games (1.e4 e5)
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",  # King's Knight
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",  # 1.e4 e5 2.Nf3 Nc6
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",  # Ruy Lopez
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",  # Italian Game
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",  # Scotch Game
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",  # Four Knights
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",  # Petrov Defense
    "rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",  # Philidor Defense
    "rnbqkbnr/pppp1ppp/8/4p3/4PP2/8/PPPP2PP/RNBQKBNR b KQkq - 0 2",  # King's Gambit
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 2",  # Vienna Game
    "rnbqkbnr/pppp1ppp/8/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR b KQkq - 1 2",  # Bishop's Opening
    # Sicilian Defense (1.e4 c5)
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",  # Open Sicilian prep
    "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",  # 2...d6
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",  # 2...Nc6
    "rnbqkbnr/pp2pppp/8/2pp4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 3",  # Alapin/Closed mix
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 2",  # Closed Sicilian
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/2P5/PP1P1PPP/RNBQKBNR b KQkq - 0 2",  # Alapin Sicilian
    # French, Caro-Kann, Scandinavian, Pirc, Alekhine
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",  # French Defense
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",  # French Classical/Winawer
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",  # Caro-Kann Defense
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",  # Caro-Kann Main
    "rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",  # Scandinavian
    "rnbqkb1r/ppp1pppp/3p1n2/8/3PP3/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 3",  # Pirc Defense
    "rnbqkb1r/pppppppp/5n2/4P3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",  # Alekhine Defense
    "rnbqkbnr/pppppp1p/6p1/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2",  # Modern Defense
    # Queen's Pawn (1.d4 d5)
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",  # Queen's Gambit
    "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 1 3",  # QGD
    "rnbqkbnr/pp3ppp/2p1p3/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",  # Semi-Slav
    "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 1 3",  # Slav Defense
    "rnbqkbnr/ppp1pppp/8/3p4/3P1B2/8/PPP1PPPP/RN1QKBNR b KQkq - 1 2",  # London System
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R b KQkq - 1 2",  # 1.d4 d5 2.Nf3
    # Indian Defenses (1.d4 Nf6)
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 1 3",  # King's Indian / Grunfeld
    "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 1 3",  # Nimzo-Indian prep
    "rnbqkb1r/p1pppppp/1p3n2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 3",  # Queen's Indian prep
    "rnbqkb1r/ppp1pppp/3p1n2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 1 3",  # Old Indian
    "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 1 3",  # QID/Bogo prep
    "rnbqkb1r/ppppp1pp/5n2/5p2/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq - 0 3",  # Dutch Defense
    # Flank Openings
    "rnbqkbnr/pppp1ppp/8/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq - 1 2",  # English Reversed Sicilian
    "rnbqkbnr/pp1ppppp/8/2p5/2P5/5N2/PP1PPPPP/RNBQKB1R b KQkq - 1 2",  # English Symmetrical
    "rnbqkbnr/ppp1pppp/8/3p4/2P5/5N2/PP1PPPPP/RNBQKB1R b KQkq - 1 2",  # Reti Opening
)

# 24 balanced benchmark positions: 8 opening, 8 middlegame, 8 endgame.
DEFAULT_BENCH_POSITIONS_FEN: tuple[str, ...] = (
    # Opening (8)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 0 5",
    "rnbqk2r/ppp2ppp/4pn2/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 2 5",
    "rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R b KQkq - 0 5",
    "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 6",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/5NP1/PP2PPBP/RNBQK2R b KQkq - 1 4",
    # Middlegame (8)
    "r2q1rk1/pp2ppbp/2np1np1/2p5/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 4 8",
    "r1bq1rk1/1ppnbppp/p2p1n2/4p3/B3P3/3P1N2/PPP2PPP/RNBQ1RK1 w - - 0 8",
    "r2q1rk1/1p1nbppp/p2ppn2/6B1/3NP3/2N2Q2/PPP2PPP/2KR1B1R b - - 1 10",
    "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB3PPP/R2Q1RK1 w - - 2 11",
    "r1b2rk1/pp2bppp/2n1pn2/q1pp4/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 6 9",
    "r1b1qrk1/pp3pbp/2np1np1/2p1p3/2P1P3/2NP1NP1/PP3PBP/R1BQ1RK1 w - - 0 10",
    "r4rk1/1bqnbppp/pp2pn2/2pp4/2PP4/2NBPN2/PPQ2PPP/R4RK1 b - - 1 11",
    "r2qr1k1/ppp2ppp/2n2n2/3p2B1/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 2 11",
    # Endgame (8)
    "8/5pk1/6p1/3p3p/3P3P/6P1/5PK1/8 w - - 0 40",
    "8/1p3pk1/p2p2p1/P2P3p/1P5P/6P1/5PK1/8 w - - 0 38",
    "4r1k1/5ppp/p1p5/1p6/3P4/2P2N2/PP3PPP/4R1K1 w - - 0 25",
    "8/2r2pk1/p3p1p1/1p1pP3/3P4/P1R2PP1/1P4K1/8 w - - 0 35",
    "6k1/5pp1/4p2p/8/2B5/4P1P1/5P1P/3n2K1 w - - 0 32",
    "2r3k1/5ppp/4p3/3p4/3P4/4P3/5PPP/2R3K1 w - - 0 30",
    "8/3k4/3p1p2/2pP1P2/2P5/4K3/8/8 w - - 0 45",
    "8/5k2/4p3/1R6/8/4P3/5PK1/r7 w - - 0 42",
)


def _load_fen_file(path: Path, fallback: tuple[str, ...]) -> list[str]:
    if path.exists():
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if lines:
            return lines
    return list(fallback)


def load_openings_fens(repo_root: Path | None = None) -> list[str]:
    """Load openings from ``data/openings.fen`` if available, else curated ECO fallback."""
    root = repo_root or Path(__file__).resolve().parents[2]
    return _load_fen_file(root / "data" / "openings.fen", DEFAULT_OPENINGS_FEN)


def load_bench_fens(repo_root: Path | None = None) -> list[str]:
    """Load benchmark positions from ``data/bench_positions.fen`` if available, else fallback."""
    root = repo_root or Path(__file__).resolve().parents[2]
    return _load_fen_file(root / "data" / "bench_positions.fen", DEFAULT_BENCH_POSITIONS_FEN)


# Mapping between python-chess piece types/colors and src.engine.types piece codes.
_CHESS_TO_CODE: dict[tuple[int, bool], int] = {
    (1, True): WP,
    (2, True): WN,
    (3, True): WB,
    (4, True): WR,
    (5, True): WQ,
    (6, True): WK,
    (1, False): BP,
    (2, False): BN,
    (3, False): BB,
    (4, False): BR,
    (5, False): BQ,
    (6, False): BK,
}

_PROMO_CODE_TO_CHESS: dict[int, int] = {
    WN: 2,
    WB: 3,
    WR: 4,
    WQ: 5,
    BN: 2,
    BB: 3,
    BR: 4,
    BQ: 5,
}

_CHESS_PROMO_TO_CODE_W: dict[int, int] = {2: WN, 3: WB, 4: WR, 5: WQ}
_CHESS_PROMO_TO_CODE_B: dict[int, int] = {2: BN, 3: BB, 4: BR, 5: BQ}

_CORNER_RIGHTS_CLEAR: dict[int, int] = {
    0: CASTLE_WQ,
    7: CASTLE_WK,
    56: CASTLE_BQ,
    63: CASTLE_BK,
}


def _build_oracle_backend():
    import chess

    from src.engine.zobrist import compute_hash, update_key_for_move

    class ChessOracleBoard:
        """Thin wrapper around ``python-chess.Board`` exposing the team's Board contract."""

        def __init__(self, cb: chess.Board | None = None) -> None:
            self._cb: chess.Board = cb if cb is not None else chess.Board()
            self.squares: list[int] = [EMPTY] * 64
            self.turn: int = WHITE
            self.castling_rights: int = 0
            self.ep_square: int = -1
            self.halfmove_clock: int = 0
            self.fullmove_number: int = 1
            self.undo_stack: list[UndoInfo] = []
            self._sync_from_cb()
            self.zobrist_key: int = compute_hash(self)
            self.history_keys: list[int] = [self.zobrist_key]

        def _sync_from_cb(self) -> None:
            cb = self._cb
            sq = self.squares
            for i in range(64):
                p = cb.piece_at(i)
                sq[i] = EMPTY if p is None else _CHESS_TO_CODE[(p.piece_type, p.color)]
            self.turn = WHITE if cb.turn else BLACK
            rights = 0
            if cb.has_kingside_castling_rights(chess.WHITE):
                rights |= CASTLE_WK
            if cb.has_queenside_castling_rights(chess.WHITE):
                rights |= CASTLE_WQ
            if cb.has_kingside_castling_rights(chess.BLACK):
                rights |= CASTLE_BK
            if cb.has_queenside_castling_rights(chess.BLACK):
                rights |= CASTLE_BQ
            self.castling_rights = rights
            self.ep_square = -1 if cb.ep_square is None else cb.ep_square
            self.halfmove_clock = cb.halfmove_clock
            self.fullmove_number = cb.fullmove_number

        @classmethod
        def from_fen(cls, fen: str = STARTPOS_FEN) -> ChessOracleBoard:
            return cls(chess.Board(fen))

        def to_fen(self) -> str:
            return self._cb.fen()

        def make_move(self, move: Move) -> None:
            sq = self.squares
            from_sq = move.from_sq
            to_sq = move.to_sq
            moving = sq[from_sq]
            old_rights = self.castling_rights
            old_ep = self.ep_square
            old_half = self.halfmove_clock
            old_key = self.zobrist_key

            is_ep = move.is_ep or (
                (moving == WP or moving == BP)
                and to_sq == old_ep
                and old_ep != -1
                and (from_sq % 8) != (to_sq % 8)
            )
            is_castling = move.is_castling or (
                (moving == WK or moving == BK) and abs(to_sq - from_sq) == 2
            )

            captured = (BP if moving == WP else WP) if is_ep else sq[to_sq]
            self.undo_stack.append(UndoInfo(captured, old_rights, old_ep, old_half, old_key))

            # Update squares in-place (mirrors native Board.make_move)
            sq[from_sq] = EMPTY
            if is_ep:
                cap_sq = to_sq - 8 if moving == WP else to_sq + 8
                sq[cap_sq] = EMPTY
            sq[to_sq] = move.promotion if move.promotion != EMPTY else moving

            if is_castling:
                if to_sq == 6:  # White O-O
                    sq[7] = EMPTY
                    sq[5] = WR
                elif to_sq == 2:  # White O-O-O
                    sq[0] = EMPTY
                    sq[3] = WR
                elif to_sq == 62:  # Black O-O
                    sq[63] = EMPTY
                    sq[61] = BR
                elif to_sq == 58:  # Black O-O-O
                    sq[56] = EMPTY
                    sq[59] = BR

            # Update castling rights
            new_rights = old_rights
            if moving == WK:
                new_rights &= ~(CASTLE_WK | CASTLE_WQ)
            elif moving == BK:
                new_rights &= ~(CASTLE_BK | CASTLE_BQ)
            if from_sq in _CORNER_RIGHTS_CLEAR:
                new_rights &= ~_CORNER_RIGHTS_CLEAR[from_sq]
            if to_sq in _CORNER_RIGHTS_CLEAR:
                new_rights &= ~_CORNER_RIGHTS_CLEAR[to_sq]
            self.castling_rights = new_rights

            # Update ep_square
            new_ep = -1
            if moving == WP and to_sq - from_sq == 16:
                new_ep = from_sq + 8
            elif moving == BP and from_sq - to_sq == 16:
                new_ep = from_sq - 8
            self.ep_square = new_ep

            # Update clocks & turn
            if moving == WP or moving == BP or captured != EMPTY:
                self.halfmove_clock = 0
            else:
                self.halfmove_clock = old_half + 1
            if self.turn == BLACK:
                self.fullmove_number += 1
            self.turn ^= 1

            # Sync underlying oracle board
            cmove = chess.Move(
                from_sq,
                to_sq,
                promotion=_PROMO_CODE_TO_CHESS.get(move.promotion),
            )
            self._cb.push(cmove)

            # Incremental O(1) Zobrist XOR update
            norm_move = Move(from_sq, to_sq, move.promotion, is_ep=is_ep, is_castling=is_castling)
            self.zobrist_key = update_key_for_move(
                old_key,
                moving,
                norm_move,
                captured,
                old_rights,
                new_rights,
                old_ep,
                new_ep,
            )
            self.history_keys.append(self.zobrist_key)

        def unmake_move(self, move: Move) -> None:
            info = self.undo_stack.pop()
            self.history_keys.pop()
            self._cb.pop()

            self.turn ^= 1
            if self.turn == BLACK:
                self.fullmove_number -= 1
            self.castling_rights = info.castling_rights
            self.ep_square = info.ep_square
            self.halfmove_clock = info.halfmove_clock
            self.zobrist_key = info.zobrist_key

            sq = self.squares
            from_sq = move.from_sq
            to_sq = move.to_sq
            moved_now = sq[to_sq]
            orig_piece = (WP if self.turn == WHITE else BP) if move.promotion != EMPTY else moved_now

            is_ep = move.is_ep or (
                (orig_piece == WP or orig_piece == BP)
                and to_sq == info.ep_square
                and info.ep_square != -1
                and (from_sq % 8) != (to_sq % 8)
            )
            is_castling = move.is_castling or (
                (orig_piece == WK or orig_piece == BK) and abs(to_sq - from_sq) == 2
            )

            sq[from_sq] = orig_piece
            if is_ep:
                sq[to_sq] = EMPTY
                cap_sq = to_sq - 8 if orig_piece == WP else to_sq + 8
                sq[cap_sq] = info.captured_piece
            else:
                sq[to_sq] = info.captured_piece

            if is_castling:
                if to_sq == 6:
                    sq[5] = EMPTY
                    sq[7] = WR
                elif to_sq == 2:
                    sq[3] = EMPTY
                    sq[0] = WR
                elif to_sq == 62:
                    sq[61] = EMPTY
                    sq[63] = BR
                elif to_sq == 58:
                    sq[59] = EMPTY
                    sq[56] = BR

        def is_threefold_repetition(self) -> bool:
            key = self.zobrist_key
            # Only positions since the last irreversible move can repeat
            hist = self.history_keys
            limit = max(0, len(hist) - 1 - self.halfmove_clock)
            count = 0
            for i in range(len(hist) - 1, limit - 1, -2):
                if hist[i] == key:
                    count += 1
                    if count >= 3:
                        return True
            return False

        def is_fifty_move_draw(self) -> bool:
            return self.halfmove_clock >= 100

        def is_insufficient_material(self) -> bool:
            return self._cb.is_insufficient_material()

    def generate_legal_moves_oracle(board: ChessOracleBoard) -> list[Move]:
        cb = board._cb
        promo_map = _CHESS_PROMO_TO_CODE_W if board.turn == WHITE else _CHESS_PROMO_TO_CODE_B
        moves: list[Move] = []
        for cm in cb.legal_moves:
            promo = promo_map[cm.promotion] if cm.promotion else EMPTY
            is_ep = cb.is_en_passant(cm)
            is_castle = cb.is_castling(cm)
            moves.append(Move(cm.from_square, cm.to_square, promo, is_ep=is_ep, is_castling=is_castle))
        return moves

    def is_in_check_oracle(board: ChessOracleBoard, color: int) -> bool:
        cb = board._cb
        target = chess.WHITE if color == WHITE else chess.BLACK
        king_sq = cb.king(target)
        if king_sq is None:
            return False
        return cb.is_attacked_by(not target, king_sq)

    return ChessOracleBoard, generate_legal_moves_oracle, is_in_check_oracle


def load_board_backend() -> tuple[type, Callable, Callable]:
    """Return ``(Board, generate_legal_moves, is_in_check)``.

    Uses native ``src.engine.board`` & ``src.engine.movegen`` when available,
    otherwise falls back to ``ChessOracleBoard``.
    """
    try:
        from src.engine.board import Board as NativeBoard
        from src.engine.movegen import (
            generate_legal_moves as native_gen,
            is_in_check as native_check,
        )

        return NativeBoard, native_gen, native_check
    except ImportError:
        return _build_oracle_backend()

