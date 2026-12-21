"""12-dimensional tactical feature extractor phi(s) in R^12 (docs.md Table 3.1).

All features are computed from White's perspective (White minus Black):
  phi[0]  : Pawn material diff
  phi[1]  : Knight material diff
  phi[2]  : Bishop material diff
  phi[3]  : Rook material diff
  phi[4]  : Queen material diff
  phi[5]  : Bishop pair (+1 White has >=2, -1 Black has >=2, net diff)
  phi[6]  : Center control (occupying or attacking d4, e4, d5, e5)
  phi[7]  : Minor piece development (Knights/Bishops off starting squares, non-endgame)
  phi[8]  : Passed pawns diff
  phi[9]  : Doubled pawns diff (extra stacked pawns on same file)
  phi[10] : King safety exposure diff (missing pawn shield + center king, non-endgame)
  phi[11] : Mobility diff (fast pseudo-legal move/attack approximation)

Note on phi[11]: To keep pure-Python search and Self-Play fast, mobility is computed
via pseudo-legal move/attack counts for both sides in a single pass over the 64 squares
rather than flipping turns and invoking full legal move generation twice per leaf node.
"""

from __future__ import annotations

import numpy as np

from src.engine.types import (
    BB,
    BK,
    BN,
    BP,
    BQ,
    BR,
    EMPTY,
    WB,
    WK,
    WN,
    WP,
    WQ,
    WR,
)

NUM_FEATURES: int = 12

FEATURE_NAMES: tuple[str, ...] = (
    "Pawn Diff (φ0)",
    "Knight Diff (φ1)",
    "Bishop Diff (φ2)",
    "Rook Diff (φ3)",
    "Queen Diff (φ4)",
    "Bishop Pair (φ5)",
    "Center Control (φ6)",
    "Minor Dev (φ7)",
    "Passed Pawn (φ8)",
    "Doubled Pawn (φ9)",
    "King Exposure (φ10)",
    "Mobility (φ11)",
)

FEATURE_SHORT_NAMES: tuple[str, ...] = (
    "Pawn",
    "Knight",
    "Bishop",
    "Rook",
    "Queen",
    "BishopPair",
    "Center",
    "MinorDev",
    "PassedPawn",
    "DoubledPawn",
    "KingSafety",
    "Mobility",
)

# Precomputed attack masks/tables for fast feature extraction.
_CENTER_SQUARES: frozenset[int] = frozenset((27, 28, 35, 36))  # d4, e4, d5, e5
_CENTER_FILES: frozenset[int] = frozenset((2, 3, 4, 5))  # c, d, e, f

_WHITE_MINOR_HOME: frozenset[int] = frozenset((1, 2, 5, 6))  # b1, c1, f1, g1
_BLACK_MINOR_HOME: frozenset[int] = frozenset((57, 58, 61, 62))  # b8, c8, f8, g8


def _build_knight_moves() -> tuple[tuple[int, ...], ...]:
    offsets = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
    table: list[tuple[int, ...]] = []
    for sq in range(64):
        r, f = divmod(sq, 8)
        targets = []
        for dr, df in offsets:
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                targets.append(nr * 8 + nf)
        table.append(tuple(targets))
    return tuple(table)


def _build_king_moves() -> tuple[tuple[int, ...], ...]:
    table: list[tuple[int, ...]] = []
    for sq in range(64):
        r, f = divmod(sq, 8)
        targets = []
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr == 0 and df == 0:
                    continue
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    targets.append(nr * 8 + nf)
        table.append(tuple(targets))
    return tuple(table)


def _build_rays(dirs: tuple[tuple[int, int], ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    table: list[tuple[tuple[int, ...], ...]] = []
    for sq in range(64):
        r, f = divmod(sq, 8)
        rays = []
        for dr, df in dirs:
            ray = []
            nr, nf = r + dr, f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                ray.append(nr * 8 + nf)
                nr += dr
                nf += df
            if ray:
                rays.append(tuple(ray))
        table.append(tuple(rays))
    return tuple(table)


_KNIGHT_TARGETS = _build_knight_moves()
_KING_TARGETS = _build_king_moves()
_BISHOP_RAYS = _build_rays(((1, 1), (1, -1), (-1, 1), (-1, -1)))
_ROOK_RAYS = _build_rays(((1, 0), (-1, 0), (0, 1), (0, -1)))
_QUEEN_RAYS = tuple(_BISHOP_RAYS[sq] + _ROOK_RAYS[sq] for sq in range(64))

_WHITE_PIECES_MAX: int = WK  # 1..6 White, 7..12 Black


def extract_features(board) -> np.ndarray:
    """Extract the 12-dimensional feature vector ``phi(s)`` from White's perspective."""
    sq = board.squares

    wp = wn = wb = wr = wq = 0
    bp = bn = bb = br = bq = 0
    w_dev = b_dev = 0
    w_center = b_center = 0
    w_mob = b_mob = 0
    wk_sq = -1
    bk_sq = -1

    w_pawn_files = [0] * 8
    b_pawn_files = [0] * 8
    w_pawns: list[int] = []
    b_pawns: list[int] = []
    # Track max rank of White pawns & min rank of Black pawns per file for O(1) passed pawn check
    w_min_rank = [8] * 8
    b_max_rank = [-1] * 8

    center_sqs = _CENTER_SQUARES
    knight_tbl = _KNIGHT_TARGETS
    king_tbl = _KING_TARGETS
    bishop_rays = _BISHOP_RAYS
    rook_rays = _ROOK_RAYS
    queen_rays = _QUEEN_RAYS

    for i in range(64):
        p = sq[i]
        if p == EMPTY:
            continue

        if i in center_sqs:
            if p <= _WHITE_PIECES_MAX:
                w_center += 1
            else:
                b_center += 1

        if p == WP:
            wp += 1
            r, f = i >> 3, i & 7
            w_pawn_files[f] += 1
            w_pawns.append(i)
            if r < w_min_rank[f]:
                w_min_rank[f] = r
            # Forward push mobility
            fwd = i + 8
            if fwd < 64 and sq[fwd] == EMPTY:
                w_mob += 1
                if r == 1 and sq[i + 16] == EMPTY:
                    w_mob += 1
            # Diagonal attacks (center control & capture mobility)
            if r < 7:
                if f > 0:
                    t = fwd - 1
                    if t in center_sqs:
                        w_center += 1
                    tp = sq[t]
                    if tp > _WHITE_PIECES_MAX:
                        w_mob += 1
                if f < 7:
                    t = fwd + 1
                    if t in center_sqs:
                        w_center += 1
                    tp = sq[t]
                    if tp > _WHITE_PIECES_MAX:
                        w_mob += 1

        elif p == BP:
            bp += 1
            r, f = i >> 3, i & 7
            b_pawn_files[f] += 1
            b_pawns.append(i)
            if r > b_max_rank[f]:
                b_max_rank[f] = r
            fwd = i - 8
            if fwd >= 0 and sq[fwd] == EMPTY:
                b_mob += 1
                if r == 6 and sq[i - 16] == EMPTY:
                    b_mob += 1
            if r > 0:
                if f > 0:
                    t = fwd - 1
                    if t in center_sqs:
                        b_center += 1
                    tp = sq[t]
                    if 0 < tp <= _WHITE_PIECES_MAX:
                        b_mob += 1
                if f < 7:
                    t = fwd + 1
                    if t in center_sqs:
                        b_center += 1
                    tp = sq[t]
                    if 0 < tp <= _WHITE_PIECES_MAX:
                        b_mob += 1

        elif p == WN:
            wn += 1
            if i not in _WHITE_MINOR_HOME:
                w_dev += 1
            for t in knight_tbl[i]:
                tp = sq[t]
                if tp == EMPTY or tp > _WHITE_PIECES_MAX:
                    w_mob += 1
                    if t in center_sqs:
                        w_center += 1

        elif p == BN:
            bn += 1
            if i not in _BLACK_MINOR_HOME:
                b_dev += 1
            for t in knight_tbl[i]:
                tp = sq[t]
                if tp == EMPTY or tp <= _WHITE_PIECES_MAX:
                    b_mob += 1
                    if t in center_sqs:
                        b_center += 1

        elif p == WB:
            wb += 1
            if i not in _WHITE_MINOR_HOME:
                w_dev += 1
            for ray in bishop_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        w_mob += 1
                        if t in center_sqs:
                            w_center += 1
                    else:
                        if tp > _WHITE_PIECES_MAX:
                            w_mob += 1
                            if t in center_sqs:
                                w_center += 1
                        break

        elif p == BB:
            bb += 1
            if i not in _BLACK_MINOR_HOME:
                b_dev += 1
            for ray in bishop_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        b_mob += 1
                        if t in center_sqs:
                            b_center += 1
                    else:
                        if tp <= _WHITE_PIECES_MAX:
                            b_mob += 1
                            if t in center_sqs:
                                b_center += 1
                        break

        elif p == WR:
            wr += 1
            for ray in rook_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        w_mob += 1
                        if t in center_sqs:
                            w_center += 1
                    else:
                        if tp > _WHITE_PIECES_MAX:
                            w_mob += 1
                            if t in center_sqs:
                                w_center += 1
                        break

        elif p == BR:
            br += 1
            for ray in rook_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        b_mob += 1
                        if t in center_sqs:
                            b_center += 1
                    else:
                        if tp <= _WHITE_PIECES_MAX:
                            b_mob += 1
                            if t in center_sqs:
                                b_center += 1
                        break

        elif p == WQ:
            wq += 1
            for ray in queen_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        w_mob += 1
                        if t in center_sqs:
                            w_center += 1
                    else:
                        if tp > _WHITE_PIECES_MAX:
                            w_mob += 1
                            if t in center_sqs:
                                w_center += 1
                        break

        elif p == BQ:
            bq += 1
            for ray in queen_rays[i]:
                for t in ray:
                    tp = sq[t]
                    if tp == EMPTY:
                        b_mob += 1
                        if t in center_sqs:
                            b_center += 1
                    else:
                        if tp <= _WHITE_PIECES_MAX:
                            b_mob += 1
                            if t in center_sqs:
                                b_center += 1
                        break

        elif p == WK:
            wk_sq = i
            for t in king_tbl[i]:
                tp = sq[t]
                if tp == EMPTY or tp > _WHITE_PIECES_MAX:
                    w_mob += 1
                    if t in center_sqs:
                        w_center += 1

        elif p == BK:
            bk_sq = i
            for t in king_tbl[i]:
                tp = sq[t]
                if tp == EMPTY or tp <= _WHITE_PIECES_MAX:
                    b_mob += 1
                    if t in center_sqs:
                        b_center += 1

    # Bishop pair
    bishop_pair = (1.0 if wb >= 2 else 0.0) - (1.0 if bb >= 2 else 0.0)

    # Passed pawns
    w_passed = 0
    for i in w_pawns:
        r, f = i >> 3, i & 7
        f_lo = f - 1 if f > 0 else 0
        f_hi = f + 1 if f < 7 else 7
        blocked = False
        for cf in range(f_lo, f_hi + 1):
            if b_max_rank[cf] > r:
                blocked = True
                break
        if not blocked:
            w_passed += 1

    b_passed = 0
    for i in b_pawns:
        r, f = i >> 3, i & 7
        f_lo = f - 1 if f > 0 else 0
        f_hi = f + 1 if f < 7 else 7
        blocked = False
        for cf in range(f_lo, f_hi + 1):
            if w_min_rank[cf] < r:
                blocked = True
                break
        if not blocked:
            b_passed += 1

    # Doubled pawns (count extra pawns sharing the same file)
    w_doubled = sum(c - 1 for c in w_pawn_files if c >= 2)
    b_doubled = sum(c - 1 for c in b_pawn_files if c >= 2)

    # Phase check: endgame when no queens and total non-pawn minor/major pieces <= 4
    total_non_pawn = wn + wb + wr + wq + bn + bb + br + bq
    is_endgame = (wq == 0 and bq == 0 and total_non_pawn <= 4)

    # Minor piece development active before endgame
    minor_dev = 0.0 if is_endgame else float(w_dev - b_dev)

    # King safety exposure (White - Black): higher means more exposed (w10 = -0.40)
    w_exposure = 0.0
    b_exposure = 0.0
    if not is_endgame:
        if wk_sq >= 0:
            wr_k, wf_k = wk_sq >> 3, wk_sq & 7
            shield_r = wr_k + 1
            if shield_r < 8:
                for df in (-1, 0, 1):
                    sf = wf_k + df
                    if 0 <= sf < 8:
                        if sq[shield_r * 8 + sf] != WP:
                            w_exposure += 1.0
            if wf_k in _CENTER_FILES:
                w_exposure += 1.5
        if bk_sq >= 0:
            br_k, bf_k = bk_sq >> 3, bk_sq & 7
            shield_r = br_k - 1
            if shield_r >= 0:
                for df in (-1, 0, 1):
                    sf = bf_k + df
                    if 0 <= sf < 8:
                        if sq[shield_r * 8 + sf] != BP:
                            b_exposure += 1.0
            if bf_k in _CENTER_FILES:
                b_exposure += 1.5

    return np.array(
        [
            float(wp - bp),
            float(wn - bn),
            float(wb - bb),
            float(wr - br),
            float(wq - bq),
            bishop_pair,
            float(w_center - b_center),
            minor_dev,
            float(w_passed - b_passed),
            float(w_doubled - b_doubled),
            w_exposure - b_exposure,
            float(w_mob - b_mob),
        ],
        dtype=np.float64,
    )

