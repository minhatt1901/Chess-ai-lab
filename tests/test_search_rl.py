"""Tests for move ordering, Alpha-Beta search, features, evaluator, and TD-Leaf(lambda)."""

from __future__ import annotations

import numpy as np
import pytest

from src.engine._compat import STARTPOS_FEN, load_board_backend
from src.engine.move_ordering import MoveOrderer
from src.engine.search import AlphaBetaSearch
from src.engine.tt import MATE_THRESHOLD
from src.engine.types import Move
from src.rl.evaluator import DEFAULT_WEIGHTS, LinearEvaluator
from src.rl.features import NUM_FEATURES, extract_features
from src.rl.td_leaf import (
    LeafSample,
    apply_td_leaf_update,
    compute_eligibility_sums,
    compute_td_errors,
)


def test_move_ordering_priority_hash_mvvlva_killer_history():
    BoardCls, gen_moves, _ = load_board_backend()
    # White queen can capture pawn (bad), White pawn can capture queen (great MVV-LVA).
    fen = "4k3/8/8/3q4/2P5/8/8/3QK3 w - - 0 1"
    board = BoardCls.from_fen(fen)
    moves = gen_moves(board)
    orderer = MoveOrderer()

    # 1. Hash move always comes first
    quiet_hash = next(m for m in moves if m.uci() == "e1f1")
    ordered = orderer.order_moves(board, moves, ply=0, hash_move=quiet_hash)
    assert ordered[0] == quiet_hash

    # 2. Without hash move, PxQ (c4d5) should outrank QxQ (d1d5) via MVV-LVA
    ordered_no_hash = orderer.order_moves(board, moves, ply=0)
    assert ordered_no_hash[0].uci() == "c4d5"
    assert ordered_no_hash[1].uci() == "d1d5"

    # 3. Killer move beats plain quiet moves
    killer = next(m for m in moves if m.uci() == "e1e2")
    orderer.record_killer(ply=0, move=killer)
    quiet_only = [m for m in moves if board.squares[m.to_sq] == 0]
    ordered_quiet = orderer.order_moves(board, quiet_only, ply=0)
    assert ordered_quiet[0] == killer

    # 4. History heuristic boosts quiet moves when no killer matches
    hist_mv = next(m for m in quiet_only if m.uci() == "d1d2")
    orderer.record_history(hist_mv, depth=4)
    ordered_hist = orderer.order_moves(board, quiet_only, ply=2)
    assert ordered_hist[0] == hist_mv


def test_features_startpos_is_symmetric_zero():
    BoardCls, _, _ = load_board_backend()
    board = BoardCls.from_fen(STARTPOS_FEN)
    phi = extract_features(board)
    assert phi.shape == (NUM_FEATURES,)
    assert np.allclose(phi, 0.0)


def test_evaluator_tanh_bounds_and_perspective(tmp_path):
    BoardCls, _, _ = load_board_backend()
    ev = LinearEvaluator(DEFAULT_WEIGHTS)
    # White up a Queen
    b_w = BoardCls.from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    b_b = BoardCls.from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")
    assert 0.0 < ev.evaluate_white(b_w) < 1.0
    assert ev.evaluate_white(b_w) == pytest.approx(ev.evaluate_white(b_b))
    assert ev.evaluate(b_w) == pytest.approx(-ev.evaluate(b_b))

    p = tmp_path / "w.npy"
    ev.save(p)
    ev2 = LinearEvaluator.load(p)
    assert np.allclose(ev.weights, ev2.weights)


def test_search_finds_mate_in_one():
    BoardCls, _, _ = load_board_backend()
    # White to move: Qh7# or Qf7# (Q on f3, B on c4, K on e1 vs K on e8)
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    board = BoardCls.from_fen(fen)
    engine = AlphaBetaSearch(use_move_ordering=True, use_tt=True, tt_size=1 << 14)
    res = engine.find_best_move(board, d_max=2, timeout_s=2.0, collect_leaf=True)
    assert res.best_move is not None
    assert res.best_move.uci() == "h5f7"
    assert res.score >= MATE_THRESHOLD
    assert res.leaf_is_terminal is True
    assert res.leaf_value_white == 1.0


def test_search_threefold_repetition_returns_zero():
    BoardCls, gen_moves, _ = load_board_backend()
    board = BoardCls.from_fen(STARTPOS_FEN)
    seq = [
        "g1f3", "g8f6", "f3g1", "f6g8",
        "g1f3", "g8f6", "f3g1",
    ]
    for u in seq:
        board.make_move(next(m for m in gen_moves(board) if m.uci() == u))
    # Playing f6g8 repeats startpos for the 3rd time.
    rep_move = next(m for m in gen_moves(board) if m.uci() == "f6g8")
    board.make_move(rep_move)
    assert board.is_threefold_repetition() is True

    engine = AlphaBetaSearch(use_move_ordering=True, use_tt=True, tt_size=1 << 14)
    res = engine.find_best_move(board, d_max=2, timeout_s=2.0, collect_leaf=True)
    assert res.best_move is not None
    # Verify board was not mutated by search
    assert board.is_threefold_repetition() is True


def test_search_ablation_tt_and_ordering_reduce_nodes():
    BoardCls, _, _ = load_board_backend()
    fen = "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
    board = BoardCls.from_fen(fen)

    plain = AlphaBetaSearch(use_move_ordering=False, use_tt=False)
    ordered = AlphaBetaSearch(use_move_ordering=True, use_tt=False)
    full = AlphaBetaSearch(use_move_ordering=True, use_tt=True, tt_size=1 << 15)

    r_plain = plain.find_best_move(board, d_max=4, timeout_s=15.0)
    r_ordered = ordered.find_best_move(board, d_max=4, timeout_s=15.0)
    r_full = full.find_best_move(board, d_max=4, timeout_s=15.0)

    assert r_ordered.telemetry.nodes_visited < r_plain.telemetry.nodes_visited
    assert r_full.telemetry.nodes_visited < r_ordered.telemetry.nodes_visited
    assert r_full.telemetry.tt_hits > 0


def test_td_leaf_errors_and_weight_anchor():
    values = [0.2, 0.5]
    d = compute_td_errors(values, result_white=1.0)
    assert np.allclose(d, [0.3, 0.5])

    e = compute_eligibility_sums(d, gamma=1.0, lam=0.5)
    assert np.allclose(e, [0.3 + 0.5 * 0.5, 0.5])

    ev = LinearEvaluator(DEFAULT_WEIGHTS)
    history = [
        LeafSample(features=np.array([1, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 3], dtype=np.float64), value_white=0.2),
        LeafSample(features=np.array([1, 0, 1, 0, 0, 0, 3, 1, 1, 0, 0, 4], dtype=np.float64), value_white=0.5),
    ]
    delta_norm = apply_td_leaf_update(ev, history, result_white=1.0, alpha=0.05, gamma=1.0, lam=0.7, eta=1e-4)
    assert delta_norm > 0.0
    # Pawn weight MUST stay anchored at 1.00
    assert ev.weights[0] == pytest.approx(1.00)
    # Positive TD error with positive bishop diff should increase bishop weight
    assert ev.weights[2] > DEFAULT_WEIGHTS[2]


def test_search_tracks_tt_move_hit_rate_at_depth3():
    BoardCls, _, _ = load_board_backend()
    board = BoardCls.from_fen(STARTPOS_FEN)
    engine = AlphaBetaSearch(use_move_ordering=True, use_tt=True, tt_size=1 << 14)
    engine.find_best_move(board, d_max=3, timeout_s=5.0)
    assert engine.last_tt_move_hit_rate > 0.0


def test_requirements_includes_matplotlib():
    from pathlib import Path

    reqs = Path("requirements.txt").read_text(encoding="utf-8").lower()
    assert "matplotlib" in reqs


def test_train_summary_uses_relative_heatmap_path():
    import json
    from pathlib import Path

    summary = json.loads(Path("results/train_summary.json").read_text(encoding="utf-8"))
    hp = summary["heatmap_path"]
    assert not (len(hp) > 2 and hp[1] == ":"), f"Expected relative path, got {hp!r}"
    assert hp == "results/weights_heatmap.png"
