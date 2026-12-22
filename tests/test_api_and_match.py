from fastapi.testclient import TestClient

from scripts.bench_match import run_match
from src.web.agent_runner import DualAgentRunner
from src.web.app import app

client = TestClient(app)


def test_root_and_weights_endpoints():
    r = client.get("/")
    assert r.status_code == 200
    assert "Chess AI Lab" in r.text

    w = client.get("/api/weights")
    assert w.status_code == 200
    assert isinstance(w.json()["weights"], list)
    assert len(w.json()["weights"]) >= 1


def test_new_game_step_pgn_and_invalid_fen():
    r = client.post("/api/game/new", json={"d_max": 2, "timeout_s": 0.5})
    assert r.status_code == 200
    init_body = r.json()
    assert init_body["turn"] == 0
    assert init_body["is_game_over"] is False

    s = client.post("/api/game/step")
    assert s.status_code == 200
    body = s.json()
    assert body["telemetry_white"] is not None
    assert body["last_move"] is not None
    assert body["turn"] == 1
    assert len(body["moves"]) == 1

    pgn_resp = client.get("/api/game/pgn")
    assert pgn_resp.status_code == 200
    assert body["moves"][0] in pgn_resp.text

    bad = client.post("/api/game/fen", json={"fen": "bad_fen"})
    assert bad.status_code == 400


def test_step_refuses_when_game_is_over():
    checkmate_fen = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
    r = client.post("/api/game/fen", json={"fen": checkmate_fen})
    assert r.status_code == 200
    assert r.json()["is_game_over"] is True

    s = client.post("/api/game/step")
    assert s.status_code == 400


def test_dual_agent_runner_uses_independent_tts():
    runner = DualAgentRunner(d_max=2, timeout_s=0.5)
    assert runner.tt_white is not runner.tt_black


def test_bench_match_runs_swapped_colors():
    openings = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    ]
    summary = run_match(openings, w_white_path=None, w_black_path=None, d_max=1, timeout_s=0.3, max_moves=6)
    assert summary["total_games"] == 2
    assert summary["wins"] + summary["draws"] + summary["losses"] == 2
    assert len(summary["pgn_list"]) == 2


def test_train_status_endpoint():
    r = client.get("/api/train/status")
    assert r.status_code == 200
    body = r.json()
    assert "running" in body
    assert "current_game" in body
    assert "total_games" in body
    assert "heatmap_available" in body
