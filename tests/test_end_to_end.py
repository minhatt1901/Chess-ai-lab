from pathlib import Path

from fastapi.testclient import TestClient

from scripts.bench_match import run_match
from src.web.app import app

client = TestClient(app)


def test_bench_match_runs_swapped_colors_and_counts_results():
    openings = [
        line.strip()
        for line in Path("data/openings.fen").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ][:2]
    summary = run_match(
        openings,
        w_white_path=None,
        w_black_path=None,
        d_max=1,
        timeout_s=0.3,
        max_moves=12,
    )
    assert summary["total_games"] == 4
    assert summary["wins"] + summary["draws"] + summary["losses"] == 4
    assert len(summary["pgn_list"]) == 4


def test_web_api_full_game_step_and_pgn_export():
    r = client.post(
        "/api/game/new",
        json={
            "white_weights": "weights_init.npy",
            "black_weights": "weights_trained.npy",
            "d_max": 1,
            "timeout_s": 0.3,
        },
    )
    assert r.status_code == 200

    for _ in range(4):
        step = client.post("/api/game/step")
        assert step.status_code == 200

    state = step.json()
    assert len(state["moves"]) == 4
    assert state["telemetry_white"] is not None
    assert state["telemetry_black"] is not None

    pgn = client.get("/api/game/pgn")
    assert pgn.status_code == 200
    assert '[Event "Chess AI Lab - AI vs. AI"]' in pgn.text
    for uci in state["moves"]:
        assert uci in pgn.text
