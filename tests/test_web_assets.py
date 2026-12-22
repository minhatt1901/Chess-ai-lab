from pathlib import Path


def test_ui_contains_required_ai_vs_ai_controls():
    html_path = Path("src/web/static/index.html")
    css_path = Path("src/web/static/styles.css")
    js_path = Path("src/web/static/app.js")

    assert html_path.exists()
    assert css_path.exists()
    assert js_path.exists()

    html = html_path.read_text(encoding="utf-8")
    for elem_id in [
        "btn-mode-train",
        "btn-mode-match",
        "train-panel",
        "match-panel",
        "btn-train-start",
        "btn-train-stop",
        "chessboard",
        "btn-start",
        "btn-pause",
        "btn-step",
        "btn-reset",
        "btn-flip",
        "btn-swap-colors",
        "speed-slider",
        "fen-input",
        "btn-load-fen",
        "btn-export-pgn",
        "telemetry-white",
        "telemetry-black",
    ]:
        assert f'id="{elem_id}"' in html

    assert "Human vs" not in html
    assert "styles.css" in html
    assert "app.js" in html


def test_app_js_wires_expected_api_endpoints():
    js = Path("src/web/static/app.js").read_text(encoding="utf-8")
    for endpoint in [
        "/api/weights",
        "/api/game/new",
        "/api/game/step",
        "/api/game/fen",
        "/api/game/pgn",
        "/api/train/start",
        "/api/train/stop",
        "/api/train/status",
    ]:
        assert endpoint in js
