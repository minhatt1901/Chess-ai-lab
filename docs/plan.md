# Chess AI Lab (Vai trò Đặng Trần Minh Nhật) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng hoàn chỉnh phần việc của **Đặng Trần Minh Nhật** trên nhánh `feat/core-web-eval`: bộ luật cờ vua chuẩn FIDE (`board.py`, `movegen.py`, `Undo Stack O(1)`), 3 bộ dữ liệu đầu vào (`data/`), giao diện Web **AI vs. AI** kèm Telemetry 2 bên (`src/web/`), script đấu đối chứng (`scripts/bench_match.py`) và bộ kiểm thử Perft (`tests/test_perft.py`).

**Architecture:** Thiết kế tách mô-đun rõ ràng giữa tầng Engine cốt lõi (`Board` mảng 64 ô + `UndoInfo` $O(1)$ + `movegen`), tầng Dữ liệu/API (`FastAPI` điều phối ván AI vs. AI với `TT_White` và `TT_Black` độc lập, nạp/xuất FEN & PGN) và tầng Giao diện Web tĩnh (bàn cờ 8×8, nút điều khiển mô phỏng, bảng Telemetry song song). Khi module tìm kiếm của Tùng (`search.py`, `tt.py`, `evaluator.py`) chưa hoàn tất, tầng API sử dụng adapter/fallback engine hợp lệ chuẩn giao diện để giao diện và `bench_match.py` chạy thông suốt ngay từ đầu.

**Tech Stack:** Python 3.11+, FastAPI + Uvicorn (Web API), HTML5/CSS3/Vanilla JS (Web UI), NumPy (đọc/ghi trọng số `.npy`), Pytest + `python-chess` (chỉ dùng làm oracle đối chiếu trong `tests/`).

**Spec:** [README.md](../README.md) & [docs.md](../docs.md)

## Global Constraints

- **Chế độ duy nhất:** Chỉ vận hành chế độ **AI vs. AI** (không có Human vs. AI, không có kéo thả quân cờ hay Undo 2 nước cho người chơi).
- **Biểu diễn bàn cờ:** Mảng tuyến tính 64 phần tử (`0..63` tương ứng `a1..h8`) kết hợp `make_move` / `unmake_move` tại chỗ độ phức tạp $O(1)$ qua `UndoInfo` stack (không deep-copy bàn cờ trong cây tìm kiếm).
- **Chuẩn luật FIDE:** Xử lý đầy đủ nhập thành, bắt tốt qua đường (*en passant*), phong cấp (4 quân Hậu/Xe/Tượng/Mã), hòa lặp 3 lần (*threefold repetition*), luật 50 nước và không đủ quân chiếu hết.
- **Công bằng thực nghiệm:** Khi 2 AI khác trọng số ($\omega_0$ vs. $\omega^*$) đấu với nhau, bắt buộc dùng 2 bảng chuyển vị Zobrist độc lập (`TT_White`, `TT_Black`, $2^{20}$ mục/bảng), cùng $d_{\max} = 4\text{--}5$, cùng $t_{\max} = 2.5\text{s/nước}$, và đấu đổi màu Trắng/Đen trên `data/openings.fen`.
- **Điểm dừng tìm kiếm:** Giữ đúng đề cương — dừng cứng tại `d = 0` (chưa cài `Quiescence Search`).
- **Tài khoản & Git:** Làm việc trên nhánh `feat/core-web-eval`, không commit `.venv/`, `__pycache__/`, `~$*.docx`.

## Review Focus

1. **Phong cấp & hạ cấp khi `unmake_move`:** Khi Tốt phong cấp (đặc biệt là phong cấp kèm ăn quân ở hàng 1/8), `unmake_move` phải hạ cấp quân phong trở lại thành Tốt và khôi phục đúng quân bị bắt, quyền nhập thành, `en_passant` và `halfmove_clock`.
2. **Quyền nhập thành bị mất khi Xe bị ăn:** Không chỉ khi Vua hoặc Xe di chuyển, mà khi Xe đối phương bị ăn ngay tại ô xuất phát (`a1, h1, a8, h8`), quyền nhập thành phía đó phải bị xóa tương ứng.
3. **Bắt tốt qua đường (*en passant*) làm lộ chiếu ngang:** Nước đi *en passant* xóa 2 quân trên cùng hàng ngang (Tốt mình và Tốt địch), có thể làm Vua mình bị Xe/Hậu đối phương chiếu ngang — bộ lọc nước đi hợp lệ phải loại bỏ nước này.
4. **Chuỗi FEN không hợp lệ hoặc thế cờ đã kết thúc:** API nạp FEN (`/api/game/fen`) phải trả về HTTP `400` rõ ràng khi FEN sai cú pháp thay vì làm sập server, và nút `Step`/`Start` phải từ chối chạy tiếp khi ván đã kết thúc theo luật FIDE.
5. **Đấu đối chứng bị lặp đúng 1 ván khi dùng `Argmax`:** `scripts/bench_match.py` phải nạp tuần tự từng thế cờ từ `data/openings.fen` và đảo màu Trắng/Đen cho mỗi thế cờ để đảm bảo 60–100 ván đấu đa dạng và công bằng.

---

## Phase 1: Khởi tạo khung dự án

### Task 1: Khởi tạo cấu trúc thư mục, môi trường Python & hợp đồng giao diện (`src/engine/__init__.py`)

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `src/engine/__init__.py`
- Create: `src/rl/__init__.py`
- Create: `src/web/__init__.py`
- Create: `tests/__init__.py`
- Create: `scripts/__init__.py`
- Create: `checkpoints/.gitkeep`
- Create: `src/engine/types.py`
- Test: `tests/test_types.py`

**Interfaces:**
- Produces:
  - `Piece` / `Color` constants (`WHITE = 0`, `BLACK = 1`, `EMPTY = 0`, `WP..WK`, `BP..BK`)
  - `Move(from_sq: int, to_sq: int, promotion: int = 0, is_ep: bool = False, is_castling: bool = False)` (lightweight `@dataclass(slots=True)` + `.uci() -> str`)
  - `UndoInfo` (`captured_piece: int`, `castling_rights: int`, `ep_square: int`, `halfmove_clock: int`, `zobrist_key: int`)
  - `SearchTelemetry` (`depth: int`, `nodes_visited: int`, `cutoffs: int`, `tt_hits: int`, `elapsed_time_ms: float`, `eval_score: float`)

- [x] **Step 1: Tạo cây thư mục và `requirements.txt`**

Tạo các package rỗng `__init__.py` cho `src/`, `src/engine/`, `src/rl/`, `src/web/`, `tests/`, `scripts/` và `requirements.txt` gồm `fastapi`, `uvicorn[standard]`, `numpy`, `pytest`, `python-chess`.

- [x] **Step 2: Viết failing test cho `Move` và hằng số quân cờ**

```python
from src.engine.types import Move, WHITE, BLACK, WQ

def test_move_uci_format():
    assert Move(12, 28).uci() == "e2e4"
    assert Move(52, 60, promotion=WQ).uci() == "e7e8q"
```

- [x] **Step 3: Chạy test xác nhận FAIL**

Run: `pytest tests/test_types.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.engine.types'`

- [x] **Step 4: Cài đặt `src/engine/types.py`**

Định nghĩa hằng số `WHITE`, `BLACK`, mã 12 quân cờ (`WP=1..WK=6`, `BP=7..BK=12`), `Move` (`from_sq`, `to_sq`, `promotion`, `is_ep`, `is_castling`, hàm `uci()` và `from_uci()`), `UndoInfo`, và `SearchTelemetry`.

- [x] **Step 5: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_types.py -v`
Expected: PASS

```bash
git checkout -b feat/core-web-eval
git add requirements.txt src/ tests/ scripts/ checkpoints/
git commit -m "chore: initialize project skeleton and core engine types"
```

---

### Task 2: Xây dựng bàn cờ 64 ô & cơ chế `Make / Unmake Move` $O(1)$ (`src/engine/board.py`)

**Files:**
- Create: `src/engine/board.py`
- Test: `tests/test_board.py`

**Interfaces:**
- Consumes: `Move`, `UndoInfo`, piece/color constants from `src.engine.types`
- Produces:
  - `class Board`:
    - `squares: list[int]` (64 phần tử, `0..63` từ `a1..h8`)
    - `turn: int` (`WHITE` / `BLACK`)
    - `castling_rights: int` (4-bit mask: `WK=1, WQ=2, BK=4, BQ=8`)
    - `ep_square: int` (`-1` nếu không có)
    - `halfmove_clock: int`
    - `fullmove_number: int`
    - `zobrist_key: int` (mặc định `0`, hỗ trợ hook cập nhật khi ghép `zobrist.py`)
    - `history_keys: list[int]` (phục vụ kiểm tra hòa lặp 3 lần)
    - `@classmethod def from_fen(cls, fen: str = STARTPOS_FEN) -> "Board"`
    - `def to_fen(self) -> str`
    - `def make_move(self, move: Move) -> None`
    - `def unmake_move(self, move: Move) -> None`
    - `def is_threefold_repetition(self) -> bool`
    - `def is_fifty_move_draw(self) -> bool`
    - `def is_insufficient_material(self) -> bool`

- [x] **Step 1: Viết failing tests cho FEN round-trip, nhập thành, phong cấp kèm ăn quân và mất quyền nhập thành khi Xe bị ăn**

```python
import pytest
from src.engine.board import Board, STARTPOS_FEN
from src.engine.types import Move, WQ, EMPTY

def test_fen_roundtrip_and_invalid_fen():
    b = Board.from_fen(STARTPOS_FEN)
    assert b.to_fen() == STARTPOS_FEN
    with pytest.raises(ValueError):
        Board.from_fen("invalid fen string")

def test_unmake_promotion_capture_restores_exact_state():
    # White pawn on b7 captures black rook on a8 and promotes to Queen
    fen = "r3k2r/1P6/8/8/8/8/8/4K3 w kq - 0 1"
    b = Board.from_fen(fen)
    move = Move(from_sq=49, to_sq=56, promotion=WQ)
    b.make_move(move)
    assert b.squares[56] == WQ
    assert (b.castling_rights & 8) == 0  # Black queenside castling lost
    b.unmake_move(move)
    assert b.to_fen() == fen
```

- [x] **Step 2: Chạy test xác nhận FAIL**

Run: `pytest tests/test_board.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.engine.board'`

- [x] **Step 3: Cài đặt `Board` trong `src/engine/board.py`**

Cài đặt `from_fen` (validate đủ 6 trường FEN, ném `ValueError` nếu sai), `to_fen`, `make_move` (đẩy `UndoInfo` vào `undo_stack`, cập nhật quân, nhập thành, *en passant*, phong cấp, mất quyền nhập thành khi Vua/Xe đi hoặc Xe bị ăn tại góc `0, 7, 56, 63`, tăng `halfmove_clock`), `unmake_move` (rút `UndoInfo` khôi phục nguyên vẹn trong $O(1)$), cùng `is_threefold_repetition`, `is_fifty_move_draw`, `is_insufficient_material`.

- [x] **Step 4: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_board.py -v`
Expected: PASS

```bash
git add src/engine/board.py tests/test_board.py
git commit -m "feat(engine): implement 64-square Board and O(1) make/unmake move"
```

---

## Phase 2: Giao diện chính

### Task 3: Xây dựng Giao diện Web AI vs. AI & Telemetry Dashboard (`src/web/static/`)

**Files:**
- Create: `src/web/static/index.html`
- Create: `src/web/static/styles.css`
- Create: `src/web/static/app.js`
- Test: `tests/test_web_assets.py` (kiểm tra cấu trúc DOM/ID phần tử bắt buộc khớp `docs.md` Mục 3.5)

**Interfaces:**
- Consumes HTTP API (sẽ hoàn thiện ở Phase 3 Task 6):
  - `POST /api/game/new` (truyền `white_weights`, `black_weights`, `d_max`, `timeout_s`, `fen`)
  - `POST /api/game/step` (trả về trạng thái bàn cờ, `last_move`, `in_check_sq`, `telemetry_white`, `telemetry_black`, `status`, `pgn`)
  - `POST /api/game/fen` (nạp FEN)
  - `GET /api/game/pgn` (tải biên bản PGN)
  - `GET /api/weights` (danh sách file trọng số trong `checkpoints/`)

- [x] **Step 1: Viết failing test kiểm tra đủ các thành phần giao diện theo Mục 3.5**

```python
from pathlib import Path

def test_ui_contains_required_ai_vs_ai_controls():
    html = Path("src/web/static/index.html").read_text(encoding="utf-8")
    for elem_id in [
        "chessboard", "btn-start", "btn-pause", "btn-step", "btn-reset",
        "btn-flip", "btn-swap-colors", "speed-slider", "fen-input",
        "btn-load-fen", "btn-export-pgn", "telemetry-white", "telemetry-black",
    ]:
        assert elem_id in html
    assert "Human vs" not in html
```

- [x] **Step 2: Chạy test xác nhận FAIL**

Run: `pytest tests/test_web_assets.py -v`
Expected: FAIL với `FileNotFoundError`

- [x] **Step 3: Tạo `src/web/static/index.html`, `styles.css`, `app.js`**

- **Khu vực trái (`#chessboard`):** Bàn cờ 8×8 có tọa độ `a–h`, `1–8`, quân cờ Unicode/SVG sắc nét, tô sáng màu vàng nhạt ô đi/đến của nước AI vừa đi, viền đỏ ô Vua đang bị chiếu, nút đảo góc nhìn (`#btn-flip`).
- **Khu vực phải (Bảng điều khiển Đối chứng & Telemetry):**
  1. *Cấu hình 2 bên AI:* Chọn trọng số Trắng ($\omega_0$) / Đen ($\omega^*$), nút đổi bên (`#btn-swap-colors`), thiết lập `d_max` và `timeout`.
  2. *Điều khiển mô phỏng & FEN/PGN:* Nút `Start`, `Pause`, `Step`, `Reset`, thanh tốc độ (`#speed-slider`), ô nạp/xuất FEN (`#fen-input`, `#btn-load-fen`), nút tải PGN (`#btn-export-pgn`).
  3. *Telemetry song song 2 bên (`#telemetry-white`, `#telemetry-black`):* Hiển thị $V(s; \omega)$, `depth`, `nodes`, `cutoffs`, `TT hit-rate %`, `time (ms)`.

- [x] **Step 4: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_web_assets.py -v`
Expected: PASS

```bash
git add src/web/static/ tests/test_web_assets.py
git commit -m "feat(web): add AI vs AI chessboard UI and dual telemetry dashboard"
```

---

## Phase 3: Dữ liệu / API

### Task 4: Tạo 3 bộ Dataset đầu vào offline (`data/`)

**Files:**
- Create: `data/perft_suites.json`
- Create: `data/openings.fen`
- Create: `data/bench_positions.fen`
- Test: `tests/test_datasets.py`

**Interfaces:**
- Produces:
  - `data/perft_suites.json`: Danh sách 6 test cases (`name`, `fen`, `depths: {"1": int, "2": int, "3": int, "4": int}`)
  - `data/openings.fen`: Tối thiểu 30 dòng FEN khai cuộc chuẩn ECO (2–4 ply)
  - `data/bench_positions.fen`: Tối thiểu 20 dòng FEN chia đều Khai cuộc / Trung cuộc / Tàn cuộc

- [x] **Step 1: Viết failing test kiểm tra tính hợp lệ của cả 3 dataset bằng `Board.from_fen`**

```python
import json
from pathlib import Path
from src.engine.board import Board

def test_datasets_exist_and_valid_fens():
    suites = json.loads(Path("data/perft_suites.json").read_text(encoding="utf-8"))
    assert len(suites) >= 6
    for s in suites:
        Board.from_fen(s["fen"])

    openings = [l.strip() for l in Path("data/openings.fen").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert len(openings) >= 30
    for fen in openings:
        Board.from_fen(fen)

    bench = [l.strip() for l in Path("data/bench_positions.fen").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert len(bench) >= 20
    for fen in bench:
        Board.from_fen(fen)
```

- [x] **Step 2: Chạy test xác nhận FAIL**

Run: `pytest tests/test_datasets.py -v`
Expected: FAIL với `FileNotFoundError`

- [x] **Step 3: Tạo `data/perft_suites.json`, `data/openings.fen`, `data/bench_positions.fen`**

- `perft_suites.json`: Đưa vào 6 thế cờ Perft nổi tiếng (`Initial Position`, `Kiwipete`, `Position 3 - Endgame/EP`, `Position 4 - Castling/Promotions`, `Position 5`, `Position 6`) kèm số nút đúng đã xác minh.
- `openings.fen`: 40 khai cuộc ECO cân bằng sau 2–4 nước (Sicilian, French, Caro-Kann, Ruy Lopez, Queen's Gambit, King's Indian, English...).
- `bench_positions.fen`: 24 thế cờ đại diện Khai cuộc (8), Trung cuộc (8), Tàn cuộc (8).

- [x] **Step 4: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_datasets.py -v`
Expected: PASS

```bash
git add data/ tests/test_datasets.py
git commit -m "feat(data): add offline Perft, opening book, and benchmark FEN datasets"
```

---

### Task 5: Xây dựng bộ sinh nước đi chuẩn FIDE (`src/engine/movegen.py`)

**Files:**
- Create: `src/engine/movegen.py`
- Test: `tests/test_movegen_edge_cases.py`

**Interfaces:**
- Consumes: `Board`, `Move`, piece/color constants from `src.engine.board` & `src.engine.types`
- Produces:
  - `def is_square_attacked(board: Board, sq: int, by_color: int) -> bool`
  - `def is_in_check(board: Board, color: int) -> bool`
  - `def generate_pseudo_legal_moves(board: Board) -> list[Move]`
  - `def generate_legal_moves(board: Board) -> list[Move]`
  - `def perft(board: Board, depth: int) -> int`

- [x] **Step 1: Viết failing tests cho các trường hợp biên FIDE (nhập thành qua ô bị chiếu, en passant lộ chiếu ngang, hết nước đi)**

```python
from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, is_in_check

def test_en_passant_horizontal_pin_illegal():
    # White King on a5, White Pawn on d5, Black Pawn on e5 (just moved e7-e5), Black Rook on h5
    fen = "8/8/8/K2Pp2r/8/8/8/4k3 w - e6 0 1"
    b = Board.from_fen(fen)
    ucis = {m.uci() for m in generate_legal_moves(b)}
    assert "d5e6" not in ucis

def test_castling_blocked_when_passing_through_check():
    fen = "4k2r/8/8/8/8/8/8/R3K2R w KQ - 0 1"
    # Place black rook attacking f1:
    fen_attacked = "4k3/8/8/8/8/5r2/8/4K2R w K - 0 1"
    b = Board.from_fen(fen_attacked)
    ucis = {m.uci() for m in generate_legal_moves(b)}
    assert "e1g1" not in ucis
```

- [x] **Step 2: Chạy test xác nhận FAIL**

Run: `pytest tests/test_movegen_edge_cases.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.engine.movegen'`

- [x] **Step 3: Cài đặt `src/engine/movegen.py`**

Cài đặt sinh nước đi cho Tốt (1 ô, 2 ô, ăn chéo, phong 4 quân, *en passant*), Mã, Tượng, Xe, Hậu, Vua (thường + nhập thành khi không bị chiếu ở ô gốc, ô đi qua và ô đích). `generate_legal_moves` gọi `make_move`, kiểm tra `not is_in_check(board, moving_color)`, rồi `unmake_move`. Cài hàm đệ quy `perft(board, depth)`.

- [x] **Step 4: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_movegen_edge_cases.py -v`
Expected: PASS

```bash
git add src/engine/movegen.py tests/test_movegen_edge_cases.py
git commit -m "feat(engine): implement FIDE legal move generator and perft"
```

---

### Task 6: Xây dựng Web API AI vs. AI & Script đấu đối chứng (`src/web/app.py`, `scripts/bench_match.py`)

**Files:**
- Create: `src/web/agent_runner.py` (tạo adapter gọn kết nối `search.py` của Tùng; tự động fallback sang bộ đánh giá cơ sở hợp lệ nếu `search.py` chưa merge, đảm bảo quản lý 2 bảng `TT_White` và `TT_Black` độc lập)
- Create: `src/web/app.py`
- Create: `scripts/bench_match.py`
- Test: `tests/test_api_and_match.py`

**Interfaces:**
- Consumes: `Board`, `generate_legal_moves`, `is_in_check`, `SearchTelemetry`
- Produces:
  - FastAPI `app` (`GET /`, `GET /api/weights`, `POST /api/game/new`, `POST /api/game/step`, `POST /api/game/fen`, `GET /api/game/pgn`)
  - `run_match(openings: list[str], w_white_path: str | None, w_black_path: str | None, d_max: int, timeout_s: float) -> dict` trong `scripts/bench_match.py` (đấu 2 lượt đổi màu cho mỗi khai cuộc, trả về `wins`, `draws`, `losses`, `pgn_list`)

- [x] **Step 1: Viết failing tests cho API endpoints, lỗi FEN 400, kết thúc ván và 2 TT độc lập**

```python
from fastapi.testclient import TestClient
from src.web.app import app

client = TestClient(app)

def test_new_game_step_and_invalid_fen():
    r = client.post("/api/game/new", json={"d_max": 2, "timeout_s": 0.5})
    assert r.status_code == 200
    s = client.post("/api/game/step")
    assert s.status_code == 200
    body = s.json()
    assert body["telemetry_white"] is not None
    assert body["last_move"] is not None

    bad = client.post("/api/game/fen", json={"fen": "bad_fen"})
    assert bad.status_code == 400
```

- [x] **Step 2: Chạy test xác nhận FAIL**

Run: `pytest tests/test_api_and_match.py -v`
Expected: FAIL với `ModuleNotFoundError`

- [x] **Step 3: Cài đặt `src/web/agent_runner.py`, `src/web/app.py` và `scripts/bench_match.py`**

- `agent_runner.py`: Khởi tạo 2 instance tách biệt cho phe Trắng (`TT_White`) và phe Đen (`TT_Black`), ưu tiên import `AlphaBetaSearch` / `LinearEvaluator` từ `src.engine.search` và `src.rl.evaluator` khi nhánh của Tùng merge vào, và có fallback alpha-beta cơ bản khi chạy độc lập.
- `app.py`: Phục vụ static files từ `src/web/static/`, quản lý session ván AI vs. AI, ghi lại danh sách nước đi để xuất PGN chuẩn, kiểm tra điều kiện dừng FIDE (`checkmate`, `stalemate`, `threefold_repetition`, `fifty_move`, `insufficient_material`) trước khi step.
- `bench_match.py`: Đọc `data/openings.fen`, mỗi thế cờ chạy 2 ván (ván 1: $\omega^*$ Trắng vs. $\omega_0$ Đen; ván 2: đảo màu), dùng 2 TT độc lập và in/lưu báo cáo JSON/CSV kết quả Thắng–Hòa–Thua.

- [x] **Step 4: Chạy test xác nhận PASS và commit**

Run: `pytest tests/test_api_and_match.py -v`
Expected: PASS

```bash
git add src/web/ scripts/bench_match.py tests/test_api_and_match.py
git commit -m "feat(web,scripts): add AI vs AI FastAPI server and bench_match runner"
```

---

## Phase 4: Kiểm thử & polish

### Task 7: Bộ kiểm thử Perft chuẩn quốc tế & Đối chiếu Oracle `python-chess` (`tests/test_perft.py`)

**Files:**
- Create: `tests/test_perft.py`
- Test: `tests/test_perft.py`

**Interfaces:**
- Consumes: `data/perft_suites.json`, `Board`, `generate_legal_moves`, `perft`, và `chess` (từ `python-chess` chỉ dùng làm oracle trong test)

- [ ] **Step 1: Viết `tests/test_perft.py` kiểm tra toàn bộ 6 thế cờ trong `data/perft_suites.json` ở độ sâu 1–3 (và `startpos` độ sâu 4) + đối chiếu từng nước đi sinh ra với `python-chess`**

```python
import json
from pathlib import Path
import chess
from src.engine.board import Board
from src.engine.movegen import generate_legal_moves, perft

def test_perft_suites_match_reference():
    suites = json.loads(Path("data/perft_suites.json").read_text(encoding="utf-8"))
    for s in suites:
        b = Board.from_fen(s["fen"])
        for d_str, expected in s["depths"].items():
            d = int(d_str)
            if d <= 3 or s["name"] == "Initial Position" and d <= 4:
                assert perft(b, d) == expected, f"Failed {s['name']} at depth {d}"

def test_movegen_matches_python_chess_oracle():
    for fen in Path("data/bench_positions.fen").read_text().splitlines():
        fen = fen.strip()
        if not fen or fen.startswith("#"):
            continue
        ours = {m.uci() for m in generate_legal_moves(Board.from_fen(fen))}
        oracle = {m.uci() for m in chess.Board(fen).legal_moves}
        assert ours == oracle, f"Mismatch on FEN: {fen}"
```

- [ ] **Step 2: Chạy `pytest tests/test_perft.py -v` và sửa bất kỳ sai lệch nào nếu có**

Run: `pytest tests/test_perft.py -v`
Expected: PASS 100% (cả Perft và Oracle trên toàn bộ `bench_positions.fen`)

- [ ] **Step 3: Commit**

```bash
git add tests/test_perft.py
git commit -m "test(engine): verify FIDE move generation against Perft and python-chess oracle"
```

---

### Task 8: Kiểm thử tích hợp toàn luồng, rà soát tài liệu & hoàn thiện (`polish`)

**Files:**
- Modify: `src/web/static/app.js` (tinh chỉnh tốc độ auto-play, hiển thị trạng thái kết thúc ván & cảnh báo lỗi FEN)
- Modify: `README.md` (cập nhật lệnh chạy server Web UI, lệnh chạy `pytest` và `scripts/bench_match.py`)
- Test: `tests/test_end_to_end.py`

- [ ] **Step 1: Viết test tích hợp end-to-end cho `bench_match.py` (chạy thử 2 thế cờ × 2 chiều = 4 ván nhanh ở `d=1`) và xuất PGN qua Web API**

```python
from pathlib import Path
from scripts.bench_match import run_match

def test_bench_match_runs_swapped_colors_and_counts_results():
    openings = [
        l.strip() for l in Path("data/openings.fen").read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ][:2]
    summary = run_match(openings, w_white_path=None, w_black_path=None, d_max=1, timeout_s=0.3, max_moves=12)
    assert summary["total_games"] == 4
    assert summary["wins"] + summary["draws"] + summary["losses"] == 4
```

- [ ] **Step 2: Chạy toàn bộ test suite & khởi động thử Web server**

Run: `pytest -v`
Expected: Toàn bộ test (`test_types`, `test_board`, `test_web_assets`, `test_datasets`, `test_movegen_edge_cases`, `test_api_and_match`, `test_perft`, `test_end_to_end`) đều PASS.

Run: `uvicorn src.web.app:app --port 8000` (kiểm tra mở `http://127.0.0.1:8000`, thử nạp FEN, bấm `Start`/`Pause`/`Step`/`Reset` và tải PGN).

- [ ] **Step 3: Cập nhật hướng dẫn chạy vào `README.md` và commit**

```bash
git add src/web/static/app.js README.md tests/test_end_to_end.py
git commit -m "chore: polish Web UI, add end-to-end match test, and document run commands"
```
