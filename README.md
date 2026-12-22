# Chess AI Lab — AI chơi Cờ vua với TD-Leaf($\lambda$), Alpha-Beta tối ưu và Zobrist

Đồ án môn **Trí tuệ Nhân tạo (CMP169)** — Trường Đại học Công nghệ TP.HCM (HUTECH).
Hệ thống vận hành ở **1 chế độ duy nhất: AI vs. AI** phục vụ 2 mục tiêu:
1. **Tự đấu (Self-Play)** để học và tinh chỉnh trọng số hàm đánh giá qua thuật toán **TD-Leaf($\lambda$)**.
2. **Đấu đối chứng trực quan** giữa bản chưa huấn luyện ($\omega_0$) và bản đã huấn luyện ($\omega^*$) kèm bảng theo dõi thông số tìm kiếm (*Telemetry Dashboard*).

Xem đầy đủ cơ sở lý thuyết, kiến trúc, công thức và sơ đồ Mermaid tại **[docs.md](docs.md)**.

---

## Thành viên nhóm (2 người)

| STT | Thành viên | MSSV | Vai trò chính |
| :-: | :--- | :---: | :--- |
| 1 | **Nguyễn Thanh Tùng** | 24800601050 | **Tìm kiếm Alpha-Beta, Zobrist TT & Học tăng cường TD-Leaf($\lambda$)** |
| 2 | **Đặng Trần Minh Nhật** | 24800600670 | **Luật chơi (Core Rules), Dataset, Web UI AI vs. AI & Đấu đối chứng** |

---

## Phân công công việc chi tiết (2 thành viên)

Việc chia task theo module độc lập giúp 2 bạn làm **song song trên 2 nhánh Git** mà không bị xung đột code:

### 1. Nguyễn Thanh Tùng — *Tìm kiếm, Zobrist TT & TD-Leaf($\lambda$)*
- **Nhánh Git:** `feat/search-rl`
- **File phụ trách:**
  - `src/engine/zobrist.py` (khóa băm 64-bit, cập nhật XOR gia tăng $O(1)$)
  - `src/engine/tt.py` (bảng chuyển vị cố định $2^{20}$ mục, *Depth-Preferred*, chuẩn hóa *Mate score* theo `ply`, hỗ trợ `pv_tail`)
  - `src/engine/move_ordering.py` (4 tầng: Hash/PV Move, MVV-LVA, Killer Moves, History Heuristic)
  - `src/engine/search.py` (Iterative Deepening, Negamax Alpha-Beta dừng cứng `d = 0`, kiểm tra hòa lặp 3 lần trước TT lookup, trả về Telemetry)
  - `src/rl/features.py` (trích xuất vector 12 đặc trưng $\varphi(s) \in \mathbb{R}^{12}$ đúng Bảng 3.1)
  - `src/rl/evaluator.py` ($V(s; \omega) = \tanh(0.1 \cdot \omega^\top \varphi(s))$, lưu/tải `weights_init.npy` & `weights_trained.npy`)
  - `src/rl/td_leaf.py` (vòng lặp Self-Play TD-Leaf($\lambda$), neo $\omega_0 = 1.00$, phạt $L_2$ $\eta = 10^{-4}$, quy đổi góc nhìn Trắng, xóa trắng TT sau mỗi ván)
  - `scripts/train.py`, `scripts/bench_search.py`, `tests/test_zobrist.py`
- **Điều kiện hoàn thành (Done):** Xuất bảng số liệu thật so sánh `Alpha-Beta thường` / `+ Move Ordering` / `Đầy đủ (+ Zobrist TT)`, sinh `checkpoints/weights_trained.npy` và vẽ ma trận nhiệt 12 trọng số thật.

### 2. Đặng Trần Minh Nhật — *Luật FIDE, Dataset, Web UI AI vs. AI & Đối chứng*
- **Nhánh Git:** `feat/core-web-eval`
- **File phụ trách:**
  - `data/perft_suites.json` (6 thế cờ Perft chuẩn quốc tế)
  - `data/openings.fen` (30–50 khai cuộc phổ biến ECO 2–4 ply)
  - `data/bench_positions.fen` (20–30 thế cờ khai/trung/tàn cuộc)
  - `src/engine/board.py` (mảng 64 ô, trạng thái FIDE, `UndoInfo`, `make_move` / `unmake_move` $O(1)$)
  - `src/engine/movegen.py` (sinh nước đi giả hợp lệ & lọc hợp lệ chuẩn FIDE)
  - `tests/test_perft.py` (pass bộ Perft & đối chiếu oracle `python-chess`)
  - `src/web/app.py` & `src/web/static/` (bàn cờ 8×8, Start/Pause/Step/Reset, FEN/PGN, Telemetry 2 bên với `TT_White` & `TT_Black` độc lập)
  - `scripts/bench_match.py` (đấu 60–100 ván đổi màu giữa $\omega^*$ và $\omega_0$)
- **Điều kiện hoàn thành (Done):** Pass toàn bộ test Perft; Web UI chạy mượt chế độ AI vs. AI; xuất số liệu Thắng/Hòa/Thua thật của $\omega^*$ vs. $\omega_0$ cho Chương 4.

### Phân công đồng bộ báo cáo cuối kỳ (Cả 2 thành viên)
- **Cả 2 cùng rà soát:** dọn ảnh thừa ở `Hình 3.4` trong file `.docx`, đổi style `Heading 1` bị nhầm ở chú thích, và điền kết quả chạy thật vào **Chương 4** cùng slide 100%.

---

## Thứ tự phối hợp giữa 2 thành viên

1. **Tuần 1 (Khởi động song song):**
   - Tùng tạo ngay 3 file trong `data/` + dựng khung `board.py` / `movegen.py`.
   - Nhật chốt interface `Board` chung với Tùng để code song song `zobrist.py`, `tt.py`, `move_ordering.py`, `evaluator.py`.
2. **Tuần 2 (Tích hợp lõi & Test):**
   - Ghép `board.py` + `movegen.py` (pass Perft) với `zobrist.py` + `tt.py` + `search.py` + `features.py`.
   - Nhật chạy `scripts/bench_search.py` chốt số liệu **Trục 1 (Tìm kiếm & Zobrist)**; Tùng dựng khung Web UI `src/web/`.
3. **Tuần 3 (Huấn luyện, Web UI & Báo cáo Chương 4):**
   - Nhật chạy `scripts/train.py` (Self-Play) xuất `weights_trained.npy`.
   - Tùng chạy `scripts/bench_match.py` đấu 60–100 ván đổi màu chốt số liệu **Trục 2 (TD-Leaf)** và hoàn thiện Web UI AI vs. AI.
   - Cả 2 tổng hợp biểu đồ thật vào Chương 4 và slide 100%.

---

## Cấu trúc thư mục dự kiến

```text
hess-ai-lab/
├── docs.md                     # Báo cáo / đề cương chi tiết (kèm sơ đồ Mermaid)
├── README.md                   # Tổng quan dự án & phân công 2 thành viên
├── Đề cương chi tiết_Nhóm Nhật Tùng (3).docx
├── data/
│   ├── perft_suites.json
│   ├── openings.fen
│   └── bench_positions.fen
├── src/
│   ├── engine/                 # board.py, movegen.py, zobrist.py, tt.py, move_ordering.py, search.py
│   ├── rl/                     # features.py, evaluator.py, td_leaf.py
│   └── web/                    # app.py, static/
├── scripts/                    # train.py, bench_search.py, bench_match.py
├── tests/                      # test_perft.py, test_zobrist.py
└── checkpoints/                # weights_init.npy, weights_trained.npy
```

---

## Hướng dẫn chạy (Phần `feat/core-web-eval`)

### 1. Cài đặt môi trường ảo
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Chạy toàn bộ bộ kiểm thử (`pytest` + Perft + Oracle `python-chess`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Chạy giao diện Web AI vs. AI
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.web.app:app --reload --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000`. Nhấn **`Ctrl + C`** trong terminal để tắt server.

### 4. Chạy đấu đối chứng tự động đổi màu (`bench_match.py`)
```powershell
.\.venv\Scripts\python.exe -m scripts.bench_match --openings data/openings.fen --depth 4 --timeout 2.5
```
Có thể thêm `--limit 5` để chạy thử nhanh trên 5 thế khai cuộc (10 ván đổi màu).

---

## Quy tắc Git cho nhóm
- Mỗi thành viên làm trên nhánh riêng (`feat/...`), tạo Pull Request vào `main` sau khi code chạy ổn định.
- Không đẩy file tạm (`.venv/`, `__pycache__/`, `~$*.docx`).
