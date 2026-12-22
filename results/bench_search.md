### Kết quả thực nghiệm Trục 1 — Tìm kiếm & Zobrist TT (`d = 3`, `24` thế cờ)

| Cấu hình | Độ sâu TB | Số nút TB / nước | Giảm nút (%) | Số cắt Beta TB | TT Move-Hit (%) | TT Cutoff (%) | Thời gian TB (ms) | Tăng tốc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Alpha-Beta thường | 2.92 | 3,869.0 | 0.00% | 198.0 | 0.00% | 0.00% | 191.21 | 1.00× |
| + Move Ordering | 2.92 | 1,565.7 | 59.53% | 138.3 | 0.00% | 0.00% | 81.87 | 2.34× |
| Đầy đủ (+ Zobrist TT) | 2.92 | 1,371.5 | 64.55% | 95.0 | 19.87% | 0.00% | 67.84 | 2.82× |
