### Kết quả thực nghiệm Trục 1 — Tìm kiếm & Zobrist TT (`d = 3`, `24` thế cờ)

| Cấu hình | Độ sâu TB | Số nút TB / nước | Giảm nút (%) | Số cắt Beta TB | TT Hit-Rate (%) | Thời gian TB (ms) | Tăng tốc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Alpha-Beta thường | 2.92 | 3,861.0 | 0.00% | 197.8 | 0.00% | 184.85 | 1.00× |
| + Move Ordering | 2.92 | 1,565.8 | 59.45% | 138.3 | 0.00% | 80.06 | 2.31× |
| Đầy đủ (+ Zobrist TT) | 2.92 | 1,371.5 | 64.48% | 95.0 | 0.00% | 68.96 | 2.68× |
