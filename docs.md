# BÁO CÁO MÔN TRÍ TUỆ NHÂN TẠO

**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ TP.HCM (HUTECH) – KHOA CÔNG NGHỆ THÔNG TIN**

**ĐỀ TÀI:** XÂY DỰNG AI CHƠI CỜ VUA ỨNG DỤNG THUẬT TOÁN HỌC TĂNG CƯỜNG TD-LEAF, TÌM KIẾM ALPHA-BETA TỐI ƯU VÀ BẢNG CHUYỂN VỊ ZOBRIST

- **Giảng viên hướng dẫn:** Nguyễn Ngọc Tân
- **Năm học:** 2026 – 2027 | **Học kỳ:** 1B | **Lớp:** 24DTHB2
- **Nhóm thực hiện (3 thành viên):**

| STT | Họ và Tên | MSSV |
| :-: | :--- | :---: |
| 1 | Đặng Trần Minh Nhật | 24800600670 |
| 2 | Nguyễn Thanh Tùng | 24800601050 |
| 3 | Thành viên 3 *(cập nhật họ tên)* | *(cập nhật MSSV)* |

---

## MỤC LỤC

- [CHƯƠNG 1. MỞ ĐẦU](#chương-1-mở-đầu)
- [CHƯƠNG 2. CƠ SỞ LÝ THUYẾT – CÔNG NGHỆ LIÊN QUAN](#chương-2-cơ-sở-lý-thuyết--công-nghệ-liên-quan)
- [CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG](#chương-3-phân-tích-và-thiết-kế-hệ-thống)
- [CHƯƠNG 4. TRIỂN KHAI VÀ THỰC NGHIỆM](#chương-4-triển-khai-và-thực-nghiệm-kế-hoạch)
- [TÀI LIỆU THAM KHẢO](#tài-liệu-tham-khảo)

---

## LỜI CẢM ƠN

Lời đầu tiên, nhóm em xin bày tỏ lòng biết ơn sâu sắc đến Ban Giám hiệu Trường Đại học Công nghệ TP. Hồ Chí Minh (HUTECH) cùng quý Thầy Cô Khoa Công nghệ Thông tin đã tạo điều kiện học tập, nghiên cứu và trang bị cho sinh viên nền tảng kiến thức khoa học máy tính vững chắc.

Đặc biệt, nhóm xin gửi lời cảm ơn tới giảng viên Nguyễn Ngọc Tân. Thầy đã dành nhiều thời gian hỗ trợ định hướng phương pháp tiếp cận học thuật, góp ý sâu sắc về mô hình toán học và liên tục động viên nhóm vượt qua những nút thắt thuật toán trong suốt thời gian thực hiện đồ án.

Những kiến thức nền tảng tiếp thu từ học phần Trí tuệ Nhân tạo (CMP169), đặc biệt là kỹ thuật biểu diễn không gian trạng thái, hàm heuristic và tư duy tối ưu hóa tìm kiếm, đã trở thành tiền đề cốt lõi giúp nhóm tự tin nghiên cứu mở rộng sang các bài toán đối kháng chuyên sâu và học tăng cường hiện đại.

---

## CHƯƠNG 1. MỞ ĐẦU

### 1.1. Giới thiệu chung

Trong lịch sử phát triển của trí tuệ nhân tạo (AI), các trò chơi đối kháng hai người chơi trong môi trường thông tin hoàn hảo (*perfect information zero-sum games*) luôn đóng vai trò là một trong những bài toán chuẩn mực nhất để kiểm chứng sức mạnh của các kiến trúc thuật toán suy luận, tìm kiếm và học máy. Trong đó, trò chơi cờ vua trên bàn cờ chuẩn 8×8 đại diện cho một không gian trạng thái vô cùng phức tạp với số lượng trạng thái hợp lệ ước tính nằm trong khoảng từ $10^{43}$ đến $10^{47}$, trong khi độ phức tạp của toàn bộ cây trò chơi (*game-tree complexity*) đạt ngưỡng xấp xỉ $10^{123}$ (số Shannon). Với số lượng nhánh trung bình từ 30 đến 35 nước đi hợp lệ tại mỗi thế cờ, việc duyệt cạn (*brute-force search*) không gian trạng thái là bất khả thi về mặt tính toán.

Trong phạm vi đề tài này, vai trò của AI được xây dựng theo hướng **hai mô hình AI tự chơi với nhau (AI vs. AI)**. Mỗi bên chơi AI có khả năng tự nhận trạng thái bàn cờ 8×8, tự sinh các nước đi hợp lệ theo chuẩn FIDE, chạy cây tìm kiếm, áp dụng hàm đánh giá thế cờ và tự động thực hiện nước đi tốt nhất. Thiết kế này phục vụ xuyên suốt hai nhiệm vụ chính:

1. **Tự đấu (Self-Play)** để tự động tinh chỉnh bộ trọng số hàm đánh giá qua thuật toán học tăng cường TD-Leaf($\lambda$).
2. **Thi đấu đối chứng AI vs. AI** giữa bản chưa huấn luyện ($\omega_0$) và bản sau huấn luyện ($\omega^*$), qua đó đánh giá khách quan sự tiến bộ về mặt chiến thuật.

### 1.2. Mục tiêu đề tài

#### 1.2.1. Mục tiêu tổng quát
Nghiên cứu, thiết kế và phát triển thành công một chương trình AI chơi cờ vua hoàn chỉnh trên bàn cờ 8×8 chuẩn quốc tế, có khả năng tính toán chiến thuật tốt và độ thích nghi cao. Chương trình kết hợp giữa sức mạnh duyệt cây trò chơi của thuật toán Minimax cùng cắt tỉa Alpha-Beta tối ưu (tích hợp sắp xếp nước đi *Move Ordering*, tìm kiếm đào sâu lặp *Iterative Deepening* và bảng chuyển vị *Transposition Table* dùng *Zobrist Hashing 64-bit*) với khả năng tự học, tự chỉnh trọng số của hàm đánh giá thế cờ thông qua giải thuật học tăng cường TD-Leaf($\lambda$).

#### 1.2.2. Mục tiêu cụ thể
1. **Xây dựng Engine cờ vua chuẩn FIDE:** Cài đặt bộ biểu diễn bàn cờ 64 ô (`board.py`, `movegen.py`) kết hợp cơ chế `Make Move / Unmake Move` dùng ngăn xếp hoàn tác (`Undo Stack`) với độ phức tạp $O(1)$, đảm bảo xử lý chính xác toàn bộ luật đặc biệt (nhập thành, bắt tốt qua đường, phong cấp, hòa lặp lại 3 lần và luật 50 nước). Kiểm chứng bằng bộ kiểm thử *Perft* chuẩn quốc tế và đối chiếu oracle `python-chess` trong `tests/`.
2. **Tối ưu hóa tìm kiếm đối kháng:** Triển khai thuật toán Negamax kết hợp cắt tỉa Alpha-Beta, tìm kiếm đào sâu lặp (*Iterative Deepening*), kỹ thuật sắp xếp nước đi 4 tầng (*Move Ordering*: Hash Move, MVV-LVA, Killer Moves, History Heuristic) và bảng chuyển vị Zobrist Hashing 64-bit kích thước cố định $2^{20}$ mục nhập.
3. **Cài đặt thuật toán học tăng cường TD-Leaf($\lambda$):** Thiết kế hàm đánh giá tuyến tính kết hợp hàm kích hoạt $\tanh$ trên vector 12 đặc trưng cờ học $\varphi(s) \in \mathbb{R}^{12}$, xây dựng vòng lặp tự đấu (*Self-Play*) kèm cơ chế neo trọng số chuẩn $\omega_0 = 1.00$ và phạt điều hòa $L_2$ ($\eta = 10^{-4}$) để học bộ trọng số tối ưu $\omega^*$.
4. **Xây dựng giao diện trực quan & Đấu thử nghiệm so sánh:** Phát triển giao diện mô phỏng **AI vs. AI** kèm bảng theo dõi thông số tìm kiếm theo thời gian thực (*Telemetry Dashboard*), thực hiện thử nghiệm so sánh giữa bộ tìm kiếm có/không có bảng chuyển vị Zobrist, cũng như giữa bản chưa huấn luyện ($\omega_0$) với bản đã huấn luyện ($\omega^*$).

### 1.3. Lý do chọn đề tài

#### 1.3.1. Tính cấp thiết
Các mô hình cờ vua hiện đại dựa trên mạng nơ-ron sâu hoặc Transformer (như AlphaZero hay Chessformer) tuy đạt sức mạnh vượt trội nhưng đòi hỏi hạ tầng huấn luyện GPU quy mô lớn và lượng dữ liệu khổng lồ, vượt quá khả năng triển khai trên máy tính cá nhân thông thường. Do đó, việc nghiên cứu một kiến trúc gọn nhẹ, rõ ràng về mặt toán học và chạy trực tiếp trên CPU thông thường — kết hợp sức mạnh cắt tỉa của Alpha-Beta + Zobrist Hashing với khả năng tự học trọng số từ nút lá biến thể chính của TD-Leaf($\lambda$) — là hướng tiếp cận thiết thực.

#### 1.3.2. Tính thực tiễn
- **Môi trường trực quan hóa và theo dõi thuật toán:** Chế độ AI vs. AI cung cấp công cụ quan sát trực tiếp cách đưa ra quyết định qua từng nước đi (độ sâu đạt được, số nút duyệt, số nhát cắt Alpha-Beta, tỷ lệ trúng bảng chuyển vị Zobrist và điểm đánh giá $V(s; \omega)$).
- **Tự học không cần dữ liệu gán nhãn thủ công:** Nhờ cơ chế tự đấu (*Self-Play*) kết hợp TD-Leaf($\lambda$), hệ thống có thể tự hiệu chỉnh tri thức đánh giá thế cờ trên CPU ngoại tuyến mà không phụ thuộc kho dữ liệu chuyên gia hay API máy chủ đắt đỏ.
- **Khả năng chuyển giao kiến trúc:** Mô hình kết hợp tìm kiếm cây có cắt tỉa và tinh chỉnh trọng số hàm heuristic bằng sai số thời sai có thể mở rộng sang các bài toán tối ưu tổ hợp như lập lịch sản xuất, định tuyến logistics hoặc phân bổ tài nguyên.

#### 1.3.3. Tính học thuật
- **Nền tảng từ học phần Trí tuệ Nhân tạo (CMP169):** Cụ thể hóa mô hình hóa không gian trạng thái, duyệt cây trò chơi bằng DFS kết hợp quay lui, hàm đánh giá heuristic và tối ưu trọng số tham số hóa.
- **Mở rộng chuyên sâu:** Negamax Alpha-Beta tích hợp Zobrist Hashing 64-bit, Move Ordering động (MVV-LVA, Killer Moves, History Heuristic), Iterative Deepening và học tăng cường TD-Leaf($\lambda$).

---

## CHƯƠNG 2. CƠ SỞ LÝ THUYẾT – CÔNG NGHỆ LIÊN QUAN

### 2.1. Tổng quan về bài toán cờ vua, không gian trạng thái và các nghiên cứu liên quan

Bài toán cờ vua 8×8 được mô hình hóa thành bộ bốn $(S, A, T, r)$:
- **$S$:** Tập các trạng thái bàn cờ hợp lệ (vị trí quân Trắng/Đen, lượt đi, quyền nhập thành, ô bắt tốt qua đường, bộ đếm luật 50 nước).
- **$A$:** Tập các nước đi hợp lệ; tại trạng thái $s$, tập nước đi khả dĩ là $A(s) \subseteq A$.
- **$T$:** Hàm chuyển trạng thái $T: S \times A \to S$, chuyển bàn cờ từ $s$ sang $s'$ sau nước đi $a \in A(s)$.
- **$r$:** Giá trị kết cuộc ván đấu, $r \in \{+1\text{ (Trắng thắng)},\; -1\text{ (Đen thắng)},\; 0\text{ (Hòa cờ)}\}$.

#### Bảng 2.1: Đối chiếu 5 công trình nghiên cứu liên quan (2021–2026)

| Tác giả & Năm | Tên công trình | Phương pháp cốt lõi | Ưu điểm chính | Hạn chế / Khác biệt so với đề tài |
| :--- | :--- | :--- | :--- | :--- |
| Chaudhary, Adhikari & Chapagain (2026) [1] | *Empirical Comparison of Negamax with Alpha-Beta Pruning and Monte Carlo Tree Search for Mobile Chess AI on Flutter* | So sánh thực nghiệm Negamax Alpha-Beta với MCTS trên ứng dụng cờ vua di động | Có số liệu so sánh trực tiếp khi tài nguyên máy bị bó hẹp | Không có cập nhật trọng số qua tự đấu TD-Leaf($\lambda$); chưa nêu chi tiết Zobrist 64-bit theo thiết kế nhóm |
| O'Connor, Hoag, Goyette & Parker (2026) [2] | *Temporal-Difference Learning for Dragonchess* | Dùng TD-Leaf kết hợp tìm kiếm có cắt tỉa cho biến thể cờ nhiều tầng | Tự cập nhật trọng số từ chuỗi ván đấu không cần gán nhãn tay | Thực hiện trên cờ 3 tầng (*Dragonchess*), chưa bám sát cờ vua 8×8 và cơ chế neo $\omega_0$ của dự án |
| Plaat (2024; gốc 1996) [3] | *RESEARCH RE: SEARCH & RE-SEARCH* | Phân tích họ thuật toán tìm kiếm đối kháng, cắt tỉa và bảng chuyển vị | Làm rõ cơ chế cắt tỉa nhánh và tái dùng trạng thái giảm số nút duyệt | Không đề cập chọn đặc trưng $\varphi(s)$ hay vòng lặp tự đấu chỉnh trọng số |
| Ruoss et al. (2024) [4] | *Amortized Planning with Large-Scale Transformers: A Case Study on Chess* | Dùng Transformer lớn đoán nước đi và giá trị thế cờ, giảm phụ thuộc tìm kiếm cây | Đánh giá thế cờ mạnh khi bớt mở rộng cây tìm kiếm | Cần hạ tầng huấn luyện GPU nặng, khó tự chạy và tinh chỉnh trên CPU thường |
| Monroe et al. (2026) [5] | *Chessformer: A Unified Architecture for Chess Modeling* | Mô hình Transformer chung cho cả dự đoán nước đi lẫn đánh giá bàn cờ | Gộp hai đầu ra chiến lược và đánh giá trên dữ liệu cờ lớn | Kiến trúc nặng, không khớp kiểu engine nhẹ chạy cục bộ (`Undo Stack`, TT gọn) |

> **Lưu ý về nguồn gốc TD-Leaf($\lambda$):** Bài báo gốc đặt nền móng cho TD-Leaf($\lambda$) là *KnightCap* của Baxter, Tridgell và Weaver (1998/2000). Để đảm bảo Bảng 2.1 tuân thủ yêu cầu tài liệu trong 5 năm gần đây, đề tài trích dẫn công trình kế thừa năm 2026 [2] trong bảng đối chiếu.

### 2.2. Tìm kiếm đối kháng và các kỹ thuật tối ưu

#### 2.2.1. Cấu trúc Minimax / Negamax và Cắt tỉa Alpha-Beta

$$\text{Negamax}(s, d, \alpha, \beta) = \begin{cases} \text{Evaluate}(s) & \text{nếu } d = 0 \text{ hoặc } s \text{ là trạng thái kết thúc} \\ \max_{a \in A(s)} \{ -\text{Negamax}(T(s, a), d - 1, -\beta, -\alpha) \} & \text{ngược lại} \end{cases}$$

- Độ phức tạp xấu nhất là $O(b^d)$; khi thứ tự duyệt tốt, độ phức tạp giảm tiệm cận $O(b^{d/2})$.
- *Phạm vi triển khai đã chốt:* Giữ đúng thiết kế dừng cứng tại `d = 0` (**chưa cài đặt `Quiescence Search`**; ghi nhận rõ là hạn chế và hướng phát triển).

#### 2.2.2. Kỹ thuật sắp xếp nước đi (Move Ordering) — 4 mức ưu tiên
1. **Hash Move / PV Move:** Nước tốt nhất lưu trong bảng chuyển vị (hoặc biến thể chính từ độ sâu trước).
2. **MVV-LVA:** Cho các nước bắt quân: $\text{Score}_{\text{MVV-LVA}} = 10 \times \text{Value(Victim)} - \text{Value(Aggressor)}$.
3. **Killer Moves:** Lưu tối đa 2 nước không bắt quân vừa gây cắt tỉa Beta tại cùng độ sâu (`ply`).
4. **History Heuristic:** Bảng hai chiều `History[from_square][to_square]` tích lũy tần suất gây cắt tỉa Beta.

#### 2.2.3. Tìm kiếm đào sâu lặp (Iterative Deepening)
Duyệt tuần tự $d = 1, 2, \dots, D_{\max}$ để: (1) kiểm soát thời gian ngắt mềm ($t_{\max}$), và (2) dùng kết quả tầng $d - 1$ lấp đầy TT, nâng cao hiệu quả cắt tỉa ở tầng $d$.

#### 2.2.4. Bảng chuyển vị (Transposition Table) và Zobrist Hashing 64-bit
- Sinh sẵn mảng số nguyên 64-bit `Z_table[piece][square]` (12 loại quân × 64 ô), khóa lượt đi, 4 quyền nhập thành và 8 cột bắt tốt qua đường.
- Cập nhật gia tăng $O(1)$ bằng phép XOR:
  $$Z_{\text{new}} = Z_{\text{old}} \oplus Z_{\text{table}}[\text{piece}][\text{from\_sq}] \oplus Z_{\text{table}}[\text{piece}][\text{to\_sq}] \ (\oplus\ Z_{\text{captured}})$$
- Ba cờ phân loại cận: `EXACT` ($\alpha < \text{score} < \beta$), `LOWERBOUND` ($\text{score} \ge \beta$), `UPPERBOUND` ($\text{score} \le \alpha$).

### 2.3. Học tăng cường TD-Leaf($\lambda$) và hàm đánh giá thế cờ

Hàm đánh giá tuyến tính kết hợp $\tanh$:

$$V(s; \omega) = \tanh\left(0.1 \cdot \omega^\top \varphi(s)\right)$$

Trong đó $\varphi(s) \in \mathbb{R}^{12}$ là vector 12 đặc trưng chiến thuật, $\omega \in \mathbb{R}^{12}$ là vector trọng số, và $r_T \in \{+1, -1, 0\}$ là kết quả cuối ván (góc nhìn cố định phe Trắng).

Với chuỗi nút lá biến thế chính $l_0, l_1, \dots, l_{T-1}$:
1. **Sai số thời sai:**
   $$d_t = V(l_{t+1}; \omega) - V(l_t; \omega) \quad (\forall t \in \{0, \dots, T-2\}), \qquad d_{T-1} = r_T - V(l_{T-1}; \omega)$$
2. **Sai số tích lũy ngược thời gian ($\gamma = 1.0$, $\lambda \in [0, 1]$):**
   $$e_t = \sum_{k=t}^{T-1} (\gamma \cdot \lambda)^{k-t} d_k$$
3. **Gradient tại nút lá $l_t$:**
   $$\nabla_\omega V(l_t; \omega) = \left(1 - V(l_t; \omega)^2\right) \cdot 0.1 \cdot \varphi(l_t)$$
4. **Cập nhật trọng số cuối ván (kèm phạt $L_2$, $\eta = 10^{-4}$):**
   $$\omega \leftarrow \omega \cdot (1 - \alpha \cdot \eta) + \alpha \sum_{t=0}^{T-1} e_t \nabla_\omega V(l_t; \omega)$$

---

## CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG

### 3.1. Phân tích yêu cầu

#### 3.1.1. Yêu cầu chức năng
- **Cấu hình và khởi tạo ván đấu so sánh (AI vs. AI):** Chọn cặp trọng số cho Trắng và Đen (mặc định $\omega_0$ chưa train vs. $\omega^*$ đã train, hỗ trợ đổi màu quân), thiết lập $d_{\max}$ và $t_{\max}$.
- **Huấn luyện tự đấu (Self-Play Training):** Vận hành vòng lặp tự đấu hàng loạt ván từ tập `data/openings.fen`, thu thập nút lá PV $l_t$, cập nhật trọng số và xuất `checkpoints/weights_trained.npy`.
- **Điều phối vòng lặp nước đi chuẩn FIDE:** Tự động luân phiên hai bên, kiểm tra nước hợp lệ và nhận diện kết thúc ván (chiếu bí, hết nước đi, hòa lặp 3 lần, luật 50 nước, thiếu quân chiếu hết).
- **Điều khiển mô phỏng & dữ liệu:** Nút **Start / Pause / Step / Reset**, thanh chỉnh tốc độ, nạp thế cờ **FEN** và xuất biên bản **PGN**.
- **Telemetry Dashboard đối chiếu song song:** Hiển thị sau mỗi nước đi cho cả Trắng và Đen: $V(s; \omega)$, `depth`, `nodes_visited`, `cutoffs`, `TT hit-rate %`, `elapsed_time_ms`.

#### 3.1.2. Yêu cầu phi chức năng
- Thời gian tính mỗi nước ở $d = 4\text{--}5$ không quá $2.5\text{ giây/nước}$ trên CPU thường; ở độ sâu huấn luyện ($d = 2\text{--}3$) đủ nhanh để chạy hàng trăm ván Self-Play.
- **Độc lập và công bằng thực nghiệm:** Cấp phát **hai bảng chuyển vị Zobrist riêng biệt (`TT_White` và `TT_Black`)** cùng dung lượng cố định ($2^{20}$ mục nhập) khi đấu đối chứng $\omega_0$ vs. $\omega^*$.
- Cấp phát tĩnh tránh rò rỉ bộ nhớ (*Memory Leak*).
- Module sinh nước đi vượt qua bộ kiểm thử **Perft** chuẩn quốc tế (`data/perft_suites.json`) và khớp oracle `python-chess` trong `tests/`.

#### 3.1.3. Phân tích Input / Output & Dataset đầu vào
- **Dataset đầu vào (`data/` — chạy offline):**
  - `data/perft_suites.json`: 6 thế cờ chuẩn (`startpos`, `Kiwipete`, *en passant*, nhập thành, phong cấp, tàn cuộc) kèm số nút chuẩn theo độ sâu 1–4.
  - `data/openings.fen`: 30–50 khai cuộc phổ biến ECO (2–4 nước đầu) giúp đa dạng hóa **Self-Play** và tránh lặp đúng 1 ván khi dùng `Argmax` tất định trong đấu đối chứng.
  - `data/bench_positions.fen`: 20–30 thế cờ khai/trung/tàn cuộc cố định để đo tốc độ tìm kiếm và Zobrist TT ở Chương 4.
- **Input:** Trạng thái bàn cờ (mảng 64 ô / FEN), cặp file trọng số (`weights_white.npy`, `weights_black.npy`), tham số tìm kiếm ($d_{\max}$, $t_{\max}$), siêu tham số RL ($\alpha, \lambda, \eta, M$).
- **Output:** Nước đi `best_move`, bộ chỉ số Telemetry cho từng bên, kết quả & biên bản PGN (`1-0`, `0-1`, `1/2-1/2`), tệp trọng số `weights_trained.npy`.

### 3.2. Kiến trúc tổng quan và Lưu đồ giải thuật tổng quan

```mermaid
flowchart TD
    UI["Tầng Giao diện & Điều khiển (Web UI / CLI): Bàn cờ 8x8, Cấu hình ω0 vs ω*, Start/Pause/Step/FEN, Telemetry đối chiếu"]
    CORE["Tầng Engine cốt lõi (board.py, movegen.py): Mảng 64 ô, Luật FIDE, Make/Unmake Move (Undo Stack)"]
    SEARCH["Tầng Tìm kiếm đối kháng tối ưu (search.py): Iterative Deepening & Timer, Negamax Alpha-Beta (dừng d=0), Move Ordering"]
    TT["Tầng Bảng chuyển vị (tt.py): Zobrist Hashing 64-bit, TT_White & TT_Black độc lập (2^20 mục/bảng, Depth-Preferred)"]
    RL["Tầng Đánh giá & TD-Leaf (features.py, td_leaf.py): φ(s) ∈ R^12, V(s; ω), Self-Play cập nhật ω (neo ω0, L2)"]

    UI -->|"(1) Cấu hình AI vs. AI / FEN"| CORE
    CORE -->|"(2) Trạng thái s & tập hành động A(s)"| SEARCH
    SEARCH <-->|"(3) Khóa Zobrist 64-bit & mục nhập TT"| TT
    SEARCH -->|"(4) Nút lá PV l_t & đánh giá V(l_t; ω)"| RL
```

*Hình 3.1: Kiến trúc tổng quan hệ thống chương trình cờ vua AI vs. AI và luồng luân chuyển dữ liệu.*

```mermaid
flowchart TD
    Start(["Bắt đầu"]) --> Init["Khởi tạo bàn cờ (FEN / openings.fen), nạp trọng số & bảng Zobrist 64-bit"]
    Init --> Mode{"Chọn chế độ vận hành?"}

    Mode -->|"Thi đấu đối chứng AI vs. AI"| M_Init["Nạp (ω_White, ω_Black), cấu hình (d_max, timeout) & TT_White, TT_Black riêng biệt"]
    M_Init --> M_Turn["Xác định tác tử tới lượt (Trắng: ω_White hoặc Đen: ω_Black)"]
    M_Turn --> M_ID["Chạy Iterative Deepening d = 1..d_max"]
    M_ID --> M_AB["Negamax Alpha-Beta + Move Ordering + TT theo phe (dừng cứng d = 0)"]
    M_AB --> M_Eval["Đánh giá nút lá: V(s; ω) = tanh(0.1 * ω^T * φ(s))"]
    M_Eval --> M_Apply["Chọn best_move, cập nhật bàn cờ & Telemetry 2 bên"]
    M_Apply --> M_End{"Ván đấu kết thúc?"}
    M_End -->|"Chưa"| M_Turn
    M_End -->|"Rồi"| M_Show["Hiển thị kết quả ván đấu & xuất PGN"] --> Stop(["Kết thúc"])

    Mode -->|"Huấn luyện Self-Play TD-Leaf(λ)"| T_Init["Chọn khai cuộc từ openings.fen & tạo History rỗng"]
    T_Init --> T_Step["Tại bước t: Tìm PV tới độ sâu d, lấy nút lá cuối l_t & V(l_t; ω)"]
    T_Step --> T_Apply["Thực thi nước đi & lưu (l_t, φ(l_t), V(l_t; ω)) (góc nhìn Trắng)"]
    T_Apply --> T_End{"Hết ván (T bước) & có r_T?"}
    T_End -->|"Chưa"| T_Step
    T_End -->|"Rồi"| T_TD["Tính ngược TD error d_t & sai số tích lũy e_t (γ, λ)"]
    T_TD --> T_Upd["Tính gradient ∇_ω V(l_t; ω) & cập nhật ω (neo ω0 = 1.00 & L2)"]
    T_Upd --> T_Clear["Xóa trắng (Clear) Bảng chuyển vị TT"]
    T_Clear --> T_Epoch{"Đủ số ván huấn luyện?"}
    T_Epoch -->|"Chưa"| T_Init
    T_Epoch -->|"Rồi"| T_Save["Lưu trọng số tối ưu ω* (weights_trained.npy)"] --> Stop
```

*Hình 3.2: Lưu đồ giải thuật tổng quan của hệ thống trong chế độ thi đấu so sánh AI vs. AI và huấn luyện Self-Play.*

### 3.3. Thiết kế Engine tìm kiếm và bảng chuyển vị Zobrist

#### 3.3.1. Biểu diễn bàn cờ và Ngăn xếp Hoàn tác (`Undo Stack`)
Áp dụng `Make Move / Unmake Move` (*In-Place Mutation*) trên mảng 64 phần tử (`0..63` tương ứng `a1..h8`) kết hợp đẩy/rút `UndoInfo` (quân bị bắt, quyền nhập thành, ô en passant, bộ đếm 50 nước, khóa Zobrist trước đó) với độ phức tạp $O(1)$.

#### 3.3.2. Thiết kế Bảng chuyển vị và các quy ước kỹ thuật bắt buộc
- **Mảng tĩnh kích thước cố định** $N = 2^{20} = 1{,}048{,}576$ mục nhập; chỉ số `index = zobrist_key & (N - 1)`.
- **Chính sách thay thế:** *Depth-Preferred Replacement* (ghi đè khi `depth_new >= depth_old`).
- **Quy ước `pv_tail` khi dùng TD-Leaf:** Khi triển khai bằng Python, mỗi mục nhập lõi giữ 5 trường (`zobrist_key`, `depth`, `score`, `best_move`, `flag` — tương đương cấu trúc 16 bytes gọn về mặt lý thuyết); ở chế độ **Self-Play TD-Leaf**, gắn thêm `pv_tail` (tuple các nước đi ngắn tới nút lá) để khi gặp `EXACT` TT Cutoff vẫn truy xuất đúng nút lá $l_t$.
- **Chuẩn hóa điểm chiếu bí (*Mate Score*) theo `ply`:** Lưu `score + ply` (hoặc `score - ply` khi âm) lúc ghi vào TT và hoàn nguyên lúc đọc ra TT để không sai khoảng cách nước chiếu hết.
- **Tránh lỗi hòa lặp 3 lần (Graph History Interaction):** Kiểm tra số lần xuất hiện khóa Zobrist trong lịch sử ván **trước** khi tra cứu TT, và **không ghi** giá trị hòa do lặp nước (phụ thuộc lịch sử đường đi) vào TT.

### 3.4. Thiết kế mô hình đánh giá thế cờ và thuật toán TD-Leaf($\lambda$)

#### Bảng 3.1: Chi tiết 12 thành phần trong vector đặc trưng $\varphi(s)$ và trọng số khởi tạo $\omega_0$

| Chỉ số | Tên đặc trưng | Mô tả toán học và cờ học (hiệu số Trắng – Đen) | Ý nghĩa chiến thuật | Trọng số $\omega_0$ |
| :-: | :--- | :--- | :--- | :-: |
| $\varphi_0$ | Chênh lệch Tốt (Pawn) | Số lượng Tốt Trắng − Tốt Đen | Cân bằng lực lượng cơ bản | `1.00` *(cố định)* |
| $\varphi_1$ | Chênh lệch Mã (Knight) | Số lượng Mã Trắng − Mã Đen | Quân nhẹ tác chiến cự ly trung bình | `3.05` |
| $\varphi_2$ | Chênh lệch Tượng (Bishop) | Số lượng Tượng Trắng − Tượng Đen | Quân nhẹ kiểm soát đường chéo mở | `3.30` |
| $\varphi_3$ | Chênh lệch Xe (Rook) | Số lượng Xe Trắng − Xe Đen | Quân nặng kiểm soát cột mở | `5.00` |
| $\varphi_4$ | Chênh lệch Hậu (Queen) | Số lượng Hậu Trắng − Hậu Đen | Quân cơ động và sát thương cao nhất | `9.00` |
| $\varphi_5$ | Ưu thế Cặp Tượng | $+1$ nếu Trắng có 2 Tượng; $-1$ nếu Đen có 2 Tượng; $0$ nếu cân bằng | Kiểm soát đồng thời hai màu ô | `0.45` |
| $\varphi_6$ | Kiểm soát Trung tâm | Chênh lệch số quân/Tốt chiếm đóng hoặc kiểm soát 4 ô `d4, e4, d5, e5` | Chiếm lĩnh không gian chiến lược | `0.35` |
| $\varphi_7$ | Phát triển Quân nhẹ | Chênh lệch số Mã và Tượng rời khỏi hàng cơ sở ở khai cuộc | Đưa lực lượng vào tham chiến sớm | `0.25` |
| $\varphi_8$ | Tốt thông (Passed Pawn) | Chênh lệch số Tốt không bị Tốt đối phương cản trên cùng cột hoặc cột kề | Tiềm năng phong cấp ở tàn cuộc | `0.50` |
| $\varphi_9$ | Tốt chồng (Doubled Pawn) | Chênh lệch số Tốt đứng trùng trên cùng một cột | Khiếm khuyết cấu trúc, hạn chế di động | `-0.30` |
| $\varphi_{10}$ | An toàn Vua (King Safety) | Chênh lệch mức độ hở Vua (Trắng – Đen): số ô che chắn quanh Vua bị hở + Vua đứng giữa bàn cờ khi chưa tàn cuộc | Nguy cơ bị tấn công và chiếu bí | `-0.40` |
| $\varphi_{11}$ | Độ linh hoạt (Mobility) | Chênh lệch tổng số nước đi hợp lệ khả dĩ giữa hai bên | Không gian xoay trở và áp lực chiến thuật | `0.10` |

#### Quy ước ổn định Self-Play
- Trong `Negamax`, điểm đánh giá trả về theo phe đang tới lượt; khi lưu bộ ba $(l_t, \varphi(l_t), V(l_t; \omega))$ vào `History`, **luôn quy đổi về góc nhìn cố định của bên Trắng** để tránh đảo dấu sai số $d_t$.
- Neo cố định $\omega_0 = 1.00$ và áp dụng phạt $L_2$ ($\eta = 10^{-4}$).
- **Xóa trắng (clear) bảng chuyển vị Zobrist** sau mỗi lần cập nhật $\omega$ cuối mỗi ván Self-Play.

### 3.5. Thiết kế giao diện ứng dụng

Giao diện Web cục bộ gồm 2 khu vực chính:
1. **Bàn cờ mô phỏng 8×8:** Hiển thị tọa độ chuẩn (`a–h`, `1–8`), tô sáng nước đi AI vừa thực hiện, cảnh báo viền đỏ khi Vua bị chiếu, nút đảo góc nhìn.
2. **Bảng điều khiển đối chứng & Telemetry:** (1) Cấu hình cặp trọng số Trắng/Đen ($\omega_0$ vs. $\omega^*$, đổi màu); (2) Điều khiển **Start / Pause / Step / Reset**, thanh tốc độ, nạp/xuất FEN & PGN; (3) Telemetry song song hai bên (`V(s; ω)`, `depth`, `nodes`, `cutoffs`, `TT hit-rate %`, `time ms`).

#### Bảng 3.2: Cấu hình tham số cho hai bản AI trong chế độ thi đấu đối chứng AI vs. AI

| Tiêu chí cấu hình | Bản AI cơ sở (Baseline – Chưa train) | Bản AI học tăng cường (TD-Leaf – Đã train) |
| :--- | :--- | :--- |
| **Vector trọng số ($\omega$)** | Trọng số khởi tạo cơ sở $\omega_0$ (`weights_init.npy`) | Trọng số tối ưu $\omega^*$ (`weights_trained.npy`) |
| **Độ sâu tìm kiếm ($d_{\max}$)** | $d = 4$ (hoặc $d = 5$) đồng nhất | $d = 4$ (hoặc $d = 5$) đồng nhất |
| **Quản trị thời gian ($t_{\max}$)** | Tối đa $2.5\text{ giây/nước}$ | Tối đa $2.5\text{ giây/nước}$ |
| **Bảng chuyển vị** | `TT_White` độc lập ($2^{20}$ mục) | `TT_Black` độc lập ($2^{20}$ mục) |
| **Kỹ thuật tối ưu tìm kiếm** | Alpha-Beta, ID, Move Ordering (dừng cứng `d = 0`) | Alpha-Beta, ID, Move Ordering (dừng cứng `d = 0`) |
| **Cơ chế chọn nước đi** | Tất định `Argmax` theo $V(s; \omega_0)$ | Tất định `Argmax` theo $V(s; \omega^*)$ |
| **Mục đích thử nghiệm** | Làm mốc so sánh (Baseline) | Kiểm thử hiệu quả học tăng cường TD-Leaf($\lambda$) |

### 3.6. Kiến trúc chi tiết và Lưu đồ giải thuật toàn bộ hệ thống

```mermaid
flowchart TD
    subgraph S1["1. TẦNG GIAO DIỆN & MÔ PHỎNG (UI / CLI)"]
        direction LR
        U1["Bàn cờ mô phỏng 8x8: Tô sáng nước đi AI, cảnh báo chiếu, đảo góc nhìn"]
        U2["Cấu hình AI vs. AI: Gán ω0 / ω* cho Trắng & Đen, đổi màu, d_max & timeout"]
        U3["Điều khiển: Start / Pause / Step / Reset, chỉnh tốc độ, nạp/xuất FEN & PGN"]
        U4["Telemetry 2 bên: So sánh song song depth, nodes, cutoffs, TT hit-rate, eval, ms"]
    end

    subgraph S2["2. TẦNG ENGINE CỐT LÕI (Core Rules)"]
        direction LR
        C1["board.py: Mảng 64 ô, lượt đi, quyền FIDE"]
        C2["movegen.py: Sinh nước đi hợp lệ chuẩn FIDE"]
        C3["Undo Stack: Đẩy/rút UndoInfo O(1)"]
    end

    subgraph S3["3. TẦNG TÌM KIẾM ĐỐI KHÁNG (search.py)"]
        direction LR
        E1["Iterative Deepening (d = 1..d_max & timeout)"]
        E2["Move Ordering: Hash -> MVV-LVA -> Killer -> History"]
        E3["Negamax Alpha-Beta (dừng cứng d = 0)"]
        E4["PV Collector: Bảo toàn nút lá l_t cho TD-Leaf"]
    end

    subgraph S4["4. TẦNG BẢNG CHUYỂN VỊ (tt.py)"]
        T1["Zobrist 64-bit (2^20 mục/bảng): TT_White & TT_Black độc lập; Depth-Preferred; chuẩn hóa Mate score & pv_tail"]
    end

    subgraph S5["5. TẦNG ĐÁNH GIÁ & TD-LEAF(λ)"]
        R1["features.py & td_leaf.py: φ(s) ∈ R^12 -> V(s; ω); d_t, e_t; neo ω0 = 1.00 & L2"]
        R2["checkpoints/: weights_init.npy (ω0) & weights_trained.npy (ω*)"]
        R1 --> R2
    end

    S1 -->|"(1) Cấu hình & FEN"| S2
    S2 -->|"(2) Trạng thái s & A(s)"| S3
    S3 <-->|"(3) Khóa Zobrist 64-bit"| S4
    S3 -->|"(4) Nút lá PV l_t"| S5
```

*Hình 3.3: Sơ đồ kiến trúc chi tiết toàn bộ hệ thống AI vs. AI và quan hệ liên tầng dữ liệu.*

```mermaid
flowchart TD
    B(["BẮT ĐẦU"]) --> Init["Khởi tạo bàn cờ 64 ô, bảng băm Zobrist 64-bit, nạp trọng số"]
    Init --> Mode{"LỰA CHỌN CHẾ ĐỘ CHẠY?"}

    Mode -->|"1. ĐỐI CHỨNG AI vs. AI (ω0 vs. ω*)"| M1["Nạp (ω_White, ω_Black), d_max, timeout & tạo TT_White, TT_Black riêng biệt"]
    M1 --> M_Ctrl{"Điều khiển (Start / Step / FEN)?"}
    M_Ctrl -->|"Nạp FEN mới"| M_FEN["Cập nhật bàn cờ theo FEN & reset lịch sử"] --> M_Ctrl
    M_Ctrl -->|"Sẵn sàng đi nước"| M_Turn["Chọn ω & bảng TT của bên tới lượt"]
    M_Turn --> M_ID["Iterative Deepening d = 1..d_max (theo dõi timeout)"]
    M_ID --> M_Rep{"Hòa lặp 3 lần (GHI)?"}
    M_Rep -->|"Có"| M_Draw["Trả về 0 (không ghi TT)"]
    M_Rep -->|"Không"| M_Base{"d == 0 hoặc kết thúc ván?"}
    M_Base -->|"Đúng"| M_Eval["Tính φ(s) ∈ R^12 & V(s; ω)"]
    M_Base -->|"Sai"| M_TT{"Trùng TT (key, depth >= d & cờ)?"}
    M_TT -->|"Có"| M_RetTT["Trả về tt.score (hoàn nguyên Mate score)"]
    M_TT -->|"Không"| M_Gen["Sinh A(s) & sắp xếp: Hash -> MVV-LVA -> Killer -> History"]
    M_Gen --> M_Loop["make_move -> -Negamax -> unmake_move; cắt Beta nếu α >= β"]
    M_Loop --> M_SaveTT["Ghi TT (Depth-Preferred) & trả best_score, best_move"]

    M_Draw --> M_DoneID{"Xong ID?"}
    M_Eval --> M_DoneID
    M_RetTT --> M_DoneID
    M_SaveTT --> M_DoneID
    M_DoneID -->|"Chưa (tăng d)"| M_ID
    M_DoneID -->|"Xong"| M_Exec["Đi best_move, cập nhật Telemetry 2 bên"]
    M_Exec --> M_End{"Kết thúc ván (FIDE)?"}
    M_End -->|"Chưa"| M_Ctrl
    M_End -->|"Rồi"| M_Res["Hiển thị kết quả & xuất PGN"] --> EndNode(["KẾT THÚC"])

    Mode -->|"2. HUẤN LUYỆN SELF-PLAY TD-LEAF(λ)"| T1["Chọn khai cuộc từ openings.fen & History = []"]
    T1 --> T2["Bước t: Negamax Alpha-Beta lấy PV & nút lá l_t (dùng pv_tail khi gặp TT Cutoff)"]
    T2 --> T3["Lưu (l_t, φ(l_t), V(l_t; ω)) góc nhìn Trắng & thực thi nước đi"]
    T3 --> T4{"Hết ván (T bước) với r_T?"}
    T4 -->|"Chưa (t+1)"| T2
    T4 -->|"Rồi"| T5["Tính d_t, e_t & gradient ∇_ω V(l_t; ω)"]
    T5 --> T6["Cập nhật ω (phạt L2, neo ω0 = 1.00)"]
    T6 --> T7["Xóa trắng (Clear) Bảng chuyển vị TT"]
    T7 --> T8{"Đủ số ván huấn luyện?"}
    T8 -->|"Chưa"| T1
    T8 -->|"Rồi"| T9["Lưu weights_trained.npy"] --> EndNode
```

*Hình 3.4: Lưu đồ giải thuật chi tiết toàn bộ quy trình đối chứng AI vs. AI và huấn luyện tự đấu TD-Leaf($\lambda$).*

---

## CHƯƠNG 4. TRIỂN KHAI VÀ THỰC NGHIỆM *(KẾ HOẠCH)*

1. **Kiểm thử tính đúng đắn:** Chạy `tests/test_perft_and_zobrist.py` xác nhận `board.py`/`movegen.py` khớp `data/perft_suites.json` + oracle `python-chess`, và khóa Zobrist XOR gia tăng khớp 100% băm lại toàn bàn.
2. **Thực nghiệm Trục 1 (Tìm kiếm & Zobrist):** Chạy `scripts/bench_search.py` trên `data/bench_positions.fen` so sánh 3 cấu hình (`Alpha-Beta thường` / `+ Move Ordering` / `Đầy đủ + Zobrist TT`) về số nút duyệt, số nhát cắt, TT hit-rate % và thời gian/nước.
3. **Thực nghiệm Trục 2 (TD-Leaf($\lambda$) & Đối chứng AI vs. AI):** Chạy `scripts/train.py` trên `data/openings.fen` sinh `weights_trained.npy`, vẽ **ma trận nhiệt 12 trọng số** thật ($\omega_0$ vs. $\omega^*$), và chạy `scripts/bench_match.py` đấu 60–100 ván đổi màu Trắng/Đen để lấy tỷ lệ Thắng – Hòa – Thua thực tế.

---

## TÀI LIỆU THAM KHẢO

1. Chaudhary, Adhikari & Chapagain (2026). *Empirical Comparison of Negamax with Alpha-Beta Pruning and Monte Carlo Tree Search for Mobile Chess AI on Flutter*.
2. O'Connor, Hoag, Goyette & Parker (2026). *Temporal-Difference Learning for Dragonchess*.
3. Plaat, A. (2024; bản gốc 1996). *RESEARCH RE: SEARCH & RE-SEARCH*.
4. Ruoss, A. et al. (2024). *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*.
5. Monroe, D. et al. (2026). *Chessformer: A Unified Architecture for Chess Modeling*. ICLR 2026.
