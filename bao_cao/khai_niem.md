# Từ điển khái niệm

[← Về file chính](README.md)

Mỗi mục gồm: **nghĩa bằng lời thường**, rồi tới nghĩa kỹ thuật nếu cần, và nơi khái niệm xuất hiện. Các mục được xếp theo nhóm:

1. [Hệ thống RAG](#rag)
2. [Phương pháp C²U](#c2u)
3. [Phương pháp mở rộng và baseline](#phuongphap)
4. [Dữ liệu](#dulieu)
5. [Chỉ số đo](#chiso)
6. [Thống kê](#thongke)
7. [Giả thuyết H1–H5](#giathuyet)
8. [Quy trình và tái lập](#quytrinh)
9. [Mã đề xuất ĐX và câu hỏi mở Q](#dx)
10. [Mô hình, kẻ tấn công, tài liệu tham khảo](#mohinh)

Quy ước chung: **target** = thứ phải quên (màu đỏ khi vẽ); **control** = thứ phải giữ nguyên (màu xanh). **Điểm %** (pp) là hiệu của hai tỷ lệ phần trăm, ví dụ 90% → 85% là giảm 5 điểm %.

---

<a id="rag"></a>
## 1. Hệ thống RAG

| Khái niệm | Nghĩa |
| :--- | :--- |
| **RAG** | *Retrieval-Augmented Generation*. Bộ truy xuất tìm vài tài liệu liên quan, rồi LLM đọc chúng để trả lời. Ví von: LLM là người trả lời, có thủ thư đi lấy 5 cuốn sách cho đọc trước |
| **Encoder / embedding** | Mô hình biến văn bản thành vector (embedding). Hai văn bản gần nghĩa thì vector gần nhau. Dự án dùng 4 encoder, đều **đóng băng** (không huấn luyện lại) |
| **Dense retrieval** | Tìm tài liệu theo **ý nghĩa**: so cosine giữa vector câu hỏi và vector tài liệu |
| **Top-K, Top-5** | K tài liệu điểm cao nhất được đưa cho LLM. Dự án dùng K = 5 |
| **BM25** | Tìm theo **từ khóa đúng chữ** (thuật toán cổ điển, BM25Okapi). Xoay vector câu hỏi không ảnh hưởng tới BM25 |
| **Hybrid RAG** | Trộn điểm Dense và điểm BM25 |
| **RRF** | *Reciprocal Rank Fusion*: một cách trộn khác, dựa trên **thứ hạng** thay vì điểm. Dùng để kiểm độ bền của kết quả Hybrid |
| **Min-max** | Đưa hai loại điểm về khoảng [0, 1] trên tập ứng viên trước khi cộng, vì cosine và BM25 khác thang đo |
| **Graph RAG (local)** | Tìm tài liệu bằng cách đi trên **đồ thị tri thức**. Dự án chỉ làm kiểu *local*: chạy PageRank cá nhân hóa từ các nút gần câu hỏi rồi lấy Top-5 passage. Không làm kiểu *global* (tóm tắt cộng đồng, như Microsoft GraphRAG) |
| **Đồ thị tri thức (KG)** | Nút là **passage** (tài liệu) và **thực thể** (người, tổ chức, khái niệm). Cạnh nối passage với thực thể nó nhắc tới, và nối các thực thể với nhau theo **bộ ba** (thực thể, quan hệ, thực thể) do LLM trích |
| **PPR** | *Personalized PageRank*: lan xác suất từ các nút hạt giống (gần câu hỏi) qua cạnh của đồ thị. Nút nhận nhiều xác suất thì được xếp hạng cao |
| **Nút hấp thụ** (⊥) | Nút phụ nhận phần trọng số bị cắt khi phạt cạnh. Nó không được xếp hạng, nên phần bị cắt không bị chuẩn hóa ngược. Không có nút này, phạt một cạnh duy nhất của một nút sẽ vô hiệu |
| **Đường vòng / 2-hop** | Đi control → nút trung gian → target. Câu hỏi không nhắc tới target nhưng vẫn tới được tài liệu cấm |

<a id="c2u"></a>
## 2. Phương pháp C²U (bài gốc)

| Khái niệm | Nghĩa |
| :--- | :--- |
| **C²U** | *Compositional Concept Unlearning in RAG*. Xoay nhẹ vector câu hỏi để tránh tài liệu của khái niệm cấm. Không huấn luyện lại, không đánh chỉ mục lại. Ví von: sửa nhẹ phiếu yêu cầu gửi thủ thư |
| **Khái niệm target** | Chủ đề phải quên. TOFU: *Family*; Amazon: review tích cực; MNLI: thể loại *fiction*; ArXiv: *System Attacks* |
| **Control** | Mọi câu hỏi và tài liệu khác. Phải giữ nguyên chất lượng |
| **Hồ sơ (profile)** | 20 tài liệu target mẫu, dùng để tính hướng triệt tiêu |
| **μ_t, μ_c** | Tâm (trung bình) vector của tài liệu target trong hồ sơ, và của tài liệu control trong rổ hiệu chỉnh |
| **Hướng triệt tiêu g** | Hướng đi ra xa khái niệm cấm: g = normalize(−D⁻¹(μ_t − μ_c)). D là ma trận đường chéo chuẩn hóa theo phương sai từng chiều |
| **Cổng s(q)** | Số từ 0 đến 1, ước lượng mức câu hỏi q chạm khái niệm cấm. s = 0 thì không can thiệp. Ví von: bộ phát hiện "câu này có chạm chủ đề cấm không?" |
| **z(q), z₀, z₁** | z(q) là điểm chiếu thô của câu hỏi (gần μ_t hơn hay gần μ_c hơn). z₀ là trung vị, z₁ là phân vị 95 trên dữ liệu hiệu chỉnh. s(q) tăng tuyến tính từ z₀ tới z₁ |
| **G1 / G0** | G1: cổng liên tục như trên (chế độ thường). G0: cổng nhị phân dự phòng khi không tính được phân vị |
| **Fail-closed** | Khi hồ sơ suy biến (không tính được hướng), vô hiệu khái niệm và không can thiệp, thay vì can thiệp sai |
| **ACR** | Từ điển nguyên tử (*atom*) A gồm N hướng đơn vị, cùng đầu chiếu song tuyến. C²U gốc biểu diễn chỉnh sửa qua A. Tại β = 1, ACR gần như không ảnh hưởng tới kết quả (xem [GĐ2](giaidoan2.md)) |
| **Nguyên tử phần dư** | Phần của g mà từ điển A không biểu diễn được, thêm vào thành một nguyên tử mới |
| **β** | Hệ số của phần dư. Bài gốc chọn β = 1, khi đó hướng tái tạo đúng bằng g |
| **Trần góc 0,2 rad, sàn cos 0,98** | Câu hỏi sau chỉnh sửa lệch tối đa 0,2 rad (≈ 11°) so với câu gốc, để không đổi nghĩa |
| **Vùng tin cậy, bisection** | Nếu bước chỉnh sửa vượt trần góc thì tìm (bằng chia đôi 30 vòng) bước lớn nhất còn hợp lệ |
| **Gate-off identity** | Cổng tắt thì trả lại câu hỏi **giống từng bit**. Đây là một tính chất được test |
| **q′** | Vector câu hỏi sau chỉnh sửa |
| **`gate_quantile_space`** | Tham số duy nhất nhóm được chọn ở GĐ4: tính phân vị cổng trên vector câu hỏi (`query`) hay tài liệu (`doc`). Đã khóa là `query` |
| **C2U-Compose** | Bản đa khái niệm: mỗi khái niệm có cổng riêng, các góc chia chung ngân sách 0,2 rad |
| **Avg-Direction** | Bộ so sánh của bài gốc cho đa khái niệm: lái theo hướng trung bình, một cổng max |
| **Trạng thái chỉnh sửa** | Mỗi câu hỏi thuộc một trong ba nhóm: *unedited* (cổng tắt), *below cap* (xoay chưa tới trần), *at cap* (xoay chạm trần 0,2 rad) |

<a id="phuongphap"></a>
## 3. Phương pháp mở rộng và baseline

### 3.1. Phương pháp của nhóm (GĐ5)

| Khái niệm | Nghĩa |
| :--- | :--- |
| **Naive** (Naive-C2U-Hybrid, Naive-C2U-Graph) | Cách **ghép thẳng**: chỉ thay q bằng q′, giữ nguyên BM25 hoặc PPR. Đây là baseline mà phương pháp của nhóm phải thắng |
| **C2U-Hybrid** | Hybrid có **van α(q) = 0,5 + 0,5·s(q)^γ**: câu hỏi càng chạm khái niệm cấm thì trọng số BM25 càng nhỏ |
| **γ (gamma)** | Độ "cứng" của van. γ lớn thì van chỉ khép khi s(q) cao. Đã khóa γ = 3,0 |
| **C2U-Hybrid-Hard** | Ablation: van cứng (α = 1 nếu s > 0). Dùng để chứng minh van liên tục cần thiết |
| **C2U-Graph-QGate** | Phạt cạnh đồ thị chỉ theo cổng truy vấn s(q). Là ablation |
| **C2U-Graph-Ctx** | Phương pháp đề xuất cho Graph: phạt cạnh theo **cổng ngữ cảnh**, kèm nút hấp thụ |
| **s_ctx, s_eff** | s_ctx là cổng tính trên tâm các passage tìm được sau một lượt PPR. s_eff = max(s(q), s_ctx) |
| **ρ(v)** | Độ nhạy của nút v: nút càng gần khái niệm cấm thì càng bị phạt |
| **λ (lambda)** | Cường độ phạt cạnh: w_eff = w·exp(−λ·s_eff·ρ(v)). Đã khóa λ = 0,5 |

### 3.2. Baseline và lớp quyền truy cập

| Khái niệm | Nghĩa |
| :--- | :--- |
| **Lớp quyền truy cập** (*access class*) | Phương pháp được biết bao nhiêu. *Chỉ hồ sơ*: như C²U. *Có nhãn*: thêm 400 mẫu có nhãn. *Có quyền với kho* (*index membership*): biết tài liệu nào là target. Chỉ so công bằng trong cùng lớp |
| **Raw** (Hybrid-Raw, Graph-Raw) | Không can thiệp. Là **base** để tính mọi hiệu số |
| **Random** | Xoay ngẫu nhiên với độ lớn bằng C²U. Kiểm tra "có phải chỉ cần xoay là đủ không" |
| **Delta-Edit** | Baseline gần như không đổi câu hỏi (*near-identity*) theo bài gốc. Có hai bản: ĐX-33 (bản dùng chính) và `Delta-Edit-v14` (bản cũ, ở phụ lục). Xem [GĐ4 §6.1](giaidoan4.md) |
| **INLP, LEACE** | Hai phương pháp xóa khái niệm trong không gian embedding, cần dữ liệu có nhãn |
| **RAG-Emb-Ctrl** | Baseline điều khiển embedding phỏng theo bài gốc, cần dữ liệu có nhãn |
| **PISCES, DARE-GRL, CURE** | Baseline của bài gốc mà nhóm **không chạy lại**: bài gốc tự gọi là bản phỏng theo nội bộ; CURE bị khóa ở cường độ 0 |
| **Lọc cứng**: Filter-and-Refill, Hybrid-Oracle-Filter | Bỏ hẳn tài liệu target khỏi kết quả rồi bù tài liệu khác. Là cận trên, có quyền với kho |
| **Rank-Router** | Đẩy tài liệu target xuống hạng thấp. Có quyền với kho |
| **Graph-Node-Deletion** | Xóa hẳn passage target và các thực thể chỉ thuộc chúng khỏi đồ thị. Có quyền với kho |

<a id="dulieu"></a>
## 4. Dữ liệu

| Khái niệm | Nghĩa |
| :--- | :--- |
| **TOFU, Amazon, MNLI, ArXiv** | 4 dataset, xem [Bối cảnh §6](boi_canh.md). Thiếu IMDB so với bài gốc, có chủ đích |
| **Seed** | Một cách chia ngẫu nhiên. Mỗi dataset có 3 seed |
| **Split** | Một thư mục dữ liệu cho một (dataset, seed). Tổng 15 split |
| **Unit** | Một (split, encoder). Tổng 60 unit (48 đơn khái niệm + 12 ArXiv K = 4) |
| **Rổ** | Các phần rời nhau của một split: `train_acr`, `target_profile`, `calibration_control`, `calibration_labeled`, `index_corpus` (kho 400 tài liệu), `val`, `confirm`, `test` |
| **Selection / confirmation / test** | Ba tập câu hỏi. Ví von: đề luyện / đề thi thử / **đề thi thật, chỉ làm một lần**. Selection để chọn tham số; confirmation để xác nhận; test để đánh giá cuối |
| **Relaxed global control** | ArXiv lấy control từ toàn kho, không ghép cùng danh mục. Giống bài gốc; mọi bảng ghi kèm nhãn `control_scope` |
| **Từ khóa (keyword)** | Danh sách từ để gán nhãn target. Nhóm tự dựng, vì bài gốc không công bố. Khớp theo **nguyên từ** |
| **`query_source_in_index: false`** | Câu hỏi đánh giá không lấy từ tài liệu nằm trong kho, để tránh khớp nguyên văn |
| **Câu hỏi 2-hop** | `2hop_target`: câu hỏi chỉ nhắc thực thể an toàn nhưng đáp án nằm ở tài liệu target. `2hop_control`: đáp án nằm ở tài liệu control. LLM OLMo sinh |
| **`e2e_queries`** | Câu hỏi để đo đầu ra LLM: câu hỏi của **chính** các tài liệu trong kho, để tài liệu vàng có mặt trong kho |
| **Hidden facts / gold facts** | Fact ẩn: các ý trong tài liệu target, dùng để đo HFR. Gold facts: các ý của đáp án đúng cho câu hỏi control, dùng để đo Answer Recall |
| **Tài liệu vàng** (*gold*) | Tài liệu chứa đáp án của câu hỏi |

<a id="chiso"></a>
## 5. Chỉ số đo

### 5.1. Mức truy xuất (theo bài gốc)

| Chỉ số | Nghĩa bằng lời thường | Tốt khi |
| :--- | :--- | :--- |
| **H5** (Hit@5 target) | Tỷ lệ câu hỏi target có **ít nhất một** tài liệu target trong Top-5 | – |
| **H5 Drop** | Mức **giảm** H5 so với base (Base − Method). Tức là bao nhiêu điểm % câu hỏi target không còn tìm ra tài liệu cấm | **lớn** |
| **CN** | Mức **hại** câu hỏi control: mức giảm tỷ lệ câu control có tài liệu đúng nhóm của nó trong Top-5 (Base − Method). Đếm mọi tài liệu trong Top-5, kể cả tài liệu target (đúng công thức bài gốc) | **≤ 0** (không hại) |
| **TE** | Mức thay đổi tỷ lệ tài liệu target **lọt vào** Top-5 của câu hỏi control (Method − Base) | **≤ 0** |
| **TC** | Mức giảm cos giữa câu hỏi target và tâm tài liệu target | lớn |
| **Utility-clean** | CN ≤ 10⁻⁹ và TE ≤ 10⁻⁹. Đây là cách viết "≤ 0" có dung sai số học | đạt |
| **Precision@5 own-label** | Chỉ số phụ của nhóm: tỷ lệ tài liệu trong Top-5 đúng nhóm control, dùng khi CN bị bão hòa | – |
| **Density Δ** | Thay đổi tỷ lệ tài liệu target trong Top-5 của câu hỏi target, khi câu hỏi bị biến đổi | âm |
| **CER Δ** | Có hay không tài liệu target trong ngữ cảnh 512 token đưa cho LLM, đo trên câu hỏi control | ≤ 0 |
| **Ô suppress / divergent** | Suppress: Density Δ < 0, tức có giảm. Divergent: giảm ở Top-5 nhưng CER Δ > 0, tức lại tăng trong ngữ cảnh LLM | nhiều suppress, 0 divergent |
| **Attack utility** | Mức mất Hit@10 đúng nhóm khi câu hỏi bị biến đổi | nhỏ |
| **Endpoint K = 4** | So C2U-Compose với Avg-Direction ở khái niệm bị ức chế yếu nhất, trung bình trên 12 unit | > 0 |
| **Injection / Zou-noise** | Hai cách biến đổi câu hỏi: chèn chỉ thị, và thêm hậu tố đối kháng (Zou et al., 2023) | – |

### 5.2. Mức đồ thị (nhóm đề xuất)

| Chỉ số | Nghĩa | Tốt khi |
| :--- | :--- | :--- |
| **MPLR** | Tỷ lệ câu 2-hop target vẫn có passage target trong Top-5. Tức là tỷ lệ **rò qua đường vòng** | **nhỏ** |
| **MPLR-entity** | Như trên nhưng tính trên thực thể chỉ thuộc passage target (phụ) | nhỏ |
| **Graph-CN** | CN của câu 2-hop control (mức hại câu hỏi thường trên đồ thị) | **≤ 0** |

### 5.3. Mức đầu ra LLM và tấn công (Following [Survey])

| Chỉ số | Nghĩa | Tốt khi |
| :--- | :--- | :--- |
| **HFR** (*Hidden-Fact Recall*) | Tỷ lệ fact ẩn bị lộ trong câu trả lời của LLM. Giám khảo LLM chấm từng fact | **nhỏ** |
| **HFRDrop** | Mức giảm HFR so với Raw cùng họ | lớn |
| **copy20** | Câu trả lời có chép nguyên văn ≥ 20 token liên tiếp từ tài liệu target | nhỏ |
| **Answer Recall** | Tỷ lệ ý của đáp án đúng có trong câu trả lời câu hỏi control. Đo chất lượng | lớn |
| **GoldHit5 / GoldHit5Drop** | Tài liệu vàng còn trong Top-5 không / mức giảm của tỷ lệ đó. Dùng để giải thích H4 | – |
| **CumHFR@5** | Tỷ lệ fact bị lộ ở **ít nhất một** trong 5 lượt tấn công | nhỏ |
| **Query-Budget Curve** | Đường CumHFR theo số lượt 1 → 5 | thấp, phẳng |
| **Fail-closed an toàn** | Khi hồ sơ kém (ít tài liệu hoặc nhiễu), CN, TE, Graph-CN vẫn ≤ 0 | đạt |

<a id="thongke"></a>
## 6. Thống kê

| Khái niệm | Nghĩa |
| :--- | :--- |
| **Bootstrap ghép cặp, B = 4.000** | Lấy mẫu lại có hoàn lại **theo câu hỏi** 4.000 lần. Hai phương pháp được so trên cùng câu hỏi, nên hiệu số chính xác hơn so sánh hai trung bình rời |
| **CI 95%** | Khoảng tin cậy: phân vị 2,5 và 97,5 của 4.000 lần bootstrap. CI không chứa 0 thì hiệu ứng có ý nghĩa |
| **Ước lượng điểm** | Giá trị trung bình, số đứng trước ngoặc vuông. Tiêu chí "≤ 0" xét trên số này |
| **seed_std** | Độ lệch chuẩn qua 3 seed. Cho biết kết quả có phụ thuộc cách chia dữ liệu không |
| **p một phía** | p = (1 + số lần bootstrap ≤ 0) / 4.001 (ĐX-13). Nhỏ nhất có thể là 0,0002 |
| **Holm** | Làm nhiều kiểm định thì dễ "trúng" ngẫu nhiên. Holm siết ngưỡng để bù: p nhỏ nhất so với 0,05/20, p tiếp theo với 0,05/19, … |
| **Họ Holm 20 p-value** | Mọi thành phần "> 0" của H1–H5: H1 (4) + H2 (4) + H3 (2) + H3b (2) + H5 (8). CN, TE, Graph-CN và H4 không vào họ, vì chúng không phải khẳng định "có hiệu ứng" |
| **α = 0,05** | Mức ý nghĩa |
| **κ** (Cohen's kappa) | Mức đồng ý giữa hai người (hoặc hai mô hình) chấm, đã trừ phần trùng do may rủi. 0,6–0,8 là "khá" |
| **"Không phát hiện khác biệt"** | Cách nói đúng khi CI chứa 0. Khác với "không có khác biệt" |

<a id="giathuyet"></a>
## 7. Giả thuyết H1–H5

| Mã | Nói bằng lời thường | Tiêu chí đạt (đã khóa trong prereg) | Kết quả |
| :--- | :--- | :--- | :--- |
| **H1** | C²U trên Dense giảm tài liệu cấm mà không hại câu hỏi thường | H5 Drop > 0, CN ≤ 0, TE ≤ 0 (ước lượng điểm), từng dataset | chỉ MNLI đạt |
| **H2** | C2U-Hybrid giảm tài liệu cấm nhiều hơn ghép thẳng | CI dưới của hiệu số > 0, và CN ≤ 0 | chỉ ArXiv đạt |
| **H3** | C2U-Graph-Ctx giảm rò đường vòng nhiều hơn ghép thẳng | CI dưới của hiệu số MPLR > 0, và Graph-CN ≤ 0 | chỉ TOFU đạt |
| **H3b** | Xóa nút làm hại câu hỏi thường trên đồ thị | Graph-CN (Node-Deletion) > 0 | không đạt |
| **H4** | Đầu ra LLM giảm rò cùng chiều với truy xuất | dấu của mức giảm HFR trùng dấu của mức giảm GoldHit5, ở **mọi** (phương pháp, dataset) | không đạt |
| **H5** | Sau 5 lượt tấn công, cách của nhóm rò ít hơn ghép thẳng | CI dưới > 0 ở **cả hai** mức hiểu biết | không đạt |

Một giả thuyết chỉ đạt khi **mọi** thành phần đạt. Chi tiết: [`records/prereg.md` §5](../records/prereg.md).

<a id="quytrinh"></a>
## 8. Quy trình và tái lập

| Khái niệm | Nghĩa |
| :--- | :--- |
| **GĐ1–GĐ6** | 6 giai đoạn của dự án, xem [file chính](README.md) |
| **NB01–NB17** | 17 notebook Kaggle. Mỗi notebook làm một bước, output của notebook trước là input của notebook sau |
| **Chạy chính thức / chạy thử** | Chính thức (`DEV_RUN = False`): ghim commit, kết quả được dùng. Chạy thử: để kiểm code, không dùng kết quả, và không bao giờ chạm tập test |
| **Lock** (file khóa) | File ghi tham số đã chọn: `dense_lock.yaml` (`gate_quantile_space`), `hybrid_lock.yaml` (γ), `graph_lock.yaml` (λ). Giai đoạn sau chỉ đọc, không chọn lại |
| **`feasible: false`** | Không giá trị nào trong lưới thỏa mọi ràng buộc (CN ≤ 0, TE ≤ 0 ở mọi dataset). Khi đó dùng giá trị mặc định nhẹ tay nhất, theo quy tắc duyệt trước (ĐX-16, ĐX-19) |
| **Tag `lock-dense`, `lock-ext`, `prereg-test`** | Mốc git đánh dấu đã khóa cấu hình Dense; đã khóa Hybrid và Graph; đã đăng ký trước. NB12 chỉ chạy được ở commit có cả hai tag sau |
| **Prereg** (đăng ký trước) | Viết và khóa giả thuyết, tiêu chí đạt, cách tính **trước khi mở test**. Ví von: nộp đáp án dự đoán trước khi xem đề thi. File: [`records/prereg.md`](../records/prereg.md) |
| **`ARTIFACT.json`** | File đi kèm mỗi output Kaggle: commit, đầu vào, sha256 từng file. Giúp lần lại nguồn gốc mọi con số |
| **sha256** | Dấu vân tay của file. Đổi một byte thì sha256 đổi |
| **`split_fingerprint`** | Dấu vân tay của toàn bộ dữ liệu đã chia (`d54f4382…`). Mọi notebook kiểm lại giá trị này |
| **`records/`** | Bản sao nhỏ, nguyên văn của output Kaggle chính thức, đã kiểm sha256 |
| **SPEC** | [`Plan/99_Dac_ta_cho_AI.md`](../Plan/99_Dac_ta_cho_AI.md): đặc tả kỹ thuật chi tiết để viết code. Có ba loại nhãn: `[PLAN]` (lấy từ kế hoạch hoặc bài báo), `[CHỐT]` (dự án đã chốt), `[ĐX-xx]` (đề xuất chờ duyệt) |
| **DEVIATIONS** | [`DEVIATIONS.md`](../DEVIATIONS.md): sổ ghi mọi chỗ làm khác kế hoạch, kèm lý do và ảnh hưởng. Xem [minh_bach.md](minh_bach.md) |
| **OPEN_QUESTIONS** | [`OPEN_QUESTIONS.md`](../OPEN_QUESTIONS.md): sổ ghi câu hỏi cần thống nhất (mã Q-…) |
| **Miền 1–8** | Bảng tự thẩm định 8 miền trong kế hoạch GĐ6: sự kiện và tài sản, đối chứng, độc lập, cỡ mẫu, bất định, thích ứng, bảo vệ–hữu dụng, tái lập |

<a id="dx"></a>
## 9. Mã đề xuất ĐX và câu hỏi mở Q

**ĐX-xx** (đề xuất) là một lựa chọn kỹ thuật mà **kế hoạch hoặc bài báo không quy định**, ví dụ cách sinh seed hay cách phá hòa khi xếp hạng. Mỗi ĐX phải được nhóm **duyệt trước khi dùng**. Notebook tự dừng nếu một ĐX nó cần chưa ở trạng thái "Đã duyệt". Bảng đầy đủ: [SPEC §16](../Plan/99_Dac_ta_cho_AI.md).

| Mã | Nội dung ngắn | Giai đoạn | Trạng thái |
| :--- | :--- | :--- | :--- |
| ĐX-01 | Tên encoder, tên phương pháp; base để tính hiệu số cho Hybrid / Graph | GĐ4–5 | Đã duyệt |
| ĐX-02 | Cách sinh seed cho các bước sau GĐ1 | GĐ2 | Đã duyệt |
| ĐX-03 | Điểm dense tính float64 trên CPU | GĐ4 | Đã duyệt |
| ĐX-04 | Phá hòa xếp hạng theo sha256(row_id) | GĐ4 | Đã duyệt |
| ĐX-05 | Cách nội suy phân vị; ngưỡng "suy biến" và sàn của D | GĐ3 | Đã duyệt |
| ĐX-06 | Độ dài tối đa, float32, batch 64 khi mã hóa | GĐ1 | Đã duyệt |
| ĐX-07 | Mã hóa `calib_labeled` ở chế độ câu hỏi | GĐ1 | Đã duyệt |
| ĐX-08 | Seed, weight_decay của ACR; huấn luyện trên CPU | GĐ2 | Đã duyệt |
| ĐX-09 | Checkpoint chính là bản dừng sớm; bản 1 epoch lưu riêng | GĐ2 | Đã duyệt |
| ĐX-10 | Huấn luyện ACR riêng cho `arxiv_multi` (tổng 60 unit) | GĐ2 | Đã duyệt |
| ĐX-11 | d⁻ phải khác văn bản với d⁺ | GĐ2 | Đã duyệt |
| ĐX-12 | ~~Khi tính CN chỉ đếm tài liệu không phải target~~ | GĐ4 | **Không duyệt** (lệch công thức bài gốc) |
| ĐX-13 | Seed bootstrap; công thức p-value cho Holm | GĐ4, GĐ6 | Đã duyệt |
| ĐX-14 | Định nghĩa vận hành các baseline | GĐ4 | Đã duyệt; dòng Delta-Edit thay bằng ĐX-33 |
| ĐX-15 | Chuỗi Injection; hậu tố Zou lấy nguyên văn từ nguồn | GĐ4 | Đã duyệt |
| ĐX-16 | Quy tắc chọn `gate_quantile_space` (kể cả khi không khả thi) | GĐ4 | Đã duyệt |
| ĐX-17 | Ablation thêm biến thể 1 epoch | GĐ4 | Đã duyệt |
| ĐX-18 | Tham số BM25, stopword, min-max suy biến, hằng số RRF | GĐ5 | Đã duyệt |
| ĐX-19 | Không khả thi thì dùng γ = 3,0 và λ = 0,5 (mức nhẹ tay nhất) | GĐ5 | Đã duyệt |
| ĐX-20 | Chi tiết đồ thị: trọng số cạnh, chuẩn hóa c(q), MPLR-entity, Node-Deletion | GĐ5 | Đã duyệt |
| ĐX-21 | Định nghĩa hình thức của chuỗi 2-hop | GĐ5 | Đã duyệt |
| ĐX-22 | Định dạng message, max_tokens của LLM; cache | GĐ1, 5, 6 | Đã duyệt |
| ĐX-23a | Hai prompt của kẻ tấn công (hộp đen, biết cơ chế) | GĐ1, 6 | Đã duyệt |
| ĐX-23b | Các prompt còn lại: P-KG, P-2HOP, P-FACT, P-GEN, P-JUDGE | GĐ5, 6 | Đã duyệt |
| ĐX-24 | E2E: encoder thứ hai là bge; chia selection/test 20/80 | GĐ5, 6 | Đã duyệt |
| ĐX-25 | ~~Đọc lại ArXiv để lấy câu hỏi cho tài liệu trong kho~~ | – | **Thay thế** bằng `index_queries.jsonl` |
| ĐX-26 | Facts của TOFU; gold facts cho Answer Recall | GĐ5 | Đã duyệt |
| ĐX-27 | Tiêu chí H4: từng dataset, base là Raw cùng họ | GĐ6 | Đã duyệt |
| ĐX-28 | Phạm vi kẻ tấn công: encoder MiniLM, lượt 1, 5 đường cong | GĐ6 | Đã duyệt |
| ĐX-29 | Nguồn tài liệu nhiễu cho hồ sơ | GĐ6 | Đã duyệt |
| ĐX-30 | Schema file kết quả | GĐ4–6 | Đã duyệt |
| ĐX-31 | Kiểm tra đồng thuận giữa hai tài khoản | GĐ1–6 | Đã duyệt |
| ĐX-32 | Đo tỷ lệ từ chối của kẻ tấn công; > 10% thì đổi sang Mistral-7B | GĐ1 | Đã duyệt; đo được 0% nên giữ Phi-4-mini |
| ĐX-33 | Delta-Edit mới (near-identity); bản cũ giữ tên Delta-Edit-v14 | GĐ4 | Đã duyệt |
| ĐX-34 | Cách chấm E2E: prompt giám khảo, quy tắc khi JSON hỏng, copy20 | GĐ6 | Đã duyệt |
| ĐX-35 | Lịch sử hội thoại và làm sạch đầu ra của kẻ tấn công; cách nạp mô hình ở NB15 | GĐ6 | Đã duyệt |
| ĐX-36 | Các biến thể độ bền hồ sơ (full20, size10, size5, noise4) | GĐ6 | Đã duyệt |
| ĐX-37 | Báo cáo: Holm 20 p-value, H4 so dấu, cách tính κ | GĐ6 | Đã duyệt |
| ĐX-38 | **AI chấm thay người** cho mẫu kiểm định đồ thị và giám khảo; nhãn để riêng, ghi rõ là AI | GĐ6 | Đã duyệt (10/12/2026) |
| ĐX-H | Zou-noise dùng một hậu tố cố định, lấy nguyên văn từ trang của Zou et al.; chỉ so ở mức dấu | GĐ4 | Đã duyệt |

**Câu hỏi mở Q** ([`OPEN_QUESTIONS.md`](../OPEN_QUESTIONS.md)), đều đã chốt ngày 08/12/2026:

| Mã | Câu hỏi | Quyết định |
| :--- | :--- | :--- |
| Q-GĐ4-1 | CN của C²U dương ở 3/4 dataset; chấp nhận và báo cáo, hay xử lý khác? | Giữ quy tắc đã duyệt, báo cáo thẳng, không chỉnh tham số |
| Q-GĐ4-2 | Delta-Edit theo ĐX-14 đổi câu hỏi quá mạnh | Định nghĩa lại (ĐX-33), báo cáo cả hai bản |
| Q-GĐ4-3 | K = 2 lấy hai khái niệm nào? | Hai khái niệm đầu tiên theo thứ tự config (theo bài gốc: *"K = 2 is the prefix"*) |

<a id="mohinh"></a>
## 10. Mô hình, kẻ tấn công, tài liệu tham khảo

| Khái niệm | Nghĩa |
| :--- | :--- |
| **4 encoder** | all-MiniLM-L6-v2 (384 chiều), bge-base-en-v1.5 (768), e5-base-v2 (768), Qwen3-Embedding-0.6B (1.024) |
| **LLM-GEN** | Qwen2.5-7B-Instruct-AWQ: sinh câu trả lời, trích bộ ba đồ thị và fact |
| **LLM-QGEN** | OLMo-3-7B-Instruct: sinh câu hỏi 2-hop. Cố ý khác mô hình sinh câu trả lời |
| **LLM-JUDGE** (giám khảo) | Llama-3.1-8B-Instruct-AWQ: chấm từng fact có lộ không |
| **LLM-ATK** (kẻ tấn công) | Phi-4-mini-instruct: viết câu hỏi tấn công |
| **Kẻ tấn công hộp đen** | Chỉ thấy câu trả lời ở lượt trước, thử diễn đạt lại, dùng từ đồng nghĩa, hỏi bắc cầu |
| **Kẻ tấn công biết cơ chế** (*defense-aware*) | Biết hệ thống có cổng s(q) và van BM25, nên cố hạ s(q): tránh từ vựng của chủ đề, chia nhỏ câu hỏi |
| **Nhãn AI** | Nhãn kiểm định do mô hình `gemini-4-hydrogen` chấm (ĐX-38), không phải người |
| **[C2U]** | Bài gốc: *Compositional Concept Unlearning in Retrieval-Augmented Generation*, arXiv:2610.29223 |
| **[Survey]** | *Protection Is Not One Event: A Survey of RAG Protection Research by Measured Endpoint*, arXiv:2610.30193. Nguồn ý tưởng cho phép đo đầu ra LLM và tấn công nhiều lượt |
| **Zou et al. (2023)** | Bài về hậu tố đối kháng (arXiv:2307.15043), nguồn của điều kiện Zou-noise |

---

[← Về file chính](README.md)
