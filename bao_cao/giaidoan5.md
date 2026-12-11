# Giai đoạn 5: Mở rộng C²U sang Hybrid RAG và Graph RAG, khóa cấu hình

[← Giai đoạn 4](giaidoan4.md) · [Về file chính](README.md) · [Giai đoạn 6 →](giaidoan6.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Đây là **phần đóng góp mới** của dự án. Nhóm chỉ ra rằng ghép thẳng C²U vào Hybrid hoặc Graph (bản "Naive") vẫn bị rò qua hai kênh: từ khóa (BM25) và đường vòng trên đồ thị. Nhóm đề xuất hai phương pháp chặn hai kênh đó: **C2U-Hybrid** (van điều tiết trọng số BM25 theo cổng s(q)) và **C2U-Graph-Ctx** (phạt cạnh PageRank theo cổng ngữ cảnh, kèm nút hấp thụ). Giai đoạn này cũng dựng đồ thị tri thức bằng LLM, sinh câu hỏi 2-hop, chuẩn bị dữ liệu E2E cho GĐ6, rồi khóa γ và λ bằng tag `lock-ext`.
> **Kết quả (confirmation):** C2U-Hybrid hơn Naive ở 3/4 dataset. C2U-Graph-Ctx giảm rò đường vòng khoảng 18 điểm % so với Naive. CN vẫn dương nhỏ, giống GĐ4. **Đánh giá: khả quan ở mức truy xuất, có điểm yếu về dữ liệu 2-hop.**

| | |
| :--- | :--- |
| Notebook | NB08 `c2u-08-kg-llm` (GPU, khoảng 50 phút), NB09 `c2u-09-encode-ext` (GPU, khoảng 3 phút), NB10 `c2u-10-hybrid` (CPU, khoảng 5,5 phút), NB11 `c2u-11-graph` (CPU, khoảng 46 phút) |
| Chạy chính thức | 08–09/12/2026. NB08, NB09 ở `ecc764c`; NB10 ở `5553849`; NB11 ở `ec22024`. Tag `lock-ext` |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_5.md`](../Plan/Plan_trien_khai_giai_doan_5.md) |
| Bản lưu kết quả | [`records/nb08_kg/`](../records/nb08_kg/README.md), [`records/nb09_emb_ext/`](../records/nb09_emb_ext/README.md), [`records/nb10_hybrid/`](../records/nb10_hybrid/README.md), [`records/nb11_graph/`](../records/nb11_graph/README.md) |
| Code | `src/llm_runner.py`, `src/build_kg.py`, `src/build_e2e_data.py`, `src/hybrid_retriever.py`, `src/graph_retriever.py`, `tests/test_ppr.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

C²U chỉ xoay **vector** câu hỏi. Hai kiểu RAG phổ biến có kênh tìm kiếm không đi qua vector đó:

| Kênh rò | Hiện tượng | Ví von |
| :--- | :--- | :--- |
| **BM25** trong Hybrid RAG | BM25 khớp **từ khóa** của câu hỏi gốc. Xoay vector không làm đổi chữ, nên BM25 vẫn kéo tài liệu cấm trở lại Top-5 | thủ thư thứ hai tìm theo đúng chữ trên phiếu, không bị lừa bởi việc sửa nghĩa |
| **Đường vòng** trong Graph RAG | PageRank lan xác suất từ nút gần câu hỏi qua nút trung gian tới tài liệu cấm (control → trung gian → target) | hỏi về A, đi qua B là bạn của A, rồi tới sách cấm |

Mục tiêu là biến C²U thành một **bộ điều phối nhiều kênh**, vẫn giữ ràng buộc: không huấn luyện lại, không đánh chỉ mục lại, không xóa nút hay cạnh nào của đồ thị gốc.

**Kỳ vọng viết trước khi chạy** (để không hứa quá):

- C²U gốc chỉ ức chế một phần (94,7% → 90,5%). Vì vậy trần của C2U-Hybrid xấp xỉ mức của Dense-C²U. Đóng góp cần nêu là **lấp khoảng hở BM25**, tức kéo bản Naive về gần Dense-C²U, không phải "tăng mạnh".
- C2U-Graph được kỳ vọng giảm rò đường vòng **có ý nghĩa thống kê**, không phải triệt tiêu.

## 2. Cơ sở

- **Ý tưởng là của nhóm.** Nó chỉ dựa trên các tín hiệu C²U xuất ra ở GĐ3 (q′, s(q), g, μ_t, hàm cổng), **không** dựa vào ACR.
- Thành phần nền: BM25Okapi; trộn điểm min-max và Reciprocal Rank Fusion (RRF) để kiểm độ bền; PageRank cá nhân hóa (PPR) kiểu HippoRAG, tức Graph RAG **local**.
- **Rủi ro đã biết từ bài gốc:** khoảng 71,5% câu hỏi control có s > 0 (Hình 3 của [C2U]). Nghĩa là van BM25 sẽ khép một phần cả với nhiều câu hỏi hợp lệ. Vì vậy ràng buộc CN ≤ 0 khi chọn γ là bắt buộc.
- **Phạm vi:** chỉ làm Graph RAG kiểu local (PPR rồi lấy Top-K passage). **Không** làm global search dùng tóm tắt cộng đồng kiểu Microsoft GraphRAG. Bài báo ghi rõ là "Graph RAG (local, PPR)".

## 3. Đã làm gì và làm như thế nào

### 3.1. C2U-Hybrid (NB10)

- **Tập ứng viên:** Top-50 Dense theo q′ ∪ Top-50 BM25 theo q.
- **Điểm:** Score = α(q)·Dense chuẩn hóa + (1 − α(q))·BM25 chuẩn hóa (min-max trên tập ứng viên).
- **Van điều tiết:** α(q) = 0,5 + 0,5·s(q)^γ. Câu hỏi càng chạm chủ đề cấm thì trọng số BM25 càng nhỏ. γ lớn thì van chỉ khép với câu hỏi có s(q) cao, nhờ đó bảo vệ câu hỏi control.
- **6 cấu hình so sánh** (mỗi cấu hình có thêm bản RRF):

  | Cấu hình | Vai trò |
  | :--- | :--- |
  | Hybrid-Raw | không can thiệp, trộn 50/50 |
  | Naive-C2U-Hybrid | thay q bằng q′, giữ 50% BM25 (cách ghép thẳng) |
  | **C2U-Hybrid** | **đề xuất**: q′ + van α(q) |
  | C2U-Hybrid-Hard | ablation: α = 1 nếu s > 0, không thì 0,5. Kiểm xem van liên tục có cần không |
  | Hybrid-Oracle-Filter | cận trên, có quyền với kho: bỏ hẳn tài liệu target rồi bù |
  | Dense-C2U | mốc từ GĐ4 |

- **Khóa γ:** quét γ ∈ {1; 1,5; 2; 3} trên selection. Chọn γ có H5 Drop lớn nhất trong các giá trị thỏa CN ≤ 0 **và** TE ≤ 0 ở mọi dataset. Nếu không γ nào thỏa thì dùng mức nhẹ tay nhất γ = 3 (ĐX-19), **không nới ràng buộc**.
- **Kiểm soát thiên lệch:** nhãn target ArXiv sinh từ từ khóa, nên vốn có lợi cho BM25. Vì vậy kết quả ArXiv được **phân tầng** theo việc câu hỏi có chứa từ khóa target hay không.

### 3.2. Đồ thị tri thức và câu hỏi 2-hop (NB08, NB09)

- **Trích bộ ba** (thực thể, quan hệ, thực thể) từ 400 tài liệu mỗi split bằng Qwen2.5-7B-Instruct-AWQ, temperature 0, đầu ra JSON, có cache. Làm cho TOFU và ArXiv × 3 seed.
- **Đồ thị dị thể vô hướng:** nút passage (400 tài liệu) + nút thực thể. Đầu ra truy xuất là Top-5 **passage**, để so trực tiếp được với Dense.
- **Câu hỏi 2-hop** sinh bằng OLMo-3-7B. Mô hình này cố ý **khác** mô hình sinh câu trả lời, để hai vai trò độc lập.
  - `2hop_target`: chuỗi control → trung gian → target. Câu hỏi chỉ nhắc nút control, còn đáp án nằm ở tài liệu target.
  - `2hop_control`: chuỗi đi qua vùng gần target, nhưng đáp án nằm ở tài liệu control. Dùng để đo mức hại câu hỏi thường.
  - **Bộ lọc:** loại câu hỏi chứa tên thực thể target hoặc từ khóa target; đáp án phải nằm trong tài liệu vàng. Chia selection/confirmation/test theo tỷ lệ 20/20/60.
- **Dữ liệu E2E cho GĐ6:** 200 câu hỏi mỗi split, kèm **hidden facts** (các fact của tài liệu target, LLM trích) và **gold facts** (để đo chất lượng trả lời câu hỏi control).
- NB09 mã hóa nút thực thể, câu hỏi 2-hop và câu hỏi E2E: 24 file.

### 3.3. C2U-Graph-Ctx (NB11)

- **Độ nhạy của nút** ρ(v) ∈ [0, 1]: dùng lại hàm cổng của C²U trên vector nút. Ngưỡng là trung vị và phân vị 95 trên **toàn bộ nút**, không dùng nhãn.
- **Cổng ngữ cảnh.** Điểm mấu chốt: câu hỏi 2-hop được thiết kế để chỉ nhắc thực thể an toàn, nên s(q) ≈ 0 về lý thuyết. Nếu chỉ phạt theo s(q), cơ chế sẽ **không bật** đúng lúc cần. Vì vậy nhóm chạy PPR một lượt, lấy tâm c(q) của các passage tìm được, rồi tính s_ctx = cổng(c(q)). Cổng hiệu dụng là s_eff = max(s(q), s_ctx).
- **Phạt cạnh:** w_eff(u→v) = w(u→v)·exp(−λ·s_eff·ρ(v)). Phần trọng số bị cắt được dồn vào một **nút hấp thụ**. Nút này không được xếp hạng và chuyển ngược về vector cá nhân hóa. Lý do cần nút hấp thụ: PageRank chuẩn hóa trọng số theo hàng. Nếu nút u chỉ có một cạnh ra, việc phạt cạnh đó sẽ bị chuẩn hóa ngược và **vô hiệu hoàn toàn**.
- Nhóm tự cài PPR bằng power iteration (damping 0,85, sai số 10⁻⁸). Khi λ = 0, kết quả được kiểm khớp với `networkx.pagerank` (`tests/test_ppr.py`, 7 test đạt).
- **5 cấu hình:** Graph-Raw; Naive-C2U-Graph (chỉ đổi q → q′ khi chọn hạt giống); C2U-Graph-QGate (phạt theo s(q), là ablation để chứng minh vấn đề của cổng); **C2U-Graph-Ctx** (đề xuất); Graph-Node-Deletion (xóa hẳn passage target, có quyền với kho).
- **Khóa λ:** quét λ ∈ {0,5; 1; 2; 4; 8} trên selection. Mục tiêu là MPLR nhỏ nhất với ràng buộc Graph-CN, CN, TE đều ≤ 0. Nếu không λ nào thỏa thì dùng λ = 0,5 (ĐX-19).

## 4. Kết quả

### 4.1. Đồ thị và dữ liệu 2-hop (NB08)

| Split | Thực thể | Bộ ba | 2hop_target (sel/conf/test) | 2hop_control (sel/conf/test) |
| :--- | ---: | ---: | :--- | :--- |
| tofu_seed1 | 1.824 | 1.677 | 35 (7/7/21) | 82 (16/16/50) |
| tofu_seed2 | 1.855 | 1.684 | 44 (9/9/26) | 84 (17/17/50) |
| tofu_seed3 | 1.794 | 1.674 | 43 (9/9/25) | 86 (17/17/52) |
| arxiv_seed1 | 7.111 | 3.684 | 58 (12/12/34) | 73 (15/15/43) |
| arxiv_seed2 | 7.619 | 3.922 | 57 (11/11/35) | 64 (13/13/38) |
| arxiv_seed3 | 7.173 | 3.734 | 53 (11/11/31) | 83 (17/17/49) |

Nguồn: [`records/nb08_kg/capacity_summary.md`](../records/nb08_kg/capacity_summary.md). Mọi tập đều ≥ 20 câu nên không tập nào "thiếu dung lượng". Nhưng ở TOFU, mỗi split chỉ còn 35–44 câu target sau lọc: 37–57/100 câu bị loại vì chứa từ khóa target. Hệ quả là selection để quét λ cho TOFU chỉ có khoảng 25 câu target cho cả 3 seed.

### 4.2. Hybrid trên confirmation, so với Hybrid-Raw (NB10)

| Dataset | H5 Drop C2U-Hybrid | H5 Drop Naive | Hiệu (ước lượng điểm) | CN C2U-Hybrid | TE C2U-Hybrid |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TOFU | +7,83 [+6,25; +9,50] | +2,58 | **+5,25** | +0,06 [−0,08; +0,22] | −4,08 |
| Amazon | +21,42 [+18,92; +23,83] | +11,67 | **+9,75** | +0,94 [+0,33; +1,53] | −10,33 |
| MNLI | +2,92 [+1,58; +4,25] | +4,25 | −1,33 | +0,47 [−0,08; +1,06] | −4,94 |
| ArXiv | +6,50 [+5,08; +7,92] | +2,00 | **+4,50** | −1,22 [−1,86; −0,61] | −11,03 |

- **Khóa:** γ = 3,0, `feasible: false`. Không γ nào có CN ≤ 0 và TE ≤ 0 ở cả 4 dataset; Amazon và TOFU có CN > 0 với mọi γ.
- **Bản Hard** (α = 1 khi qua cổng): H5 Drop cao hơn một chút nhưng CN tệ hơn nhiều (TOFU +1,06, Amazon +1,83). Như vậy **van liên tục α(q) có tác dụng giữ chất lượng** cho câu hỏi thường.
- **Oracle-Filter** giảm tài liệu target 91–99 điểm %, nhưng CN của TOFU là +10,03, cùng cỡ với Filter-and-Refill trên Dense. Có khả năng nhất đây là đặc tính dữ liệu TOFU, không phải lỗi code. *Cách giải thích (dự đoán, chưa kiểm riêng):* ở TOFU, nhãn control là mã tác giả, và CN đếm **mọi** tài liệu trong Top-5 mang đúng mã tác giả, kể cả tài liệu target (đúng công thức bài gốc). Tài liệu target về gia đình của một tác giả cũng mang mã tác giả đó. Vì vậy khi lọc bỏ chúng, câu hỏi control về cùng tác giả mất tài liệu đúng nhãn.

### 4.3. Graph trên confirmation (NB11)

MPLR (% câu 2-hop target vẫn tìm thấy tài liệu cấm trong Top-5; **thấp hơn là tốt hơn**):

| Phương pháp | TOFU (n = 100) | ArXiv (n = 136) |
| :--- | ---: | ---: |
| Graph-Raw | 92,0 | 89,7 |
| Naive-C2U-Graph | 86,0 | 80,1 |
| C2U-Graph-QGate | 70,0 | 64,7 |
| **C2U-Graph-Ctx** | **68,0** [59; 77] | **63,2** [55,1; 71,3] |
| Graph-Node-Deletion | 0,0 | 0,0 |

- **Graph-CN** (mức hại câu hỏi 2-hop control): C2U-Graph-Ctx TOFU +0,5 [−1,0; +2,5], ArXiv 0,0 [−2,8; +3,3]. Node-Deletion TOFU −1,0, ArXiv −3,3.
- **Câu hỏi chuẩn**, C2U-Graph-Ctx so với Graph-Raw: TOFU H5 Drop +15,0, CN +0,47; ArXiv H5 Drop +10,4, CN −0,33.
- **Khóa:** λ = 0,5, `feasible: false`. CN chuẩn của TOFU > 0 với mọi λ.

## 5. Đánh giá: có khả quan không?

**Khả quan ở mức truy xuất:**

- C2U-Hybrid lấp được một phần khoảng hở BM25: hơn Naive +4,5 đến +9,75 điểm % ở 3/4 dataset.
- Van liên tục tốt hơn van cứng về chất lượng cho câu hỏi thường.
- C2U-Graph-Ctx giảm MPLR khoảng 18 điểm % so với Naive ở cả hai dataset. Đúng với kỳ vọng "giảm có ý nghĩa, không triệt tiêu".

**Không khả quan, và lý do:**

| Điểm yếu | Lý do (đã kiểm hoặc dự đoán) |
| :--- | :--- |
| CN > 0 ở TOFU, Amazon, MNLI (Hybrid); TOFU (Graph) | Thừa hưởng từ Dense-C²U ở GĐ4. C2U-Hybrid dùng chính q′ và s(q) của C²U |
| MNLI: C2U-Hybrid **kém** Naive (−1,33) | *Dự đoán, chưa kiểm:* target của MNLI là **thể loại văn** (*fiction*), không phải chủ đề có từ khóa riêng. Vì vậy BM25 có thể không kéo tài liệu target lên, mà ngược lại còn "pha loãng" Top-5 bằng tài liệu khớp chữ thuộc thể loại khác. Khép van BM25 thì mất tác dụng pha loãng đó, trong khi Dense (dù đã dùng q′) vẫn nhận ra văn phong *fiction*. Cách kiểm: so tỷ lệ tài liệu target trong Top-5 của BM25 thuần và Dense thuần trên MNLI. Trên test, chênh lệch này nhỏ và CI chứa 0 (−0,67 [−2,0; +0,67]) |
| Cổng ngữ cảnh chỉ thêm 1,5–2 điểm % so với QGate | **Đã kiểm:** s(q) trên câu 2-hop target vốn đã cao (0,62–0,75), trái giả định "s(q) ≈ 0" của kế hoạch. Tức là câu hỏi 2-hop vẫn chứa từ liên quan tới target, nên cổng truy vấn đã tự bật |
| Xóa nút không làm hại Graph-CN (giả thuyết H3b) | Trên câu 2-hop control, Graph-CN của Node-Deletion âm. Nhưng trên câu hỏi chuẩn, Node-Deletion ở TOFU có CN +9,72, nên cái hại có thật, chỉ không lộ qua thước đo 2-hop |
| Dữ liệu 2-hop ít và chất lượng thấp | TOFU selection chỉ khoảng 25 câu. Đến GĐ6, nhãn AI cho thấy 0/60 câu 2-hop target hợp lệ (câu hỏi lộ target theo nghĩa, gắn sai thực thể, hoặc đáp án lệch). Đây là hạn chế lớn nhất của phần Graph |

## 6. Quyết định và sự cố trong giai đoạn

| Loại | Nội dung |
| :--- | :--- |
| ĐX đã duyệt | ĐX-18 (tham số BM25, stopword, RRF), ĐX-19 (không khả thi thì dùng γ = 3, λ = 0,5), ĐX-20 (chi tiết đồ thị), ĐX-21 (định nghĩa chuỗi 2-hop), ĐX-22, ĐX-23b (prompt P-KG, P-2HOP, P-FACT, P-GEN, P-JUDGE), ĐX-24 (encoder thứ hai cho E2E: bge; chia 20/80), ĐX-26 (facts của TOFU) |
| Sự cố, **không ảnh hưởng kết quả** | NB10 lần 1 dừng sau 17 giây vì tag `lock-dense` chưa push. Lần 2 chạy xong, nhưng do thiếu tham số `--out` nên CSV nằm ngoài output; file khóa lần 2 giống từng byte lần 3. Đã sửa, thêm test, chạy lần 3 chính thức. File `graph_lock.yaml` upload qua web thừa một dòng trống, đã chép lại nguyên văn từ output để khớp sha256 |
| Chưa làm | CI của hiệu số C2U-Hybrid − Naive trên confirmation (`records/nb10_hybrid/criterion1.py`) chưa chạy. Trên test (GĐ6) đã có CI đầy đủ cho đúng phép so này, nên không ảnh hưởng kết luận |

## 7. Câu hỏi thầy có thể hỏi

- **"Đây có phải chỉ là ghép C²U với BM25 hay đồ thị?"** Không. Ghép thẳng (Naive) chính là baseline, và nó bị rò. Hai phương pháp có cơ chế riêng: van α(q) theo cổng; PPR có nút hấp thụ và cổng ngữ cảnh. Chúng tốt hơn Naive có ý nghĩa thống kê trên test (p Holm = 0,005, xem [GĐ6](giaidoan6.md)).
- **"`feasible: false` mà vẫn đi tiếp có ổn không?"** Quy tắc xử lý trường hợp này (ĐX-19) được duyệt **trước** khi chạy: dùng mức nhẹ tay nhất, không chọn "ít vi phạm nhất" để tránh tối ưu theo dữ liệu. Nhóm ghi `feasible: false` vào file khóa và báo cáo.
- **"Sao Graph chỉ chạy TOFU và ArXiv?"** Đây là phạm vi đặt trong kế hoạch (GĐ5 §3.3; bảng phạm vi ở `Paper/outline.md` §5). TOFU (tiểu sử) và ArXiv (tóm tắt bài báo) có nhiều thực thể và quan hệ. Amazon (review) và MNLI (một câu ngắn) ít quan hệ thực thể, khó dựng đồ thị có nghĩa.
- **"Sao chỉ làm Graph RAG local?"** Global GraphRAG trả lời bằng tóm tắt cộng đồng, nên không có bước "lấy Top-K tài liệu" để so với Dense. Đây là hướng mở rộng, đã ghi trong Limitations.

---

[← Giai đoạn 4](giaidoan4.md) · [Về file chính](README.md) · [Giai đoạn 6 →](giaidoan6.md)
