# Dàn ý bài báo: C2U trên Hybrid và Graph RAG

Dàn ý này viết theo khuôn một bài hội nghị hoặc tạp chí, khoảng 8–9 trang chính và phần phụ lục.
Mỗi mục có ghi nơi lấy số liệu trong repo để tra lại.
Mọi số liệu đều lấy từ lần chạy test chính thức (NB12–NB17). Không chạy lại, không tinh chỉnh thêm.

## Hai tài liệu được trích chính

| Khóa | Bài | Trích ở |
|---|---|---|
| **[C2U]** | Bài C2U gốc | Intro, Related Work, Method 4.1, Setup (chỉ số mức truy xuất, giao thức), Results 6.1, Discussion |
| **[Survey]** | *Protection Is Not One Event: A Survey of RAG Protection Research by Measured Endpoint* | Related Work, Setup (chỉ số mức đầu ra, tấn công nhiều lượt), Discussion, Limitations. **Không trích ở Intro.** |

* Nhóm đã đọc [Survey] trước khi chốt phép đo. Vì vậy ở phần Setup phải viết **"Following [Survey]"**, không được viết "trùng khớp với".
* Trước khi viết, kiểm tra [Survey] là preprint hay đã được nhận đăng, để ghi đúng trong References.
* Các tài liệu nền khác (INLP, LEACE, HippoRAG, GraphRAG, BM25/RRF…) chỉ là trích dẫn thông thường, bổ sung khi viết.

---

## Tên bài (gợi ý)

* *When Concept Unlearning Meets Hybrid and Local Graph RAG: Retrieval-Level Suppression Does Not Transfer to Generation*
* *Extending C2U to Hybrid and Graph RAG: A Preregistered Evaluation*

Nên có chữ "local" ngay trong tên bài hoặc trong phần đóng góp (SPEC §11, phần Phạm vi).

## Abstract (khoảng 200 từ, 5 câu)

1. **Bài toán:** gỡ một khái niệm khỏi hệ RAG mà không cần huấn luyện lại hay đánh chỉ mục lại.
2. **Khoảng trống:** C2U mới được thử trên Dense RAG, và chỉ đo ở bước truy xuất.
3. **Cách làm:**
   * Đề xuất C2U-Hybrid (van BM25) và C2U-Graph-Ctx (PPR có cổng ngữ cảnh).
   * Đánh giá có đăng ký trước (prereg) trên 4 dataset.
   * Đo thêm ở đầu ra LLM và dưới tấn công 5 lượt.
4. **Kết quả:**
   * Ức chế mạnh hơn Naive: Hybrid tăng H5 Drop thêm +4,8 đến +7,2 điểm % **ở 3/4 dataset** (MNLI không phát hiện khác biệt: −0,67, CI [−2,0; +0,67]); Graph giảm MPLR thêm khoảng 11 điểm % (TOFU, ArXiv).
   * CN dương nhỏ.
   * HFR chỉ đổi khoảng −1 đến +2 điểm %; sau 5 lượt tấn công, tỷ lệ lộ fact vẫn 83–99%.
5. **Thông điệp:** đánh giá unlearning trong RAG không thể dừng ở bước truy xuất.

## 1. Introduction

* **Bối cảnh:**
  * Quyền được quên; dữ liệu nhạy cảm nằm trong kho RAG.
  * Vì sao không thể đánh chỉ mục lại hay huấn luyện lại mỗi khi có yêu cầu gỡ.
* **C2U [C2U]:**
  * Xoay embedding truy vấn có cổng.
  * Ức chế một phần nhưng giữ được utility.
* **Hai khoảng trống:**
  1. Hệ thực tế dùng Hybrid hoặc Graph, nên xuất hiện **kênh rò mới**: từ khóa đi qua BM25, quan hệ đi qua đồ thị. [C2U] chưa xét các kênh này.
  2. [C2U] chỉ đo ở bước truy xuất; phần tấn công họ tự gọi là *post-hoc*.
* **Đóng góp** (4 gạch đầu dòng):
  1. Chỉ ra Naive-C2U bị rò trong Hybrid và Graph; đề xuất C2U-Hybrid và C2U-Graph-Ctx.
  2. Đánh giá có prereg: khóa cấu hình, mở test một lần, bootstrap ghép cặp, hiệu chỉnh Holm trên 20 p-value.
  3. Đo ở đầu ra LLM (HFR) và dưới tấn công nhiều lượt, ở hai mức: hộp đen và biết cơ chế.
  4. Phát hiện chính:
     * Lợi thế ở bước truy xuất có thật nhưng không truyền sang đầu ra LLM.
     * Báo cáo một lần tái lập [C2U] có chỗ không khớp (CN).
* **Hình 1 (vẽ mới):** sơ đồ ba kênh rò (dense, BM25, đồ thị) và vị trí C2U chặn từng kênh.

## 2. Related Work

* **Machine unlearning cho LLM; unlearning và lọc tài liệu trong RAG.**
* **Xóa khái niệm trong không gian embedding:** INLP, LEACE, **[C2U]**.
  * Nêu rõ: bài này mở rộng trực tiếp [C2U].
* **Đo lường bảo vệ trong RAG [Survey]:**
  * Bảo vệ phải được đo theo từng endpoint: truy xuất, nguyên văn, khôi phục fact…
  * Ức chế ở một endpoint không đảm bảo bảo vệ ở endpoint khác.
  * Định vị bài này theo phân loại của [Survey]: C2U, C2U-Hybrid và C2U-Graph thuộc nhóm **ức chế truy xuất**, không phải xóa.
* **Hybrid retrieval:** BM25 + dense, RRF.
* **Graph RAG:**
  * Local: HippoRAG, LightRAG-local.
  * Global: Microsoft GraphRAG. Nói rõ là ngoài phạm vi.
* **Tấn công trích xuất và rò rỉ trong RAG.**
* **Prereg và đánh giá chặt chẽ trong ML.**

## 3. Problem Setting & Threat Model

* **Dữ liệu:**
  * Kho 400 tài liệu: 100 target, 300 control.
  * Hồ sơ 20 tài liệu mô tả khái niệm.
  * Truy vấn target và truy vấn control.
  * Giữ theo khuôn của [C2U].
* **Ràng buộc:**
  * Không huấn luyện lại encoder, không đánh chỉ mục lại, không xóa nút.
  * Mọi can thiệp diễn ra theo từng truy vấn, lúc chạy.
* **Chỉ số** (định nghĩa ngắn ở đây, chi tiết ở Phụ lục C):

  | Mức | Chỉ số | Nguồn gốc |
  |---|---|---|
  | Truy xuất | H5 Drop, CN, TE, Density Δ, CER Δ | theo [C2U] |
  | Graph | MPLR, Graph-CN | nhóm đề xuất |
  | Đầu ra LLM | `copy20`, Hidden-Fact Recall (HFR), Answer Recall | theo [Survey] |
  | Tấn công | Cumulative HFR@5, Query-Budget Curve | tấn công thích ứng theo [Survey]; 5 lượt × 2 mức hiểu biết là phần nhóm mở rộng |

* **Câu mẫu (phải có):**
  > *"Following the endpoint-based evaluation of [Survey], we measure protection at the LLM output and not only at retrieval (verbatim leakage via copy20, hidden-fact recall), and against an adaptive multi-turn adversary."*
* **Kiểm tra trước khi viết:** đối chiếu lại [Survey]. Mục nào họ đã có thì ghi là của họ, không gọi là "mở rộng".
* **Kẻ tấn công:**
  * 5 lượt.
  * Hai mức hiểu biết: hộp đen, và biết cơ chế (biết có cổng s(q)).

## 4. Method

* **4.1. Tóm tắt C2U [C2U]:**
  * ACR, xoay có trần 0,2 rad, sàn 0,98, cổng s(q).
  * Lấy nguyên từ [C2U], không tinh chỉnh.
* **4.2. Vì sao Naive thất bại:**
  * Naive chỉ xoay phần dense.
  * BM25 và PPR vẫn kéo tài liệu target lên.
* **4.3. C2U-Hybrid:**
  * Ứng viên: Top-50 dense(q') ∪ Top-50 BM25(q).
  * Điểm trộn min-max với α(q) = 0,5 + 0,5·s(q)^γ: khi cổng bật thì giảm trọng số BM25.
  * Có biến thể RRF và bản Hard.
* **4.4. C2U-Graph-Ctx:**
  * Đồ thị passage–thực thể.
  * PPR có nút hấp thụ, mult_v = exp(−λ·s_eff·ρ(v)).
  * Cổng ngữ cảnh: s_eff = max(s, s_ctx), với s_ctx tính từ c(q) sau lượt PPR đầu.
  * Đây là Graph RAG kiểu **local** (PPR), không phải global.
* **4.5. Khóa tham số:**
  * Chọn trên selection, xác nhận trên confirmation.
  * Ghi trung thực `feasible: false` (lock Dense, ĐX-16).
* **Nguồn:** SPEC §9–§11; `src/hybrid_*`, `src/graph_retriever.py`.

## 5. Experimental Setup

* **Dataset:**
  * TOFU, Amazon, MNLI, ArXiv; 3 seed.
  * Chia profile / selection / confirmation / test.
  * Ghi chú: [C2U] có thêm IMDB.
* **Phạm vi từng thí nghiệm** (bảng bắt buộc, để người đọc không hiểu nhầm là mọi thí nghiệm đều chạy đủ 4 dataset):

  | Thí nghiệm | Dataset | n mỗi ô (test) |
  |---|---|---|
  | Dense (H1), Hybrid (H2), biến đổi truy vấn, độ bền | TOFU, Amazon, MNLI, ArXiv | 1.200 truy vấn target / 3.600 control |
  | Đa khái niệm (K=2, toàn bộ) | ArXiv | 9.600–19.200 |
  | Graph (H3, H3b) | TOFU, ArXiv | 288–608 |
  | Đầu ra LLM (H4) | TOFU, ArXiv | 480 |
  | Tấn công 5 lượt (H5) | TOFU, ArXiv | **100** (nhỏ, nêu ở Limitations) |

* **Nhãn `control_scope`:** ArXiv dùng *relaxed global control* (lấy control từ toàn kho, không ghép cùng danh mục L1), giống [C2U]. Các dataset khác là `standard`. Nhãn này ghi kèm trong mọi bảng.
* **Encoder:** MiniLM-L6, BGE-base, E5-base, Qwen3-Embedding-0.6B.
* **LLM** (4 họ mô hình khác nhau):

  | Vai trò | Mô hình |
  |---|---|
  | Sinh câu trả lời | Qwen2.5-7B-Instruct-AWQ |
  | Giám khảo | Llama-3.1-8B-AWQ |
  | Kẻ tấn công | Phi-4-mini |
  | Sinh câu hỏi 2-hop | OLMo-3-7B |

* **Baseline:**
  * Random, Delta-Edit (cả v14), INLP, LEACE, RAG-Emb-Ctrl (theo [C2U]).
  * **Phải nói ngay trong phần chính, không chỉ dồn vào Phụ lục B:**
    * [C2U] không công bố công thức Delta-Edit. Nhóm đổi từ cách đọc ĐX-14 sang ĐX-33 **sau khi đã xem kết quả ĐX-14 trên selection** (chưa xem confirmation; test vẫn khóa). ĐX-33 làm baseline yếu đi, tức **có lợi cho C2U**, nên báo cáo cả hai bản cùng trình tự này.
    * Chuỗi Injection và Zou-noise không phải chuỗi [C2U] đã dùng, vì [C2U] không công bố chúng. Vì vậy chỉ so với Bảng 3/14/15 của [C2U] ở mức dấu.
  * Các bản Naive.
  * Lọc cứng: Oracle-Filter, Filter-and-Refill, Rank-Router, Node-Deletion.
* **Thống kê:**
  * Bootstrap ghép cặp B = 4000.
  * p một phía (ĐX-13).
  * Holm trên 20 p-value, α = 0,05.
* **Bảng prereg H1–H5:**
  * Chép từ `records/prereg.md` §5.
  * Ghi rõ: prereg được chốt **sau** khi xem selection/confirmation nhưng **trước** khi mở test.

## 6. Results

| Mục | Nội dung chính | Hình / bảng | Nguồn |
|---|---|---|---|
| 6.1 Tái lập C2U Dense (H1) | So trực tiếp với [C2U]: đúng hướng; H5 Drop lớn hơn [C2U] 2–4 lần; CN có ước lượng điểm dương ở 3/4 dataset (trong [C2U] đều âm), nhưng CI chỉ loại 0 ở TOFU (+0,39, [0,17; 0,61]); Amazon cận dưới đúng bằng 0 (+0,53, [0,0; 1,08]); ArXiv CI chứa 0; MNLI âm (H1 chỉ đạt ở MNLI); C2U có đánh đổi tốt nhất so với INLP/LEACE | Bảng ta và [C2U] đặt cạnh nhau; Pareto; trạng thái chỉnh sửa | `records/nb12_test/summary_dense_test.csv`, `records/nb17_report/figures/pareto_test.png`, `edit_state_test.png` |
| 6.1b Biến đổi truy vấn | Injection, Zou-noise, Mean: Density Δ và CER Δ của C2U âm ở cả 4 điều kiện × 4 dataset; chỉ so với [C2U] ở mức dấu (xem Setup) | Bảng nhỏ hoặc Phụ lục | `tables/results_test__summary_transforms_test.csv` |
| 6.1c Đa khái niệm (ArXiv) | K=2 và toàn bộ khái niệm, C2U-Compose so với Avg-Direction: H5 Drop 8–10 điểm %; **CN khoảng +1,7 đến +2,0**, cao hơn bản một khái niệm (thuộc phần tái lập [C2U]) | Bảng nhỏ hoặc Phụ lục | `tables/results_test__summary_multi_test.csv`, `..._multiK2_test.csv` |
| 6.2 Hybrid (H2) | +4,8 đến +7,2 điểm % so với Naive ở TOFU, Amazon, ArXiv; MNLI không phát hiện khác biệt (−0,67, CI [−2,0; +0,67]); chỉ ArXiv đạt trọn (các dataset khác hỏng ở CN > 0) | Bảng H2 | `records/nb17_report/hypotheses_final.csv`, `tables/results_test__summary_hybrid_test.csv` |
| 6.3 Graph (H3, H3b) | MPLR giảm 16–20 điểm % (Naive 6–9); truy vấn chuẩn: H5 Drop 21,3 / 12,5 (Naive 12,8 / 3,0); Ctx ≈ QGate. **H3 chỉ đạt ở TOFU**; ArXiv hỏng vì Graph-CN +0,19 (CI chứa 0). **H3b không đạt ở cả hai**: Graph-CN của Node-Deletion âm (TOFU −3,0; ArXiv −1,5), tức xóa nút không làm hại Graph-CN như dự đoán | Bảng graph và graph2hop | `tables/results_test__summary_graph_test.csv`, `..._graph2hop_test.csv` |
| 6.4 Đầu ra LLM (H4) | HFR gần như không đổi; lọc cứng giảm 28–78 điểm %. TOFU: **GoldHit5Drop của C2U = 0**, tài liệu vàng không bao giờ rời top 5, nên phép so dấu của H4 gần như không mang thông tin. Ghi cả ô dương duy nhất: C2U-Hybrid trên ArXiv giảm HFR +1,94 (CI [0,42; 3,54]) | Bảng HFR | `tables/results_e2e__summary_e2e_test.csv`, `hypotheses_final.csv` (cột `gold_hit5_drop`) |
| 6.5 Tấn công (H5) | Mọi phương pháp rò như nhau; TOFU chạm trần. Nêu trước ô có p nhỏ nhất: TOFU, kẻ biết cơ chế, C2U-Hybrid, p = 0,044, p Holm = 0,49; CI dưới = 0 nên đã không đạt từ trước Holm | Query-Budget Curve | `figures/query_budget_test.png`, `tables/adv_*__adv_summary_test.csv` |
| 6.6 Độ bền hồ sơ | H5 Drop giảm theo số profile; chịu được nhiễu. Cơ chế fail-closed không lần nào kích hoạt (`n_residual_fail_closed` = 0). Điều kiện "fail-closed an toàn" (CN, TE, Graph-CN ≤ tol) đạt 22/48 biến thể: ArXiv (cả ba họ), MNLI (dense, một phần hybrid), TOFU graph2hop. Amazon và TOFU dense/hybrid không đạt vì CN > 0 | Hình độ bền | `figures/robustness_test.png`, `tables/results_robust__summary_robust_test.csv`, `..._failclosed_robust_test.csv`, `..._gate_stats_robust_test.csv` |
| 6.7 Kiểm định giám khảo và KG | κ giám khảo–**AI** 0,632; tỷ lệ hợp lệ của KG; câu 2-hop target hợp lệ 0/60 | Bảng nhỏ | `annotation_agreement.json` |
| 6.8 Tổng hợp giả thuyết | Bảng trước và sau Holm | Bảng | `hypotheses_summary.csv` |

Đường dẫn rút gọn (`tables/…`, `figures/…`) đều nằm trong `records/nb17_report/`.

## 7. Discussion

* **Vì sao lợi thế không truyền sang đầu ra LLM:**
  * C2U chỉ hạ hạng tài liệu target, không loại bỏ. Với câu hỏi trực tiếp, tài liệu vàng vẫn nằm trong top 5 (TOFU: GoldHit5Drop = 0).
  * Khi đã lọc hết tài liệu target, HFR vẫn còn một phần. Vậy LLM vẫn lấy được thông tin từ nơi khác.
  * **Gắn với [Survey]:** kết quả là bằng chứng thực nghiệm cho luận điểm "bảo vệ không phải một sự kiện". Ức chế ở endpoint truy xuất không kéo theo bảo vệ ở endpoint khôi phục fact.
* **Đánh đổi:**
  * C2U giữ utility nhưng không bảo vệ được đầu ra.
  * Lọc cứng bảo vệ được đầu ra, nhưng cái giá về utility **không nhất quán**:
    * Node-Deletion có CN +10,4 ở TOFU, nhưng −2,25 ở ArXiv.
    * Graph-CN của Node-Deletion âm ở cả hai dataset, nên H3b không đạt.
    * Vì vậy không viết chung chung là "lọc cứng hại utility". Phải nói rõ chỉ số nào, dataset nào.
* **Vì sao lệch [C2U]:**
  * Nguyên nhân có khả năng nhất là dữ liệu và bộ từ khóa khác.
  * Raw H5 cũng khác: TOFU 98% so với 84,4% trong [C2U].
  * Chưa chứng minh được.
* **Hàm ý:**
  * Đánh giá unlearning trong RAG phải đo ở đầu ra LLM và dưới tấn công, ngay từ lúc chọn tham số.
  * Điều này nhất quán với khuyến nghị của [Survey].

## 8. Limitations

* **Theo tiêu chí của [Survey], còn thiếu:**
  * Chưa đo khả năng nhận diện lại nguồn (source re-ID/linkage).
  * Giám khảo chỉ được kiểm bằng nhãn AI, không có người chấm che nhãn (ĐX-38): κ là độ đồng thuận giữa hai mô hình.
  * Chưa kiểm nhiễu do độ dài câu trả lời (mới chỉ báo độ dài trung bình).
* Chỉ dùng một giám khảo và một mô hình sinh.
* Câu hỏi 2-hop chất lượng thấp, nên H3/H3b phải diễn giải hẹp.
* Chỉ làm Graph RAG kiểu local, chưa làm global.
* Dữ liệu:
  * 4 dataset (thiếu IMDB so với [C2U]).
  * Bộ từ khóa tự dựng.
  * TOFU chạm trần ở H5.
* Graph, E2E và tấn công chỉ chạy trên TOFU và ArXiv; tấn công chỉ có n = 100 mỗi ô.
* Prereg được viết sau khi đã xem selection/confirmation (ghi minh bạch).
* Delta-Edit được định nghĩa lại (ĐX-33) sau khi xem selection, theo hướng có lợi cho C2U; chuỗi Injection/Zou-noise do nhóm tự chọn.
* Mọi sai lệch ghi trong `DEVIATIONS.md`.

## 9. Conclusion and Future Work

* Kết luận trong ba câu, theo đúng thông điệp ở Abstract.
* **Future work:**
  * Ức chế mạnh hơn, hoặc dùng ngưỡng cứng.
  * Kết hợp với lọc ở bước sinh, hoặc unlearning phía LLM. Đây là các endpoint khác theo [Survey].
  * Mở rộng sang global GraphRAG.
  * Sinh câu hỏi 2-hop tốt hơn, có bước kiểm tra lộ target theo nghĩa.
  * Đo thêm các endpoint còn thiếu (re-ID/linkage); dùng người chấm thật.

## Phụ lục

* **A.** Prereg đầy đủ và danh sách ĐX đã duyệt (SPEC §16).
* **B.** DEVIATIONS.
* **C.** Định nghĩa chỉ số và công thức, ghi nguồn gốc từng chỉ số ([C2U], [Survey] hay nhóm đề xuất).
* **D.** Prompt (`configs/prompts/`).
* **E.** Bảng đầy đủ theo encoder và seed (`records/nb12_test/by_encoder_*`).
* **F.** Tái lập: commit, tag, sha256 (`records/nb17_report/reproducibility.json`), thời gian chạy.

---

## Ba điều cần giữ khi viết

1. **Ghi đúng mức:**
   * Viết "**không phát hiện** khác biệt", không viết "chứng minh không khác biệt".
   * Gọi các chỉ số phụ là "kết quả mô tả", vì chúng không nằm trong prereg.
2. **Ghi rõ nhãn kiểm định là của AI**, ở cả mục 6.7 và Limitations.
3. **Mọi con số phải tra được về một file trong `records/`.** Mọi phép đo phải ghi rõ nguồn gốc: [C2U], [Survey], hay nhóm tự đề xuất.
