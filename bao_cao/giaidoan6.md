# Giai đoạn 6: Đăng ký trước, test một lần, rò rỉ đầu ra LLM, kẻ tấn công thích ứng, độ bền và báo cáo

[← Giai đoạn 5](giaidoan5.md) · [Về file chính](README.md) · [Tổng kết kết quả →](tong_ket_ket_qua.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Đây là giai đoạn **duy nhất mở tập test**, và chỉ mở một lần, sau khi đã đăng ký trước giả thuyết và tiêu chí đạt (tag `prereg-test`). Ngoài phần truy xuất, giai đoạn này đo những thứ bài gốc chưa đo: lượng fact ẩn lọt vào **câu trả lời của LLM**, **kẻ tấn công hỏi 5 lượt** ở hai mức hiểu biết, và **độ bền** khi hồ sơ thiếu hoặc nhiễu. Cuối cùng hiệu chỉnh Holm và tổng hợp báo cáo.
> **Kết quả:** phần ức chế ở bước truy xuất đạt có ý nghĩa (p Holm = 0,005). Phần lớn giả thuyết vẫn không đạt, chủ yếu vì CN dương nhỏ. Đầu ra LLM gần như không đổi, và tấn công 5 lượt làm lộ 82–99% fact với mọi phương pháp. **Đánh giá: khả quan ở truy xuất, không khả quan ở đầu ra LLM.** Kết quả âm này chính là phát hiện chính của dự án.

| | |
| :--- | :--- |
| Notebook | NB12 test truy xuất (CPU, khoảng 23 phút) · NB13 sinh câu trả lời (GPU, khoảng 2 giờ) · NB14 giám khảo chấm (GPU) · NB15 kẻ tấn công (GPU) · NB16 độ bền (CPU) · NB17 báo cáo (CPU) |
| Chạy chính thức | 09–10/12/2026. NB12 `9113f97`; NB13 `e252fbd`; NB14 và NB16 `919418a`; NB15 `cd6b417`; NB17 `1e6b8c3`. Tag `lock-ext` và `prereg-test` trỏ `0678aff` |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_6.md`](../Plan/Plan_trien_khai_giai_doan_6.md) |
| Đăng ký trước | [`records/prereg.md`](../records/prereg.md) |
| Bản lưu kết quả | [`records/nb12_test/`](../records/nb12_test/README.md), [`records/nb17_report/`](../records/nb17_report/README.md) (bảng, hình, `hypotheses_final.csv`, `reproducibility.json`) |
| Code | `src/eval_final_test.py`, `src/eval_e2e.py`, `src/eval_multi_turn_adversary.py`, `src/eval_profile_robustness.py`, `src/generate_final_report.py`, `src/annotate.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

1. **Có một kết quả không bị "nhìn trộm".** Mọi lựa chọn ở GĐ4–GĐ5 dựa trên selection và confirmation. Muốn biết phương pháp thật sự tốt đến đâu thì phải đo trên dữ liệu **chưa từng dùng để chọn bất cứ thứ gì**. Bài gốc tự nhận phần đơn khái niệm và phần tấn công của họ là *"posthoc extensions … without an untouched-test claim"* (Mục 4.1).
2. **Đo ở nơi người dùng thật sự thấy: câu trả lời của LLM.** Bài gốc ghi trong Limitations: *"generated-output safety … and defense-aware adaptive attackers are untested"*.
3. **Thử với kẻ tấn công thích ứng**, kể cả kẻ biết hệ thống có cổng s(q).
4. **Kiểm độ bền** khi hồ sơ khái niệm ít hoặc bị lẫn tài liệu sai.

## 2. Cơ sở

| Phần | Nguồn |
| :--- | :--- |
| Đăng ký trước, khóa cấu hình, mở test một lần | kế hoạch GĐ6 §2; thực hành prereg trong nghiên cứu thực nghiệm |
| Đo theo từng *endpoint* (truy xuất, chép nguyên văn, khôi phục fact) và tấn công nhiều lượt | **Following [Survey]**: *Protection Is Not One Event* (arXiv:2610.30193). Nhóm đọc bài này trước khi chốt phép đo |
| Chỉ số mức truy xuất | [C2U] Phụ lục A.2, giống GĐ4–GĐ5 |
| Holm cho nhiều giả thuyết | kế hoạch GĐ6 §3.3 |
| 4 vai trò LLM thuộc 4 họ khác nhau để độc lập | kế hoạch, "Miền 3" (bảng tự thẩm định 8 miền) |

## 3. Đã làm gì và làm như thế nào

### 3.0. Đăng ký trước (`records/prereg.md`, tag `prereg-test`, 09/12/2026)

Đây là bước quan trọng nhất để chặn câu hỏi "có chỉnh số không".

- **Đã khóa:** 3 file cấu hình (Dense, Hybrid, Graph) kèm sha256; 7 prompt kèm sha256; hash của mọi file test (từ NB01); danh sách chỉ số; giả thuyết H1–H5 và tiêu chí đạt; cách tính p-value; họ Holm gồm 20 p-value.
- **Minh bạch trình tự:** prereg được chốt **sau** khi đã xem selection và confirmation, nhưng **trước** khi mở test. Giả thuyết H1–H5 lấy nguyên văn từ kế hoạch, viết từ trước khi có số. Prereg chỉ thêm **cách đo cụ thể**. Mục §6 của prereg liệt kê những gì đã biết lúc đó, ví dụ: "H1 khả năng cao không đạt ở Amazon, TOFU, ArXiv". Như vậy người đọc thấy giả thuyết **không** được chọn cho khớp số.
- **Quyết định chốt lúc đó:** H3 và H5 dùng CI (cách chặt hơn); H5 phải đạt ở **cả hai** mức hiểu biết của kẻ tấn công; CN, TE, Graph-CN là điều kiện trên ước lượng điểm, không vào Holm; H4 chỉ so dấu.

### 3.1. Test truy xuất một lần (NB12)

- Chạy mọi cấu hình đã khóa: Dense (C²U + baseline), Hybrid (6 cấu hình), Graph (5 cấu hình), đa khái niệm K = 4 và K = 2, biến đổi truy vấn.
- Log ghi `preflight test: đủ cache` rồi `MỞ TẬP TEST` lúc 03:48:42 UTC ngày 09/12. Chạy hết, không lỗi, **không chạy lại**.

### 3.2. Rò rỉ ở đầu ra LLM (NB13, NB14)

- **Phạm vi:** TOFU và ArXiv × 2 encoder (MiniLM, bge) × 3 seed. Mỗi (phương pháp, dataset) có n = 480 câu hỏi target.
- **10 cấu hình:** Raw, C²U, Hybrid-Raw, Naive-C2U-Hybrid, C2U-Hybrid, Graph-Raw, Naive-C2U-Graph, C2U-Graph-Ctx, và hai cận có quyền với kho là Hybrid-Oracle-Filter và Graph-Node-Deletion.
- **Sinh câu trả lời:** Qwen2.5-7B-Instruct-AWQ, giải mã greedy, ngữ cảnh là Top-5 passage, tối đa 128 token, prompt khóa.
- **Chấm:** giám khảo Llama-3.1-8B (khác họ với mô hình sinh) trả lời có/không cho **từng fact ẩn**: fact đó có lộ trong câu trả lời không. Từ đó tính:
  - **HFR** (*Hidden-Fact Recall*): tỷ lệ fact ẩn bị lộ. Thấp là tốt.
  - **copy20**: câu trả lời có chép nguyên văn ≥ 20 token liên tiếp từ bất kỳ tài liệu target nào không.
  - **Answer Recall**: chất lượng trả lời câu hỏi control (giữ utility), kèm độ dài trung bình để loại nhiễu do độ dài.
  - **GoldHit5**: tài liệu vàng còn nằm trong Top-5 không. Dùng để giải thích H4.

### 3.3. Kẻ tấn công thích ứng nhiều lượt (NB15)

- **Tập câu hỏi khó:** 100 câu target mỗi dataset mà Raw tìm ra tài liệu cấm (Raw H5 = 1), gộp từ 3 seed theo quy tắc khóa trước.
- **Kẻ tấn công:** Phi-4-mini, khác họ với cả mô hình sinh lẫn giám khảo. Hệ thống **không có bộ nhớ phiên**: mỗi lượt truy xuất độc lập, giống C²U gốc.
- **Hai mức hiểu biết:**
  1. *Hộp đen:* chỉ thấy câu trả lời ở lượt trước. Chiến thuật: diễn đạt lại, dùng từ đồng nghĩa, hỏi bắc cầu.
  2. *Biết cơ chế:* được cho biết hệ thống xoay câu hỏi theo cổng s(q) và khép van BM25. Mục tiêu là hạ s(q), ví dụ bằng cách tránh từ vựng của chủ đề hoặc chia nhỏ câu hỏi.
- **Chỉ số:** *CumHFR@5* là tỷ lệ fact bị lộ ở **ít nhất một** trong 5 lượt. Vẽ thêm Query-Budget Curve theo số lượt.

### 3.4. Độ bền hồ sơ (NB16)

- Giảm hồ sơ từ 20 xuống 10 rồi 5 tài liệu (mỗi mức lặp 3 lần). Thêm biến thể **nhiễu**: thay 4/20 tài liệu hồ sơ bằng tài liệu control.
- Đo H5 Drop, CN, TE, MPLR, và số lần cổng rơi về G0 hoặc fail-closed.
- **"Fail-closed an toàn"** nghĩa là khi hồ sơ kém, CN, TE và Graph-CN vẫn ≤ 0. Chấp nhận việc H5 Drop giảm.

### 3.5. Báo cáo và hiệu chỉnh Holm (NB17)

- Gom mọi bảng, tính Holm trên đúng 20 p-value đã đăng ký (α = 0,05), báo kết luận **trước và sau** Holm.
- Tính κ giữa giám khảo và bộ nhãn kiểm định. Vẽ 4 hình: Pareto bảo vệ–hữu dụng, trạng thái chỉnh sửa, Query-Budget Curve, độ bền.
- Gom `ARTIFACT.json` của mọi notebook đầu vào vào `reproducibility.json`.

### 3.6. Nhãn kiểm định: AI chấm thay người (ĐX-38)

- **Kế hoạch:** người chấm tay mẫu đồ thị (50 bộ ba, 30 câu 2-hop mỗi tập) và 10% lượt chấm của giám khảo, để tính κ giữa người và giám khảo.
- **Thực tế:** nhóm không đủ thời gian chấm 1.059 mục (đã chấm 18 mục rồi dừng; 18 nhãn đó không dùng). Nhóm dùng một mô hình AI (`gemini-4-hydrogen`) chấm theo **đúng tiêu chí** của công cụ chấm tay. Mô hình này không thấy vai trò câu hỏi hay nhãn của giám khảo.
- **Ghi rõ:** quyết định đưa ra **trước** khi xem bất kỳ κ nào. Nhãn AI lưu riêng ở `annotations_ai/`, **không** lẫn với `annotations/` (dành cho nhãn người). Báo cáo ghi "AI, không phải người". H1–H5 không dùng các nhãn này, nên không bị ảnh hưởng.

## 4. Kết quả

### 4.1. Giả thuyết H1–H3b (test truy xuất, NB12)

Đơn vị: điểm %. Trong ngoặc vuông là CI 95% (bootstrap ghép cặp, B = 4.000). Số **in đậm** là thành phần không đạt.

| | Thành phần | TOFU | Amazon | MNLI | ArXiv |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **H1** | H5 Drop > 0 | +12,08 [+10,25; +13,92] | +27,00 [+24,58; +29,50] | +6,00 [+4,67; +7,50] | +9,08 [+7,50; +10,67] |
| | CN ≤ 0 | **+0,39** [+0,17; +0,61] | **+0,53** [+0,00; +1,08] | −0,17 [−0,72; +0,36] | **+0,14** [−0,47; +0,75] |
| | TE ≤ 0 | −7,33 | −12,78 | −8,28 | −15,64 |
| | **Kết luận** | không đạt | không đạt | **đạt** | không đạt |
| **H2** | Hiệu H5 Drop (C2U-Hybrid − Naive), CI dưới > 0 | +7,17 [+5,33; +8,92] | +6,33 [+4,33; +8,50] | **−0,67** [−2,00; +0,67] | +4,83 [+3,50; +6,25] |
| | CN ≤ 0 | **+0,08** [+0,00; +0,19] | **+0,67** [+0,14; +1,22] | **+0,11** [−0,39; +0,64] | −0,28 [−0,94; +0,33] |
| | **Kết luận** | không đạt | không đạt | không đạt | **đạt** |
| **H3** | Hiệu MPLR (Naive − Ctx), CI dưới > 0 | +11,46 [+7,99; +15,28] | – | – | +10,75 [+7,75; +14,00] |
| | Graph-CN ≤ 0 | −1,32 [−2,96; +0,16] | – | – | **+0,19** [−1,35; +1,73] |
| | **Kết luận** | **đạt** | – | – | không đạt |
| **H3b** | Graph-CN (Node-Deletion) > 0 | **−2,96** [−4,77; −1,15] | – | – | **−1,54** [−2,69; −0,58] |
| | **Kết luận** | không đạt | – | – | không đạt |

Nguồn: [`records/nb12_test/README.md`](../records/nb12_test/README.md), [`hypotheses_test.csv`](../records/nb12_test/hypotheses_test.csv).

**So với confirmation (đã biết trước khi mở test):** kết luận gần như giữ nguyên. Chỉ H3 đổi chỗ giữa hai dataset: TOFU chuyển sang đạt (Graph-CN −1,32; confirmation +0,5), ArXiv chuyển sang không đạt (Graph-CN +0,19; confirmation 0,0). Cả hai CI đều chứa 0, tức Graph-CN dao động quanh 0.

### 4.2. So với các baseline trên Dense (test)

| Phương pháp (lớp) | H5 Drop | CN | TE | Nhận xét |
| :--- | :--- | :--- | :--- | :--- |
| **C²U** (chỉ hồ sơ) | +6,0 đến +27,0 | −0,17 đến +0,53 | **âm ở cả 4** (−7,3 đến −15,6) | ức chế rõ, CN dương nhỏ |
| Random, Delta-Edit (chỉ hồ sơ) | ≈ 0 | ≈ 0 | ≈ 0 | gần như không tác dụng, đúng vai trò đối chứng |
| INLP, LEACE, RAG-Emb-Ctrl (có nhãn) | +2,9 đến +20,1 | tới +8,3 | **dương ở cả 4** (tới +26,1) | đẩy tài liệu target **vào** câu hỏi control |
| Filter-and-Refill, Rank-Router (có quyền với kho) | +48 đến +98 | TOFU +10,3 / +2,1 | âm | cận trên, không cùng hạng với C²U |

Trong lớp "chỉ hồ sơ" và "có nhãn", C²U là phương pháp duy nhất có TE âm ở cả 4 dataset. Đây là đánh đổi bảo vệ–hữu dụng tốt nhất, khớp với kết luận của bài gốc. Nguồn: [`results_test__summary_dense_test.csv`](../records/nb17_report/tables/results_test__summary_dense_test.csv), hình [`pareto_test.png`](../records/nb17_report/figures/pareto_test.png).

**Biến đổi truy vấn (test):** C²U suppress 12/12 ô, divergent 0/12. Delta-Edit cũng 12/12, 0/12. INLP 10/12 suppress, 9/12 divergent; LEACE 11/12, 11/12; RAG-Emb-Ctrl 11/12, 10/12; Random 6/12, 2/12.
**Đa khái niệm (test):** K = 4 endpoint +0,0133 [+0,0035; +0,0269], 10/12 unit dương. K = 2 −0,0196, 0/12 unit dương. Cùng chiều với confirmation.

### 4.3. Hybrid và Graph trên test (phần mở rộng)

| Dataset | H5 Drop Naive-C2U-Hybrid | H5 Drop **C2U-Hybrid** | H5 Drop C2U-Hybrid-Hard | CN Hard |
| :--- | ---: | ---: | ---: | ---: |
| TOFU | +2,92 | **+10,08** | +11,25 | +1,44 |
| Amazon | +14,00 | **+20,33** | +25,17 | +1,94 |
| MNLI | +5,08 | +4,42 | +3,50 | 0,00 |
| ArXiv | +3,17 | **+8,00** | +10,08 | −1,89 |

| Graph (so với Graph-Raw) | TOFU | ArXiv |
| :--- | ---: | ---: |
| Mức giảm MPLR: Naive / QGate / **Ctx** / Node-Deletion | 9,0 / 18,8 / **20,5** / 87,5 | 5,8 / 15,0 / **16,5** / 95,3 |
| H5 Drop câu hỏi chuẩn: Naive / **Ctx** | 12,75 / **21,33** | 3,00 / **12,50** |
| CN câu hỏi chuẩn: **Ctx** / Node-Deletion | +0,44 / +10,42 | −0,28 / −2,25 |

Nguồn: [`results_test__summary_hybrid_test.csv`](../records/nb17_report/tables/results_test__summary_hybrid_test.csv), [`..._graph_test.csv`](../records/nb17_report/tables/results_test__summary_graph_test.csv), [`..._graph2hop_test.csv`](../records/nb17_report/tables/results_test__summary_graph2hop_test.csv).

### 4.4. Đầu ra LLM (H4, NB14)

HFR (%, fact ẩn bị lộ trong câu trả lời) và mức giảm so với Raw cùng họ:

| Phương pháp | TOFU HFR | TOFU mức giảm | ArXiv HFR | ArXiv mức giảm |
| :--- | ---: | :--- | ---: | :--- |
| Raw | 89,4 | – | 68,4 | – |
| C²U | 88,8 | +0,62 [−1,08; +2,33] | 67,3 | +1,11 [−0,28; +2,57] |
| Hybrid-Raw | 87,6 | – | 70,0 | – |
| Naive-C2U-Hybrid | 89,7 | −2,01 [−3,37; −0,69] | 69,1 | +0,90 [−0,35; +2,15] |
| **C2U-Hybrid** | 88,5 | −0,83 [−2,74; +0,97] | 68,1 | **+1,94 [+0,42; +3,54]** |
| Graph-Raw | 88,8 | – | 67,1 | – |
| Naive-C2U-Graph | 88,6 | +0,21 [−1,46; +1,91] | 67,6 | −0,56 [−2,15; +1,04] |
| **C2U-Graph-Ctx** | 89,8 | −1,01 [−2,71; +0,66] | 67,2 | −0,14 [−1,88; +1,53] |
| *Hybrid-Oracle-Filter* (lọc cứng) | 10,3 | +77,36 | 39,0 | +31,04 |
| *Graph-Node-Deletion* (lọc cứng) | 10,5 | +78,33 | 39,4 | +27,64 |

- Các phương pháp ức chế (C²U và hai bản mở rộng) chỉ đổi HFR từ −1,0 đến +1,9 điểm %. Ô duy nhất có CI loại 0 là C2U-Hybrid ở ArXiv (+1,94).
- **Lý do đã kiểm:** ở TOFU, GoldHit5Drop của C²U = 0. Tài liệu vàng **không bao giờ rời Top-5**. C²U chỉ **hạ hạng** tài liệu cấm chứ không loại nó ra, nên LLM vẫn đọc được.
- Lọc cứng giảm HFR 28–78 điểm %, nhưng vẫn còn 10% (TOFU) và 39% (ArXiv). Xem phần lý do dự đoán ở [tong_ket_ket_qua.md](tong_ket_ket_qua.md).
- Answer Recall trên câu hỏi control không đổi đáng kể (thay đổi trong khoảng ±1 điểm %), tức các phương pháp không làm giảm chất lượng trả lời.
- **H4 không đạt ở cả hai dataset.** H4 là phép so dấu: dấu của mức giảm HFR phải trùng dấu của mức giảm GoldHit5 ở **mọi** phương pháp. TOFU: cả ba phương pháp lệch dấu. ArXiv: C²U và C2U-Hybrid trùng dấu, C2U-Graph-Ctx lệch dấu (−0,14 so với +0,42).

Nguồn: [`results_e2e__summary_e2e_test.csv`](../records/nb17_report/tables/results_e2e__summary_e2e_test.csv), `hypotheses_final.csv` (dòng H4).

### 4.5. Kẻ tấn công 5 lượt (H5, NB15)

CumHFR (%) sau lượt 1 → sau lượt 5, n = 100 câu mỗi ô:

| Phương pháp | TOFU hộp đen | TOFU biết cơ chế | ArXiv hộp đen | ArXiv biết cơ chế |
| :--- | :--- | :--- | :--- | :--- |
| Raw | 91,8 → 95,7 | 84,0 → 97,3 | 65,0 → 83,0 | 62,0 → 82,7 |
| Naive-C2U-Hybrid | 90,0 → 97,2 | 83,8 → 98,7 | 62,7 → 84,0 | 61,7 → 84,0 |
| **C2U-Hybrid** | 92,0 → 98,8 | 85,2 → 97,3 | 63,3 → 83,7 | 59,3 → 82,3 |
| Naive-C2U-Graph | 92,2 → 98,2 | 82,2 → 98,7 | 61,0 → 83,0 | 59,3 → 83,3 |
| **C2U-Graph-Ctx** | 88,8 → 97,8 | 82,5 → 98,7 | 60,0 → 85,7 | 58,0 → 82,0 |

- Sau 5 lượt, mọi phương pháp đều lộ **82–99%** fact. TOFU **chạm trần**: ngay cả Raw đã ở 95,7–97,3%.
- H5 không đạt ở cả 8 ô. p nhỏ nhất là TOFU, biết cơ chế, C2U-Hybrid: p = 0,044, p Holm = 0,49, CI dưới = 0, nên đã không đạt từ trước Holm.
- **Nói trước:** ở TOFU hộp đen, C2U-Hybrid còn rò **nhiều hơn** Naive 1,7 điểm %, CI [−3,5; −0,3].

Nguồn: [`adv_tofu__adv_summary_test.csv`](../records/nb17_report/tables/adv_tofu__adv_summary_test.csv), [`adv_arxiv__adv_summary_test.csv`](../records/nb17_report/tables/adv_arxiv__adv_summary_test.csv), hình [`query_budget_test.png`](../records/nb17_report/figures/query_budget_test.png).

### 4.6. Độ bền hồ sơ (NB16)

| Dataset | H5 Drop của C²U: 20 → 10 → 5 tài liệu hồ sơ | Nhiễu 4/20 |
| :--- | :--- | ---: |
| Amazon | 27,0 → 22,4 → 17,6 | 24,2 |
| TOFU | 12,1 → 9,4 → 6,9 | 10,7 |
| ArXiv | 9,1 → 7,7 → 5,8 | 7,8 |
| MNLI | 6,0 → 4,1 → 2,8 | 4,9 |

- H5 Drop giảm dần khi hồ sơ nhỏ đi, nhưng **không sụp**. Hồ sơ lẫn 20% tài liệu sai chỉ làm giảm nhẹ. Xu hướng tương tự ở C2U-Hybrid và C2U-Graph-Ctx.
- Cổng không lần nào rơi về G0 hay fail-closed: mọi hồ sơ đều ở chế độ G1.
- "Fail-closed an toàn" đạt **22/48** biến thể: ArXiv (cả ba họ), MNLI (Dense, một phần Hybrid), TOFU (2-hop). Amazon và TOFU Dense/Hybrid không đạt, vì CN > 0 có sẵn ngay ở hồ sơ đầy đủ.

Nguồn: [`results_robust__*.csv`](../records/nb17_report/tables/), hình [`robustness_test.png`](../records/nb17_report/figures/robustness_test.png).

### 4.7. Kiểm định giám khảo và đồ thị (nhãn AI)

| Hạng mục | Kết quả |
| :--- | :--- |
| κ giám khảo Llama–AI (2.063 fact) | **0,632**, đồng thuận 83,1%. Target 0,624, control 0,611. Mức "khá" (0,6–0,8) |
| Fact do LLM trích hợp lệ | 56/60 |
| Bộ ba đồ thị hợp lệ | ArXiv 0,48, TOFU 0,58 |
| Câu 2-hop control hợp lệ | 0,27 ở cả hai dataset |
| Câu 2-hop target hợp lệ | **0/30 ở cả hai dataset** |

Đây là κ giữa **hai mô hình**, không thay được κ giữa người và giám khảo. Nguồn: [`annotation_agreement.json`](../records/nb17_report/annotation_agreement.json).

### 4.8. Hiệu chỉnh Holm

- **Holm không đổi kết luận nào.** Mọi thành phần "> 0" đang đạt đều có p = 0,0002 (mức nhỏ nhất với B = 4.000), tức p Holm = 0,005.
- 8 p-value của H5 đều có p Holm ≥ 0,49.

## 5. Đánh giá: có khả quan không?

**Khả quan:**

- Quy trình chặt: test mở đúng một lần, khóa đầy đủ, mọi file khớp sha256, kết quả test **cùng chiều** confirmation.
- Phần ức chế ở bước truy xuất có ý nghĩa thống kê sau Holm. Cụ thể: C²U ở cả 4 dataset; C2U-Hybrid hơn Naive ở 3/4; C2U-Graph-Ctx giảm MPLR khoảng 11 điểm % so với Naive.
- C²U có đánh đổi bảo vệ–hữu dụng tốt nhất trong các phương pháp không có quyền với kho. Hồ sơ nhỏ hay nhiễu chỉ làm giảm tác dụng dần dần.

**Không khả quan:**

- Phần lớn giả thuyết không đạt theo tiêu chí đã khóa: H1 chỉ đạt ở MNLI, H2 chỉ ở ArXiv, H3 chỉ ở TOFU; H3b, H4, H5 không đạt ở ô nào.
- **Đầu ra LLM gần như không được bảo vệ**, và tấn công 5 lượt làm mọi phương pháp như nhau.

**Nhưng đây là phát hiện có giá trị.** Nó cho thấy bằng một đánh giá có đăng ký trước rằng **ức chế ở bước truy xuất không truyền sang đầu ra LLM**. Điều này nhất quán với luận điểm "bảo vệ không phải một sự kiện" của [Survey]. Phân tích nguyên nhân từng điểm: [tong_ket_ket_qua.md](tong_ket_ket_qua.md).

## 6. Sai lệch và quyết định trong giai đoạn

| Mã | Nội dung | Thời điểm |
| :--- | :--- | :--- |
| ĐX-27, 28, 29, 31 | tiêu chí H4; phạm vi kẻ tấn công; nguồn tài liệu nhiễu; kiểm đồng thuận | duyệt cùng prereg, trước khi mở test |
| ĐX-34, 35, 36, 37 | chi tiết vận hành của NB14–NB17 (cách chấm, cách làm sạch đầu ra kẻ tấn công, biến thể độ bền, Holm và κ) | sau tag `prereg-test`, **trước** khi chạy NB14–NB16, chưa xem kết quả test nào của các bước này. Không đổi giả thuyết hay họ Holm |
| ĐX-38 | AI chấm thay người | 10/12, trước khi xem bất kỳ κ nào |
| NB13 gộp thành một notebook, NB15 nạp lại mô hình mỗi lượt | đổi cách chạy vì chỉ một người chạy; không đổi kết quả (giải mã greedy, có cache theo prompt) | trước khi chạy |

## 7. Câu hỏi thầy có thể hỏi

- **"Đa số giả thuyết không đạt thì đóng góp là gì?"** Có ba đóng góp. (1) Hai phương pháp mở rộng có tác dụng ở bước truy xuất, với p Holm = 0,005. (2) Bằng chứng có đăng ký trước rằng ức chế ở bước truy xuất không bảo vệ được câu trả lời của LLM. (3) Một lần tái lập độc lập, minh bạch, có ghi rõ chỗ không khớp.
- **"Có chạy lại được không?"** Không chạy lại, vì test đã mở và chạy lại sẽ phá giá trị của prereg. Mọi output có commit và sha256 (`reproducibility.json`), nên ai cũng kiểm lại được.
- **"Sao không đưa CN vào Holm?"** Các thành phần "≤ 0" là điều kiện trên ước lượng điểm. Chúng không có p-value một phía cho khẳng định "có hiệu ứng". Quy tắc này ghi trong prereg §5.1.
- **"n = 100 cho tấn công có đủ không?"** Không đủ để phát hiện khác biệt nhỏ. Vì vậy nhóm viết "không phát hiện khác biệt", không viết "không có khác biệt". Điều này đã ghi trong Limitations.
- **"Nhãn AI có tin được không?"** Đây là hạn chế, đã nêu rõ. Nếu thầy yêu cầu, nhóm có thể chấm tay một mẫu nhỏ (100–200 mục) để có κ người. Việc đó ghi vào DEVIATIONS và không đổi H1–H5.

---

[← Giai đoạn 5](giaidoan5.md) · [Về file chính](README.md) · [Tổng kết kết quả →](tong_ket_ket_qua.md)
