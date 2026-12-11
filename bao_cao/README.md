# Báo cáo dự án: *When C²U meets Hybrid & Graph RAG*

Ngày cập nhật: 11/12/2026. Trạng thái: **đã chạy xong toàn bộ 17 notebook thực nghiệm** (chính thức, trên Kaggle) và đã có bản nháp bài báo.

Đây là file chính. Mỗi mục dưới đây tóm tắt trong vài dòng và dẫn sang file chi tiết.

| Muốn biết | Đọc |
| :--- | :--- |
| Bài toán là gì, C²U là gì, nhóm làm thêm gì | [Bối cảnh và mục tiêu](boi_canh.md) |
| Từng giai đoạn làm gì, vì sao, kết quả ra sao | [GĐ1](giaidoan1.md) · [GĐ2](giaidoan2.md) · [GĐ3](giaidoan3.md) · [GĐ4](giaidoan4.md) · [GĐ5](giaidoan5.md) · [GĐ6](giaidoan6.md) |
| Toàn bộ số liệu, phần khả quan và không khả quan | [Tổng kết kết quả](tong_ket_ket_qua.md) |
| Nghĩa của các ký hiệu: ĐX, H1–H5, CN, MPLR… | [Từ điển khái niệm](khai_niem.md) |
| Những chỗ làm khác kế hoạch, dòng thời gian, cách chống "chỉnh số" | [Minh bạch và sai lệch](minh_bach.md) |

---

## Tóm tắt trong một đoạn

Một hệ RAG đôi khi phải "quên" một chủ đề, chẳng hạn thông tin về gia đình của một tác giả. Phương pháp **C²U** làm việc này bằng cách xoay nhẹ vector câu hỏi trước khi tìm kiếm. Cách này không cần huấn luyện lại mô hình và không phải xây lại kho tài liệu. Bài gốc chỉ thử C²U trên một kiểu tìm kiếm (Dense) và chỉ đo ở bước tìm kiếm. Nhóm em làm ba việc: (1) tái lập C²U; (2) mở rộng nó sang hai kiểu tìm kiếm phổ biến hơn là **Hybrid** (Dense + từ khóa) và **Graph** (đồ thị tri thức); (3) đo tới tận **câu trả lời của LLM**, kể cả khi có **kẻ tấn công hỏi dồn 5 lượt**. Kết quả: ở bước tìm kiếm, các phương pháp có tác dụng rõ, nhưng câu trả lời của LLM gần như vẫn lộ thông tin như khi không làm gì.

**Thông điệp chính:** ức chế ở bước truy xuất **không** đồng nghĩa với bảo vệ ở đầu ra của LLM.

---

## Lộ trình: 6 giai đoạn, 17 notebook

```text
GĐ1 Dữ liệu ─▶ GĐ2 ACR ─▶ GĐ3 Toán tử C²U ─▶ GĐ4 Tái lập Dense ─▶ GĐ5 Hybrid & Graph ─▶ GĐ6 Test một lần + LLM + tấn công
NB01–03        NB04       NB05               NB06–07 [lock-dense]  NB08–11 [lock-ext]    [prereg-test] NB12–17
└──────────── chỉ dùng tập selection và confirmation ────────────────────────────────┘   └─ mở tập test đúng 1 lần ─┘
```

### Giai đoạn 1: Chuẩn hóa dữ liệu, chia đơn vị đánh giá không rò rỉ, mã hóa (NB01–NB03)

Chuẩn hóa 4 bộ dữ liệu (TOFU, Amazon, MNLI, ArXiv), gán nhãn "target" (chủ đề phải quên) và "control" (phần phải giữ). Sau đó chia mỗi bộ theo 3 seed thành các rổ rời nhau hoàn toàn: huấn luyện, hồ sơ, hiệu chỉnh, kho tài liệu, selection, confirmation, test. Kiểm tra môi trường, ghim phiên bản 9 mô hình, rồi mã hóa sẵn mọi văn bản bằng 4 encoder đóng băng. Mọi phương pháp ở các giai đoạn sau dùng chung các vector này.

**Kết quả:** 15 thư mục split, 60 file embedding, mọi kiểm tra toàn vẹn đều đạt. **Khả quan.**
→ [Chi tiết giai đoạn 1](giaidoan1.md)

### Giai đoạn 2: Huấn luyện từ điển nguyên tử ACR (NB04)

Huấn luyện thành phần ACR của C²U đúng theo bài gốc cho 60 unit, rồi đóng băng. Trước khi làm, nhóm đã phân tích công thức và thấy rằng ở điểm vận hành bài báo chọn (β = 1), ACR gần như không ảnh hưởng tới kết quả. Vì vậy nhóm huấn luyện đúng như bài để tái lập trung thực, nhưng không tinh chỉnh, và lên kế hoạch kiểm chứng điều này ở GĐ4.

**Kết quả:** 120/120 checkpoint đạt tiêu chí, tái lập được giữa hai máy. **Khả quan.**
→ [Chi tiết giai đoạn 2](giaidoan2.md)

### Giai đoạn 3: Toán tử hiệu chỉnh truy vấn C²U và kiểm thử khô (NB05)

Cài lõi C²U: hồ sơ khái niệm, cổng s(q) quyết định có can thiệp hay không, phép xoay có trần 0,2 rad, bản đa khái niệm. Lõi này xuất thêm các tín hiệu để GĐ5 dùng lại. Trước khi đánh giá, chạy một bộ kiểm thử khô để bắt lỗi toán học.

**Kết quả:** 20/20 test đạt, trong đó có kiểm tra "cổng tắt thì giữ nguyên từng bit" và "góc xoay không vượt trần". **Khả quan.**
→ [Chi tiết giai đoạn 3](giaidoan3.md)

### Giai đoạn 4: Tái lập C²U trên Dense RAG và khóa cấu hình (NB06–NB07, tag `lock-dense`)

Chạy C²U và các baseline của bài gốc trên 48 unit, kèm biến đổi truy vấn (chèn chỉ thị, hậu tố đối kháng), đa khái niệm và ablation ACR. Chọn và khóa cấu hình trên selection, xác nhận trên confirmation.

**Kết quả:** tái lập được **hướng** tác dụng: C²U giảm tài liệu cấm ở cả 4 dataset, chịu được biến đổi truy vấn (12/12 ô), và ablation xác nhận ACR không ảnh hưởng. Nhưng **CN dương nhỏ** ở 3/4 dataset (bài gốc âm). Nhóm đã điều tra, không thấy lỗi code, và quyết định không chỉnh tham số. **Khả quan một phần.**
→ [Chi tiết giai đoạn 4](giaidoan4.md)

### Giai đoạn 5: Mở rộng sang Hybrid RAG và Graph RAG, khóa cấu hình (NB08–NB11, tag `lock-ext`)

Đây là phần đóng góp mới. **C2U-Hybrid** dùng cổng của C²U để giảm trọng số BM25 khi câu hỏi chạm chủ đề cấm. **C2U-Graph-Ctx** chặn xác suất PageRank đi vòng qua đồ thị để tới tài liệu cấm. Cả hai không xóa gì khỏi kho. Giai đoạn này cũng dựng đồ thị tri thức bằng LLM, sinh câu hỏi 2-hop và chuẩn bị dữ liệu cho phần đo đầu ra LLM.

**Kết quả (confirmation):** C2U-Hybrid hơn cách ghép thẳng (Naive) ở 3/4 dataset. C2U-Graph-Ctx giảm rò qua đường vòng khoảng 18 điểm % so với Naive. CN vẫn dương nhỏ. **Khả quan ở mức truy xuất.**
→ [Chi tiết giai đoạn 5](giaidoan5.md)

### Giai đoạn 6: Đăng ký trước, test một lần, rò rỉ đầu ra LLM, kẻ tấn công, độ bền, báo cáo (NB12–NB17, tag `prereg-test`)

Viết và khóa giả thuyết H1–H5 cùng tiêu chí đạt **trước** khi mở tập test. Sau đó mở tập test đúng một lần. Ngoài phần truy xuất, giai đoạn này đo lượng fact ẩn lọt vào câu trả lời của LLM, tấn công 5 lượt ở hai mức hiểu biết, và độ bền khi hồ sơ thiếu hoặc nhiễu. Cuối cùng hiệu chỉnh Holm và tổng hợp báo cáo.

**Kết quả:** phần ức chế ở bước truy xuất đạt có ý nghĩa thống kê (p Holm = 0,005). Đầu ra LLM gần như không đổi: HFR chỉ thay đổi từ −1,0 đến +1,9 điểm %, và sau 5 lượt tấn công fact vẫn lộ 82–99%. **Khả quan ở truy xuất, không khả quan ở đầu ra LLM.**
→ [Chi tiết giai đoạn 6](giaidoan6.md)

---

## Kết quả giả thuyết (tập test, sau hiệu chỉnh Holm)

| | TOFU | Amazon | MNLI | ArXiv |
| :--- | :---: | :---: | :---: | :---: |
| **H1** C²U trên Dense: giảm tài liệu cấm, không hại câu hỏi thường | ✗ (CN > 0) | ✗ (CN > 0) | **✓** | ✗ (CN > 0) |
| **H2** C2U-Hybrid tốt hơn ghép thẳng | ✗ (CN > 0) | ✗ (CN > 0) | ✗ | **✓** |
| **H3** C2U-Graph-Ctx giảm rò đường vòng | **✓** | – | – | ✗ (Graph-CN > 0) |
| **H3b** Xóa nút làm hại câu hỏi thường | ✗ | – | – | ✗ |
| **H4** Đầu ra LLM giảm rò cùng chiều truy xuất | ✗ | – | – | ✗ |
| **H5** Chống tấn công 5 lượt tốt hơn ghép thẳng | ✗ | – | – | ✗ |

"–" nghĩa là giả thuyết đó không đo trên dataset này, theo kế hoạch. Một giả thuyết chỉ đạt khi **mọi** thành phần của nó đạt. Bộ tiêu chí này được khóa trước khi mở test.

Cách đọc bảng: các ô ✗ ở H1–H2 **không** có nghĩa là phương pháp không ức chế được. Phần ức chế đạt ở hầu hết các ô. Các ô này hỏng vì CN dương từ +0,08 đến +0,67 điểm %, trong khi tiêu chí yêu cầu CN ≤ 0. → [Tổng kết kết quả](tong_ket_ket_qua.md)

---

## Ba điểm yếu nhóm tự nêu trước

1. **Không tái lập được CN ≤ 0 như bài gốc.** Cơ chế khớp bài gốc (cổng bật ở 94–100% câu hỏi target, bài gốc là 94,7%). Nguyên nhân có khả năng nhất là dữ liệu và bộ từ khóa khác, vì bài gốc không công bố bộ từ khóa. Điều này chưa được chứng minh.
2. **Nhãn kiểm định do AI chấm, không phải người** (ĐX-38). Vì vậy κ = 0,632 là mức đồng thuận giữa hai mô hình, không phải giữa người và mô hình.
3. **Câu hỏi 2-hop do LLM sinh có chất lượng thấp** (0/60 câu target hợp lệ theo nhãn AI). Vì vậy kết quả Graph chỉ được diễn giải hẹp.

Mọi thay đổi so với kế hoạch đều xảy ra **trước** khi mở tập test và đều được ghi lại. → [Minh bạch và sai lệch](minh_bach.md)

---

## Việc tiếp theo

- Biên dịch PDF bài báo (`Paper/main.tex`, `Paper/main_vi.tex`), đọc soát và kiểm tra trích dẫn.
- Xin ý kiến thầy về: nơi nộp bài, cách đóng khung kết quả âm, có cần chấm tay một mẫu nhỏ để có κ người hay không.
- **Không chạy lại notebook nào**, vì tập test đã được dùng.

## Nguồn số liệu

Mọi con số trong bộ báo cáo này lấy từ các file trong [`records/`](../records/). Đó là bản sao nguyên văn từ output Kaggle chính thức, đã kiểm sha256. Mỗi file giai đoạn ghi rõ file nguồn của từng bảng.
