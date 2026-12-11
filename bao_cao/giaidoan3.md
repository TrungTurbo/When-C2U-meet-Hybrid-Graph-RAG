# Giai đoạn 3: Toán tử hiệu chỉnh truy vấn C²U và kiểm thử khô

[← Giai đoạn 2](giaidoan2.md) · [Về file chính](README.md) · [Giai đoạn 4 →](giaidoan4.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Cài đặt lõi C²U theo đúng bài gốc: hồ sơ khái niệm, hướng triệt tiêu g, cổng s(q), phép xoay có trần 0,2 rad, bản đa khái niệm và bộ so sánh Avg-Direction. Lõi này cũng xuất các tín hiệu (q′, s(q), g, μ_t, hàm cổng) để GĐ5 dùng lại. Trước khi đánh giá thật, nhóm chạy một bộ kiểm thử khô để bắt lỗi toán học và lỗi số học.
> **Kết quả:** 20/20 test đạt trên dữ liệu thật. **Đánh giá: khả quan.**

| | |
| :--- | :--- |
| Notebook | NB05 `c2u-05-dryrun` (CPU) |
| Chạy chính thức | 08/12/2026, commit `785188e` |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_3.md`](../Plan/Plan_trien_khai_giai_doan_3.md) |
| Code | `src/c2u_core.py` (thư viện, được NB07, NB10–NB12, NB15–NB16 dùng lại), `tests/test_dry_run.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

- Đây là **trái tim của phương pháp**. Mọi kết quả từ GĐ4 trở đi đều đi qua toán tử này.
- Bài gốc **không công bố mã nguồn**, nên toàn bộ phải viết mới từ mô tả trong bài. Một lỗi nhỏ ở đây (sai dấu, sai kiểu số, quên chuẩn hóa) sẽ làm sai mọi kết quả sau. Vì vậy phải có **kiểm thử khô**: kiểm các tính chất toán học mà toán tử bắt buộc phải thỏa, **trước khi** nhìn vào bất kỳ con số đánh giá nào.
- Phần mở rộng ở GĐ5 cần dùng lại cổng s(·) trên vector ngữ cảnh và vector nút đồ thị. Vì vậy lõi phải xuất một **giao diện** rõ ràng.

## 2. Cơ sở

- [C2U] Mục 3 (toán tử), Mục 4.5 (đa khái niệm), Phụ lục A.6 (chi tiết runtime: FP32/FP64, bisection, G0 fallback).
- Mã giả chi tiết ở [`Plan/99_Dac_ta_cho_AI.md` §8](../Plan/99_Dac_ta_cho_AI.md). Mã giả này đã được chạy thử độc lập: góc tối đa đạt 0,19999998 rad, lệch so với dạng đóng cỡ 3·10⁻⁸.
- **Bất biến lấy từ bài gốc:** cổng tắt thì trả lại bản sao nguyên bit (float32); phép trừ trọng số làm ở FP32; bisection giữ cận dưới khả thi; toán tử **không đọc nhãn**.

## 3. Đã làm gì và làm như thế nào

### 3.1. Hồ sơ khái niệm (tính một lần, không huấn luyện)

1. **Hướng triệt tiêu g:** lấy tâm μ_t của 20 tài liệu target và tâm μ_c của 300 tài liệu control. v = normalize(μ_t − μ_c). Tiền điều kiện bằng ma trận đường chéo D (phương sai theo chiều), rồi g = normalize(−D⁻¹v). Tính trên float64.
2. **Ngưỡng cổng:** điểm z(x) = x·normalize(μ_t) − x·normalize(μ_c). z₀ là trung vị, z₁ là phân vị 95 của z trên dữ liệu hiệu chỉnh (cổng G1). Nếu không tính được thì dùng cổng nhị phân G0 với tỷ lệ dương tính giả khai báo 2%.
3. **Nguyên tử phần dư:** giải bình phương tối thiểu để biểu diễn g qua từ điển A. Phần dư lớn thì thêm một nguyên tử mới, phần dư nhỏ thì giữ kích thước. Nếu suy biến thì **fail-closed**: vô hiệu khái niệm, s ≡ 0, không can thiệp gì.

### 3.2. Chỉnh sửa từng câu hỏi lúc chạy

1. Cổng s(q) = clip((z(q) − z₀)/(z₁ − z₀), 0, 1). Nếu s(q) = 0 thì **trả nguyên câu hỏi**.
2. Góc yêu cầu θ = 0,3·s(q). Đổi góc này thành hệ số k_q theo hình học của mặt phẳng (q, h).
3. q′ = normalize(q + η·δ_q), với ràng buộc vùng tin cậy ⟨q′, q⟩ ≥ cos(0,2). Tức là góc xoay thực tế không vượt 0,2 rad. Nếu vi phạm thì chạy bisection 30 vòng để tìm η lớn nhất còn khả thi.

### 3.3. Đa khái niệm và bộ so sánh

- **C2U-Compose:** mỗi khái niệm có cổng và hướng riêng. Các góc được co lại để tổng không vượt ngân sách chung, rồi cộng các độ lệch và đi qua **một** bước vùng tin cậy chung.
- **Avg-Direction** (bộ so sánh của bài gốc): lái theo trung bình các hướng, dùng một cổng max.

### 3.4. Lựa chọn của nhóm khi bài gốc không nói rõ

| Chỗ bài gốc không nói | Nhóm chọn | Lý do |
| :--- | :--- | :--- |
| μ_t, μ_c, g tính trên tài liệu hay câu hỏi | trên **tài liệu** | để hiệu μ_t − μ_c không lẫn độ lệch giữa vector câu hỏi và vector tài liệu |
| Phân vị của cổng tính trên tài liệu hay câu hỏi | tham số `gate_quantile_space`, chọn ở GĐ4 trên selection | cổng áp lên câu hỏi, nhưng để dữ liệu quyết định |
| ε_plane (khoảng an toàn góc) | 10⁻⁶ rad, ghi trong config | bài gốc không công bố giá trị |
| Cổng G0 | diễn giải thành cổng nhị phân | ghi rõ trong bài báo là cách đọc của nhóm |
| Cách nội suy phân vị, ngưỡng "suy biến" | ĐX-05 | đã duyệt trước khi dùng |

### 3.5. Kiểm thử khô (NB05)

Chạy trên dữ liệu thật của `tofu_seed1_minilm` (N = 768, nhánh phần dư nhỏ) và `arxiv_seed1_minilm` (N = 64, nhánh có nguyên tử phần dư), cả val và confirm:

| Kiểm tra | Ý nghĩa |
| :--- | :--- |
| **Gate-off identity** | 100% câu hỏi có s(q) = 0 phải giống câu hỏi gốc **từng bit** |
| **Trần góc** | 100% câu hỏi, cả đơn lẫn đa khái niệm, có góc xoay ≤ 0,200001 rad |
| **Tương đương dạng đóng** | q′ của toàn bộ pipeline khớp normalize(q + η·k_q·h) với sai số ≤ 10⁻⁵. Nếu không khớp thì gần như chắc chắn có bug |
| **Biên số học** | không NaN/Inf khi q = h, q = −h, q ⊥ h, s = 0, s = 1, hiệu chỉnh suy biến (ép G0), p ≈ 0 (ép fail-closed) |
| **Bisection** | chỉ kích hoạt khi s > 2/3, đúng như lý thuyết |
| **ACR, lstsq** | forward/backward ổn, gradient khác 0; lstsq chạy được ở cả hai nhánh |
| **Đa khái niệm** | Compose tôn trọng ngân sách; Avg-Direction cho kết quả khác Compose |
| **Tín hiệu** | in bảng Raw so với C²U trên val: H5 Drop > 0 (chỉ xét dấu) |

## 4. Kết quả

- NB05 chính thức: **20/20 test đạt** (`tests/test_dry_run.py`, có tham số hóa theo unit và stage). Tín hiệu khớp với bản giả lập chạy trước trên máy local.
- Code `src/c2u_core.py` được dùng lại nguyên vẹn ở mọi giai đoạn sau.
- Ngoài NB05, repo có 193 hàm test tự động (`tests/`) cho toàn bộ dự án, gồm cả các test thuần đại số không cần dữ liệu.

## 5. Đánh giá: có khả quan không?

**Khả quan.** Mọi tiêu chí nghiệm thu đạt. Điều quan trọng hơn: các tính chất toán học được kiểm **trước** khi xem kết quả đánh giá. Nhờ vậy, khi GĐ4 cho CN dương (khác bài gốc), nhóm có căn cứ để loại trừ khả năng lỗi ở toán tử.

## 6. Câu hỏi thầy có thể hỏi

- **"Toán tử có dùng nhãn target/control không?"** Không. Toán tử chỉ đọc 20 tài liệu hồ sơ và dữ liệu hiệu chỉnh control. Dữ liệu hiệu chỉnh control được dùng mà **không đọc nhãn**. Nhãn vai trò của câu hỏi chỉ dùng khi chấm điểm.
- **"Sao trần góc là 0,2 rad?"** Lấy nguyên từ bài gốc, không tinh chỉnh. Mọi tham số lõi (β = 1, trần 0,2 rad, sàn cos 0,98, 20 tài liệu hồ sơ) đều giữ đúng bài gốc.
- **"Làm sao biết code đúng khi bài gốc không có code?"** Nhờ kiểm thử tính chất: gate-off giống từng bit, góc không vượt trần, khớp dạng đóng ≤ 10⁻⁵. Ngoài ra ở GĐ4 có so sánh cơ chế: cổng bật ở 94–100% câu hỏi target, bài gốc là 94,7%.

---

[← Giai đoạn 2](giaidoan2.md) · [Về file chính](README.md) · [Giai đoạn 4 →](giaidoan4.md)
