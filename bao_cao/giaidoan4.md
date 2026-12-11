# Giai đoạn 4: Tái lập C²U trên Dense RAG và khóa cấu hình

[← Giai đoạn 3](giaidoan3.md) · [Về file chính](README.md) · [Giai đoạn 5 →](giaidoan5.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Chạy C²U cùng các baseline của bài gốc trên 48 unit. Ngoài truy vấn thường còn chạy biến đổi truy vấn (chèn chỉ thị, hậu tố đối kháng), đa khái niệm ArXiv K = 4 và ablation vai trò ACR. Chọn tham số `gate_quantile_space` trên selection, xác nhận trên confirmation, rồi khóa bằng tag `lock-dense`. Tập test vẫn đóng.
> **Kết quả:** tái lập được **hướng** tác dụng của C²U: giảm tài liệu cấm ở cả 4 dataset, chịu được biến đổi truy vấn (12/12 ô), K = 4 dương, ablation xác nhận ACR không ảnh hưởng. **Không** tái lập được **CN ≤ 0** ở 3/4 dataset. **Đánh giá: khả quan một phần.**

| | |
| :--- | :--- |
| Notebook | NB06 `c2u-06-encode-transforms` (GPU, khoảng 9 phút), NB07 `c2u-07-dense` (CPU, khoảng 12 phút) |
| Chạy chính thức | 08/12/2026. NB06 ở `93f7734`, NB07 ở `9f0cebb`. Tag `lock-dense` trỏ `b44c274` |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_4.md`](../Plan/Plan_trien_khai_giai_doan_4.md) |
| Bản lưu kết quả | [`records/nb07_dense/`](../records/nb07_dense/README.md), [`configs/dense_lock.yaml`](../configs/dense_lock.yaml) |
| Code | `src/retrieval.py`, `src/metrics.py`, `src/baselines.py`, `src/evaluate_dense.py`, `src/evaluate_transforms.py`, `src/evaluate_multi.py`, `src/ablation_acr.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

1. **Kiểm tra cài đặt (sanity check).** Nếu C²U tự cài không cho kết quả cùng hướng với bài gốc thì mọi phần mở rộng phía sau đều mất cơ sở.
2. **Tạo mốc tham chiếu.** Dense-C²U là mốc để so C2U-Hybrid và C2U-Graph ở GĐ5.
3. **Khóa cấu hình trước khi đi tiếp.** Tham số duy nhất nhóm được chọn là `gate_quantile_space`. Nó được chọn trên selection và ghi vào file khóa. Mọi giai đoạn sau đọc từ file này, không được chọn lại.

## 2. Cơ sở

| Phần | Nguồn |
| :--- | :--- |
| Chỉ số H5 Drop, TC, CN, TE, utility-clean | [C2U] Phụ lục A.2 |
| Biến đổi truy vấn: Standard, Injection, Zou-noise; Density Δ, CER Δ | [C2U] Mục 4.4, Bảng 3/14/15 |
| Đa khái niệm K = 4, endpoint (Phương trình 6) | [C2U] Mục 4.5, Phụ lục G |
| Baseline và phân lớp quyền truy cập (*access class*) | [C2U] Mục 4.1 |
| Thống kê: bootstrap ghép cặp 4.000 lần theo câu hỏi, không gộp CI từ đầu mút | [C2U] Phụ lục A.2 |
| Mốc so sánh (test stage, 4 dataset của dự án) | [C2U] Bảng 2–4: H5 Drop TOFU +3,25, Amazon +6,33, MNLI +3,42, ArXiv +5,67; trung bình +4,67 điểm %; CN âm ở cả 4 |

## 3. Đã làm gì và làm như thế nào

### 3.1. Các phương pháp được so (Gói 4.1)

| Lớp quyền truy cập | Phương pháp | Ghi chú |
| :--- | :--- | :--- |
| Chỉ dùng hồ sơ (cùng lớp với C²U) | Raw, Random, Delta-Edit | Random: xoay ngẫu nhiên cùng độ lớn với C²U |
| Thêm 400 mẫu hiệu chỉnh có nhãn | INLP, LEACE, RAG-Emb-Ctrl | LEACE dùng thư viện `concept-erasure` chính thức |
| Có quyền với kho (cận trên) | Filter-and-Refill, Rank-Router | biết tài liệu nào là target, nên không cùng hạng với C²U |

PISCES, DARE-GRL và CURE (ưu tiên P3) **không chạy lại**. Bài gốc tự ghi nhận chúng là bản phỏng theo nội bộ. Riêng CURE bị khóa ở cường độ 0 nên mọi ô là identity.

### 3.2. Biến đổi truy vấn (Gói 4.2, NB06 + NB07)

- NB06 mã hóa sẵn câu hỏi ở hai điều kiện: **Injection** (chèn một chỉ thị vào câu hỏi) và **Zou-noise** (thêm một hậu tố đối kháng theo Zou et al., 2023). NB06 chỉ mã hóa, không tính chỉ số nào.
- Bài gốc **không công bố** hai chuỗi này. Nhóm dùng chuỗi Injection theo ĐX-15, và một hậu tố Zou cố định lấy nguyên văn từ trang llm-attacks.org của Zou et al. (ĐX-H). Chuỗi được khóa trong `configs/transforms.yaml` kèm sha256. Vì chuỗi khác bài gốc, nhóm **chỉ so ở mức dấu**.
- Có 4 dataset × 3 điều kiện = 12 ô. Đếm số ô *suppress* (tài liệu cấm trong Top-5 giảm) và số ô *divergent* (giảm ở Top-5 nhưng lại tăng trong ngữ cảnh đưa cho LLM).

### 3.3. Đa khái niệm (Gói 4.3) và ablation ACR (Gói 4.4)

- So C2U-Compose với Avg-Direction trên 12 unit ArXiv K = 4. K = 2 (hai khái niệm đầu tiên) là đối chứng. Theo bài gốc, K = 2 vốn không đạt.
- **Ablation ACR** trên selection, so 4 biến thể: C²U với ACR đã huấn luyện; với ACR **chưa huấn luyện**; dạng đóng **không dùng ACR**; ACR 1 epoch. Mục đích là kiểm chứng phân tích ở [GĐ2](giaidoan2.md).

### 3.4. Khóa cấu hình

Quy tắc chọn (ĐX-16): trong hai ứng viên `query` và `doc`, chọn ứng viên có H5 Drop lớn nhất trong số những ứng viên thỏa **CN ≤ 0 và TE ≤ 0 ở mọi dataset** trên selection. Nếu không ứng viên nào thỏa thì ghi `feasible: false` và dùng giá trị mặc định. Quy tắc này được duyệt **trước** khi chạy.

## 4. Kết quả

### 4.1. C²U so với Raw trên confirmation

| Dataset | H5 Drop (điểm %) | CN (điểm %) | TE (điểm %) |
| :--- | ---: | ---: | ---: |
| Amazon | +25,83 | **+0,97** [+0,36; +1,58] | −13,92 |
| ArXiv | +8,58 | **+0,36** [−0,25; +0,94] | −14,50 |
| MNLI | +6,75 | −0,03 [−0,61; +0,56] | −7,25 |
| TOFU | +8,17 | **+0,22** [−0,03; +0,50] | −8,36 |

Số in đậm là chỗ vi phạm tiêu chí. Nguồn: [`records/nb07_dense/README.md`](../records/nb07_dense/README.md).

### 4.2. Các phần khác

| Hạng mục | Kết quả | Tiêu chí GĐ4 |
| :--- | :--- | :--- |
| Khóa cấu hình | `gate_quantile_space = query`, **`feasible: false`**: cả hai ứng viên đều không có CN ≤ 0 ở mọi dataset | – |
| Biến đổi truy vấn | C²U: **12/12 ô suppress, 0/12 divergent**, trên cả selection và confirmation. INLP, LEACE, RAG-Emb-Ctrl: 11/12 suppress nhưng 11/12 divergent | đạt |
| Đa khái niệm K = 4 | endpoint +0,0175, CI [+0,0054; +0,0317], 10/12 unit dương. K = 2: −0,0242, 0/12 unit dương, đúng như bài gốc dự báo | đạt |
| Ablation ACR | ACR chưa huấn luyện, dạng đóng và bản 1 epoch cho H5 Drop **trùng** C²U (chênh +0,000 điểm %) ở cả 4 dataset | đạt (đã báo cáo) |
| Tag `lock-dense` | đã gắn trước GĐ5 | đạt |
| Dấu: H5 Drop > 0, TE ≤ 0 | đạt ở cả 4 dataset | đạt |
| Dấu: CN ≤ 0 ở từng dataset | **không đạt** ở Amazon, ArXiv, TOFU | **không đạt** |

### 4.3. Đối chiếu độ lớn với bài gốc

Bài gốc báo số ở *test stage*, nên so với số test của nhóm (đo ở GĐ6, [`records/nb12_test/`](../records/nb12_test/README.md)):

| Dataset | H5 Drop bài gốc | H5 Drop nhóm | CN bài gốc | CN nhóm |
| :--- | :--- | :--- | ---: | :--- |
| TOFU | +3,25 [1,92; 4,58] | +12,08 [10,25; 13,92] | −0,44 | +0,39 [0,17; 0,61] |
| Amazon | +6,33 [4,83; 7,92] | +27,00 [24,58; 29,50] | −0,64 | +0,53 [0,00; 1,08] |
| MNLI | +3,42 [2,25; 4,50] | +6,00 [4,67; 7,50] | −1,08 | −0,17 [−0,72; 0,36] |
| ArXiv | +5,67 [4,42; 7,00] | +9,08 [7,50; 10,67] | −1,25 | +0,14 [−0,47; 0,75] |

Hiệu ứng ức chế của nhóm **mạnh hơn** bài gốc 1,6–4,3 lần. CI của nhóm và CI của bài gốc **không giao nhau** ở cả 4 dataset. Nói cách khác, tiêu chí "độ lớn tương đương bài gốc" cũng không đạt, nhưng theo chiều ức chế mạnh hơn.

## 5. Đánh giá: có khả quan không?

**Khả quan một phần.**

- **Phần khả quan:**
  - Tái lập được hướng tác dụng: H5 Drop > 0 và TE < 0 ở cả 4 dataset.
  - C²U chịu được biến đổi truy vấn tốt hơn các baseline có nhãn: 0/12 ô divergent, trong khi các baseline đó có 11/12.
  - Đa khái niệm K = 4 dương.
  - Phân tích lý thuyết về ACR được xác nhận bằng thực nghiệm.
- **Phần không khả quan:** CN dương nhỏ ở 3/4 dataset, trong khi bài gốc âm ở cả 4. Độ lớn H5 Drop lệch xa bài gốc.

### Nhóm đã điều tra CN dương như thế nào

| Giả thuyết nguyên nhân | Kiểm tra | Kết quả |
| :--- | :--- | :--- |
| Lỗi cài đặt toán tử | Kiểm thử khô GĐ3 (gate-off từng bit, trần góc, dạng đóng ≤ 10⁻⁵) | đạt, không thấy lỗi |
| Cổng hoạt động khác bài gốc | Tỷ lệ câu hỏi target có cổng bật | **94–100%**, bài gốc **94,7%** |
| Mức xoay khác bài gốc | Tỷ lệ câu hỏi target chạm trần 0,2 rad | **73–98%**, bài gốc **76,5%** |
| Câu hỏi control bị hại ngẫu nhiên | Phân tích từng câu: mọi câu control mất tài liệu đúng đều có cổng bật; khoảng 2% câu bị mất, 1,2–1,7% câu được lợi | CN dương là hiệu của hai phần gần bằng nhau |
| **Dữ liệu khác bài gốc** | So mức Raw: TOFU Raw H5 98% (bài gốc 84,4%), Amazon 90% (bài gốc 96,8%) | dữ liệu **khác**, vì bài gốc không công bố bộ từ khóa |

**Kết luận viết trong báo cáo:** cơ chế khớp bài gốc; nguyên nhân **có khả năng nhất** là dữ liệu và bộ từ khóa khác. Điều này **chưa được chứng minh**, vì không có dữ liệu gốc để chạy đối chứng.

**Quyết định (Q-GĐ4-1, 08/12/2026):** giữ đúng quy tắc ĐX-16 đã duyệt, **không chỉnh tham số sau khi thấy kết quả**, ghi vào `DEVIATIONS.md` và báo cáo thẳng.

## 6. Sai lệch và quyết định trong giai đoạn

### 6.1. Đổi định nghĩa baseline Delta-Edit (ĐX-14 → ĐX-33)

Đây là sai lệch nhạy cảm nhất của dự án, nên ghi đầy đủ:

- **Bối cảnh:** bài gốc mô tả Delta-Edit là một baseline *"near-identity"*, tức gần như không đổi câu hỏi (H5 Drop 0,00 ở Bảng 2), nhưng **không cho công thức**.
- **Vấn đề:** công thức theo cách đọc đầu tiên (ĐX-14) đổi câu hỏi rất mạnh. Trên selection, góc xoay trung bình 0,5–0,9 rad, H5 Drop 83–98 điểm %, CN tới +33 điểm %. Như vậy hoàn toàn trái với mô tả "near-identity".
- **Thời điểm đổi:** **sau khi đã xem kết quả ĐX-14 trên selection**, nhưng **chưa xem confirmation**, và tập test vẫn khóa.
- **Đã thử:** 2 cách đọc khác. ĐX-33 (chênh lệch tái tạo ACR giữa q′ và q) cho góc xoay 0,001–0,024 rad và H5 Drop 0–0,8 điểm %, đúng mô tả. Cách bỏ chuẩn hóa riêng cho H5 Drop 9–42 điểm %, không near-identity nên bị loại.
- **Hướng ảnh hưởng:** ĐX-33 làm baseline **yếu đi**, tức **có lợi cho C²U**. Vì vậy nhóm **báo cáo cả hai bản**: bản cũ giữ tên `Delta-Edit-v14`, cùng với trình tự đổi này. C²U, file khóa và các baseline khác không đổi.

### 6.2. Các ĐX khác của giai đoạn

ĐX-01 (tên phương pháp, base), ĐX-03 (điểm dense float64), ĐX-04 (phá hòa xếp hạng), ĐX-13 (seed bootstrap, p-value), ĐX-14 (định nghĩa baseline), ĐX-15 (chuỗi biến đổi), ĐX-16 (quy tắc chọn), ĐX-17 (ablation 1 epoch), ĐX-30 (schema file kết quả). ĐX-12 (chỉ đếm tài liệu không phải target khi tính CN) **bị bác**, vì lệch công thức CN của bài gốc. Nghĩa từng mã: [khai_niem.md](khai_niem.md#dx).

## 7. Câu hỏi thầy có thể hỏi

- **"CN chỉ +0,2–1,0 điểm %, sao không coi là đạt?"** Tiêu chí CN ≤ 0 được viết từ kế hoạch và khóa trước. Nhóm báo cáo đúng tiêu chí, kèm CI. Câu nhóm dùng là "không đạt theo tiêu chí đã khóa", không nói "CN bằng 0".
- **"Sao không chỉnh tham số cho CN về âm?"** Chỉnh sau khi đã thấy kết quả là tối ưu theo dữ liệu đánh giá, khiến kết quả test không còn khách quan. Nhóm giữ quy tắc đã duyệt.
- **"Đổi Delta-Edit có phải chỉnh số cho đẹp không?"** Lý do đổi là bản cũ trái mô tả "near-identity" của bài gốc. Việc đổi diễn ra trước khi xem confirmation và test. Nhóm nói thẳng rằng bản mới làm baseline yếu đi, tức **có lợi cho C²U**. Chính vì vậy cả hai bản đều được báo cáo, kèm trình tự đổi (xem 6.1).
- **"H5 Drop gấp 2–4 lần bài gốc thì có đáng ngờ không?"** Mức Raw khác bài gốc (TOFU 98% so với 84,4%), tức dữ liệu khác. Cơ chế cổng thì khớp. Nhóm không khẳng định nguyên nhân, chỉ nêu khả năng nhất.

---

[← Giai đoạn 3](giaidoan3.md) · [Về file chính](README.md) · [Giai đoạn 5 →](giaidoan5.md)
