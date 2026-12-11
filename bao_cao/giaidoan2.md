# Giai đoạn 2: Huấn luyện từ điển nguyên tử ACR

[← Giai đoạn 1](giaidoan1.md) · [Về file chính](README.md) · [Giai đoạn 3 →](giaidoan3.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Huấn luyện thành phần ACR của C²U cho 60 unit, đúng cấu hình bài gốc, rồi đóng băng. Trước khi huấn luyện, nhóm đã phân tích công thức và thấy rằng ở điểm vận hành bài gốc chọn, ACR gần như không ảnh hưởng tới truy vấn sau chỉnh sửa. Nhóm vẫn huấn luyện đúng như bài để tái lập trung thực, không tinh chỉnh, và kiểm chứng phân tích này ở GĐ4.
> **Kết quả:** 120/120 checkpoint đạt tiêu chí. **Đánh giá: khả quan.** ACR học được ít, và điều này khớp với phân tích.

| | |
| :--- | :--- |
| Notebook | NB04 `c2u-04-acr` (CPU) |
| Chạy chính thức | 08/12/2026, commit `b55a775`, khoảng 19 phút |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_2.md`](../Plan/Plan_trien_khai_giai_doan_2.md) |
| Bản lưu kết quả | [`records/nb04_acr/`](../records/nb04_acr/README.md) |
| Code | `src/acr_dataset.py`, `src/acr_model.py`, `src/train_acr.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

C²U gốc biểu diễn câu hỏi qua một **từ điển nguyên tử** (ACR, ma trận A gồm N "nguyên tử" là các hướng đơn vị) cùng một đầu chiếu (*projection head*). Phép chỉnh sửa câu hỏi ở GĐ3 cần A và head đã huấn luyện. Muốn **tái lập** C²U thì phải có thành phần này, dù vai trò thực tế của nó nhỏ (mục 2).

## 2. Cơ sở và một phân tích quan trọng trước khi làm

**Cơ sở:** [C2U] Mục 3, Phụ lục A.3 (kiến trúc, loss), A.4 (huấn luyện), A.6 (chi tiết runtime).

**Phân tích của nhóm (kế hoạch GĐ2, Mục 0).** Bài gốc chọn β = 1. Từ công thức của bài, khi β = 1 thì:

- vector chỉ hướng tái tạo từ từ điển là h = A′ᵀ b_β, và h đúng bằng hướng triệt tiêu g. Bài báo tự viết: *"At the selected β = 1, projected and residual components recover full g in exact arithmetic"*;
- do đó truy vấn sau chỉnh sửa là q′ = normalize(q + η·k_q·g). **Trọng số của head bị khử hoàn toàn.** A chỉ còn ảnh hưởng qua sai số làm tròn và một nhánh phần dư nhỏ.

Bài gốc cũng có dấu hiệu tương tự: Phụ lục A.6 viết *"Coverage is not suppression and is not evidence of atom necessity"*, và huấn luyện lại từ điển với 1.536 nguyên tử không làm đổi kết quả.

**Quyết định:**

1. Vẫn huấn luyện ACR đúng như bài gốc, vì mục tiêu là tái lập trung thực. Nhưng không tốn công tinh chỉnh.
2. Thêm hai phép kiểm chứng: **tương đương dạng đóng** ở GĐ3 và **ablation "ACR chưa huấn luyện"** ở GĐ4.
3. Phần đóng góp mới (Hybrid, Graph ở GĐ5) **không** được mô tả là dựa vào ACR. Nó chỉ dùng q′, s(q), g và μ_t.

## 3. Đã làm gì và làm như thế nào

- **Dữ liệu:** bộ ba (q, d⁺, d⁻) lấy **chỉ** từ rổ `train_acr`. q là câu hỏi, d⁺ là tài liệu đi cùng nó, d⁻ là một tài liệu ngẫu nhiên khác trong cùng rổ. **Không bao giờ** lấy d⁻ từ kho tài liệu đánh giá, vì như vậy là rò dữ liệu kiểm thử vào huấn luyện. Chia train/val 90/10.
- **Kiến trúc:** A khởi tạo theo phân phối chuẩn và chuẩn hóa từng hàng. Head song tuyến W khởi tạo bằng ma trận đơn vị (lựa chọn của nhóm, ghi trong config). N = 64 cho ArXiv; với các dataset khác N = 2·d (768, 1.536, 2.048 tùy encoder).
- **Loss** = triplet (biên 0,3) + 1,0 × align + 0,02 × entropy, đúng hằng số của bài gốc.
- **Huấn luyện:** AdamW, lr = 10⁻³, giảm lr khi val loss chững lại, tối đa 10 epoch, dừng sớm sau 2 epoch không cải thiện. Chạy thêm bản **1 epoch** làm mốc, vì cấu hình tái lập của bài gốc dùng 1 epoch.
- **Chạy trên CPU với seed cố định**, để kết quả tái lập được giữa hai tài khoản (ĐX-08).
- **Tiêu chí nghiệm thu:** val loss ở epoch tốt nhất thấp hơn epoch 0 (đo trước bước học đầu tiên); không NaN/Inf; kích thước đúng; hàng của A có chuẩn bằng 1; chạy lại cho kết quả giống từng bit.

## 4. Kết quả

| Chỉ số | Giá trị |
| :--- | :--- |
| Số checkpoint | 120 (60 bản chính + 60 bản 1 epoch), **0 không đạt** |
| Dừng sớm | không unit nào; mọi bản chính có `best_epoch = 10` |
| Độ chính xác triplet trên val | 0,976 (trước khi học: 0,970) |
| cos align trung bình | 0,8222 |
| Bản 1 epoch | khớp đúng epoch 1 của bản chính tương ứng |
| Tái lập Kaggle so với máy local | 55/60 unit lệch ≤ 10⁻⁵. 5 unit ArXiv (N = 64) lệch tới 5,8·10⁻² val loss do khác loại CPU (Kaggle Xeon AVX2, local Ryzen AVX512). Unit kiểm đồng thuận `tofu_seed1_minilm` chỉ lệch 4·10⁻⁸ |

Nguồn: [`records/nb04_acr/acr_summary.csv`](../records/nb04_acr/acr_summary.csv), [`compare_kaggle_vs_local.csv`](../records/nb04_acr/compare_kaggle_vs_local.csv).

## 5. Đánh giá: có khả quan không?

**Khả quan về mặt kỹ thuật.** Mọi tiêu chí nghiệm thu đều đạt.

**Về ý nghĩa, cần nói thẳng:** ACR học được rất ít (độ chính xác triplet chỉ tăng từ 0,970 lên 0,976). Điều này khớp với phân tích ở mục 2. GĐ4 kiểm chứng trực tiếp: ACR đã huấn luyện, ACR chưa huấn luyện, và dạng đóng không dùng ACR cho H5 Drop **trùng nhau** (chênh 0,000 điểm %) ở cả 4 dataset ([giaidoan4.md](giaidoan4.md)). Đây là tính chất của chính C²U, không phải lỗi của nhóm. Nhóm báo cáo điều này minh bạch trong bài báo.

**Về 5 unit ArXiv lệch giữa hai máy:** chỉ checkpoint chạy trên Kaggle được dùng chính thức. Bản local chỉ để đối chiếu. Mặt khác, ACR gần như không ảnh hưởng tới q′, nên độ lệch này không chạm tới kết quả.

## 6. Quyết định trong giai đoạn

| ĐX | Nội dung |
| :--- | :--- |
| ĐX-02 | Cách sinh seed cho các bước sau GĐ1 |
| ĐX-08 | Seed của ACR, `weight_decay` mặc định, huấn luyện trên CPU |
| ĐX-09 | Checkpoint chính là bản dừng sớm; bản 1 epoch lưu riêng |
| ĐX-10 | Huấn luyện ACR riêng cho 12 unit `arxiv_multi` (tổng 60 unit), để dữ liệu huấn luyện chắc chắn không trùng dữ liệu đánh giá |
| ĐX-11 | d⁻ phải khác văn bản với d⁺. MNLI có nhiều dòng chung một premise, nên nếu không chặn thì d⁻ có thể trùng d⁺ |

## 7. Câu hỏi thầy có thể hỏi

- **"ACR không ảnh hưởng thì huấn luyện làm gì?"** Để tái lập đúng phương pháp gốc. Nếu bỏ ACR mà không kiểm chứng thì người đọc có thể cho rằng nhóm làm khác bài gốc. Nhóm giữ nó và **chứng minh bằng thực nghiệm** rằng nó không ảnh hưởng (ablation GĐ4).
- **"Lệch kết quả giữa hai máy có làm sai số liệu không?"** Không. Số liệu chính thức chỉ dùng checkpoint của Kaggle, và mọi notebook sau gắn đúng output đó làm đầu vào (kiểm bằng sha256).

---

[← Giai đoạn 1](giaidoan1.md) · [Về file chính](README.md) · [Giai đoạn 3 →](giaidoan3.md)
