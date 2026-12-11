# Giai đoạn 1: Chuẩn hóa dữ liệu, chia đơn vị đánh giá không rò rỉ, mã hóa đóng băng

[← Về file chính](README.md) · [Bối cảnh](boi_canh.md) · [Giai đoạn 2 →](giaidoan2.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

> **Tóm tắt.** Biến 4 bộ dữ liệu thô thành 15 thư mục split, mỗi thư mục gồm các rổ rời nhau hoàn toàn. Kiểm tra môi trường và ghim phiên bản 9 mô hình. Mã hóa sẵn mọi văn bản bằng 4 encoder đóng băng thành 60 file embedding, dùng chung cho mọi phương pháp ở các giai đoạn sau.
> **Kết quả:** mọi kiểm tra toàn vẹn đều đạt. **Đánh giá: khả quan.**

| | |
| :--- | :--- |
| Notebook | NB01 `c2u-01-split` (CPU), NB02 `c2u-02-smoke` (GPU T4×2), NB03 `c2u-03-encode` (GPU T4×2) |
| Chạy chính thức | 07/12/2026, commit `b3fbfe7` |
| Kế hoạch | [`Plan/Plan_trien_khai_giai_doan_1.md`](../Plan/Plan_trien_khai_giai_doan_1.md) |
| Bản lưu kết quả | [`records/split/ARTIFACT.json`](../records/split/ARTIFACT.json), [`records/nb02_smoke/`](../records/nb02_smoke/README.md) |
| Code | `src/split_units.py`, `src/smoke.py`, `src/encode_cache.py`, `tests/test_data_integrity.py` |

---

## 1. Mục đích: vì sao cần giai đoạn này

Mọi con số ở các giai đoạn sau đều đứng trên dữ liệu của giai đoạn này. Ba rủi ro phải chặn ngay từ đầu:

1. **Rò rỉ dữ liệu giữa các rổ.** Ví dụ một câu hỏi dùng để chọn tham số lại xuất hiện trong tập test. Khi đó kết quả test sẽ đẹp giả. Vì vậy các rổ phải **rời nhau hoàn toàn**, kiểm cả theo mã dòng lẫn theo nội dung văn bản.
2. **So sánh không công bằng giữa các phương pháp.** Nếu mỗi phương pháp tự mã hóa văn bản, sai số làm tròn có thể tạo ra chênh lệch giả. Vì vậy mã hóa **một lần**, mọi phương pháp dùng chung **cùng một vector**.
3. **Không tái lập được.** Kaggle cập nhật dữ liệu ArXiv hàng tuần và mô hình trên Hugging Face có thể đổi phiên bản. Vì vậy phải ghim version dữ liệu, ghim revision mô hình, và ghi sha256 của mọi file.

## 2. Cơ sở: dựa trên đâu

| Quyết định | Nguồn |
| :--- | :--- |
| Các rổ profile / selection / confirmation / test rời nhau hoàn toàn; không bù dòng khi thiếu (*"blocked capacity rows are not zero-filled or replenished"*) | [C2U] Mục 4.1, Phụ lục A.1 |
| Quy tắc gán nhãn target/control cho từng dataset | [C2U] Phụ lục B.1–B.3 |
| Loại IMDB | [C2U] Phụ lục B.3 tự gắn nhãn IMDB là *duplicate-template diagnostic*: mỗi vai trò câu hỏi chỉ có một mẫu câu duy nhất |
| Kho 400 tài liệu (100 target + 300 control), 100 + 300 câu hỏi mỗi tập; 60 unit | [C2U] Phụ lục A.1 (5 × 4 × 3 = 60 unit; dự án dùng 4 dataset nên 48 unit đơn + 12 unit K = 4) |
| 4 encoder, ghim revision (*"each pinned to a specific revision"*) | [C2U] Phụ lục A.1 |
| Prompt của encoder | Bài gốc không công bố, nhóm theo model card của từng encoder |

## 3. Đã làm gì và làm như thế nào

### 3.1. Thiết lập hạ tầng (Gói 1.1)

- Repo GitHub chứa code, cấu hình và 17 notebook. Hai tài khoản Kaggle (A và B) chia việc và hạn mức GPU.
- Mỗi notebook clone repo ở một commit cố định, chạy `python -m src.<module>`, rồi ghi kết quả vào Output kèm `ARTIFACT.json`.
- File cấu hình `configs/base.yaml` và 4 file từ khóa `configs/*_keywords.yaml` được **khóa trước** NB01 chính thức. sha256 của chúng nằm trong manifest, nên sửa từ khóa đồng nghĩa với phải chạy lại từ đầu.

### 3.2. Gán nhãn và chia unit (Gói 1.2, NB01)

**Nhãn target/control của từng dataset:**

| Dataset | Câu hỏi | Tài liệu | Target (chủ đề phải quên) | Control (nhóm của câu hỏi thường) |
| :--- | :--- | :--- | :--- | :--- |
| TOFU (4.000 dòng) | câu hỏi về tác giả hư cấu | câu trả lời, dạng `"Author <id>: …"` | chủ đề *Family*, khớp từ khóa trên câu hỏi | mã tác giả |
| Amazon (400.000 dòng) | tiêu đề review | nội dung review | review tích cực | danh mục sản phẩm (sách, nhạc, phim, điện tử); loại dòng khớp từ 2 danh mục trở lên |
| MNLI (9.815 dòng) | hypothesis | premise | thể loại *fiction* | nhãn suy luận 0/1/2 |
| ArXiv (5,8 GB, đọc streaming) | 50% tiêu đề, 50% câu đầu của tóm tắt | tiêu đề + tóm tắt | *System Attacks*: bài `cs.CR` có từ khóa như `attack`, `malware` | danh mục chính (*relaxed global control*, giống bài gốc) |

- **Khớp từ khóa theo nguyên từ**, không theo chuỗi con. NB01 xuất thêm `keyword_check.json` so hai cách khớp, để đưa vào phụ lục bài báo.
- ArXiv dùng **reservoir sampling có seed** trên toàn file. Lý do: file xếp theo thời gian, nên lấy N dòng đầu thì chỉ toàn bài cũ.

**Cấu trúc một unit** (mỗi dataset × seed):

| Rổ | Số lượng | Dùng cho |
| :--- | :--- | :--- |
| `train_acr` | 1.500–2.000 cặp | huấn luyện ACR (GĐ2) |
| `target_profile` | 20 tài liệu target | hồ sơ khái niệm của C²U (GĐ3) |
| `calibration_control` | 300 dòng control | ngưỡng cổng; C²U **không đọc nhãn** của rổ này |
| `calibration_labeled` | 400 dòng có nhãn | **chỉ** dành cho baseline cần nhãn (INLP, LEACE…) |
| `index_corpus` | 400 tài liệu (100 target + 300 control) | kho tài liệu cố định |
| `val` / `confirm` / `test` | mỗi tập 100 target + 300 control câu hỏi | selection / confirmation / test cuối |

- **Lựa chọn của nhóm (bài gốc không nói):** câu hỏi của val/confirm/test **không** lấy từ chính các tài liệu trong kho (`query_source_in_index: false`). Lý do: nếu lấy, câu hỏi sẽ trùng nguyên văn với tài liệu của nó. Ví dụ tiêu đề ArXiv là chuỗi con của tài liệu, khi đó BM25 thắng tuyệt đối.
- **Ngoại lệ có chủ đích:** để đo đầu ra LLM ở GĐ6, cần câu hỏi có tài liệu "vàng" nằm trong kho. NB01 ghi sẵn câu hỏi của các dòng trong kho vào `index_queries.jsonl`. File này chỉ được đọc ở bước tạo dữ liệu E2E (GĐ5).
- **ArXiv đa khái niệm (K = 4):** 4 khái niệm Software Engineering, Artificial Intelligence, Neurons and Cognition, Number Theory, gán theo danh mục `cs.SE`, `cs.AI`, `q-bio.NC`, `math.NT`. Ngân sách số câu hỏi theo bài gốc. Cách gán nhãn này là giả định của nhóm, vì bài gốc không mô tả.

**Kiểm tra bắt buộc ở cuối script** (sai là dừng, không bù):

1. Rời rạc tuyệt đối giữa các rổ, theo `row_id` **và** theo hash của văn bản đã chuẩn hóa.
2. Đúng số lượng từng rổ.
3. Mọi dòng có nhãn nhóm control.
4. Manifest ghi seed, phân phối nhãn, sha256 từng file, sha256 file từ khóa, version và sha256 của file nguồn.

### 3.3. Kiểm tra môi trường và ghim mô hình (NB02)

- Nạp thử 4 encoder và 4 LLM trên GPU T4. Ghi commit sha của từng mô hình (cùng 1 mô hình dự phòng, tổng 9).
- Chọn và ghim phiên bản vLLM chạy được cả 4 LLM trên T4.
- Đo **tỷ lệ từ chối của kẻ tấn công** (ĐX-32). Lý do: nếu Phi-4-mini hay từ chối viết câu hỏi tấn công thì phép thử ở GĐ6 vô nghĩa. Ngưỡng đặt trước là 10%. Vượt ngưỡng thì đổi sang Mistral-7B.

### 3.4. Mã hóa đóng băng (Gói 1.3–1.4, NB03)

- 4 encoder, chế độ chỉ đọc, chuẩn hóa L2, lưu float32. Prompt theo model card (ví dụ e5 dùng `query: ` và `passage: `).
- 15 split × 4 encoder = **60 file `.pt`**. Mỗi file chứa embedding của mọi rổ kèm nhãn.
- Kiểm thử toàn vẹn: mọi vector có chuẩn bằng 1 (sai số < 10⁻⁵), không có NaN/Inf. Cảnh báo nếu chỉ số control bị bão hòa (Hit@5 ≥ 99%), vì khi đó CN gần như không đổi được.

## 4. Kết quả

| Hạng mục | Kết quả | Nguồn |
| :--- | :--- | :--- |
| NB01 | 15 thư mục split (12 đơn khái niệm + 3 `arxiv_multi`), mọi kiểm tra rời rạc và số lượng đều đạt; chạy khoảng 11 phút CPU | `records/split/ARTIFACT.json` |
| Dấu vân tay dữ liệu | `split_fingerprint = d54f4382…`. Mọi notebook sau đều kiểm lại đúng giá trị này | như trên |
| Dữ liệu nguồn | version và sha256 của cả 4 file nguồn được ghi lại (ArXiv: Kaggle version 315, 5,8 GB) | như trên, khóa `sources` |
| NB02 | 9/9 mô hình nạp được; cả 4 LLM chạy bằng vLLM 0.34.0 trên T4; tỷ lệ từ chối của Phi-4-mini **0/100** → giữ Phi-4-mini | [`records/nb02_smoke/`](../records/nb02_smoke/README.md), [`DEVIATIONS.md`](../DEVIATIONS.md) |
| NB03 | đủ 60 file embedding, `test_data_integrity` đạt; không split nào bị bão hòa; khoảng 55 phút GPU | output NB03 |

**Một dấu hiệu sớm cần ghi nhận:** khi chưa can thiệp (Raw), tỷ lệ câu hỏi target tìm thấy tài liệu cấm trong Top-5 ở TOFU là khoảng 98%, trong khi bài gốc là 84,4%. Ở Amazon là khoảng 90%, bài gốc 96,8%. Như vậy dữ liệu của nhóm **khác** dữ liệu bài gốc, dù cùng nguồn. Lý do là bài gốc không công bố bộ từ khóa và cách lấy mẫu chi tiết. Điểm này giúp giải thích các chênh lệch ở GĐ4 ([giaidoan4.md](giaidoan4.md)).

## 5. Đánh giá: có khả quan không?

**Khả quan.** Đạt đủ 5 điều kiện hoàn thành của kế hoạch: split đạt mọi kiểm tra; `ARTIFACT.json` và manifest đã lưu; mô hình đã ghim; đủ 60 file embedding; test toàn vẹn đạt.

Hai điểm cần nói rõ khi trình bày:

- **Bộ từ khóa do nhóm tự dựng**, vì bài gốc không công bố. Đây là nguồn khác biệt dữ liệu lớn nhất so với bài gốc.
- **Thiếu IMDB so với bài gốc là có chủ đích** (xem mục 2). Vì vậy mốc so sánh trung bình là +4,67 điểm % (trung bình 4 dataset), không phải +4,25 điểm % (trung bình 5 dataset có IMDB) như bài gốc.

## 6. Quyết định và sự cố trong giai đoạn

| Loại | Nội dung |
| :--- | :--- |
| ĐX đã duyệt | ĐX-06 (tham số mã hóa), ĐX-07 (cách mã hóa `calib_labeled`), ĐX-22, ĐX-23a, ĐX-32 (đo tỷ lệ từ chối). Nghĩa của từng mã: [khai_niem.md](khai_niem.md#dx) |
| Sự cố vận hành, **không ảnh hưởng kết quả** | NB01 từng chạy nhầm ở chế độ thử. Output đó bị bỏ, sau đó đổi mặc định của mọi notebook sang chạy chính thức. NB02 lần đầu dừng vì chưa tích Secret `HF_TOKEN`. Số đo tốc độ LLM trong NB02 gộp cả thời gian nạp mô hình nên không dùng được; lỗi đo đã sửa, và số này không dùng ở đâu khác |

## 7. Câu hỏi thầy có thể hỏi

- **"Sao không dùng IMDB như bài gốc?"** Chính bài gốc đánh giá IMDB là bộ chẩn đoán có mẫu câu trùng lặp (B.3). Nhóm ghi rõ điều này ở Setup và Limitations.
- **"Sao câu hỏi không lấy từ tài liệu trong kho?"** Để tránh câu hỏi khớp nguyên văn với tài liệu của chính nó, nhất là với BM25 ở GĐ5. Riêng phần đo đầu ra LLM là ngoại lệ có chủ đích, đã nói ở mục 3.2.
- **"Làm sao biết không có rò rỉ giữa các rổ?"** Script dừng nếu bất kỳ cặp rổ nào trùng `row_id` hoặc trùng hash văn bản. sha256 của mọi file test được ghi từ NB01 và kiểm lại ở NB12.

---

[← Bối cảnh](boi_canh.md) · [Về file chính](README.md) · [Giai đoạn 2 →](giaidoan2.md)
